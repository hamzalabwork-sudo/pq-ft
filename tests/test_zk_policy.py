"""Per-class policy for patch-compliance proofs (logged lbi-zkpolicy/v1 entry, policy root in the
witness-signed ZkRoots statement, circuit compliance_policy.circom) and on-chain acceptance of the roots
with k witness signatures (secp256k1, EIP-712; eth/src/WitnessedComplianceAttestor.sol)."""
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from experiments import zk_compliance as zc
from experiments.zk_log_compliance import AUTHORITY, ORIGIN
from experiments.zk_policy_compliance import PolicyWorld, build_policy_inputs, make_policy
from lbi.log.zkroots import ZkCosignature
from lbi.pq.schemes import get_scheme
from lbi.zk.auditor import Policy, ZkAuditor, class_id, parse_policy_entry, policy_leaf, zk_roots
from lbi.zk.compliance import ComplianceVerifier, nullifier
from lbi.zk.onchain import (EthKey, SECP256K1_N, accept_zk_roots_eth, contract_args, eth_recover, eth_sign,
                            typed_data, zk_roots_digest)
from lbi.zk.poseidon import poseidon

ML = get_scheme("ml-dsa-44")


@pytest.fixture(scope="module")
def world():
    w = PolicyWorld(classes=3, releases=10, devices=8, log_depth=8, dev_depth=8, binding=True, v_min=5,
                    policy=make_policy(3, 10, 5), policy_depth=4)
    stmt, cosigs = w.run()
    return w, stmt, cosigs


# --- the logged policy entry ------------------------------------------------------------------------------
def test_policy_entry_roundtrip_and_validity():
    key = ML.keygen(b"authority")
    p = Policy("vendor.example", 2, 4, (("sensor-1", 7), ("sensor-0", 3)))
    entry = p.entry(ML.sign(key.sk, p.body()))
    assert parse_policy_entry(entry)[0] == p and p.problem() == ""
    assert parse_policy_entry(entry + b"x") is None
    assert parse_policy_entry(entry[:-3]) is None
    assert Policy("a", 0, 4, (("x", 1), ("x", 2))).problem() == "a class is listed twice"
    assert Policy("a", 0, 4, (("x", 1 << 32),)).problem() == "v_min out of range"
    assert Policy("a", 0, 1, (("x", 1), ("y", 1), ("z", 1))).problem() == "more classes than the policy tree holds"
    assert Policy("a", 0, 4, ()).problem() == "empty policy"
    with pytest.raises(ValueError):
        Policy("two words", 0, 4, (("x", 1),))
    # leaves sorted by class id; v_min and path of a class lead to the root
    ids = [c for c, _, _ in p.leaves()]
    assert ids == sorted(ids) and p.v_min("sensor-1") == 7 and p.v_min("sensor-9") is None
    cls = class_id("sensor-1")
    v, sib, bits = p.path(cls)
    cur = policy_leaf(cls, v)
    for s, b in zip(sib, bits):
        cur = poseidon([s, cur] if b else [cur, s])
    assert v == 7 and cur == p.tree().root == p.info().root


def test_policy_root_is_in_the_cosigned_statement(world):
    w, stmt, cosigs = world
    assert len(cosigs) == 5 and stmt.policy is not None
    assert (stmt.policy.authority, stmt.policy.classes, stmt.policy.depth) == (AUTHORITY, 2, 4)
    expect = Policy(AUTHORITY, 0, 4, tuple((w.cls(c), v) for c, v in sorted(w.policy.items())))
    assert stmt.policy == expect.info()
    cp = w.log.checkpoints[stmt.epoch].checkpoint
    assert zk_roots(cp, w.log.entries, stmt.log_depth, w.auditor.fleet, w.auditor.policy_authority) == stmt
    # one more line; without a policy in force the statement is the one of the plain extension
    assert stmt.message().endswith(f"policy {AUTHORITY} 0 4 2 {stmt.policy.root:064x}\n".encode())
    assert b"policy" not in replace(stmt, policy=None).message()
    assert len(stmt.message()) - len(replace(stmt, policy=None).message()) == len(
        f"policy {AUTHORITY} 0 4 2 ".encode()) + 65


def test_forged_replayed_and_invalid_policy_entries_are_ignored(world):
    w, stmt, _ = world
    a = ZkAuditor(w.auditor.fleet, w.auditor.policy_authority)
    a.extend(list(w.log.entries))
    first = a.policy(a.size)
    old = next(e for e in w.log.entries if parse_policy_entry(e))
    forged = Policy(AUTHORITY, 5, 4, ((w.cls(0), 1),))
    dup = Policy(AUTHORITY, 6, 4, ((w.cls(0), 1), (w.cls(0), 2)))
    sk = w.vendor.key.sk
    a.extend([old, forged.entry(ML.sign(ML.keygen(b"not the authority").sk, forged.body())),
              dup.entry(ML.sign(sk, dup.body()))])
    assert a.policy(a.size) == first
    newer = Policy(AUTHORITY, 7, 4, ((w.cls(0), 1),))
    a.extend([newer.entry(ML.sign(sk, newer.body()))])
    assert a.policy(a.size) == newer
    # an auditor without a configured authority ignores policy entries
    b = ZkAuditor(w.auditor.fleet)
    b.extend(list(w.log.entries))
    assert b.policy(b.size) is None


def test_witnesses_refuse_a_forged_policy_root(world):
    w, stmt, _ = world
    for p in (replace(stmt.policy, root=stmt.policy.root ^ 1), replace(stmt.policy, classes=3), None):
        got, reasons, _ = w.zk_cosign(replace(stmt, policy=p))
        assert got == [] and all(r == "Poseidon roots do not match the log: policy" for r in reasons), reasons
    assert w.eth_sigs[stmt.epoch] and len(w.eth_sigs[stmt.epoch]) == 5  # unchanged by the refusals


def test_policy_mode_verifier(world):
    """Groth16 stubbed: the policy root, roots, epoch and nullifier checks decide."""
    w, stmt, cosigs = world
    ws = {x.name: (x.scheme, x.key.pk) for x in w.witnesses}
    ver = ComplianceVerifier(ORIGIN, ws, 4, None, {(True, 8, 8, 4): Path("v")}, snark_verify=lambda *a: True,
                             policy_authority=AUTHORITY)
    nf = nullifier(w.fleet.devices[0].secret, stmt.epoch)
    good = [nf, stmt.manifest_root, stmt.enrolment.device_root, stmt.revocation_root, stmt.policy.root, stmt.epoch]
    assert ver.verify(stmt, cosigs, [str(x) for x in good[:4]] + ["50", str(stmt.epoch)], {})[1] == \
        "public policy root is not the cosigned policy root"
    # a statement without a policy, validly signed (witnesses' keys used directly): rejected in policy mode
    bare = replace(stmt, policy=None)
    bare_cos = [ZkCosignature(x.name, ML.sign(x.key.sk, bare.message())) for x in w.witnesses]
    assert ver.verify(bare, bare_cos, [str(x) for x in good], {})[1] == \
        "no policy of the expected authority in force at this checkpoint"
    other = ComplianceVerifier(ORIGIN, ws, 4, None, {(True, 8, 8, 4): Path("v")}, snark_verify=lambda *a: True,
                               policy_authority="regulator.example")
    assert other.verify(stmt, cosigs, [str(x) for x in good], {})[1] == \
        "no policy of the expected authority in force at this checkpoint"
    assert ver.verify(stmt, cosigs, [str(x) for x in good], {}) == (True, "accepted")
    assert ver.verify(stmt, cosigs, [str(x) for x in good], {})[1] == "nullifier already counted for this epoch"
    assert ver.rate(stmt) == (1, 8)


def test_policy_inputs_use_the_device_class(world):
    w, stmt, _ = world
    b = build_policy_inputs(w, stmt, 16)
    h = b["honest"]
    assert h["policyRoot"] == str(stmt.policy.root) and "vMin" not in h
    cls = int(h["devClass"])
    cur = policy_leaf(cls, int(h["vMinC"]))
    for s, bit in zip(h["policySiblings"], h["policyPathBits"]):
        cur = poseidon([int(s), cur] if bit == "1" else [cur, int(s)])
    assert cur == stmt.policy.root and int(h["seq"]) >= int(h["vMinC"])
    # the "below its own minimum" negative: above the other class's minimum, below its own
    mid = b["mid"]
    assert min(w.policy.values()) <= mid["seq"] < w.policy[mid["class"]]


# --- on-chain signatures (secp256k1, EIP-712) -----------------------------------------------------------
def test_eip712_digest_matches_eth_account(world):
    from eth_account import Account
    from eth_account.messages import encode_typed_data
    from eth_utils import keccak
    _, stmt, _ = world
    m = encode_typed_data(full_message=typed_data(stmt))
    assert keccak(b"\x19" + m.version + m.header + m.body) == zk_roots_digest(stmt)
    k = EthKey.from_seed(b"t")
    sig = eth_sign(k, zk_roots_digest(stmt))
    assert Account.recover_message(m, signature=sig) == k.address == eth_recover(zk_roots_digest(stmt), sig)
    assert int.from_bytes(sig[32:64], "big") <= SECP256K1_N // 2 and sig[64] in (27, 28)
    assert zk_roots_digest(replace(stmt, manifest_root=stmt.manifest_root ^ 1)) != zk_roots_digest(stmt)
    with pytest.raises(ValueError):
        zk_roots_digest(replace(stmt, policy=None))


def test_eth_signatures_need_k_distinct_registered_witnesses(world):
    w, stmt, _ = world
    sigs = [s.sig for s in w.eth_sigs[stmt.epoch]]
    reg = {w.eth_keys[x.name].address for x in w.witnesses}
    assert {s.address for s in w.eth_sigs[stmt.epoch]} == reg
    assert accept_zk_roots_eth(stmt, sigs[:4], reg, 4) == (True, "accepted")
    assert accept_zk_roots_eth(stmt, sigs[:3], reg, 4)[1] == "fewer than k signatures"
    assert accept_zk_roots_eth(stmt, sigs[:3] + sigs[:1], reg, 4)[1] == "duplicate signer"
    outsider = eth_sign(EthKey.from_seed(b"x"), zk_roots_digest(stmt))
    assert accept_zk_roots_eth(stmt, sigs[:3] + [outsider], reg, 4)[1] == "unregistered signer"
    wrong = replace(stmt, revocation_root=stmt.revocation_root ^ 1)
    assert accept_zk_roots_eth(wrong, sigs[:4], reg, 4)[1] == "unregistered signer"


# --- circuits (snarkjs) and contract (Anvil) -------------------------------------------------------------
def _snark_ok() -> bool:
    return (shutil.which("node") is not None and (zc.ZK / "node_modules" / "circomlibjs").exists()
            and Path(zc.CIRCOM).exists() and zc.PTAU.exists())


@pytest.mark.snark
@pytest.mark.skipif(not _snark_ok(), reason="needs circom, zk/node_modules and the ptau file")
def test_policy_circuit_end_to_end_small(tmp_path, monkeypatch):
    """Small trees, bound circuit with a per-class policy: roots agree in Python and JS, every negative
    case (incl. a version below its own class's minimum but above another's) and every mutation is
    rejected, and the verifier rejects a valid proof against a gateway-forged policy root."""
    from experiments import zk_policy_compliance as zp
    monkeypatch.setattr(zc, "BUILD", tmp_path)
    monkeypatch.setattr(zc, "verify_timing", lambda name, runs=3, reps=200: [{"median": 1.0, "min": 1.0, "max": 1.0}] * 3)
    row, roots, muts, ver, _ = zp.run_config(True, 3, 10, 8, 8, 8, 16, 1, v_min=5, policy_depth=4)
    assert row["roots_js_equal_python"] and row["reports_valid_circomlibjs"]
    assert row["negatives_rejected"] == "14/14" and row["mutations_rejected"] == "14/14"
    assert all(m["rejected"] for m in muts)
    for r in ver[:-1]:
        assert r["accepted"] == r["expected"], r
    assert ver[-1]["accepted"] == "1/8"


def _foundry_ok() -> bool:
    from experiments import eth_gas as eg
    return Path(eg.tool("anvil")).exists() or shutil.which("anvil") is not None


@pytest.mark.eth
@pytest.mark.skipif(not _foundry_ok(), reason="Foundry not installed")
def test_witnessed_attestor_on_anvil(world):
    """Contract checks with a stub Groth16 verifier: k distinct registered signers over the EIP-712 hash
    of the statement, and proofs only against the accepted roots."""
    from experiments import eth_gas as eg
    from experiments.zk_policy_compliance import Chain, deploy_attestor
    w, stmt, _ = world
    zc.sh(eg.tool("forge"), "build", cwd=eg.ETH)
    sigs = [s.sig for s in w.eth_sigs[stmt.epoch]]
    addrs = [w.eth_keys[x.name].address for x in w.witnesses]
    ch = Chain(port=8549)
    try:
        mock, _ = ch.deploy("AcceptAllVerifier.sol", "AcceptAllVerifier")
        att, _ = deploy_attestor(ch, mock.address, addrs, 4, stmt)
        F, S = att.functions, contract_args(stmt)
        assert bytes(F.digest(S).call()) == zk_roots_digest(stmt)
        assert ch.reverts(F.submitRoots(S, sigs[:3])) == "fewer than k signatures"
        assert ch.reverts(F.submitRoots(S, sigs[:3] + sigs[:1])) == "duplicate signer"
        assert ch.reverts(F.submitRoots(S, sigs[:3] + [eth_sign(EthKey.from_seed(b"x"), zk_roots_digest(stmt))])) \
            == "unregistered signer"
        wrong = replace(stmt, manifest_root=stmt.manifest_root ^ 1)
        assert ch.reverts(F.submitRoots(contract_args(wrong), sigs[:4])) == "unregistered signer"
        other_origin = replace(stmt, origin="other.example/log")
        assert ch.reverts(F.submitRoots(contract_args(other_origin), sigs[:4])) == "wrong origin"
        pub = [nullifier(w.fleet.devices[0].secret, stmt.epoch), stmt.manifest_root, stmt.enrolment.device_root,
               stmt.revocation_root, stmt.policy.root, stmt.epoch]
        z = ([0, 0], [[0, 0], [0, 0]], [0, 0])
        assert ch.reverts(F.attest(*z, pub)) == "unknown roots"
        ch.send(F.submitRoots(S, sigs[1:]))  # any 4 of the 5
        assert ch.reverts(F.submitRoots(S, sigs)) == "epoch already set"
        forged = list(pub)
        forged[4] ^= 1
        assert ch.reverts(F.attest(*z, forged)) == "unknown roots"
        ch.send(F.attest(*z, pub))
        assert ch.reverts(F.attest(*z, pub)) == "nullifier used"
        assert (F.compliant(stmt.epoch).call(), F.enrolled(stmt.epoch).call()) == (1, 8)
    finally:
        ch.close()
