"""Patch-compliance proofs under a per-class policy, on roots recomputed from a running PQ-FT log, and
on-chain acceptance of the roots with k witness signatures.

    python -m experiments.zk_policy_compliance [--reps 10] [--only plain|bound] [--no-eth]

The log is the one of zk_log_compliance.py (10 classes x 100 vendor-signed manifests over two epochs,
revocations of every release with seq % 10 == 9, one enrolment entry for 1,000 devices; five ML-DSA-44
witnesses, k = 4), plus one vendor-signed per-class policy entry (lbi-zkpolicy/v1) in the first epoch:
v_min(c) = 50 + 5c for classes 0..8 (50..90); class 9 has no entry. Witnesses recompute the policy
root with the other roots (rule W10) and sign it in the ZkRoots statement, with ML-DSA-44 and, for the
contract, with a secp256k1 key over the statement's EIP-712 hash (lbi.zk.onchain).

Circuits (zk/circuits/compliance_policy.circom): CompliancePolicy ("plain") and ComplianceBoundPolicy
("bound", device-signed reports), policy tree depth 8. For each: constraints, proving key, witness
generation and proving (median and range of REPS after one warm-up), verification (3 processes x 200),
circomlibjs recomputation of all four roots, negative cases, witness-mutation tests (incl. the policy
path), and the Python verifier (policy mode) on the real proof, including a valid Groth16 proof against
a gateway-forged policy root.

On-chain (bound circuit; Anvil): deploys the snarkjs verifier and WitnessedComplianceAttestor (n = 5
registered witness addresses, k = 4), measures gas of submitRoots (4 and 5 signatures) and attest, and
checks that the contract rejects fewer than k signatures, a repeated signer, an unregistered signer, a
signature over another statement, a high-s signature, a second statement for an epoch, a proof before
its roots, a proof against a forged policy root, and a replayed proof.

Writes results/zk_policy_compliance.csv, zk_policy_roots.csv, zk_policy_mutations.csv,
zk_policy_verifier.csv and zk_gas_witnessed.csv.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from dataclasses import dataclass, field, replace

from experiments import zk_compliance as zc
from experiments.zk_log_compliance import (AUTHORITY, K, N_W, ORIGIN, V_MIN, World, _report, babyjub_msg)
from lbi.log.zkroots import ZkCosignature, ZkRoots
from lbi.zk import babyjub
from lbi.zk.auditor import Policy, class_id, manifest_leaf
from lbi.zk.compliance import ComplianceVerifier, groth16_verify, js_bundle, policy_prover_input
from lbi.zk.onchain import (EthCosignature, EthKey, accept_zk_roots_eth, contract_args, eth_cosign_zk_roots, eth_sign,
                            zk_roots_digest)

ROOT = zc.ROOT
POLICY_DEPTH = 8
ANVIL_PORT = 8548


def make_policy(classes: int, releases: int, v_min: int) -> dict[int, int]:
    """v_min(c) = v_min + step * c for classes 0..classes-2; the last class has no entry."""
    step = max(1, (releases - v_min) // classes)
    return {c: v_min + step * c for c in range(classes - 1)}


@dataclass
class PolicyWorld(World):
    eth_keys: dict[str, EthKey] = field(default_factory=dict)
    eth_sigs: dict[int, list[EthCosignature]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.eth_keys = {w.name: EthKey.from_seed(b"zk-eth-" + w.name.encode()) for w in self.witnesses}

    def zk_cosign(self, stmt: ZkRoots, witnesses=None):
        """W10 with both signatures: ML-DSA (off-chain) and, only if that succeeds, secp256k1 (EIP-712)."""
        cosigs, reasons, secs, eth = [], [], [], []
        for w in witnesses if witnesses is not None else self.witnesses:
            have = w.zk_auditor.size if w.zk_auditor is not None else 0
            t0 = time.perf_counter()
            c, e, why = eth_cosign_zk_roots(w, self.eth_keys[w.name], stmt, self.log.entries[have:stmt.size])
            secs.append(time.perf_counter() - t0)
            reasons.append(why)
            if c is not None:
                cosigs.append(c)
                eth.append(e)
        if eth:
            self.eth_sigs[stmt.epoch] = eth
        return cosigs, reasons, secs


def build_policy_inputs(w: PolicyWorld, stmt: ZkRoots, smt_levels: int) -> dict:
    e, R = stmt.epoch, w.releases
    smt = w.auditor.revocation_smt(stmt.size)
    revoked = set(smt.items)
    pol: Policy = w.auditor.policy(stmt.size)
    reports: list = []

    def inp(dev_i: int, m, report_m=None, report_epoch=None, signer=None, **kw):
        sig = None
        if w.binding:
            sd = w.fleet.devices[signer if signer is not None else dev_i]
            ep = e if report_epoch is None else report_epoch
            sig = _report(w, sd, report_m or m, ep)
            reports.append((sd, report_m or m, ep, sig))
        return policy_prover_input(stmt, w.auditor, w.fleet, dev_i, m, smt_levels, report=sig, **kw)

    classes = sorted(w.policy)
    c = next((i for i in classes
              if smt.exclusion(manifest_leaf(w.released[(i, R)].manifest), smt_levels).is_old0 == 0), classes[0])
    newest = w.released[(c, R)].manifest
    rev_m = w.released[(c, R - 1)].manifest
    assert manifest_leaf(rev_m) in revoked
    honest = inp(c, newest)
    # a class whose own v_min is above another class's: a release between the two minimums
    lo, hi = min(classes, key=w.policy.get), max(classes, key=w.policy.get)
    seq_mid = next(s for s in range(w.policy[hi] - 1, w.policy[lo] - 1, -1) if s % 10 != 9)
    mid = w.released[(hi, seq_mid)].manifest
    absent = next(i for i in range(w.classes) if i not in w.policy)
    other_dev = c + 1 if c + 1 < w.classes else c - 1
    same_class_dev = c + w.classes
    fake = replace(newest, image_digest=bytes([newest.image_digest[0] ^ 1]) + newest.image_digest[1:])
    negatives = [
        {"test": "revoked manifest", "input": inp(c, rev_m)},
        {"test": f"v={seq_mid} below its class's v_min={w.policy[hi]}, above another class's {w.policy[lo]}",
         "input": inp(hi, mid)},
        {"test": "same, with the other class's policy leaf and path", "input": inp(hi, mid, leaf_class=class_id(w.cls(lo)))},
        {"test": "same, with its own path and the other class's v_min", "input": inp(hi, mid, claim_v_min=w.policy[lo])},
        {"test": "class without a policy entry", "input": inp(absent, w.released[(absent, R)].manifest)},
        {"test": "manifest of another class", "input": inp(other_dev, newest)},
        {"test": "manifest not in log", "input": inp(c, fake)},
    ]
    if w.binding:
        older = w.released[(c, R - 2)].manifest
        gw_key = babyjub.keygen(b"gateway")
        gsig = babyjub.sign(gw_key, babyjub_msg(older, e))
        neg_gw = policy_prover_input(stmt, w.auditor, w.fleet, c, older, smt_levels, report=gsig, pub=gw_key.pub)
        negatives += [
            {"test": "manifest the device did not sign", "input": inp(c, older, report_m=newest)},
            {"test": "report signed by another enrolled device", "input": inp(c, newest, signer=same_class_dev)},
            {"test": "report signed for another epoch", "input": inp(c, newest, report_epoch=e - 1)},
            {"test": "gateway's own key in place of the device key", "input": neg_gw},
        ]
    iso = None
    for seq in range(R, min(w.policy.values()) - 1, -1):
        for i in classes:
            if seq < w.policy[i]:
                continue
            m = w.released[(i, seq)].manifest
            leaf = manifest_leaf(m)
            if leaf in revoked:
                continue
            ex = smt.exclusion(leaf, smt_levels)
            if ex.is_old0 == 1:
                sib = next((j for j, s in enumerate(ex.siblings) if s != 0), None)
                if sib is None:
                    continue
                iso = {"input": inp(i, m), "meta": {"class": i, "seq": seq, "smtDepthUsed": ex.depth_used},
                       "mutations": ["main.revIsOld0", f"main.revSiblings[{sib}]"]}
                break
        if iso:
            break
    mutations = ["main.logPathBits[0]", "main.logSiblings[0]", "main.devPathBits[0]", "main.revIsOld0",
                 "main.revOldKey", "main.seq", "main.vMinC", "main.policyPathBits[0]", "main.policySiblings[0]"]
    if w.binding:
        mutations += ["main.sigS", "main.sigR8x", "main.sigR8y", "main.devPubAx", "main.devPubAy"]
    b = js_bundle(w.auditor, stmt, w.fleet, reports)
    assert "policyRoot" in b["roots"]
    b.update({"honest": honest, "negatives": negatives, "isOld0": iso, "mutations": mutations,
              "target": {"class": c, "device": c, "seq": R,
                         "smtDepthUsed": smt.exclusion(manifest_leaf(newest), smt_levels).depth_used},
              "mid": {"class": hi, "seq": seq_mid}})
    return b


def circuit_body(binding: bool, log_depth: int, dev_depth: int, smt_levels: int, policy_depth: int) -> str:
    import os
    from pathlib import Path
    t = "ComplianceBoundPolicy" if binding else "CompliancePolicy"
    inc = Path(os.path.relpath(zc.ZK / "circuits" / "compliance_policy.circom", zc.BUILD / "main")).as_posix()
    return (f'include "{inc}";\ncomponent main {{public [logRoot, devRoot, revRoot, policyRoot, epoch]}} = '
            f'{t}({log_depth}, {dev_depth}, {smt_levels}, {zc.SEQ_BITS}, {policy_depth});')


def forged_policy_proof(w: PolicyWorld, stmt: ZkRoots, name: str, smt_levels: int, mid: dict) -> dict:
    """A gateway-built policy that lowers the v_min of the device's class below what it runs: the
    circuit accepts it, so the proof is a valid Groth16 proof, but its policy root is not the cosigned one."""
    hi, seq = mid["class"], mid["seq"]
    real = w.auditor.policy(stmt.size)
    forged = Policy(real.authority, real.epoch, real.depth,
                    tuple((n, seq if n == w.cls(hi) else v) for n, v in real.minimums))
    m = w.released[(hi, seq)].manifest
    sig = _report(w, w.fleet.devices[hi], m, stmt.epoch) if w.binding else None
    inp = policy_prover_input(stmt, w.auditor, w.fleet, hi, m, smt_levels, report=sig, policy=forged)
    tin, tout = zc.BUILD / f"{name}_forged_input.json", zc.BUILD / f"{name}_forged_proof.json"
    tin.write_text(json.dumps(inp))
    zc.sh("node", "scripts/prove.mjs", str(zc.BUILD / f"{name}_js" / f"{name}.wasm"), str(zc.BUILD / f"{name}.zkey"),
          str(tin), str(tout))
    return {"forged_root": forged.tree().root, **json.loads(tout.read_text())}


def verifier_checks(w: PolicyWorld, stmt: ZkRoots, cosigs: list[ZkCosignature], name: str, smt_levels: int,
                    forged: dict) -> list[dict]:
    vkey = zc.BUILD / f"{name}_vkey.json"
    pd = stmt.policy.depth
    ver = ComplianceVerifier(ORIGIN, {x.name: (x.scheme, x.key.pk) for x in w.witnesses}, K, None,
                             {(w.binding, w.log_depth, w.dev_depth, pd): vkey}, policy_authority=AUTHORITY)
    proof = json.loads((zc.BUILD / f"{name}_proof.json").read_text())
    public = json.loads((zc.BUILD / f"{name}_public.json").read_text())
    rows = []

    def row(test, ok, why, expect):
        rows.append({"circuit": name, "test": test, "accepted": ok, "expected": expect, "reason": why})

    row("honest proof, cosigned roots and policy", *ver.verify(stmt, cosigs, public, proof), True)
    row("same proof again (nullifier replay)", *ver.verify(stmt, cosigs, public, proof), False)
    row(f"statement with k-1={K - 1} witness signatures", *ver.verify(stmt, cosigs[:K - 1], public, proof), False)
    groth_ok = groth16_verify(vkey, forged["public"], forged["proof"])
    row(f"valid Groth16 proof (snarkjs: {groth_ok}) against a gateway-forged policy root",
        *ver.verify(stmt, cosigs, forged["public"], forged["proof"]), False)
    bad = replace(stmt, policy=replace(stmt.policy, root=forged["forged_root"]))
    bad_cos, reasons, _ = w.zk_cosign(bad)
    rows.append({"circuit": name, "test": "operator proposes the forged policy root to the witnesses",
                 "accepted": len(bad_cos) > 0, "expected": False, "reason": "; ".join(sorted(set(reasons)))})
    row("forged-policy proof with the witnesses' (absent) signatures",
        *ver.verify(bad, bad_cos, forged["public"], forged["proof"]), False)
    count, enrolled = ver.rate(stmt)
    rows.append({"circuit": name, "test": "compliance count / enrolled devices", "accepted": f"{count}/{enrolled}",
                 "expected": f"1/{len(w.fleet.devices)}", "reason": ""})
    return rows


def run_config(binding: bool, classes: int, releases: int, devices: int, log_depth: int, dev_depth: int,
               smt_levels: int, reps: int, v_min: int = V_MIN, policy_depth: int = POLICY_DEPTH, cpu: str = "",
               node_v: str = ""):
    label = "bound" if binding else "plain"
    t0 = time.perf_counter()
    w = PolicyWorld(classes, releases, devices, log_depth, dev_depth, binding, v_min,
                    policy=make_policy(classes, releases, v_min), policy_depth=policy_depth)
    setup_world_s = time.perf_counter() - t0
    stmt, cosigs = w.run()
    assert stmt.policy is not None and len(w.eth_sigs[stmt.epoch]) == N_W
    b = build_policy_inputs(w, stmt, smt_levels)
    name = f"logc_policy_{label}_l{log_depth}_s{smt_levels}_p{policy_depth}"
    bundle = zc.BUILD / f"{name}_bundle.json"
    bundle.write_text(json.dumps(b))
    d = zk_roots_digest(stmt)
    key = next(iter(w.eth_keys.values()))
    ts = []
    for _ in range(101):
        t1 = time.perf_counter()
        eth_sign(key, zk_roots_digest(stmt))
        ts.append(time.perf_counter() - t1)
    root_row = {
        "fleet": label, "log_entries": stmt.size, "epoch": stmt.epoch, "manifests": stmt.manifests,
        "revoked_in_smt": stmt.revoked, "enrolled_devices": stmt.enrolment.devices,
        "policy_classes": stmt.policy.classes, "policy_depth": stmt.policy.depth,
        "policy": ";".join(f"{w.cls(c)}:{v}" for c, v in sorted(w.policy.items())),
        "policy_root": str(stmt.policy.root), "statement_bytes": len(stmt.message()),
        "statement_bytes_without_policy": len(replace(stmt, policy=None).message()),
        "mldsa_sig_bytes": len(cosigs[0].sig), "eth_sig_bytes": len(w.eth_sigs[stmt.epoch][0].sig),
        "eip712_digest": "0x" + d.hex(), "zk_cosigs": len(cosigs),
        "eth_sign_ms_median": round(statistics.median(ts[1:]) * 1e3, 3),
        "witness_recompute_epoch0_s": round(w.timings["witness_epoch0_s"], 3),
        "witness_recompute_epoch1_s": round(w.timings["witness_epoch1_s"], 3),
        "auditor_from_scratch_s": round(w.timings["auditor_from_scratch_s"], 3),
        "world_setup_s": round(setup_world_s, 2), "impl": "pure Python (lbi.zk); eth_keys for secp256k1",
    }
    print(root_row)
    r1cs = zc.compile_main(name, circuit_body(binding, log_depth, dev_depth, smt_levels, policy_depth))
    n = zc.constraints(r1cs)
    setup_s = zc.setup(name)
    out = zc.BUILD / f"{name}_bench.json"
    print(zc.sh("node", "scripts/log_bench.mjs", str(zc.BUILD), name, str(bundle), str(reps), str(out),
                timeout=7200).splitlines()[-1])
    r = json.loads(out.read_text())
    neg, o = r["negatives"], r["isOld0One"]
    assert r["rootsAgree"] and all(r["reportsValid"]), (r["rootsAgree"], r["reportsValid"])
    assert all(t["rejected"] for t in neg), neg
    assert r["honestWitnessCheck"] and all(t["rejected"] for t in r["witnessMutations"]), r["witnessMutations"]
    mut_rows = [{"circuit": name, "witness": f"honest (isOld0={b['honest']['revIsOld0']})",
                 **{k: t[k] for k in ("signal", "mutation", "r1csCheck", "proofVerifies", "rejected", "failedAt")}}
                for t in r["witnessMutations"]]
    if o:
        assert o["honestWitnessCheck"] and o["honestProofVerifies"] and all(t["rejected"] for t in o["mutations"]), o
        mut_rows += [{"circuit": name, "witness": "isOld0=1", **{k: t[k] for k in (
            "signal", "mutation", "r1csCheck", "proofVerifies", "rejected", "failedAt")}} for t in o["mutations"]]
    vt = zc.verify_timing(name)
    vmed = sorted(x["median"] for x in vt)[1]
    row = {
        "circuit": f"{label}+policy", "template": "ComplianceBoundPolicy" if binding else "CompliancePolicy",
        "log_depth": log_depth, "dev_depth": dev_depth, "smt_levels": smt_levels, "policy_depth": policy_depth,
        "policy_classes": stmt.policy.classes, "circom_opt": zc.CIRCOM_OPT, "constraints": n,
        "setup_s": round(setup_s, 1), "zkey_bytes": r["zkeyBytes"], "wasm_bytes": r["wasmBytes"],
        "vkey_json_bytes": r["vkeyBytes"], "proof_bytes": 256, "proof_bytes_compressed": 128,
        "public_signals": r["publicSignals"], "witness_ms": round(r["witnessMs"], 1),
        "witness_ms_min": round(r["witnessMsMin"], 1), "witness_ms_max": round(r["witnessMsMax"], 1),
        "prove_ms": round(r["proveMs"], 1), "prove_ms_min": round(r["proveMsMin"], 1),
        "prove_ms_max": round(r["proveMsMax"], 1), "reps": r["reps"],
        "verify_ms_inbench_median": round(r["verifyMs"], 2),
        "verify_ms_3proc_median_of_medians": round(vmed, 2),
        "verify_ms_3proc_min": round(min(x["min"] for x in vt), 2),
        "verify_ms_3proc_max": round(max(x["max"] for x in vt), 2),
        "roots_js_equal_python": r["rootsAgree"], "reports_valid_circomlibjs": all(r["reportsValid"]),
        "negatives_rejected": f"{sum(t['rejected'] for t in neg)}/{len(neg)}",
        "negative_tests": ";".join(t["test"] for t in neg),
        "mutations_rejected": f"{sum(t['rejected'] for t in r['witnessMutations'])}/{len(r['witnessMutations'])}",
        "isold0_honest": "pass" if o and o["honestWitnessCheck"] and o["honestProofVerifies"] else "n/a",
        "isold0_mutations_rejected": f"{sum(t['rejected'] for t in o['mutations'])}/{len(o['mutations'])}" if o else "n/a",
        "smt_depth_used": b["target"]["smtDepthUsed"], "host": cpu, "node": node_v, "snarkjs": "0.8.0",
    }
    print({k: row[k] for k in ("circuit", "constraints", "witness_ms", "prove_ms",
                                "verify_ms_3proc_median_of_medians", "negatives_rejected", "mutations_rejected")})
    forged = forged_policy_proof(w, stmt, name, smt_levels, b["mid"])
    ver_rows = verifier_checks(w, stmt, cosigs, name, smt_levels, forged)
    for x in ver_rows:
        print(x)
    return row, root_row, mut_rows, ver_rows, (w, stmt, name, forged)


# --- on-chain: WitnessedComplianceAttestor on Anvil ---------------------------------------------------------
def calldata(proof: dict, public: list[str]) -> tuple:
    a = [int(proof["pi_a"][0]), int(proof["pi_a"][1])]
    b = [[int(proof["pi_b"][0][1]), int(proof["pi_b"][0][0])], [int(proof["pi_b"][1][1]), int(proof["pi_b"][1][0])]]
    c = [int(proof["pi_c"][0]), int(proof["pi_c"][1])]
    return a, b, c, [int(x) for x in public]


class Chain:
    """Anvil + web3 (transactions from Anvil's first unlocked development account; local devnet only)."""

    def __init__(self, port: int = ANVIL_PORT):
        from experiments import eth_gas as eg
        from web3 import Web3
        self.eg = eg
        self.proc = subprocess.Popen([eg.tool("anvil"), "--port", str(port), "--silent"],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        eg.wait_port(port)
        self.w3 = Web3(Web3.HTTPProvider(f"http://127.0.0.1:{port}"))
        self.acct = self.w3.eth.accounts[0]
        self.version = eg.run(eg.tool("anvil"), "--version").splitlines()[0]
        node = self.w3.provider.make_request("anvil_nodeInfo", [])["result"]
        self.fork = node.get("hardFork", node.get("hard_fork", "unknown"))

    def close(self) -> None:
        self.proc.terminate()
        self.proc.wait(timeout=10)

    def artifact(self, file: str, contract: str) -> dict:
        return json.loads((self.eg.ETH / "out" / file / f"{contract}.json").read_text())

    def deploy(self, file: str, contract: str, *args) -> tuple[object, int]:
        art = self.artifact(file, contract)
        c = self.w3.eth.contract(abi=art["abi"], bytecode=art["bytecode"]["object"])
        rc = self.w3.eth.wait_for_transaction_receipt(c.constructor(*args).transact({"from": self.acct}))
        return self.w3.eth.contract(address=rc.contractAddress, abi=art["abi"]), rc.gasUsed

    def send(self, fn) -> int:
        rc = self.w3.eth.wait_for_transaction_receipt(fn.transact({"from": self.acct}))
        if rc.status != 1:
            raise RuntimeError("transaction reverted")
        return rc.gasUsed

    def reverts(self, fn) -> str:
        """'' if the call succeeds, else the revert reason (eth_call, then nothing is sent)."""
        from web3.exceptions import ContractLogicError
        try:
            fn.call({"from": self.acct})
        except ContractLogicError as e:
            return str(e.message if hasattr(e, "message") else e).replace("execution reverted: ", "")
        return ""


def deploy_attestor(ch: Chain, verifier_addr: str, addresses: list[str], k: int, stmt: ZkRoots):
    e, p = stmt.enrolment, stmt.policy
    return ch.deploy("WitnessedComplianceAttestor.sol", "WitnessedComplianceAttestor", verifier_addr, addresses, k,
                     stmt.origin, e.fleet, p.authority, e.binding, stmt.log_depth, e.depth, p.depth)


def eth_witnessed(w: PolicyWorld, stmt: ZkRoots, name: str, forged: dict) -> tuple[list[dict], list[dict]]:
    eg_eth = zc.ROOT / "eth"
    sol = eg_eth / "src" / "generated" / "CompliancePolicyVerifier.sol"
    zc.sh(zc.NPX, "snarkjs", "zkey", "export", "solidityverifier", str(zc.BUILD / f"{name}.zkey"), str(sol))
    from experiments import eth_gas as eg
    zc.sh(eg.tool("forge"), "build", cwd=eg_eth)
    proof = json.loads((zc.BUILD / f"{name}_proof.json").read_text())
    public = json.loads((zc.BUILD / f"{name}_public.json").read_text())
    a, b, c, pub = calldata(proof, public)
    fa, fb, fc, fpub = calldata(forged["proof"], forged["public"])
    stmt0, _ = w.statements[min(w.statements)]
    sigs1 = [s.sig for s in w.eth_sigs[stmt.epoch]]
    sigs0 = [s.sig for s in w.eth_sigs[stmt0.epoch]]
    addrs = [w.eth_keys[x.name].address for x in w.witnesses]
    outsider = EthKey.from_seed(b"not a registered witness")
    d1 = zk_roots_digest(stmt)
    wrong = replace(stmt, manifest_root=stmt.manifest_root ^ 1)
    n_ = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
    s_hi = n_ - int.from_bytes(sigs1[0][32:64], "big")
    high_s = sigs1[0][:32] + s_hi.to_bytes(32, "big") + bytes([sigs1[0][64] ^ 1])  # same signer, malleated
    gas, checks = [], []
    ch = Chain()
    try:
        ver, g_ver = ch.deploy("CompliancePolicyVerifier.sol", "Groth16Verifier")
        att, g_att = deploy_attestor(ch, ver.address, addrs, K, stmt)
        gas += [{"operation": "deploy Groth16 verifier (per-class policy circuit)", "gas": g_ver},
                {"operation": f"deploy WitnessedComplianceAttestor (n={N_W} witnesses, k={K})", "gas": g_att}]
        F = att.functions
        S1 = contract_args(stmt)

        def check(test, reason, expect_revert=True):
            ok = bool(reason) == expect_revert
            checks.append({"test": test, "reverted": bool(reason), "reason": reason, "as_expected": ok})
            print(checks[-1])

        assert bytes(F.digest(S1).call()) == d1, "contract and Python EIP-712 digests differ"
        checks.append({"test": "contract digest() equals Python EIP-712 digest (and eth_account's)", "reverted": False,
                       "reason": "", "as_expected": True})
        check("attest before the epoch's roots are accepted", ch.reverts(F.attest(a, b, c, pub)))
        check(f"submitRoots with k-1={K - 1} signatures", ch.reverts(F.submitRoots(S1, sigs1[:K - 1])))
        check("submitRoots with a repeated signer (k entries, k-1 distinct)",
              ch.reverts(F.submitRoots(S1, sigs1[:K - 1] + [sigs1[0]])))
        check("submitRoots with an unregistered signer",
              ch.reverts(F.submitRoots(S1, sigs1[:K - 1] + [eth_sign(outsider, d1)])))
        check("submitRoots of another statement (manifest root changed) with the honest signatures",
              ch.reverts(F.submitRoots(contract_args(wrong), sigs1[:K])))
        check("submitRoots with a high-s (malleated) signature", ch.reverts(F.submitRoots(S1, [high_s] + sigs1[1:K])))
        assert accept_zk_roots_eth(stmt, sigs1[:K], set(addrs), K)[0]
        g_sub4 = ch.send(F.submitRoots(S1, sigs1[:K]))
        gas.append({"operation": f"submitRoots ({K} of {N_W} witness signatures)", "gas": g_sub4})
        check("submitRoots of a second statement for the same epoch", ch.reverts(F.submitRoots(S1, sigs1[1:])))
        g_sub5 = ch.send(F.submitRoots(contract_args(stmt0), sigs0))
        gas.append({"operation": f"submitRoots ({N_W} of {N_W} signatures; first-epoch statement)", "gas": g_sub5})
        est = ver.functions.verifyProof(a, b, c, pub).estimate_gas({"from": ch.acct})
        assert ver.functions.verifyProof(a, b, c, pub).call() is True
        gas.append({"operation": "verifyProof (estimate, incl. 21000 base)", "gas": est})
        check("attest with a valid proof against a gateway-forged policy root", ch.reverts(F.attest(fa, fb, fc, fpub)))
        bad = list(pub)
        bad[1] ^= 1
        check("attest with a changed public log root", ch.reverts(F.attest(a, b, c, bad)))
        g_att1 = ch.send(F.attest(a, b, c, pub))
        gas.append({"operation": "attest (roots + nullifier + verify + count)", "gas": g_att1})
        check("replayed proof", ch.reverts(F.attest(a, b, c, pub)))
        check("counter after one attestation (compliant/enrolled)",
              "" if (F.compliant(stmt.epoch).call(), F.enrolled(stmt.epoch).call()) == (1, stmt.enrolment.devices)
              else "wrong count", expect_revert=False)
        for r in gas:
            r["anvil"], r["hardfork"] = ch.version, ch.fork
    finally:
        ch.close()
    for r in gas:
        print(f"{r['operation']:60s} {r['gas']:>9,}")
    assert all(x["as_expected"] for x in checks), checks
    return gas, checks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--classes", type=int, default=10)
    ap.add_argument("--releases", type=int, default=100)
    ap.add_argument("--devices", type=int, default=1000)
    ap.add_argument("--only", choices=["plain", "bound"])
    ap.add_argument("--no-eth", action="store_true")
    a = ap.parse_args()
    zc.ensure_ptau()
    zc.BUILD.mkdir(exist_ok=True)
    cpu = subprocess.run(["node", "-p", "require('os').cpus()[0].model + ' x' + require('os').cpus().length"],
                         capture_output=True, text=True).stdout.strip()
    node_v = subprocess.run(["node", "--version"], capture_output=True, text=True).stdout.strip()
    rows, root_rows, mut_rows, ver_rows, bound = [], [], [], [], None
    for binding in ([a.only == "bound"] if a.only else [False, True]):
        row, root_row, m, v, ctx = run_config(binding, a.classes, a.releases, a.devices, 20, 20, 32, a.reps,
                                              cpu=cpu, node_v=node_v)
        rows.append(row)
        root_rows.append(root_row)
        mut_rows += m
        ver_rows += v
        if binding:
            bound = ctx
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    zc.write(res / "zk_policy_compliance.csv", rows)
    zc.write(res / "zk_policy_roots.csv", root_rows)
    zc.write(res / "zk_policy_mutations.csv", mut_rows)
    zc.write(res / "zk_policy_verifier.csv", ver_rows)
    if bound and not a.no_eth:
        gas, checks = eth_witnessed(*bound)
        zc.write(res / "zk_gas_witnessed.csv", gas)
        zc.write(res / "zk_gas_witnessed_checks.csv", checks)


if __name__ == "__main__":
    main()
