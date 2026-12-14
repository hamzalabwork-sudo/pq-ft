"""Patch-compliance proofs against Poseidon roots recomputed from the log and cosigned by witnesses (W10),
the logged enrolment entry and the device-rooted binding (supplement, Sec. ZK)."""
import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from experiments import zk_compliance as zc
from experiments.zk_log_compliance import ORIGIN, World, build_inputs
from lbi.app.firmware import Manifest
from lbi.log.checkpoint import Checkpoint
from lbi.log.verifier import accept_zk_roots
from lbi.pq.schemes import get_scheme
from lbi.zk import babyjub
from lbi.zk.auditor import (Enrolment, ZkAuditor, manifest_leaf, parse_enrolment_entry, parse_manifest_entry,
                            zk_roots)
from lbi.zk.compliance import ComplianceVerifier, js_bundle, nullifier
from lbi.zk.poseidon import poseidon
from lbi.zk.trees import PoseidonMerkleTree, PoseidonSMT

ML = get_scheme("ml-dsa-44")


@pytest.fixture(scope="module")
def world():
    w = World(classes=3, releases=10, devices=8, log_depth=8, dev_depth=8, binding=True, v_min=5)
    stmt, cosigs = w.run()
    return w, stmt, cosigs


# --- primitives -------------------------------------------------------------------------------------
def test_poseidon_matches_circomlibjs_vectors():
    # values from circomlibjs 0.1.7 buildPoseidon()
    assert poseidon([1, 2]) == 7853200120776062878684798364095072458815029376092732009249414926327459813530
    assert poseidon([1, 2, 3]) == 6542985608222806190361240322586112750744169038454362455181422643027100751666
    assert poseidon([1, 2, 3, 4, 5]) == 6183221330272524995739186171720101788151706631170188140075976616310159254464


def test_babyjub_eddsa():
    k = babyjub.keygen(b"device")
    assert babyjub.on_curve(k.pub) and babyjub.mul(babyjub.B8, babyjub.L) == (0, 1)
    sig = babyjub.sign(k, 42)
    assert babyjub.verify(k.pub, 42, sig)
    assert not babyjub.verify(k.pub, 43, sig)
    assert not babyjub.verify(babyjub.keygen(b"other").pub, 42, sig)
    assert not babyjub.verify(k.pub, 42, babyjub.Signature(sig.r8, sig.s + babyjub.L))


def test_smt_root_is_independent_of_insertion_order_and_exclusion_shapes():
    keys = [poseidon([i, 7]) for i in range(20)]
    a, b = PoseidonSMT(), PoseidonSMT()
    for k in keys:
        a.insert(k)
    for k in reversed(keys):
        b.insert(k)
    assert a.root == b.root != 0
    ex = a.exclusion(poseidon([99, 7]), 32)
    assert len(ex.siblings) == 32 and ex.is_old0 in (0, 1)
    with pytest.raises(KeyError):
        a.exclusion(keys[0], 32)
    assert PoseidonSMT().root == 0
    t = PoseidonMerkleTree([1, 2, 3], 4)
    sib, bits = t.path(2)
    cur = 3
    for s, bit in zip(sib, bits):
        cur = poseidon([s, cur] if bit else [cur, s])
    assert cur == t.root


def test_manifest_and_enrolment_entries():
    m = Manifest("sensor-1", 7, bytes(range(32)))
    assert parse_manifest_entry(m.encode() + b"sig") == m
    assert parse_manifest_entry(m.encode().replace(b"\n7\n", b"\n07\n") + b"sig") is None  # non-canonical
    assert parse_manifest_entry(b"lbi-revoke/v1\n" + bytes(32)) is None
    key = ML.keygen(b"fleet")
    e = Enrolment("fleet.example", 3, 12345, 10, 20, True)
    entry = e.entry(ML.sign(key.sk, e.body()))
    assert parse_enrolment_entry(entry)[0] == e
    assert parse_enrolment_entry(entry + b"x") is None
    with pytest.raises(ValueError):
        Enrolment("two words", 0, 0, 0, 20, True)


# --- item 1: roots recomputed from the log -----------------------------------------------------------
def test_auditor_recomputes_the_cosigned_statement(world):
    w, stmt, cosigs = world
    cp = w.log.checkpoints[stmt.epoch].checkpoint
    assert zk_roots(cp, w.log.entries, stmt.log_depth, w.auditor.fleet) == stmt
    assert stmt.manifests == 30 and stmt.revoked == 3 and stmt.enrolment.devices == 8
    # the manifest tree holds the manifest entries in log order, nothing else
    leaves = [manifest_leaf(parse_manifest_entry(e)) for e in w.log.entries if parse_manifest_entry(e)]
    assert PoseidonMerkleTree(leaves, stmt.log_depth).root == stmt.manifest_root
    # entries that do not hash to the checkpoint root are refused
    bad = list(w.log.entries)
    bad[0] = bad[0] + b"!"
    with pytest.raises(ValueError):
        zk_roots(cp, bad, stmt.log_depth, w.auditor.fleet)


def test_revocation_logged_before_the_manifest_still_counts():
    w = World(classes=1, releases=10, devices=2, log_depth=8, dev_depth=8, binding=False, v_min=5)
    sm = w.vendor.sign(w.cls(0), 3, b"img")
    w.log.revoke(sm.revocation_id())  # revoked before it is logged
    a = ZkAuditor(w.auditor.fleet)
    a.extend(list(w.log.entries))
    assert a.revoked_leaves(w.log.size) == []  # no manifest to revoke yet
    w.log.submit(sm.entry())
    a.extend(w.log.entries[a.size:])
    assert a.revoked_leaves(w.log.size) == [manifest_leaf(sm.manifest)]


def test_enrolment_replay_and_forgery_are_ignored(world):
    w, stmt, _ = world
    a = ZkAuditor(w.auditor.fleet)
    a.extend(list(w.log.entries))
    first = a.enrolment(w.log.size)
    old_entry = next(e for e in w.log.entries if parse_enrolment_entry(e))
    forged = Enrolment(w.fleet.name, 9, 1, 1, 8, True)
    a.extend([old_entry, forged.entry(ML.sign(ML.keygen(b"not the fleet").sk, forged.body()))])
    assert a.enrolment(a.size) == first  # a re-logged (replayed) entry and a forged one change nothing
    newer = Enrolment(w.fleet.name, first.epoch + 1, 77, 9, 8, True)
    a.extend([newer.entry(ML.sign(w.fleet.key.sk, newer.body()))])
    assert a.enrolment(a.size) == newer


# --- item 2: witnesses cosign the Poseidon roots (W10), verifiers require k signatures ----------------
def test_honest_witnesses_refuse_wrong_poseidon_roots(world):
    w, stmt, cosigs = world
    assert len(cosigs) == 5
    for field, value in [("manifest_root", stmt.manifest_root ^ 1), ("revocation_root", stmt.revocation_root ^ 1),
                         ("manifests", stmt.manifests + 1),
                         ("enrolment", replace(stmt.enrolment, device_root=stmt.enrolment.device_root ^ 1)),
                         ("enrolment", replace(stmt.enrolment, devices=stmt.enrolment.devices + 100))]:
        bad = replace(stmt, **{field: value})
        got, reasons, _ = w.zk_cosign(bad)
        assert got == [] and all(r.startswith("Poseidon roots do not match the log") for r in reasons), reasons
    # the honest statement is (re-)signed
    got, reasons, _ = w.zk_cosign(stmt)
    assert len(got) == 5, reasons


def test_witness_signs_only_roots_of_checkpoints_it_cosigned(world):
    w, stmt, _ = world
    wit = w.witnesses[0]
    other = replace(stmt, root=bytes(32))
    assert wit.cosign_zk_roots(other, [])[1] == "not a checkpoint this witness cosigned"
    future = replace(stmt, epoch=stmt.epoch + 1)
    assert wit.cosign_zk_roots(future, [])[1] == "not a checkpoint this witness cosigned"
    # a fresh witness with a stateful key and no separate key for Poseidon roots refuses
    lms = get_scheme("lms-m24_h5-w4")
    stateful = replace(wit, scheme=lms, key=lms.keygen(b"x"), zk_key=None, zk_auditor=None)
    assert stateful.cosign_zk_roots(stmt, w.log.entries[:stmt.size])[1] == "no stateless key for Poseidon roots"
    # entries that do not match the checkpoint are refused
    fresh = replace(wit, zk_auditor=None)
    entries = list(w.log.entries[:stmt.size])
    entries[1] += b"x"
    assert fresh.cosign_zk_roots(stmt, entries)[1] == "entries do not match the checkpoint root"


def test_accept_zk_roots_needs_k_valid_signatures(world):
    w, stmt, cosigs = world
    ws = {x.name: (x.scheme, x.key.pk) for x in w.witnesses}
    assert accept_zk_roots(stmt, cosigs, ws, 4, ORIGIN)[0]
    assert not accept_zk_roots(stmt, cosigs[:3], ws, 4)[0]
    assert not accept_zk_roots(stmt, cosigs[:1] * 4, ws, 4)[0]  # duplicates count once
    assert not accept_zk_roots(replace(stmt, manifest_root=stmt.manifest_root ^ 1), cosigs, ws, 4)[0]
    assert not accept_zk_roots(stmt, cosigs, ws, 4, "other.example/log")[0]


def test_verifier_rejects_proofs_against_uncosigned_roots(world):
    """Groth16 is stubbed (always true): the roots, epoch, vMin and nullifier checks alone decide."""
    w, stmt, cosigs = world
    ws = {x.name: (x.scheme, x.key.pk) for x in w.witnesses}
    ver = ComplianceVerifier(ORIGIN, ws, 4, 5, {(True, 8, 8): Path("vkey.json")}, snark_verify=lambda *a: True)
    nf = nullifier(w.fleet.devices[0].secret, stmt.epoch)
    good = [nf, stmt.manifest_root, stmt.enrolment.device_root, stmt.revocation_root, 5, stmt.epoch]
    pub = lambda i, v: [str(v if j == i else x) for j, x in enumerate(good)]
    assert ver.verify(stmt, cosigs, pub(1, stmt.manifest_root ^ 1), {})[1] == \
        "public log root is not the cosigned manifest-tree root"
    assert ver.verify(stmt, cosigs, pub(3, 0), {})[1] == "public revocation root is not the cosigned revocation-SMT root"
    assert ver.verify(stmt, cosigs, pub(2, 0), {})[1] == "public device root is not the cosigned enrolment root"
    assert ver.verify(stmt, cosigs, pub(5, stmt.epoch - 1), {})[1] == "public epoch is not the statement's epoch"
    assert ver.verify(stmt, cosigs, pub(4, 4), {})[1] == "vMin is not the value fixed in advance"
    assert not ver.verify(stmt, cosigs[:3], pub(0, nf), {})[0]
    assert ver.verify(stmt, cosigs, pub(0, nf), {}) == (True, "accepted")
    assert ver.verify(stmt, cosigs, pub(0, nf), {})[1] == "nullifier already counted for this epoch"
    assert ver.rate(stmt) == (1, 8)
    refusing = ComplianceVerifier(ORIGIN, ws, 4, 5, {(True, 8, 8): Path("v")}, snark_verify=lambda *a: False)
    assert refusing.verify(stmt, cosigs, pub(0, nf), {})[1] == "Groth16 proof does not verify"


# --- item 3: device-rooted binding -----------------------------------------------------------------------
def test_device_signs_only_for_its_trusted_epoch(world):
    w, stmt, _ = world
    d = w.fleet.devices[0]
    sig = d.report(stmt.epoch, trusted_epoch=stmt.epoch)
    from lbi.zk.compliance import report_message
    assert babyjub.verify(d.key.pub, report_message(d.installed, stmt.epoch), sig)
    with pytest.raises(ValueError):
        d.report(stmt.epoch + 1, trusted_epoch=stmt.epoch)


def _node_ok() -> bool:
    return shutil.which("node") is not None and (zc.ZK / "node_modules" / "circomlibjs").exists()


@pytest.mark.snark
@pytest.mark.skipif(not _node_ok(), reason="needs node and zk/node_modules")
def test_python_and_circomlibjs_agree(world, tmp_path):
    w, stmt, _ = world
    d = w.fleet.devices[1]
    reports = [(d, d.installed, stmt.epoch, d.report(stmt.epoch, stmt.epoch))]
    bundle = tmp_path / "bundle.json"
    bundle.write_text(json.dumps(js_bundle(w.auditor, stmt, w.fleet, reports)))
    out = json.loads(subprocess.run(["node", "scripts/log_roots.mjs", str(bundle)], cwd=zc.ZK, check=True,
                                    capture_output=True, text=True).stdout)
    assert out["logRoot"] == str(stmt.manifest_root)
    assert out["revRoot"] == str(stmt.revocation_root)
    assert out["devRoot"] == str(stmt.enrolment.device_root)
    assert out["reports"] == [True]
    # the exported Poseidon constants are circomlibjs' own
    js = json.loads((zc.ZK / "node_modules" / "circomlibjs" / "src" / "poseidon_constants.json").read_text())
    mine = json.loads((Path(__file__).parents[1] / "src" / "lbi" / "zk" / "poseidon_constants.json").read_text())
    for t in range(2, 7):
        assert mine["C"][str(t)] == js["C"][t - 2] and mine["M"][str(t)] == js["M"][t - 2]


def _snark_ok() -> bool:
    return _node_ok() and Path(zc.CIRCOM).exists() and zc.PTAU.exists()


@pytest.mark.snark
@pytest.mark.skipif(not _snark_ok(), reason="needs circom, zk/node_modules and the ptau file")
def test_bound_circuit_end_to_end_small(tmp_path, monkeypatch):
    """Small trees: roots from the log agree in Python and JS, the honest proof is accepted by the Python
    verifier with the cosigned roots, every negative case (incl. a manifest the device did not sign) is
    rejected, and a valid proof against an uncosigned root is rejected."""
    from experiments import zk_log_compliance as zl
    monkeypatch.setattr(zc, "BUILD", tmp_path)
    monkeypatch.setattr(zc, "verify_timing", lambda name, runs=3, reps=200: [{"median": 1.0, "min": 1.0, "max": 1.0}] * 3)
    row, roots, muts, ver = zl.run_config(True, 3, 10, 8, 8, 8, 16, 1, v_min=5)
    assert row["roots_js_equal_python"] and row["reports_valid_circomlibjs"]
    assert row["negatives_rejected"] == "10/10" and row["mutations_rejected"] == "11/11"
    assert all(m["rejected"] for m in muts)
    for r in ver[:-1]:
        assert r["accepted"] == r["expected"], r
