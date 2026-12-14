"""Patch-compliance proofs against Poseidon roots recomputed from a running PQ-FT log and cosigned
by witnesses, with and without device-rooted binding.

    python -m experiments.zk_log_compliance [--reps 10] [--classes 10] [--releases 100] [--devices 1000]

A PQ-FT log (log-indexed LMS operator key, five ML-DSA-44 witnesses, k = 4, ML-DSA-44 vendor and fleet
operator) logs `classes` x `releases` vendor-signed manifests over two epochs, revocation entries for
every release whose sequence number ends in 9 (seq % 10 == 9), and one enrolment entry of the fleet
operator (device-tree root and number of devices). For each checkpoint the operator proposes the
Poseidon roots (lbi.zk.auditor), and every witness recomputes them from the entries and signs them
(rule W10) after cosigning the checkpoint. An auditor recomputes them from scratch from the entries of
the verified checkpoint (zk_roots) and must get the same statement.

Two fleets are run on identical logs: "plain" (enrolment leaves Poseidon(2, x, c); circuit
compliance.circom, as before) and "bound" (leaves Poseidon(2, x, c, Ax, Ay) with a Baby Jubjub
device key; circuit compliance_bound.circom verifies the device's EdDSA-Poseidon signature on
(manifest, epoch)). For each, the gateway builds circuit inputs for the last checkpoint (Python),
zk/scripts/log_bench.mjs recomputes the three roots with circomlibjs and checks that they equal
Python's, proves (median of REPS after one warm-up), runs negative tests and witness-mutation tests;
verification is timed in three fresh processes of 200 calls each (as zk_compliance.py). Finally the
Python verifier (lbi.zk.compliance.ComplianceVerifier) must accept the honest proof with the cosigned
roots and reject: a replay (nullifier), a valid Groth16 proof against an uncosigned manifest root (a
gateway-built tree with an extra manifest), a statement with only k - 1 witness signatures, and a
statement whose roots an honest witness refused.

Writes results/zk_log_compliance.csv (per circuit), results/zk_log_roots.csv (log, roots, auditor and
witness recomputation times; pure Python), results/zk_log_mutations.csv and results/zk_log_verifier.csv.
Compiles with circom --O2 and uses the same powers-of-tau file and phase-2 procedure as zk_compliance.py.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

from experiments import zk_compliance as zc
from lbi.app.firmware import SignedManifest, Vendor
from lbi.log.checkpoint import SignedCheckpoint
from lbi.log.tlog import TransparencyLog
from lbi.log.witness import Witness
from lbi.log.zkroots import ZkCosignature, ZkRoots
from lbi.merkle.sparse import SparseMerkleTree
from lbi.pq.schemes import get_scheme
from lbi.zk import babyjub
from lbi.zk.auditor import Policy, ZkAuditor, manifest_leaf, zk_roots
from lbi.zk.compliance import (ComplianceVerifier, FleetOperator, ZkDevice, groth16_verify, js_bundle,
                               prover_input, stringify)

ROOT = zc.ROOT
ML = get_scheme("ml-dsa-44")
OP = get_scheme("lms-m24_h5-w4")
ORIGIN, FLEET, AUTHORITY = "vendor.example/fw-log", "fleet.example", "vendor.example"
N_W, K = 5, 4
V_MIN = 50


def _secret(i: int) -> int:
    return int.from_bytes(hashlib.sha256(b"dev-secret-%d" % i).digest()[:16], "big")


@dataclass
class World:
    classes: int
    releases: int
    devices: int
    log_depth: int
    dev_depth: int
    binding: bool
    v_min: int = V_MIN
    policy: dict[int, int] | None = None  # per-class policy (class index -> v_min), logged by the vendor
    policy_depth: int = 8
    log: TransparencyLog = field(init=False)
    witnesses: list[Witness] = field(init=False)
    vendor: Vendor = field(init=False)
    fleet: FleetOperator = field(init=False)
    auditor: ZkAuditor = field(init=False)  # the operator's own recomputation (proposals)
    released: dict[tuple[int, int], SignedManifest] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    statements: dict[int, tuple[ZkRoots, list[ZkCosignature]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        op_key = OP.keygen(b"zk-operator")
        self.log = TransparencyLog(ORIGIN, OP, op_key, log_indexed=True)
        self.log.revocations = SparseMerkleTree()
        self.log.set_promise_key(ML, ML.keygen(b"zk-promise"))
        fleet_key = ML.keygen(b"zk-fleet")
        fleet = (FLEET, ML, fleet_key.pk)
        vendor_key = ML.keygen(b"zk-vendor")
        authority = (AUTHORITY, ML, vendor_key.pk) if self.policy is not None else None
        self.witnesses = [Witness(f"w{i}", ML, ML.keygen(b"zk-w%d" % i), OP, op_key.pk, ORIGIN, log_indexed=True,
                                  fleet=fleet, zk_policy=authority) for i in range(N_W)]
        self.vendor = Vendor(ML, vendor_key)
        self.fleet = FleetOperator(FLEET, ML, fleet_key, self.dev_depth, self.binding)
        for i in range(self.devices):
            key = babyjub.keygen(b"dev-%d" % i) if self.binding else None
            self.fleet.devices.append(ZkDevice(self.cls(i % self.classes), _secret(i), key))
        self.auditor = ZkAuditor(fleet, authority)

    @staticmethod
    def cls(c: int) -> str:
        return f"sensor-{c}"

    def policy_entry(self, epoch: int = 0) -> bytes:
        """The vendor's signed per-class policy entry (lbi-zkpolicy/v1)."""
        p = Policy(AUTHORITY, epoch, self.policy_depth, tuple((self.cls(c), v) for c, v in sorted(self.policy.items())))
        return p.entry(self.vendor.scheme.sign(self.vendor.key.sk, p.body()))

    def release(self, c: int, seq: int) -> SignedManifest:
        sm = self.vendor.sign(self.cls(c), seq, b"image %d/%d" % (c, seq))
        self.log.submit(sm.entry())
        self.released[(c, seq)] = sm
        return sm

    def publish(self, now: int) -> SignedCheckpoint:
        scp = self.log.checkpoint()
        for w in self.witnesses:
            old = w.last.checkpoint.size if w.last else 0
            new = scp.checkpoint.size
            cs, why = w.cosign(scp, self.log.consistency_proof(old, new), now, self.log.revocation_delta(old, new))
            assert cs is not None, why
            scp.cosigs.append(cs)
        return scp

    def propose(self, scp: SignedCheckpoint) -> ZkRoots:
        self.auditor.extend(self.log.entries[self.auditor.size:scp.checkpoint.size])
        return self.auditor.roots(scp.checkpoint, self.log_depth)

    def zk_cosign(self, stmt: ZkRoots, witnesses=None) -> tuple[list[ZkCosignature], list[str], list[float]]:
        cosigs, reasons, secs = [], [], []
        for w in witnesses if witnesses is not None else self.witnesses:
            have = w.zk_auditor.size if w.zk_auditor is not None else 0
            t0 = time.perf_counter()
            c, why = w.cosign_zk_roots(stmt, self.log.entries[have:stmt.size])
            secs.append(time.perf_counter() - t0)
            reasons.append(why)
            if c is not None:
                cosigs.append(c)
        return cosigs, reasons, secs

    def run(self) -> tuple[ZkRoots, list[ZkCosignature]]:
        """Two epochs: first half of the releases and the enrolment; then the second half and revocations."""
        half = self.releases // 2
        for seq in range(1, half + 1):
            for c in range(self.classes):
                self.release(c, seq)
        self.log.submit(self.fleet.enrolment_entry())
        if self.policy is not None:
            self.log.submit(self.policy_entry())
        scp0 = self.publish(now=1)
        stmt0 = self.propose(scp0)
        cos0, why0, secs0 = self.zk_cosign(stmt0)
        assert len(cos0) == N_W, why0
        for seq in range(half + 1, self.releases + 1):
            for c in range(self.classes):
                self.release(c, seq)
        for (c, seq), sm in sorted(self.released.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            if seq % 10 == 9:
                self.log.revoke(sm.revocation_id())
        scp1 = self.publish(now=2)
        t0 = time.perf_counter()
        stmt1 = self.propose(scp1)
        self.timings["operator_incremental_s"] = time.perf_counter() - t0
        cos1, why1, secs1 = self.zk_cosign(stmt1)
        assert len(cos1) == N_W, why1
        self.timings["witness_epoch0_s"] = sum(secs0) / len(secs0)
        self.timings["witness_epoch1_s"] = sum(secs1) / len(secs1)
        t0 = time.perf_counter()
        fresh = zk_roots(scp1.checkpoint, self.log.entries, self.log_depth, self.auditor.fleet,
                         self.auditor.policy_authority)
        self.timings["auditor_from_scratch_s"] = time.perf_counter() - t0
        assert fresh == stmt1, fresh.diff(stmt1)
        self.statements = {stmt0.epoch: (stmt0, cos0), stmt1.epoch: (stmt1, cos1)}
        for d in self.fleet.devices:  # every device runs the newest release of its class
            d.installed = self.released[(self._class_index(d), self.releases)].manifest
        return stmt1, cos1

    def _class_index(self, d: ZkDevice) -> int:
        return int(d.device_class.split("-")[1])


def _report(w: World, d: ZkDevice, m, epoch: int):
    """The device's signed report for (m, epoch); m need not be what it runs (negative tests)."""
    dd = copy.copy(d)
    dd.installed = m
    return dd.report(epoch, trusted_epoch=epoch)


def build_inputs(w: World, stmt: ZkRoots, smt_levels: int) -> dict:
    """The gateway's inputs: honest, negatives and an isOld0 = 1 case, plus mutation lists."""
    e, R = stmt.epoch, w.releases
    smt = w.auditor.revocation_smt(stmt.size)
    revoked = set(smt.items)
    reports: list = []

    def inp(dev_i: int, m, v_min=None, report_m=None, report_epoch=None, signer=None, **kw):
        d = w.fleet.devices[dev_i]
        sig = None
        if w.binding:
            sd = w.fleet.devices[signer] if signer is not None else d
            sig = _report(w, sd, report_m or m, e if report_epoch is None else report_epoch)
            reports.append((sd, report_m or m, e if report_epoch is None else report_epoch, sig))
        return prover_input(stmt, w.auditor, w.fleet, dev_i, m, w.v_min if v_min is None else v_min, smt_levels,
                            report=sig, **kw)

    # honest: a device whose newest release has a non-revocation proof ending at a leaf (isOld0 = 0)
    target = None
    for i in range(w.classes):
        m = w.released[(i, R)].manifest
        if smt.exclusion(manifest_leaf(m), smt_levels).is_old0 == 0:
            target = i
            break
    c = 0 if target is None else target  # small test logs may have no isOld0 = 0 case
    newest = w.released[(c, R)].manifest
    rev_m = w.released[(c, R - 1)].manifest if (R - 1) % 10 == 9 else None
    assert rev_m is not None and manifest_leaf(rev_m) in revoked
    other_dev = c + 1 if c + 1 < w.classes else c - 1  # a device of another class
    same_class_dev = c + w.classes  # another device of class c
    honest = inp(c, newest)
    fake = replace(newest, image_digest=bytes([newest.image_digest[0] ^ 1]) + newest.image_digest[1:])
    negatives = [
        {"test": "revoked manifest", "input": inp(c, rev_m)},
        {"test": "version below vMin", "input": inp(c, newest, v_min=R + 1)},
        {"test": "manifest of another class", "input": inp(other_dev, newest)},
        {"test": "manifest not in log", "input": inp(c, fake)},
    ]
    if w.binding:
        older = w.released[(c, R - 2)].manifest  # compliant (seq % 10 == 8, >= vMin), not what the device signed
        gw_key = babyjub.keygen(b"gateway")
        gsig = babyjub.sign(gw_key, babyjub_msg(older, e))
        neg_gw = prover_input(stmt, w.auditor, w.fleet, c, older, w.v_min, smt_levels, report=gsig, pub=gw_key.pub)
        negatives += [
            {"test": "manifest the device did not sign", "input": inp(c, older, report_m=newest)},
            {"test": "report signed by another enrolled device", "input": inp(c, newest, signer=same_class_dev)},
            {"test": "report signed for another epoch", "input": inp(c, newest, report_epoch=e - 1)},
            {"test": "gateway's own key in place of the device key", "input": neg_gw},
        ]
    # isOld0 = 1: a compliant manifest (not revoked, seq >= vMin) whose exclusion ends at an empty slot
    iso = None
    for seq in range(R, w.v_min - 1, -1):
        for i in range(w.classes):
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
                 "main.revOldKey", "main.seq"]
    if w.binding:
        mutations += ["main.sigS", "main.sigR8x", "main.sigR8y", "main.devPubAx", "main.devPubAy"]
    b = js_bundle(w.auditor, stmt, w.fleet, reports)
    b.update({"honest": honest, "negatives": negatives, "isOld0": iso, "mutations": mutations,
              "target": {"class": c, "device": c, "seq": R,
                         "smtDepthUsed": smt.exclusion(manifest_leaf(newest), smt_levels).depth_used}})
    return b


def babyjub_msg(m, epoch: int) -> int:
    from lbi.zk.compliance import report_message
    return report_message(m, epoch)


def circuit_body(binding: bool, log_depth: int, dev_depth: int, smt_levels: int) -> str:
    f, t = ("compliance_bound.circom", "ComplianceBound") if binding else ("compliance.circom", "Compliance")
    inc = Path(os.path.relpath(zc.ZK / "circuits" / f, zc.BUILD / "main")).as_posix()
    return (f'include "{inc}";\ncomponent main {{public [logRoot, devRoot, revRoot, vMin, epoch]}} = '
            f'{t}({log_depth}, {dev_depth}, {smt_levels}, {zc.SEQ_BITS});')


def verifier_checks(w: World, stmt: ZkRoots, cosigs: list[ZkCosignature], name: str, smt_levels: int) -> list[dict]:
    """The Python verifier on real proofs: honest accepted, replay, uncosigned root, k-1 signatures,
    and a statement with a wrong root refused by every honest witness."""
    vkey = zc.BUILD / f"{name}_vkey.json"
    ver = ComplianceVerifier(ORIGIN, {x.name: (x.scheme, x.key.pk) for x in w.witnesses}, K, w.v_min,
                             {(w.binding, w.log_depth, w.dev_depth): vkey})
    proof = json.loads((zc.BUILD / f"{name}_proof.json").read_text())
    public = json.loads((zc.BUILD / f"{name}_public.json").read_text())
    rows = []

    def row(test, ok, why, expect):
        rows.append({"circuit": name, "test": test, "accepted": ok, "expected": expect, "reason": why})

    ok, why = ver.verify(stmt, cosigs, public, proof)
    row("honest proof, cosigned roots", ok, why, True)
    ok, why = ver.verify(stmt, cosigs, public, proof)
    row("same proof again (nullifier replay)", ok, why, False)
    ok, why = ver.verify(stmt, cosigs[:K - 1], public, proof)
    row(f"statement with k-1={K - 1} witness signatures", ok, why, False)
    # a gateway-built manifest tree with one extra (unlogged) manifest: a valid proof, uncosigned root
    c = int(w.fleet.devices[0].device_class.split("-")[1])
    m = w.released[(c, w.releases)].manifest
    fake = replace(m, seq=w.releases + 1)
    leaves = w.auditor.manifest_leaves(stmt.size) + [manifest_leaf(fake)]
    sig = None
    if w.binding:
        sig = _report(w, w.fleet.devices[0], fake, stmt.epoch)
    inp = prover_input(stmt, w.auditor, w.fleet, 0, fake, w.v_min, smt_levels, report=sig, leaves=leaves)
    tmp_in, tmp_out = zc.BUILD / f"{name}_uncosigned_input.json", zc.BUILD / f"{name}_uncosigned_proof.json"
    tmp_in.write_text(json.dumps(inp))
    zc.sh("node", "scripts/prove.mjs", str(zc.BUILD / f"{name}_js" / f"{name}.wasm"), str(zc.BUILD / f"{name}.zkey"),
          str(tmp_in), str(tmp_out))
    po = json.loads(tmp_out.read_text())
    groth_ok = groth16_verify(vkey, po["public"], po["proof"])
    ok, why = ver.verify(stmt, cosigs, po["public"], po["proof"])
    row(f"valid Groth16 proof (snarkjs: {groth_ok}) against an uncosigned manifest root", ok, why, False)
    # an operator proposing a wrong Poseidon root: honest witnesses refuse, so it gathers no signatures
    bad = replace(stmt, manifest_root=int(po["public"][1]))
    bad_cos, reasons, _ = w.zk_cosign(bad)
    rows.append({"circuit": name, "test": "operator proposes the uncosigned manifest root to the witnesses",
                 "accepted": len(bad_cos) > 0, "expected": False, "reason": "; ".join(sorted(set(reasons)))})
    ok, why = ver.verify(bad, bad_cos, po["public"], po["proof"])
    row("proof against that root with the witnesses' (absent) signatures", ok, why, False)
    count, enrolled = ver.rate(stmt)
    rows.append({"circuit": name, "test": "compliance count / enrolled devices", "accepted": f"{count}/{enrolled}",
                 "expected": f"1/{len(w.fleet.devices)}", "reason": ""})
    return rows


def run_config(binding: bool, classes: int, releases: int, devices: int, log_depth: int, dev_depth: int,
               smt_levels: int, reps: int, v_min: int = V_MIN, cpu: str = "", node_v: str = ""):
    """One fleet ("plain" or "bound") end to end; returns (circuit row, roots row, mutation rows, verifier rows)."""
    mut_rows: list[dict] = []
    label = "bound" if binding else "plain"
    t0 = time.perf_counter()
    w = World(classes, releases, devices, log_depth, dev_depth, binding, v_min)
    setup_world_s = time.perf_counter() - t0
    stmt, cosigs = w.run()
    b = build_inputs(w, stmt, smt_levels)
    name = f"logc_{label}_l{log_depth}_s{smt_levels}"
    bundle = zc.BUILD / f"{name}_bundle.json"
    bundle.write_text(json.dumps(b))
    root_row = {
        "fleet": label, "log_entries": stmt.size, "epoch": stmt.epoch, "manifests": stmt.manifests,
        "revocation_entries": len(w.log.revocation_ops), "revoked_in_smt": stmt.revoked,
        "enrolled_devices": stmt.enrolment.devices, "log_depth": log_depth, "dev_depth": dev_depth,
        "manifest_root": str(stmt.manifest_root), "revocation_root": str(stmt.revocation_root),
        "device_root": str(stmt.enrolment.device_root), "statement_bytes": len(stmt.message()),
        "witness_sig_bytes": len(cosigs[0].sig), "zk_cosigs": len(cosigs),
        "witness_recompute_epoch0_s": round(w.timings["witness_epoch0_s"], 3),
        "witness_recompute_epoch1_s": round(w.timings["witness_epoch1_s"], 3),
        "operator_incremental_s": round(w.timings["operator_incremental_s"], 3),
        "auditor_from_scratch_s": round(w.timings["auditor_from_scratch_s"], 3),
        "world_setup_s": round(setup_world_s, 2), "impl": "pure Python (lbi.zk)",
    }
    print(root_row)
    r1cs = zc.compile_main(name, circuit_body(binding, log_depth, dev_depth, smt_levels))
    n = zc.constraints(r1cs)
    setup_s = zc.setup(name)
    out = zc.BUILD / f"{name}_bench.json"
    print(zc.sh("node", "scripts/log_bench.mjs", str(zc.BUILD), name, str(bundle), str(reps), str(out),
                timeout=7200).splitlines()[-1])
    r = json.loads(out.read_text())
    neg = r["negatives"]
    o = r["isOld0One"]
    assert r["rootsAgree"] and all(r["reportsValid"]), (r["rootsAgree"], r["reportsValid"])
    assert all(t["rejected"] for t in neg), neg
    assert r["honestWitnessCheck"] and all(t["rejected"] for t in r["witnessMutations"]), r["witnessMutations"]
    for t in r["witnessMutations"]:
        mut_rows.append({"circuit": name, "witness": f"honest (isOld0={b['honest']['revIsOld0']})", **{k: t[k] for k in (
            "signal", "mutation", "r1csCheck", "proofVerifies", "rejected", "failedAt")}})
    if o:
        assert o["honestWitnessCheck"] and o["honestProofVerifies"] and all(t["rejected"] for t in o["mutations"]), o
        for t in o["mutations"]:
            mut_rows.append({"circuit": name, "witness": "isOld0=1", **{k: t[k] for k in (
                "signal", "mutation", "r1csCheck", "proofVerifies", "rejected", "failedAt")}})
    vt = zc.verify_timing(name)
    vmed = sorted(x["median"] for x in vt)[1]
    row = {
        "circuit": label, "template": "ComplianceBound" if binding else "Compliance", "log_depth": log_depth,
        "dev_depth": dev_depth, "smt_levels": smt_levels, "circom_opt": zc.CIRCOM_OPT, "constraints": n,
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
                                     "verify_ms_3proc_median_of_medians", "negatives_rejected")})
    ver_rows = verifier_checks(w, stmt, cosigs, name, smt_levels)
    for x in ver_rows:
        print(x)
    return row, root_row, mut_rows, ver_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--classes", type=int, default=10)
    ap.add_argument("--releases", type=int, default=100)
    ap.add_argument("--devices", type=int, default=1000)
    ap.add_argument("--log-depth", type=int, default=20)
    ap.add_argument("--dev-depth", type=int, default=20)
    ap.add_argument("--smt-levels", type=int, default=32)
    ap.add_argument("--only", choices=["plain", "bound"])
    a = ap.parse_args()
    zc.ensure_ptau()
    zc.BUILD.mkdir(exist_ok=True)
    cpu = subprocess.run(["node", "-p", "require('os').cpus()[0].model + ' x' + require('os').cpus().length"],
                         capture_output=True, text=True).stdout.strip()
    node_v = subprocess.run(["node", "--version"], capture_output=True, text=True).stdout.strip()
    rows, root_rows, mut_rows, ver_rows = [], [], [], []
    for binding in ([a.only == "bound"] if a.only else [False, True]):
        row, root_row, m, v = run_config(binding, a.classes, a.releases, a.devices, a.log_depth, a.dev_depth,
                                         a.smt_levels, a.reps, cpu=cpu, node_v=node_v)
        rows.append(row)
        root_rows.append(root_row)
        mut_rows += m
        ver_rows += v
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    zc.write(res / "zk_log_compliance.csv", rows)
    zc.write(res / "zk_log_roots.csv", root_rows)
    zc.write(res / "zk_log_mutations.csv", mut_rows)
    zc.write(res / "zk_log_verifier.csv", ver_rows)


if __name__ == "__main__":
    main()
