"""Patch-compliance proofs: devices, fleet operator, gateway (prover inputs) and verifier.

Statement (circuits zk/circuits/compliance.circom and compliance_bound.circom): for epoch e, the
manifest m = (c, v, d) a device runs is a leaf of the cosigned manifest tree, has v >= vMin, is not
in the cosigned revocation SMT, is for the device's class, and the device is enrolled under the
cosigned device root. Public signals: [nullifier, logRoot, devRoot, revRoot, vMin, epoch], with
nullifier = Poseidon(3, x_dev, e).

Device-rooted binding (compliance_bound.circom). The enrolment leaf also commits to the device's
Baby Jubjub public key A: Poseidon(2, x_dev, c, Ax, Ay). The device signs its installed manifest for
the epoch, M = Poseidon(4, Poseidon(1, c, v, d_hi, d_lo), e), with EdDSA-Poseidon, and the circuit
verifies the signature (circomlib EdDSAPoseidonVerifier) under the enrolled key. A gateway therefore
cannot claim a manifest for a device that the device did not sign for that epoch. The gateway still
knows x_dev (it computes the nullifier), so it can link the device's proofs; the signing key never
leaves the device. A device signs only for the epoch of a checkpoint it adopted (``report``).

Per-class policy (zk/circuits/compliance_policy.circom). The public vMin is replaced by the public
root of the policy tree in force (auditor.Policy: leaves Poseidon(5, class_id, v_min), cosigned in
the ZkRoots statement). The circuit proves membership of Poseidon(5, c, vMinC) for the device's own
(hidden) class c and v >= vMinC. Public signals: [nullifier, logRoot, devRoot, revRoot, policyRoot,
epoch] (still six, so the Groth16 verifier interface is unchanged).

Verifier (``ComplianceVerifier``): accepts a proof only if its public roots and epoch are those of a
ZkRoots statement with k valid witness signatures (log.verifier.accept_zk_roots), vMin is the value
fixed in advance (or, in policy mode, policyRoot is the cosigned root of the configured authority's
policy), the Groth16 proof verifies under the verification key for the statement's leaf
format, and the nullifier was not counted for (epoch, vMin) before. The enrolment count of the
statement is the denominator of the compliance rate.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..app.firmware import Manifest
from ..log.verifier import Witnesses, accept_zk_roots
from ..log.zkroots import ZkCosignature, ZkRoots
from ..pq.schemes import KeyPair, SignatureScheme
from . import babyjub
from .auditor import (TAG_DEVICE, TAG_NF, TAG_REPORT, Enrolment, Policy, ZkAuditor, class_id, manifest_fields,
                      manifest_leaf)
from .poseidon import poseidon
from .trees import PoseidonMerkleTree

ZK_DIR = Path(__file__).resolve().parents[3] / "zk"


def device_leaf(secret: int, cls: int, pub: babyjub.Point | None = None) -> int:
    if pub is None:
        return poseidon([TAG_DEVICE, secret, cls])
    return poseidon([TAG_DEVICE, secret, cls, pub[0], pub[1]])


def nullifier(secret: int, epoch: int) -> int:
    return poseidon([TAG_NF, secret, epoch])


def report_message(m: Manifest, epoch: int) -> int:
    return poseidon([TAG_REPORT, manifest_leaf(m), epoch])


@dataclass
class ZkDevice:
    device_class: str
    secret: int  # x_dev: nullifier secret, shared with the fleet operator and the gateway
    key: babyjub.EdDSAKey | None  # device signing key (bound leaf format); never leaves the device
    installed: Manifest | None = None

    @property
    def leaf(self) -> int:
        return device_leaf(self.secret, class_id(self.device_class), self.key.pub if self.key else None)

    def report(self, epoch: int, trusted_epoch: int) -> babyjub.Signature:
        """Sign (installed manifest, epoch); only for the epoch of the checkpoint the device trusts, so a
        gateway cannot collect signatures for future epochs."""
        if self.key is None or self.installed is None:
            raise ValueError("no signing key or no installed manifest")
        if epoch != trusted_epoch:
            raise ValueError("a device signs reports only for the epoch of its trusted checkpoint")
        return babyjub.sign(self.key, report_message(self.installed, epoch))


@dataclass
class FleetOperator:
    name: str
    scheme: SignatureScheme
    key: KeyPair
    depth: int
    binding: bool
    devices: list[ZkDevice] = field(default_factory=list)
    epoch: int = -1

    def tree(self) -> PoseidonMerkleTree:
        return PoseidonMerkleTree([d.leaf for d in self.devices], self.depth)

    def enrolment_entry(self) -> bytes:
        """The next enrolment entry (device-tree root and number of devices), signed; the operator
        logs it with the log's submit()."""
        self.epoch += 1
        e = Enrolment(self.name, self.epoch, self.tree().root, len(self.devices), self.depth, self.binding)
        return e.entry(self.scheme.sign(self.key.sk, e.body()))


def prover_input(stmt: ZkRoots, auditor: ZkAuditor, fleet: FleetOperator, device_index: int, manifest: Manifest,
                 v_min: int, smt_levels: int, report: babyjub.Signature | None = None,
                 dev_tree: PoseidonMerkleTree | None = None, leaves: list[int] | None = None,
                 pub: babyjub.Point | None = None) -> dict:
    """Circuit input for one device (the gateway's job), against the roots of ``stmt``. The manifest
    and the report are what the gateway claims; nothing here checks the statement (the circuit does).
    ``leaves`` and ``pub`` override the manifest-tree leaves and the device key (negative tests)."""
    dev = fleet.devices[device_index]
    leaf = manifest_leaf(manifest)
    leaves = auditor.manifest_leaves(stmt.size) if leaves is None else leaves
    mt = PoseidonMerkleTree(leaves, stmt.log_depth)
    idx = leaves.index(leaf) if leaf in leaves else 0
    log_sib, log_bits = mt.path(idx)
    dt = dev_tree or fleet.tree()
    dev_sib, dev_bits = dt.path(device_index)
    smt = auditor.revocation_smt(stmt.size)
    ex = smt.exclusion(leaf, smt_levels) if leaf not in smt.items else _found(smt, leaf, smt_levels)
    c, v, dhi, dlo = manifest_fields(manifest)
    inp = {
        "logRoot": mt.root, "devRoot": dt.root, "revRoot": stmt.revocation_root, "vMin": v_min,
        "epoch": stmt.epoch, "devSecret": dev.secret, "devClass": c, "devSiblings": dev_sib,
        "devPathBits": dev_bits, "seq": v, "digest": [dhi, dlo], "logSiblings": log_sib, "logPathBits": log_bits,
        "revSiblings": ex.siblings, "revOldKey": ex.old_key, "revOldValue": ex.old_value, "revIsOld0": ex.is_old0,
    }
    if fleet.binding:
        if report is None or dev.key is None:
            raise ValueError("the bound circuit needs the device's signed report")
        a = pub or dev.key.pub
        inp.update({"devPubAx": a[0], "devPubAy": a[1], "sigR8x": report.r8[0],
                    "sigR8y": report.r8[1], "sigS": report.s})
    return stringify(inp)


def policy_prover_input(stmt: ZkRoots, auditor: ZkAuditor, fleet: FleetOperator, device_index: int,
                        manifest: Manifest, smt_levels: int, report: babyjub.Signature | None = None,
                        policy: Policy | None = None, leaf_class: int | None = None, claim_v_min: int | None = None,
                        **kw) -> dict:
    """Circuit input of the per-class policy circuits: as ``prover_input``, with vMin replaced by the
    policy root and the policy path of the device's class (the circuit hashes the leaf from devClass).
    ``policy`` overrides the logged policy (a forged one); ``leaf_class`` takes the path and v_min of
    another class; ``claim_v_min`` overrides the claimed v_min (negative tests)."""
    inp = prover_input(stmt, auditor, fleet, device_index, manifest, 0, smt_levels, report=report, **kw)
    del inp["vMin"]
    p = policy or auditor.policy(stmt.size)
    if p is None:
        raise ValueError("no policy in force at this checkpoint")
    cls = class_id(fleet.devices[device_index].device_class) if leaf_class is None else leaf_class
    ids = [c for c, _, _ in p.leaves()]
    v_min, sib, bits = p.path(cls if cls in ids else ids[0])
    inp.update({"policyRoot": p.tree().root, "vMinC": v_min if claim_v_min is None else claim_v_min,
                "policySiblings": sib, "policyPathBits": bits})
    return stringify(inp)


def js_bundle(auditor: ZkAuditor, stmt: ZkRoots, fleet: FleetOperator,
              reports: list[tuple[ZkDevice, Manifest, int, babyjub.Signature]] = ()) -> dict:
    """What zk/scripts/log_roots.mjs and log_bench.mjs recompute the roots from (circomlibjs)."""
    from .auditor import parse_manifest_entry
    def fields(enc: bytes) -> list[int]:
        return list(manifest_fields(parse_manifest_entry(enc)))
    devs = [[d.secret, class_id(d.device_class)] + ([d.key.pub[0], d.key.pub[1]] if fleet.binding else [])
            for d in fleet.devices]
    pol = auditor.policy(stmt.size) if stmt.policy is not None else None
    return stringify({
        "logDepth": stmt.log_depth, "devDepth": fleet.depth,
        **({"policyDepth": pol.depth, "policy": [[c, v] for c, v, _ in pol.leaves()]} if pol else {}),
        "manifests": [fields(enc) for i, _, enc in auditor.manifests if i < stmt.size],
        "revoked": [fields(enc) for enc in auditor.revoked_manifests(stmt.size).values()],
        "devices": devs,
        "roots": {"logRoot": stmt.manifest_root, "revRoot": stmt.revocation_root,
                  "devRoot": stmt.enrolment.device_root if stmt.enrolment else 0,
                  **({"policyRoot": stmt.policy.root} if pol else {})},
        "reports": [{"A": list(d.key.pub), "R8": list(sig.r8), "S": sig.s, "manifest": list(manifest_fields(m)),
                     "epoch": e} for d, m, e, sig in reports],
    })


def _found(smt, leaf: int, levels: int):
    """For a revoked manifest (negative test): an exclusion-shaped input that the circuit must reject."""
    others = {k: v for k, v in smt.items.items() if k != leaf}
    from .trees import PoseidonSMT
    return PoseidonSMT(others).exclusion(leaf, levels)


def stringify(o):
    if isinstance(o, dict):
        return {k: stringify(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [stringify(v) for v in o]
    if isinstance(o, bool):
        return str(int(o))
    return str(o) if isinstance(o, int) else o


# --- snarkjs (node) ---------------------------------------------------------------------------------------
def groth16_verify(vkey: Path, public: list[str], proof: dict) -> bool:
    """Groth16 verification with snarkjs (zk/scripts/verify_proof.mjs)."""
    r = subprocess.run(["node", str(ZK_DIR / "scripts" / "verify_proof.mjs"), str(vkey)], cwd=ZK_DIR,
                       input=json.dumps({"public": public, "proof": proof}), capture_output=True, text=True,
                       timeout=120)
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    return r.stdout.strip() == "true"


@dataclass
class ComplianceVerifier:
    origin: str
    witnesses: Witnesses  # witness name -> (scheme, key for Poseidon roots)
    k: int
    v_min: int | None  # fixed in advance (None in policy mode)
    # (binding, log depth, device depth) -> verification key; in policy mode
    # (binding, log depth, device depth, policy depth)
    vkeys: dict[tuple, Path]
    snark_verify: Callable[[Path, list[str], dict], bool] = groth16_verify
    counted: dict[tuple[int, int], set[int]] = field(default_factory=dict)  # (epoch, vMin | policyRoot) -> nfs
    policy_authority: str | None = None  # policy mode: public signal 4 is this authority's cosigned policy root

    def verify(self, stmt: ZkRoots, cosigs: list[ZkCosignature], public: list[str], proof: dict,
               count: bool = True) -> tuple[bool, str]:
        ok, why = accept_zk_roots(stmt, cosigs, self.witnesses, self.k, self.origin)
        if not ok:
            return False, why
        e = stmt.enrolment
        if e is None:
            return False, "no enrolment in force at this checkpoint"
        if len(public) != 6:
            return False, "expected six public signals"
        nf, log_root, dev_root, rev_root, v_min, epoch = (int(x) for x in public)
        if log_root != stmt.manifest_root:
            return False, "public log root is not the cosigned manifest-tree root"
        if rev_root != stmt.revocation_root:
            return False, "public revocation root is not the cosigned revocation-SMT root"
        if dev_root != e.device_root:
            return False, "public device root is not the cosigned enrolment root"
        if epoch != stmt.epoch:
            return False, "public epoch is not the statement's epoch"
        p = stmt.policy
        if self.policy_authority is not None:
            if p is None or p.authority != self.policy_authority:
                return False, "no policy of the expected authority in force at this checkpoint"
            if v_min != p.root:
                return False, "public policy root is not the cosigned policy root"
            vkey = self.vkeys.get((e.binding, stmt.log_depth, e.depth, p.depth))
        else:
            if v_min != self.v_min:
                return False, "vMin is not the value fixed in advance"
            vkey = self.vkeys.get((e.binding, stmt.log_depth, e.depth))
        if vkey is None:
            return False, "no verification key for this leaf format and tree depths"
        if not self.snark_verify(vkey, [str(x) for x in public], proof):
            return False, "Groth16 proof does not verify"
        seen = self.counted.setdefault((epoch, v_min), set())
        if nf in seen:
            return False, "nullifier already counted for this epoch"
        if count:
            seen.add(nf)
        return True, "accepted"

    def rate(self, stmt: ZkRoots) -> tuple[int, int]:
        """(compliant devices counted, enrolled devices) for the statement's epoch and vMin (or policy)."""
        e = stmt.enrolment
        key = stmt.policy.root if self.policy_authority is not None and stmt.policy else self.v_min
        return len(self.counted.get((stmt.epoch, key), ())), (e.devices if e else 0)
