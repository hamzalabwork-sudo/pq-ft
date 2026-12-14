"""Witness-cosigned Poseidon roots of a checkpoint (patch-compliance extension, supplement Sec. ZK).

A compliance proof is checked against three Poseidon roots: the manifest tree (logged manifests in
log order), the revocation sparse Merkle tree (logged revocations of logged manifests) and the device
tree (the root of the fleet operator's latest logged enrolment entry). The first two are deterministic
functions of the log entries and the third is read from a logged entry, so all three are functions of
the checkpoint (lbi.zk.auditor.zk_roots). A ``ZkRoots`` statement binds them to one checkpoint
(origin, size, root, epoch). Witnesses recompute it from the entries and sign it only if it matches
and they cosigned that checkpoint (rule W10, witness.py); a verifier of a compliance proof accepts
the public roots only with k valid witness signatures over the statement
(verifier.accept_zk_roots).

Per-class policy (optional). If a policy authority's logged ``lbi-zkpolicy/v1`` entry is in force at
the checkpoint (lbi.zk.auditor), the statement also carries the root of its Poseidon tree of
(class, v_min(class)) leaves, and one more line: ``policy <authority> <epoch> <depth> <classes> <root>``.
Without a policy in force the statement is byte-for-byte the one without this extension.

For an on-chain verifier, witnesses may also sign the same fields as EIP-712 typed data with a
secp256k1 key (lbi.zk.onchain); the ML-DSA signature over ``message()`` stays the off-chain one.

The statement is a separate signed message, not a checkpoint extension line: devices never see it,
so checkpoints, bundles and device costs are unchanged. Witnesses sign it with a stateless key
(their own if stateless, else a separate one), as a stateful witness key signs once per epoch.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass

from .checkpoint import Checkpoint

ZK_ROOTS_HEADER = b"lbi-zkroots/v1\n"


@dataclass(frozen=True)
class EnrolmentInfo:
    """The enrolment in force at the checkpoint (from the fleet operator's logged entry)."""
    fleet: str
    epoch: int  # the fleet's enrolment epoch (strictly increasing in log order)
    device_root: int
    devices: int  # number of enrolled devices: the denominator of a compliance rate
    depth: int
    binding: bool  # leaves commit to a device public key (device-signed reports)


@dataclass(frozen=True)
class PolicyInfo:
    """The per-class policy in force at the checkpoint (from the policy authority's logged entry)."""
    authority: str
    epoch: int  # the authority's policy epoch (strictly increasing in log order)
    depth: int  # depth of the policy tree
    classes: int  # number of (class, v_min) leaves
    root: int  # Poseidon tree of Poseidon(5, class_id, v_min), leaves sorted by class_id


@dataclass(frozen=True)
class ZkRoots:
    origin: str
    size: int
    root: bytes
    epoch: int
    log_depth: int
    manifests: int  # leaves of the manifest tree
    manifest_root: int
    revoked: int  # keys in the revocation SMT
    revocation_root: int
    enrolment: EnrolmentInfo | None
    policy: PolicyInfo | None = None

    def body(self) -> bytes:
        s = (f"{self.origin}\n{self.size}\n{base64.b64encode(self.root).decode()}\nepoch {self.epoch}\n"
             f"manifests {self.log_depth} {self.manifests} {self.manifest_root:064x}\n"
             f"revocations {self.revoked} {self.revocation_root:064x}\n")
        e = self.enrolment
        if e is None:
            s += "enrolment none\n"
        else:
            s += (f"enrolment {e.fleet} {e.epoch} {e.depth} {e.devices} {int(e.binding)} "
                  f"{e.device_root:064x}\n")
        p = self.policy
        if p is not None:
            s += f"policy {p.authority} {p.epoch} {p.depth} {p.classes} {p.root:064x}\n"
        return s.encode()

    def message(self) -> bytes:
        return ZK_ROOTS_HEADER + self.body()

    def is_for(self, cp: Checkpoint) -> bool:
        return (self.origin, self.size, self.root, self.epoch) == (cp.origin, cp.size, cp.root, cp.epoch)

    def diff(self, other: "ZkRoots") -> list[str]:
        """Names of the fields in which two statements differ."""
        return [f for f in self.__dataclass_fields__ if getattr(self, f) != getattr(other, f)]


@dataclass(frozen=True)
class ZkCosignature:
    witness: str
    sig: bytes
