"""Commitment-first migration (paper, RQ2 and Theorem 2): the device side.

Only the *authenticity* of the post-quantum trust anchors is deadline-critical. Before Q-day the
device receives a short commitment, signed with its current (classical) vendor key, to the anchors:
the PQ witness keys and threshold, the operator's log-indexed LMS key, the vendor's PQ key, and the
first epoch e0 of the PQ era (the epoch of the PQ-cosigned checkpoint C*). The commitment is a log
entry: the device accepts it only with an inclusion proof against a checkpoint it trusts, so a
commitment made with a stolen vendor key is as public as any other logged entry. The anchors may follow
at any time, by any route; the device accepts them only if they hash to the commitment, and C* (whose
size is the cut-over size N*) only with k valid cosignatures from the committed PQ witnesses.

The device cannot observe Q-day, so it does not wait for it. Its state machine:

  CLASSICAL --commitment (classical vendor signature)--> COMMITTED --anchors (hash = commitment)--> ANCHORED

* COMMITTED freezes the device: from the moment it accepts the commitment it adopts no checkpoint,
  refreshes no freshness and installs no manifest, because every one of those would rest on classical
  signatures that a quantum adversary may already forge. With a trustworthy clock the freeze may
  instead start at a provisioned date ``freeze_at`` (it must not be later than the earliest date at
  which the deployment assumes Q-day). It also accepts no second commitment: once committed, every
  change goes through the anchors, then through logged, PQ-authenticated policy entries. A commitment
  made with a stolen vendor key therefore freezes or captures the device, but only publicly (it is
  logged and witnessed); recovery from that, or from losing a committed key before the anchors are
  delivered, is out-of-band re-provisioning.
* Anchors are accepted only in COMMITTED state, only if they hash to the commitment and C* has the
  committed epoch, and only if C* carries k valid PQ cosignatures from the committed witnesses.
  Adopting C*: if the trusted checkpoint C_d is older than C*, a consistency proof C_d -> C* is required
  and C* becomes the trusted checkpoint; if C_d is newer (the device kept adopting classical checkpoints
  until it accepted the commitment, or until ``freeze_at``), a consistency proof C* -> C_d is required
  and C_d stays trusted, because it was adopted before the freeze. Algorithm 3's rollback check would
  refuse C* in the second case; this path replaces it. C_d was cosigned by classical witnesses only, and
  a malicious operator may have shown the classical and the PQ witnesses different extensions of C*.
  The device therefore installs nothing on this path until it adopts a checkpoint newer than C_d, which
  needs k PQ cosignatures and a consistency proof from C_d; a fork between the two witness sets then
  costs liveness (the device's view goes stale), not safety. Then the cut-over rule of C3 applies from N* =
  |C*| on: only the committed PQ witnesses count, the operator signs with the committed LMS key from
  e0 on, and manifests need the committed PQ vendor key.

Liveness cost: a device cannot install or refresh between accepting the commitment and receiving the
anchors (experiments.fleet_migration --only frozen measures this interval per delivery strategy).
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass

from ..log.checkpoint import SignedCheckpoint
from ..log.verifier import Witnesses
from ..merkle.tree import verify_consistency
from ..pq.schemes import SignatureScheme
from .firmware import FirmwareDevice, UpdatePackage

COMMIT_TAG = b"lbi-pq-anchor-commitment/v1\n"
COMMIT_VERSION = 1


def _lp(b: bytes) -> bytes:
    return struct.pack(">H", len(b)) + b


@dataclass(frozen=True)
class Anchors:
    """The post-quantum trust anchors (the full migration update minus its classical signature)."""
    witnesses: tuple[tuple[str, SignatureScheme, bytes], ...]  # PQ witnesses: (name, scheme, pk)
    k: int
    operator: tuple[SignatureScheme, bytes]  # log-indexed LMS key, signing epochs >= e0 = C*.epoch
    vendor: tuple[SignatureScheme, bytes]  # PQ vendor key
    cstar: SignedCheckpoint  # C* with its k PQ cosignatures

    def digest(self) -> bytes:
        h = hashlib.sha256(COMMIT_TAG + struct.pack(">BB", self.k, len(self.witnesses)))
        for name, scheme, pk in self.witnesses:
            h.update(_lp(name.encode()) + _lp(scheme.name.encode()) + _lp(pk))
        for scheme, pk in (self.operator, self.vendor):
            h.update(_lp(scheme.name.encode()) + _lp(pk))
        return h.digest()


COMMIT_ENTRY = b"lbi-commit/v1\n"  # log-entry prefix of a commitment


def commitment_body(anchors: Anchors, e0: int | None = None) -> bytes:
    """What the vendor signs with its current, classical key before Q-day (119 B on the wire with
    the 10-B policy encoding of lbi.iot.fleet; this prototype hashes the policy into the digest).
    It names e0, the epoch of C*; the size of C* (N*) is authenticated by C*'s PQ cosignatures."""
    epoch = anchors.cstar.checkpoint.epoch if e0 is None else e0
    return struct.pack(">BQ", COMMIT_VERSION, epoch) + anchors.digest()


def commitment_entry(body: bytes, sig: bytes) -> bytes:
    """The log entry that makes the commitment public."""
    return COMMIT_ENTRY + body + sig


def parse_commitment(body: bytes) -> tuple[int, bytes] | None:
    if len(body) != 1 + 8 + 32 or body[0] != COMMIT_VERSION:
        return None
    (epoch,) = struct.unpack(">Q", body[1:9])
    return epoch, body[9:]


@dataclass
class MigratingDevice:
    """A FirmwareDevice that follows commitment-first migration (state machine in the module doc)."""
    device: FirmwareDevice
    freeze_at: int | None = None  # provisioned freeze date (needs a trustworthy clock); None: freeze on receipt
    state: str = "classical"  # classical | committed | anchored
    committed: tuple[int, bytes] | None = None  # (e0, digest of the anchors)
    committed_at: int | None = None
    pq_confirm_after: int | None = None  # anchored on a kept classical C_d: install only past this epoch

    def frozen(self, now: int | None) -> bool:
        if self.state != "committed":
            return False
        return self.freeze_at is None or (now is not None and now >= self.freeze_at)

    def receive_commitment(self, body: bytes, sig: bytes, index: int, proof: list[bytes],
                           now: int | None = None) -> tuple[bool, str]:
        """Accept a logged commitment: vendor-signed, and included (at ``index``) in the checkpoint the
        device trusts. The device adopts that checkpoint beforehand, e.g. with a routine refresh."""
        if self.state != "classical":
            return False, "a commitment is already held: changes need the committed PQ anchors"
        parsed = parse_commitment(body)
        if parsed is None:
            return False, "malformed commitment"
        d = self.device
        if not d.vendor_scheme.verify(d.vendor_pk, body, sig):
            return False, "commitment not signed by the current vendor key"
        if not d.verifier.check_inclusion(commitment_entry(body, sig), index, proof):
            return False, "commitment not logged in the trusted checkpoint"
        self.state, self.committed, self.committed_at = "committed", parsed, now
        return True, "committed" + ("" if self.freeze_at is not None else "; adoption and installation frozen")

    def install(self, pkg: UpdatePackage, now: int | None = None) -> tuple[bool, str]:
        if self.frozen(now):
            return False, "frozen: waiting for the committed PQ anchors"
        if self.pq_confirm_after is not None:
            v = self.device.verifier
            if pkg.checkpoint is not None:
                ok, why = v.adopt(pkg.checkpoint, pkg.consistency, now)
                if not ok:
                    return False, "checkpoint rejected: " + why
                pkg = UpdatePackage(pkg.signed, pkg.index, pkg.inclusion, pkg.nonrevocation)
            if v.trusted.epoch <= self.pq_confirm_after:
                return False, "kept classical view not yet extended by a PQ-cosigned checkpoint"
            self.pq_confirm_after = None
        return self.device.install(pkg, now)

    def receive_anchors(self, anchors: Anchors, consistency: list[bytes], now: int | None = None
                        ) -> tuple[bool, str]:
        if self.state != "committed":
            return False, "no commitment held" if self.state == "classical" else "already anchored"
        epoch, digest = self.committed
        cp = anchors.cstar.checkpoint
        if cp.epoch != epoch or anchors.digest() != digest:
            return False, "anchors do not match the commitment"
        if not anchors.operator[0].stateful or not anchors.vendor[0].pq or not all(s.pq for _, s, _ in anchors.witnesses):
            return False, "anchors are not post-quantum"
        v, p = self.device.verifier, self.device.verifier.policy
        t = v.trusted
        if t is None or t.epoch < cp.epoch:
            if t is not None and not verify_consistency(t.size, cp.size, t.root, cp.root, consistency):
                return False, "C* is not consistent with the trusted checkpoint"
            keep = False
        elif t.epoch == cp.epoch:
            if t != cp:
                return False, "C* conflicts with the trusted checkpoint"
            keep = True
        else:  # the device adopted later classical checkpoints before the freeze: C* must be their prefix
            if not verify_consistency(cp.size, t.size, cp.root, t.root, consistency):
                return False, "the trusted checkpoint does not extend C*"
            keep = True
        new: Witnesses = {name: (s, pk) for name, s, pk in anchors.witnesses}
        old_state = (p.witnesses, p.k, p.policies, p.policy_tags, p.f, dict(p.witness_e0))
        p.witnesses, p.k, p.policies, p.policy_tags, p.f = new, anchors.k, [], [], None
        for name, (_, pk) in new.items():
            p.witness_e0.setdefault((name, pk), cp.epoch)
        # C* must carry k valid PQ cosignatures from the committed witnesses (no stale-time check: the
        # anchors may arrive long after C* was cosigned; freshness comes from the next adoption)
        saved_age, p.max_age = p.max_age, None
        n_ok = v._count_cosigs(anchors.cstar, None)
        p.max_age = saved_age
        if n_ok < anchors.k:
            p.witnesses, p.k, p.policies, p.policy_tags, p.f, p.witness_e0 = old_state
            return False, f"C* has fewer than k={anchors.k} valid PQ cosignatures"
        p.pq_cutover_size = cp.size
        if (cp.epoch, anchors.operator[1]) not in [(r[0], r[2]) for r in p.rotations + (
                [p.log_rotation] if p.log_rotation else [])]:
            p.log_rotation = (cp.epoch, anchors.operator[0], anchors.operator[1], True)
        if not keep:
            v.trusted, v.trusted_time, v.trusted_pending = cp, v._view_time, None
        self.device.migrate_vendor_key(*anchors.vendor)
        self.state = "anchored"
        if keep and t != cp:
            self.pq_confirm_after = t.epoch
        return True, "anchored" + ("; trusted checkpoint kept (it extends C*)" if keep and t != cp else "")
