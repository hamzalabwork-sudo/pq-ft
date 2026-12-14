"""Device-side verification policy (what runs on the IoT device).

The device stores one trusted checkpoint. Adopting a newer checkpoint costs:
  * 1 operator signature verification,
  * >= k witness cosignature verifications (the expensive, post-quantum part),
  * 1 hash-only consistency proof from the trusted checkpoint.
Afterwards, checking any number of firmware manifests against the trusted
checkpoint costs only hash-based inclusion proofs. This is the amortisation of
contribution C4: k PQ signature checks once per adopted checkpoint.

Clock model and freshness (P6). The device has a clock that may drift but is
assumed to be within ``max_skew`` of witness time (a real-time clock, or time
taken from a trusted network beacon). The time of a checkpoint view is the
*oldest* of the k verified cosignature times, after discarding cosignatures
that claim a time beyond now + max_skew. As fewer than k of the k verified
cosignatures can come from Byzantine witnesses (f < 2k - n <= k), at least one
honest witness vouched for the view at or after that time: a Byzantine witness
that signs a far-future time cannot keep a device fresh on its own.

Witness-set and threshold changes (tlog.Policy). Every cosignature names the policy the witness
holds in force for the checkpoint's epoch and the policy the checkpoint announces, if any
(checkpoint.cosig_message). A device counts a cosignature only if it names the device's own
policy. It learns a change only by adopting the announcing checkpoint (epoch e0 - 1) together
with the vendor-signed entry (``adopt(..., announce=...)``): k cosignatures of its current
policy must name the entry as announced. From e0 on it counts cosignatures of the new witness
set W' that name the new policy, and needs k' of them. A device therefore walks through the
changes in order, and one that missed a change cannot count honest witnesses' cosignatures of
later checkpoints. This makes the condition of the new policy alone, 2k' - |W'| > f, sufficient:
an honest witness in two quorums of the old policy cosigned the announcement and so never names
the old policy again. Witnesses are identified by (name, scheme, key), so a re-keyed witness
counts as a new one. f is ``TrustPolicy.f``; if it is None, f is fixed at provisioning as the
most the provisioned policy tolerates, 2k - |W| - 1 (at least 0).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from lbi.merkle.tree import verify_consistency, verify_inclusion
from lbi.pq.lms import lms_sig_index
from lbi.pq.schemes import SignatureScheme

from .checkpoint import Checkpoint, PolicyTag, SignedCheckpoint, cosig_message
from .tlog import SuccessionOp, parse_policy_entry, parse_rotation_entry, parse_succession_entry, scheme_by_name
from .zkroots import ZkCosignature, ZkRoots

Witnesses = dict[str, tuple[SignatureScheme, bytes]]  # name -> (scheme, public key)


@dataclass
class TrustPolicy:
    origin: str
    log_scheme: SignatureScheme
    log_pk: bytes
    witnesses: dict[str, tuple[SignatureScheme, bytes]]  # name -> (scheme, public key)
    k: int
    log_indexed: bool = False
    max_age: int | None = None  # freshness bound on cosignature time (censorship detection)
    # C3 re-anchoring: for checkpoints of size >= pq_cutover_size, only cosignatures
    # from quantum-secure witness keys (scheme.pq, incl. hybrids) count towards k.
    # Earlier history stays protected by hash-only consistency/inclusion proofs
    # from a PQ-cosigned checkpoint, so classical signatures on it are never needed.
    pq_cutover_size: int | None = None
    # C3 operator-key migration: (e0, scheme, pk, log_indexed) used for checkpoints of epoch >= e0.
    # log_rotation: provisioned out of band; rotations: learned from logged rotation entries
    # (DeviceVerifier.apply_rotation).
    log_rotation: tuple[int, SignatureScheme, bytes, bool] | None = None
    max_skew: int = 0  # tolerated clock difference between device and witnesses
    rotations: list[tuple[int, SignatureScheme, bytes, bool]] = field(default_factory=list)
    epoch0: int = 0  # first epoch signed by log_pk (the successor's e0 after an origin succession)
    # witness-set/threshold changes learned from logged policy entries (DeviceVerifier.adopt with announce):
    # (e0, witnesses, k) in force for checkpoints of epoch >= e0
    policies: list[tuple[int, Witnesses, int]] = field(default_factory=list)
    # (e0, SHA-256 of the policy entry): the policy that cosignatures of epoch >= e0 must name
    policy_tags: list[tuple[int, bytes]] = field(default_factory=list)
    # Byzantine witnesses every policy change must keep tolerating; None: 2k - n - 1 of the policy in force
    f: int | None = None
    # e0_w per witness key (name, pk): the first epoch a stateful witness key signs, at one-time index
    # e - e0_w. Provisioned witnesses: epoch0; a witness added by a policy entry: that entry's e0.
    witness_e0: dict[tuple[str, bytes], int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, (_, pk) in self.witnesses.items():
            self.witness_e0.setdefault((name, pk), self.epoch0)

    def quorum(self, epoch: int) -> tuple[Witnesses, int]:
        """The witness set and threshold that count for a checkpoint of ``epoch``."""
        cur = (self.witnesses, self.k)
        for e0, ws, k in self.policies:
            if e0 <= epoch:
                cur = (ws, k)
        return cur

    def policy_tag(self, epoch: int) -> bytes | None:
        """The policy entry digest that cosignatures of ``epoch`` must name (None: provisioned)."""
        cur = None
        for e0, h in self.policy_tags:
            if e0 <= epoch:
                cur = h
        return cur

    def tolerated_f(self) -> int:
        """f for policy changes, fixed at provisioning (or by the successor's policy)."""
        return self.f if self.f is not None else max(0, 2 * self.k - len(self.witnesses) - 1)

    def log_key(self, epoch: int) -> tuple[int, SignatureScheme, bytes, bool]:
        cur = (self.epoch0, self.log_scheme, self.log_pk, self.log_indexed)
        for r in ([self.log_rotation] if self.log_rotation is not None else []) + self.rotations:
            if cur[0] <= r[0] <= epoch:
                cur = r
        return cur


@dataclass
class DeviceVerifier:
    policy: TrustPolicy
    trusted: Checkpoint | None = None
    trusted_time: int | None = None  # view time: oldest of the k verified cosignature times
    stats: dict[str, int] = field(default_factory=lambda: {"sig_verifies": 0, "adopted": 0})
    retired: dict[str, bytes] = field(default_factory=dict)  # retired origin -> its succession entry
    trusted_pending: bytes | None = None  # digest of the policy entry the trusted checkpoint announced

    def _count_cosigs(self, scp: SignedCheckpoint, now: int | None, pending: bytes | None = None) -> int:
        good = set()
        times: list[int] = []
        self._view_time = None
        cut = self.policy.pq_cutover_size
        pq_only = cut is not None and scp.checkpoint.size >= cut
        witnesses, k = self.policy.quorum(scp.checkpoint.epoch)
        tag: PolicyTag = (self.policy.policy_tag(scp.checkpoint.epoch), pending)
        for c in scp.cosigs:
            entry = witnesses.get(c.witness)
            if entry is None or c.witness in good:
                continue
            if pq_only and not entry[0].pq:
                continue
            if now is not None and self.policy.max_age is not None:
                if now - c.time > self.policy.max_age:
                    continue  # too old to vouch for freshness
                if c.time > now + self.policy.max_skew:
                    continue  # claims a future time: ignored (Byzantine or broken clock)
            scheme, pk = entry
            if scheme.stateful and lms_sig_index(c.sig) != scp.checkpoint.epoch - self.policy.witness_e0.get(
                    (c.witness, pk), self.policy.epoch0):
                continue  # a stateful witness signs epoch e at one-time index e - e0_w
            self.stats["sig_verifies"] += 1
            if scheme.verify(pk, cosig_message(scp.checkpoint, c.time, tag), c.sig):
                good.add(c.witness)
                times.append(c.time)
                if len(good) >= k:
                    break  # stop early: verifying more costs energy for nothing
        self._view_time = min(times) if times else None
        return len(good)

    def adopt(self, scp: SignedCheckpoint, consistency: list[bytes], now: int | None = None,
              announce: tuple[bytes, int, list[bytes], tuple[SignatureScheme, bytes]] | None = None
              ) -> tuple[bool, str]:
        """Adopt a newer checkpoint. ``announce`` = (entry, index, inclusion proof, vendor key):
        the vendor-signed policy entry that ``scp`` announces for epoch e0 = scp.epoch + 1; the
        device applies it only if k cosignatures of its current policy name it."""
        cp, p = scp.checkpoint, self.policy
        if cp.origin in self.retired:
            return False, "origin retired"
        if cp.origin != p.origin:
            return False, "wrong origin"
        if self.trusted is not None:
            if cp == self.trusted:
                # same checkpoint, possibly with fresher cosignatures (freshness, P6)
                k = p.quorum(cp.epoch)[1]
                if k and self._count_cosigs(scp, now, self.trusted_pending) >= k and self._view_time is not None:
                    self.trusted_time = max(self.trusted_time or self._view_time, self._view_time)
                return True, "already trusted"
            if cp.epoch <= self.trusted.epoch or cp.size < self.trusted.size:
                return False, "not newer than trusted checkpoint (rollback?)"
        change = None
        if announce is not None:
            change, why = self._check_announcement(cp, *announce)
            if change is None:
                return False, why
        ok, why = self._accept(scp, consistency, now, p.log_key(cp.epoch), change[3] if change else None)
        if ok and change is not None:
            e0, new, k_new, digest = change
            p.policies.append((e0, new, k_new))
            p.policy_tags.append((e0, digest))
            for name, (_, pk) in new.items():  # a witness key the entry adds starts at index 0 in epoch e0
                p.witness_e0.setdefault((name, pk), e0)
            return True, "adopted; policy applied"
        return ok, why

    def _check_announcement(self, cp: Checkpoint, entry: bytes, index: int, proof: list[bytes],
                            vendor: tuple[SignatureScheme, bytes]):
        """A logged, vendor-signed witness-set/threshold change (tlog.Policy) announced by ``cp``:
        included in cp, for cp's origin and epoch e0 = cp.epoch + 1, newer than every applied
        change, and with 2k' - |W'| > f for the fixed f. Returns (e0, W', k', digest) or (None, why)."""
        parsed = parse_policy_entry(entry)
        if parsed is None:
            return None, "not a policy entry"
        q, vendor_sig = parsed
        p = self.policy
        if q.origin != p.origin:
            return None, "policy entry for another origin"
        if not verify_inclusion(entry, index, cp.size, proof, cp.root):
            return None, "policy entry not in this checkpoint"
        if q.epoch0 <= max([p.epoch0] + [e0 for e0, _, _ in p.policies]):
            return None, "not newer than the policy in force (replay?)"
        if q.epoch0 != cp.epoch + 1:
            return None, "policy entry not announced by this checkpoint (epoch e0 - 1)"
        new = q.resolve()
        if new is None:
            return None, "malformed policy"
        f = p.tolerated_f()
        if not policy_is_safe(new, q.k, f):
            return None, f"policy violates 2k' - |W'| > f for f={f}"
        self.stats["sig_verifies"] += 1
        if not vendor[0].verify(vendor[1], q.body(), vendor_sig):
            return None, "policy entry not signed by the vendor"
        return (q.epoch0, new, q.k, hashlib.sha256(entry).digest()), ""

    def _accept(self, scp: SignedCheckpoint, consistency: list[bytes], now: int | None,
                log_key: tuple[int, SignatureScheme, bytes, bool], pending: bytes | None = None) -> tuple[bool, str]:
        cp, p = scp.checkpoint, self.policy
        e0, log_scheme, log_pk, indexed = log_key
        # Cheapest checks first (Algorithm 3): index, consistency, cosignatures, operator signature.
        if indexed and lms_sig_index(scp.log_sig) != cp.epoch - e0:
            return False, "one-time-key index != epoch"
        if self.trusted is not None and not verify_consistency(
            self.trusted.size, cp.size, self.trusted.root, cp.root, consistency
        ):
            return False, "inconsistent with trusted checkpoint"
        k = p.quorum(cp.epoch)[1]
        if self._count_cosigs(scp, now, pending) < k:
            return False, f"fewer than k={k} valid, fresh witness cosignatures"
        self.stats["sig_verifies"] += 1
        if not log_scheme.verify(log_pk, cp.log_message(), scp.log_sig):
            return False, "bad log signature"
        self.trusted = cp
        self.trusted_pending = pending
        self.trusted_time = self._view_time
        self.stats["adopted"] += 1
        return True, "adopted"

    def apply_rotation(self, entry: bytes, index: int, proof: list[bytes]) -> tuple[bool, str]:
        """Learn an operator-key rotation from its logged entry (tlog.rotate_key(logged=True)).
        The entry must be included in the trusted checkpoint, and that checkpoint must be the
        announcing one (epoch e0 - 1), which the device adopted under the old key with k
        witness cosignatures."""
        r = parse_rotation_entry(entry)
        if r is None:
            return False, "not a rotation entry"
        e0, name, indexed, pk = r
        t = self.trusted
        if t is None or t.epoch != e0 - 1:
            return False, "rotation must be announced by the trusted checkpoint (epoch e0 - 1)"
        if not verify_inclusion(entry, index, t.size, proof, t.root):
            return False, "rotation entry not in the trusted checkpoint"
        scheme = scheme_by_name(name)
        if scheme is None or (indexed and not scheme.stateful):
            return False, "unknown scheme in rotation entry"
        if all(x[0] != e0 for x in self.policy.rotations):
            self.policy.rotations.append((e0, scheme, pk, indexed))
        return True, "rotation applied"

    def follow_succession(self, scp: SignedCheckpoint, consistency: list[bytes], op: SuccessionOp,
                          vendor: tuple[SignatureScheme, bytes], now: int | None = None) -> tuple[bool, str]:
        """Origin succession: adopt the successor's first checkpoint ``scp`` and apply the
        vendor-signed succession entry it contains (tlog.Succession). The entry must name the
        trusted origin as retired and scp's origin as successor, scp must be the successor's
        epoch e0, include the entry at index base_size, and be adopted like any checkpoint:
        consistent with the trusted checkpoint and cosigned by k of the *current* witnesses,
        but signed by the successor operator key named in the entry. Only then does the device
        switch to the successor's origin, operator key, witness set and k. The retired origin's
        checkpoints are refused from then on, and so is a second succession of it (single use)."""
        cp, parsed = scp.checkpoint, parse_succession_entry(op.entry)
        if parsed is None:
            return False, "not a succession entry"
        s, vendor_sig = parsed
        if s.origin in self.retired:
            return False, "origin already retired (a succession is single use)"
        if s.origin != self.policy.origin or cp.origin != s.successor or cp.epoch != s.epoch0:
            return False, "not the first checkpoint of a successor of the trusted origin"
        if self.trusted is not None and cp.epoch <= self.trusted.epoch:
            return False, "not newer than trusted checkpoint (rollback?)"
        if op.index != s.base_size or not verify_inclusion(op.entry, op.index, cp.size, list(op.inclusion), cp.root):
            return False, "succession entry not logged as the successor's first entry"
        scheme = scheme_by_name(s.scheme)
        witnesses = {n: (scheme_by_name(sn), pk) for n, sn, pk in s.witnesses}
        if scheme is None or (s.log_indexed and not scheme.stateful) or s.k > len(witnesses) or any(
                w[0] is None for w in witnesses.values()):
            return False, "malformed successor policy"
        self.stats["sig_verifies"] += 1
        if not vendor[0].verify(vendor[1], s.body(), vendor_sig):
            return False, "succession entry not signed by the vendor"
        ok, why = self._accept(scp, consistency, now, (s.epoch0, scheme, s.pk, s.log_indexed))
        if not ok:
            return False, why
        p = self.policy
        self.retired[p.origin] = op.entry
        p.origin, p.log_scheme, p.log_pk, p.log_indexed, p.epoch0 = s.successor, scheme, s.pk, s.log_indexed, s.epoch0
        p.log_rotation, p.rotations, p.witnesses, p.k, p.policies, p.policy_tags = None, [], witnesses, s.k, [], []
        for name, (_, pk) in witnesses.items():  # a key carried over keeps its e0_w (its indices are used)
            p.witness_e0.setdefault((name, pk), s.epoch0)
        return True, "succession followed"

    def is_fresh(self, now: int) -> bool:
        """P6: has a witness vouched for the trusted checkpoint within max_age?"""
        if self.policy.max_age is None:
            return True
        return self.trusted_time is not None and now - self.trusted_time <= self.policy.max_age

    def check_inclusion(self, entry: bytes, index: int, proof: list[bytes]) -> bool:
        t = self.trusted
        return t is not None and verify_inclusion(entry, index, t.size, proof, t.root)


def policy_is_safe(new: Witnesses, k_new: int, f: int) -> bool:
    """Theorem 1's condition for a policy (W', k'): 2k' - |W'| > f, with 1 <= k' <= |W'|.
    With policy-bound cosignatures, no condition between the old and the new policy is needed."""
    return 1 <= k_new <= len(new) and 2 * k_new - len(new) > f


def accept_zk_roots(stmt: ZkRoots, cosigs: list[ZkCosignature], witnesses: Witnesses, k: int,
                    origin: str | None = None) -> tuple[bool, str]:
    """Verifier of a compliance proof (supplement Sec. ZK): accept the Poseidon roots of ``stmt`` only
    with k valid signatures over it from distinct witnesses of ``witnesses`` (their keys for Poseidon
    roots: stateless, see zkroots.py). Honest witnesses sign only a statement they recomputed from the
    log for a checkpoint they cosigned (W10), so with f < k Byzantine witnesses the roots are those
    of a checkpoint that an honest witness cosigned. ``witnesses`` and k are the verifier's policy
    for the statement's epoch (e.g. TrustPolicy.quorum(stmt.epoch))."""
    if k < 1:
        return False, "k must be at least 1"
    if origin is not None and stmt.origin != origin:
        return False, "wrong origin"
    good: set[str] = set()
    msg = stmt.message()
    for c in cosigs:
        entry = witnesses.get(c.witness)
        if entry is None or c.witness in good or entry[0].stateful:
            continue
        if entry[0].verify(entry[1], msg, c.sig):
            good.add(c.witness)
            if len(good) >= k:
                return True, "accepted"
    return False, f"fewer than k={k} valid witness signatures over the Poseidon roots"
