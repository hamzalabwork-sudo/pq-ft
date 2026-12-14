"""Witnesses: cosign checkpoints only if they extend everything previously seen.

Witness rules (all must hold to cosign):
  W1  the operator signature over the checkpoint is valid;
  W2  if the log is log-indexed (C2): the operator's one-time-key index equals
      the checkpoint epoch;
  W3  the epoch is not older than the last cosigned epoch;
  W4  at most ONE checkpoint per epoch is ever cosigned — a second, different
      operator-signed checkpoint for a seen epoch is kept as *evidence*
      (equivocation, or under C2 equivalently one-time-key reuse);
  W5  a newer epoch must have a larger tree and a valid consistency proof from
      the last cosigned checkpoint;
  W6  if the checkpoint carries a revocation root: it evolves from the last
      cosigned revocation root by insertions only, each inserted key being a
      revocation entry logged since the last cosigned checkpoint (add-only
      revocation; an operator cannot un-revoke an image). Complete W6
      (``complete_w6``): the witness is also handed the new entries (tlog.EntryAudit),
      recomputes the new root from the compact range of its last cosigned tree, and
      checks that every revocation entry among them was inserted, so a logged
      revocation cannot be left out of the root either.

A stateful (LMS) witness key signs each epoch once, at one-time index e - e0_w, where
e0_w (``key_epoch0``) is the first epoch the key signs: the provisioned first epoch for an
initial witness, and e0 of the policy entry that adds it for a witness added later (``join``).
It re-serves that cosignature for repeated requests instead of re-signing it with a fresh
time (which would reuse the index). The key lasts 2^h epochs from e0_w; the witness must be
replaced through a policy entry before epoch e0_w + 2^h. Witness signing state (the cached
cosignatures) must survive restarts; a witness restored from an old backup is
counted as Byzantine (part of f).

Operator key rotation (C3). A witness learns a rotation from the logged rotation
entry (tlog.rotate_key(logged=True)): when it cosigns checkpoint e, the operator
hands it the rotation entries logged between its last cosigned size and e (with
inclusion proofs against e). Rule W7: each must be a well-formed rotation entry,
included at an index in that range, announcing e0 = e + 1 (so the checkpoint that
contains it, signed with the current key, is the last one of that key); otherwise
the witness refuses. After cosigning e it verifies epochs >= e0 with the new key,
at one-time index e - e0 if log-indexed. A checkpoint signed with a key that was
never announced this way fails W1. ``rotate_log_key`` (out-of-band provisioning)
is kept for the earlier experiments.

Origin succession (tlog.Succession). Rule W8: a witness follows a succession when it
cosigns the successor's first checkpoint, handed the succession entry with an inclusion
proof and a consistency proof from the base the entry names (not from its own last
checkpoint: after a quorum split that may lie on a branch that never gathered k
cosignatures; the vendor's entry decides which checkpoint the successor extends). The entry
must be signed by the vendor (``vendor``; a witness without a vendor key follows no
succession), name the witness's origin as retired, be logged at index base_size, and the
checkpoint must be epoch e0 of the successor, after the last epoch the witness cosigned,
signed by the successor operator key and pass W6/W7 from the base. The witness then
switches origin and operator key and refuses all checkpoints of the retired origin. A
succession is single use: a second, different vendor-signed succession of a retired origin
is kept as evidence (two successor checkpoints, each including a vendor-signed entry).

Witness-set and threshold changes (tlog.Policy). Rule W9: when it cosigns checkpoint e, the
operator hands a witness the policy entries logged between its last cosigned size and e (with
inclusion proofs against e). Each must be a well-formed policy entry of the witness's origin,
signed by the vendor, included at an index in that range and announce e0 = e + 1; at most one
may announce e0. Otherwise the witness refuses (a re-logged, i.e. replayed, entry no longer
announces the next epoch). After cosigning e, a witness that the entry does not name refuses
every checkpoint of epoch >= e0. A witness that the entry adds is initialised with ``join``:
it checks the entry against the announcing checkpoint (epoch e0 - 1, signed by the current
operator key), takes that checkpoint as its base without cosigning it, and cosigns from e0
on. Each cosignature names the policy the witness holds in force for the checkpoint's epoch and
the policy the checkpoint announces (checkpoint.cosig_message), so a device that missed a change
cannot count it. Witnesses do not check 2k' - |W'| > f (they do not know f); devices do.

Poseidon roots for compliance proofs (zkroots.ZkRoots, supplement Sec. ZK). Rule W10: a witness
signs a ZkRoots statement only for a checkpoint it cosigned (same origin, size, root and epoch),
after recomputing the statement from the log entries (lbi.zk.auditor; the operator hands it the
entries it does not hold yet, which must hash to the checkpoint root) and finding it identical: the
Poseidon manifest-tree root, the Poseidon revocation-SMT root, and the enrolment in force (the last
logged enrolment entry signed by the fleet key ``fleet``, with a growing enrolment epoch). It signs
with a stateless key (``zk_key``, by default its own key if that is stateless). The statement is
deterministic, so a witness never signs two different statements for one checkpoint.

Challenge-response freshness (freshness.py). Rule W11: for a device without a clock, a witness signs
(C_w, N) for a device nonce N (or a Merkle root over a batch of nonces) only for C_w, the latest
checkpoint it cosigned, and only with a stateless key (``fresh_key``, by default its own key if that is
stateless); a stateful witness key never signs per nonce.

Under C2, any reuse of an LMS one-time key requires two different messages at the
same index, i.e. two different checkpoints at the same epoch — exactly what W4
detects. Honest witnesses never cosign both, so a device that demands k
cosignatures from n witnesses never accepts two conflicting checkpoints while
fewer than 2k - n witnesses misbehave.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from lbi.merkle.sparse import SparseMerkleTree, verify_insertions
from lbi.merkle.tree import extend_compact, root_from_compact, verify_consistency, verify_inclusion
from lbi.pq.lms import lms_sig_index
from lbi.pq.schemes import KeyPair, SignatureScheme

from .checkpoint import NO_POLICY, Checkpoint, Cosignature, PolicyTag, SignedCheckpoint, cosig_message
from .zkroots import ZkCosignature, ZkRoots
from .tlog import (EntryAudit, PolicyOp, RevocationOp, RotationOp, SuccessionOp, parse_policy_entry,
                   parse_revocation_entry, parse_rotation_entry, parse_succession_entry, revocation_entry,
                   scheme_by_name)


@dataclass(frozen=True)
class Evidence:
    kind: str  # "equivocation" (same epoch, different checkpoint) | "fork" (inconsistent history:
    #          transferable for one size with two roots; after a failed consistency proof it is a
    #          suspicion until a monitor obtains inclusion proofs of two different leaves at one index)
    #          | "revocation" (revocation root not an add-only extension)
    #          | "succession" (two different vendor-signed successions of one origin)
    a: SignedCheckpoint
    b: SignedCheckpoint


@dataclass
class Witness:
    name: str
    scheme: SignatureScheme
    key: KeyPair
    log_scheme: SignatureScheme
    log_pk: bytes
    origin: str
    log_indexed: bool = False
    last: SignedCheckpoint | None = None
    seen: dict[int, SignedCheckpoint] = field(default_factory=dict)
    evidence: list[Evidence] = field(default_factory=list)
    smt_depth: int = 256
    _issued: dict[int, Cosignature] = field(default_factory=dict)
    _rotations: list[tuple[int, SignatureScheme, bytes, bool]] = field(default_factory=list)
    vendor: tuple[SignatureScheme, bytes] | None = None  # authenticates succession entries (W8)
    epoch0: int = 0  # first epoch signed by log_pk (the successor's e0 after a succession)
    # retired origin -> (succession entry, successor's first checkpoint)
    successions: dict[str, tuple[bytes, SignedCheckpoint]] = field(default_factory=dict)
    # W9: (e0, names of the witness set from e0 on), learned from logged policy entries
    _policies: list[tuple[int, frozenset[str]]] = field(default_factory=list)
    # (e0, SHA-256 of the policy entry): the policy a cosignature names as in force (cosig_message)
    _policy_tags: list[tuple[int, bytes]] = field(default_factory=list)
    _epoch_tag: dict[int, PolicyTag] = field(default_factory=dict)  # policy tag cosigned per epoch
    # W10: Poseidon roots for compliance proofs
    fleet: tuple[str, SignatureScheme, bytes] | None = None  # authenticates enrolment entries
    zk_key: tuple[SignatureScheme, KeyPair] | None = None  # stateless key for ZkRoots statements
    zk_auditor: object | None = None  # lbi.zk.auditor.ZkAuditor, created on first use
    zk_policy: tuple[str, SignatureScheme, bytes] | None = None  # authenticates per-class policy entries
    _cosigned: set[int] = field(default_factory=set)  # epochs this witness cosigned
    fresh_key: tuple[SignatureScheme, KeyPair] | None = None  # W11: stateless key for freshness responses
    key_epoch0: int = 0  # e0_w: first epoch a stateful witness key signs (one-time index e - e0_w)
    # complete W6 (``cosign(..., audit=...)``): the frontier of the last cosigned tree, so that the
    # witness can recompute the new root from the new entries and check that every logged revocation
    # was inserted
    frontier: list[bytes] | None = None
    complete_w6: bool = False  # require the new entries and check that every logged revocation was inserted
    bootstrap_audit: bool = False  # joins an existing log: complete W6 over the prefix for its first checkpoint

    def rotate_log_key(self, scheme: SignatureScheme, pk: bytes, epoch0: int, *, log_indexed: bool) -> None:
        self._rotations.append((epoch0, scheme, pk, log_indexed))

    def _log_key(self, epoch: int) -> tuple[int, SignatureScheme, bytes, bool]:
        cur = (self.epoch0, self.log_scheme, self.log_pk, self.log_indexed)
        for r in self._rotations:
            if epoch >= r[0]:
                cur = r
        return cur

    def _member(self, epoch: int) -> bool:
        names = None
        for e0, ws in self._policies:
            if epoch >= e0:
                names = ws
        return names is None or self.name in names

    def cosign(self, scp: SignedCheckpoint, proof: list[bytes], now: int,
               revocations: list[RevocationOp] | None = None,
               rotations: list[RotationOp] | None = None,
               succession: SuccessionOp | None = None,
               policies: list[PolicyOp] | None = None,
               audit: EntryAudit | None = None) -> tuple[Cosignature | None, str]:
        cp = scp.checkpoint
        if succession is not None:
            return self._succeed(scp, proof, now, succession, revocations or [], rotations or [])
        if cp.origin in self.successions:
            return None, "origin retired"
        if cp.origin != self.origin:
            return None, "wrong origin"
        if not self._member(cp.epoch):  # W9: removed by a policy entry
            return None, "not in the witness set for this epoch"
        e0, log_scheme, log_pk, indexed = self._log_key(cp.epoch)
        if not log_scheme.verify(log_pk, cp.log_message(), scp.log_sig):  # W1
            return None, "bad log signature"
        if indexed and lms_sig_index(scp.log_sig) != cp.epoch - e0:  # W2
            return None, "one-time-key index != epoch"
        prev = self.seen.get(cp.epoch)
        if prev is not None and prev.checkpoint != cp:  # W4
            self.evidence.append(Evidence("equivocation", prev, scp))
            return None, "equivocation: second checkpoint for a seen epoch"
        last = self.last.checkpoint if self.last else None
        if last is not None:
            if cp.epoch < last.epoch:  # W3
                return None, "stale epoch"
            if cp.epoch == last.epoch:  # identical re-request
                return self._issue(cp, now, self._epoch_tag.get(cp.epoch, NO_POLICY)), "re-cosigned"
            if cp.size <= last.size:  # W5
                if cp.size == last.size and cp.root != last.root:
                    # two operator-signed checkpoints of the same size with different roots
                    self.evidence.append(Evidence("fork", self.last, scp))
                return None, "tree did not grow"
            if not verify_consistency(last.size, cp.size, last.root, cp.root, proof):
                self.evidence.append(Evidence("fork", self.last, scp))
                return None, "fork: not consistent with last cosigned checkpoint"
        frontier = None
        # complete W6: recompute the root from the new entries. A witness that joins an existing log
        # (bootstrap_audit, e.g. a PQ witness that starts at C*) must do so for its first checkpoint:
        # otherwise the operator could hand it no insertions and a root, even the empty one, that drops
        # revocations logged in the prefix.
        first_with_prefix = (self.bootstrap_audit and last is None and cp.revocation_root is not None
                             and cp.size > 0)
        if self.complete_w6 or first_with_prefix:
            frontier, why = self._audit_entries(cp, last, audit, revocations or [])
            if why:
                if why.startswith("revocation logged"):
                    self.evidence.append(Evidence("revocation", self.last or scp, scp))
                return None, why
        why = self._check_revocations(cp, last, revocations or [])  # W6
        if why:
            self.evidence.append(Evidence("revocation", self.last or scp, scp))
            return None, why
        learned, why = self._check_rotations(cp, last, rotations or [])  # W7
        if why:
            return None, why
        changes, tags, why = self._check_policies(cp, last, policies or [])  # W9
        if why:
            return None, why
        self.seen[cp.epoch] = scp
        self.last = scp
        self.frontier = frontier
        self._rotations.extend(learned)
        self._policies.extend(changes)
        self._policy_tags.extend(tags)
        # W9: name the policy in force for this epoch and the one this checkpoint announces, so that a
        # device still on an older policy cannot count this cosignature (DeviceVerifier._count_cosigs)
        tag = (self._in_force(cp.epoch), tags[0][1] if tags else None)
        self._epoch_tag[cp.epoch] = tag
        return self._issue(cp, now, tag), "ok"

    def _in_force(self, epoch: int) -> bytes | None:
        h = None
        for e0, digest in self._policy_tags:
            if epoch >= e0:
                h = digest
        return h

    def _check_policies(self, cp: Checkpoint, last: Checkpoint | None, ops: list[PolicyOp]):
        old_size = last.size if last is not None else 0
        changes: list[tuple[int, frozenset[str]]] = []
        tags: list[tuple[int, bytes]] = []
        for op in ops:
            parsed = parse_policy_entry(op.entry)
            if parsed is None or not old_size <= op.index < cp.size or not verify_inclusion(
                    op.entry, op.index, cp.size, list(op.inclusion), cp.root):
                return [], [], "policy entry not logged in this checkpoint"
            p, vendor_sig = parsed
            if p.origin != cp.origin or p.epoch0 != cp.epoch + 1 or p.resolve() is None:
                return [], [], "policy entry does not announce the next epoch of this origin with a valid witness set"
            if changes:
                return [], [], "two policy entries announce the same epoch"
            if self.vendor is None or not self.vendor[0].verify(self.vendor[1], p.body(), vendor_sig):
                return [], [], "policy entry not signed by the vendor"
            changes.append((p.epoch0, frozenset(name for name, _, _ in p.witnesses)))
            tags.append((p.epoch0, hashlib.sha256(op.entry).digest()))
        return changes, tags, ""

    def join(self, ann: SignedCheckpoint, op: PolicyOp, rotations: list[RotationOp] | None = None) -> str:
        """W9 for an added witness: start from the announcing checkpoint ``ann`` (epoch e0 - 1) of
        the vendor-signed policy entry ``op`` that names this witness (name, scheme, key). ``ann``
        becomes the base (seen, not cosigned); the witness cosigns from e0 on. ``rotations``:
        operator-key rotations that ``ann`` announces (W7), so that the witness learns them too."""
        cp, parsed = ann.checkpoint, parse_policy_entry(op.entry)
        if self.last is not None:
            return "already initialised"
        if parsed is None:
            return "not a policy entry"
        p, vendor_sig = parsed
        if (p.origin != self.origin or cp.origin != self.origin or p.epoch0 != cp.epoch + 1
                or (self.name, self.scheme.name, self.key.pk) not in p.witnesses or p.resolve() is None):
            return "not a policy entry adding this witness, announced by this checkpoint"
        if not verify_inclusion(op.entry, op.index, cp.size, list(op.inclusion), cp.root):
            return "policy entry not logged in the announcing checkpoint"
        if self.vendor is None or not self.vendor[0].verify(self.vendor[1], p.body(), vendor_sig):
            return "policy entry not signed by the vendor"
        e0, log_scheme, log_pk, indexed = self._log_key(cp.epoch)
        if not log_scheme.verify(log_pk, cp.log_message(), ann.log_sig):  # W1
            return "bad log signature"
        if indexed and lms_sig_index(ann.log_sig) != cp.epoch - e0:  # W2
            return "one-time-key index != epoch"
        learned, why = self._check_rotations(cp, None, rotations or [])  # W7
        if why:
            return why
        self.seen[cp.epoch] = ann
        self.last = ann
        self.key_epoch0 = p.epoch0  # a stateful key added by this entry signs epoch e0 at index 0
        self._rotations.extend(learned)
        self._policies.append((p.epoch0, frozenset(name for name, _, _ in p.witnesses)))
        self._policy_tags.append((p.epoch0, hashlib.sha256(op.entry).digest()))
        return "joined"

    def _succeed(self, scp: SignedCheckpoint, proof: list[bytes], now: int, op: SuccessionOp,
                 revocations: list[RevocationOp], rotations: list[RotationOp]) -> tuple[Cosignature | None, str]:
        """W8: cosign the successor's first checkpoint and follow the succession."""
        cp, parsed = scp.checkpoint, parse_succession_entry(op.entry)
        if parsed is None:
            return None, "not a succession entry"
        s, vendor_sig = parsed
        if self.vendor is None or not self.vendor[0].verify(self.vendor[1], s.body(), vendor_sig):
            return None, "succession entry not signed by the vendor"
        if op.index != s.base_size or not verify_inclusion(op.entry, op.index, cp.size, list(op.inclusion), cp.root):
            return None, "succession entry not logged as the successor's first entry"
        if s.origin in self.successions:
            first_entry, first = self.successions[s.origin]
            if first_entry == op.entry:  # already followed: an ordinary request for the successor
                return self.cosign(scp, proof, now, revocations, rotations)
            self.evidence.append(Evidence("succession", first, scp))
            return None, "conflicting succession: origin already retired"
        scheme = scheme_by_name(s.scheme)
        if (s.origin != self.origin or cp.origin != s.successor or cp.epoch != s.epoch0 or scheme is None
                or (s.log_indexed and not scheme.stateful)):
            return None, "not the first checkpoint of a successor of this origin"
        if self.last is not None and cp.epoch <= self.last.checkpoint.epoch:
            return None, "stale epoch"  # stateful keys must never sign an epoch twice
        base = Checkpoint(s.origin, s.base_size, s.base_root, cp.epoch - 1, s.base_revocation_root)
        if not verify_consistency(base.size, cp.size, base.root, cp.root, proof):
            return None, "successor does not extend the base checkpoint"
        if not scheme.verify(s.pk, cp.log_message(), scp.log_sig):  # W1
            return None, "bad log signature"
        if s.log_indexed and lms_sig_index(scp.log_sig) != 0:  # W2: epoch e0 is index 0
            return None, "one-time-key index != epoch"
        why = self._check_revocations(cp, base, revocations)  # W6, from the base
        learned, why = ([], why) if why else self._check_rotations(cp, base, rotations)  # W7
        if why:
            return None, why
        self.successions[s.origin] = (op.entry, scp)
        self.origin, self.log_scheme, self.log_pk, self.log_indexed = s.successor, scheme, s.pk, s.log_indexed
        self.epoch0, self._rotations, self._policies, self._policy_tags = s.epoch0, learned, [], []
        self.frontier = None  # complete W6 resumes from the successor's first checkpoint
        self.zk_auditor = None  # W10: the successor's entries are handed again from index 0
        self.seen[cp.epoch] = scp
        self.last = scp
        return self._issue(cp, now), "succession followed"

    def _audit_entries(self, cp: Checkpoint, last: Checkpoint | None, audit: EntryAudit | None,
                       ops: list[RevocationOp]) -> tuple[list[bytes] | None, str]:
        """Complete W6: the entries since the last cosigned checkpoint extend its tree to exactly cp,
        and the revocation keys inserted are exactly those of the revocation entries among them.
        Returns the compact range of cp's tree (kept for the next checkpoint) or a reason."""
        if audit is None:
            return None, "complete W6 needs the entries since the last cosigned checkpoint"
        old_size = last.size if last is not None else 0
        nodes = self.frontier if self.frontier is not None and last is not None else list(audit.compact)
        old_root = last.root if last is not None else root_from_compact(0, [])
        if root_from_compact(old_size, nodes) != old_root:
            return None, "compact range does not match the last cosigned tree"
        ext = extend_compact(old_size, nodes, list(audit.entries))
        if ext is None or ext[0] != cp.size or root_from_compact(*ext) != cp.root:
            return None, "entries do not extend the last cosigned tree to this checkpoint"
        logged = {k for k in map(parse_revocation_entry, audit.entries) if k is not None}
        if logged != {op.key for op in ops}:
            return None, "revocation logged but not inserted (or inserted twice)"
        return ext[1], ""

    def _check_rotations(self, cp: Checkpoint, last: Checkpoint | None, ops: list[RotationOp]):
        old_size = last.size if last is not None else 0
        learned = []
        for op in ops:
            r = parse_rotation_entry(op.entry)
            if r is None or not old_size <= op.index < cp.size or not verify_inclusion(
                    op.entry, op.index, cp.size, list(op.inclusion), cp.root):
                return [], "rotation entry not logged in this checkpoint"
            e0, name, indexed, pk = r
            scheme = scheme_by_name(name)
            if e0 != cp.epoch + 1 or scheme is None or (indexed and not scheme.stateful):
                return [], "rotation entry does not announce the next epoch with a known scheme"
            learned.append((e0, scheme, pk, indexed))
        return learned, ""

    def _check_revocations(self, cp: Checkpoint, last: Checkpoint | None, ops: list[RevocationOp]) -> str:
        old_root = last.revocation_root if last is not None else None
        if cp.revocation_root is None:
            return "revocation root dropped" if old_root is not None else ""
        if old_root is None:
            old_root = SparseMerkleTree(self.smt_depth).root
        old_size = last.size if last is not None else 0
        for op in ops:
            if not old_size <= op.index < cp.size or not verify_inclusion(
                    revocation_entry(op.key, self.smt_depth), op.index, cp.size, list(op.inclusion), cp.root):
                return "revocation insertion not backed by a logged revocation entry"
        if not verify_insertions(old_root, cp.revocation_root, [(o.key, o.proof) for o in ops], self.smt_depth):
            return "revocation root is not an add-only extension of the last cosigned root"
        return ""

    def cosign_zk_roots(self, stmt: ZkRoots, entries: list[bytes]) -> tuple[ZkCosignature | None, str]:
        """W10: sign the Poseidon roots ``stmt`` of a checkpoint this witness cosigned, if they equal
        its own recomputation. ``entries``: the log entries from the witness's audited size up to
        stmt.size (empty if it holds them)."""
        from lbi.zk.auditor import ZkAuditor  # lazy: lbi.zk imports the log package
        if stmt.origin != self.origin:
            return None, "wrong origin"
        scp = self.seen.get(stmt.epoch)
        if scp is None or stmt.epoch not in self._cosigned or not stmt.is_for(scp.checkpoint):
            return None, "not a checkpoint this witness cosigned"
        scheme, key = self.zk_key or (self.scheme, self.key)
        if scheme.stateful:
            return None, "no stateless key for Poseidon roots"
        if self.zk_auditor is None:
            self.zk_auditor = ZkAuditor(self.fleet, self.zk_policy, self.vendor)
        aud = self.zk_auditor
        ok, why = aud.extend(list(entries), stmt.size, stmt.root)
        if not ok:
            return None, why
        try:
            mine = aud.roots(scp.checkpoint, stmt.log_depth)
        except ValueError as e:  # e.g. more manifests than the tree depth holds
            return None, str(e)
        if mine != stmt:
            return None, "Poseidon roots do not match the log: " + ", ".join(mine.diff(stmt))
        return ZkCosignature(self.name, scheme.sign(key.sk, stmt.message())), "ok"

    def cosign_nonce(self, nonce: bytes):
        """W11: freshness cosignature over (latest cosigned checkpoint, device nonce)."""
        from .freshness import answer_nonce
        return answer_nonce(self, nonce)

    def cosign_nonce_batch(self, root: bytes, size: int):
        """W11, batched: freshness cosignature over (latest cosigned checkpoint, Merkle root of size nonces)."""
        from .freshness import answer_batch
        return answer_batch(self, root, size)

    def _issue(self, cp: Checkpoint, now: int, policy: PolicyTag = NO_POLICY) -> Cosignature:
        self._cosigned.add(cp.epoch)
        if self.scheme.stateful:
            # a stateful witness key signs once per epoch, at index e - e0_w, and
            # never re-signs with a new timestamp (that would reuse the index)
            if cp.epoch not in self._issued:
                idx = cp.epoch - self.key_epoch0
                if idx < 0 or idx >= 2 ** self.scheme.lms.h:
                    raise ValueError("stateful witness key exhausted or not yet valid for this epoch")
                msg = cosig_message(cp, now, policy)
                self._issued[cp.epoch] = Cosignature(self.name, now, self.scheme.sign(self.key.sk, msg, index=idx))
            return self._issued[cp.epoch]
        return Cosignature(self.name, now, self.scheme.sign(self.key.sk, cosig_message(cp, now, policy)))


def quorum_is_safe(n: int, k: int, f: int) -> bool:
    """Two conflicting checkpoints can each gather k cosignatures from n
    witnesses only if at least 2k - n witnesses sign both. Safe iff f < 2k - n."""
    return f < 2 * k - n


def find_split_view(observed: list[SignedCheckpoint]) -> list[Evidence]:
    """Gossip check over checkpoints seen by different parties: two validly
    signed checkpoints for the same epoch or the same size with different roots."""
    out: list[Evidence] = []
    by_epoch: dict[int, SignedCheckpoint] = {}
    by_size: dict[int, SignedCheckpoint] = {}
    for s in observed:
        cp = s.checkpoint
        first_e = by_epoch.setdefault(cp.epoch, s)
        first_s = by_size.setdefault(cp.size, s)
        if first_e.checkpoint != cp:
            out.append(Evidence("equivocation", first_e, s))
        elif first_s.checkpoint.root != cp.root:
            out.append(Evidence("equivocation", first_s, s))
    return out
