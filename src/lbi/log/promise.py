"""Signed inclusion promises (selective-censorship accountability).

When the operator accepts an entry it returns a promise: a signature, with a
separate *stateless* key (so promises consume no one-time keys), over the entry's
RFC 9162 leaf hash, the log index the operator assigns to it, and a deadline
epoch. Every checkpoint of epoch >= deadline must contain that leaf at that index.

Because the promise names the index, an omission has constant-size evidence that
anyone holding the operator's two public keys can check, without the log:

  * the promise;
  * an operator-signed checkpoint C with epoch(C) >= deadline (the "time" check is
    on the signed epoch, not on a clock); and
  * either size(C) <= index (C is too small to hold the entry), or the leaf hash
    found at that index together with its inclusion proof against root(C), where
    that leaf hash differs from the promised one.

The evidence is the promise, C with its signatures, one 32-B leaf hash and at most
ceil(log2 size)+1 proof hashes. A monitor obtains the leaf and the proof from any
copy of the entries behind C (the vendor's monitor keeps one); obtaining them is
the data-availability assumption. This is the role Signed Certificate Timestamps
play in Certificate Transparency; witnesses alone cannot provide it because they
never see entries, only checkpoints.

A promise does not force inclusion: a device cannot install a patch the operator
refuses to log. It makes the refusal attributable (detected, not prevented).
"""

from __future__ import annotations

from dataclasses import dataclass

from lbi.crypto.hashing import leaf_hash
from lbi.merkle.tree import MerkleTree, verify_inclusion_hash
from lbi.pq.schemes import SignatureScheme

from .checkpoint import SignedCheckpoint

PROMISE_HEADER = b"lbi-inclusion-promise/v2\n"
INDEX_LEN = 8
DEADLINE_LEN = 8


def promise_message(origin: str, leaf: bytes, index: int, deadline: int) -> bytes:
    return PROMISE_HEADER + f"{origin}\nindex {index}\ndeadline {deadline}\n".encode() + leaf


@dataclass(frozen=True)
class InclusionPromise:
    origin: str
    leaf: bytes      # RFC 9162 leaf hash of the entry
    index: int       # position the operator assigned to the entry
    deadline: int    # first epoch whose checkpoint must contain the entry at ``index``
    sig: bytes

    def verify(self, scheme: SignatureScheme, pk: bytes) -> bool:
        return scheme.verify(pk, promise_message(self.origin, self.leaf, self.index, self.deadline), self.sig)

    def wire_size(self) -> int:
        """Bytes of a promise on the wire: leaf hash, index, deadline and signature (the
        origin is known to the recipient)."""
        return len(self.leaf) + INDEX_LEN + DEADLINE_LEN + len(self.sig)


@dataclass(frozen=True)
class BrokenPromise:
    """Transferable evidence that the operator broke ``promise`` in ``checkpoint``."""
    promise: InclusionPromise
    checkpoint: SignedCheckpoint
    found_leaf: bytes | None          # leaf hash at promise.index in checkpoint; None if too small
    proof: tuple[bytes, ...]          # inclusion proof of found_leaf at promise.index

    def wire_size(self) -> int:
        return (self.promise.wire_size() + self.checkpoint.wire_size()
                + (len(self.found_leaf) if self.found_leaf else 0) + sum(len(p) for p in self.proof))


def make_promise(origin: str, entry: bytes, index: int, deadline: int, scheme: SignatureScheme,
                 sk) -> InclusionPromise:
    lh = leaf_hash(entry)
    return InclusionPromise(origin, lh, index, deadline, scheme.sign(sk, promise_message(origin, lh, index, deadline)))


def verify_broken_promise(ev: BrokenPromise, promise_scheme: SignatureScheme, promise_pk: bytes,
                          log_scheme: SignatureScheme, log_pk: bytes) -> bool:
    """Third-party check of omission evidence; needs only the operator's two public keys."""
    p, scp = ev.promise, ev.checkpoint
    cp = scp.checkpoint
    if not p.verify(promise_scheme, promise_pk) or cp.origin != p.origin or cp.epoch < p.deadline:
        return False
    if not log_scheme.verify(log_pk, cp.log_message(), scp.log_sig):
        return False
    if cp.size <= p.index:
        return ev.found_leaf is None
    if ev.found_leaf is None or ev.found_leaf == p.leaf:
        return False
    return verify_inclusion_hash(ev.found_leaf, p.index, cp.size, list(ev.proof), cp.root)


def audit_promise(promise: InclusionPromise, scheme: SignatureScheme, pk: bytes, scp: SignedCheckpoint,
                  entries: list[bytes], log_scheme: SignatureScheme, log_pk: bytes) -> BrokenPromise | None:
    """Monitor check against the monitor's copy of the entries behind ``scp``. Returns
    compact evidence if ``scp`` (epoch >= deadline) breaks the promise; None if the
    promise is kept, not yet due, or the inputs do not form valid evidence."""
    cp = scp.checkpoint
    if not promise.verify(scheme, pk) or cp.origin != promise.origin or cp.epoch < promise.deadline:
        return None
    if not log_scheme.verify(log_pk, cp.log_message(), scp.log_sig) or len(entries) != cp.size:
        return None
    t = MerkleTree()
    for e in entries:
        t.append(e)
    if t.root() != cp.root:
        return None
    if cp.size <= promise.index:
        ev = BrokenPromise(promise, scp, None, ())
    else:
        found = t.leaf(promise.index)
        if found == promise.leaf:
            return None
        ev = BrokenPromise(promise, scp, found, tuple(t.inclusion_proof(promise.index, cp.size)))
    assert verify_broken_promise(ev, scheme, pk, log_scheme, log_pk)
    return ev
