"""Signed inclusion promises (selective-censorship accountability).

When the operator accepts an entry it returns a promise: a signature, with a
separate *stateless* key (so promises consume no one-time keys), over the entry
hash and a deadline epoch. Every checkpoint of epoch >= deadline must contain the
entry. The submitter (vendor) or any monitor holding the entries behind a later
witnessed checkpoint can then turn an omission into transferable evidence: the
promise plus that checkpoint plus its entry list, which hashes to the checkpoint
root and lacks the entry. This is the role Signed Certificate Timestamps play in
Certificate Transparency; witnesses alone cannot provide it because they never
see entries, only checkpoints.

A promise does not force inclusion: a device cannot install a patch the operator
refuses to log. It makes the refusal attributable (detected, not prevented).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from lbi.merkle.tree import MerkleTree
from lbi.pq.schemes import SignatureScheme

from .checkpoint import SignedCheckpoint

PROMISE_HEADER = b"lbi-inclusion-promise/v1\n"


def promise_message(origin: str, entry_hash: bytes, deadline: int) -> bytes:
    return PROMISE_HEADER + f"{origin}\ndeadline {deadline}\n".encode() + entry_hash


@dataclass(frozen=True)
class InclusionPromise:
    origin: str
    entry_hash: bytes
    deadline: int  # first epoch whose checkpoint must contain the entry
    sig: bytes

    def verify(self, scheme: SignatureScheme, pk: bytes) -> bool:
        return scheme.verify(pk, promise_message(self.origin, self.entry_hash, self.deadline), self.sig)


@dataclass(frozen=True)
class BrokenPromise:
    promise: InclusionPromise
    checkpoint: SignedCheckpoint
    entries: tuple[bytes, ...]


def make_promise(origin: str, entry: bytes, deadline: int, scheme: SignatureScheme, sk) -> InclusionPromise:
    h = hashlib.sha256(entry).digest()
    return InclusionPromise(origin, h, deadline, scheme.sign(sk, promise_message(origin, h, deadline)))


def audit_promise(promise: InclusionPromise, scheme: SignatureScheme, pk: bytes, scp: SignedCheckpoint,
                  entries: list[bytes], log_scheme: SignatureScheme, log_pk: bytes) -> BrokenPromise | None:
    """Monitor check. Returns evidence if the operator-signed ``scp`` (epoch >= deadline,
    whose tree is exactly ``entries``) omits the promised entry; None if the promise
    is kept, not yet due, or the inputs do not form valid evidence."""
    cp = scp.checkpoint
    if not promise.verify(scheme, pk) or cp.origin != promise.origin or cp.epoch < promise.deadline:
        return None
    if not log_scheme.verify(log_pk, cp.log_message(), scp.log_sig):
        return None
    if len(entries) != cp.size:
        return None
    t = MerkleTree()
    for e in entries:
        t.append(e)
    if t.root() != cp.root:
        return None
    if any(hashlib.sha256(e).digest() == promise.entry_hash for e in entries):
        return None
    return BrokenPromise(promise, scp, tuple(entries))
