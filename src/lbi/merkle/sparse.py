"""Sparse Merkle tree with membership and non-membership proofs (revocation).

A fixed-depth binary tree over D-bit keys (default D = 256, keys = SHA-256 of an
identifier). Only non-empty nodes are stored. Proofs are compressed: a bitmap
says which of the D siblings are non-default, and only those are sent. Hash
domain separation: leaves H(0x00 || key || value), internal H(0x01 || l || r),
empty leaf = 32 zero bytes.

Device cost note: the verifier keeps the D default (empty-subtree) hashes as a
constant table and skips every level where both the running hash and the sibling
are defaults (the result is then the next default). A non-membership proof in a
tree of R random keys therefore hashes only the ~log2 R levels above the first
non-default sibling, instead of all D levels. Computing a membership root (the
witness-side insertion check) still hashes every level.
"""

from __future__ import annotations

from dataclasses import dataclass

from lbi.crypto.hashing import leaf_hash, node_hash, sha256

EMPTY_LEAF = b"\x00" * 32


_DEFAULTS: dict[int, list[bytes]] = {}


def default_hashes(depth: int) -> list[bytes]:
    """Empty-subtree roots d[0..depth]; computed once per depth and cached (a
    device stores them as a constant table)."""
    if depth not in _DEFAULTS:
        _DEFAULTS[depth] = _compute_defaults(depth)
    return _DEFAULTS[depth]


def _compute_defaults(depth: int) -> list[bytes]:
    d = [EMPTY_LEAF]
    for _ in range(depth):
        d.append(node_hash(d[-1], d[-1]))
    return d  # d[h] = root of an empty subtree of height h


@dataclass(frozen=True)
class SparseProof:
    bitmap: bytes  # bit i set -> sibling at height i is non-default
    siblings: tuple[bytes, ...]  # non-default siblings, from height 0 upward

    def wire_size(self) -> int:
        return len(self.bitmap) + 32 * len(self.siblings)


def key_of(identifier: bytes, depth: int = 256) -> int:
    return int.from_bytes(sha256(identifier), "big") >> (256 - depth)


class SparseMerkleTree:
    def __init__(self, depth: int = 256):
        if depth % 8 or not 8 <= depth <= 256:
            raise ValueError("depth must be a multiple of 8 in [8, 256]")
        self.depth = depth
        self.defaults = default_hashes(depth)
        self.nodes: dict[tuple[int, int], bytes] = {}  # (height, prefix) -> hash
        self.values: dict[int, bytes] = {}

    def _get(self, h: int, prefix: int) -> bytes:
        return self.nodes.get((h, prefix), self.defaults[h])

    def _leaf(self, key: int, value: bytes) -> bytes:
        return leaf_hash(key.to_bytes(self.depth // 8, "big") + value)

    @property
    def root(self) -> bytes:
        return self._get(self.depth, 0)

    def set(self, key: int, value: bytes | None) -> None:
        """Insert/update (value) or delete (None) the leaf at key."""
        if value is None:
            self.values.pop(key, None)
            cur = EMPTY_LEAF
        else:
            self.values[key] = value
            cur = self._leaf(key, value)
        prefix = key
        for h in range(self.depth + 1):
            if cur == self.defaults[h]:
                self.nodes.pop((h, prefix), None)
            else:
                self.nodes[(h, prefix)] = cur
            if h == self.depth:
                break
            sib = self._get(h, prefix ^ 1)
            cur = node_hash(sib, cur) if prefix & 1 else node_hash(cur, sib)
            prefix >>= 1

    def get(self, key: int) -> bytes | None:
        return self.values.get(key)

    def prove(self, key: int) -> SparseProof:
        bitmap = bytearray(self.depth // 8)
        sibs = []
        prefix = key
        for h in range(self.depth):
            s = self._get(h, prefix ^ 1)
            if s != self.defaults[h]:
                bitmap[h // 8] |= 1 << (h % 8)
                sibs.append(s)
            prefix >>= 1
        return SparseProof(bytes(bitmap), tuple(sibs))


def sparse_root_from_proof(key: int, value: bytes | None, proof: SparseProof, depth: int = 256,
                           defaults: list[bytes] | None = None) -> bytes | None:
    defaults = defaults or default_hashes(depth)
    cur = EMPTY_LEAF if value is None else leaf_hash(key.to_bytes(depth // 8, "big") + value)
    it = iter(proof.siblings)
    prefix = key
    try:
        for h in range(depth):
            if proof.bitmap[h // 8] >> (h % 8) & 1:
                sib = next(it)
            else:
                sib = defaults[h]
                if cur == defaults[h]:  # empty subtree on both sides: no hashing needed
                    cur = defaults[h + 1]
                    prefix >>= 1
                    continue
            cur = node_hash(sib, cur) if prefix & 1 else node_hash(cur, sib)
            prefix >>= 1
    except (StopIteration, IndexError):
        return None
    if next(it, None) is not None:
        return None  # unused siblings: malformed proof
    return cur


def verify_membership(key: int, value: bytes, proof: SparseProof, root: bytes, depth: int = 256) -> bool:
    return sparse_root_from_proof(key, value, proof, depth) == root


def verify_non_membership(key: int, proof: SparseProof, root: bytes, depth: int = 256) -> bool:
    return sparse_root_from_proof(key, None, proof, depth) == root


REVOKED = b"revoked"


def verify_insertions(old_root: bytes, new_root: bytes, ops: list[tuple[int, SparseProof]],
                      depth: int = 256, value: bytes = REVOKED) -> bool:
    """Add-only update check (witness rule W6): ``new_root`` results from ``old_root`` by
    inserting each key of ``ops`` in order. Each proof shows the key absent under the
    running root; the same siblings then give the root with the key present, because
    an insertion changes only the nodes on the key's own path. No key is ever removed."""
    cur = old_root
    for key, proof in ops:
        if sparse_root_from_proof(key, None, proof, depth) != cur:
            return False
        nxt = sparse_root_from_proof(key, value, proof, depth)
        if nxt is None:
            return False
        cur = nxt
    return cur == new_root
