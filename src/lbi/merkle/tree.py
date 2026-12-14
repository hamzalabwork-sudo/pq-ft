"""Append-only Merkle tree per RFC 9162 (Certificate Transparency v2), section 2.1.

Hashes of perfect, aligned subtrees are cached level by level as leaves are
appended, so the root of any prefix and every inclusion / consistency proof
cost O(log^2 n) hashes instead of O(n). Verification functions are standalone
(no tree needed) because devices run them.
"""

from __future__ import annotations

from lbi.crypto.hashing import EMPTY_ROOT, leaf_hash, node_hash


def _largest_pow2_below(n: int) -> int:
    """Largest power of two strictly less than n (n >= 2)."""
    return 1 << ((n - 1).bit_length() - 1)


def _is_pow2(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0


class MerkleTree:
    def __init__(self) -> None:
        self.levels: list[list[bytes]] = [[]]  # levels[k][j] = hash of leaves [j*2^k, (j+1)*2^k)

    def __len__(self) -> int:
        return len(self.levels[0])

    def append(self, data: bytes) -> int:
        return self.append_hash(leaf_hash(data))

    def append_hash(self, lh: bytes) -> int:
        self.levels[0].append(lh)
        n = len(self.levels[0])
        k = 1
        while n % (1 << k) == 0:
            if len(self.levels) <= k:
                self.levels.append([])
            below = self.levels[k - 1]
            self.levels[k].append(node_hash(below[-2], below[-1]))
            k += 1
        return n - 1

    def leaf(self, index: int) -> bytes:
        return self.levels[0][index]

    # -- subtree hashes -------------------------------------------------------
    def _mth(self, lo: int, hi: int) -> bytes:
        size = hi - lo
        if size == 0:
            return EMPTY_ROOT
        if _is_pow2(size) and lo % size == 0:
            return self.levels[size.bit_length() - 1][lo // size]
        k = _largest_pow2_below(size)
        return node_hash(self._mth(lo, lo + k), self._mth(lo + k, hi))

    def compact_range(self, size: int) -> list[bytes]:
        """The hashes of the perfect subtrees that cover leaves [0, size), largest first: at most
        log2(size) + 1 hashes, from which the root of size and of any extension can be computed."""
        if size > len(self):
            raise ValueError("size larger than tree")
        out, lo = [], 0
        for k in range(size.bit_length() - 1, -1, -1):
            if size >> k & 1:
                out.append(self.levels[k][lo >> k])
                lo += 1 << k
        return out

    def root(self, size: int | None = None) -> bytes:
        size = len(self) if size is None else size
        if size > len(self):
            raise ValueError("size larger than tree")
        return self._mth(0, size)

    # -- proofs (RFC 9162 2.1.3.1 and 2.1.4.1) ----------------------------------
    def inclusion_proof(self, index: int, size: int | None = None) -> list[bytes]:
        size = len(self) if size is None else size
        if not 0 <= index < size <= len(self):
            raise ValueError("index out of range")
        return self._path(index, 0, size)

    def _path(self, m: int, lo: int, hi: int) -> list[bytes]:
        n = hi - lo
        if n <= 1:
            return []
        k = _largest_pow2_below(n)
        if m < k:
            return self._path(m, lo, lo + k) + [self._mth(lo + k, hi)]
        return self._path(m - k, lo + k, hi) + [self._mth(lo, lo + k)]

    def consistency_proof(self, old: int, new: int | None = None) -> list[bytes]:
        new = len(self) if new is None else new
        if not 0 <= old <= new <= len(self):
            raise ValueError("bad sizes")
        if old == 0 or old == new:
            return []
        return self._subproof(old, 0, new, True)

    def _subproof(self, m: int, lo: int, hi: int, b: bool) -> list[bytes]:
        n = hi - lo
        if m == n:
            return [] if b else [self._mth(lo, hi)]
        k = _largest_pow2_below(n)
        if m <= k:
            return self._subproof(m, lo, lo + k, b) + [self._mth(lo + k, hi)]
        return self._subproof(m - k, lo + k, hi, False) + [self._mth(lo, lo + k)]


# --- verification (RFC 9162 2.1.3.2 and 2.1.4.2) ---------------------------------
def root_from_inclusion(lh: bytes, index: int, size: int, proof: list[bytes]) -> bytes | None:
    if index >= size:
        return None
    fn, sn, r = index, size - 1, lh
    for p in proof:
        if sn == 0:
            return None
        if fn & 1 or fn == sn:
            r = node_hash(p, r)
            if not fn & 1:
                while not fn & 1 and fn != 0:
                    fn >>= 1
                    sn >>= 1
        else:
            r = node_hash(r, p)
        fn >>= 1
        sn >>= 1
    return r if sn == 0 else None


def verify_inclusion(data: bytes, index: int, size: int, proof: list[bytes], root: bytes) -> bool:
    return root_from_inclusion(leaf_hash(data), index, size, proof) == root


def verify_inclusion_hash(lh: bytes, index: int, size: int, proof: list[bytes], root: bytes) -> bool:
    return root_from_inclusion(lh, index, size, proof) == root


def verify_consistency(old: int, new: int, old_root: bytes, new_root: bytes, proof: list[bytes]) -> bool:
    if old > new:
        return False
    if old == new:
        return proof == [] and old_root == new_root
    if old == 0:
        return proof == []  # the empty tree is a prefix of every tree
    path = list(proof)
    if _is_pow2(old):
        path = [old_root] + path
    if not path:
        return False
    fn, sn = old - 1, new - 1
    while fn & 1:
        fn >>= 1
        sn >>= 1
    fr = sr = path[0]
    for c in path[1:]:
        if sn == 0:
            return False
        if fn & 1 or fn == sn:
            fr = node_hash(c, fr)
            sr = node_hash(c, sr)
            if not fn & 1:
                while not fn & 1 and fn != 0:
                    fn >>= 1
                    sn >>= 1
        else:
            sr = node_hash(sr, c)
        fn >>= 1
        sn >>= 1
    return fr == old_root and sr == new_root and sn == 0


def root_from_compact(size: int, nodes: list[bytes]) -> bytes | None:
    """The RFC 9162 root of a tree of ``size`` leaves from its compact range (None if malformed)."""
    if len(nodes) != bin(size).count("1"):
        return None
    if not nodes:
        return EMPTY_ROOT
    r = nodes[-1]
    for n in reversed(nodes[:-1]):
        r = node_hash(n, r)
    return r


def extend_compact(size: int, nodes: list[bytes], leaves: list[bytes]) -> tuple[int, list[bytes]] | None:
    """Append the leaf data ``leaves`` to the tree whose compact range is ``nodes``; returns the new
    size and compact range (None if ``nodes`` is malformed). One leaf hash per entry plus one node hash
    per merge: what a witness that reads the new entries spends to recompute the new root."""
    if len(nodes) != bin(size).count("1"):
        return None
    stack = [(k, n) for k, n in zip((k for k in range(size.bit_length() - 1, -1, -1) if size >> k & 1), nodes)]
    for data in leaves:
        h, k = leaf_hash(data), 0
        while stack and stack[-1][0] == k:
            h, k = node_hash(stack.pop()[1], h), k + 1
        stack.append((k, h))
        size += 1
    return size, [n for _, n in stack]
