"""Poseidon trees of the compliance circuit, identical to the JS builders in zk/scripts.

* ``PoseidonMerkleTree``: binary tree of fixed depth, nodes Poseidon(left, right), empty leaves 0
  (empty subtrees of height h hash to zeros[h]); the circuit's ``MerkleRoot`` template.
* ``PoseidonSMT``: circomlib's sparse Merkle tree (circomlibjs smt.js with Poseidon hashes): a key
  sits at the shallowest level where its low-order bits (bit i at level i) separate it from every
  other key; leaves Poseidon(key, value, 1), interior nodes Poseidon(left, right), empty 0. The root
  depends only on the set of (key, value) pairs, not on the insertion order. ``exclusion`` gives the
  inputs of circomlib's ``SMTVerifier`` in exclusion mode (fnc = 1).
"""

from __future__ import annotations

from dataclasses import dataclass

from .poseidon import poseidon


class PoseidonMerkleTree:
    def __init__(self, leaves: list[int], depth: int):
        if len(leaves) > 1 << depth:
            raise ValueError(f"{len(leaves)} leaves do not fit a tree of depth {depth}")
        self.depth = depth
        self.zeros = [0]
        for _ in range(depth):
            self.zeros.append(poseidon([self.zeros[-1], self.zeros[-1]]))
        self.levels = [list(leaves)]
        for h in range(depth):
            cur = self.levels[h]
            nxt = [poseidon([cur[j], cur[j + 1] if j + 1 < len(cur) else self.zeros[h]])
                   for j in range(0, len(cur), 2)]
            self.levels.append(nxt or [self.zeros[h + 1]])

    @property
    def root(self) -> int:
        return self.levels[self.depth][0]

    def path(self, index: int) -> tuple[list[int], list[int]]:
        """(siblings, path bits) from the leaf up; bit 0: the node is a left child."""
        siblings, bits = [], []
        for h in range(self.depth):
            s = index ^ 1
            siblings.append(self.levels[h][s] if s < len(self.levels[h]) else self.zeros[h])
            bits.append(index & 1)
            index >>= 1
        return siblings, bits


@dataclass(frozen=True)
class Exclusion:
    siblings: list[int]  # padded with zeros to the circuit's levels
    old_key: int
    old_value: int
    is_old0: int
    depth_used: int  # siblings before padding


class PoseidonSMT:
    def __init__(self, items: dict[int, int] | None = None):
        self.items: dict[int, int] = dict(items or {})
        self._cache: dict[tuple[int, int], int] = {}

    def insert(self, key: int, value: int = 1) -> None:
        if key in self.items:
            raise ValueError("key already in the tree")
        self.items[key] = value
        self._cache.clear()

    def _node(self, keys: list[int], level: int, prefix: int) -> int:
        if not keys:
            return 0
        if len(keys) == 1:
            k = keys[0]
            return poseidon([k, self.items[k], 1])
        c = self._cache.get((level, prefix))
        if c is None:
            left = [k for k in keys if not (k >> level) & 1]
            right = [k for k in keys if (k >> level) & 1]
            c = poseidon([self._node(left, level + 1, prefix), self._node(right, level + 1, prefix | 1 << level)])
            self._cache[(level, prefix)] = c
        return c

    @property
    def root(self) -> int:
        return self._node(sorted(self.items), 0, 0)

    def exclusion(self, key: int, levels: int) -> Exclusion:
        """Non-membership proof of ``key`` (circomlibjs smt.find for an absent key)."""
        if key in self.items:
            raise KeyError("key is in the tree")
        keys, level, prefix, siblings = sorted(self.items), 0, 0, []
        while len(keys) > 1:
            bit = (key >> level) & 1
            same = [k for k in keys if (k >> level) & 1 == bit]
            other = [k for k in keys if (k >> level) & 1 != bit]
            siblings.append(self._node(other, level + 1, prefix | (1 - bit) << level))
            keys, prefix, level = same, prefix | bit << level, level + 1
        used = len(siblings)
        if used > levels:
            raise ValueError(f"SMT path of {used} levels exceeds the circuit's {levels}")
        siblings += [0] * (levels - used)
        if keys:
            return Exclusion(siblings, keys[0], self.items[keys[0]], 0, used)
        return Exclusion(siblings, 0, 0, 1, used)
