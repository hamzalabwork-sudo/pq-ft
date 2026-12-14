"""Poseidon over the BN254 scalar field, identical to circomlibjs 0.1.7 / circomlib 2.0.5.

The round constants and MDS matrices for 1..5 inputs (state width t = 2..6) are exported from
circomlibjs by zk/scripts/export_poseidon_constants.mjs into poseidon_constants.json; tests check
known vectors and, when zk/node_modules exists, equality with circomlibjs. ``poseidon(xs)`` is
circomlibjs' ``poseidon(xs)`` (initial state 0, one output) and circomlib's ``Poseidon(n)``.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

P = 21888242871839275222246405745257275088548364400416034343698204186575808495617  # BN254 scalar field


@lru_cache(maxsize=None)
def _params(t: int) -> tuple[int, int, tuple[int, ...], tuple[tuple[int, ...], ...]]:
    data = json.loads((Path(__file__).with_name("poseidon_constants.json")).read_text())
    key = str(t)
    if key not in data["C"]:
        raise ValueError(f"no Poseidon constants for {t - 1} inputs")
    c = tuple(int(x, 16) for x in data["C"][key])
    m = tuple(tuple(int(x, 16) for x in row) for row in data["M"][key])
    return data["nRoundsF"], data["nRoundsP"][key], c, m


def poseidon(inputs: list[int] | tuple[int, ...]) -> int:
    t = len(inputs) + 1
    rf, rp, c, m = _params(t)
    state = [0] + [x % P for x in inputs]
    for r in range(rf + rp):
        base = r * t
        state = [(a + c[base + i]) % P for i, a in enumerate(state)]
        if r < rf // 2 or r >= rf // 2 + rp:
            state = [pow(a, 5, P) for a in state]
        else:
            state[0] = pow(state[0], 5, P)
        state = [sum(mij * a for mij, a in zip(row, state)) % P for row in m]
    return state[0]
