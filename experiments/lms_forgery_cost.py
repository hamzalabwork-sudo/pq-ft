"""Expected cost of the two-signature LM-OTS reuse forgery, over random reuse pairs.

    python -m experiments.lms_forgery_cost   ->  results/lms_forgery_cost.csv

For each Winternitz parameter, draw many independent pairs of message digests
(Q_a, Q_b) at one reused index, take the leaked chain positions
m_i = min(a_i, b_i) over all message and checksum digits, and compute the exact
per-attempt success probability of the grind (``success_probability``); the
expected number of attempts is its inverse. The digests of hash outputs are
modelled as uniform. An attacker who holds several reused indices picks the
cheapest, so we also report the distribution of the minimum over four indices,
as in the executed A8 scenario.
"""
from __future__ import annotations

import csv
import random
import statistics
from pathlib import Path

from lbi.pq import lms as L
from experiments.lms_forgery import success_probability

OUT = Path(__file__).resolve().parents[1] / "results" / "lms_forgery_cost.csv"
PAIRS = 2000
SEED = 20261211


def digits(Q: bytes, ots: L.LmotsParams) -> list[int]:
    Qc = Q + L.u16(L._cksm(Q, ots))
    return [L._coef(Qc, i, ots.w) for i in range(ots.p)]


def attempts_for_pair(rng: random.Random, ots: L.LmotsParams) -> float:
    a = digits(rng.randbytes(ots.n), ots)
    b = digits(rng.randbytes(ots.n), ots)
    p = success_probability([min(x, y) for x, y in zip(a, b)], ots)
    return float("inf") if p == 0 else 1.0 / p


def quantiles(xs: list[float]) -> dict[str, float]:
    xs = sorted(xs)
    q = statistics.quantiles(xs, n=20)  # 5%, 10%, ..., 95%
    return {"min": xs[0], "p5": q[0], "p25": q[4], "median": statistics.median(xs), "p75": q[14],
            "p95": q[18], "max": xs[-1]}


def main() -> None:
    rng = random.Random(SEED)
    rows = []
    for name in ("LMOTS_SHA256_N24_W4", "LMOTS_SHA256_N24_W8"):
        ots = L.lmots_params(name)
        single = [attempts_for_pair(rng, ots) for _ in range(PAIRS)]
        best_of_4 = [min(single[i:i + 4]) for i in range(0, PAIRS, 4)]
        for label, xs in (("one reused index", single), ("cheapest of 4 reused indices", best_of_4)):
            row = {"lmots": name, "w": ots.w, "case": label, "samples": len(xs), "seed": SEED}
            row.update({f"attempts_{k}": f"{v:.3e}" for k, v in quantiles(xs).items()})
            rows.append(row)
            print(row)
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT.relative_to(OUT.parents[1])}")


if __name__ == "__main__":
    main()
