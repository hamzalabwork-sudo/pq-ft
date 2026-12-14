"""Complexity and catch-up cost per design.

    python -m experiments.complexity

Writes
  results/complexity.csv  lines of code (excluding comments, docstrings and blank lines) of the
                          modules each design needs, services to operate, trust assumption
  results/catchup.csv     bytes a device downloads to catch up after being offline for T, for the
                          log designs (one checkpoint adoption) and the PoA light client (B2,
                          every header since its last sync)
"""
from __future__ import annotations

import csv
import io
import re
import tokenize
from pathlib import Path

from lbi.baseline.minichain import PoAChain
from lbi.pq.schemes import get_scheme

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "lbi"

COMMON = ["crypto/hashing.py", "merkle/tree.py", "merkle/sparse.py", "pq/schemes.py", "app/firmware.py"]
DESIGNS = {
    "PQ-FT": dict(modules=COMMON + ["pq/lms.py", "log/checkpoint.py", "log/tlog.py", "log/witness.py",
                                     "log/verifier.py"],
                  services="log operator; n witnesses",
                  trust="fewer than 2k-n witnesses misbehave", pq="yes"),
    "B1": dict(modules=COMMON + ["log/checkpoint.py", "log/tlog.py", "log/verifier.py"],
               services="log operator", trust="the operator", pq="depends on key"),
    "B2": dict(modules=COMMON + ["baseline/minichain.py"], services="N validators",
               trust="at most floor(N/2) validators misbehave", pq="no (classical validators)"),
    "B3": dict(modules=[], solidity=["FirmwareRegistry.sol"],
               services="Ethereum network (external); vendor account",
               trust="Ethereum consensus and light-client committee", pq="vendor signature only"),
}


def py_loc(path: Path) -> int:
    lines = set()
    toks = tokenize.generate_tokens(io.StringIO(path.read_text(encoding="utf-8")).readline)
    prev = tokenize.NEWLINE
    for tok in toks:
        skip = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
                tokenize.ENDMARKER}
        is_doc = tok.type == tokenize.STRING and prev in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT)
        if tok.type not in skip and not is_doc:
            lines.update(range(tok.start[0], tok.end[0] + 1))
        if tok.type not in (tokenize.NL, tokenize.COMMENT):
            prev = tok.type
    return len(lines)


def sol_loc(path: Path) -> int:
    text = re.sub(r"/\*.*?\*/", "", path.read_text(encoding="utf-8"), flags=re.S)
    return sum(1 for line in text.splitlines() if line.strip() and not line.strip().startswith("//"))


def complexity() -> list[dict]:
    rows = []
    for name, d in DESIGNS.items():
        py = sum(py_loc(SRC / m) for m in d["modules"])
        sol = sum(sol_loc(ROOT / "eth" / "src" / s) for s in d.get("solidity", []))
        rows.append({"design": name, "python_loc": py, "solidity_loc": sol, "modules": len(d["modules"]),
                     "services": d["services"], "trust": d["trust"], "post_quantum": d["pq"]})
    return rows


def header_bytes(scheme_name: str) -> int:
    s = get_scheme(scheme_name)
    keys = [s.keygen(b"v%d" % i) for i in range(5)]
    c = PoAChain(s, keys)
    for i in range(3):
        c.seal(i, 1_800_000_000 + i)
    return max(b.header.wire_size() for b in c.blocks)


def catchup(adopt_bytes: dict[str, int], log2_size: int = 20) -> list[dict]:
    rows = []
    block_time = 60  # seconds, equal to the log's checkpoint cadence (one per minute)
    # Log designs: one adoption whatever the gap. Its consistency proof has at most
    # ceil(log2 s)+1 hashes (checked exhaustively for s <= 1024 in tests/test_merkle.py).
    worst_cons = (log2_size + 1) * 32
    for offline_h in (1, 24, 24 * 7, 24 * 30):
        blocks = offline_h * 3600 // block_time
        row = {"offline_hours": offline_h, "blocks_missed": blocks}
        for w, b in adopt_bytes.items():
            row[f"log_{w}"] = b - 480 + worst_cons  # replace the measured 64-entry proof by the worst case
        for v in ("ed25519", "ml-dsa-44"):
            row[f"poa_{v}"] = blocks * header_bytes(v)
        # BFT-finality chain with a skipping light client (Tendermint-style): with a static
        # validator set the device verifies only the newest header and its commit, signed by
        # > 2/3 of the 5 validators (4 signatures); independent of the gap. Validator-set
        # changes would add intermediate headers (bisection).
        q = 2 * 5 // 3 + 1
        for v in ("ed25519", "ml-dsa-44"):
            sig = get_scheme(v).sig_size
            row[f"bft_skip_{v}"] = header_bytes(v) - sig + q * (2 + sig)
        # the same at PQ-FT's fault tolerance f = 2 (k = 4 of n = 5 witnesses tolerate two Byzantine
        # ones): N = 3f + 1 = 7 validators, commits of q = 2f + 1 = 5 signatures
        q7 = 2 * 7 // 3 + 1
        for v in ("ed25519", "ml-dsa-44"):
            sig = get_scheme(v).sig_size
            row[f"bft_skip_f2_{v}"] = header_bytes(v) - sig + q7 * (2 + sig)
        rows.append(row)
    return rows


def write(name: str, rows: list[dict]) -> None:
    with open(ROOT / "results" / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote results/" + name)


def main() -> None:
    rows = complexity()
    for r in rows:
        print(r)
    write("complexity.csv", rows)
    adopt = {r["witness_scheme"]: int(r["adopt_bytes"])
             for r in csv.DictReader(open(ROOT / "results" / "bundle_sizes.csv"))
             if r["witness_scheme"] in ("ed25519", "ml-dsa-44")}
    rows = catchup(adopt)
    for r in rows:
        print(r)
    print("header bytes:", {v: header_bytes(v) for v in ("ed25519", "ml-dsa-44")},
          "worst consistency proof:", 21 * 32, "B")
    write("catchup.csv", rows)


if __name__ == "__main__":
    main()
