"""Parse the Appendix F test cases out of the RFC 8554 text (tests/vectors/rfc8554.txt)."""

from __future__ import annotations

import re
from pathlib import Path

RFC = Path(__file__).parent / "vectors" / "rfc8554.txt"
_HEX = re.compile(r"^[0-9a-f]{2,}$")


def _section(lines: list[str], start: str, end: str) -> list[str]:
    i = next(k for k, l in enumerate(lines) if l.strip() == start)
    j = next(k for k in range(i + 1, len(lines)) if lines[k].strip().startswith(end))
    return lines[i + 1 : j]


def _hex(block: list[str]) -> bytes:
    out = []
    for line in block:
        if line.startswith(("RFC 8554", "McGrew")):
            continue  # page header / footer
        line = line.split("#")[0].split("|")[0]
        out += [t for t in line.split() if _HEX.match(t) and len(t) % 2 == 0]
    return bytes.fromhex("".join(out))


def _labelled(block: list[str], label: str) -> bytes:
    """Hex value of a labelled field, including continuation lines."""
    for k, line in enumerate(block):
        toks = line.split()
        if toks and toks[0] == label:
            vals = [toks[1]]
            for cont in block[k + 1 :]:
                ct = cont.split()
                if len(ct) == 1 and _HEX.match(ct[0]):
                    vals.append(ct[0])
                else:
                    break
            return bytes.fromhex("".join(vals))
    raise KeyError(label)


def load(case: int) -> dict:
    lines = RFC.read_text().splitlines()
    pub = _hex(_section(lines, f"Test Case {case} Public Key", f"Test Case {case} Message"))
    msg = _hex(_section(lines, f"Test Case {case} Message", f"Test Case {case} Signature"))
    end = "Test Case 2 Private Key" if case == 1 else "Authors' Addresses"
    sig = _hex(_section(lines, f"Test Case {case} Signature", end))
    out = {"pub": pub, "msg": msg, "sig": sig}
    if case == 2:
        priv = _section(lines, "Test Case 2 Private Key", "Test Case 2 Public Key")
        top = priv[: next(k for k, l in enumerate(priv) if "Second level" in l)]
        out["top_seed"] = _labelled(top, "SEED")
        out["top_I"] = _labelled(top, "I")
    return out
