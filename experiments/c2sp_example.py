"""Byte-level example of a PQ-FT checkpoint and cosignature message (supplement, Sec. S8).

Writes results/c2sp_example.txt: the operator-signed message, a witness's signed cosignature
message (with and without a policy line), and the wire layout with field lengths, all produced by
lbi.log.checkpoint. The encoding follows the C2SP checkpoint structure but is not wire-compatible
with C2SP (own signature headers, extension lines bound by every cosignature).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from lbi.log.checkpoint import KEY_ID_LEN, TIME_LEN, Checkpoint, cosig_message
from lbi.pq.schemes import get_scheme

OUT = Path(__file__).resolve().parents[1] / "results" / "c2sp_example.txt"


def main() -> None:
    h = lambda s: hashlib.sha256(s.encode()).digest()  # noqa: E731
    cp = Checkpoint("fw.example/pqft-log", 1_048_576, h("log root"), 4_242, h("revocation root"))
    lms, ml = get_scheme("lms-m24_h10-w8"), get_scheme("ml-dsa-44")
    lines = ["# operator-signed message (LMS index = epoch - e0)", cp.log_message().decode(),
             "# witness-signed message, provisioned policy (no policy line)", cosig_message(cp, 1_767_225_600).decode(),
             "# witness-signed message after a logged policy change",
             cosig_message(cp, 1_767_225_600, (h("policy entry 1"), None)).decode(),
             "# wire layout (bytes)",
             f"checkpoint body            {len(cp.body())}",
             f"operator key id + LMS sig  {KEY_ID_LEN} + {lms.sig_size} (SHA-256/192, h=10, w=8)",
             f"per cosignature            {KEY_ID_LEN} key id + {TIME_LEN} time + {ml.sig_size} ML-DSA-44 sig"]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
