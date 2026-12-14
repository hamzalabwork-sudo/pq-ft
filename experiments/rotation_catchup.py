"""Bytes a device downloads to catch up across one logged operator-key rotation.

    python -m experiments.rotation_catchup

A log of 2^20 - 1 entries; the operator (Ed25519) rotates to log-indexed LMS with
``rotate_key(logged=True)``: the rotation entry becomes entry 2^20 - 1 and the
announcing checkpoint (old key, epoch e0 - 1) has size s = 2^20. A device that was
offline since size s_old must (1) adopt the announcing checkpoint, (2) apply the
rotation package (entry + inclusion proof at s = 2^20), (3) adopt the newest
checkpoint (new key). Without a rotation it would do only (3) with one consistency
proof s_old -> s_new. Everything is measured on the objects the code produces;
witness cosignatures are real ML-DSA-44 signatures (k = 4 of n = 5 delivered).
"""
from __future__ import annotations

import copy
import csv
from pathlib import Path

from lbi.log.tlog import TransparencyLog
from lbi.log.verifier import DeviceVerifier, TrustPolicy
from lbi.log.witness import Witness
from lbi.pq.schemes import get_scheme

ROOT = Path(__file__).resolve().parents[1]
ED, ML = get_scheme("ed25519"), get_scheme("ml-dsa-44")
NEW = get_scheme("lms-m24_h10-w4")
ORIGIN = "vendor.example/fw-log"
HASH = 32
N_W, K = 5, 4


def main(log2_size: int = 20, s_old: int | None = None, after: int = 1000) -> dict:
    s = 2 ** log2_size
    s_old = s_old if s_old is not None else s // 2 + 12345
    op = ED.keygen(b"op")
    log = TransparencyLog(ORIGIN, ED, op)
    ws = [Witness(f"w{i}", ML, ML.keygen(b"w%d" % i), ED, op.pk, ORIGIN) for i in range(N_W)]
    policy = TrustPolicy(ORIGIN, ED, op.pk, {w.name: (ML, w.key.pk) for w in ws}, K)
    for i in range(s_old):
        log.append(b"entry-%d" % i)
    old = log.checkpoint()
    for w in ws[:K]:
        old.cosigs.append(w.cosign(old, [], 0)[0])
    dev = DeviceVerifier(copy.deepcopy(policy))
    assert dev.adopt(old, [])[0]
    for i in range(s_old, s - 1):
        log.append(b"entry-%d" % i)
    new = NEW.keygen(b"pq-op")
    e0 = log.rotate_key(NEW, new, log_indexed=True, logged=True)
    ann = log.checkpoint()
    assert ann.checkpoint.size == s and ann.checkpoint.epoch == e0 - 1
    for w in ws[:K]:
        cs, why = w.cosign(ann, log.consistency_proof(s_old, s), 1, rotations=log.rotation_delta(s_old, s))
        assert cs is not None, why
        ann.cosigs.append(cs)
    for i in range(after):
        log.append(b"entry-new-%d" % i)
    latest = log.checkpoint()
    for w in ws[:K]:
        cs, why = w.cosign(latest, log.consistency_proof(s, log.size), 2)
        assert cs is not None, why
        latest.cosigs.append(cs)
    s_new = latest.checkpoint.size

    pkg = log.rotation_package(e0)
    c_ann = log.consistency_proof(s_old, s)
    c_after = log.consistency_proof(s, s_new)
    c_direct = log.consistency_proof(s_old, s_new)
    # the catch-up, executed
    assert dev.adopt(latest, c_direct) == (False, "bad log signature")
    assert dev.adopt(ann, c_ann)[0]
    assert dev.apply_rotation(pkg.entry, pkg.index, list(pkg.inclusion))[0]
    ok, why = dev.adopt(latest, c_after)
    assert ok, why

    r = {
        "s": s, "s_old": s_old, "s_new": s_new, "old_key": ED.name, "new_key": NEW.name,
        "rotation_entry_bytes": len(pkg.entry),
        "inclusion_proof_hashes": len(pkg.inclusion),
        "inclusion_proof_bytes": HASH * len(pkg.inclusion),
        "index_bytes": 8,
        "announcing_checkpoint_wire_bytes": ann.wire_size(),
        "announcing_checkpoint_cosigs": len(ann.cosigs),
        "consistency_with_rotation_bytes": HASH * (len(c_ann) + len(c_after)),
        "consistency_direct_bytes": HASH * len(c_direct),
    }
    r["rotation_package_bytes"] = r["rotation_entry_bytes"] + r["index_bytes"] + r["inclusion_proof_bytes"]
    r["extra_total_bytes"] = (r["rotation_package_bytes"] + r["announcing_checkpoint_wire_bytes"]
                              + r["consistency_with_rotation_bytes"] - r["consistency_direct_bytes"])
    path = ROOT / "results" / "rotation_catchup.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(r))
        w.writeheader()
        w.writerow(r)
    for k, v in r.items():
        print(f"{k:36s} {v}")
    print("wrote results/rotation_catchup.csv")
    return r


if __name__ == "__main__":
    main()
