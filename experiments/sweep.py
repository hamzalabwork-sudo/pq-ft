"""Sensitivity of device cost to the quorum (k, n), log size s, revocation depth D, and amortisation.

    python -m experiments.sweep

Inputs are measured, not assumed:
  * per-cosignature and checkpoint bytes come from results/bundle_sizes.csv (real signatures);
  * inclusion/consistency proof bytes and SHA-256 blocks are measured on real logs for
    s = 2^8..2^16 and checked against 32*ceil(log2 s) bytes and 2*ceil(log2 s)+1 blocks, which
    are then used up to 2^32;
  * non-revocation proof bytes and blocks are measured on real sparse Merkle trees.
Cycle counts use the paper's constants (pqm4 / Owens et al. verify cycles; 4,870 cycles per
SHA-256 block) on a 168 MHz Cortex-M4.

LMS heights: signature/key sizes are exact (RFC 8554); verification blocks are metered for one
message at h = 5 and h = 10 and extrapolated; the exact EXPECTED, largest attainable and loose
p*(2^w-1)-bound block counts (lbi.pq.costs.lms_verify_blocks) are reported alongside; key
generation counts hash calls.

LMS witnesses: the per-cosignature verification cost is the exact expected SHA-256 block count of
one verification of the cosignature message (lbi.pq.costs) x 4,870 cycles, the basis of Table I.
(Until the revision this used a stale metered count, (17314 - 3404) / 4 blocks.)

Quorum: byzantine_tolerated = 2k - n - 1 (safety, Theorem 1); byzantine_with_liveness = the
largest f that keeps safety AND still lets new checkpoints gather k cosignatures when the f
Byzantine witnesses withhold theirs (f <= n - k, no other witness offline): min(2k-n-1, n-k), >= 0.
The per-block constant's calibration range (4,718-5,029 cycles, the two Campos et al. points) is
reported as a band.

Writes results/sweep_quorum.csv, sweep_logsize.csv, sweep_revocation.csv, sweep_amortisation.csv,
sweep_lms_height.csv.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

from lbi.crypto.hashing import metered
from lbi.merkle.sparse import SparseMerkleTree, key_of, verify_non_membership
from lbi.merkle.tree import MerkleTree, verify_inclusion
from lbi.pq import lms as L
from lbi.pq.costs import (COSTS, lms_scheme_params, lms_verify_blocks, lms_verify_chain_steps_sd)
from lbi.pq.schemes import get_scheme

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CYC_PER_BLOCK = 4870
MHZ = 168e6
SCHEMES = ["ed25519", "falcon-512", "lms-m24_h10-w8", "ml-dsa-44", "ml-dsa-87", "slh-dsa-sha2-128s"]


def bundle() -> dict[str, dict]:
    with open(RES / "bundle_sizes.csv") as fh:
        rows = {r["witness_scheme"]: r for r in csv.DictReader(fh)}
    # SHA-256 blocks the device spends on the operator signature and the consistency proof,
    # metered with stateless (Ed25519) witnesses, whose verification is counted separately.
    op_blocks = int(rows["ed25519"]["adopt_sha256_blocks"])
    global COSIG_MSG_BYTES, LOG_MSG_BYTES
    COSIG_MSG_BYTES = int(rows["ed25519"]["cosig_msg_bytes"])
    LOG_MSG_BYTES = int(rows["ed25519"]["log_msg_bytes"])
    out = {}
    for name, r in rows.items():
        k = int(r["k"])
        cos = int(r["cosig_bytes_total"]) / k
        out[name] = {"cosig": cos, "ckpt_base": int(r["checkpoint_bytes"]) - int(r["cosig_bytes_total"]),
                     "op_blocks": op_blocks, "k": k, "log_size": int(r["log_size"]),
                     "nonrev_bytes": int(r["nonrevocation_bytes"]), "nonrev_blocks": int(r["nonrevocation_sha256_blocks"]),
                     "incl_blocks": int(r["inclusion_sha256_blocks"])}
    return out


COSIG_MSG_BYTES = 166  # set from bundle_sizes.csv by bundle()
LOG_MSG_BYTES = 158


def lms_blocks(name: str, msg_len: int, case: str = "expected") -> float:
    lp, op = L.lms_params(lms_scheme_params(name)[0]), L.lmots_params(lms_scheme_params(name)[1])
    return lms_verify_blocks(lp, op, msg_len, case)["total"]


def witness_cycles(name: str) -> float:
    c = COSTS.get(name)
    if c and c.verify_cycles_m4:
        return c.verify_cycles_m4
    if name.startswith("lms"):
        # expected SHA-256 blocks of one cosignature verification (same basis as Table I)
        return lms_blocks(name, COSIG_MSG_BYTES) * CYC_PER_BLOCK
    raise KeyError(name)


def quorum(b: dict) -> list[dict]:
    rows = []
    for n in (3, 5, 7, 9):
        for k in range(n // 2 + 1, n + 1):
            f_safe = 2 * k - n - 1          # Theorem 1: safe while f < 2k - n
            if f_safe < 0:
                continue
            for s in ("ed25519", "ml-dsa-44", "falcon-512", "lms-m24_h10-w8"):
                x = b[s]
                adopt = x["ckpt_base"] + k * x["cosig"] + 32 * 21  # worst-case consistency at s = 2^20
                rows.append({"n": n, "k": k, "byzantine_tolerated": f_safe, "offline_tolerated": n - k,
                             "witness_scheme": s, "adopt_bytes": round(adopt),
                             "witness_verify_ms": round(k * witness_cycles(s) / MHZ * 1e3, 1),
                             "device_key_bytes": n * get_scheme(s).pk_size,
                             "byzantine_with_liveness": max(0, min(2 * k - n - 1, n - k))})
    return rows


def logsize() -> list[dict]:
    rows = []
    tree = MerkleTree()
    for e in range(8, 17, 2):
        while len(tree) < (1 << e):
            tree.append(b"manifest-%d" % len(tree))
        s = len(tree)
        idx = s - 1
        proof = tree.inclusion_proof(idx, s)
        root = tree.root(s)
        with metered() as m:
            assert verify_inclusion(b"manifest-%d" % idx, idx, s, proof, root)
        worst = max(len(tree.consistency_proof(o, s)) for o in range(1, s, max(1, s // 257)))
        rows.append({"log2_size": e, "measured": True, "inclusion_bytes": 32 * len(proof),
                     "inclusion_blocks": m.blocks, "worst_consistency_bytes_sampled": 32 * worst})
    for e in range(18, 33, 2):
        rows.append({"log2_size": e, "measured": False, "inclusion_bytes": 32 * e,
                     "inclusion_blocks": 2 * e + 1, "worst_consistency_bytes_sampled": ""})
    for r in rows:
        e = r["log2_size"]
        r["formula_inclusion_bytes"] = 32 * e
        r["formula_blocks"] = 2 * e + 1
        r["worst_consistency_bytes_bound"] = 32 * (e + 1)
        r["inclusion_ms_m4"] = round(r["inclusion_blocks"] * CYC_PER_BLOCK / MHZ * 1e3, 2)
        print(r)
    return rows


def revocation() -> list[dict]:
    rows = []
    for R in (1_000, 10_000):
        for D in (64, 128, 192, 256):
            smt = SparseMerkleTree(D)
            for i in range(R):
                smt.set(key_of(b"revoked-%d" % i, D), b"r")
            sizes, blocks = [], []
            for j in range(20):
                key = key_of(b"manifest-%d" % j, D)
                p = smt.prove(key)
                with metered() as m:
                    assert verify_non_membership(key, p, smt.root, D)
                sizes.append(p.wire_size())
                blocks.append(m.blocks)
            bl = sum(blocks) / len(blocks)
            rows.append({"revoked": R, "depth": D, "proof_bytes_mean": round(sum(sizes) / len(sizes), 1),
                         "sha256_blocks": round(bl, 1), "verify_ms_m4": round(bl * CYC_PER_BLOCK / MHZ * 1e3, 1),
                         # collision bound for D-bit keys among R + N items: classical 2^(D/2), quantum 2^(D/3)
                         "classical_collision_bits": D // 2, "quantum_collision_bits": D // 3})
            print(rows[-1])
    return rows


def amortisation(b: dict) -> list[dict]:
    rows = []
    for s in SCHEMES:
        x = b[s]
        k = x["k"]
        adopt_b = x["ckpt_base"] + k * x["cosig"] + 480
        adopt_ms = (k * witness_cycles(s) + x["op_blocks"] * CYC_PER_BLOCK) / MHZ * 1e3
        check_b = 32 * 20 + x["nonrev_bytes"]
        check_ms = (x["incl_blocks"] + x["nonrev_blocks"]) * CYC_PER_BLOCK / MHZ * 1e3
        for m in (1, 2, 5, 10, 20, 50, 100):
            rows.append({"witness_scheme": s, "checks_per_adoption": m,
                         "bytes_per_check": round((adopt_b + m * check_b) / m),
                         "ms_per_check": round((adopt_ms + m * check_ms) / m, 1),
                         "adopt_share_bytes": round(adopt_b / (adopt_b + m * check_b), 3),
                         # m at which the adoption is half of the total
                         "m_half_bytes": round(adopt_b / check_b, 1), "m_half_ms": round(adopt_ms / check_ms, 1)})
    return rows


CYC_BAND = (4718, 5029)  # calibration points of the per-block constant (lbi.pq.costs)


def lms_heights() -> list[dict]:
    """Verification blocks are measured with the hash meter at h = 5 and h = 10 and
    extended by 2 SHA-256 blocks per extra tree level (one 70-byte interior-node hash);
    the extension is checked against the h = 10 measurement."""
    from lbi.pq import lms as L
    from lbi.pq.schemes import LMSScheme

    def measure(h: int, w: int) -> int:
        sch = LMSScheme(f"LMS_SHA256_M24_H{h}", f"LMOTS_SHA256_N24_W{w}")
        kp = sch.keygen(b"sweep")
        sig = sch.sign(kp.sk, b"lbi-checkpoint/v1\nexample\n", index=3)
        with metered() as m:
            assert sch.verify(kp.pk, b"lbi-checkpoint/v1\nexample\n", sig)
        return m.blocks

    rows = []
    for w in (4, 8):
        base = measure(5, w)
        check = measure(10, w)
        assert abs(check - (base + 2 * 5)) <= 0.05 * check, (w, base, check)  # chain lengths vary per message
        for h in (5, 10, 15, 20, 25):
            lp, op = L.lms_params(f"LMS_SHA256_M24_H{h}"), L.lmots_params(f"LMOTS_SHA256_N24_W{w}")
            blocks = base + 2 * (h - 5)
            # per leaf: p seed derivations, p(2^w-1) chain steps, the OTS public-key hash and the
            # leaf hash; plus 2^h-1 interior nodes (matches the counted liboqs keygen, lms_keygen.py)
            keygen_calls = 2**h * (op.p * 2**w + 2) + (2**h - 1)
            rows.append({"h": h, "w": w, "epochs": 2**h, "years_at_1_per_hour": round(2**h / 24 / 365.25, 2),
                         "sig_bytes": L.lms_sig_len(lp, op), "pk_bytes": L.lms_pub_len(lp),
                         "verify_blocks": blocks, "measured": h == 5 or h == 10,
                         "verify_blocks_h10_measured": check,
                         "verify_ms_m4": round(blocks * CYC_PER_BLOCK / MHZ * 1e3, 1),
                         "verify_ms_m4_lo": round(blocks * CYC_BAND[0] / MHZ * 1e3, 1),
                         "verify_ms_m4_hi": round(blocks * CYC_BAND[1] / MHZ * 1e3, 1),
                         "keygen_hash_calls": keygen_calls})
            # exact expected / largest attainable / p*(2^w-1) bound for the checkpoint message
            ex, mx, bd = (lms_verify_blocks(lp, op, LOG_MSG_BYTES, c)["total"] for c in ("expected", "max", "bound"))
            rows[-1].update({"msg_bytes": LOG_MSG_BYTES, "verify_blocks_expected": round(ex, 2),
                             "verify_blocks_sd": round(lms_verify_chain_steps_sd(op), 1),
                             "verify_blocks_max": mx, "verify_blocks_bound": bd,
                             "verify_ms_expected": round(ex * CYC_PER_BLOCK / MHZ * 1e3, 1),
                             "verify_ms_expected_lo": round(ex * CYC_BAND[0] / MHZ * 1e3, 1),
                             "verify_ms_expected_hi": round(ex * CYC_BAND[1] / MHZ * 1e3, 1),
                             "verify_ms_max": round(mx * CYC_PER_BLOCK / MHZ * 1e3, 1),
                             "verify_ms_bound": round(bd * CYC_PER_BLOCK / MHZ * 1e3, 1)})
            print(rows[-1])
    return rows


def write(name: str, rows: list[dict]) -> None:
    with open(RES / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote results/" + name)


def main() -> None:
    b = bundle()
    write("sweep_quorum.csv", quorum(b))
    write("sweep_logsize.csv", logsize())
    write("sweep_revocation.csv", revocation())
    write("sweep_amortisation.csv", amortisation(b))
    write("sweep_lms_height.csv", lms_heights())


if __name__ == "__main__":
    main()
