"""Published device-cost figures for signature schemes on an ARM Cortex-M4.

Every number carries its source. ``None`` means "no citable figure yet" — the
experiments refuse to print a device cost for such a scheme until it is filled
in from a primary source.

Primary source for ML-DSA, Falcon and SLH-DSA cycle counts: pqm4 benchmark
table (mupq/pqm4, master branch, read 2026-12),
https://raw.githubusercontent.com/mupq/pqm4/master/benchmarks.md
Board attribution: since the NIST round-4 update pqm4 measures on the
NUCLEO-L4R5ZI board (STM32L4R5ZI, Cortex-M4F; README "Switch to the
Nucleo-L4R5ZI board as the default board for measurements"), not on an STM32F4.
Benchmarks run with the core clocked low so that flash has no wait states:
common/hal-opencm3.c sets 20 MHz in CLOCK_BENCHMARK mode for this board (the
README still says "24MHz", the figure of the older STM32F4 Discovery setup).
Cycle counts are therefore wait-state-free; at 168 MHz on an STM32F407 (ART
accelerator on) they are a slight underestimate.
Sizes: FIPS 204 (ML-DSA), FIPS 205 (SLH-DSA), Falcon spec (FN-DSA, FIPS 206 draft
status), RFC 8032 (Ed25519), RFC 8554 / SP 800-208 (LMS, computed exactly).
"""

from __future__ import annotations

from dataclasses import dataclass

from . import lms as L

PQM4 = "pqm4 benchmarks.md (Cortex-M4F, NUCLEO-L4R5ZI / STM32L4R5ZI at 20 MHz, no flash wait states), read 2026-12"


@dataclass(frozen=True)
class SchemeCost:
    name: str
    pk_bytes: int
    sig_bytes: int
    verify_cycles_m4: int | None
    sign_cycles_m4: int | None
    verify_stack_bytes: int | None
    source: str
    note: str = ""


COSTS: dict[str, SchemeCost] = {
    c.name: c
    for c in [
        SchemeCost("ed25519", 32, 64, 767_180, None, None,
                   "Owens et al., IEEE TCAS-I 2024, DOI 10.1109/TCSI.2024.3384414, Table V",
                   "Cortex-M4 assembly, verification at 168 MHz; 715,981 cycles at 24 MHz"),
        SchemeCost("ml-dsa-44", 1312, 2420, 1_421_623, 3_943_121, 8_912, PQM4,
                   "m4f; m4fstack verify stack 2,584 B"),
        SchemeCost("ml-dsa-65", 1952, 3309, 2_415_944, 6_193_171, None, PQM4, "m4f"),
        SchemeCost("ml-dsa-87", 2592, 4627, 4_193_104, 7_947_380, None, PQM4, "m4f"),
        SchemeCost("falcon-512", 897, 666, 396_949, 22_469_685, 2_976, PQM4,
                   "listed as fndsa_provisional-512; FIPS 206 not final"),
        SchemeCost("slh-dsa-sha2-128s", 32, 7856, 7_471_794, 7_660_000_000, 2_000, PQM4,
                   "sphincs-sha2-128s-simple (clean); sign ~7.66 G; stack ~2 KB"),
        SchemeCost("slh-dsa-shake-128f", 32, 17088, 70_500_000, 1_180_000_000, None, PQM4,
                   "sphincs-shake-128f-simple; rounded"),
    ]
}

# Cycles per SHA-256 compression (64-byte block) on Cortex-M4. Used to turn exact
# hash counts (LMS, Merkle proofs) into cycles. No peer-reviewed per-block figure
# was found, so we CALIBRATE it: Campos et al. (AFRICACRYPT 2020, LNCS 12174,
# DOI 10.1007/978-3-030-51938-4_13, Table 10) measured LMS verification on a
# Cortex-M4 (SHA-256, h=10, reference C code): 2,658,884 cycles (LM-OTS W4) and
# 22,424,231 cycles (W8). Our exact hash meter counts 563.5 and 4,459.3 SHA-256
# blocks per verification for the same parameters -> 4,718 and 5,029 cycles/block.
# We use their mean. Consistent with the Oryx CycloneCRYPTO vendor benchmark
# (~76 cycles/byte, ~4.9k cycles/block, STM32F439). Reference-C => upper bound.
SHA256_BLOCK_CYCLES_M4: int = 4_870

# Measured LMS verification cycles, Campos et al. 2020 (Tables 9-10), SHA-256 n=32.
CAMPOS_LMS_VERIFY = {("LMS_SHA256_M32_H10", "LMOTS_SHA256_N32_W4"): 2_658_884,
                     ("LMS_SHA256_M32_H10", "LMOTS_SHA256_N32_W8"): 22_424_231,
                     ("LMS_SHA256_M32_H5", "LMOTS_SHA256_N32_W4"): 2_576_515,
                     ("LMS_SHA256_M32_H5", "LMOTS_SHA256_N32_W8"): 23_252_036}


def lms_expected_verify_hash_calls(lms: L.LmsParams, ots: L.LmotsParams) -> float:
    """Expected SHA-256 calls for one LMS verification, assuming uniform message
    digits (checksum digits are not uniform; use the hash meter for exact counts):
    1 (message hash) + p*(2^w-1)/2 (chains) + 1 (OTS public key) + 1 (leaf) + h."""
    return 3 + lms.h + ots.p * (2**ots.w - 1) / 2


CHECKPOINT_MSG_BYTES = 158  # operator-signed checkpoint message in bundle_sizes (s = 2^20); cosig: 166


def lms_cost(lms_name: str, ots_name: str, msg_len: int = CHECKPOINT_MSG_BYTES) -> SchemeCost:
    """Table I basis for LMS: EXACT expected SHA-256 blocks of one verification (lms_verify_blocks)
    x SHA256_BLOCK_CYCLES_M4. Revision note: this function used to approximate the block count as
    (expected hash calls - h) + 2h, ignoring the multi-block OTS-key and message hashes and the
    non-uniform checksum digits (e.g. 16,256,060 cycles for M24_H10/N24_W8); it now uses the exact
    expectation (16,884,509 cycles for a 158-B message), validated against the hash meter."""
    lms, ots = L.lms_params(lms_name), L.lmots_params(ots_name)
    calls = lms_expected_verify_hash_calls(lms, ots)
    blocks = lms_verify_blocks(lms, ots, msg_len, "expected")["total"]
    cycles = None if SHA256_BLOCK_CYCLES_M4 is None else round(blocks * SHA256_BLOCK_CYCLES_M4)
    return SchemeCost(
        f"{lms.name}/{ots.name}", L.lms_pub_len(lms), L.lms_sig_len(lms, ots), cycles, None, None,
        "RFC 8554 / SP 800-208 (sizes exact); cycles = expected SHA-256 blocks x SHA256_BLOCK_CYCLES_M4",
        f"~{calls:.0f} hash calls, {blocks:.2f} SHA-256 blocks per verify (expected, {msg_len}-B message)",
    )


# --- Exact SHA-256 block accounting of one LMS verification ---------------------------------
# The hash meter (lbi.crypto.hashing) counts ceil((len + 9) / 64) compression blocks per call.
# One RFC 8554 verification (Algorithm 4b + 6a) hashes, for n = m bytes:
#   message      I(16) || q(4) || D_MESG(2) || C(n) || msg            -> blocks(22 + n + |msg|)
#   chain steps  I || q || i(2) || j(1) || tmp(n), one call per step  -> blocks(23 + n) each (=1)
#   OTS key      I || q || D_PBLC(2) || z_0..z_{p-1}                  -> blocks(22 + p*n)
#   leaf         I || r(4) || D_LEAF(2) || Kc(n)                       -> blocks(22 + n)      (=1)
#   path         I || r || D_INTR(2) || left(m) || right(m), h calls  -> blocks(22 + 2m) each (=2)
# The number of chain steps depends on the message: digit a_i costs 2^w - 1 - a_i steps.
# The message digits of Q are uniform; the v checksum digits are those of
# (sum_i (2^w - 1 - a_i)) << ls, whose exact distribution is computed by convolution.
MSG_PREFIX = 16 + 4 + 2  # I || q || D_MESG (or D_PBLC / D_LEAF / D_INTR with r)


def sha256_blocks(nbytes: int) -> int:
    """SHA-256 compression blocks for one message of nbytes (same rule as the hash meter)."""
    return (nbytes + 9 + 63) // 64


def _checksum_step_values(ots: L.LmotsParams) -> list[tuple[int, int]]:
    """(S, chain steps spent on the v checksum digits) for every checksum value S."""
    top = 2**ots.w - 1
    out = []
    for S in range(ots.u * top + 1):
        c = (S << ots.ls) & 0xFFFF
        digits = [(c >> (16 - ots.w * (j + 1))) & top for j in range(ots.v)]
        out.append((S, sum(top - d for d in digits)))
    return out


def _checksum_distribution(ots: L.LmotsParams) -> list[float]:
    """P(S = s), S = sum of u iid uniform{0..2^w-1} (top - a_i is uniform as well)."""
    top = 2**ots.w - 1
    dist = [1.0]
    one = [1.0 / (top + 1)] * (top + 1)
    for _ in range(ots.u):
        new = [0.0] * (len(dist) + top)
        for i, a in enumerate(dist):
            if a:
                for j, b in enumerate(one):
                    new[i + j] += a * b
        dist = new
    return dist


def lms_verify_chain_steps(ots: L.LmotsParams, case: str = "expected") -> float:
    """Winternitz chain steps (one hash call, one SHA-256 block each) in one verification.

    expected  exact expectation over uniform message digests (checksum digits included);
    max       largest count any message can produce (the checksum prevents all chains at full length);
    min       smallest count any message can produce;
    bound     p * (2^w - 1): every chain at full length (a loose upper bound, not attainable)."""
    top = 2**ots.w - 1
    if case == "bound":
        return ots.p * top
    vals = _checksum_step_values(ots)  # message-digit steps = S itself
    if case == "max":
        return max(S + c for S, c in vals)
    if case == "min":
        return min(S + c for S, c in vals)
    if case == "expected":
        dist = _checksum_distribution(ots)
        return sum(pr * (S + c) for (S, c), pr in zip(vals, dist))
    raise ValueError(case)


def lms_verify_blocks(lms: L.LmsParams, ots: L.LmotsParams, msg_len: int, case: str = "expected") -> dict:
    """SHA-256 compression blocks for one LMS verification of a msg_len-byte message, split by
    component, for case in {expected, max, min, bound} (see lms_verify_chain_steps)."""
    n, m = ots.n, lms.m
    steps = lms_verify_chain_steps(ots, case)
    parts = {
        "message": sha256_blocks(MSG_PREFIX + n + msg_len),
        "chains": steps * sha256_blocks(MSG_PREFIX + 1 + n),
        "ots_key": sha256_blocks(MSG_PREFIX + ots.p * n),
        "leaf": sha256_blocks(MSG_PREFIX + n),
        "path": lms.h * sha256_blocks(MSG_PREFIX + 2 * m),
    }
    parts["total"] = sum(parts.values())
    return parts


def lms_verify_cycles(lms_name: str, ots_name: str, msg_len: int, case: str = "expected",
                      cycles_per_block: float = SHA256_BLOCK_CYCLES_M4) -> float:
    """Cortex-M4 cycles of one LMS verification: blocks x cycles_per_block."""
    lms, ots = L.lms_params(lms_name), L.lmots_params(ots_name)
    return lms_verify_blocks(lms, ots, msg_len, case)["total"] * cycles_per_block


def lms_scheme_params(scheme_name: str) -> tuple[str, str]:
    """('LMS_SHA256_M24_H10', 'LMOTS_SHA256_N24_W8') from an lbi scheme name 'lms-m24_h10-w8'."""
    _, mh, w = scheme_name.split("-")
    m, h = mh.split("_")
    n = m[1:]
    return f"LMS_SHA256_M{n}_{h.upper()}", f"LMOTS_SHA256_N{n}_{w.upper()}"


def lms_verify_chain_steps_sd(ots: L.LmotsParams) -> float:
    """Standard deviation of the chain-step count over uniform message digests (exact)."""
    vals, dist = _checksum_step_values(ots), _checksum_distribution(ots)
    mean = sum(pr * (S + c) for (S, c), pr in zip(vals, dist))
    return sum(pr * (S + c - mean) ** 2 for (S, c), pr in zip(vals, dist)) ** 0.5


def lms_verify_steps_pmf(ots: L.LmotsParams) -> dict[int, float]:
    """Exact distribution of the chain-step count of one verification over uniform message digests."""
    out: dict[int, float] = {}
    for (S, c), pr in zip(_checksum_step_values(ots), _checksum_distribution(ots)):
        out[S + c] = out.get(S + c, 0.0) + pr
    return out


def lms_verify_blocks_quantile(lms: L.LmsParams, ots: L.LmotsParams, msg_len: int, count: int, q: float) -> float:
    """The q-quantile of the total SHA-256 blocks of ``count`` independent LMS verifications (exact
    convolution of the chain-step distribution; the fixed parts are added once per verification)."""
    import numpy as np
    pmf = lms_verify_steps_pmf(ots)
    base = np.zeros(max(pmf) + 1)
    for s, p in pmf.items():
        base[s] = p
    dist = np.array([1.0])
    for _ in range(count):
        dist = np.convolve(dist, base)
    steps = int(np.searchsorted(np.cumsum(dist), q))
    fixed = lms_verify_blocks(lms, ots, msg_len, "min")
    fixed_total = fixed["total"] - fixed["chains"]
    return count * fixed_total + steps * sha256_blocks(MSG_PREFIX + 1 + ots.n)
