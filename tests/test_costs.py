"""Exact LMS verification block counts (lbi.pq.costs) against the hash meter."""
import os
import statistics

import pytest

from lbi.crypto.hashing import metered
from lbi.pq import lms as L
from lbi.pq.costs import (lms_cost, lms_scheme_params, lms_verify_blocks, lms_verify_chain_steps,
                          lms_verify_chain_steps_sd, sha256_blocks)
from lbi.pq.schemes import LMSScheme


def test_sha256_block_rule():
    assert [sha256_blocks(n) for n in (0, 55, 56, 119, 120)] == [1, 1, 2, 2, 3]


@pytest.mark.parametrize("w", [4, 8])
def test_chain_step_cases_are_ordered(w):
    ots = L.lmots_params(f"LMOTS_SHA256_N24_W{w}")
    lo, ex, hi, bound = (lms_verify_chain_steps(ots, c) for c in ("min", "expected", "max", "bound"))
    assert lo < ex < hi < bound == ots.p * (2**w - 1)


def test_expected_blocks_match_meter():
    """Mean of metered verifications over random messages agrees with the exact expectation."""
    sch = LMSScheme("LMS_SHA256_M24_H5", "LMOTS_SHA256_N24_W4")
    kp = sch.keygen(b"costs-test")
    msg_len, n = 166, 200
    blocks = []
    for i in range(n):
        msg = os.urandom(msg_len)
        sig = kp.sk.sign_at(i % 32, msg, unsafe=True)
        with metered() as m:
            assert sch.verify(kp.pk, msg, sig)
        blocks.append(m.blocks)
    lp, op = L.lms_params("LMS_SHA256_M24_H5"), L.lmots_params("LMOTS_SHA256_N24_W4")
    exp = lms_verify_blocks(lp, op, msg_len)["total"]
    sd = lms_verify_chain_steps_sd(op)
    assert abs(statistics.mean(blocks) - exp) < 4 * sd / n**0.5
    assert statistics.stdev(blocks) == pytest.approx(sd, rel=0.25)
    worst = lms_verify_blocks(lp, op, msg_len, "max")["total"]
    assert max(blocks) <= worst


def test_lms_cost_uses_expected_blocks():
    c = lms_cost("LMS_SHA256_M24_H10", "LMOTS_SHA256_N24_W8")
    lp, op = L.lms_params("LMS_SHA256_M24_H10"), L.lmots_params("LMOTS_SHA256_N24_W8")
    assert c.verify_cycles_m4 == round(lms_verify_blocks(lp, op, 158)["total"] * 4870)
    assert lms_scheme_params("lms-m24_h10-w8") == ("LMS_SHA256_M24_H10", "LMOTS_SHA256_N24_W8")
