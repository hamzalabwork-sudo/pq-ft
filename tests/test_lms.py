import pytest

from lbi.crypto.hashing import metered
from lbi.pq import lms as L
from rfc8554_vectors import load


@pytest.mark.parametrize("case", [1, 2])
def test_rfc8554_vectors_verify(case):
    v = load(case)
    assert L.hss_verify(v["pub"], v["msg"], v["sig"])
    assert not L.hss_verify(v["pub"], v["msg"] + b"!", v["sig"])
    bad = bytearray(v["sig"])
    bad[200] ^= 1
    assert not L.hss_verify(v["pub"], v["msg"], bytes(bad))


@pytest.mark.slow
def test_rfc8554_keygen_matches_test_case_2():
    """Our Appendix-A key generation reproduces the RFC's top-level public key."""
    v = load(2)
    key = L.LmsPrivateKey.generate(
        "LMS_SHA256_M32_H10", "LMOTS_SHA256_N32_W4", seed=v["top_seed"], I=v["top_I"]
    )
    assert key.public_key() == v["pub"][4:]


def test_lmots_parameters_match_rfc_table():
    # RFC 8554 Table 1 (n=32) and SP 800-208 (n=24): (p, ls)
    expect = {1: (265, 7), 2: (133, 6), 3: (67, 4), 4: (34, 0), 5: (200, 8), 6: (101, 6), 7: (51, 4), 8: (26, 0)}
    for code, (p, ls) in expect.items():
        assert (L.LMOTS[code].p, L.LMOTS[code].ls) == (p, ls)


@pytest.fixture(scope="module")
def key24():
    return L.LmsPrivateKey.generate("LMS_SHA256_M24_H5", "LMOTS_SHA256_N24_W4", seed=b"\x01" * 24, I=b"\x02" * 16)


def test_roundtrip_and_sizes(key24):
    pub = key24.public_key()
    sig = key24.sign(b"checkpoint")
    assert L.lms_verify(pub, b"checkpoint", sig)
    assert not L.lms_verify(pub, b"checkpoint2", sig)
    assert len(sig) == L.lms_sig_len(key24.lms, key24.ots) == 4 + (4 + 24 * 52) + 4 + 5 * 24
    assert len(pub) == L.lms_pub_len(key24.lms) == 48


def test_wrong_index_or_truncation_rejected(key24):
    pub = key24.public_key()
    sig = key24.sign_at(7, b"m")
    forged = (8).to_bytes(4, "big") + sig[4:]
    assert not L.lms_verify(pub, b"m", forged)
    assert not L.lms_verify(pub, b"m", sig[:-1])
    assert not L.lms_verify(pub[:-1], b"m", sig)


def test_sign_at_is_deterministic_and_reuse_guarded(key24):
    s1 = key24.sign_at(10, b"epoch-10-root")
    s2 = key24.sign_at(10, b"epoch-10-root")
    assert s1 == s2 and L.lms_sig_index(s1) == 10
    with pytest.raises(RuntimeError):
        key24.sign_at(10, b"different-root")  # would be one-time-key reuse


def test_restored_backup_silently_reuses_state(key24):
    """The stale-state hazard (attack A8): a restored snapshot reuses an index."""
    backup = key24.snapshot()
    a = key24.sign(b"release-1")
    b = backup.sign(b"release-2")  # backup does not know `a` was produced
    assert L.lms_sig_index(a) == L.lms_sig_index(b)
    assert L.lms_verify(key24.public_key(), b"release-1", a)
    assert L.lms_verify(key24.public_key(), b"release-2", b)


def test_exhaustion(key24):
    k = key24.snapshot()
    k.next_q = k.lms.capacity
    with pytest.raises(ValueError):
        k.sign(b"x")


def test_verify_hash_count_matches_formula(key24):
    pub = key24.public_key()
    sig = key24.sign_at(3, b"count me")
    ots = key24.ots
    digits = L._ots_digits(key24.I, 3, sig[8 : 8 + ots.n], b"count me", ots)
    expected = 1 + sum((2**ots.w - 1) - a for a in digits) + 1 + 1 + key24.lms.h
    with metered() as m:
        assert L.lms_verify(pub, b"count me", sig)
    assert m.calls == expected
