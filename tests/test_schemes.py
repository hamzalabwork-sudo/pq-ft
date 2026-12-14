import pytest

from lbi.pq.costs import COSTS
from lbi.pq.schemes import SCHEMES, get_scheme

FAST = [n for n in SCHEMES if "h10" not in n]  # H10 keygen takes ~1 s each


@pytest.mark.parametrize("name", FAST)
def test_roundtrip_sizes_and_rejection(name):
    s = get_scheme(name)
    kp = s.keygen(b"seed-" + name.encode())
    sig = s.sign(kp.sk, b"checkpoint")
    assert len(kp.pk) == s.pk_size
    assert len(sig) == s.sig_size
    assert s.verify(kp.pk, b"checkpoint", sig)
    assert not s.verify(kp.pk, b"checkpoint!", sig)
    other = s.keygen(b"other-" + name.encode())
    assert not s.verify(other.pk, b"checkpoint", sig)


def test_deterministic_keys():
    for name in ["ed25519", "ml-dsa-44", "hybrid-ed25519-ml-dsa-44"]:
        s = get_scheme(name)
        assert s.keygen(b"x").pk == s.keygen(b"x").pk


def test_hybrid_needs_both_components():
    h = get_scheme("hybrid-ed25519-ml-dsa-44")
    kp = h.keygen(b"h")
    sig = h.sign(kp.sk, b"m")
    pq_part, cl_part = sig[:2420], sig[2420:]
    # break either component -> reject
    assert not h.verify(kp.pk, b"m", bytes([pq_part[0] ^ 1]) + pq_part[1:] + cl_part)
    assert not h.verify(kp.pk, b"m", pq_part + bytes([cl_part[0] ^ 1]) + cl_part[1:])
    # a stripped component is not a valid standalone signature on the message
    ml = get_scheme("ml-dsa-44")
    assert not ml.verify(kp.pk[:1312], b"m", pq_part)


def test_lms_index_mode():
    s = get_scheme("lms-m24_h5-w4")
    kp = s.keygen(b"lms")
    a = s.sign(kp.sk, b"epoch 4", index=4)
    assert int.from_bytes(a[:4], "big") == 4 and s.verify(kp.pk, b"epoch 4", a)


def test_flags():
    assert not get_scheme("ed25519").pq
    assert get_scheme("ml-dsa-44").pq and not get_scheme("ml-dsa-44").stateful
    assert get_scheme("lms-m24_h5-w4").stateful
    assert get_scheme("falcon-512").modelled


def test_cost_table_sizes_agree_with_schemes():
    for name, c in COSTS.items():
        s = SCHEMES[name]
        assert (c.pk_bytes, c.sig_bytes) == (s.pk_size, s.sig_size), name
