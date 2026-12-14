from hypothesis import given, settings, strategies as st

from lbi.crypto import ec
from lbi.crypto.hashing import leaf_hash, node_hash, tagged_hash
from lbi.crypto.signing import KeyPair, verify

scalars = st.integers(min_value=1, max_value=ec.N - 1)


def test_generators_on_curve():
    assert ec.G.on_curve() and ec.H.on_curve()
    assert ec.G != ec.H


def test_order():
    assert (ec.N * ec.G).is_inf()
    assert ((ec.N - 1) * ec.G) == -ec.G


@settings(max_examples=30, deadline=None)
@given(scalars, scalars)
def test_scalar_mult_distributes(a, b):
    assert (a + b) * ec.G == a * ec.G + b * ec.G
    assert ((a * b) % ec.N) * ec.G == a * (b * ec.G)


@settings(max_examples=30, deadline=None)
@given(scalars)
def test_point_roundtrip(k):
    p = k * ec.G
    assert ec.Point.from_bytes(p.to_bytes()) == p


def test_multi_mult():
    assert ec.multi_mult([(3, ec.G), (5, ec.H)]) == 3 * ec.G + 5 * ec.H


def test_domain_separation():
    assert leaf_hash(b"x") != node_hash(b"x"[:0], b"x")
    assert tagged_hash("a", b"bc") != tagged_hash("a", b"b", b"c")


def test_signatures():
    kp = KeyPair.generate()
    sig = kp.sign(b"msg")
    assert verify(kp.public_bytes, b"msg", sig)
    assert not verify(kp.public_bytes, b"msh", sig)
    assert KeyPair.from_seed(b"s").public_bytes == KeyPair.from_seed(b"s").public_bytes
