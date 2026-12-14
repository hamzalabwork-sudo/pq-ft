"""Baby Jubjub and EdDSA-Poseidon signatures, as verified by circomlib's EdDSAPoseidonVerifier.

Curve: the twisted Edwards curve a x^2 + y^2 = 1 + d x^2 y^2 over the BN254 scalar field with
a = 168700, d = 168696 (circomlibjs babyjub.js); B8 generates the prime-order subgroup of order L.

A signature on a field element M under the public key A = a * B8 is (R8, S) with
    S * B8 == R8 + (8 * h) * A,    h = Poseidon(R8x, R8y, Ax, Ay, M),
which is the equation of circomlib's EdDSAPoseidonVerifier and of circomlibjs' verifyPoseidon.
circomlibjs derives a from a seed with BLAKE-512 and signs S = r + h * (8a); we derive the
secret scalar and the nonce with SHA-512 instead (deterministic nonce r = H(prefix || M) mod L),
which gives signatures that satisfy the same equation (tests check them with circomlibjs).

Points are kept in extended twisted Edwards coordinates (X:Y:Z:T), with the unified addition
formula of Hisil et al. (2008), which is complete because a is a square and d a non-square.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from .poseidon import P, poseidon

A_COEF = 168700
D_COEF = 168696
L = 2736030358979909402780800718157159386076813972158567259200215660948447373041  # subgroup order
B8 = (5299619240641551281634865583518297030282874472190772894086521144482721001553,
      16950150798460657717958625567821834550301663161624707787222815936182638968203)

Point = tuple[int, int]
_Ext = tuple[int, int, int, int]


def on_curve(pt: Point) -> bool:
    x, y = pt[0] % P, pt[1] % P
    x2, y2 = x * x % P, y * y % P
    return (A_COEF * x2 + y2) % P == (1 + D_COEF * x2 * y2) % P


def _to_ext(pt: Point) -> _Ext:
    return pt[0] % P, pt[1] % P, 1, pt[0] * pt[1] % P


def _from_ext(q: _Ext) -> Point:
    x, y, z, _ = q
    zi = pow(z, P - 2, P)
    return x * zi % P, y * zi % P


def _add(p1: _Ext, p2: _Ext) -> _Ext:
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = x1 * x2 % P
    b = y1 * y2 % P
    c = D_COEF * t1 % P * t2 % P
    d = z1 * z2 % P
    e = ((x1 + y1) * (x2 + y2) - a - b) % P
    f = (d - c) % P
    g = (d + c) % P
    h = (b - A_COEF * a) % P
    return e * f % P, g * h % P, f * g % P, e * h % P


def add(p1: Point, p2: Point) -> Point:
    return _from_ext(_add(_to_ext(p1), _to_ext(p2)))


def mul(pt: Point, e: int) -> Point:
    """e * pt (double-and-add; not constant time: a research prototype, not device code)."""
    res: _Ext = (0, 1, 1, 0)
    base = _to_ext(pt)
    while e > 0:
        if e & 1:
            res = _add(res, base)
        base = _add(base, base)
        e >>= 1
    return _from_ext(res)


@dataclass(frozen=True)
class EdDSAKey:
    scalar: int  # secret a in [1, L)
    prefix: bytes  # nonce-derivation secret
    pub: Point  # A = a * B8


@dataclass(frozen=True)
class Signature:
    r8: Point
    s: int


def keygen(seed: bytes) -> EdDSAKey:
    h = hashlib.sha512(b"lbi-babyjub-eddsa/v1\n" + seed).digest()
    a = int.from_bytes(h[:32], "little") % L or 1
    return EdDSAKey(a, h[32:], mul(B8, a))


def sign(key: EdDSAKey, msg: int) -> Signature:
    r = int.from_bytes(hashlib.sha512(key.prefix + (msg % P).to_bytes(32, "little")).digest(), "little") % L
    r8 = mul(B8, r)
    h = poseidon([r8[0], r8[1], key.pub[0], key.pub[1], msg])
    return Signature(r8, (r + 8 * h * key.scalar) % L)


def verify(pub: Point, msg: int, sig: Signature) -> bool:
    if not (on_curve(sig.r8) and on_curve(pub)) or not 0 <= sig.s < L:
        return False
    h = poseidon([sig.r8[0], sig.r8[1], pub[0], pub[1], msg])
    return mul(B8, sig.s) == add(sig.r8, mul(pub, 8 * h))
