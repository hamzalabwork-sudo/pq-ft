"""Pure-Python secp256k1 group arithmetic for the Sigma protocols.

RESEARCH ONLY: not constant-time, not audited. Kept in pure Python so every step
of the zero-knowledge proofs can be read and checked by examiners.

Points are immutable; the point at infinity is ``Point.INF`` (x = y = None).
Scalar multiplication uses Jacobian coordinates internally (one inversion per
multiplication) with a simple double-and-add ladder.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass

from .hashing import tagged_hash

# secp256k1 domain parameters (SEC 2, section 2.4.1)
P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141  # group order
B = 7
GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8


@dataclass(frozen=True)
class Point:
    x: int | None
    y: int | None

    # --- predicates -------------------------------------------------------
    def is_inf(self) -> bool:
        return self.x is None

    def on_curve(self) -> bool:
        if self.is_inf():
            return True
        return (self.y * self.y - self.x * self.x * self.x - B) % P == 0

    # --- group law (affine; used for single additions) ----------------------
    def __add__(self, other: "Point") -> "Point":
        if self.is_inf():
            return other
        if other.is_inf():
            return self
        if self.x == other.x:
            if (self.y + other.y) % P == 0:
                return INF
            lam = 3 * self.x * self.x * pow(2 * self.y, -1, P) % P
        else:
            lam = (other.y - self.y) * pow(other.x - self.x, -1, P) % P
        x3 = (lam * lam - self.x - other.x) % P
        return Point(x3, (lam * (self.x - x3) - self.y) % P)

    def __neg__(self) -> "Point":
        return self if self.is_inf() else Point(self.x, (-self.y) % P)

    def __sub__(self, other: "Point") -> "Point":
        return self + (-other)

    def __mul__(self, k: int) -> "Point":
        return scalar_mult(k, self)

    __rmul__ = __mul__

    # --- encoding (SEC1 compressed, 33 bytes; infinity = 33 zero bytes) ------
    def to_bytes(self) -> bytes:
        if self.is_inf():
            return b"\x00" * 33
        return bytes([2 + (self.y & 1)]) + self.x.to_bytes(32, "big")

    @classmethod
    def from_bytes(cls, data: bytes) -> "Point":
        if len(data) != 33:
            raise ValueError("bad point encoding length")
        if data == b"\x00" * 33:
            return INF
        if data[0] not in (2, 3):
            raise ValueError("bad point prefix")
        x = int.from_bytes(data[1:], "big")
        if x >= P:
            raise ValueError("x out of range")
        y = _sqrt(x)
        if y is None:
            raise ValueError("point not on curve")
        if (y & 1) != (data[0] & 1):
            y = P - y
        return cls(x, y)

    def __repr__(self) -> str:  # short repr for debugging
        return "Point(INF)" if self.is_inf() else f"Point({self.to_bytes().hex()[:16]}…)"


INF = Point(None, None)
G = Point(GX, GY)


def _sqrt(x: int) -> int | None:
    """Square root of x^3 + 7 mod P (P ≡ 3 mod 4), or None if not a residue."""
    rhs = (x * x * x + B) % P
    y = pow(rhs, (P + 1) // 4, P)
    return y if y * y % P == rhs else None


# --- Jacobian-coordinate scalar multiplication ------------------------------
def _jdouble(X, Y, Z):
    if Y == 0:
        return 0, 1, 0
    S = 4 * X * Y * Y % P
    M = 3 * X * X % P
    X3 = (M * M - 2 * S) % P
    Y3 = (M * (S - X3) - 8 * Y**4) % P
    Z3 = 2 * Y * Z % P
    return X3, Y3, Z3


def _jadd(X1, Y1, Z1, X2, Y2, Z2):
    if Z1 == 0:
        return X2, Y2, Z2
    if Z2 == 0:
        return X1, Y1, Z1
    Z1Z1, Z2Z2 = Z1 * Z1 % P, Z2 * Z2 % P
    U1, U2 = X1 * Z2Z2 % P, X2 * Z1Z1 % P
    S1, S2 = Y1 * Z2 * Z2Z2 % P, Y2 * Z1 * Z1Z1 % P
    if U1 == U2:
        return _jdouble(X1, Y1, Z1) if S1 == S2 else (0, 1, 0)
    H = (U2 - U1) % P
    R = (S2 - S1) % P
    H2 = H * H % P
    H3 = H * H2 % P
    U1H2 = U1 * H2 % P
    X3 = (R * R - H3 - 2 * U1H2) % P
    Y3 = (R * (U1H2 - X3) - S1 * H3) % P
    Z3 = H * Z1 * Z2 % P
    return X3, Y3, Z3


def _to_affine(X, Y, Z) -> Point:
    if Z == 0:
        return INF
    zi = pow(Z, -1, P)
    zi2 = zi * zi % P
    return Point(X * zi2 % P, Y * zi2 * zi % P)


def scalar_mult(k: int, pt: Point) -> Point:
    k %= N
    if k == 0 or pt.is_inf():
        return INF
    RX, RY, RZ = 0, 1, 0
    AX, AY, AZ = pt.x, pt.y, 1
    while k:
        if k & 1:
            RX, RY, RZ = _jadd(RX, RY, RZ, AX, AY, AZ)
        AX, AY, AZ = _jdouble(AX, AY, AZ)
        k >>= 1
    return _to_affine(RX, RY, RZ)


def multi_mult(pairs: list[tuple[int, Point]]) -> Point:
    """Compute sum(k_i * P_i) (straightforward; one affine conversion)."""
    acc = (0, 1, 0)
    for k, pt in pairs:
        q = scalar_mult(k, pt)
        if not q.is_inf():
            acc = _jadd(*acc, q.x, q.y, 1)
    return _to_affine(*acc)


# --- helpers ----------------------------------------------------------------
def random_scalar() -> int:
    return secrets.randbelow(N - 1) + 1


def hash_to_scalar(tag: str, *parts: bytes) -> int:
    return int.from_bytes(tagged_hash(tag, *parts), "big") % N


def hash_to_point(tag: str, *parts: bytes) -> Point:
    """Try-and-increment hash-to-curve. Output has no known discrete log w.r.t. G
    ("nothing-up-my-sleeve" generator), which Pedersen commitments require."""
    ctr = 0
    while True:
        x = int.from_bytes(tagged_hash(tag, *parts, ctr.to_bytes(4, "big")), "big") % P
        y = _sqrt(x)
        if y is not None:
            return Point(x, y if y % 2 == 0 else P - y)
        ctr += 1


H = hash_to_point("lbi/pedersen-H", G.to_bytes())  # second Pedersen generator
