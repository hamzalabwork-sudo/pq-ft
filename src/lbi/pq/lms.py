"""Leighton-Micali hash-based signatures (LMS / LM-OTS), RFC 8554 + NIST SP 800-208.

Pure Python, written for readability and for *exact hash counting* (every hash
goes through ``lbi.crypto.hashing.sha256`` and is therefore metered). Supports
the SHA-256 (n=m=32, RFC 8554) and SHA-256/192 (n=m=24, SP 800-208; the set
CNSA 2.0 recommends for firmware signing) parameter sets. Single-tree LMS only:
CNSA 2.0 does not allow the multi-tree HSS variant, but ``hss_verify`` is provided
so the implementation can be checked against the RFC 8554 test vectors.

Two signing modes:

* ``sign(msg)`` — standard stateful signing: uses and advances the internal
  counter ``next_q`` (the "state"). Reusing an index with a different message
  breaks security, which is exactly the operational hazard of stateful schemes.
* ``sign_at(q, msg)`` — signing at an index chosen by the caller, with a
  deterministic randomiser C derived from (SEED, I, q, msg). Re-signing the same
  (q, msg) yields the *identical* signature, which is harmless. The log-indexed
  construction (paper contribution C2) uses this mode with q bound to the
  witnessed checkpoint epoch.

RESEARCH ONLY: not constant-time, private key held in memory.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field

from lbi.crypto.hashing import sha256

D_PBLC = b"\x80\x80"
D_MESG = b"\x81\x81"
D_LEAF = b"\x82\x82"
D_INTR = b"\x83\x83"


def u32(x: int) -> bytes:
    return x.to_bytes(4, "big")


def u16(x: int) -> bytes:
    return x.to_bytes(2, "big")


def u8(x: int) -> bytes:
    return x.to_bytes(1, "big")


# --- parameter sets ---------------------------------------------------------
@dataclass(frozen=True)
class LmotsParams:
    typecode: int
    name: str
    n: int  # hash output bytes
    w: int  # Winternitz parameter (bits per chain)

    @property
    def u(self) -> int:
        return -(-8 * self.n // self.w)

    @property
    def v(self) -> int:
        return -(-(((2**self.w - 1) * self.u).bit_length()) // self.w)

    @property
    def ls(self) -> int:
        return 16 - self.v * self.w

    @property
    def p(self) -> int:
        return self.u + self.v

    @property
    def sig_len(self) -> int:
        return 4 + self.n * (self.p + 1)


@dataclass(frozen=True)
class LmsParams:
    typecode: int
    name: str
    m: int  # hash output bytes
    h: int  # tree height

    @property
    def capacity(self) -> int:
        return 2**self.h


LMOTS = {
    p.typecode: p
    for p in [
        LmotsParams(1, "LMOTS_SHA256_N32_W1", 32, 1),
        LmotsParams(2, "LMOTS_SHA256_N32_W2", 32, 2),
        LmotsParams(3, "LMOTS_SHA256_N32_W4", 32, 4),
        LmotsParams(4, "LMOTS_SHA256_N32_W8", 32, 8),
        LmotsParams(5, "LMOTS_SHA256_N24_W1", 24, 1),  # SP 800-208
        LmotsParams(6, "LMOTS_SHA256_N24_W2", 24, 2),
        LmotsParams(7, "LMOTS_SHA256_N24_W4", 24, 4),
        LmotsParams(8, "LMOTS_SHA256_N24_W8", 24, 8),
    ]
}
LMS = {
    p.typecode: p
    for p in [
        LmsParams(5, "LMS_SHA256_M32_H5", 32, 5),
        LmsParams(6, "LMS_SHA256_M32_H10", 32, 10),
        LmsParams(7, "LMS_SHA256_M32_H15", 32, 15),
        LmsParams(8, "LMS_SHA256_M32_H20", 32, 20),
        LmsParams(9, "LMS_SHA256_M32_H25", 32, 25),
        LmsParams(10, "LMS_SHA256_M24_H5", 24, 5),  # SP 800-208
        LmsParams(11, "LMS_SHA256_M24_H10", 24, 10),
        LmsParams(12, "LMS_SHA256_M24_H15", 24, 15),
        LmsParams(13, "LMS_SHA256_M24_H20", 24, 20),
        LmsParams(14, "LMS_SHA256_M24_H25", 24, 25),
    ]
}


def lms_params(name: str) -> LmsParams:
    return next(p for p in LMS.values() if p.name == name)


def lmots_params(name: str) -> LmotsParams:
    return next(p for p in LMOTS.values() if p.name == name)


def lms_sig_len(lms: LmsParams, ots: LmotsParams) -> int:
    return 4 + ots.sig_len + 4 + lms.h * lms.m


def lms_pub_len(lms: LmsParams) -> int:
    return 4 + 4 + 16 + lms.m


def _H(data: bytes, n: int) -> bytes:
    return sha256(data)[:n]  # SHA-256/192 = SHA-256 truncated to 24 bytes


# --- LM-OTS -----------------------------------------------------------------
def _coef(S: bytes, i: int, w: int) -> int:
    return (2**w - 1) & (S[(i * w) // 8] >> (8 - (w * (i % (8 // w)) + w)))


def _cksm(S: bytes, ots: LmotsParams) -> int:
    total = sum((2**ots.w - 1) - _coef(S, i, ots.w) for i in range(ots.n * 8 // ots.w))
    return (total << ots.ls) & 0xFFFF


def _ots_digits(I: bytes, q: int, C: bytes, msg: bytes, ots: LmotsParams) -> list[int]:
    Q = _H(I + u32(q) + D_MESG + C + msg, ots.n)
    Qc = Q + u16(_cksm(Q, ots))
    return [_coef(Qc, i, ots.w) for i in range(ots.p)]


def _ots_x(SEED: bytes, I: bytes, q: int, i: int, n: int) -> bytes:
    # RFC 8554 Appendix A pseudorandom key generation
    return _H(I + u32(q) + u16(i) + b"\xff" + SEED, n)


def _chain(I: bytes, q: int, i: int, start: int, stop: int, tmp: bytes, n: int) -> bytes:
    pre = I + u32(q) + u16(i)
    for j in range(start, stop):
        tmp = _H(pre + u8(j) + tmp, n)
    return tmp


def ots_public_hash(SEED: bytes, I: bytes, q: int, ots: LmotsParams) -> bytes:
    top = 2**ots.w - 1
    ys = b"".join(
        _chain(I, q, i, 0, top, _ots_x(SEED, I, q, i, ots.n), ots.n) for i in range(ots.p)
    )
    return _H(I + u32(q) + D_PBLC + ys, ots.n)


def ots_sign(SEED: bytes, I: bytes, q: int, msg: bytes, C: bytes, ots: LmotsParams) -> bytes:
    digits = _ots_digits(I, q, C, msg, ots)
    ys = b"".join(
        _chain(I, q, i, 0, a, _ots_x(SEED, I, q, i, ots.n), ots.n) for i, a in enumerate(digits)
    )
    return u32(ots.typecode) + C + ys


def ots_candidate_key(I: bytes, q: int, msg: bytes, sig: bytes, ots: LmotsParams) -> bytes:
    """RFC 8554 Algorithm 4b: public-key candidate Kc from an LM-OTS signature."""
    n = ots.n
    C = sig[4 : 4 + n]
    digits = _ots_digits(I, q, C, msg, ots)
    top = 2**ots.w - 1
    zs = b"".join(
        _chain(I, q, i, a, top, sig[4 + n * (i + 1) : 4 + n * (i + 2)], n)
        for i, a in enumerate(digits)
    )
    return _H(I + u32(q) + D_PBLC + zs, n)


# --- LMS --------------------------------------------------------------------
@dataclass
class LmsPrivateKey:
    lms: LmsParams
    ots: LmotsParams
    I: bytes
    SEED: bytes
    tree: list[bytes] = field(repr=False, default_factory=list)  # T[1..2^(h+1)-1]
    next_q: int = 0
    used: dict[int, bytes] = field(repr=False, default_factory=dict)  # q -> H(msg)

    @classmethod
    def generate(
        cls,
        lms: LmsParams | str = "LMS_SHA256_M24_H10",
        ots: LmotsParams | str = "LMOTS_SHA256_N24_W4",
        seed: bytes | None = None,
        I: bytes | None = None,
    ) -> "LmsPrivateKey":
        lms = lms_params(lms) if isinstance(lms, str) else lms
        ots = lmots_params(ots) if isinstance(ots, str) else ots
        if lms.m != ots.n:
            raise ValueError("LMS m must equal LM-OTS n")
        if lms.h > 15:
            raise ValueError("h > 15 is infeasible to generate in pure Python; model it analytically")
        SEED = seed if seed is not None else os.urandom(lms.m)
        I = I if I is not None else os.urandom(16)
        key = cls(lms, ots, I, SEED)
        key._build_tree()
        return key

    def _build_tree(self) -> None:
        h, m, I = self.lms.h, self.lms.m, self.I
        T: list[bytes] = [b""] * (2 ** (h + 1))
        for q in range(2**h):
            r = 2**h + q
            T[r] = _H(I + u32(r) + D_LEAF + ots_public_hash(self.SEED, I, q, self.ots), m)
        for r in range(2**h - 1, 0, -1):
            T[r] = _H(I + u32(r) + D_INTR + T[2 * r] + T[2 * r + 1], m)
        self.tree = T

    # -- public key ----------------------------------------------------------
    def public_key(self) -> bytes:
        return u32(self.lms.typecode) + u32(self.ots.typecode) + self.I + self.tree[1]

    @property
    def remaining(self) -> int:
        return self.lms.capacity - self.next_q

    # -- signing ------------------------------------------------------------
    def _sign_q(self, q: int, msg: bytes, C: bytes) -> bytes:
        if not 0 <= q < self.lms.capacity:
            raise ValueError("LMS key exhausted / index out of range")
        r = 2**self.lms.h + q
        path = b"".join(self.tree[(r >> i) ^ 1] for i in range(self.lms.h))
        return u32(q) + ots_sign(self.SEED, self.I, q, msg, C, self.ots) + u32(self.lms.typecode) + path

    def _record(self, q: int, msg: bytes, unsafe: bool) -> None:
        digest = sha256(msg)
        prev = self.used.get(q)
        if prev is not None and prev != digest and not unsafe:
            raise RuntimeError(f"LM-OTS index {q} already used for a different message")
        self.used[q] = digest

    def sign(self, msg: bytes, *, unsafe: bool = False) -> bytes:
        """Standard stateful signing with a fresh random C."""
        q = self.next_q
        self._record(q, msg, unsafe)
        self.next_q += 1
        return self._sign_q(q, msg, os.urandom(self.ots.n))

    def sign_at(self, q: int, msg: bytes, *, unsafe: bool = False) -> bytes:
        """Sign at caller-chosen index q with deterministic C (log-indexed mode)."""
        self._record(q, msg, unsafe)
        self.next_q = max(self.next_q, q + 1)
        C = _H(b"lbi/lms-C" + self.SEED + self.I + u32(q) + sha256(msg), self.ots.n)
        return self._sign_q(q, msg, C)

    def snapshot(self) -> "LmsPrivateKey":
        """Copy of the key *including its state* — used to simulate a backup that
        is later restored (the stale-state hazard, attack A8)."""
        return copy.deepcopy(self)


def lms_sig_index(sig: bytes) -> int:
    return int.from_bytes(sig[:4], "big")


def lms_verify(pub: bytes, msg: bytes, sig: bytes) -> bool:
    """RFC 8554 Algorithm 6 (with the length and type checks of Algorithm 6a)."""
    try:
        if len(pub) < 8:
            return False
        lms = LMS[int.from_bytes(pub[0:4], "big")]
        ots = LMOTS[int.from_bytes(pub[4:8], "big")]
        if len(pub) != lms_pub_len(lms):
            return False
        I, T1 = pub[8:24], pub[24:]
        if len(sig) != lms_sig_len(lms, ots):
            return False
        q = int.from_bytes(sig[0:4], "big")
        if int.from_bytes(sig[4:8], "big") != ots.typecode or q >= lms.capacity:
            return False
        ots_sig = sig[4 : 4 + ots.sig_len]
        rest = sig[4 + ots.sig_len :]
        if int.from_bytes(rest[0:4], "big") != lms.typecode:
            return False
        path = rest[4:]
        Kc = ots_candidate_key(I, q, msg, ots_sig, ots)
        node = 2**lms.h + q
        tmp = _H(I + u32(node) + D_LEAF + Kc, lms.m)
        i = 0
        while node > 1:
            sib = path[i * lms.m : (i + 1) * lms.m]
            if node & 1:
                tmp = _H(I + u32(node // 2) + D_INTR + sib + tmp, lms.m)
            else:
                tmp = _H(I + u32(node // 2) + D_INTR + tmp + sib, lms.m)
            node //= 2
            i += 1
        return tmp == T1
    except (KeyError, IndexError):
        return False


def _lms_sig_length_from(sig: bytes, offset: int) -> int:
    ots = LMOTS[int.from_bytes(sig[offset + 4 : offset + 8], "big")]
    lms_off = offset + 4 + ots.sig_len
    lms = LMS[int.from_bytes(sig[lms_off : lms_off + 4], "big")]
    return lms_sig_len(lms, ots)


def hss_verify(pub: bytes, msg: bytes, sig: bytes) -> bool:
    """RFC 8554 Section 6.3 HSS verification (used for the RFC test vectors)."""
    try:
        L = int.from_bytes(pub[0:4], "big")
        nspk = int.from_bytes(sig[0:4], "big")
        if nspk + 1 != L:
            return False
        key = pub[4:]
        off = 4
        for _ in range(nspk):
            sl = _lms_sig_length_from(sig, off)
            lsig = sig[off : off + sl]
            off += sl
            lms = LMS[int.from_bytes(sig[off : off + 4], "big")]
            next_pub = sig[off : off + lms_pub_len(lms)]
            off += len(next_pub)
            if not lms_verify(key, next_pub, lsig):
                return False
            key = next_pub
        return lms_verify(key, msg, sig[off:])
    except (KeyError, IndexError):
        return False
