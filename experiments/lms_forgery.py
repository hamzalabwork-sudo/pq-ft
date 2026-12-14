"""Executed LM-OTS one-time-key-reuse forgery (the classic two-signature Winternitz attack).

Given two valid LMS signatures at the same leaf q (same I, same LM-OTS key) on
different messages, with Winternitz digits a_i and b_i, an attacker who holds only
the two signatures knows the hash-chain value at position m_i = min(a_i, b_i) for
every chain i (message and checksum chains). It then grinds the randomiser C'
(which the signer chooses and the verifier simply reads from the signature) for
an attacker-chosen message M' until every digit d'_i of
Q' = H(I || u32(q) || D_MESG || C' || M') and of its checksum satisfies
d'_i >= m_i; the forged chain values are obtained by hashing forward from m_i to
d'_i. The LMS authentication path for leaf q is copied from a leaked signature.
The result verifies under the unmodified RFC 8554 verifier (``lms_verify``).

The grind is deterministic: attempt t uses C' = u_n(t) (big-endian, n bytes), for
t = start, start+1, ..., so every run is reproducible.

``success_probability`` gives the exact per-attempt success probability for given
leaked digits (dynamic programming over the checksum), so the expected number of
attempts can be stated for parameter sets where the grind is not executed.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

from lbi.pq import lms as L
from lbi.pq.schemes import LMSScheme


class DeterministicLMS(LMSScheme):
    """Conventional stateful LMS (``sign`` without an index uses and advances the
    key's internal counter ``next_q``, and a key restored from a backup reuses
    indices), but with the deterministic randomiser C of ``sign_at`` instead of
    os.urandom. RFC 8554 lets the signer choose C freely; C's randomness is not
    what protects against index reuse. Used only so that the experiment's
    signatures, and hence the ground C' values, are reproducible run to run."""

    def sign(self, sk, msg, *, index=None):
        return sk.sign_at(sk.next_q if index is None else index, msg)


@dataclass
class ReuseLeak:
    """What two same-index signatures reveal."""
    I: bytes
    q: int
    lms: L.LmsParams
    ots: L.LmotsParams
    mins: list[int]  # m_i = min(a_i, b_i) per chain (message and checksum)
    known: list[bytes]  # chain value at position m_i per chain
    path_part: bytes  # u32(lms type) || authentication path, copied from a leaked signature


@dataclass
class Forgery:
    sig: bytes
    C: bytes
    attempts: int  # number of C' values tried, including the successful one
    seconds: float


def _parse(sig: bytes, ots: L.LmotsParams) -> tuple[int, bytes, list[bytes], bytes]:
    n = ots.n
    q = int.from_bytes(sig[:4], "big")
    o = sig[4: 4 + ots.sig_len]
    C = o[4: 4 + n]
    ys = [o[4 + n * (i + 1): 4 + n * (i + 2)] for i in range(ots.p)]
    return q, C, ys, sig[4 + ots.sig_len:]


def leak_from_reuse(pub: bytes, msg_a: bytes, sig_a: bytes, msg_b: bytes, sig_b: bytes) -> ReuseLeak:
    """Extract the attacker's knowledge from two valid signatures at the same index."""
    lms = L.LMS[int.from_bytes(pub[0:4], "big")]
    ots = L.LMOTS[int.from_bytes(pub[4:8], "big")]
    I = pub[8:24]
    if not (L.lms_verify(pub, msg_a, sig_a) and L.lms_verify(pub, msg_b, sig_b)):
        raise ValueError("leaked signatures must be valid")
    qa, Ca, ya, rest = _parse(sig_a, ots)
    qb, Cb, yb, _ = _parse(sig_b, ots)
    if qa != qb:
        raise ValueError("signatures are at different one-time indices: nothing leaks")
    da = L._ots_digits(I, qa, Ca, msg_a, ots)
    db = L._ots_digits(I, qb, Cb, msg_b, ots)
    mins = [min(x, y) for x, y in zip(da, db)]
    known = [ya[i] if da[i] <= db[i] else yb[i] for i in range(ots.p)]
    return ReuseLeak(I, qa, lms, ots, mins, known, rest)


def success_probability(mins: list[int], ots: L.LmotsParams) -> float:
    """Exact probability that one uniformly random Q' passes (all digits >= mins)."""
    top = 2 ** ots.w - 1
    u = ots.n * 8 // ots.w
    dist = [1.0]  # dist[s] = P(sum of (top - d) over the digits so far = s, all digits >= mins)
    for i in range(u):
        span = top - mins[i]  # top - d ranges over 0..span, each with probability 1/(top+1)
        pre = [0.0]
        for x in dist:
            pre.append(pre[-1] + x)
        n_new = len(dist) + span
        dist = [(pre[min(s, len(dist) - 1) + 1] - pre[max(0, s - span)]) / (top + 1) for s in range(n_new)]
    total = 0.0
    for s, pr in enumerate(dist):
        ck = L.u16((s << ots.ls) & 0xFFFF)
        cdig = [L._coef(ck, j, ots.w) for j in range(ots.v)]
        if all(c >= m for c, m in zip(cdig, mins[u:])):
            total += pr
    return total


def _passes(Q: bytes, mins: list[int], ots: L.LmotsParams) -> bool:
    if ots.w == 8:  # fast path: one digit per byte, fail early
        for x, m in zip(Q, mins):
            if x < m:
                return False
        ck = sum(255 - x for x in Q) << ots.ls
        return (ck >> 8) & 0xFF >= mins[ots.u] and ck & 0xFF >= mins[ots.u + 1]
    Qc = Q + L.u16(L._cksm(Q, ots))
    return all(L._coef(Qc, i, ots.w) >= mins[i] for i in range(ots.p))


def forge(leak: ReuseLeak, msg: bytes, *, start: int = 0, max_attempts: int | None = None) -> Forgery | None:
    """Grind C' = u_n(start), u_n(start+1), ... and build a signature on ``msg`` at
    index leak.q. Returns None if max_attempts is exhausted."""
    ots, n = leak.ots, leak.ots.n
    base = hashlib.sha256(leak.I + L.u32(leak.q) + L.D_MESG)
    t0 = time.perf_counter()
    t = start
    stop = None if max_attempts is None else start + max_attempts
    while stop is None or t < stop:
        C = t.to_bytes(n, "big")
        h = base.copy()
        h.update(C + msg)
        Q = h.digest()[:n]
        t += 1
        if _passes(Q, leak.mins, ots):
            break
    else:
        return None
    digits = L._ots_digits(leak.I, leak.q, C, msg, ots)
    ys = b"".join(L._chain(leak.I, leak.q, i, leak.mins[i], d, leak.known[i], n) for i, d in enumerate(digits))
    sig = L.u32(leak.q) + L.u32(ots.typecode) + C + ys + leak.path_part
    return Forgery(sig, C, t - start, time.perf_counter() - t0)


def forge_with_C(leak: ReuseLeak, msg: bytes, C: bytes) -> bytes:
    """Rebuild a forgery from a previously ground C' (no search)."""
    digits = L._ots_digits(leak.I, leak.q, C, msg, leak.ots)
    if any(d < m for d, m in zip(digits, leak.mins)):
        raise ValueError("C' does not satisfy the digit condition for this message")
    ys = b"".join(L._chain(leak.I, leak.q, i, leak.mins[i], d, leak.known[i], leak.ots.n)
                  for i, d in enumerate(digits))
    return L.u32(leak.q) + L.u32(leak.ots.typecode) + C + ys + leak.path_part
