"""One signature interface for every layer (log checkpoints, witnesses, gateway
consensus, firmware manifests), so experiments can swap schemes freely.

Real implementations:
    ed25519                       classical baseline (`cryptography`)
    ml-dsa-44 / -65 / -87         FIPS 204 (`cryptography` >= 46)
    lms-*                         RFC 8554 / SP 800-208, our pure-Python LMS (stateful)
    hybrid-ed25519-ml-dsa-44/65   composite-style hybrid (structure of RFC 10073)

Modelled (byte-accurate stand-ins, NOT secure; flagged ``modelled=True``):
    falcon-512, slh-dsa-sha2-128s, slh-dsa-shake-128f
They produce signatures of the correct length so protocol and radio simulations
carry realistic byte counts; their CPU costs come from published benchmarks
(lbi.pq.costs). Python bindings for these schemes are not available here.
"""

from __future__ import annotations

import hashlib
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric import mldsa
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from . import lms as L


@dataclass(frozen=True)
class KeyPair:
    sk: Any  # scheme-specific private key object
    pk: bytes


class SignatureScheme(ABC):
    name: str
    pq: bool  # secure against a quantum adversary?
    stateful: bool = False
    modelled: bool = False
    pk_size: int
    sig_size: int

    @abstractmethod
    def keygen(self, seed: bytes | None = None) -> KeyPair: ...

    @abstractmethod
    def sign(self, sk: Any, msg: bytes, *, index: int | None = None) -> bytes: ...

    @abstractmethod
    def verify(self, pk: bytes, msg: bytes, sig: bytes) -> bool: ...

    def __repr__(self) -> str:
        return f"<{self.name}>"


def _seed32(seed: bytes | None) -> bytes:
    return os.urandom(32) if seed is None else hashlib.sha256(b"lbi/keyseed" + seed).digest()


# --- classical -------------------------------------------------------------
class Ed25519Scheme(SignatureScheme):
    name, pq, pk_size, sig_size = "ed25519", False, 32, 64

    def keygen(self, seed=None):
        sk = Ed25519PrivateKey.from_private_bytes(_seed32(seed))
        return KeyPair(sk, sk.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw))

    def sign(self, sk, msg, *, index=None):
        return sk.sign(msg)

    def verify(self, pk, msg, sig):
        try:
            Ed25519PublicKey.from_public_bytes(pk).verify(sig, msg)
            return True
        except (InvalidSignature, ValueError):
            return False


# --- ML-DSA (FIPS 204) -----------------------------------------------------
_MLDSA = {
    44: (mldsa.MLDSA44PrivateKey, mldsa.MLDSA44PublicKey, 1312, 2420),
    65: (mldsa.MLDSA65PrivateKey, mldsa.MLDSA65PublicKey, 1952, 3309),
    87: (mldsa.MLDSA87PrivateKey, mldsa.MLDSA87PublicKey, 2592, 4627),
}


class MLDSAScheme(SignatureScheme):
    pq = True

    def __init__(self, level: int = 44):
        self._sk_cls, self._pk_cls, self.pk_size, self.sig_size = _MLDSA[level]
        self.name = f"ml-dsa-{level}"

    def keygen(self, seed=None):
        sk = self._sk_cls.from_seed_bytes(_seed32(seed))
        return KeyPair(sk, sk.public_key().public_bytes_raw())

    def sign(self, sk, msg, *, index=None):
        return sk.sign(msg)

    def verify(self, pk, msg, sig):
        try:
            self._pk_cls.from_public_bytes(pk).verify(sig, msg)
            return True
        except (InvalidSignature, ValueError):
            return False


# --- LMS (stateful hash-based) ---------------------------------------------
class LMSScheme(SignatureScheme):
    """``sign(..., index=q)`` uses deterministic log-indexed signing; without an
    index it uses (and advances) the key's internal state counter."""

    pq, stateful = True, True

    def __init__(self, lms: str = "LMS_SHA256_M24_H10", ots: str = "LMOTS_SHA256_N24_W4"):
        self.lms, self.ots = L.lms_params(lms), L.lmots_params(ots)
        self.name = f"lms-{self.lms.name.split('_', 2)[2].lower()}-{self.ots.name.split('_')[-1].lower()}"
        self.pk_size = L.lms_pub_len(self.lms)
        self.sig_size = L.lms_sig_len(self.lms, self.ots)

    def keygen(self, seed=None):
        s = _seed32(seed)
        sk = L.LmsPrivateKey.generate(self.lms, self.ots, seed=s[: self.lms.m], I=hashlib.sha256(s).digest()[:16])
        return KeyPair(sk, sk.public_key())

    def sign(self, sk, msg, *, index=None):
        return sk.sign(msg) if index is None else sk.sign_at(index, msg)

    def verify(self, pk, msg, sig):
        return L.lms_verify(pk, msg, sig)


# --- hybrid ----------------------------------------------------------------
class HybridScheme(SignatureScheme):
    """Composite signature in the structure of RFC 10073: both components sign a
    message representative M' = prefix || label || SHA-512(msg); the signature is
    pq_sig || classical_sig. Binding the label into M' means a component signature
    cannot be stripped and reused as a standalone signature on msg. Sizes match
    RFC 10073; the byte encoding is not claimed to be interoperable."""

    PREFIX = b"lbi-CompositeSignatures-v1"

    def __init__(self, classical: SignatureScheme, pqs: SignatureScheme):
        self.c, self.p = classical, pqs
        self.name = f"hybrid-{classical.name}-{pqs.name}"
        self.pq = True  # secure if either component is
        self.pk_size = classical.pk_size + pqs.pk_size
        self.sig_size = classical.sig_size + pqs.sig_size
        self._label = self.name.encode()

    def _mprime(self, msg: bytes) -> bytes:
        return self.PREFIX + self._label + hashlib.sha512(msg).digest()

    def keygen(self, seed=None):
        s = _seed32(seed)
        kc, kp = self.c.keygen(s + b"c"), self.p.keygen(s + b"p")
        return KeyPair((kc.sk, kp.sk), kp.pk + kc.pk)

    def sign(self, sk, msg, *, index=None):
        m = self._mprime(msg)
        return self.p.sign(sk[1], m) + self.c.sign(sk[0], m)

    def verify(self, pk, msg, sig):
        if len(pk) != self.pk_size or len(sig) != self.sig_size:
            return False
        m = self._mprime(msg)
        pp, pc = pk[: self.p.pk_size], pk[self.p.pk_size :]
        sp, sc = sig[: self.p.sig_size], sig[self.p.sig_size :]
        return self.p.verify(pp, m, sp) and self.c.verify(pc, m, sc)


# --- modelled (size-accurate, insecure) ------------------------------------
class ModelledScheme(SignatureScheme):
    """Byte-accurate stand-in for schemes without Python bindings. A process-local
    oracle maps public keys to secrets so verification works inside a simulation.
    NOT a signature scheme: never use outside simulations."""

    modelled = True

    def __init__(self, name: str, pk_size: int, sig_size: int, pq: bool = True):
        self.name, self.pk_size, self.sig_size, self.pq = name, pk_size, sig_size, pq
        self._oracle: dict[bytes, bytes] = {}

    def _tag(self, secret: bytes, msg: bytes) -> bytes:
        return hashlib.shake_256(b"lbi/modelled" + secret + msg).digest(self.sig_size)

    def keygen(self, seed=None):
        secret = _seed32(seed)
        pk = hashlib.shake_256(b"lbi/modelled-pk" + self.name.encode() + secret).digest(self.pk_size)
        self._oracle[pk] = secret
        return KeyPair(secret, pk)

    def sign(self, sk, msg, *, index=None):
        return self._tag(sk, msg)

    def verify(self, pk, msg, sig):
        secret = self._oracle.get(pk)
        return secret is not None and sig == self._tag(secret, msg)


# --- registry ----------------------------------------------------------------
def _build() -> dict[str, SignatureScheme]:
    ed = Ed25519Scheme()
    schemes: list[SignatureScheme] = [
        ed,
        MLDSAScheme(44),
        MLDSAScheme(65),
        MLDSAScheme(87),
        LMSScheme("LMS_SHA256_M24_H5", "LMOTS_SHA256_N24_W4"),
        LMSScheme("LMS_SHA256_M24_H10", "LMOTS_SHA256_N24_W4"),
        LMSScheme("LMS_SHA256_M24_H10", "LMOTS_SHA256_N24_W8"),
        LMSScheme("LMS_SHA256_M32_H10", "LMOTS_SHA256_N32_W4"),
        HybridScheme(ed, MLDSAScheme(44)),
        HybridScheme(ed, MLDSAScheme(65)),
        # FN-DSA / Falcon-512 (FIPS 206 not final): pk 897 B, sig 666 B
        ModelledScheme("falcon-512", 897, 666),
        # FIPS 205 SLH-DSA
        ModelledScheme("slh-dsa-sha2-128s", 32, 7856),
        ModelledScheme("slh-dsa-shake-128f", 32, 17088),
    ]
    return {s.name: s for s in schemes}


SCHEMES = _build()


def get_scheme(name: str) -> SignatureScheme:
    try:
        return SCHEMES[name]
    except KeyError:
        raise KeyError(f"unknown scheme {name!r}; known: {sorted(SCHEMES)}") from None
