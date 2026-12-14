"""Ed25519 signatures (via the `cryptography` package)."""

from __future__ import annotations

from dataclasses import dataclass

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat


@dataclass(frozen=True)
class KeyPair:
    private: Ed25519PrivateKey
    public_bytes: bytes

    @classmethod
    def generate(cls) -> "KeyPair":
        sk = Ed25519PrivateKey.generate()
        return cls(sk, sk.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw))

    @classmethod
    def from_seed(cls, seed: bytes) -> "KeyPair":
        """Deterministic key from a 32-byte seed (used for reproducible experiments)."""
        sk = Ed25519PrivateKey.from_private_bytes(seed[:32].ljust(32, b"\x00"))
        return cls(sk, sk.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw))

    def sign(self, msg: bytes) -> bytes:
        return self.private.sign(msg)


def verify(public_bytes: bytes, msg: bytes, sig: bytes) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(public_bytes).verify(sig, msg)
        return True
    except (InvalidSignature, ValueError):
        return False
