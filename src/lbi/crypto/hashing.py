"""Domain-separated hashing.

Merkle hashing follows RFC 6962 / RFC 9162: leaves are hashed as
H(0x00 || data) and interior nodes as H(0x01 || left || right), which prevents
second-preimage attacks that confuse a leaf with an interior node.
"""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
from dataclasses import dataclass

HASH_LEN = 32
LEAF_PREFIX = b"\x00"
NODE_PREFIX = b"\x01"


# --- hash metering -----------------------------------------------------------
# Device cost models convert *exact* counts of SHA-256 compression-function calls
# into cycles on a target microcontroller. Every SHA-256 call in lbi goes through
# sha256() below, so the meter sees all of them.
@dataclass
class HashMeter:
    calls: int = 0
    blocks: int = 0  # SHA-256 compression-function invocations

    def add(self, nbytes: int) -> None:
        self.calls += 1
        self.blocks += (nbytes + 9 + 63) // 64  # padding: 0x80 byte + 8-byte length


_meters: list[HashMeter] = []


@contextmanager
def metered():
    """Count SHA-256 calls/blocks inside the block: ``with metered() as m: ...``."""
    m = HashMeter()
    _meters.append(m)
    try:
        yield m
    finally:
        _meters.remove(m)


def sha256(data: bytes) -> bytes:
    if _meters:
        for m in _meters:
            m.add(len(data))
    return hashlib.sha256(data).digest()


def leaf_hash(data: bytes) -> bytes:
    return sha256(LEAF_PREFIX + data)


def node_hash(left: bytes, right: bytes) -> bytes:
    return sha256(NODE_PREFIX + left + right)


def tagged_hash(tag: str, *parts: bytes) -> bytes:
    """Hash with an explicit domain tag and length-prefixed parts (unambiguous encoding)."""
    t = tag.encode()
    buf = bytearray(len(t).to_bytes(2, "big") + t)
    for p in parts:
        buf += len(p).to_bytes(4, "big") + p
    return sha256(bytes(buf))


EMPTY_ROOT = sha256(b"")  # RFC 6962: root of the empty tree is SHA-256 of the empty string
