"""Crash-consistent boot record for commitment-first migration and trial boots (paper, Sec. III-I).

What a device must persist so that a power loss at any moment leaves it in a safe state:

* the migration phase (classical | committed | anchored), the committed (e0, digest of the anchors),
  and, once anchored, the digest of the adopted anchors (PQ witness keys, k, operator and vendor keys);
* the trusted checkpoint (size, epoch, root), its view time tau_d, and the epoch after which a kept
  classical view must be extended by a PQ-cosigned checkpoint before anything installs;
* the confirmed image (version, digest) and a pending trial image with its remaining trial boots.

The record is written to one of two flash slots, alternately, with a sequence number and a SHA-256 tag
over its contents; the bootloader loads the valid record with the highest sequence number. A write torn
by a power loss leaves an invalid slot, so the device boots from the previous record: every transition
is atomic. Transitions are pure functions of the record, applied in RAM only after ``commit`` returns.
This is a software model of the flash and of power loss, not a measurement on a board.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, replace

PHASES = ("classical", "committed", "anchored")
_Z = bytes(32)
_FMT = ">4sQB Q32s32s QQ32s Q q Q32s Q32sB"  # see BootRecord.encode
MAGIC = b"LBIR"


@dataclass(frozen=True)
class BootRecord:
    seq: int = 0
    phase: str = "classical"
    e0: int = 0
    commit_digest: bytes = _Z
    anchors_digest: bytes = _Z
    cp_size: int = 0
    cp_epoch: int = 0
    cp_root: bytes = _Z
    view_time: int = 0
    pq_confirm_after: int = -1  # -1: no PQ confirmation pending
    confirmed_version: int = 0
    confirmed_digest: bytes = _Z
    trial_version: int = 0  # 0: no trial image staged
    trial_digest: bytes = _Z
    trial_boots: int = 0

    def body(self) -> bytes:
        return struct.pack(_FMT, MAGIC, self.seq, PHASES.index(self.phase), self.e0, self.commit_digest,
                           self.anchors_digest, self.cp_size, self.cp_epoch, self.cp_root, self.view_time,
                           self.pq_confirm_after, self.confirmed_version, self.confirmed_digest,
                           self.trial_version, self.trial_digest, self.trial_boots)

    def encode(self) -> bytes:
        b = self.body()
        return b + hashlib.sha256(b).digest()

    @staticmethod
    def decode(raw: bytes) -> BootRecord | None:
        n = struct.calcsize(_FMT)
        if len(raw) < n + 32 or hashlib.sha256(raw[:n]).digest() != raw[n:n + 32]:
            return None
        f = struct.unpack(_FMT, raw[:n])
        if f[0] != MAGIC or f[2] >= len(PHASES):
            return None
        return BootRecord(f[1], PHASES[f[2]], *f[3:])


RECORD_BYTES = struct.calcsize(_FMT) + 32


class PowerLoss(Exception):
    """Raised by Flash when the simulated supply fails during a write."""


class Flash:
    """Two record slots. ``fail_after`` makes the next write stop after that many bytes (a torn write:
    the slot holds the new prefix and the old suffix)."""

    def __init__(self) -> None:
        self.slots = [bytearray(RECORD_BYTES), bytearray(RECORD_BYTES)]
        self.fail_after: int | None = None

    def write(self, slot: int, data: bytes) -> None:
        stop = len(data) if self.fail_after is None else min(self.fail_after, len(data))
        self.slots[slot][:stop] = data[:stop]
        if stop < len(data):
            self.fail_after = None
            raise PowerLoss(f"power lost after {stop} of {len(data)} bytes")


class RecordStore:
    def __init__(self, flash: Flash) -> None:
        self.flash = flash

    def _valid(self) -> list[tuple[int, BootRecord]]:
        out = [(i, BootRecord.decode(bytes(s))) for i, s in enumerate(self.flash.slots)]
        return [(i, r) for i, r in out if r is not None]

    def load(self) -> BootRecord:
        """The valid record with the highest sequence number; a factory-fresh device is classical."""
        v = self._valid()
        return max(v, key=lambda x: x[1].seq)[1] if v else BootRecord()

    def commit(self, rec: BootRecord) -> BootRecord:
        """Persist ``rec`` atomically into the slot that does not hold the current record."""
        v = self._valid()
        cur = max(v, key=lambda x: x[1].seq) if v else (1, BootRecord())
        new = replace(rec, seq=cur[1].seq + 1)
        self.flash.write(1 - cur[0], new.encode())
        return new


# --- transitions: each returns the next record, or raises Refused ---------------------------------

class Refused(Exception):
    pass


def frozen(r: BootRecord) -> bool:
    return r.phase == "committed"


def accept_commitment(r: BootRecord, e0: int, digest: bytes) -> BootRecord:
    if r.phase != "classical":
        raise Refused("a commitment is already held")
    return replace(r, phase="committed", e0=e0, commit_digest=digest)


def adopt(r: BootRecord, size: int, epoch: int, root: bytes, view_time: int) -> BootRecord:
    if frozen(r):
        raise Refused("frozen: waiting for the committed PQ anchors")
    if epoch <= r.cp_epoch and r.cp_size:
        raise Refused("rollback")
    after = r.pq_confirm_after if epoch <= r.pq_confirm_after else -1
    return replace(r, cp_size=size, cp_epoch=epoch, cp_root=root, view_time=view_time, pq_confirm_after=after)


def anchor(r: BootRecord, anchors_digest: bytes, e0: int, cstar: tuple[int, bytes], keep: bool) -> BootRecord:
    if r.phase != "committed":
        raise Refused("no commitment held")
    if anchors_digest != r.commit_digest or e0 != r.e0:
        raise Refused("anchors do not match the commitment")
    nr = replace(r, phase="anchored", anchors_digest=anchors_digest)
    if keep:
        return replace(nr, pq_confirm_after=r.cp_epoch)
    return replace(nr, cp_size=cstar[0], cp_epoch=e0, cp_root=cstar[1])


def stage_trial(r: BootRecord, version: int, digest: bytes) -> BootRecord:
    if frozen(r):
        raise Refused("frozen: waiting for the committed PQ anchors")
    if r.pq_confirm_after >= 0:
        raise Refused("kept classical view not yet extended by a PQ-cosigned checkpoint")
    if version <= r.confirmed_version:
        raise Refused("rollback")
    return replace(r, trial_version=version, trial_digest=digest, trial_boots=1)


def boot(r: BootRecord) -> tuple[BootRecord, int]:
    """Choose the image to run. A trial image runs once (its boot is recorded before it starts); if it
    has not confirmed by the next boot, the bootloader reverts to the confirmed image."""
    if r.trial_version and r.trial_boots > 0:
        return replace(r, trial_boots=r.trial_boots - 1), r.trial_version
    if r.trial_version:
        return replace(r, trial_version=0, trial_digest=_Z, trial_boots=0), r.confirmed_version
    return r, r.confirmed_version


def confirm(r: BootRecord) -> BootRecord:
    if not r.trial_version:
        raise Refused("no trial image")
    return replace(r, confirmed_version=r.trial_version, confirmed_digest=r.trial_digest,
                   trial_version=0, trial_digest=_Z, trial_boots=0)
