"""Checkpoints and cosignatures.

Modelled on the C2SP tlog-checkpoint / tlog-cosignature formats (origin line,
tree size, base64 root, extension lines; cosignature = signature over a
"cosignature/v1" header plus the checkpoint body). We add one extension line,
``epoch <e>``: the checkpoint sequence number. In the log-indexed LMS
construction (contribution C2) the epoch is also the LMS one-time-key index.
The byte encoding is not claimed to be wire-compatible with C2SP.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field

LOG_SIG_HEADER = b"lbi-checkpoint/v1\n"
COSIG_HEADER = b"lbi-cosignature/v1\n"
KEY_ID_LEN = 4  # like C2SP signed-note key hashes
TIME_LEN = 8


@dataclass(frozen=True)
class Checkpoint:
    origin: str
    size: int
    root: bytes
    epoch: int
    # Root of the revocation sparse Merkle tree (Section IV-E), as an extension line.
    # None keeps the body byte-identical to checkpoints without revocation.
    revocation_root: bytes | None = None

    def __post_init__(self) -> None:
        # The origin is one line: a newline in it would make enc() ambiguous.
        if "\n" in self.origin or "\r" in self.origin or not self.origin:
            raise ValueError("checkpoint origin must be a non-empty single line")

    def body(self) -> bytes:
        body = f"{self.origin}\n{self.size}\n{base64.b64encode(self.root).decode()}\nepoch {self.epoch}\n"
        if self.revocation_root is not None:
            body += f"revocation {base64.b64encode(self.revocation_root).decode()}\n"
        return body.encode()

    def log_message(self) -> bytes:
        return LOG_SIG_HEADER + self.body()


# A cosignature binds the witness-set policy (tlog.Policy) that the witness holds in force for the
# checkpoint's epoch, and the policy the checkpoint announces for the next epoch, if any: each is
# the SHA-256 of the vendor-signed policy entry, or None for the provisioned policy / no announcement.
PolicyTag = tuple[bytes | None, bytes | None]
NO_POLICY: PolicyTag = (None, None)


def cosig_message(cp: Checkpoint, time: int, policy: PolicyTag = NO_POLICY) -> bytes:
    """The signed cosignature message. With the provisioned policy and no announcement the message
    has no policy line, so it is byte-identical to a deployment without policy changes."""
    msg = COSIG_HEADER + f"time {time}\n".encode()
    if policy != NO_POLICY:
        in_force, pending = (base64.b64encode(h).decode() if h is not None else "-" for h in policy)
        msg += f"policy {in_force} {pending}\n".encode()
    return msg + cp.body()


@dataclass(frozen=True)
class Cosignature:
    witness: str
    time: int
    sig: bytes


@dataclass
class SignedCheckpoint:
    checkpoint: Checkpoint
    log_sig: bytes
    cosigs: list[Cosignature] = field(default_factory=list)

    def wire_size(self) -> int:
        """Bytes a device must download for this checkpoint."""
        return (
            len(self.checkpoint.body())
            + KEY_ID_LEN + len(self.log_sig)
            + sum(KEY_ID_LEN + TIME_LEN + len(c.sig) for c in self.cosigs)
        )

    def with_cosigs(self, cosigs: list[Cosignature]) -> "SignedCheckpoint":
        return SignedCheckpoint(self.checkpoint, self.log_sig, list(cosigs))
