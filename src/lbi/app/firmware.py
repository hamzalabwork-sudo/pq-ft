"""Firmware manifests, the vendor, and the device install policy (P1, P4, P5, P6).

A manifest names a device class, a sequence number (rollback protection, as in
SUIT) and the image digest. The vendor signs it; the signed manifest is the log
entry. A device installs an update only if
  1. it can adopt the delivered checkpoint (log signature, k witness
     cosignatures, consistency with its trusted checkpoint)        -> P2, P3
  2. the vendor signature verifies                                  -> authenticity
  3. the sequence number is higher than the installed one           -> P4
  4. the entry is included in the trusted checkpoint                -> P1
  5. the image is absent from the checkpoint's revocation tree      -> P5
     (keyed on the image digest, so a re-signed copy of a revoked image, under any
     sequence number or class, stays revoked)
  6. its view is fresh: a witness vouched for it within max_age     -> P6
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from ..log.checkpoint import SignedCheckpoint
from ..log.tlog import image_revocation_id
from ..log.verifier import DeviceVerifier
from ..merkle.sparse import SparseProof, key_of, verify_non_membership
from ..pq.schemes import KeyPair, SignatureScheme

MANIFEST_HEADER = b"lbi-manifest/v1\n"


@dataclass(frozen=True)
class Manifest:
    device_class: str
    seq: int
    image_digest: bytes

    def encode(self) -> bytes:
        return MANIFEST_HEADER + f"{self.device_class}\n{self.seq}\n".encode() + self.image_digest


@dataclass(frozen=True)
class SignedManifest:
    manifest: Manifest
    sig: bytes

    def entry(self) -> bytes:
        """The log entry (manifest + vendor signature)."""
        return self.manifest.encode() + self.sig

    def revocation_id(self) -> bytes:
        """What a revocation names: the image, independent of the manifest and signature bytes."""
        return image_revocation_id(self.manifest.image_digest)


@dataclass
class Vendor:
    scheme: SignatureScheme
    key: KeyPair

    def sign(self, device_class: str, seq: int, image: bytes) -> SignedManifest:
        m = Manifest(device_class, seq, hashlib.sha256(image).digest())
        return SignedManifest(m, self.scheme.sign(self.key.sk, m.encode()))


@dataclass
class UpdatePackage:
    """What the (possibly adversarial) network hands a device."""
    signed: SignedManifest
    index: int
    inclusion: list[bytes]
    nonrevocation: SparseProof | None
    checkpoint: SignedCheckpoint | None = None  # newer checkpoint to adopt first, if any
    consistency: list[bytes] = field(default_factory=list)


@dataclass
class FirmwareDevice:
    verifier: DeviceVerifier
    vendor_scheme: SignatureScheme
    vendor_pk: bytes
    device_class: str
    installed_seq: int = 0
    require_revocation: bool = True
    smt_depth: int = 256

    def migrate_vendor_key(self, scheme: SignatureScheme, pk: bytes) -> None:
        """C3: from now on accept only manifests signed with the (post-quantum) vendor key
        delivered in the migration bundle."""
        self.vendor_scheme, self.vendor_pk = scheme, pk

    def install(self, pkg: UpdatePackage, now: int | None = None) -> tuple[bool, str]:
        if pkg.checkpoint is not None:
            ok, why = self.verifier.adopt(pkg.checkpoint, pkg.consistency, now)
            if not ok:
                return False, "checkpoint rejected: " + why
        if now is not None and not self.verifier.is_fresh(now):
            return False, "stale view: no recent witness cosignature (possible censorship)"
        m = pkg.signed.manifest
        if m.device_class != self.device_class:
            return False, "wrong device class"
        if m.seq <= self.installed_seq:
            return False, "rollback: sequence number not higher than installed"
        entry = pkg.signed.entry()
        if not self.verifier.check_inclusion(entry, pkg.index, pkg.inclusion):
            return False, "manifest not in the trusted checkpoint"
        if self.require_revocation:
            root = self.verifier.trusted.revocation_root if self.verifier.trusted else None
            if root is None or pkg.nonrevocation is None or not verify_non_membership(
                    key_of(pkg.signed.revocation_id(), self.smt_depth), pkg.nonrevocation, root, self.smt_depth):
                return False, "revoked (or no valid non-revocation proof)"
        # The vendor signature is the costliest check, so it runs last (Algorithm 4).
        if not self.vendor_scheme.verify(self.vendor_pk, m.encode(), pkg.signed.sig):
            return False, "bad vendor signature"
        # The prototype does not model booting: it raises the installed sequence number here,
        # where a device would raise it only after a confirmed boot of the new image.
        self.installed_seq = m.seq
        return True, "installed"
