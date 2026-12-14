"""Append-only transparency log operated by a (possibly malicious) log operator.

Signing modes for the operator's checkpoint key:

* ``log_indexed=True`` (contribution C2, requires a stateful scheme such as LMS):
  the checkpoint for epoch e is signed with one-time-key index q = e. The signing
  "state" is the epoch counter, which is part of the replicated, witnessed log
  state rather than a counter hidden inside an HSM.
* ``log_indexed=False``: the scheme's own behaviour (stateless schemes, or LMS
  with its internal counter — the conventional, hazard-prone mode).

A new epoch is created only when the tree has grown. Asking for a checkpoint of
an idle log returns the existing one (same message, same signature), so idle
periods consume no one-time keys. Freshness for idle logs therefore requires
heartbeat entries; the cadence/key-lifetime trade-off is analysed in the paper.

Revocation. A revocation is itself a log entry, ``REVOKE_HEADER || key`` with key =
the sparse-Merkle key of the revoked *image* (``image_revocation_id``: the image digest,
not the manifest or manifest||signature, so a copy of a revoked image re-signed under
any sequence number or device class stays revoked). It grows the tree, so a
revocation-only checkpoint is an ordinary new epoch. The operator keeps, for every
revocation, the non-membership proof under the revocation root just before the
insertion; witnesses use this chain to check that the revocation root of a new
checkpoint evolves from the one they last cosigned by insertions only (rule W6),
and that every inserted key is a logged revocation entry. A witness that is also handed
the new entries (``entry_audit``: the compact range of its last cosigned tree and the
entries since) recomputes the new root itself and checks completeness as well: every
revocation entry logged since its last cosigned checkpoint was inserted (complete W6).

Key rotation (C3). ``rotate_key`` switches the operator key (e.g. classical ->
LMS); a log-indexed key then signs epoch e at index e - e0.

* ``logged=True`` (the protocol): the announcement is itself a log entry,
  ``ROTATE_HEADER || u64(e0) || u8(log_indexed) || u8(len(name)) || name || new_pk``.
  The next checkpoint, epoch e0 - 1, contains it and is the last one signed with the
  OLD key, which thereby signs the announcement; witnesses cosign it as usual. From
  epoch e0 on the new key signs. Witnesses learn the rotation from the logged entry
  (an inclusion proof between their last cosigned size and the announcing
  checkpoint, ``rotation_delta``); a device that was offline across the rotation
  adopts the announcing checkpoint and then applies the rotation package (entry +
  inclusion proof against it, ``rotation_package``). Only the operator appends
  rotation entries: ``submit`` refuses entries that start with ROTATE_HEADER.
* ``logged=False``: the switch happens at the next epoch with no log entry; witnesses
  and devices must be provisioned out of band (``Witness.rotate_log_key``,
  ``TrustPolicy.log_rotation``). Kept for the earlier experiments.

Origin succession (paper, "Reconfiguration and recovery"). After a quorum split (no
checkpoint of an epoch gathers k cosignatures), a restore of the whole operator or a lost
signer state, the log cannot progress and its origin is retired. The vendor signs a
succession entry (``Succession``) naming the retired origin, the base (the last checkpoint
that gathered k cosignatures), the successor origin, its first epoch e0 (after every epoch
used under the old origin, so no stateful key signs an epoch twice) and its policy: operator
key, witness set and k. Because the retired log cannot include new entries, the entry is
the first entry of the successor log, whose tree extends the base (``succeed``).
Witnesses (W8, witness.py) and devices (``DeviceVerifier.follow_succession``) accept the
successor's first checkpoint only if it includes the entry at index base_size, extends
the base, resp. the device's trusted checkpoint, and carries k cosignatures from the
current witness set; then they switch to the successor's policy and refuse every
further checkpoint of the retired origin. A succession is single use: a witness keeps a
second, different vendor-signed succession of a retired origin as evidence.

Witness-set and threshold changes (``Policy``, paper "Reconfiguration and recovery"). The
vendor signs a policy entry naming the origin, the new witness set (name, scheme, key), the
new k and the first epoch e0 from which it applies; the operator logs it (``log_policy``) so
that the next checkpoint, epoch e0 - 1, announces it, as for a logged rotation. Witnesses
check it when they cosign the announcing checkpoint (W9, witness.py): a removed witness
stops cosigning at e0, and an added witness starts from the announcing checkpoint
(``Witness.join``). Cosignatures name the policy in force and the announced one. A device
applies the entry only together with the announcing checkpoint, whose cosignatures under its
current policy must name it (``DeviceVerifier.adopt(..., announce=...)``), and counts
cosignatures that name the new policy from e0 on. e0 makes the entry single
use: re-logged later, it no longer announces the next epoch. Only the operator appends
policy entries (``submit`` refuses them).
"""

from __future__ import annotations

from dataclasses import dataclass

from lbi.merkle.sparse import REVOKED, SparseMerkleTree, SparseProof, key_of
from lbi.merkle.tree import MerkleTree
from lbi.pq.schemes import LMSScheme, SCHEMES, KeyPair, SignatureScheme

from .checkpoint import Checkpoint, Cosignature, SignedCheckpoint


REVOKE_HEADER = b"lbi-revoke/v1\n"


class KeyExhausted(RuntimeError):
    pass


def revocation_entry(key: int, depth: int) -> bytes:
    return REVOKE_HEADER + key.to_bytes(depth // 8, "big")


def parse_revocation_entry(entry: bytes) -> int | None:
    """The sparse-Merkle key of a revocation entry, or None."""
    if not entry.startswith(REVOKE_HEADER):
        return None
    kb = entry[len(REVOKE_HEADER):]
    return int.from_bytes(kb, "big") if 0 < len(kb) <= 32 else None


IMAGE_ID_HEADER = b"lbi-image/v1\n"


def image_revocation_id(image_digest: bytes) -> bytes:
    """What a revocation names: the image (its SHA-256 digest), whatever manifest carries it."""
    return IMAGE_ID_HEADER + image_digest


@dataclass(frozen=True)
class EntryAudit:
    """What a witness needs to recompute a new root itself (complete W6): the compact range of
    its last cosigned tree (MerkleTree.compact_range) and the entries appended since."""
    compact: tuple[bytes, ...]
    entries: tuple[bytes, ...]


ROTATE_HEADER = b"lbi-rotate/v1\n"


def rotation_entry(epoch0: int, scheme_name: str, pk: bytes, log_indexed: bool) -> bytes:
    name = scheme_name.encode()
    return ROTATE_HEADER + epoch0.to_bytes(8, "big") + bytes([int(log_indexed), len(name)]) + name + pk


def parse_rotation_entry(entry: bytes) -> tuple[int, str, bool, bytes] | None:
    """-> (e0, scheme name, log_indexed, new public key), or None if not a rotation entry."""
    h = len(ROTATE_HEADER)
    if not entry.startswith(ROTATE_HEADER) or len(entry) < h + 10:
        return None
    e0 = int.from_bytes(entry[h:h + 8], "big")
    flag, ln = entry[h + 8], entry[h + 9]
    if flag > 1 or len(entry) < h + 10 + ln:
        return None
    try:
        name = entry[h + 10:h + 10 + ln].decode()
    except UnicodeDecodeError:
        return None
    return e0, name, bool(flag), entry[h + 10 + ln:]


def scheme_by_name(name: str) -> SignatureScheme | None:
    """Resolve a scheme named in a rotation entry (registry, or any LMS parameter set)."""
    if name in SCHEMES:
        return SCHEMES[name]
    if name.startswith("lms-"):  # e.g. lms-m24_h5-w8
        try:
            mh, w = name[4:].split("-")
            m, h = mh.split("_")
            s = LMSScheme(f"LMS_SHA256_{m.upper()}_{h.upper()}", f"LMOTS_SHA256_N{m[1:]}_{w.upper()}")
        except (ValueError, StopIteration):
            return None
        return s if s.name == name else None
    return None


@dataclass(frozen=True)
class RotationOp:
    """A logged operator-key rotation, as handed to a witness or a device."""
    index: int  # log index of the rotation entry
    entry: bytes
    inclusion: tuple[bytes, ...]  # inclusion proof against the checkpoint it is checked against


SUCCEED_HEADER = b"lbi-succession/v1\n"


def _lp(b: bytes) -> bytes:
    return len(b).to_bytes(4, "big") + b


@dataclass(frozen=True)
class Succession:
    """A succession policy entry (see the module docstring); the vendor signs ``body()``,
    whose header separates it from manifests, and the log entry is ``entry(sig)``."""
    origin: str  # the retired origin
    successor: str  # the successor origin
    base_size: int  # base: the last checkpoint of `origin` that gathered k cosignatures
    base_root: bytes
    base_revocation_root: bytes | None
    epoch0: int  # first epoch of the successor, signed at one-time index 0 if log-indexed
    scheme: str  # successor operator key: scheme name, public key, log-indexed signing
    pk: bytes
    log_indexed: bool
    witnesses: tuple[tuple[str, str, bytes], ...]  # successor witness set: (name, scheme name, pk)
    k: int

    def body(self) -> bytes:
        f = [self.origin.encode(), self.successor.encode(), self.base_size.to_bytes(8, "big"), self.base_root,
             self.base_revocation_root or b"", self.epoch0.to_bytes(8, "big"), self.scheme.encode(), self.pk,
             bytes([self.log_indexed]), self.k.to_bytes(2, "big")]
        for name, scheme, pk in self.witnesses:
            f += [name.encode(), scheme.encode(), pk]
        return SUCCEED_HEADER + b"".join(map(_lp, f))

    def entry(self, vendor_sig: bytes) -> bytes:
        return self.body() + _lp(vendor_sig)


def parse_succession_entry(entry: bytes) -> tuple[Succession, bytes] | None:
    """-> (succession, vendor signature), or None if not a (canonically encoded) succession entry."""
    if not entry.startswith(SUCCEED_HEADER):
        return None
    f, i = [], len(SUCCEED_HEADER)
    while i + 4 <= len(entry):
        n = int.from_bytes(entry[i:i + 4], "big")
        f.append(entry[i + 4:i + 4 + n])
        i += 4 + n
    if len(f) < 11 or (len(f) - 11) % 3:
        return None
    try:
        ws = tuple((f[j].decode(), f[j + 1].decode(), f[j + 2]) for j in range(10, len(f) - 1, 3))
        s = Succession(f[0].decode(), f[1].decode(), int.from_bytes(f[2], "big"), f[3], f[4] or None,
                       int.from_bytes(f[5], "big"), f[6].decode(), f[7], f[8] == b"\x01", ws,
                       int.from_bytes(f[9], "big"))
    except UnicodeDecodeError:
        return None
    return (s, f[-1]) if s.entry(f[-1]) == entry else None


SuccessionOp = RotationOp  # same shape: (log index, entry, inclusion proof)


POLICY_HEADER = b"lbi-policy/v1\n"


@dataclass(frozen=True)
class Policy:
    """A policy entry changing the witness set and k of ``origin`` from epoch ``epoch0`` on
    (see the module docstring); the vendor signs ``body()``, the log entry is ``entry(sig)``."""
    origin: str
    epoch0: int
    witnesses: tuple[tuple[str, str, bytes], ...]  # (name, scheme name, public key)
    k: int

    def body(self) -> bytes:
        f = [self.origin.encode(), self.epoch0.to_bytes(8, "big"), self.k.to_bytes(2, "big")]
        for name, scheme, pk in self.witnesses:
            f += [name.encode(), scheme.encode(), pk]
        return POLICY_HEADER + b"".join(map(_lp, f))

    def entry(self, vendor_sig: bytes) -> bytes:
        return self.body() + _lp(vendor_sig)

    def resolve(self) -> dict[str, tuple[SignatureScheme, bytes]] | None:
        """-> name -> (scheme, key), or None if a scheme is unknown, a name repeats or k is
        not in 1..|W|."""
        out: dict[str, tuple[SignatureScheme, bytes]] = {}
        for name, scheme_name, pk in self.witnesses:
            scheme = scheme_by_name(scheme_name)
            if scheme is None or name in out:
                return None
            out[name] = (scheme, pk)
        return out if 1 <= self.k <= len(out) else None


def parse_policy_entry(entry: bytes) -> tuple[Policy, bytes] | None:
    """-> (policy, vendor signature), or None if not a (canonically encoded) policy entry."""
    if not entry.startswith(POLICY_HEADER):
        return None
    f, i = [], len(POLICY_HEADER)
    while i + 4 <= len(entry):
        n = int.from_bytes(entry[i:i + 4], "big")
        f.append(entry[i + 4:i + 4 + n])
        i += 4 + n
    if len(f) < 4 or (len(f) - 4) % 3:
        return None
    try:
        ws = tuple((f[j].decode(), f[j + 1].decode(), f[j + 2]) for j in range(3, len(f) - 1, 3))
        p = Policy(f[0].decode(), int.from_bytes(f[1], "big"), ws, int.from_bytes(f[2], "big"))
    except UnicodeDecodeError:
        return None
    return (p, f[-1]) if p.entry(f[-1]) == entry else None


PolicyOp = RotationOp  # same shape: (log index, entry, inclusion proof)


@dataclass(frozen=True)
class RevocationOp:
    """One add-only insertion into the revocation tree, as handed to a witness."""
    index: int  # log index of the revocation entry
    key: int
    proof: SparseProof  # non-membership proof under the root just before the insertion
    inclusion: tuple[bytes, ...] = ()  # inclusion of the revocation entry in the new checkpoint


class TransparencyLog:
    def __init__(self, origin: str, scheme: SignatureScheme, key: KeyPair, *, log_indexed: bool = False):
        if log_indexed and not scheme.stateful:
            raise ValueError("log-indexed signing needs a stateful (one-time-key) scheme")
        self.origin, self.scheme, self.key, self.log_indexed = origin, scheme, key, log_indexed
        self.tree = MerkleTree()
        self.entries: list[bytes] = []
        self.epoch = -1
        self.checkpoints: dict[int, SignedCheckpoint] = {}
        self.revocations: SparseMerkleTree | None = None  # set to enable revocation roots
        self.revocation_ops: list[RevocationOp] = []
        self.epoch0 = 0  # first epoch signed by the current key (rotate_key)
        self.rotation_ops: list[tuple[int, int]] = []  # (log index, e0) of logged rotation entries
        self._pending: tuple[int, SignatureScheme, KeyPair, bool] | None = None
        self.succession: tuple[int, int] | None = None  # (log index, e0) of the succession entry
        self.policy_ops: list[tuple[int, int]] = []  # (log index, e0) of logged policy entries

    def succeed(self, entry: bytes, scheme: SignatureScheme, key: KeyPair) -> "TransparencyLog":
        """Start the successor log named by a vendor-signed succession entry of this origin:
        this log's first base_size entries, then the entry; epochs start at e0 and are signed
        with the successor operator key (scheme, key), which the entry names."""
        p = parse_succession_entry(entry)
        s = p[0] if p is not None else None
        if s is None or s.origin != self.origin or (s.scheme, s.pk) != (scheme.name, key.pk):
            raise ValueError("not a succession entry of this origin for this key")
        new = TransparencyLog(s.successor, scheme, key, log_indexed=s.log_indexed)
        for e in self.entries[:s.base_size]:
            new.append(e)
        if new.tree.root() != s.base_root:
            raise ValueError("the base is not a prefix of this log")
        if self.revocations is not None:  # replay the revocations the base contains
            new.revocations = SparseMerkleTree(self.revocations.depth)
            for op in self.revocation_ops:
                if op.index < s.base_size:
                    new.revocation_ops.append(RevocationOp(op.index, op.key, new.revocations.prove(op.key)))
                    new.revocations.set(op.key, REVOKED)
        new.epoch, new.epoch0 = s.epoch0 - 1, s.epoch0
        new.succession = (new.append(entry), s.epoch0)
        if hasattr(self, "promise_key"):
            new.set_promise_key(self.promise_scheme, self.promise_key)
        return new

    def succession_package(self) -> SuccessionOp:
        """The succession entry with its inclusion proof against the successor's first
        checkpoint (epoch e0): what witnesses check to cosign it, and devices to follow it."""
        assert self.succession is not None
        i, e0 = self.succession
        return SuccessionOp(i, self.entries[i], tuple(self.inclusion_proof(i, self.checkpoints[e0].checkpoint.size)))

    def revoke(self, identifier: bytes) -> int:
        """Revoke an image (identifier = image_revocation_id(digest)): appends a revocation entry and
        inserts the key into the revocation tree; visible from the next checkpoint."""
        if self.revocations is None:
            self.revocations = SparseMerkleTree()
        d = self.revocations.depth
        key = key_of(identifier, d)
        if self.revocations.get(key) is not None:
            return -1  # already revoked
        proof = self.revocations.prove(key)
        idx = self.append(revocation_entry(key, d))
        self.revocations.set(key, REVOKED)
        self.revocation_ops.append(RevocationOp(idx, key, proof))
        return idx

    def entry_audit(self, old_size: int, new_size: int) -> EntryAudit:
        """Compact range at old_size and the entries [old_size, new_size) (complete W6)."""
        return EntryAudit(tuple(self.tree.compact_range(old_size)), tuple(self.entries[old_size:new_size]))

    def revocation_delta(self, old_size: int, new_size: int) -> list[RevocationOp]:
        """Insertions logged at indices [old_size, new_size), with inclusion proofs
        against the tree of size new_size (what a witness needs for rule W6)."""
        return [RevocationOp(o.index, o.key, o.proof, tuple(self.inclusion_proof(o.index, new_size)))
                for o in self.revocation_ops if old_size <= o.index < new_size]

    def rotate_key(self, scheme: SignatureScheme, key: KeyPair, *, log_indexed: bool, logged: bool = False) -> int:
        """Switch to a new operator key; returns the first epoch it signs (e0).

        logged=False: the new key signs from the next epoch on (out-of-band provisioning).
        logged=True: appends the rotation entry; the next checkpoint (epoch e0 - 1) is
        signed with the old key and announces the rotation; the new key signs from e0."""
        if log_indexed and not scheme.stateful:
            raise ValueError("log-indexed signing needs a stateful (one-time-key) scheme")
        if self._pending is not None:
            raise RuntimeError("a rotation is already pending")
        if not logged:
            self.scheme, self.key, self.log_indexed = scheme, key, log_indexed
            self.epoch0 = self.epoch + 1
            return self.epoch0
        e0 = self.epoch + 2
        idx = self.append(rotation_entry(e0, scheme.name, key.pk, log_indexed))
        self.rotation_ops.append((idx, e0))
        self._pending = (e0, scheme, key, log_indexed)
        return e0

    def rotation_delta(self, old_size: int, new_size: int) -> list[RotationOp]:
        """Rotation entries logged at indices [old_size, new_size), with inclusion proofs
        against the tree of size new_size (what a witness needs to learn a rotation)."""
        return [RotationOp(i, self.entries[i], tuple(self.inclusion_proof(i, new_size)))
                for i, _ in self.rotation_ops if old_size <= i < new_size]

    def rotation_package(self, epoch0: int) -> RotationOp:
        """What a device that adopted the announcing checkpoint (epoch e0 - 1) needs."""
        i = next(i for i, e in self.rotation_ops if e == epoch0)
        return RotationOp(i, self.entries[i], tuple(self.inclusion_proof(i, self.checkpoints[epoch0 - 1].checkpoint.size)))

    def log_policy(self, entry: bytes) -> int:
        """Append a vendor-signed policy entry of this origin; the next checkpoint (epoch
        e0 - 1) announces it, so the entry must name e0 = epoch + 2. Returns the log index.
        The operator does not check the vendor signature: witnesses and devices do."""
        p = parse_policy_entry(entry)
        if p is None or p[0].origin != self.origin or p[0].epoch0 != self.epoch + 2:
            raise ValueError("not a policy entry of this origin for the epoch after the next checkpoint")
        if any(e0 == p[0].epoch0 for _, e0 in self.policy_ops):
            raise RuntimeError("a policy entry for this epoch is already logged")
        idx = self.append(entry)
        self.policy_ops.append((idx, p[0].epoch0))
        return idx

    def policy_delta(self, old_size: int, new_size: int) -> list[PolicyOp]:
        """Policy entries logged at indices [old_size, new_size), with inclusion proofs against
        the tree of size new_size (what a witness checks under W9)."""
        return [PolicyOp(i, self.entries[i], tuple(self.inclusion_proof(i, new_size)))
                for i, _ in self.policy_ops if old_size <= i < new_size]

    def policy_package(self, epoch0: int, size: int | None = None) -> PolicyOp:
        """The policy entry for e0 with its inclusion proof against the tree of ``size``
        (default: the announcing checkpoint, epoch e0 - 1): what a device applies."""
        i = next(i for i, e in self.policy_ops if e == epoch0)
        size = self.checkpoints[epoch0 - 1].checkpoint.size if size is None else size
        return PolicyOp(i, self.entries[i], tuple(self.inclusion_proof(i, size)))

    def revocation_proof(self, identifier: bytes) -> SparseProof:
        assert self.revocations is not None
        return self.revocations.prove(key_of(identifier, self.revocations.depth))

    # -- operations ----------------------------------------------------------
    def set_promise_key(self, scheme: SignatureScheme, key: KeyPair) -> None:
        """Separate stateless key for inclusion promises (see promise.py)."""
        if scheme.stateful:
            raise ValueError("promises are signed per submission: use a stateless scheme")
        self.promise_scheme, self.promise_key = scheme, key

    def submit(self, entry: bytes, *, mmd: int = 1, censor: bool = False):
        """Accept an entry: assign it the next index, append it and return a signed promise
        that every checkpoint of epoch >= epoch + mmd contains it at that index. ``censor``
        models an operator that issues the promise but never appends (attack A10); the
        index then goes to the next entry it does append."""
        from .promise import make_promise
        if entry.startswith((ROTATE_HEADER, SUCCEED_HEADER, POLICY_HEADER)):
            raise ValueError("rotation, succession and policy entries are appended by the operator only")
        p = make_promise(self.origin, entry, len(self.entries), self.epoch + mmd, self.promise_scheme,
                         self.promise_key.sk)
        if not censor:
            self.append(entry)
        return p

    def append(self, entry: bytes) -> int:
        self.entries.append(entry)
        return self.tree.append(entry)

    @property
    def size(self) -> int:
        return len(self.tree)

    @property
    def latest(self) -> SignedCheckpoint | None:
        return self.checkpoints.get(self.epoch)

    def checkpoint(self) -> SignedCheckpoint:
        last = self.latest
        rev = self.revocations.root if self.revocations is not None else None
        if last is not None and last.checkpoint.size == self.size and last.checkpoint.revocation_root == rev:
            return last  # idle: no new epoch, no new one-time key
        cp = Checkpoint(self.origin, self.size, self.tree.root(), self.epoch + 1, rev)
        scp = SignedCheckpoint(cp, self.sign_checkpoint(cp))
        self.epoch = cp.epoch
        self.checkpoints[cp.epoch] = scp
        if self._pending is not None and cp.epoch == self._pending[0] - 1:
            # the announcing checkpoint is signed: the new key takes over from e0
            e0, self.scheme, self.key, self.log_indexed = self._pending
            self.epoch0, self._pending = e0, None
        return scp

    def sign_checkpoint(self, cp: Checkpoint, *, unsafe: bool = False) -> bytes:
        """Raw signing capability. Honest flow uses checkpoint(); attack
        experiments call this directly to model a malicious or confused operator."""
        if self.log_indexed:
            q = cp.epoch - self.epoch0
            cap = getattr(self.scheme, "lms", None)
            if cap is not None and q >= cap.capacity:
                raise KeyExhausted(f"epoch {cp.epoch} exceeds LMS capacity {cap.capacity}")
            if unsafe:
                return self.key.sk.sign_at(q, cp.log_message(), unsafe=True)
            return self.scheme.sign(self.key.sk, cp.log_message(), index=q)
        if unsafe and self.scheme.stateful:
            return self.key.sk.sign(cp.log_message(), unsafe=True)
        return self.scheme.sign(self.key.sk, cp.log_message())

    def add_cosignature(self, epoch: int, cosig: Cosignature) -> None:
        scp = self.checkpoints[epoch]
        scp.cosigs = [c for c in scp.cosigs if c.witness != cosig.witness] + [cosig]

    # -- proofs ----------------------------------------------------------------
    def inclusion_proof(self, index: int, size: int) -> list[bytes]:
        return self.tree.inclusion_proof(index, size)

    def consistency_proof(self, old: int, new: int) -> list[bytes]:
        return self.tree.consistency_proof(old, new)
