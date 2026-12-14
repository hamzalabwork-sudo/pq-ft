"""Recompute the compliance circuit's Poseidon roots from the entries of a checkpoint (an auditor's job).

Deterministic rules, applied to the entries of the log in log order (``zk_roots``):

* Manifest tree. Every entry that parses as a manifest (``lbi-manifest/v1``: class, sequence number,
  SHA-256 image digest, then the vendor signature) with a sequence number below 2^32 (the circuit's
  range) gives the leaf Poseidon(1, c, v, d_hi, d_lo), where c = class_id(class) and d_hi, d_lo are
  the big-endian halves of the digest. Leaves are placed in log order (the i-th manifest entry is
  leaf i) in a Poseidon tree of depth ``log_depth`` with empty leaves 0. An auditor configured with the
  vendor key (``vendor``; witnesses pass the key they hold for rules W8/W9) admits only manifests whose
  vendor signature verifies, so an unsigned or forged manifest that the operator logged is not a leaf.
  Without a vendor key, signatures are not checked (the log itself does not check them).
* Revocation tree. A revocation entry (``lbi-revoke/v1``) names the SHA-256 sparse-Merkle key of an
  image (tlog.revocation_entry, tlog.image_revocation_id). The Poseidon revocation SMT holds, with value
  1, the leaf of every manifest entry in the checkpoint whose image has a revoked key in the checkpoint,
  whether the revocation was logged before or after the manifest. A revocation of a manifest that
  is not in the log has no Poseidon leaf to revoke; the manifest cannot be proved compliant either,
  as it is not in the manifest tree, and it is revoked from the checkpoint that logs it.
* Enrolment. The fleet operator logs ``Enrolment`` entries (device-tree root, number of enrolled
  devices, tree depth, leaf format) signed with its key. An entry is valid if the signature verifies
  under the configured fleet key and its enrolment epoch is larger than that of every earlier valid
  entry (a re-logged old entry is ignored). The enrolment in force at a checkpoint is the last valid
  entry it contains. The device tree itself is not derivable from the log: its root is the fleet
  operator's claim, public and append-only but trusted.

* Per-class policy (optional; only if the auditor is configured with a policy authority). The
  authority (in the prototype the vendor, who knows which releases fix what) logs ``Policy`` entries
  (``lbi-zkpolicy/v1``: authority name, policy epoch, tree depth, and the list of (class name,
  v_min) pairs) signed with its key. An entry is valid if the signature verifies under the configured
  authority key, its policy epoch is larger than that of every earlier valid entry, it lists at least
  one class, no class twice (by class_id), every v_min below 2^32, and no more classes than the tree
  of its depth holds. The policy in force is the last valid entry. Its tree has the leaves
  Poseidon(5, class_id, v_min), sorted by class_id, in a Poseidon tree of the entry's depth (empty
  leaves 0). A class has at most one v_min because the rule rejects duplicates; a class with no entry
  cannot be proved compliant. The policy is public: anyone reads the (class, v_min) list from the log.

``ZkAuditor`` does the same incrementally (witnesses use it for rule W10); ``zk_roots`` recomputes
from scratch from the entries of a verified checkpoint.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from ..app.firmware import MANIFEST_HEADER, Manifest
from ..log.checkpoint import Checkpoint
from ..log.tlog import REVOKE_HEADER, image_revocation_id
from ..log.zkroots import EnrolmentInfo, PolicyInfo, ZkRoots
from ..merkle.sparse import key_of
from ..merkle.tree import MerkleTree
from ..pq.schemes import SignatureScheme
from .poseidon import poseidon
from .trees import PoseidonMerkleTree, PoseidonSMT

TAG_MANIFEST, TAG_DEVICE, TAG_NF, TAG_REPORT, TAG_POLICY = 1, 2, 3, 4, 5
SEQ_BITS = 32
REVOKED_VALUE = 1


def class_id(device_class: str) -> int:
    """Field encoding of a device class: the first 128 bits of a tagged SHA-256 of its name."""
    return int.from_bytes(hashlib.sha256(b"lbi-zk-class/v1\n" + device_class.encode()).digest()[:16], "big")


def manifest_fields(m: Manifest) -> tuple[int, int, int, int]:
    d = m.image_digest
    return class_id(m.device_class), m.seq, int.from_bytes(d[:16], "big"), int.from_bytes(d[16:32], "big")


def manifest_leaf(m: Manifest) -> int:
    return poseidon([TAG_MANIFEST, *manifest_fields(m)])


def parse_manifest_entry(entry: bytes) -> Manifest | None:
    """The manifest of a log entry (manifest encoding || vendor signature), or None."""
    if not entry.startswith(MANIFEST_HEADER):
        return None
    rest = entry[len(MANIFEST_HEADER):]
    i = rest.find(b"\n")
    j = rest.find(b"\n", i + 1) if i > 0 else -1
    if i <= 0 or j < 0 or len(rest) < j + 1 + 32:
        return None
    try:
        cls, seq_s = rest[:i].decode(), rest[i + 1:j].decode("ascii")
    except UnicodeDecodeError:
        return None
    if not seq_s.isdigit() or str(int(seq_s)) != seq_s or "\r" in cls:
        return None
    m = Manifest(cls, int(seq_s), rest[j + 1:j + 33])
    return m if entry.startswith(m.encode()) else None


# --- logged enrolment entry --------------------------------------------------------------------------
ENROL_HEADER = b"lbi-enrol/v1\n"


def _lp(b: bytes) -> bytes:
    return len(b).to_bytes(4, "big") + b


@dataclass(frozen=True)
class Enrolment:
    """A fleet operator's enrolment entry; it signs ``body()``, the log entry is ``entry(sig)``."""
    fleet: str  # one token (no whitespace)
    epoch: int  # enrolment epoch, strictly increasing in log order
    device_root: int
    devices: int
    depth: int
    binding: bool  # leaves Poseidon(2, x, c, Ax, Ay) (device key) instead of Poseidon(2, x, c)

    def __post_init__(self) -> None:
        if not self.fleet or any(ch.isspace() for ch in self.fleet):
            raise ValueError("fleet name must be one non-empty token")

    def body(self) -> bytes:
        f = [self.fleet.encode(), self.epoch.to_bytes(8, "big"), self.device_root.to_bytes(32, "big"),
             self.devices.to_bytes(8, "big"), bytes([self.depth, int(self.binding)])]
        return ENROL_HEADER + b"".join(map(_lp, f))

    def entry(self, fleet_sig: bytes) -> bytes:
        return self.body() + _lp(fleet_sig)

    def info(self) -> EnrolmentInfo:
        return EnrolmentInfo(self.fleet, self.epoch, self.device_root, self.devices, self.depth, self.binding)


def parse_enrolment_entry(entry: bytes) -> tuple[Enrolment, bytes] | None:
    if not entry.startswith(ENROL_HEADER):
        return None
    f, i = [], len(ENROL_HEADER)
    while i + 4 <= len(entry):
        n = int.from_bytes(entry[i:i + 4], "big")
        f.append(entry[i + 4:i + 4 + n])
        i += 4 + n
    if len(f) != 6 or len(f[1]) != 8 or len(f[2]) != 32 or len(f[3]) != 8 or len(f[4]) != 2 or f[4][1] > 1:
        return None
    try:
        e = Enrolment(f[0].decode(), int.from_bytes(f[1], "big"), int.from_bytes(f[2], "big"),
                      int.from_bytes(f[3], "big"), f[4][0], bool(f[4][1]))
    except (UnicodeDecodeError, ValueError):
        return None
    return (e, f[5]) if e.entry(f[5]) == entry else None


Fleet = tuple[str, SignatureScheme, bytes]  # (fleet name, scheme, public key)
Authority = tuple[str, SignatureScheme, bytes]  # (policy authority name, scheme, public key)


# --- logged per-class policy entry ---------------------------------------------------------------------
POLICY_HEADER = b"lbi-zkpolicy/v1\n"
MAX_POLICY_DEPTH = 16


def policy_leaf(cls: int, v_min: int) -> int:
    return poseidon([TAG_POLICY, cls, v_min])


@dataclass(frozen=True)
class Policy:
    """A policy authority's per-class minimum versions; it signs ``body()``, the log entry is ``entry(sig)``."""
    authority: str  # one token (no whitespace)
    epoch: int  # policy epoch, strictly increasing in log order
    depth: int  # depth of the Poseidon policy tree
    minimums: tuple[tuple[str, int], ...]  # (class name, v_min)

    def __post_init__(self) -> None:
        if not self.authority or any(ch.isspace() for ch in self.authority):
            raise ValueError("authority name must be one non-empty token")

    def body(self) -> bytes:
        f = [self.authority.encode(), self.epoch.to_bytes(8, "big"), bytes([self.depth]),
             len(self.minimums).to_bytes(4, "big")]
        for name, v in self.minimums:
            f += [name.encode(), v.to_bytes(8, "big")]
        return POLICY_HEADER + b"".join(map(_lp, f))

    def entry(self, sig: bytes) -> bytes:
        return self.body() + _lp(sig)

    def problem(self) -> str:
        """Why the entry is not a valid policy ('' if it is); signature and epoch order aside."""
        if not 1 <= self.depth <= MAX_POLICY_DEPTH:
            return "policy tree depth out of range"
        if not self.minimums:
            return "empty policy"
        if len(self.minimums) > 1 << self.depth:
            return "more classes than the policy tree holds"
        ids = [class_id(n) for n, _ in self.minimums]
        if len(set(ids)) != len(ids):
            return "a class is listed twice"
        if any(not 0 <= v < 1 << SEQ_BITS for _, v in self.minimums):
            return "v_min out of range"
        return ""

    def leaves(self) -> list[tuple[int, int, int]]:
        """(class_id, v_min, leaf), sorted by class_id: the order of the policy tree."""
        return sorted((class_id(n), v, policy_leaf(class_id(n), v)) for n, v in self.minimums)

    def tree(self) -> PoseidonMerkleTree:
        return PoseidonMerkleTree([leaf for _, _, leaf in self.leaves()], self.depth)

    def v_min(self, device_class: str) -> int | None:
        return dict(self.minimums).get(device_class)

    def path(self, cls: int) -> tuple[int, list[int], list[int]]:
        """(v_min, siblings, path bits) of the leaf of class id ``cls``."""
        leaves = self.leaves()
        i = next(j for j, (c, _, _) in enumerate(leaves) if c == cls)
        sib, bits = self.tree().path(i)
        return leaves[i][1], sib, bits

    def info(self) -> PolicyInfo:
        return PolicyInfo(self.authority, self.epoch, self.depth, len(self.minimums), self.tree().root)


def parse_policy_entry(entry: bytes) -> tuple[Policy, bytes] | None:
    if not entry.startswith(POLICY_HEADER):
        return None
    f, i = [], len(POLICY_HEADER)
    while i + 4 <= len(entry):
        n = int.from_bytes(entry[i:i + 4], "big")
        f.append(entry[i + 4:i + 4 + n])
        i += 4 + n
    if len(f) < 5 or len(f[1]) != 8 or len(f[2]) != 1 or len(f[3]) != 4:
        return None
    n = int.from_bytes(f[3], "big")
    if len(f) != 5 + 2 * n or any(len(f[4 + 2 * j + 1]) != 8 for j in range(n)):
        return None
    try:
        p = Policy(f[0].decode(), int.from_bytes(f[1], "big"), f[2][0],
                   tuple((f[4 + 2 * j].decode(), int.from_bytes(f[5 + 2 * j], "big")) for j in range(n)))
    except (UnicodeDecodeError, ValueError):
        return None
    return (p, f[-1]) if p.entry(f[-1]) == entry else None


# --- the auditor ---------------------------------------------------------------------------------------
class ZkAuditor:
    """Keeps the log entries and recomputes the Poseidon roots at any checkpoint it holds."""

    def __init__(self, fleet: Fleet | None = None, policy: Authority | None = None,
                 vendor: tuple | None = None):
        self.fleet = fleet
        self.vendor = vendor  # (scheme, pk): admit only vendor-signed manifests
        self.policy_authority = policy
        self.entries: list[bytes] = []
        self.tree = MerkleTree()
        self.manifests: list[tuple[int, int, bytes]] = []  # (log index, Poseidon leaf, manifest encoding)
        self.revocations: list[tuple[int, int, int]] = []  # (log index, SMT depth, SHA-256 key)
        self.enrolments: list[tuple[int, Enrolment]] = []  # valid entries: (log index, entry)
        self.policies: list[tuple[int, Policy]] = []  # valid policy entries: (log index, entry)

    @property
    def size(self) -> int:
        return len(self.entries)

    def extend(self, entries: list[bytes], size: int | None = None, root: bytes | None = None) -> tuple[bool, str]:
        """Append ``entries``. If (size, root) is given, they must be the entries from the auditor's
        size up to ``size`` (none if it already holds them), and the log's tree of that size must have
        that root; otherwise nothing is appended."""
        if size is not None and root is not None:
            if len(entries) != max(0, size - self.size):
                return False, f"expected the {max(0, size - self.size)} entries up to size {size}"
            t = MerkleTree()
            t.levels = [lvl[:] for lvl in self.tree.levels]
            for e in entries:
                t.append(e)
            if t.root(size) != root:
                return False, "entries do not match the checkpoint root"
        for e in entries:
            self._ingest(e)
        return True, ""

    def _ingest(self, entry: bytes) -> None:
        idx = len(self.entries)
        self.entries.append(entry)
        self.tree.append(entry)
        m = parse_manifest_entry(entry)
        if m is not None:
            enc = m.encode()
            if self.vendor is not None and not self.vendor[0].verify(self.vendor[1], enc, entry[len(enc):]):
                return  # not signed by the vendor: no leaf
            if m.seq < 1 << SEQ_BITS:
                self.manifests.append((idx, manifest_leaf(m), m.encode()))
            return
        if entry.startswith(REVOKE_HEADER):
            kb = entry[len(REVOKE_HEADER):]
            if kb and len(kb) <= 32:
                self.revocations.append((idx, 8 * len(kb), int.from_bytes(kb, "big")))
            return
        pp = parse_policy_entry(entry)
        if pp is not None:
            if self.policy_authority is not None:
                p, sig = pp
                name, scheme, pk = self.policy_authority
                last = self.policies[-1][1].epoch if self.policies else -1
                if p.authority == name and p.epoch > last and not p.problem() and scheme.verify(pk, p.body(), sig):
                    self.policies.append((idx, p))
            return
        parsed = parse_enrolment_entry(entry)
        if parsed is not None and self.fleet is not None:
            e, sig = parsed
            name, scheme, pk = self.fleet
            last = self.enrolments[-1][1].epoch if self.enrolments else -1
            if e.fleet == name and e.epoch > last and scheme.verify(pk, e.body(), sig):
                self.enrolments.append((idx, e))

    # -- roots at a size ----------------------------------------------------------------------------------
    def manifest_leaves(self, size: int) -> list[int]:
        return [leaf for i, leaf, _ in self.manifests if i < size]

    def manifest_tree(self, size: int, log_depth: int) -> PoseidonMerkleTree:
        return PoseidonMerkleTree(self.manifest_leaves(size), log_depth)

    def revoked_manifests(self, size: int) -> dict[int, bytes]:
        """Poseidon leaf -> manifest encoding, for every manifest in the first ``size`` entries whose image
        is revoked (keyed by tlog.image_revocation_id of its digest)."""
        keys = {(d, k) for i, d, k in self.revocations if i < size}
        depths = {d for d, _ in keys}
        out: dict[int, bytes] = {}
        for i, leaf, enc in self.manifests:
            if i < size and leaf not in out and any((d, key_of(image_revocation_id(enc[-32:]), d)) in keys for d in depths):
                out[leaf] = enc
        return out

    def revoked_leaves(self, size: int) -> list[int]:
        return list(self.revoked_manifests(size))

    def revocation_smt(self, size: int) -> PoseidonSMT:
        return PoseidonSMT({leaf: REVOKED_VALUE for leaf in self.revoked_leaves(size)})

    def enrolment(self, size: int) -> Enrolment | None:
        valid = [e for i, e in self.enrolments if i < size]
        return valid[-1] if valid else None

    def policy(self, size: int) -> Policy | None:
        valid = [p for i, p in self.policies if i < size]
        return valid[-1] if valid else None

    def roots(self, cp: Checkpoint, log_depth: int) -> ZkRoots:
        if cp.size > self.size or self.tree.root(cp.size) != cp.root:
            raise ValueError("the auditor does not hold the entries of this checkpoint")
        leaves = self.manifest_leaves(cp.size)
        smt = self.revocation_smt(cp.size)
        e = self.enrolment(cp.size)
        p = self.policy(cp.size)
        return ZkRoots(cp.origin, cp.size, cp.root, cp.epoch, log_depth, len(leaves),
                       PoseidonMerkleTree(leaves, log_depth).root, len(smt.items), smt.root,
                       e.info() if e is not None else None, p.info() if p is not None else None)


def zk_roots(cp: Checkpoint, entries: list[bytes], log_depth: int, fleet: Fleet | None = None,
             policy: Authority | None = None, vendor: tuple | None = None) -> ZkRoots:
    """The Poseidon roots of checkpoint ``cp``, recomputed from scratch from its entries (which must
    hash to cp.root). Deterministic: every honest auditor and witness gets the same statement."""
    a = ZkAuditor(fleet, policy, vendor)
    ok, why = a.extend(list(entries[:cp.size]), cp.size, cp.root)
    if not ok:
        raise ValueError(why)
    return a.roots(cp, log_depth)
