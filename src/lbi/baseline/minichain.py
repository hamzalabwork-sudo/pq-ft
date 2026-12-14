"""Baseline B2: a minimal proof-of-authority chain (Clique-style) for firmware manifests.

* N validators seal blocks. Each header commits to the RFC 9162 Merkle root of
  the block's transactions (signed manifests), to the root of the revocation
  sparse Merkle tree after the block, and to a timestamp.
* Sealing rule (as in Clique): a validator may seal at most one block in any
  window of floor(N/2)+1 consecutive blocks.
* Devices are light clients. They store a trusted head and the validator public
  keys, accept only header chains that extend their head and obey the sealing
  rule, and install a manifest only once its block has floor(N/2) confirmations,
  i.e. sits in a run of floor(N/2)+1 blocks sealed by distinct validators.
  A coalition of at most floor(N/2) validators cannot produce such a run alone,
  so it cannot show a device a private fork (split view). A majority can.
* Re-anchoring (validator-set change, as in a Tendermint validator-set update or an
  Algorand state proof): a block sealed by the current set may commit, in its header, to
  the digest of a new validator set (e.g. ML-DSA-44 keys). The new set takes over once
  that block is confirmed, at height h + floor(N/2) + 1. A device adopts the hand-over
  block as a trusted checkpoint (``LightClientDevice.adopt_handover``) and from then on
  accepts only headers sealed by the new set.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from ..app.firmware import SignedManifest
from ..merkle.sparse import SparseMerkleTree, SparseProof, key_of, verify_non_membership
from ..merkle.tree import MerkleTree, verify_inclusion
from ..pq.schemes import KeyPair, SignatureScheme

GENESIS_PARENT = b"\0" * 32
VALSET_TAG = b"lbi-poa-valset/v1\n"


def encode_valset(scheme: SignatureScheme, pks: list[bytes]) -> bytes:
    """The validator set a hand-over block announces (its header carries the SHA-256 digest)."""
    return VALSET_TAG + f"{scheme.name}\n{len(pks)}\n".encode() + b"".join(pks)


def valset_digest(scheme: SignatureScheme, pks: list[bytes]) -> bytes:
    return hashlib.sha256(encode_valset(scheme, pks)).digest()


@dataclass(frozen=True)
class Header:
    height: int
    parent: bytes
    time: int
    tx_root: bytes
    tx_count: int
    revocation_root: bytes
    signer: int
    next_validators: bytes = b""  # hand-over block only: digest of the announced validator set

    def body(self) -> bytes:
        return (b"lbi-poa-header/v1\n" + f"{self.height}\n{self.time}\n{self.tx_count}\n{self.signer}\n".encode()
                + self.parent + self.tx_root + self.revocation_root + self.next_validators)


@dataclass(frozen=True)
class SignedHeader:
    header: Header
    sig: bytes

    @property
    def hash(self) -> bytes:
        return hashlib.sha256(self.header.body() + self.sig).digest()

    def wire_size(self) -> int:
        return len(self.header.body()) + len(self.sig)


@dataclass
class Block:
    header: SignedHeader
    txs: list[bytes]
    revoked: list[bytes] = field(default_factory=list)  # identifiers revoked in this block


class PoAChain:
    """One validator's (or the honest network's) view of the chain."""

    def __init__(self, scheme: SignatureScheme, keys: list[KeyPair], smt_depth: int = 256):
        # validator sets: (first height it seals, scheme, keys, height of the block announcing it)
        self.sets: list[tuple[int, SignatureScheme, list[KeyPair], int]] = [(0, scheme, keys, -1)]
        self.blocks: list[Block] = []
        self.revocations = SparseMerkleTree(smt_depth)
        self.mempool: list[bytes] = []
        self.pending_revocations: list[bytes] = []

    def set_at(self, height: int) -> tuple[int, SignatureScheme, list[KeyPair], int]:
        return [s for s in self.sets if s[0] <= height][-1]

    # the validator set that seals the next block
    scheme = property(lambda self: self.set_at(len(self.blocks))[1])
    keys = property(lambda self: self.set_at(len(self.blocks))[2])
    n = property(lambda self: len(self.keys))
    window = property(lambda self: self.n // 2 + 1)

    @property
    def head(self) -> SignedHeader | None:
        return self.blocks[-1].header if self.blocks else None

    def recent_signers(self) -> list[int]:
        # the sealing rule counts only blocks sealed by the current set
        lo = max(self.set_at(len(self.blocks))[0], len(self.blocks) - (self.window - 1))
        return [b.header.header.signer for b in self.blocks[lo:]] if self.window > 1 else []

    def can_seal(self, signer: int) -> bool:
        return signer not in self.recent_signers()

    def submit(self, signed: SignedManifest) -> None:
        self.mempool.append(signed.entry())

    def revoke(self, identifier: bytes) -> None:
        """Revoke a manifest (identifier = its encoding, as in the log designs)."""
        self.pending_revocations.append(identifier)

    def seal(self, signer: int, time: int, *, include: list[bytes] | None = None,
             keys: list[KeyPair] | None = None, scheme: SignatureScheme | None = None,
             announce: tuple[SignatureScheme, list[KeyPair]] | None = None) -> Block:
        """Seal the next block. ``include`` overrides the mempool (e.g. a censoring or
        forking validator); ``keys`` (and ``scheme``) let an adversary sign with forged/stolen
        keys. ``announce`` makes this a hand-over block: it carries the encoded new validator
        set, its header commits to the set's digest, and the set seals from height + window on."""
        if not self.can_seal(signer):
            raise ValueError(f"validator {signer} sealed within the last {self.window - 1} blocks")
        txs = list(self.mempool) if include is None else list(include)
        if include is None:
            self.mempool.clear()
        digest = b""
        if announce is not None:
            if self.sets[-1][0] > len(self.blocks):
                raise ValueError("a validator-set change is already pending")
            txs.append(encode_valset(announce[0], [k.pk for k in announce[1]]))
            digest = valset_digest(announce[0], [k.pk for k in announce[1]])
        revoked = list(self.pending_revocations)
        for e in revoked:
            self.revocations.set(key_of(e, self.revocations.depth), b"revoked")
        self.pending_revocations.clear()
        tree = MerkleTree()
        for t in txs:
            tree.append(t)
        h = Header(len(self.blocks), self.head.hash if self.head else GENESIS_PARENT, time,
                   tree.root(), len(txs), self.revocations.root, signer, digest)
        key = (keys or self.keys)[signer]
        block = Block(SignedHeader(h, (scheme or self.scheme).sign(key.sk, h.body())), txs, revoked)
        if announce is not None:
            self.sets.append((h.height + self.window, announce[0], announce[1], h.height))
        self.blocks.append(block)
        return block

    def fork(self, at: int | None = None) -> "PoAChain":
        """A copy sharing history up to block ``at`` (default: the head), for split-view and
        forged-history attacks."""
        c = PoAChain(self.sets[0][1], self.sets[0][2], self.revocations.depth)
        if at is None:
            c.blocks, c.sets = list(self.blocks), list(self.sets)
            c.revocations = SparseMerkleTree(self.revocations.depth)
            c.revocations.nodes, c.revocations.values = dict(self.revocations.nodes), dict(self.revocations.values)
            c.mempool = list(self.mempool)
        else:
            c.blocks = list(self.blocks[:at + 1])
            c.sets = [s for s in self.sets if s[3] <= at]
            c.revocations = self.revocation_tree_at(at)
        return c

    def locate(self, entry: bytes) -> tuple[int, int, list[bytes]]:
        """(height, index, inclusion proof) of a transaction."""
        for b in self.blocks:
            if entry in b.txs:
                tree = MerkleTree()
                for t in b.txs:
                    tree.append(t)
                i = b.txs.index(entry)
                return b.header.header.height, i, tree.inclusion_proof(i, len(b.txs))
        raise KeyError("entry not on chain")

    def revocation_proof(self, identifier: bytes, confirmed_depth: int = 0) -> SparseProof:
        """Non-revocation proof against the revocation tree as of the block ``confirmed_depth``
        below the head (the device verifies against that block's root)."""
        smt = self.revocations
        if confirmed_depth:
            smt = self.revocation_tree_at(len(self.blocks) - 1 - confirmed_depth)
        return smt.prove(key_of(identifier, smt.depth))

    def revocation_tree_at(self, height: int) -> SparseMerkleTree:
        smt = SparseMerkleTree(self.revocations.depth)
        for b in self.blocks[:height + 1]:
            for e in b.revoked:
                smt.set(key_of(e, smt.depth), b"revoked")
        return smt


@dataclass
class ChainUpdate:
    signed: SignedManifest
    headers: list[SignedHeader]  # new headers extending the device's trusted head
    height: int
    index: int
    tx_count: int
    inclusion: list[bytes]
    nonrevocation: SparseProof


@dataclass
class LightClientDevice:
    scheme: SignatureScheme
    validator_pks: list[bytes]
    vendor_scheme: SignatureScheme
    vendor_pk: bytes
    device_class: str
    headers: list[SignedHeader] = field(default_factory=list)
    installed_seq: int = 0
    max_age: int | None = None
    smt_depth: int = 256
    # re-anchoring: adopted validator sets (first height, scheme, pks) and the pinned hand-over block
    sets: list[tuple[int, SignatureScheme, list[bytes]]] = field(default_factory=list)
    checkpoint: tuple[int, bytes] | None = None  # (height, hash)
    accept_legacy_seals: bool = False  # ablation: after a hand-over, still accept the old set's seals
    max_skew: int = 0  # headers dated beyond now + max_skew are refused
    # ablation: take freshness from the head's time (unconfirmed, and with no future bound), as our
    # first light client did; a minority of validators can then keep a frozen device "fresh"
    freshness_from_head: bool = False

    def _sets_at(self, height: int) -> list[tuple[int, SignatureScheme, list[bytes]]]:
        """The validator set that seals ``height`` (first), then any other set accepted there."""
        sets = [(0, self.scheme, self.validator_pks)] + [s for s in self.sets if s[0] <= height]
        return [sets[-1], sets[-2]] if self.accept_legacy_seals and len(sets) > 1 else [sets[-1]]

    @property
    def window(self) -> int:
        return len(self._sets_at(len(self.headers))[0][2]) // 2 + 1

    def migrate_vendor_key(self, scheme: SignatureScheme, pk: bytes) -> None:
        """As FirmwareDevice.migrate_vendor_key: accept only manifests signed with the new key."""
        self.vendor_scheme, self.vendor_pk = scheme, pk

    def _check(self, chain: list[SignedHeader], sh: SignedHeader, now: int | None = None) -> str | None:
        """Why ``sh`` cannot extend ``chain`` (None if it can)."""
        h = sh.header
        if now is not None and not self.freshness_from_head and h.time > now + self.max_skew:
            return "header dated in the future"
        if chain and (h.parent != chain[-1].hash or h.height != chain[-1].header.height + 1):
            return "header does not extend the trusted chain"
        if not chain and (h.parent != GENESIS_PARENT or h.height != 0):
            return "bad genesis"
        if chain and h.time < chain[-1].header.time:
            return "time went backwards"
        sets = self._sets_at(h.height)
        start, scheme, pks = sets[0]
        window = len(pks) // 2 + 1
        if not 0 <= h.signer < len(pks):
            return "unknown signer"
        recent = [x.header.signer for x in chain[max(start, len(chain) - (window - 1)):]] if window > 1 else []
        if h.signer in recent:
            return "signer sealed too recently (sealing rule)"
        if not any(h.signer < len(p) and s.verify(p[h.signer], h.body(), sh.sig) for _, s, p in sets):
            return "bad validator signature" + (f" (only the {scheme.name} set seals from height {start})"
                                                if start else "")
        return None

    def adopt_handover(self, height: int, scheme: SignatureScheme, pks: list[bytes]) -> tuple[bool, str]:
        """Re-anchoring, before Q-day: adopt the validator-set change announced by the synced block
        at ``height`` as a trusted checkpoint. The announcement is authenticated by the current
        set: that block is sealed by it, its header commits to the digest of ``pks``, and it has
        window - 1 confirmations. The new set seals from height + window on."""
        if height >= len(self.headers):
            return False, "hand-over block unknown"
        sh = self.headers[height]
        if not sh.header.next_validators or sh.header.next_validators != valset_digest(scheme, pks):
            return False, "validator set does not match the hand-over header"
        window = len(self._sets_at(height)[0][2]) // 2 + 1
        if len(self.headers) - 1 - height < window - 1:
            return False, f"hand-over block has fewer than {window - 1} confirmations"
        old, start = self.sets, height + window
        self.sets = old + [(start, scheme, list(pks))]
        chain = self.headers[:start]
        for x in self.headers[start:]:  # headers already synced past the take-over height
            why = self._check(chain, x)
            if why:
                self.sets = old
                return False, why
            chain.append(x)
        self.checkpoint = (height, sh.hash)
        return True, "re-anchored"

    def sync(self, new: list[SignedHeader], now: int | None = None) -> tuple[bool, str]:
        chain = list(self.headers)
        if new and chain and new[0].header.parent != chain[-1].hash:
            # Fork choice: a longer branch may replace the unconfirmed tail (blocks with fewer than
            # window - 1 confirmations), never a confirmed block, and so never an installed one.
            for j in range(len(chain) - 2, len(chain) - 1 - self.window, -1):
                if j >= 0 and chain[j].hash == new[0].header.parent:
                    if len(new) <= len(chain) - 1 - j:
                        return False, "fork not longer than the trusted chain"
                    chain = chain[:j + 1]
                    break
        for sh in new:
            why = self._check(chain, sh, now)
            if why:
                return False, why
            chain.append(sh)
        if self.checkpoint is not None:
            cp_height, cp_hash = self.checkpoint
            if len(chain) <= cp_height or chain[cp_height].hash != cp_hash:
                return False, "chain does not contain the re-anchoring checkpoint"
        self.headers = chain
        return True, "synced"

    def install(self, upd: ChainUpdate, now: int | None = None) -> tuple[bool, str]:
        ok, why = self.sync(upd.headers, now)
        if not ok:
            return False, "headers rejected: " + why
        head = self.headers[-1].header
        # freshness from the newest *confirmed* block (window - 1 deep): fewer validators than a
        # confirmation window cannot make a frozen view look fresh, and future-dated headers are refused
        fresh_from = head if self.freshness_from_head else self.headers[max(0, head.height - (self.window - 1))].header
        if now is not None and self.max_age is not None and now - fresh_from.time > self.max_age:
            return False, "stale view: no recent confirmed block (possible censorship)"
        m = upd.signed.manifest
        if m.device_class != self.device_class:
            return False, "wrong device class"
        if not self.vendor_scheme.verify(self.vendor_pk, m.encode(), upd.signed.sig):
            return False, "bad vendor signature"
        if m.seq <= self.installed_seq:
            return False, "rollback: sequence number not higher than installed"
        if upd.height >= len(self.headers):
            return False, "block unknown"
        if head.height - upd.height < self.window - 1:
            return False, f"fewer than {self.window - 1} confirmations"
        blk = self.headers[upd.height].header
        if upd.tx_count != blk.tx_count or not verify_inclusion(upd.signed.entry(), upd.index, blk.tx_count,
                                                                upd.inclusion, blk.tx_root):
            return False, "manifest not in the block"
        # revocation state from the newest *confirmed* block (window - 1 blocks deep), not
        # the head: a minority of validators cannot rewrite it with a few unconfirmed blocks
        confirmed = self.headers[head.height - (self.window - 1)].header
        if not verify_non_membership(key_of(upd.signed.revocation_id(), self.smt_depth), upd.nonrevocation,
                                     confirmed.revocation_root, self.smt_depth):
            return False, "revoked (or no valid non-revocation proof)"
        self.installed_seq = m.seq
        return True, "installed"


def update_for(chain: PoAChain, device: LightClientDevice, signed: SignedManifest) -> ChainUpdate:
    """Build the update package a gateway following ``chain`` would send ``device``."""
    height, index, proof = chain.locate(signed.entry())
    # send headers from the last block the device shares with this chain (the fork point, if the
    # device was shown an unconfirmed branch), so the device's fork choice can switch to it
    known = 0
    while (known < min(len(device.headers), len(chain.blocks))
           and device.headers[known].hash == chain.blocks[known].header.hash):
        known += 1
    return ChainUpdate(signed, [b.header for b in chain.blocks[known:]], height, index,
                       chain.blocks[height].header.header.tx_count, proof,
                       chain.revocation_proof(signed.revocation_id(), confirmed_depth=device.window - 1))
