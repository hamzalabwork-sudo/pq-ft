"""Challenge-response freshness for devices without a clock (rule W11).

A device without a real-time clock cannot date cosignatures, so the time-based rule of
Algorithm 3 (tau_d = oldest of the k cosignature times, refuse installs once now - tau_d >
Delta_max) gives it nothing. Instead, for each update check it sends a fresh, unpredictable
nonce N (piggybacked on an uplink). A witness answers with a *freshness cosignature*: a
signature over (C_w, N), where C_w is the latest checkpoint the witness has cosigned. The device
accepts its view as fresh for this check iff it obtains k valid freshness cosignatures over its
trusted checkpoint C_d (or over a newer checkpoint that it adopts first, by Algorithm 3) and N,
from distinct witnesses of its policy.

Rule W11 (witness). A witness signs M_F(C, N) = "freshness/v1" || N || enc(C) only for C = C_w,
the latest checkpoint it cosigned, at the time it receives N, and only with a stateless key: its
own key if stateless, else a separate stateless freshness key (``Witness.fresh_key``). A stateful
(LMS) witness key cannot sign per nonce: every signature consumes a one-time key, and in the
log-indexed design index e is reserved for epoch e. Deployments with LMS witnesses therefore
provision each witness with a second, stateless key for freshness, as for the Poseidon roots
(``zk_key``, rule W10); the device stores that public key next to the witness key. A witness that
has no stateless key does not answer, and the device then needs k other witnesses that do.

Batching (``NonceBatch``). An aggregator (gateway or network server) collects the nonces of many
devices, builds an RFC 9162 Merkle tree over them and asks each witness to sign
M_FB(C, root, B) = "freshness-batch/v1" || B || root || enc(C) once for the whole batch. Each
device receives the k batch signatures and an inclusion proof of its nonce; it recomputes the
root from its nonce and the proof, so the root is not sent. Witness work drops from one
signature per device to one per batch, and the k signatures are the same for every device of
the batch, so a gateway can multicast them once and unicast only the inclusion proofs.

What the device learns (Lemma, clockless freshness). Let f < 2k - n and let the device accept C
for nonce N. (i) At least k - f >= 1 honest witnesses signed (C, N) after N was drawn (N is
unpredictable, so no message containing it, or a Merkle root over it, was signed before), and C
was then the latest checkpoint each of them had cosigned. (ii) No checkpoint newer than C had k
cosignatures when N was drawn: its >= k - f honest cosigners and the >= k - f honest responders
would share an honest witness (2(k - f) > n - f), which would have cosigned the newer checkpoint
before N and still answered with the older C after N, contradicting W3 (a witness's latest
checkpoint never goes back). So a freeze (A7) fails: an adversary that withholds a newer quorum
checkpoint cannot make the device's older view pass the check. The device needs no clock. What it
does not learn: how long ago N was drawn. The response can be delayed, so the guarantee is
relative to the moment the device issued N; the device bounds that by retiring N at its next
challenge (e.g. at the next uplink). Nonces must be unpredictable: with a plain counter, an
adversary could obtain responses for future counter values while the old checkpoint is still the
latest and replay them after a newer one appears (tested in tests/test_freshness_nonce.py). Here N
is a PRF of a device secret and a monotonic counter in rollback-protected storage, so it never
repeats and cannot be predicted; a hardware random number generator would do as well.

Responses are single use: after a successful check, or a new challenge, the nonce is retired, and
responses over any other nonce do not verify.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field

from lbi.crypto.hashing import leaf_hash, tagged_hash
from lbi.merkle.tree import MerkleTree, root_from_inclusion
from lbi.pq.schemes import SignatureScheme

from .checkpoint import Checkpoint, SignedCheckpoint
from .verifier import DeviceVerifier

FRESH_HEADER = b"lbi-freshness/v1\n"
FRESH_BATCH_HEADER = b"lbi-freshness-batch/v1\n"
NONCE_LEN = 16  # 128-bit nonces
COUNTER_LEN = 8
INDEX_LEN = 4  # leaf index and batch size on the wire (4 B each)


def freshness_message(cp: Checkpoint, nonce: bytes) -> bytes:
    """M_F(C, N): domain-separated from checkpoints, cosignatures and ZkRoots statements."""
    return FRESH_HEADER + f"nonce {nonce.hex()}\n".encode() + cp.body()


def freshness_batch_message(cp: Checkpoint, root: bytes, size: int) -> bytes:
    """M_FB(C, root, B): one signature for a Merkle tree of B nonces."""
    return FRESH_BATCH_HEADER + f"nonces {size} {base64.b64encode(root).decode()}\n".encode() + cp.body()


@dataclass(frozen=True)
class FreshnessCosignature:
    witness: str
    checkpoint: Checkpoint  # C_w; not sent to a device whose trusted checkpoint it is
    sig: bytes


@dataclass(frozen=True)
class BatchProof:
    """A device's part of a batched response: its leaf index, the batch size and the inclusion
    proof of its nonce. The root is recomputed by the device."""
    index: int
    size: int
    proof: tuple[bytes, ...]

    def wire_size(self) -> int:
        return 2 * INDEX_LEN + 32 * len(self.proof)


class NonceBatch:
    """Aggregator side: an RFC 9162 Merkle tree over the nonces of one batch."""

    def __init__(self, nonces: list[bytes]) -> None:
        if not nonces:
            raise ValueError("empty batch")
        self.nonces = list(nonces)
        self.tree = MerkleTree()
        for n in self.nonces:
            self.tree.append(n)
        self.size = len(self.nonces)
        self.root = self.tree.root()

    def proof(self, i: int) -> BatchProof:
        return BatchProof(i, self.size, tuple(self.tree.inclusion_proof(i, self.size)))


# --- witness side (rule W11) ----------------------------------------------------------------
def _stateless_key(w) -> tuple[SignatureScheme, object] | None:
    scheme, key = w.fresh_key or (w.scheme, w.key)
    return None if scheme.stateful else (scheme, key)


def _latest_cosigned(w) -> Checkpoint | None:
    if w.last is None or w.last.checkpoint.epoch not in w._cosigned:
        return None  # e.g. a witness that joined (W9) but has not cosigned yet
    return w.last.checkpoint


def answer_nonce(w, nonce: bytes) -> tuple[FreshnessCosignature | None, str]:
    """W11: sign (C_w, N) for the latest checkpoint C_w that witness ``w`` cosigned."""
    if not NONCE_LEN <= len(nonce) <= 64:
        return None, "malformed nonce"
    cp = _latest_cosigned(w)
    if cp is None:
        return None, "no cosigned checkpoint"
    sk = _stateless_key(w)
    if sk is None:
        return None, "no stateless key for freshness"
    scheme, key = sk
    return FreshnessCosignature(w.name, cp, scheme.sign(key.sk, freshness_message(cp, nonce))), "ok"


def answer_batch(w, root: bytes, size: int) -> tuple[FreshnessCosignature | None, str]:
    """W11, batched: sign (C_w, root, B). The witness need not see the nonces."""
    if len(root) != 32 or size < 1:
        return None, "malformed batch"
    cp = _latest_cosigned(w)
    if cp is None:
        return None, "no cosigned checkpoint"
    sk = _stateless_key(w)
    if sk is None:
        return None, "no stateless key for freshness"
    scheme, key = sk
    return FreshnessCosignature(w.name, cp, scheme.sign(key.sk, freshness_batch_message(cp, root, size))), "ok"


# --- device side ----------------------------------------------------------------------------
@dataclass
class ClocklessFreshness:
    """Freshness state of a device without a clock, next to its DeviceVerifier.

    ``secret`` keys the nonce PRF; ``counter`` lives in rollback-protected storage. ``fresh_keys``
    maps a witness name to its stateless freshness key (scheme, pk), for witnesses whose cosigning
    key is stateful; other witnesses' freshness signatures are checked with their policy key."""
    verifier: DeviceVerifier
    secret: bytes
    fresh_keys: dict[str, tuple[SignatureScheme, bytes]] = field(default_factory=dict)
    counter: int = 0
    outstanding: bytes | None = None
    fresh: bool = False  # the current check succeeded (valid until the next challenge)
    stats: dict[str, int] = field(default_factory=lambda: {"sig_verifies": 0, "checks": 0, "fresh": 0})

    def challenge(self, nonce: bytes | None = None) -> bytes:
        """Start an update check: draw a new nonce and retire the previous one. ``nonce`` lets a
        caller supply one from a hardware RNG (or, in tests, a predictable one)."""
        self.counter += 1
        if nonce is None:
            nonce = tagged_hash("lbi-fresh-nonce", self.secret,
                                self.counter.to_bytes(COUNTER_LEN, "big"))[:NONCE_LEN]
        self.outstanding, self.fresh = nonce, False
        self.stats["checks"] += 1
        return nonce

    def _key(self, name: str, epoch: int, pq_only: bool) -> tuple[SignatureScheme, bytes] | None:
        witnesses, _ = self.verifier.policy.quorum(epoch)
        if name not in witnesses:
            return None
        scheme, pk = self.fresh_keys.get(name) or witnesses[name]
        if scheme.stateful or (pq_only and not scheme.pq):
            return None
        return scheme, pk

    def accept(self, responses: list[FreshnessCosignature], *, batch: BatchProof | None = None,
               scp: SignedCheckpoint | None = None, consistency: list[bytes] | None = None) -> tuple[bool, str]:
        """Accept the view as fresh for the outstanding nonce iff k distinct witnesses of the policy
        signed (C, N), where C is the trusted checkpoint, or ``scp``, a newer checkpoint that is
        adopted first (Algorithm 3, without the time checks). With ``batch``, the signatures are over
        the Merkle root of a nonce batch, recomputed from N and the inclusion proof."""
        nonce, v = self.outstanding, self.verifier
        if nonce is None:
            return False, "no outstanding challenge (a response is single use)"
        if scp is not None and scp.checkpoint != v.trusted:
            ok, why = v.adopt(scp, consistency or [], now=None)
            if not ok:
                return False, "checkpoint rejected: " + why
        cp = v.trusted
        if cp is None:
            return False, "no trusted checkpoint"
        if batch is not None:
            if batch.index < 0:
                return False, "malformed nonce inclusion proof"
            root = root_from_inclusion(leaf_hash(nonce), batch.index, batch.size, list(batch.proof))
            if root is None:
                return False, "malformed nonce inclusion proof"
            msg = freshness_batch_message(cp, root, batch.size)
        else:
            msg = freshness_message(cp, nonce)
        cut = v.policy.pq_cutover_size
        pq_only = cut is not None and cp.size >= cut
        k = v.policy.quorum(cp.epoch)[1]
        good: set[str] = set()
        for r in responses:
            if r.witness in good or r.checkpoint != cp:
                continue  # a response over another checkpoint cannot vouch for this one
            key = self._key(r.witness, cp.epoch, pq_only)
            if key is None:
                continue
            self.stats["sig_verifies"] += 1
            if key[0].verify(key[1], msg, r.sig):
                good.add(r.witness)
                if len(good) >= k:
                    break
        if len(good) < k:
            return False, f"stale view: fewer than k={k} freshness cosignatures over the trusted checkpoint and nonce"
        self.outstanding, self.fresh = None, True
        self.stats["fresh"] += 1
        return True, "fresh"
