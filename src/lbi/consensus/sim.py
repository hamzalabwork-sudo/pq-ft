"""Deterministic discrete-event simulator for agreement among gateways (RQ4).

Model
-----
* Time advances only through a seeded event queue, so a run is reproducible
  from (protocol, scheme, n, network parameters, seed).
* Every node has one network interface. Messages leave it one after another
  (serialisation time = bytes * 8 / bandwidth), then take a one-way delay with
  uniform jitter. A broadcast is n-1 unicasts, as on the public Internet.
* Every node has one CPU. Signing and verification are queued on it and take
  the time given by a :class:`CryptoTiming` (measured on the host; see
  ``cputime.py``). By default every operation costs the *median* measured time
  (``draw="median"``). With ``CryptoTiming.empirical()`` (``draw="empirical"``)
  every sign and verify event instead draws its time from the measured samples
  (resampling with replacement), using a CPU stream of the run's seeded RNG that
  is separate from the network-jitter stream, so a run stays reproducible from
  its seed and the jitter sequence is the same in both modes.
* Signatures are real: every message is signed and verified with the scheme
  under test, so safety outcomes in the attack runs are not assumed but observed.
  (For ``ModelledScheme`` stand-ins the signature is an oracle with the right size.)
* The value agreed on is always a log checkpoint carrying the log operator's
  signature sigma_L, as in the paper's design: a log-indexed LMS signature
  (``lms-m24_h10-w8``, one-time index = checkpoint epoch) made by our pure-Python
  LMS. Every protocol pays the same for it: the leader/log signs it at t = 0
  (operator signing time), it travels in the proposal, and every honest receiver
  verifies it once (operator verification time) before acting on the proposal.
  An equivocating leader holds two operator-signed checkpoints for the same epoch
  (the operator reused its one-time key, which is what witnesses detect).

Simplifications (stated in the paper): one decision per run, normal-case
operation only (no leader election or view change: they affect liveness, not
the per-decision cost), no message loss, TLS framing overhead not counted.
"""

from __future__ import annotations

import dataclasses
import heapq
import math
import random
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable

from ..log.checkpoint import LOG_SIG_HEADER
from ..pq.lms import lms_sig_index
from ..pq.schemes import KeyPair, SignatureScheme, get_scheme

HEADER_BYTES = 1 + 2 + 8 + 8 + 32  # type, sender, view, sequence, digest
SIGNER_ID_BYTES = 2  # signer index inside a quorum certificate
OPERATOR_SCHEME = "lms-m24_h10-w8"  # the log operator's log-indexed LMS key (contribution C2)
EPOCH = 1  # epoch of the checkpoint agreed on = LMS one-time-key index


@lru_cache(maxsize=None)
def operator_key() -> KeyPair:
    """One LMS operator key per process (key generation takes seconds in pure Python)."""
    return get_scheme(OPERATOR_SCHEME).keygen(b"lbi-consensus/log-operator")


@lru_cache(maxsize=None)
def operator_signature(value: bytes, epoch: int = EPOCH) -> bytes:
    """sigma_L: log-indexed LMS signature on the checkpoint, at one-time index = epoch.

    Deterministic for (epoch, value), hence cached. ``unsafe=True`` lets the
    simulated (Byzantine) operator sign two conflicting checkpoints for one epoch.
    """
    return operator_key().sk.sign_at(epoch, LOG_SIG_HEADER + value, unsafe=True)


@lru_cache(maxsize=None)
def operator_verify(value: bytes, sig: bytes, epoch: int = EPOCH) -> bool:
    """Real LMS verification (memoised: the same (value, sig) recurs across runs)."""
    return (lms_sig_index(sig) == epoch
            and get_scheme(OPERATOR_SCHEME).verify(operator_key().pk, LOG_SIG_HEADER + value, sig))


class Sim:
    """Minimal event loop: callbacks ordered by (time, insertion order)."""

    def __init__(self) -> None:
        self.now = 0.0
        self._q: list[tuple[float, int, Callable[..., None], tuple[Any, ...]]] = []
        self._n = 0

    def at(self, t: float, fn: Callable[..., None], *args: Any) -> None:
        heapq.heappush(self._q, (t, self._n, fn, args))
        self._n += 1

    def run(self, until: float = float("inf")) -> None:
        while self._q and self._q[0][0] <= until:
            t, _, fn, args = heapq.heappop(self._q)
            self.now = t
            fn(*args)


@dataclass(frozen=True)
class NetParams:
    delay_s: float = 0.025  # one-way propagation delay between gateway sites
    jitter_s: float = 0.005  # uniform +/- jitter on the delay
    bandwidth_bps: float = 10e6  # per-node uplink


CPU_DRAWS = ("median", "empirical")


@dataclass(frozen=True)
class CryptoTiming:
    sign_s: float  # the value used by the simulator (median of the samples when measured)
    verify_s: float
    source: str = "measured"
    # distribution summary of the measurement (ms): {"sign": {...}, "verify": {...}, "reps": int}
    spread: dict = field(default_factory=dict, compare=False, hash=False, repr=False)
    # the measured times themselves (seconds), for draw="empirical"; empty if only the median is known
    sign_samples_s: tuple[float, ...] = field(default=(), compare=False, hash=False, repr=False)
    verify_samples_s: tuple[float, ...] = field(default=(), compare=False, hash=False, repr=False)
    # "per-call": one sample per operation; "run-level": one average per benchmark run
    # (openssl speed, liboqs speed_sig), which understates the per-call spread
    samples_kind: str = field(default="", compare=False, hash=False)
    draw: str = "median"  # how the simulator charges an operation: "median" or "empirical"

    def __post_init__(self) -> None:
        if self.draw not in CPU_DRAWS:
            raise ValueError(f"draw must be one of {CPU_DRAWS}, not {self.draw!r}")
        if self.draw == "empirical" and not (self.sign_samples_s and self.verify_samples_s):
            raise ValueError("draw='empirical' needs measured sign and verify samples")

    def empirical(self) -> "CryptoTiming":
        """The same measurement, charged by resampling the measured times."""
        return dataclasses.replace(self, draw="empirical")

    def median(self) -> "CryptoTiming":
        return dataclasses.replace(self, draw="median")


@dataclass
class Msg:
    kind: str
    sender: int
    view: int
    seq: int
    digest: bytes
    payload: bytes = b""  # carried value (e.g. checkpoint body), counted in size
    extra_bytes: int = 0  # carried data not modelled byte-for-byte (e.g. consistency proof)
    sig: bytes = b""
    op_sig: bytes = b""  # the log operator's LMS signature on the carried checkpoint
    cert: tuple[tuple[int, bytes], ...] = ()  # (signer, signature) pairs
    cert_kind: str = ""  # vote kind the certificate's signatures are over

    @property
    def size(self) -> int:
        return (HEADER_BYTES + len(self.payload) + self.extra_bytes + len(self.sig) + len(self.op_sig)
                + sum(SIGNER_ID_BYTES + len(s) for _, s in self.cert))


def vote_bytes(kind: str, view: int, seq: int, digest: bytes) -> bytes:
    """The bytes a node signs for a protocol message / vote."""
    return f"lbi-consensus/v1|{kind}|{view}|{seq}|".encode() + digest


def cert_size(cert: tuple[tuple[int, bytes], ...]) -> int:
    return sum(SIGNER_ID_BYTES + len(s) for _, s in cert)


@dataclass
class Stats:
    messages: int = 0
    bytes: int = 0
    signs: int = 0  # with the scheme under test
    verifies: int = 0
    op_signs: int = 0  # operator (LMS) signatures made / verified
    op_verifies: int = 0
    by_kind: dict[str, int] = field(default_factory=dict)


class Network:
    def __init__(self, n: int, scheme: SignatureScheme, timing: CryptoTiming,
                 params: NetParams = NetParams(), seed: int = 0) -> None:
        self.sim = Sim()
        self.n = n
        self.scheme = scheme
        self.timing = timing
        self.params = params
        self.rng = random.Random(seed)  # network jitter
        # CPU times in draw="empirical" mode: a separate stream derived from the same seed, so
        # that median mode draws nothing from it and the jitter sequence is the same in both modes
        self.cpu_rng = random.Random(f"lbi-consensus/cpu-time/{seed}")
        self.keys: list[KeyPair] = [scheme.keygen(f"node-{seed}-{i}".encode()) for i in range(n)]
        self._nic_free = [0.0] * n
        self._cpu_free = [0.0] * n
        self.stats = Stats()

    # -- resources -------------------------------------------------------------
    def cpu(self, node: int, seconds: float, then: Callable[..., None], *args: Any) -> None:
        """Run ``then(*args)`` after ``seconds`` of work queued on ``node``'s CPU."""
        start = max(self.sim.now, self._cpu_free[node])
        self._cpu_free[node] = start + seconds
        self.sim.at(start + seconds, then, *args)

    def send(self, src: int, dst: int, msg: Msg, on_recv: Callable[[int, Msg], None]) -> None:
        size = msg.size
        start = max(self.sim.now, self._nic_free[src])
        end = start + size * 8 / self.params.bandwidth_bps
        self._nic_free[src] = end
        p = self.params
        arrival = end + max(0.0, p.delay_s + self.rng.uniform(-p.jitter_s, p.jitter_s))
        self.stats.messages += 1
        self.stats.bytes += size
        self.stats.by_kind[msg.kind] = self.stats.by_kind.get(msg.kind, 0) + 1
        self.sim.at(arrival, on_recv, dst, msg)

    def broadcast(self, src: int, dsts: list[int], msg: Msg, on_recv: Callable[[int, Msg], None]) -> None:
        for d in dsts:
            if d != src:
                self.send(src, d, msg, on_recv)

    # -- CPU time of one operation (charged by the caller via cpu()) ------------
    def sign_time(self, timing: CryptoTiming) -> float:
        """CPU time of one signature: the median, or a draw from the measured samples."""
        if timing.draw == "median":
            return timing.sign_s
        return self.cpu_rng.choice(timing.sign_samples_s)

    def verify_time(self, timing: CryptoTiming, count: int = 1) -> float:
        """CPU time of ``count`` verifications (independent draws in empirical mode)."""
        if timing.draw == "median":
            return count * timing.verify_s
        return math.fsum(self.cpu_rng.choice(timing.verify_samples_s) for _ in range(count))

    # -- crypto (real operations; time charged by the caller via cpu()) ---------
    def sign(self, node: int, data: bytes) -> bytes:
        self.stats.signs += 1
        return self.scheme.sign(self.keys[node].sk, data)

    def verify(self, node: int, data: bytes, sig: bytes) -> bool:
        self.stats.verifies += 1
        return self.scheme.verify(self.keys[node].pk, data, sig)

    def op_sign(self, value: bytes) -> bytes:
        self.stats.op_signs += 1
        return operator_signature(value)

    def op_verify(self, value: bytes, sig: bytes) -> bool:
        self.stats.op_verifies += 1
        return operator_verify(value, sig)

    def verify_cert(self, cert: tuple[tuple[int, bytes], ...], kind: str, view: int, seq: int,
                    digest: bytes, quorum: int) -> bool:
        signers = {i for i, _ in cert}
        if len(signers) < quorum or len(signers) != len(cert):
            return False
        data = vote_bytes(kind, view, seq, digest)
        return all(self.verify(i, data, s) for i, s in cert)


@dataclass
class Outcome:
    protocol: str
    scheme: str
    n: int
    f: int  # faults the configuration is designed to tolerate
    byzantine: tuple[int, ...]
    decided: dict[int, tuple[bytes, float]]  # honest node -> (value digest, time)
    certified: dict[bytes, float]  # value digest -> time a transferable certificate first existed
    cert_bytes: int  # size of that certificate (0 if the protocol produces none)
    stats: Stats
    quorum: int

    @property
    def safe(self) -> bool:
        """No two honest nodes decided, and no two values were certified, differently."""
        values = {v for v, _ in self.decided.values()} | set(self.certified)
        return len(values) <= 1

    @property
    def decision_latency(self) -> float | None:
        """Time at which the first decision (or certificate) existed."""
        times = [t for _, t in self.decided.values()] + list(self.certified.values())
        return min(times) if times else None

    @property
    def all_decided_latency(self) -> float | None:
        if not self.decided:
            return None
        return max(t for _, t in self.decided.values())
