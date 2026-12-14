"""Agreement on one log checkpoint among gateways: four protocols, one decision each.

* ``raft``     – crash-fault tolerant, n >= 2f+1, unsigned messages over
                 authenticated channels. No transferable certificate.
* ``pbft``     – Byzantine fault tolerant, n >= 3f+1, all-to-all, signed
                 messages (the signature variant, so that 2f+1 commit messages
                 form a transferable commit certificate).
* ``pbft-mac`` – PBFT as usually deployed: pre-prepare/prepare/commit carry MAC
                 authenticators (one HMAC-SHA-256 tag per receiver) instead of
                 signatures; MACs are not transferable, so after deciding every
                 replica signs the decided value once ("certify" round) and
                 2f+1 of these signatures form the certificate devices need.
                 The certify round is all-to-all (n(n-1) messages): every
                 replica ends up holding the certificate.
* ``pbft-mac-collector`` – the same, but replicas send their certify signature
                 to one collector (the primary) only, which assembles the
                 certificate (n-1 messages).
* ``hotstuff`` – Byzantine fault tolerant, n >= 3f+1, linear: replicas vote to
                 the leader, the leader forwards quorum certificates (QCs);
                 basic (non-pipelined) HotStuff, three voting phases.
* ``cosign``   – the paper's witness layer: the log operator asks n witnesses
                 to cosign; k cosignatures with f < 2k-n make the checkpoint
                 non-equivocable. A consistent-broadcast primitive, not
                 consensus: one proposer, no liveness guarantee against it.
                 Witnesses cosign with the scheme under test.

Operator signature (all protocols alike): the value agreed on is a checkpoint
signed by the log operator with its log-indexed LMS key (``sim.OPERATOR_SCHEME``),
as in the paper's design, where the replicated state is (C, sigma_L). The leader /
primary / log signs it at t = 0 with the operator timing (``op_timing``) and sends
it in its proposal; every honest receiver verifies sigma_L once before acting on
the proposal. In cosigning, sigma_L *is* the log's signature on the request (no
second signature with the scheme under test); in Raft, PBFT and HotStuff the
leader additionally authenticates its proposal as the protocol prescribes
(nothing in Raft, a signature with the scheme under test in PBFT and HotStuff,
MACs in MAC-PBFT). The quorum certificates (``cert_bytes``) count only the
quorum's signatures in every protocol; sigma_L (``OPERATOR_SIG_BYTES``) travels
with the checkpoint in all of them.

Byzantine behaviour (attack runs): a Byzantine leader/primary/log equivocates,
sending value A to one half of the honest nodes and value B to the other half
(both checkpoints carry a valid operator signature for the same epoch: the
operator reused its one-time key, i.e. it colludes with the leader);
Byzantine replicas/witnesses vote for (sign, or in Raft acknowledge) every value
in every phase. Honest nodes follow the protocol. Safety is then *observed*
(``Outcome.safe``): it fails if two honest nodes decide differently or two
conflicting transferable certificates exist. With a single honest node and no
transferable certificate (Raft, n=4, 3 Byzantine) it cannot fail.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Callable

from ..log.checkpoint import KEY_ID_LEN, TIME_LEN, Checkpoint
from ..pq.schemes import SignatureScheme, get_scheme
from .cputime import operator_timing
from .sim import (OPERATOR_SCHEME, SIGNER_ID_BYTES, CryptoTiming, Msg, NetParams, Network, Outcome,
                  cert_size, vote_bytes)

VIEW, SEQ = 1, 1
OPERATOR_SIG_BYTES = get_scheme(OPERATOR_SCHEME).sig_size
CONSISTENCY_PROOF_BYTES = 480  # 2^20-entry log, 64 new entries (Table III)


def checkpoint_values(log_size: int = 2**20) -> tuple[bytes, bytes]:
    """Two conflicting checkpoints for the same epoch (A is the honest one)."""
    mk = lambda tag: Checkpoint("gw.example/fw-log", log_size,  # noqa: E731
                                hashlib.sha256(tag).digest(), epoch=1).body()
    return mk(b"A"), mk(b"B")


def digest(v: bytes) -> bytes:
    return hashlib.sha256(v).digest()


# Equivocation split: how many honest nodes receive value A (None: half, rounded up). Set by
# experiments.gateway_agreement --splits to sweep every uneven split.
SPLIT_A: int | None = None


def _split(nodes: list[int]) -> tuple[list[int], list[int]]:
    h = (len(nodes) + 1) // 2 if SPLIT_A is None else max(0, min(len(nodes), SPLIT_A))
    return nodes[:h], nodes[h:]


def _network(n: int, scheme: SignatureScheme, timing: CryptoTiming, params: NetParams, seed: int,
             op_timing: CryptoTiming | None) -> tuple[Network, CryptoTiming]:
    return Network(n, scheme, timing, params, seed), op_timing or operator_timing()


def _propose_signed_checkpoints(net: Network, op: CryptoTiming, leader: int,
                                groups: list[tuple[int, list[int]]], vals: tuple[bytes, bytes],
                                then: Callable[[bytes, bytes, list[int]], None]) -> None:
    """The leader/log signs each checkpoint it proposes with the operator's LMS key
    (one signature per distinct checkpoint, queued on its CPU), then ``then(value,
    sigma_L, recipients)`` sends the proposal."""
    for vi, dsts in groups:
        v = vals[vi]
        net.cpu(leader, net.sign_time(op), lambda v=v, dsts=dsts: then(v, net.op_sign(v), dsts))


def _with_op_check(net: Network, op: CryptoTiming, byz: set[int], extra: float | CryptoTiming,
                   handler: Callable[[int, Msg], None]) -> Callable[[int, Msg], None]:
    """Receiver of a proposal: an honest node spends ``extra`` (protocol-level
    authentication: a fixed time in seconds, or one verification with the given
    timing) plus one operator-signature verification, and drops the proposal
    unless sigma_L is valid for this epoch."""
    def on(dst: int, m: Msg) -> None:
        if dst in byz:
            return

        def check() -> None:
            if net.op_verify(m.payload, m.op_sig):
                handler(dst, m)
        extra_s = net.verify_time(extra) if isinstance(extra, CryptoTiming) else extra
        net.cpu(dst, extra_s + net.verify_time(op), check)
    return on


def _recipients(net: Network, leader: int, byz: set[int], equivocate: bool,
                pool: list[int]) -> list[tuple[bytes, list[int]]]:
    """(value index, recipients) pairs for the leader's proposal."""
    others = [i for i in pool if i != leader]
    if not equivocate:
        return [(0, others)]
    honest = [i for i in others if i not in byz]
    ga, gb = _split(honest)
    bz = [i for i in others if i in byz]
    return [(0, ga + bz), (1, gb + bz)]


# =============================================================================
# Raft (normal case: fixed leader, one AppendEntries round + commit notification)
# =============================================================================
def run_raft(scheme: SignatureScheme, timing: CryptoTiming, n: int, params: NetParams = NetParams(),
             seed: int = 0, byzantine: tuple[int, ...] = (), op_timing: CryptoTiming | None = None) -> Outcome:
    """Raft tolerates (n-1)//2 *crash* faults and no Byzantine one (Outcome.f = crash faults)."""
    net, op = _network(n, scheme, timing, params, seed, op_timing)
    vals = checkpoint_values()
    byz, leader, majority = set(byzantine), 0, n // 2 + 1
    equivocate = leader in byz
    stored: dict[int, bytes] = {}
    decided: dict[int, tuple[bytes, float]] = {}
    acks = {leader}
    committed = False
    followers = [i for i in range(n) if i != leader]

    def on_append(dst: int, m: Msg) -> None:
        # Byzantine followers acknowledge every value (like Byzantine voters elsewhere)
        if dst not in byz:
            stored.setdefault(dst, m.digest)
        net.send(dst, leader, Msg("append-ack", dst, VIEW, SEQ, m.digest), on_ack)

    on_append_honest = _with_op_check(net, op, byz, 0.0, on_append)  # honest: check sigma_L first

    def deliver(dst: int, m: Msg) -> None:
        (on_append if dst in byz else on_append_honest)(dst, m)

    def on_ack(dst: int, m: Msg) -> None:
        nonlocal committed
        acks.add(m.sender)
        if not committed and len(acks) >= majority:
            committed = True
            if not equivocate:
                decided[leader] = (digest(vals[0]), net.sim.now)
            net.broadcast(leader, followers, Msg("commit-index", leader, VIEW, SEQ, b"\0" * 32), on_commit)

    def on_commit(dst: int, m: Msg) -> None:
        if dst not in byz and dst in stored:
            decided.setdefault(dst, (stored[dst], net.sim.now))

    def append(v: bytes, sig_l: bytes, dsts: list[int]) -> None:
        for d in dsts:
            net.send(leader, d, Msg("append", leader, VIEW, SEQ, digest(v), payload=v, op_sig=sig_l), deliver)
    _propose_signed_checkpoints(net, op, leader, _recipients(net, leader, byz, equivocate, list(range(n))),
                                vals, append)
    net.sim.run()
    return Outcome("raft", scheme.name, n, (n - 1) // 2, tuple(sorted(byz)), decided, {}, 0,
                   net.stats, majority)


# =============================================================================
# PBFT (normal case, signed messages)
# =============================================================================
def run_pbft(scheme: SignatureScheme, timing: CryptoTiming, n: int, params: NetParams = NetParams(),
             seed: int = 0, byzantine: tuple[int, ...] = (), op_timing: CryptoTiming | None = None) -> Outcome:
    net, op = _network(n, scheme, timing, params, seed, op_timing)
    vals = checkpoint_values()
    f = (n - 1) // 3
    q = 2 * f + 1
    byz, primary = set(byzantine), 0
    everyone = list(range(n))
    pp: dict[int, bytes] = {}
    prepares: dict[int, dict[bytes, set[int]]] = defaultdict(lambda: defaultdict(set))
    commits: dict[int, dict[bytes, dict[int, bytes]]] = defaultdict(lambda: defaultdict(dict))
    sent_commit: set[int] = set()
    decided: dict[int, tuple[bytes, float]] = {}
    certified: dict[bytes, float] = {}
    cert_bytes = 0
    commit_sig_times: dict[bytes, list[float]] = defaultdict(list)  # every commit signature produced

    def recv(handler: Callable[[int, Msg], None], nverify: int = 1) -> Callable[[int, Msg], None]:
        def on(dst: int, m: Msg) -> None:
            if dst not in byz:
                net.cpu(dst, net.verify_time(timing, nverify), handler, dst, m)
        return on

    def signed_broadcast(node: int, kind: str, d: bytes, dsts: list[int], handler, payload: bytes = b"",
                         op_sig: bytes = b"") -> None:
        def go() -> None:
            sig = net.sign(node, vote_bytes(kind, VIEW, SEQ, d))
            if kind == "commit":
                commit_sig_times[d].append(net.sim.now)
            if kind == "commit" and node not in byz:
                commits[node][d][node] = sig
                check_committed(node)
            net.broadcast(node, dsts, Msg(kind, node, VIEW, SEQ, d, payload=payload, sig=sig, op_sig=op_sig),
                          handler)
        net.cpu(node, net.sign_time(timing), go)

    def on_preprepare(dst: int, m: Msg) -> None:
        if m.sender != primary or not net.verify(primary, vote_bytes("pre-prepare", VIEW, SEQ, m.digest), m.sig):
            return
        if dst in pp:
            return  # an honest backup accepts one pre-prepare per (view, seq)
        pp[dst] = m.digest
        prepares[dst][m.digest].add(dst)
        signed_broadcast(dst, "prepare", m.digest, everyone, recv(on_prepare))
        check_prepared(dst)

    def on_prepare(dst: int, m: Msg) -> None:
        if m.sender != primary and net.verify(m.sender, vote_bytes("prepare", VIEW, SEQ, m.digest), m.sig):
            prepares[dst][m.digest].add(m.sender)
            check_prepared(dst)

    def check_prepared(dst: int) -> None:
        d = pp.get(dst)
        if d is not None and dst not in sent_commit and len(prepares[dst][d]) >= 2 * f:
            sent_commit.add(dst)
            signed_broadcast(dst, "commit", d, everyone, recv(on_commit))

    def on_commit(dst: int, m: Msg) -> None:
        if net.verify(m.sender, vote_bytes("commit", VIEW, SEQ, m.digest), m.sig):
            commits[dst][m.digest][m.sender] = m.sig
            check_committed(dst)

    def check_committed(dst: int) -> None:
        nonlocal cert_bytes
        d = pp.get(dst)
        if d is None or dst not in sent_commit or dst in decided or len(commits[dst][d]) < q:
            return
        decided[dst] = (d, net.sim.now)
        if d not in certified:
            certified[d] = net.sim.now
            cert_bytes = cert_size(tuple(list(commits[dst][d].items())[:q]))

    # primary: sign the checkpoint as operator (LMS), then send a signed pre-prepare carrying (C, sigma_L)
    equivocate = primary in byz

    def preprepare(v: bytes, sig_l: bytes, dsts: list[int]) -> None:
        d = digest(v)
        if not equivocate:
            pp[primary] = d  # the primary sends no prepare; it commits after 2f backup prepares
        signed_broadcast(primary, "pre-prepare", d, dsts, _with_op_check(net, op, byz, timing,
                                                                         on_preprepare),
                         payload=v, op_sig=sig_l)
    _propose_signed_checkpoints(net, op, primary, _recipients(net, primary, byz, equivocate, everyone), vals,
                                preprepare)
    # Byzantine nodes vote for every value
    if byz:
        honest = [i for i in everyone if i not in byz]
        for b in sorted(byz):
            for v in vals:
                d = digest(v)
                if b != primary:
                    signed_broadcast(b, "prepare", d, honest, recv(on_prepare))
                signed_broadcast(b, "commit", d, honest, recv(on_commit))
    net.sim.run()
    # Commit messages are broadcast to every replica, Byzantine ones included, so any
    # value with >= q commit signatures has a transferable certificate somewhere.
    for d, ts in commit_sig_times.items():
        if len(ts) >= q and d not in certified:
            certified[d] = sorted(ts)[q - 1]
    return Outcome("pbft", scheme.name, n, f, tuple(sorted(byz)), decided, certified, cert_bytes,
                   net.stats, q)


MAC_BYTES = 32  # HMAC-SHA-256 tag
MAC_S = 2e-6  # time to compute or check one tag on a gateway-class CPU (order of magnitude)


def run_pbft_mac(scheme: SignatureScheme, timing: CryptoTiming, n: int, params: NetParams = NetParams(),
                 seed: int = 0, byzantine: tuple[int, ...] = (), op_timing: CryptoTiming | None = None,
                 collector: bool = False) -> Outcome:
    """MAC-authenticated PBFT plus one signed certify round.

    ``collector=False``: certify signatures are broadcast all-to-all (n(n-1) messages).
    ``collector=True``: they are sent to the primary only (n-1 messages), which
    assembles the transferable certificate."""
    net, op = _network(n, scheme, timing, params, seed, op_timing)
    vals = checkpoint_values()
    f = (n - 1) // 3
    q = 2 * f + 1
    byz, primary = set(byzantine), 0
    everyone = list(range(n))
    auth = MAC_BYTES * (n - 1)  # authenticator: one tag per receiver
    pp: dict[int, bytes] = {}
    prepares: dict[int, dict[bytes, set[int]]] = defaultdict(lambda: defaultdict(set))
    commits: dict[int, dict[bytes, set[int]]] = defaultdict(lambda: defaultdict(set))
    certs: dict[int, dict[bytes, dict[int, bytes]]] = defaultdict(lambda: defaultdict(dict))
    sent_commit: set[int] = set()
    decided: dict[int, tuple[bytes, float]] = {}
    certified: dict[bytes, float] = {}
    cert_bytes = 0
    certify_sig_times: dict[bytes, list[float]] = defaultdict(list)

    def mac_broadcast(node: int, kind: str, d: bytes, dsts: list[int], handler, payload: bytes = b"",
                      op_sig: bytes = b"") -> None:
        def go() -> None:
            if kind == "commit" and node not in byz:
                commits[node][d].add(node)
                check_committed(node)
            net.broadcast(node, dsts, Msg(kind, node, VIEW, SEQ, d, payload=payload, extra_bytes=auth,
                                          op_sig=op_sig), handler)
        net.cpu(node, MAC_S * (n - 1), go)

    def recv_mac(handler):
        def on(dst: int, m: Msg) -> None:
            if dst not in byz:
                net.cpu(dst, MAC_S, handler, dst, m)
        return on

    def on_preprepare(dst: int, m: Msg) -> None:
        if m.sender != primary or dst in pp:
            return
        pp[dst] = m.digest
        prepares[dst][m.digest].add(dst)
        mac_broadcast(dst, "prepare", m.digest, everyone, recv_mac(on_prepare))
        check_prepared(dst)

    def on_prepare(dst: int, m: Msg) -> None:
        if m.sender != primary:
            prepares[dst][m.digest].add(m.sender)
            check_prepared(dst)

    def check_prepared(dst: int) -> None:
        d = pp.get(dst)
        if d is not None and dst not in sent_commit and len(prepares[dst][d]) >= 2 * f:
            sent_commit.add(dst)
            mac_broadcast(dst, "commit", d, everyone, recv_mac(on_commit))

    def on_commit(dst: int, m: Msg) -> None:
        commits[dst][m.digest].add(m.sender)
        check_committed(dst)

    def certify(node: int, d: bytes) -> None:
        def go() -> None:
            sig = net.sign(node, vote_bytes("certify", VIEW, SEQ, d))
            certify_sig_times[d].append(net.sim.now)
            if node not in byz and (not collector or node == primary):
                certs[node][d][node] = sig
                check_certified(node, d)
            m = Msg("certify", node, VIEW, SEQ, d, sig=sig)
            if collector:
                if node != primary:
                    net.send(node, primary, m, on_certify)
            else:
                net.broadcast(node, everyone, m, on_certify)
        net.cpu(node, net.sign_time(timing), go)

    def on_certify(dst: int, m: Msg) -> None:
        if dst in byz:
            return

        def check() -> None:
            if net.verify(m.sender, vote_bytes("certify", VIEW, SEQ, m.digest), m.sig):
                certs[dst][m.digest][m.sender] = m.sig
                check_certified(dst, m.digest)
        net.cpu(dst, net.verify_time(timing), check)

    def check_certified(dst: int, d: bytes) -> None:
        nonlocal cert_bytes
        if d not in certified and len(certs[dst][d]) >= q:
            certified[d] = net.sim.now
            cert_bytes = cert_size(tuple(list(certs[dst][d].items())[:q]))

    def check_committed(dst: int) -> None:
        d = pp.get(dst)
        if d is None or dst not in sent_commit or dst in decided or len(commits[dst][d]) < q:
            return
        decided[dst] = (d, net.sim.now)
        certify(dst, d)

    equivocate = primary in byz

    def preprepare(v: bytes, sig_l: bytes, dsts: list[int]) -> None:
        d = digest(v)
        if not equivocate:
            pp[primary] = d
        mac_broadcast(primary, "pre-prepare", d, dsts, _with_op_check(net, op, byz, MAC_S, on_preprepare),
                      payload=v, op_sig=sig_l)
    _propose_signed_checkpoints(net, op, primary, _recipients(net, primary, byz, equivocate, everyone), vals,
                                preprepare)
    if byz:
        honest = [i for i in everyone if i not in byz]
        for b in sorted(byz):
            for v in vals:
                d = digest(v)
                if b != primary:
                    mac_broadcast(b, "prepare", d, honest, recv_mac(on_prepare))
                mac_broadcast(b, "commit", d, honest, recv_mac(on_commit))
                certify(b, d)
    net.sim.run()
    # Certify signatures reach every replica (all-to-all) or the collector, Byzantine ones
    # included, so any value with >= q of them has a transferable certificate somewhere.
    for d, ts in certify_sig_times.items():
        if len(ts) >= q and d not in certified:
            certified[d] = sorted(ts)[q - 1]
    return Outcome("pbft-mac-collector" if collector else "pbft-mac", scheme.name, n, f, tuple(sorted(byz)),
                   decided, certified, cert_bytes, net.stats, q)


def run_pbft_mac_collector(scheme: SignatureScheme, timing: CryptoTiming, n: int,
                           params: NetParams = NetParams(), seed: int = 0, byzantine: tuple[int, ...] = (),
                           op_timing: CryptoTiming | None = None) -> Outcome:
    return run_pbft_mac(scheme, timing, n, params, seed, byzantine, op_timing, collector=True)


# =============================================================================
# HotStuff (basic, non-pipelined): PREPARE -> PRE-COMMIT -> COMMIT -> DECIDE
# =============================================================================
PHASES = ("prepare", "pre-commit", "commit")
NEXT = {"prepare": "pre-commit", "pre-commit": "commit", "commit": "decide"}


def run_hotstuff(scheme: SignatureScheme, timing: CryptoTiming, n: int, params: NetParams = NetParams(),
                 seed: int = 0, byzantine: tuple[int, ...] = (), op_timing: CryptoTiming | None = None) -> Outcome:
    net, op = _network(n, scheme, timing, params, seed, op_timing)
    vals = checkpoint_values()
    f = (n - 1) // 3
    q = 2 * f + 1
    byz, leader = set(byzantine), 0
    equivocate = leader in byz
    groups = {digest(vals[vi]): dsts for vi, dsts in _recipients(net, leader, byz, equivocate, list(range(n)))}
    votes: dict[tuple[str, bytes], dict[int, bytes]] = defaultdict(dict)
    formed: set[tuple[str, bytes]] = set()
    voted: dict[tuple[int, str], bytes] = {}
    decided: dict[int, tuple[bytes, float]] = {}
    certified: dict[bytes, float] = {}
    cert_bytes = 0

    def vote(node: int, phase: str, d: bytes) -> None:
        voted[(node, phase)] = d

        def go() -> None:
            sig = net.sign(node, vote_bytes(phase, VIEW, SEQ, d))
            if node == leader:
                on_vote_checked(phase, d, node, sig)
            else:
                net.send(node, leader, Msg("vote-" + phase, node, VIEW, SEQ, d, sig=sig), on_vote)
        net.cpu(node, net.sign_time(timing), go)

    def on_vote(dst: int, m: Msg) -> None:
        phase = m.kind[len("vote-"):]

        def check() -> None:
            if net.verify(m.sender, vote_bytes(phase, VIEW, SEQ, m.digest), m.sig):
                on_vote_checked(phase, m.digest, m.sender, m.sig)
        net.cpu(leader, net.verify_time(timing), check)

    def on_vote_checked(phase: str, d: bytes, sender: int, sig: bytes) -> None:
        nonlocal cert_bytes
        votes[(phase, d)][sender] = sig
        if (phase, d) in formed or len(votes[(phase, d)]) < q:
            return
        formed.add((phase, d))
        qc = tuple(sorted(votes[(phase, d)].items())[:q])
        nxt = NEXT[phase]
        if nxt == "decide":
            certified.setdefault(d, net.sim.now)
            cert_bytes = cert_size(qc)
            if not equivocate:
                decided[leader] = (d, net.sim.now)
        elif not equivocate:
            vote(leader, nxt, d)
        net.broadcast(leader, groups.get(d, []), Msg(nxt, leader, VIEW, SEQ, d, cert=qc, cert_kind=phase), on_qc)

    def on_proposal_checked(dst: int, m: Msg) -> None:
        if net.verify(leader, vote_bytes("proposal", VIEW, SEQ, m.digest), m.sig) and (dst, "prepare") not in voted:
            vote(dst, "prepare", m.digest)
    on_proposal = _with_op_check(net, op, byz, timing, on_proposal_checked)

    def on_qc(dst: int, m: Msg) -> None:
        if dst in byz:
            return

        def check() -> None:
            # an honest replica only follows the value it voted for in PREPARE (its lock)
            if voted.get((dst, "prepare")) != m.digest:
                return
            if not net.verify_cert(m.cert, m.cert_kind, VIEW, SEQ, m.digest, q):
                return
            if m.kind == "decide":
                decided.setdefault(dst, (m.digest, net.sim.now))
            elif (dst, m.kind) not in voted:
                vote(dst, m.kind, m.digest)
        net.cpu(dst, net.verify_time(timing, len(m.cert)), check)

    def propose(v: bytes, sig_l: bytes, dsts: list[int]) -> None:
        d = digest(v)

        def go() -> None:
            sig = net.sign(leader, vote_bytes("proposal", VIEW, SEQ, d))
            net.broadcast(leader, dsts, Msg("proposal", leader, VIEW, SEQ, d, payload=v, sig=sig, op_sig=sig_l),
                          on_proposal)
        net.cpu(leader, net.sign_time(timing), go)
        if not equivocate:
            vote(leader, "prepare", d)
    _propose_signed_checkpoints(net, op, leader,
                                [(0 if d == digest(vals[0]) else 1, dsts) for d, dsts in groups.items()],
                                vals, propose)
    for b in sorted(byz):
        for v in vals:
            for phase in PHASES:
                d = digest(v)
                if b == leader:
                    net.cpu(b, net.sign_time(timing),
                            lambda b=b, phase=phase, d=d: on_vote_checked(
                                phase, d, b, net.sign(b, vote_bytes(phase, VIEW, SEQ, d))))
                else:
                    vote(b, phase, d)
    net.sim.run()
    return Outcome("hotstuff", scheme.name, n, f, tuple(sorted(byz)), decided, certified, cert_bytes,
                   net.stats, q)


# =============================================================================
# Witness cosigning (the paper's design): node 0 = log operator, 1..n = witnesses
# =============================================================================
def cosign_quorum(n: int, f: int) -> int:
    """Smallest k with f < 2k - n (quorum safety, Section V)."""
    return (n + f) // 2 + 1


def run_cosign(scheme: SignatureScheme, timing: CryptoTiming, n: int, params: NetParams = NetParams(),
               seed: int = 0, byzantine: tuple[int, ...] = (), k: int | None = None,
               consistency_bytes: int = CONSISTENCY_PROOF_BYTES, op_timing: CryptoTiming | None = None) -> Outcome:
    """The log signs the checkpoint with its log-indexed LMS key (sigma_L); witnesses
    verify sigma_L and cosign with the scheme under test."""
    net, op = _network(n + 1, scheme, timing, params, seed, op_timing)
    vals = checkpoint_values()
    f = (n - 1) // 3
    k = cosign_quorum(n, f) if k is None else k
    byz, log = set(byzantine), 0
    equivocate = log in byz
    witnesses = list(range(1, n + 1))
    cosigned: dict[int, bytes] = {}  # witness -> root it cosigned for this epoch (rule W1)
    cosigs: dict[bytes, dict[int, bytes]] = defaultdict(dict)
    certified: dict[bytes, float] = {}
    cert_bytes = 0

    def send_cosig(w: int, d: bytes) -> None:
        def go() -> None:
            sig = net.sign(w, vote_bytes("cosign", VIEW, SEQ, d))
            net.send(w, log, Msg("cosig", w, VIEW, SEQ, d, extra_bytes=TIME_LEN, sig=sig), on_cosig)
        net.cpu(w, net.sign_time(timing), go)

    def on_request_checked(dst: int, m: Msg) -> None:
        if cosigned.setdefault(dst, m.digest) == m.digest:  # rule W1: one checkpoint per epoch
            send_cosig(dst, m.digest)
    on_request = _with_op_check(net, op, byz, 0.0, on_request_checked)

    def on_cosig(dst: int, m: Msg) -> None:
        def check() -> None:
            nonlocal cert_bytes
            if not net.verify(m.sender, vote_bytes("cosign", VIEW, SEQ, m.digest), m.sig):
                return
            cosigs[m.digest][m.sender] = m.sig
            if len(cosigs[m.digest]) >= k and m.digest not in certified:
                certified[m.digest] = net.sim.now
                cert_bytes = k * (KEY_ID_LEN + TIME_LEN) + sum(
                    len(s) for s in list(cosigs[m.digest].values())[:k])
        net.cpu(log, net.verify_time(timing), check)

    def request(v: bytes, sig_l: bytes, dsts: list[int]) -> None:
        net.broadcast(log, dsts, Msg("cosign-req", log, VIEW, SEQ, digest(v), payload=v,
                                     extra_bytes=consistency_bytes, op_sig=sig_l), on_request)
    _propose_signed_checkpoints(net, op, log, _recipients(net, log, byz, equivocate, [log] + witnesses), vals,
                                request)
    for b in sorted(byz - {log}):
        for v in vals:
            send_cosig(b, digest(v))
    net.sim.run()
    return Outcome("cosign", scheme.name, n, f, tuple(sorted(byz)), {}, certified, cert_bytes,
                   net.stats, k)


PROTOCOLS = {"raft": run_raft, "pbft": run_pbft, "pbft-mac": run_pbft_mac,
             "pbft-mac-collector": run_pbft_mac_collector, "hotstuff": run_hotstuff, "cosign": run_cosign}
_ = SIGNER_ID_BYTES  # re-exported for callers computing certificate sizes
