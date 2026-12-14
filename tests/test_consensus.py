"""Consensus simulator: message complexity, determinism, and observed safety bounds."""
import pytest

from lbi.consensus.protocols import (OPERATOR_SIG_BYTES, PROTOCOLS, checkpoint_values, cosign_quorum, run_cosign,
                                    run_hotstuff, run_pbft, run_pbft_mac, run_pbft_mac_collector, run_raft)
from lbi.consensus.sim import CryptoTiming, NetParams, operator_signature, operator_verify
from lbi.log.witness import quorum_is_safe
from lbi.pq.schemes import get_scheme

ED = get_scheme("ed25519")
T = CryptoTiming(1e-4, 1e-4)


@pytest.mark.parametrize("n", [4, 7, 10])
def test_message_counts(n):
    assert run_raft(ED, T, n).stats.messages == 3 * (n - 1)
    pb = run_pbft(ED, T, n).stats.by_kind
    assert pb == {"pre-prepare": n - 1, "prepare": (n - 1) ** 2, "commit": n * (n - 1)}
    assert run_hotstuff(ED, T, n).stats.messages == 7 * (n - 1)
    assert run_cosign(ED, T, n).stats.messages == 2 * n


@pytest.mark.parametrize("proto", list(PROTOCOLS))
def test_honest_runs_decide_one_value(proto):
    o = PROTOCOLS[proto](ED, T, 7, seed=3)
    assert o.safe and o.decision_latency is not None
    if proto != "cosign":
        assert len(o.decided) == 7  # every node decided


def test_deterministic_per_seed():
    a, b = run_pbft(ED, T, 7, seed=5), run_pbft(ED, T, 7, seed=5)
    assert a.decision_latency == b.decision_latency and a.stats.bytes == b.stats.bytes
    assert run_pbft(ED, T, 7, seed=6).decision_latency != a.decision_latency


def test_certificate_sizes():
    n, f = 4, 1
    q = 2 * f + 1
    assert run_pbft(ED, T, n).cert_bytes == q * (2 + 64)
    assert run_hotstuff(ED, T, n).cert_bytes == q * (2 + 64)
    # k=3 Ed25519 cosignatures: same 228 B as the device bundle (Table III)
    assert run_cosign(ED, T, n).cert_bytes == 228
    assert run_raft(ED, T, n).cert_bytes == 0


def test_bandwidth_increases_latency_for_large_signatures():
    ml = get_scheme("ml-dsa-87")
    slow = run_pbft(ml, T, 7, NetParams(bandwidth_bps=1e6)).decision_latency
    fast = run_pbft(ml, T, 7, NetParams(bandwidth_bps=100e6)).decision_latency
    assert slow > 2 * fast


@pytest.mark.parametrize("n", [4, 7, 10, 13])
def test_cosign_quorum_is_minimal_safe(n):
    f = (n - 1) // 3
    k = cosign_quorum(n, f)
    assert quorum_is_safe(n, k, f) and not quorum_is_safe(n, k - 1, f)


def test_raft_unsafe_with_one_byzantine_leader():
    assert all(not run_raft(ED, T, n, seed=s, byzantine=(0,)).safe for n in (3, 5, 7) for s in range(3))


@pytest.mark.parametrize("n", [4, 7, 10])
@pytest.mark.parametrize("run", [run_pbft, run_hotstuff])
def test_bft_safe_up_to_f_unsafe_beyond(run, n):
    f = (n - 1) // 3
    up_to_f = tuple(range(f))  # equivocating leader + f-1 replicas
    beyond = tuple(range(f + 1))
    assert all(run(ED, T, n, seed=s, byzantine=up_to_f).safe for s in range(3))
    assert any(not run(ED, T, n, seed=s, byzantine=beyond).safe for s in range(3))


@pytest.mark.parametrize("n", [4, 7, 10])
def test_cosign_safe_against_equivocating_log_plus_f_witnesses(n):
    f = (n - 1) // 3
    assert all(run_cosign(ED, T, n, seed=s, byzantine=(0,) + tuple(range(1, f + 1))).safe for s in range(3))
    assert any(not run_cosign(ED, T, n, seed=s, byzantine=(0,) + tuple(range(1, f + 2))).safe
               for s in range(3))


def test_pq_signatures_are_really_checked():
    """A Byzantine minority signing with ML-DSA cannot break PBFT either."""
    ml = get_scheme("ml-dsa-44")
    assert run_pbft(ml, T, 4, byzantine=(0,)).safe
    assert not run_pbft(ml, T, 4, byzantine=(0, 1)).safe


def test_pbft_mac_certificate_round():
    from lbi.consensus.protocols import run_pbft_mac
    for n in (4, 7):
        f = (n - 1) // 3
        o = run_pbft_mac(ED, T, n)
        assert o.safe and o.certified and o.cert_bytes == (2 * f + 1) * (2 + 64)
        assert o.stats.signs == n  # one signature per replica, in the certify round only
        assert run_pbft_mac(ED, T, n, byzantine=tuple(range(f + 1))[:f] or (0,)).safe
        assert not run_pbft_mac(ED, T, n, byzantine=tuple(range(f + 1))).safe


@pytest.mark.parametrize("n", [4, 7])
def test_pbft_mac_collector_round(n):
    f = (n - 1) // 3
    a2a, col = run_pbft_mac(ED, T, n), run_pbft_mac_collector(ED, T, n)
    assert col.stats.by_kind["certify"] == n - 1 and a2a.stats.by_kind["certify"] == n * (n - 1)
    assert col.stats.messages == a2a.stats.messages - (n - 1) ** 2
    assert col.safe and col.certified and col.cert_bytes == a2a.cert_bytes == (2 * f + 1) * (2 + 64)
    assert col.decision_latency == a2a.decision_latency  # the MAC phases are identical
    assert col.stats.verifies == n - 1  # only the collector verifies certify signatures
    assert all(run_pbft_mac_collector(ED, T, n, seed=s, byzantine=tuple(range(f))).safe for s in range(3))
    assert any(not run_pbft_mac_collector(ED, T, n, seed=s, byzantine=tuple(range(f + 1))).safe for s in range(3))


def test_operator_lms_signature_in_every_protocol():
    """Every protocol agrees on (C, sigma_L): one LMS signature by the leader/log,
    verified once by every honest receiver; it adds OPERATOR_SIG_BYTES per proposal."""
    n = 4
    for proto, run in PROTOCOLS.items():
        o = run(ED, T, n)
        assert o.stats.op_signs == 1, proto
        assert o.stats.op_verifies == (n if proto == "cosign" else n - 1), proto
    # cosign: the log no longer signs with the scheme under test, only the n witnesses do
    assert run_cosign(ED, T, n).stats.signs == n
    assert OPERATOR_SIG_BYTES == 900  # LMS_SHA256_M24_H10 / LMOTS_SHA256_N24_W8


def test_operator_signature_is_bound_to_checkpoint_and_epoch():
    a, b = checkpoint_values()
    sa = operator_signature(a)
    assert operator_verify(a, sa) and not operator_verify(b, sa)
    assert not operator_verify(a, operator_signature(a, epoch=2))  # log-indexed: index must equal the epoch


def test_operator_time_is_charged_on_the_critical_path():
    slow, fast = CryptoTiming(0.05, 0.05), CryptoTiming(0.0, 0.0)
    for run in PROTOCOLS.values():
        d = run(ED, T, 4, op_timing=slow).decision_latency - run(ED, T, 4, op_timing=fast).decision_latency
        assert d == pytest.approx(0.1, abs=1e-6)  # one signing + one verification


def test_raft_cannot_split_with_one_honest_node():
    """n=4, leader + 2 followers Byzantine: one honest follower, no certificate -> no split."""
    for s in range(3):
        o = run_raft(ED, T, 4, seed=s, byzantine=(0, 1, 2))
        assert o.safe and set(o.decided) == {3}
    assert all(not run_raft(ED, T, 4, seed=s, byzantine=(0, 1)).safe for s in range(3))
