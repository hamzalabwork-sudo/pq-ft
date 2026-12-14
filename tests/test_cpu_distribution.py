"""Measured CPU-time distributions in the gateway simulator (``CryptoTiming.empirical()``).

Median mode (the default) must be exactly what it was; empirical mode resamples the
measured times with a seeded stream, so runs stay reproducible from their seed."""
import random
import statistics

import pytest

from lbi.consensus.cputime import load_samples, write_samples
from lbi.consensus.protocols import PROTOCOLS
from lbi.consensus.sim import CryptoTiming, Network
from lbi.pq.schemes import get_scheme

ED = get_scheme("ed25519")


def skewed(n: int, median_s: float, seed: int) -> tuple[float, ...]:
    """Right-skewed positive samples (like ML-DSA signing: rejection sampling, OS preemption)."""
    rng = random.Random(seed)
    return tuple(median_s * rng.lognormvariate(0.0, 0.6) for _ in range(n))


def timing(sign_s: float, verify_s: float, seed: int, kind: str = "per-call") -> CryptoTiming:
    ss, vs = skewed(2000, sign_s, seed), skewed(2000, verify_s, seed + 1)
    return CryptoTiming(statistics.median(ss), statistics.median(vs), "synthetic", {}, ss, vs, kind)


T = timing(4e-4, 1e-4, 1)  # scheme under test
OP = timing(2.5e-3, 2.7e-3, 3)  # operator (LMS)

# Decision latencies of the code before the distributions were added (git HEAD 74939da),
# for CryptoTiming(4e-4, 1e-4), operator CryptoTiming(2.5e-3, 2.7e-3), n = 7, seed = 5.
GOLDEN = {"raft": (0.06054010961318562, 0.08644272149246664),
          "pbft": (0.08604428557370421, 0.09282370306970601),
          "pbft-mac": (0.0854054855737042, 0.093208903069706),
          "pbft-mac-collector": (0.0854054855737042, 0.093208903069706),
          "hotstuff": (0.1702656436930677, 0.20165048681623965),
          "cosign": (0.06473537829285247, None)}


def draws(net: Network, t: CryptoTiming, k: int = 50) -> list[float]:
    return [net.sign_time(t) if i % 2 else net.verify_time(t) for i in range(k)]


def test_sampler_is_seeded_and_reproducible():
    e = T.empirical()
    a = draws(Network(4, ED, e, seed=7), e)
    assert a == draws(Network(4, ED, e, seed=7), e)
    assert a != draws(Network(4, ED, e, seed=8), e)
    assert all(x in T.sign_samples_s or x in T.verify_samples_s for x in a)


@pytest.mark.parametrize("proto", list(PROTOCOLS))
def test_empirical_runs_are_reproducible(proto):
    run = PROTOCOLS[proto]
    a = run(ED, T.empirical(), 7, seed=3, op_timing=OP.empirical())
    b = run(ED, T.empirical(), 7, seed=3, op_timing=OP.empirical())
    assert a.safe and a.decision_latency is not None
    assert (a.decision_latency, a.all_decided_latency, a.certified) == \
        (b.decision_latency, b.all_decided_latency, b.certified)
    assert a.stats.bytes == run(ED, T, 7, seed=3, op_timing=OP).stats.bytes  # bytes do not depend on CPU time


def test_empirical_mode_uses_the_draws():
    lat = {d: [PROTOCOLS["pbft"](ED, t, 7, seed=s, op_timing=o).decision_latency for s in range(5)]
           for d, t, o in (("median", T, OP), ("empirical", T.empirical(), OP.empirical()))}
    assert lat["median"] != lat["empirical"]


@pytest.mark.parametrize("proto", list(PROTOCOLS))
def test_median_mode_is_unchanged(proto):
    run = PROTOCOLS[proto]
    o = run(ED, CryptoTiming(4e-4, 1e-4), 7, seed=5, op_timing=CryptoTiming(2.5e-3, 2.7e-3))
    assert (o.decision_latency, o.all_decided_latency) == GOLDEN[proto]
    # carrying samples changes nothing while draw="median"
    with_samples = CryptoTiming(4e-4, 1e-4, "synthetic", {}, T.sign_samples_s, T.verify_samples_s, "per-call")
    op = CryptoTiming(2.5e-3, 2.7e-3, "synthetic", {}, OP.sign_samples_s, OP.verify_samples_s, "per-call")
    o2 = run(ED, with_samples, 7, seed=5, op_timing=op)
    assert (o2.decision_latency, o2.all_decided_latency) == GOLDEN[proto]
    assert with_samples.draw == "median" and with_samples.empirical().median() == with_samples


def test_median_mode_draws_nothing():
    net = Network(4, ED, T, seed=1)
    state = net.cpu_rng.getstate()
    assert net.sign_time(T) == T.sign_s
    assert net.verify_time(T) == T.verify_s
    assert net.verify_time(T, 9) == 9 * T.verify_s
    assert net.cpu_rng.getstate() == state


def test_sampled_mean_close_to_sample_mean():
    e = T.empirical()
    net = Network(4, ED, e, seed=11)
    n = 20000
    for samples, draw in ((T.sign_samples_s, lambda: net.sign_time(e)),
                          (T.verify_samples_s, lambda: net.verify_time(e))):
        xs = [draw() for _ in range(n)]
        mu, sd = statistics.fmean(samples), statistics.pstdev(samples)
        assert abs(statistics.fmean(xs) - mu) < 4 * sd / n ** 0.5
        assert statistics.fmean(samples) > statistics.median(samples)  # right-skewed, as measured
    # a batch of k verifications costs k draws
    k, m = 9, 4000
    batch = [net.verify_time(e, k) for _ in range(m)]
    mu, sd = statistics.fmean(T.verify_samples_s), statistics.pstdev(T.verify_samples_s)
    assert abs(statistics.fmean(batch) - k * mu) < 4 * sd * k ** 0.5 / m ** 0.5


def test_empirical_needs_samples():
    with pytest.raises(ValueError):
        CryptoTiming(1e-4, 1e-4).empirical()
    with pytest.raises(ValueError):
        CryptoTiming(1e-4, 1e-4, draw="mean")


def test_samples_round_trip(tmp_path):
    table = {"per-call": T, "run-level": timing(0.278, 2.8e-4, 5, kind="run-level"), "lms": OP}
    path = tmp_path / "samples.csv"
    write_samples(path, table)
    back = load_samples(path)
    assert list(back) == list(table)
    for name, t in table.items():
        b = back[name]
        assert (b.sign_s, b.verify_s, b.source, b.samples_kind) == (t.sign_s, t.verify_s, t.source, t.samples_kind)
        assert b.sign_samples_s == t.sign_samples_s and b.verify_samples_s == t.verify_samples_s
    rl = back["run-level"].spread["sign"]
    assert (rl["p5"], rl["p95"]) == (rl["min"], rl["max"])
