"""Fleet migration model (RQ2): validated against closed forms."""
import math

import numpy as np
import pytest

from lbi.iot.fleet import DAY, HOUR, ContactModel, lorawan_cell, migration_times, poisson_fraction


@pytest.mark.parametrize("lead_days", [3, 10, 20, 45])
def test_poisson_matches_closed_form(lead_days):
    t = migration_times(ContactModel("poisson", 7 * DAY), 300_000, 14 * DAY, seed=4)
    assert np.mean(t <= lead_days * DAY) == pytest.approx(poisson_fraction(lead_days * DAY, 7 * DAY, 14 * DAY),
                                                          abs=3e-3)


@pytest.mark.parametrize("dist", ["periodic", "poisson", "lognormal"])
def test_gap_distributions_have_the_requested_mean(dist):
    # mean residual = E[X^2] / (2 E[X]); for periodic m/2, poisson m, lognormal m*exp(sigma^2)/2
    m, s = 5.0, 1.5
    expected = {"periodic": m / 2, "poisson": m, "lognormal": m * math.exp(s * s) / 2}[dist]
    r = ContactModel(dist, m, s).residual(np.random.default_rng(1), 1_000_000)
    assert r.mean() == pytest.approx(expected, rel=0.03)


def test_dormant_devices_cap_coverage():
    t = migration_times(ContactModel("periodic", DAY), 100_000, 0.0, dormant=0.02, seed=2)
    assert np.mean(np.isfinite(t)) == pytest.approx(0.98, abs=2e-3)


def test_unicast_throughput_matches_loss_system():
    """Class A unicast behaves like a one-server loss system: each uplink finds the gateway
    free with probability 1/(1 + lambda*gap), so per-device frame rate = (1/P)/(1 + lambda*gap)."""
    devices, period, frames = 100, HOUR, 150
    r = lorawan_cell(frames * 51, devices, period, dr=0, mode="unicast", seed=3)
    gap = r.frame_airtime_s / 0.10
    rate = (1 / period) / (1 + devices / period * gap)
    assert r.median_s == pytest.approx(frames / rate, rel=0.05)


def test_multicast_beats_unicast_for_large_bundles():
    uni = lorawan_cell(15_000, 1000, HOUR, dr=0, mode="unicast")
    mc = lorawan_cell(15_000, 1000, HOUR, dr=0, mode="multicast")
    assert mc.last_s < uni.median_s / 50


def test_frame_counts():
    assert lorawan_cell(51 * 10, 1, HOUR, dr=0).frames_per_device == 10
    assert lorawan_cell(51 * 10 + 1, 1, HOUR, dr=0).frames_per_device == 11
    assert lorawan_cell(222 * 3, 1, HOUR, dr=5).frames_per_device == 3


def test_zero_loss_and_no_header_reproduce_the_default_cell():
    a = lorawan_cell(5_000, 50, HOUR, dr=0, mode="unicast", seed=5)
    b = lorawan_cell(5_000, 50, HOUR, dr=0, mode="unicast", seed=5, per=0.0, frag_header=0)
    assert np.array_equal(a.completion_s, b.completion_s)


def test_frame_loss_slows_unicast_by_about_one_over_one_minus_per():
    a = lorawan_cell(150 * 51, 100, HOUR, dr=0, mode="unicast", seed=3)
    b = lorawan_cell(150 * 51, 100, HOUR, dr=0, mode="unicast", seed=3, per=0.1)
    assert b.median_s / a.median_s == pytest.approx(1 / 0.9, rel=0.05)
    assert b.fraction_done == 1.0


def test_multicast_loss_with_ideal_erasure_code():
    from lbi.iot.fleet import multicast_completion, redundancy_for
    assert multicast_completion(10, 10, 0.0) == 1.0
    assert multicast_completion(10, 10, 0.1) == pytest.approx(0.9**10)
    sent, red = redundancy_for(100, 0.05, 0.99)
    assert multicast_completion(100, sent, 0.05) >= 0.99 > multicast_completion(100, sent - 1, 0.05)
    mc = lorawan_cell(100 * 51, 2000, HOUR, dr=0, mode="multicast", seed=1, per=0.05, redundancy=0.0)
    assert mc.fraction_done == pytest.approx(0.95**100, abs=0.01)


def test_ts004_fragment_header_reduces_payload():
    assert lorawan_cell(48 * 10, 1, HOUR, dr=0, frag_header=3).frames_per_device == 10
    assert lorawan_cell(48 * 10 + 1, 1, HOUR, dr=0, frag_header=3).frames_per_device == 11


def test_commitment_bundle_layout():
    import hashlib

    from lbi.iot.fleet import anchor_commitment, anchor_policy, commitment_body, commitment_bundle, commitment_delivery
    policy = anchor_policy(4, 5, "ml-dsa-44", 11, 8, "ml-dsa-44")
    assert len(policy) == 10
    c = anchor_commitment(policy, [b"a" * 1312] * 5, b"o" * 48, b"v" * 1312)
    assert c != anchor_commitment(policy, [b"a" * 1312] * 5, b"o" * 48, b"w" * 1312)
    out = commitment_bundle(7, policy, c, b"kid0", lambda m: hashlib.sha512(m).digest())
    assert len(out) == 1 + 8 + 10 + 32 + 4 + 64 == 119
    assert out.startswith(commitment_body(7, policy, c))
    assert len(commitment_delivery(out, 5, [b"h" * 32] * 20)) == 119 + 8 + 640 == 767


@pytest.mark.parametrize("period_h", [0.25, 4])
def test_unicast_loss_system_holds_for_other_uplink_periods(period_h):
    devices, frames = 100, 150
    period = period_h * HOUR
    r = lorawan_cell(frames * 51, devices, period, dr=0, mode="unicast", seed=3)
    gap = r.frame_airtime_s / 0.10
    assert r.median_s == pytest.approx(frames * (period + devices * gap), rel=0.05)


def test_unicast_and_multicast_slow_down_with_the_uplink_period():
    uni = [lorawan_cell(50 * 51, 100, p * HOUR, dr=0, mode="unicast", seed=1).median_s for p in (0.25, 1, 4, 24)]
    mc = [lorawan_cell(50 * 51, 100, p * HOUR, dr=0, mode="multicast", seed=1).last_s for p in (0.25, 1, 4, 24)]
    assert uni == sorted(uni) and mc == sorted(mc)


def _slot_index(s: float, period_index: int) -> float:
    from lbi.iot.radio import BEACON_PERIOD_S, BEACON_RESERVED_S, PING_SLOT_S
    return (s - period_index * BEACON_PERIOD_S - BEACON_RESERVED_S) / PING_SLOT_S


@pytest.mark.parametrize("dr,k", [(0, 0), (0, 3), (0, 5), (0, 7), (3, 0), (3, 7), (5, 2)])
def test_classb_schedule_uses_group_slots_and_respects_duty_cycle(dr, k):
    from lbi.iot.fleet import classb_broadcast
    from lbi.iot.radio import BEACON_PERIOD_S, PING_SLOTS, lorawan_eu868, ping_period_slots
    t = lorawan_eu868(dr).airtime({0: 51, 3: 115, 5: 222}[dr])
    sch = classb_broadcast(60, dr, k, seed=4)
    assert len(sch.starts) == 60 and sch.end_s == pytest.approx(sch.starts[-1] + t)
    assert all(b - a >= t / 0.10 - 1e-9 for a, b in zip(sch.starts, sch.starts[1:]))  # 10% duty cycle
    for s in sch.starts:
        n = int(s // BEACON_PERIOD_S)
        idx = _slot_index(s, n)
        assert idx == pytest.approx(round(idx), abs=1e-6) and 0 <= round(idx) < PING_SLOTS
        assert s + t < (n + 1) * BEACON_PERIOD_S  # finishes before the next beacon
    assert sch.slots_opened >= 60 and ping_period_slots(k) >= 1
    assert sch.beacons == int(sch.end_s // BEACON_PERIOD_S) + 1


def test_classb_sparse_slots_carry_almost_one_frame_each():
    """k=7: one slot per beacon period at a fresh random offset, so two consecutive slots are
    128 s + (U2 - U1) apart, U uniform over the 122.88-s window; only when that is below the DR0
    duty-cycle gap (27.9 s, probability (122.88 - 100.06)^2 / (2 * 122.88^2) = 1.7%) is a slot skipped."""
    from lbi.iot.fleet import classb_broadcast
    sch = classb_broadcast(2000, 0, 7, seed=2)
    assert sch.beacons == sch.slots_opened
    assert sch.slots_opened / 2000 - 1 == pytest.approx(0.017, abs=0.01)


def test_classb_dense_slots_approach_class_c_time():
    """With a slot about every second, Class B waits at most one slot period after each duty-cycle
    off-time, plus the 5.12 s per beacon period without slots."""
    from lbi.iot.fleet import classb_broadcast
    from lbi.iot.radio import lorawan_eu868
    gap = lorawan_eu868(0).airtime(51) / 0.10
    sch = classb_broadcast(300, 0, 0, seed=1)
    assert 299 * gap < sch.end_s < 300 * (gap + 0.96) * 128 / (128 - 5.12) + 128


def test_classb_setup_matches_class_c_setup_and_energy_bound():
    from lbi.iot.fleet import lorawan_classb_cell
    from lbi.iot.radio import lorawan_classb_energy, lorawan_device_energy
    b = 100 * 51
    mc = lorawan_cell(b, 200, HOUR, dr=0, mode="multicast", seed=6)
    gap = mc.frame_airtime_s / 0.10
    for k in (0, 5, 7):
        c = lorawan_classb_cell(b, 200, HOUR, 0, k, seed=6)
        assert c["setup_s"] == pytest.approx(mc.last_s - 100 * gap)
        assert c["session_start_s"] % 128 == 0 and c["session_start_s"] >= c["setup_s"]
        e = lorawan_classb_energy(0, frames_sent=c["sent"], slots_opened=c["slots_opened"], beacons=c["beacons"])
        ec = lorawan_device_energy(b, 0)["class_c_j"]
        # every receiver must receive the frames; Class C listens airtime/duty, so the saving is < 1/duty
        assert ec / e["class_b_j"] < 10
        assert e["class_b_j"] > lorawan_device_energy(b, 0)["class_a_piggyback_j"]


# --- B2: data-rate mix, RX1, several gateways (lorawan_cell_ext) -------------------------------------
ML_DSA_44_UPDATE = 19_236  # bytes, the published trust-anchor update (results/lorawan_migration.csv)


@pytest.mark.parametrize("dr", [0, 3, 5])
def test_ext_default_reproduces_the_published_cells_exactly(dr):
    """Default lorawan_cell_ext (one DR, one gateway, RX2 only) = lorawan_cell, bit for bit: the published
    1,000-device cells (seed 1, 1-h uplinks) are unchanged."""
    from lbi.iot.fleet import lorawan_cell_ext
    from lbi.iot.radio import lorawan_device_energy
    for mode in ("unicast", "multicast"):
        a = lorawan_cell(ML_DSA_44_UPDATE, 1000, HOUR, dr=dr, mode=mode, seed=1)
        b = lorawan_cell_ext(ML_DSA_44_UPDATE, 1000, HOUR, dr=dr, mode=mode, seed=1)
        assert np.array_equal(a.completion_s, b.completion_s)
        assert b.rx1_frames == 0 and np.all(b.n_heard == 1)
    e = lorawan_device_energy(ML_DSA_44_UPDATE, dr)
    uni = lorawan_cell_ext(ML_DSA_44_UPDATE, 1000, HOUR, dr=dr, seed=1)
    mc = lorawan_cell_ext(ML_DSA_44_UPDATE, 1000, HOUR, dr=dr, mode="multicast", seed=1)
    assert uni.energy_j == pytest.approx(np.full(1000, e["class_a_piggyback_j"]), rel=1e-12)
    assert mc.energy_j == pytest.approx(np.full(1000, e["class_c_j"]), rel=1e-12)
    if dr == 0:  # the numbers in the paper
        assert uni.median_s / DAY == pytest.approx(135.478, abs=1e-3)
        assert uni.last_s / DAY == pytest.approx(140.635, abs=1e-3)
        assert mc.last_s / HOUR == pytest.approx(34.081, abs=1e-3)


def test_ext_default_reproduces_the_published_commitment_cell():
    from lbi.iot.fleet import lorawan_cell_ext
    a = lorawan_cell(127, 1000, HOUR, dr=0, seed=1)
    b = lorawan_cell_ext(127, 1000, HOUR, dr=0, seed=1, gateways=1)
    assert np.array_equal(a.completion_s, b.completion_s)
    assert b.last_s / HOUR == pytest.approx(31.148, abs=1e-3)


def _ext_log(dev_dr, heard, gateways, windows, rx2_dr=None, bands=("h1.5",) * 3, need=40 * 222, byte_mode=True,
             seed=3):
    from lbi.iot.fleet import _unicast_schedule_ext
    log = []
    out = _unicast_schedule_ext(need, byte_mode, np.asarray(dev_dr), heard, gateways, HOUR,
                                np.random.default_rng(seed), windows=windows, rx2_dr=rx2_dr, rx1_dr_offset=0,
                                channel_bands=bands, chan_seed=seed + 1, log=log)
    return out, log


@pytest.mark.parametrize("bands", [("h1.5",) * 3, ("h1.5",) * 3 + ("h1.4",) * 5])
def test_ext_schedule_respects_subband_duty_cycles_and_one_transmitter(bands):
    from lbi.iot.radio import EU868_SUBBAND_DUTY, eu868_rx1_dr
    from lbi.iot.fleet import disc_geometry
    dev_dr, heard = disc_geometry(150, 2, seed=5)
    (done, air, frames, rx1), log = _ext_log(dev_dr, heard, 2, ("rx1", "rx2"), rx2_dr=0, bands=bands)
    assert len(log) == frames and sum(1 for x in log if x[3] == "rx1") == rx1 > 0
    for g in (0, 1):
        tx = sorted((s, t) for (_, _, gg, _, _, _, s, t) in log if gg == g)
        assert all(s1 + t1 <= s2 + 1e-9 for (s1, t1), (s2, _) in zip(tx, tx[1:]))  # one transmit chain
        for band in set(bands) | {"h1.7"}:
            fr = sorted((s, t) for (_, _, gg, _, b, _, s, t) in log if gg == g and b == band)
            assert all(s2 - s1 >= t1 / EU868_SUBBAND_DUTY[band] - 1e-9 for (s1, t1), (s2, _) in zip(fr, fr[1:]))
    for u, dev, g, w, band, dw, s, t in log:
        assert g in heard[dev]
        if w == "rx1":
            assert band in bands and dw == eu868_rx1_dr(int(dev_dr[dev]))
        else:
            assert band == "h1.7" and dw == 0


def test_ext_rx1_adds_about_one_tenth_capacity_in_a_saturated_single_dr_cell():
    """Two independent sub-bands: RX2 (gap 10 t) and RX1 (gap 100 t) together serve up to 1.1x the frames."""
    from lbi.iot.fleet import lorawan_cell_ext
    a = lorawan_cell_ext(150 * 51, 100, HOUR, dr=0, seed=3)
    b = lorawan_cell_ext(150 * 51, 100, HOUR, dr=0, seed=3, windows=("rx1", "rx2"))
    assert a.median_s / b.median_s == pytest.approx(1.1, abs=0.04)
    t = lorawan_cell(51, 1, HOUR, dr=0).frame_airtime_s
    assert 0 < b.rx1_frames <= (b.last_s + 2 * HOUR) / (t / 0.01) + 1  # RX1 is bounded by its 1% sub-band


def test_ext_byte_stream_counts_bytes_per_window_dr():
    """RX2 at DR0 (51 B) and RX1 at DR5 (222 B): a device needs between 9 and 40 frames for 2,000 B."""
    (done, air, frames, rx1), log = _ext_log([5] * 20, [(0,)] * 20, 1, ("rx1", "rx2"), rx2_dr=0, need=2000)
    for dev in range(20):
        got = sum({0: 51, 5: 222}[x[5]] for x in log if x[1] == dev)
        assert 2000 <= got < 2000 + 222


def test_assign_mix_is_exact():
    from lbi.iot.fleet import ADR_MIXES, assign_mix
    drs = assign_mix(1000, ADR_MIXES["vda-1gw"], seed=1)
    assert list(np.bincount(drs, minlength=6)) == [430, 200, 120, 80, 60, 110]
    k = np.bincount(assign_mix(1000, ADR_MIXES["kocak-2026"], seed=1), minlength=6)
    assert k[0] == 754 and k[5] == 0 and k.sum() == 1000


@pytest.mark.parametrize("g,tol", [(1, 0.015), (2, 0.03), (4, 0.05)])
def test_disc_geometry_reproduces_the_source_sf_mix(g, tol):
    """Ranges come from the 1-gateway row; the 2- and 4-gateway rows of Van den Abeele et al. Table IV are an
    independent check."""
    from lbi.iot.fleet import VDA_SF_MIX, disc_geometry
    dev_dr, heard = disc_geometry(40_000, g, seed=2)
    share = np.bincount(12 - dev_dr, minlength=13)[7:] / dev_dr.size
    assert share == pytest.approx([VDA_SF_MIX[g][s] for s in range(7, 13)], abs=tol)
    assert all(len(h) >= 1 for h in heard)


def test_more_gateways_shorten_unicast_but_not_the_broadcast():
    from lbi.iot.fleet import lorawan_cell_ext
    b = 60 * 51
    uni = [lorawan_cell_ext(b, 300, HOUR, dr=0, gateways=g, seed=4) for g in (1, 2, 4)]
    assert uni[0].median_s > uni[1].median_s > uni[2].median_s
    assert np.mean(uni[2].n_heard) > np.mean(uni[1].n_heard) > 1
    mc = [lorawan_cell_ext(b, 300, HOUR, dr=0, gateways=g, mode="multicast", seed=4) for g in (1, 4)]
    assert mc[0].broadcast_s == mc[1].broadcast_s and mc[1].setup_s < mc[0].setup_s


def test_multicast_groups_lowest_and_per_dr():
    from lbi.iot.fleet import lorawan_cell_ext
    from lbi.iot.radio import EU868_MAX_APP_PAYLOAD, lorawan_eu868
    mix = {0: 0.5, 5: 0.5}
    b = 5000

    def bc(d):
        return math.ceil(b / EU868_MAX_APP_PAYLOAD[d]) * lorawan_eu868(d).airtime(EU868_MAX_APP_PAYLOAD[d]) / 0.10
    low = lorawan_cell_ext(b, 200, HOUR, dr_mix=mix, mode="multicast", groups="lowest", seed=1)
    per = lorawan_cell_ext(b, 200, HOUR, dr_mix=mix, mode="multicast", groups="per_dr", seed=1)
    assert low.broadcast_s == pytest.approx(bc(0)) and per.broadcast_s == pytest.approx(bc(5) + bc(0))
    fast = per.dev_dr == 5
    assert np.all(per.completion_s[fast] == pytest.approx(per.setup_s + bc(5)))
    assert np.all(per.energy_j[fast] < low.energy_j[fast])  # fast devices listen at DR5


def test_eu868_rx1_dr():
    from lbi.iot.radio import eu868_rx1_dr
    assert eu868_rx1_dr(5) == 5 and eu868_rx1_dr(5, 2) == 3 and eu868_rx1_dr(1, 3) == 0
    with pytest.raises(ValueError):
        eu868_rx1_dr(3, 6)


def test_zero_setup_frames_terminates():
    """No unicast setup frames: the setup phase ends at once instead of looping forever."""
    import numpy as np
    from lbi.iot.fleet import _unicast_schedule
    done = _unicast_schedule(0, 5, 3600.0, 10.0, np.random.default_rng(0))
    assert done.shape == (5,) and (done == 0.0).all()
