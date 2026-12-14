"""Sensitivity (tornado) analysis: the defaults reproduce the published numbers, the new optional model
parameters leave the defaults unchanged, and every output moves in the expected direction."""
import csv
import math
from dataclasses import replace
from pathlib import Path

import pytest

from experiments import sensitivity_tornado as st
from lbi.iot.fleet import DAY, HOUR, lorawan_cell
from lbi.iot.radio import EU868_MAX_APP_PAYLOAD, SX1262_RX_A, lorawan_device_energy, lorawan_eu868

RESULTS = Path(__file__).resolve().parents[1] / "results"


def _rows(name):
    with open(RESULTS / name, newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def check():
    return st.check_row()


@pytest.fixture(scope="module")
def nbytes():
    return st.update_bytes()


# --- the new optional parameters keep the defaults ------------------------------------------------
@pytest.mark.parametrize("dr", [0, 3, 5])
def test_optional_radio_parameters_default_to_the_published_model(dr):
    a = lorawan_device_energy(19_236, dr)
    b = lorawan_device_energy(19_236, dr, rx_current_a=SX1262_RX_A, max_payload=EU868_MAX_APP_PAYLOAD[dr])
    assert a == b
    assert lorawan_eu868(dr, EU868_MAX_APP_PAYLOAD[dr]).receive(12_244) == lorawan_eu868(dr).receive(12_244)


def test_optional_cell_payload_defaults_to_the_published_cell():
    a = lorawan_cell(5_000, 50, HOUR, dr=3, mode="unicast", seed=2)
    b = lorawan_cell(5_000, 50, HOUR, dr=3, mode="unicast", seed=2, max_payload=EU868_MAX_APP_PAYLOAD[3])
    assert (a.completion_s == b.completion_s).all() and a.frames_per_device == b.frames_per_device


def test_rx_current_scales_receive_energy_linearly():
    a, b = lorawan_device_energy(19_236, 0), lorawan_device_energy(19_236, 0, rx_current_a=2 * SX1262_RX_A)
    assert b["class_a_piggyback_j"] == pytest.approx(2 * a["class_a_piggyback_j"])
    assert b["class_c_j"] == pytest.approx(2 * a["class_c_j"])


# --- defaults reproduce the published baselines ---------------------------------------------------
def test_check_cycles_rebuilt_from_csv_equal_the_published_cycles(check):
    assert round(st.check_cycles_at(st.DEFAULT, check)) == int(check["cycles"])  # device_energy rounds


def test_default_check_energy_and_cpu_time_reproduce_device_energy_csv(check):
    radio = float(check["LoRaWAN EU868 DR0 (SF12)|class_a_piggyback_j"])
    cpu = float(check["nRF52840 @64 MHz|cpu_mj"]) / 1e3
    assert st.check_energy_j(st.DEFAULT, check) == pytest.approx(radio + cpu, rel=1e-12)
    assert st.check_energy_j(st.DEFAULT, check) == pytest.approx(10.2, abs=0.05)  # paper: 10.2 J
    assert st.check_cpu_ms(st.DEFAULT, check) == pytest.approx(float(check["STM32F407 @168 MHz|cpu_ms"]), rel=1e-12)


def test_default_cell_outputs_reproduce_lorawan_migration_csv(nbytes):
    pub = next(r for r in _rows("lorawan_migration.csv") if r["witness_scheme"] == "ml-dsa-44" and r["dr"] == "0"
               and r["devices"] == "1000" and r["setup_frames"] == "3" and r["redundancy"] == "0.0")
    assert nbytes == int(pub["bundle_bytes"])
    assert st.unicast_median_days(st.DEFAULT, nbytes) == pytest.approx(float(pub["unicast_median_days"]), rel=1e-12)
    assert st.multicast_hours(st.DEFAULT, nbytes) == pytest.approx(float(pub["multicast_hours"]), rel=1e-12)


def test_tornado_csv_matches_the_published_sweeps():
    """The written rows agree with the published defaults and with the existing frame-loss and
    uplink-period sweeps at the same settings (seed 1)."""
    rows = {(r["output"], r["constant"]): r for r in _rows("sensitivity_tornado.csv")}
    per = next(r for r in _rows("lorawan_per.csv") if r["dr"] == "0" and r["per"] == "0.1")
    up = {r["uplink_period_h"]: r for r in _rows("lorawan_uplink_sweep.csv") if r["bundle"] == "ml-dsa-44"
          and r["dr"] == "0"}
    f = lambda r, k: float(r[k])  # noqa: E731
    assert f(rows["unicast_median_days", "per"], "out_high") == pytest.approx(f(per, "unicast_median_days"), rel=1e-12)
    assert f(rows["multicast_hours", "per"], "out_high") == pytest.approx(f(per, "mc_hours_for_99pct"), rel=1e-12)
    for col, ph in (("out_low", "0.25"), ("out_high", "24")):
        assert f(rows["unicast_median_days", "period_h"], col) == pytest.approx(f(up[ph], "unicast_median_days"),
                                                                                 rel=1e-12)
        assert f(rows["multicast_hours", "period_h"], col) == pytest.approx(f(up[ph], "multicast_hours"), rel=1e-12)
    for (out, _), r in rows.items():
        assert f(r, "swing_pct") == pytest.approx(100 * abs(f(r, "out_high") - f(r, "out_low")) / f(r, "out_default"))


def test_radio_csv_baseline_rows_reproduce_table_iii():
    pub = {r["dr"]: r for r in _rows("lorawan_migration.csv") if r["witness_scheme"] == "ml-dsa-44"
           and r["devices"] == "1000" and r["setup_frames"] == "3" and r["redundancy"] == "0.0"}
    for r in _rows("sensitivity_radio.csv"):
        if r["constant"] == "baseline":
            p = pub[r["dr"]]
            for k in ("unicast_median_days", "unicast_last_days", "multicast_hours", "e_class_a_piggyback_j",
                      "e_class_a_dedicated_j", "e_class_c_j"):
                assert float(r[k]) == pytest.approx(float(p[k]), rel=1e-12), (r["dr"], k)


# --- monotonicity ---------------------------------------------------------------------------------
def _series(fn, x, const, values):
    return [fn(replace(st.DEFAULT, **{const: v}), x) for v in values]


def _increasing(ys):
    return all(b > a for a, b in zip(ys, ys[1:]))


@pytest.mark.parametrize("const,values", [
    ("rx_current_a", [3e-3, 4.6e-3, 10.1e-3]),
    ("voltage", [1.8, 3.3, 3.7]),
    ("per", [0.0, 0.05, 0.1]),
    ("cycles_per_block", [1000, 2500, 5029]),
    ("mldsa44_verify", [1_421_623, 2_063_096, 2_873_608]),
])
def test_check_energy_increases_with(check, const, values):
    assert _increasing(_series(st.check_energy_j, check, const, values))


def test_check_energy_decreases_with_bytes_per_frame(check):
    assert _increasing(_series(st.check_energy_j, check, "payload_b", [51, 48, 36]))


def test_check_cpu_time_monotone(check):
    assert _increasing(_series(st.check_cpu_ms, check, "cycles_per_block", [1000, 4870, 5029]))
    assert _increasing(_series(st.check_cpu_ms, check, "mldsa44_verify", [1_421_623, 2_873_608]))
    ms = _series(st.check_cpu_ms, check, "mcu_hz", [168e6, 84e6, 64e6])
    assert _increasing(ms) and ms[2] == pytest.approx(ms[0] * 168 / 64)  # time = cycles / clock


# Cell outputs on a smaller cell (fast); same functions and seeds as the experiment.
SMALL = 4_000


@pytest.mark.parametrize("fn", [st.unicast_median_days, st.multicast_hours])
def test_cell_outputs_monotone(fn):
    assert _increasing(_series(fn, SMALL, "duty", [0.10, 0.05, 0.01]))  # less duty cycle -> slower
    assert _increasing(_series(fn, SMALL, "period_h", [0.5, 1.0, 4.0]))  # rarer uplinks -> slower
    assert _increasing(_series(fn, SMALL, "payload_b", [51, 36]))  # fewer bytes per frame -> slower
    assert _increasing(_series(fn, SMALL, "per", [0.0, 0.1]))  # frame loss -> slower


def test_tornado_csv_directions():
    rows = {(r["output"], r["constant"]): r for r in _rows("sensitivity_tornado.csv")}
    up = [("check_energy_j", "rx_current_a"), ("check_energy_j", "voltage"), ("check_cpu_ms", "cycles_per_block"),
          ("unicast_median_days", "period_h"), ("multicast_hours", "period_h")]
    down = [("check_cpu_ms", "mcu_hz"), ("unicast_median_days", "duty"), ("multicast_hours", "duty"),
            ("unicast_median_days", "payload_b")]
    for k in up:
        assert float(rows[k]["out_high"]) > float(rows[k]["out_default"]) > float(rows[k]["out_low"]), k
    for k in down:
        assert float(rows[k]["out_low"]) > float(rows[k]["out_high"]), k
    # the gateway duty cycle scales delivery roughly inversely (one-server loss system)
    r = rows["unicast_median_days", "duty"]
    assert 7 < float(r["out_low"]) / float(r["out_high"]) <= 10 + 1e-9
    assert math.isfinite(float(rows["multicast_hours", "per"]["out_high"]))
