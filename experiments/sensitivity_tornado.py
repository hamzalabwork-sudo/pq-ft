"""One-at-a-time sensitivity (tornado) of four headline outputs to the constants that drive them.

    python -m experiments.sensitivity_tornado

Each output is recomputed with one constant at a low and at a high value, all others at their defaults,
with the same model functions and seeds as the published results. The defaults reproduce the published
numbers exactly (tests/test_sensitivity_tornado.py checks this against the result CSVs).

Outputs (all: ML-DSA-44 witnesses, k = 4 of n = 5, LMS M24_H10/W8 operator, EU868)
  check_energy_j       device energy of one update check: SX1262 receive of the 12,244-B check bundle at DR0,
                       Class A piggybacked (lbi.iot.radio.lorawan_device_energy), + nRF52840 CPU energy
                       (device_energy.check_cycles, expected basis; results/device_energy.csv: 10.19 J + 3.6 mJ)
  check_cpu_ms         CPU time of the same check on an STM32F407 (results/device_energy.csv: 150.2 ms)
  unicast_median_days  Class A unicast delivery of the 19,236-B trust-anchor update to a 1,000-device DR0 cell,
                       uplinks every hour, median device (lbi.iot.fleet.lorawan_cell, seed 1; Table III: 135.5 d)
  multicast_hours      Class C multicast delivery of the same update to the same cell, last device
                       (lorawan_cell, seed 1; Table III: 34.1 h). With frame loss, the redundancy for 99% of the
                       devices to complete (fleet.redundancy_for) and the last completing device, as in
                       results/lorawan_per.csv.

Constants and ranges (low, high; the default may sit at one end of its range)
  rx_current_a     SX1262 RX current. Default 4.6 mA (DC-DC, LoRa 125 kHz, SX1261/2 datasheet Table 3-5).
                   Low 3.68 mA = -20% (generic spread of a typical value); high 10.1 mA = LDO regulator with
                   boosted LNA, the highest LoRa RX current in Table 3-5.
  voltage          Radio supply voltage. Default 3.3 V (datasheet test condition). Low 3.0 V (2 x AA, the
                   nRF52840 test condition), high 3.6 V (Li-SOCl2 primary cell). The model keeps the datasheet
                   current at every voltage (E = I V t); with the DC-DC converter the battery current falls as
                   the voltage rises, so this overstates the voltage effect.
  payload_b        Bundle bytes per DR0 frame. Default 51 B = the EU868 DR0 limit, equal in the repeater-
                   compatible and the other RP002-1.0.3 table (Tables 12/13), so no higher value exists. Low:
                   unicast 36 B (each frame also carries the maximum 15 B of FOpts MAC commands); multicast 48 B
                   (the 3-B TS004 DataFragment header; multicast frames carry no MAC commands). Modelled as a
                   per-frame header (frag_header), so every frame keeps its full 51-B airtime.
  per              Frame loss rate. Default 0; high 10% (the top of Table S4's sweep). For the check energy,
                   each frame is received 1/(1 - PER) times on average (geometric retransmission at later
                   uplinks), each in full: an upper bound (a lost frame may be dropped after the preamble).
  cycles_per_block Cortex-M4 cycles per SHA-256 block. Default 4,870; range 1,000-5,029 (Table S18: optimised
                   or accelerated SHA-256 up to the upper calibration point, lbi.pq.costs).
  mldsa44_verify   ML-DSA-44 verification cycles (pqm4 benchmarks.md, read 2026-12). Default m4f 1,421,623;
                   high m4fstack 2,873,608 (the low-stack variant). No faster pqm4 variant exists (clean:
                   2,063,096), so the default is the low end.
  mcu_hz           STM32F407 clock. Default 168 MHz (its maximum, DS8626); low 64 MHz (the nRF52840's clock).
                   Time only: at a fixed cycle count the CPU energy is ~ independent of the clock.
  duty             Gateway downlink duty cycle. Default 10% (RX2, 869.525 MHz, ERC 70-03 band h1.7); low 1%
                   (bands h1.4/h1.5, the RX1 channels).
  period_h         Device uplink period. Default 1 h; range 0.25-24 h (Table S10's sweep).

Writes
  results/sensitivity_tornado.csv  one row per (output, constant)
  results/sensitivity_radio.csv    radio currents, supply voltage, payload limits and duty cycle at DR0/3/5 for the
                                   ML-DSA-44 trust-anchor update: frames, Class A piggybacked / dedicated and Class C
                                   energy; unicast / multicast delivery (simulated) where the constant affects them
  results/fig_tornado.pdf, .png    (experiments.plots.tornado)
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from experiments.device_energy import check_cycles
from lbi.iot.fleet import DAY, HOUR, lorawan_cell, redundancy_for
from lbi.iot.radio import (EU868_MAX_APP_PAYLOAD, NRF52840, STM32F407, SX1262_RX_A, SX1262_TX_A,
                           TS004_FRAG_HEADER, Platform, frag_frames, lorawan_device_energy)
from lbi.pq.costs import COSTS, SHA256_BLOCK_CYCLES_M4

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

OPERATOR, WITNESS, K = "lms-m24_h10-w8", "ml-dsa-44", 4
DEVICES, SEED, DR = 1000, 1, 0
FOPTS_MAX = 15  # FOptsLen is a 4-bit field (LoRaWAN L2): at most 15 B of MAC commands per frame
PQM4_MLDSA44_VERIFY = {"m4f": 1_421_623, "clean": 2_063_096, "m4fstack": 2_873_608}  # pqm4 benchmarks.md
SX1262_RX_LDO_BOOST_A = 10.1e-3  # SX1261/2 datasheet Table 3-5, LDO mode, boosted LNA, LoRa 125 kHz
SX1262_RX_DCDC_BOOST_A = 5.3e-3  # same table, DC-DC, boosted LNA
SX1262_TX_22DBM_MATCH_A = 90e-3  # Table 3-6: +14 dBm on the +22 dBm matching network


@dataclass(frozen=True)
class Params:
    rx_current_a: float = SX1262_RX_A
    voltage: float = 3.3
    payload_b: int = EU868_MAX_APP_PAYLOAD[DR]
    per: float = 0.0
    cycles_per_block: float = SHA256_BLOCK_CYCLES_M4
    mldsa44_verify: int = COSTS[WITNESS].verify_cycles_m4
    mcu_hz: float = STM32F407.hz
    duty: float = 0.10
    period_h: float = 1.0


DEFAULT = Params()


# --- inputs from the published result CSVs ---------------------------------------------------------
def _csv(name: str) -> list[dict]:
    with open(RESULTS / name, newline="") as f:
        return list(csv.DictReader(f))


def check_row() -> dict:
    """The published update-check row (results/device_energy.csv) for ML-DSA-44 witnesses, w=8 operator."""
    return next(r for r in _csv("device_energy.csv") if r["operator"] == OPERATOR and r["witness"] == WITNESS)


def check_bundle(row: dict) -> dict:
    """The fields of experiments.bundle_sizes.run that device_energy.check_cycles reads for a non-LMS
    witness on the published (expected operator) basis, rebuilt from the CSV rows: block counts from
    results/device_energy.csv; the operator's metered verification blocks (sha256_blocks minus
    skipop_sha256_blocks) and its checkpoint-message length from results/bundle_sizes.csv."""
    op_metered = int(row["sha256_blocks"]) - int(row["skipop_sha256_blocks"])
    b = next(r for r in _csv("bundle_sizes.csv") if r["operator_scheme"] == row["operator"]
             and r["witness_scheme"] == row["witness"] and int(r["k"]) == K)
    assert int(b["operator_verify_sha256_blocks"]) == op_metered, "device_energy.csv and bundle_sizes.csv disagree"
    return {"adopt_sha256_blocks": int(row["sha256_blocks"]), "inclusion_sha256_blocks": 0,
            "nonrevocation_sha256_blocks": 0,
            "witness_sha256_blocks_metered": int(row["witness_sha256_blocks_metered"]), "witness_scheme": WITNESS,
            "operator_verify_sha256_blocks": op_metered, "operator_scheme": row["operator"],
            "log_msg_bytes": int(b["log_msg_bytes"])}


def update_bytes() -> int:
    """The ML-DSA-44 trust-anchor update (results/lorawan_migration.csv, Table III)."""
    return int(next(r for r in _csv("lorawan_migration.csv") if r["witness_scheme"] == WITNESS)["bundle_bytes"])


# --- the four outputs -------------------------------------------------------------------------------
def _header(p: Params) -> int:
    return EU868_MAX_APP_PAYLOAD[DR] - p.payload_b


def check_cycles_at(p: Params, row: dict) -> float:
    # rounded to whole cycles, as results/device_energy.csv records them
    return round(check_cycles(check_bundle(row), K, p.cycles_per_block, op_basis="expected")
                 + K * (p.mldsa44_verify - COSTS[WITNESS].verify_cycles_m4))


def check_energy_j(p: Params, row: dict) -> float:
    e = lorawan_device_energy(int(row["bytes"]), DR, voltage=p.voltage, rx_current_a=p.rx_current_a,
                              frag_header=_header(p))["class_a_piggyback_j"] / (1 - p.per)
    return e + NRF52840.run(check_cycles_at(p, row))["cpu_energy_mj"] / 1e3


def check_cpu_ms(p: Params, row: dict) -> float:
    plat = Platform(STM32F407.name, p.mcu_hz, STM32F407.current_a, STM32F407.voltage)
    return plat.run(check_cycles_at(p, row))["cpu_s"] * 1e3


def unicast_median_days(p: Params, nbytes: int) -> float:
    return lorawan_cell(nbytes, DEVICES, p.period_h * HOUR, dr=DR, duty=p.duty, mode="unicast", seed=SEED,
                        per=p.per, frag_header=_header(p)).median_s / DAY


def multicast_hours(p: Params, nbytes: int) -> float:
    h = _header(p)
    kw = dict(dr=DR, duty=p.duty, mode="multicast", seed=SEED, frag_header=h)
    if p.per == 0:
        return lorawan_cell(nbytes, DEVICES, p.period_h * HOUR, **kw).last_s / HOUR
    frames = frag_frames(nbytes, EU868_MAX_APP_PAYLOAD[DR], h)[0] if h else math.ceil(nbytes / p.payload_b)
    _, red = redundancy_for(frames, p.per, 0.99)
    c = lorawan_cell(nbytes, DEVICES, p.period_h * HOUR, per=p.per, redundancy=red, **kw).completion_s
    return float(np.max(c[np.isfinite(c)])) / HOUR


OUTPUTS = {  # key: (label, unit, function, input)
    "check_energy_j": ("Update check: device energy (DR0, Class A)", "J", check_energy_j, "check"),
    "check_cpu_ms": ("Update check: CPU time (STM32F407)", "ms", check_cpu_ms, "check"),
    "unicast_median_days": ("Trust-anchor update: unicast, median device", "days", unicast_median_days, "update"),
    "multicast_hours": ("Trust-anchor update: Class C multicast", "h", multicast_hours, "update"),
}

# (constant, label, unit, display scale, low, high, source); payload_b low depends on the output (see SWEEPS)
CONSTANTS = {
    "rx_current_a": ("SX1262 RX current", "mA", 1e3, 0.8 * SX1262_RX_A, SX1262_RX_LDO_BOOST_A,
                     "-20% of 4.6 mA (DC-DC); 10.1 mA = LDO, boosted LNA (SX1261/2 datasheet Table 3-5)"),
    "voltage": ("Supply voltage", "V", 1.0, 3.0, 3.6,
                "3.0 V (2xAA, nRF52840 test condition); 3.6 V (Li-SOCl2 cell); constant current assumed"),
    "payload_b": ("Bytes per DR0 frame", "B", 1.0, None, EU868_MAX_APP_PAYLOAD[DR],
                  "51 B = DR0 limit in both RP002-1.0.3 tables (12, 13); low: 15 B FOpts (unicast) or "
                  "3-B TS004 header (multicast, no MAC commands)"),
    "per": ("Frame loss", "%", 1e2, 0.0, 0.10, "0-10%, the range of Table S4"),
    "cycles_per_block": ("Cycles per SHA-256 block", "cycles", 1.0, 1000, 5029,
                         "1,000 (optimised/accelerated) to 5,029 (upper calibration point, Campos et al.)"),
    "mldsa44_verify": ("ML-DSA-44 verify cycles (pqm4)", "cycles", 1.0, PQM4_MLDSA44_VERIFY["m4f"],
                       PQM4_MLDSA44_VERIFY["m4fstack"], "pqm4 benchmarks.md: m4f (default) vs m4fstack"),
    "mcu_hz": ("MCU clock (STM32F407)", "MHz", 1e-6, 64e6, 168e6,
               "64 MHz (nRF52840 clock) to 168 MHz (STM32F407 maximum, DS8626)"),
    "duty": ("Gateway duty cycle", "%", 1e2, 0.01, 0.10, "1% (ERC 70-03 h1.4/h1.5, RX1) vs 10% (h1.7, RX2)"),
    "period_h": ("Uplink period", "h", 1.0, 0.25, 24.0, "0.25-24 h, the range of Table S10"),
}
SWEEPS = {
    "check_energy_j": ["rx_current_a", "voltage", "payload_b", "per", "cycles_per_block", "mldsa44_verify"],
    "check_cpu_ms": ["cycles_per_block", "mldsa44_verify", "mcu_hz"],
    "unicast_median_days": ["duty", "payload_b", "per", "period_h"],
    "multicast_hours": ["duty", "payload_b", "per", "period_h"],
}
PAYLOAD_LOW = {"check_energy_j": 51 - FOPTS_MAX, "unicast_median_days": 51 - FOPTS_MAX,
               "multicast_hours": 51 - TS004_FRAG_HEADER}


def _pct(x: float, base: float) -> float:
    return 100.0 * (x / base - 1.0)


def tornado_rows() -> list[dict]:
    row, nbytes = check_row(), update_bytes()
    inputs = {"check": row, "update": nbytes}
    rows = []
    for out, (olabel, ounit, fn, inp) in OUTPUTS.items():
        x = inputs[inp]
        base = fn(DEFAULT, x)
        for c in SWEEPS[out]:
            label, unit, scale, lo, hi, source = CONSTANTS[c]
            if c == "payload_b":
                lo = PAYLOAD_LOW[out]
            y_lo, y_hi = fn(replace(DEFAULT, **{c: lo}), x), fn(replace(DEFAULT, **{c: hi}), x)
            rows.append({"output": out, "output_label": olabel, "output_unit": ounit, "constant": c,
                         "constant_label": label, "constant_unit": unit,
                         "default": getattr(DEFAULT, c) * scale, "low": lo * scale, "high": hi * scale,
                         "out_default": base, "out_low": y_lo, "out_high": y_hi,
                         "change_low_pct": _pct(y_lo, base), "change_high_pct": _pct(y_hi, base),
                         "swing_pct": 100.0 * abs(y_hi - y_lo) / base, "source": source})
            r = rows[-1]
            print(f"{out:20s} {c:17s} {r['low']:>10.4g} / {r['high']:<10.4g} {unit:6s}: {base:9.4g} -> "
                  f"{y_lo:9.4g} / {y_hi:<9.4g} {ounit:4s} ({r['change_low_pct']:+7.1f}% / {r['change_high_pct']:+7.1f}%,"
                  f" swing {r['swing_pct']:.1f}%)")
    return rows


# --- radio currents, voltage, payload limits and duty cycle at DR0/3/5 -------------------------------
RADIO_SETTINGS = [  # (constant, setting, lorawan_device_energy kwargs, lorawan_cell kwargs or None, notes)
    ("baseline", "defaults", {}, {}, ""),
    ("rx_current", "3.68 mA (-20%)", {"rx_current_a": 0.8 * SX1262_RX_A}, None, ""),
    ("rx_current", "5.3 mA (DC-DC, boosted LNA)", {"rx_current_a": SX1262_RX_DCDC_BOOST_A}, None, ""),
    ("rx_current", "5.52 mA (+20%)", {"rx_current_a": 1.2 * SX1262_RX_A}, None, ""),
    ("rx_current", "10.1 mA (LDO, boosted LNA)", {"rx_current_a": SX1262_RX_LDO_BOOST_A}, None, ""),
    ("tx_current", "36 mA (-20%)", {"tx_current_a": 0.8 * SX1262_TX_A}, None, ""),
    ("tx_current", "54 mA (+20%)", {"tx_current_a": 1.2 * SX1262_TX_A}, None, ""),
    ("tx_current", "90 mA (+14 dBm on the +22 dBm match)", {"tx_current_a": SX1262_TX_22DBM_MATCH_A}, None, ""),
    ("voltage", "1.8 V (datasheet minimum)", {"voltage": 1.8}, None, "constant current assumed"),
    ("voltage", "3.0 V", {"voltage": 3.0}, None, "constant current assumed"),
    ("voltage", "3.6 V", {"voltage": 3.6}, None, "constant current assumed"),
    ("voltage", "3.7 V (datasheet maximum)", {"voltage": 3.7}, None, "constant current assumed"),
    ("payload", "TS004 header (N - 3 B)", {"frag_header": TS004_FRAG_HEADER}, {"frag_header": TS004_FRAG_HEADER}, ""),
    ("payload", "15 B FOpts (N - 15 B)", {"frag_header": FOPTS_MAX}, {"frag_header": FOPTS_MAX},
     "unicast only: multicast frames carry no MAC commands, so Class C and multicast columns are blank"),
    ("payload", "not repeater-compatible (RP002 Table 13)", {"max_payload": 242}, {"max_payload": 242},
     "DR4-7 only (242 B instead of 222 B)"),
    ("duty", "1% gateway duty cycle (h1.4/h1.5)", {"duty": 0.01}, {"duty": 0.01}, ""),
]


def radio_rows() -> list[dict]:
    b = update_bytes()
    rows = []
    for dr in (0, 3, 5):
        for const, setting, ekw, ckw, note in RADIO_SETTINGS:
            if "max_payload" in ekw and dr < 4:
                continue  # the two RP002 tables agree below DR4
            e = lorawan_device_energy(b, dr, **ekw)
            n = ekw.get("max_payload", EU868_MAX_APP_PAYLOAD[dr]) - ekw.get("frag_header", 0)
            unicast_only = ekw.get("frag_header") == FOPTS_MAX
            r = {"bundle": WITNESS, "bundle_bytes": b, "dr": dr, "devices": DEVICES, "uplink_period_h": 1,
                 "constant": const, "setting": setting, "data_bytes_per_frame": n, "frames": e["frames"],
                 "e_class_a_piggyback_j": e["class_a_piggyback_j"], "e_class_a_dedicated_j": e["class_a_dedicated_j"],
                 "e_class_c_j": "" if unicast_only else e["class_c_j"],
                 "unicast_median_days": "", "unicast_last_days": "", "multicast_hours": "", "note": note}
            if ckw is not None:
                uni = lorawan_cell(b, DEVICES, HOUR, dr=dr, mode="unicast", seed=SEED, **ckw)
                r |= {"unicast_median_days": uni.median_s / DAY, "unicast_last_days": uni.last_s / DAY}
                if not unicast_only:
                    r["multicast_hours"] = lorawan_cell(b, DEVICES, HOUR, dr=dr, mode="multicast", seed=SEED,
                                                        **ckw).last_s / HOUR
            else:
                r["note"] = "delivery times do not depend on this constant" + (f"; {note}" if note else "")
            rows.append(r)
            print(f"radio DR{dr} {const:10s} {setting:42s} {n:3d} B/frame {r['frames']:3d} fr | A-piggy "
                  f"{r['e_class_a_piggyback_j']:7.2f} J A-ded {r['e_class_a_dedicated_j']:7.2f} J C {r['e_class_c_j']!s:>8.7s} | "
                  f"uni {r['unicast_median_days']!s:>7.6s} d mc {r['multicast_hours']!s:>7.6s} h")
    return rows


def write(name: str, rows: list[dict]) -> None:
    with open(RESULTS / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote results/" + name)


def main() -> None:
    rows = tornado_rows()
    write("sensitivity_tornado.csv", rows)
    write("sensitivity_radio.csv", radio_rows())
    from experiments.plots import tornado
    for p in tornado(rows):
        print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
