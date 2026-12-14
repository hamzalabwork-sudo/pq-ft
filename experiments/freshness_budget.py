"""Steady-state freshness budget (P6) on low-power radios: what keeping devices fresh costs.

    python -m experiments.freshness_budget

A device refuses updates once its view is older than Delta_max (Lemma 3), so it must obtain fresh
witness cosignatures at least every Delta_max. We assume a refresh every Delta_max / 2 (a margin for
delivery and loss). Two kinds of refresh:
  refresh  the log was idle: the device receives the k re-cosignatures of the checkpoint it trusts
           (``cosig_bytes_total`` of results/bundle_sizes.csv; no operator signature, no proof);
  adopt    the log grew: the device adopts the new checkpoint (``adopt_bytes``).
Clockless devices (challenge-response) receive k signatures over (checkpoint, nonce) per check
(results/freshness_nonce.csv), which is a refresh in size. Batched (kind ``clockless-batched``, batch of
1,000), the k signatures over the batch root are shared and go by multicast (Class B or C rows), and each
device also receives its own inclusion proof by piggybacked unicast; its energy is the sum of both.

Stateful (LMS) witnesses re-serve their cached cosignature, so an idle log needs a heartbeat epoch per
refresh, and a heartbeat is a new checkpoint that the device adopts: their ``refresh`` rows are priced with
the adoption bundle (``adopt_bytes``).

Per radio and receive class (device energy is an analytic model on the same radio constants as Tables IV/V;
not a measurement; LoRaWAN: EU868, RX2 at the stated DR, 10% gateway duty cycle, 100, 300 or 1,000 devices
per gateway, hourly application uplinks):
  class A    one frame after each application uplink (piggybacked): reception only. Round: the simulated
             time until the last device holds the refresh (lbi.iot.fleet.lorawan_cell, unicast, seed 1);
             ``cell_round_bound_h`` keeps the analytic lower bound devices x frames x t_frame / 0.10.
  class B    a standing multicast group for checkpoint distribution, periodicity 7 (one ping slot per
             128-s beacon period): the device tracks every beacon and opens every group slot all year
             (standing cost), plus the frames of each refresh. One broadcast per round serves the cell.
  class B-od an on-demand Class B session per refresh (TS005 McClassBSessionReq): 3 unicast setup frames per
             device, a worst-case beacon search of one beacon period, then the broadcast at the ping-slot
             periodicity whose slot period first reaches the duty-cycle gap (lbi.iot.fleet.lorawan_classb_cell;
             energy lbi.iot.radio.lorawan_classb_energy).
  class C    one Class C multicast session per round (3 setup frames per device, piggybacked, simulated): the
             device listens for the whole broadcast, frames x t_frame / 0.10.
RX2 occupancy: the share of the gateway's RX2 duty-cycle budget that the refresh traffic takes, i.e. the
gateway time it needs per round (unicast frames, setup frames and broadcast frames, each airtime / 0.10)
divided by Delta_max / 2. A Delta_max is feasible only if the round and one device's delivery fit in
Delta_max / 2 AND the occupancy is at most OCCUPANCY_BUDGET (20%), leaving the rest for acknowledgements,
MAC commands, joins, application downlinks and updates. Beacons are sent anyway and are not counted.
Other radios: airtime-based receive energy only (lower bounds), no duty-cycle limit.

Writes results/freshness_budget.csv: one row per scheme, kind, radio and class, with the energy per
device-decade and the cell feasibility at Delta_max = 1, 7 and 30 days, and the recommended Delta_max.

Two further tables (1,000 devices per gateway, LoRaWAN):
  results/freshness_sensitivity.csv  the same rows with the receive current varied (4.6 mA DC-DC default,
           5.3 mA DC-DC with boosted LNA, 10.1 mA LDO with boosted LNA) and with the host MCU awake while the
           radio receives (nRF52840, 3.3 mA at 3.0 V); every LoRaWAN energy term of this model is receive
           time x current, so the energy scales exactly. Also the receive current at which the
           recommended Delta_max would exceed 10% of the battery per decade.
  results/freshness_changing.csv     a log that changes between refreshes: every refresh is an adoption
           (``adopt`` bytes), and frames are lost independently (PER 0, 1%, 5%). Multicast rounds (B-od, C)
           carry erasure-code redundancy for 99% of devices per round (lbi.iot.fleet.redundancy_for), which
           scales their frames, energy and gateway time; unicast (A) retransmits lost frames, scaling them
           by 1 / (1 - PER). A device that misses one round is still fresh (refresh every Delta_max / 2);
           it goes stale only if it misses two consecutive rounds, so the fraction stale per round is
           (1 - delivery)^2 for multicast and 0 for unicast rounds that fit.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

from lbi.iot.fleet import lorawan_cell, lorawan_classb_cell, multicast_completion, redundancy_for
from lbi.iot.radio import (BEACON_PERIOD_S, EU868_SF, NRF52840, SX1262_RX_A, beacon_time_on_air, ble_1m,
                           ieee802154, lorawan_classb_energy, lorawan_device_energy, lorawan_eu868, nbiot_bc66,
                           ping_window_s)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DAY, YEAR = 86400.0, 365.25 * 86400.0
DECADE = 10 * YEAR
DEVICES_PER_GATEWAY = (100, 300, 1000)
DUTY, UPLINK_S = 0.10, 3600.0
OCCUPANCY_BUDGET = 0.20
BATTERY_J = 1.0 * 3600 * 3.3  # 1,000 mAh at 3.3 V = 11.88 kJ
DELTAS_D = [1 / 24, 0.25, 1, 7, 30, 90]  # Delta_max menu (days)
SCHEMES = ["ed25519", "ml-dsa-44", "falcon-512", "lms-m24_h10-w8"]
CLASSB_PERIODICITY_SLOTS_PER_BEACON = 1  # periodicity 7


def sizes() -> dict[str, dict[str, int]]:
    out = {}
    for r in csv.DictReader(open(RESULTS / "bundle_sizes.csv")):
        if r["witness_scheme"] in SCHEMES and r["witness_scheme"] not in out:
            out[r["witness_scheme"]] = {"refresh": int(r["cosig_bytes_total"]), "adopt": int(r["adopt_bytes"])}
    for s, v in out.items():
        if s.startswith("lms"):  # a heartbeat epoch is a new checkpoint: the device adopts it
            v["refresh"] = v["adopt"]
    return out


def classb_periodicity(gap_s: float) -> int:
    """The ping-slot periodicity whose slot period 0.96 * 2^k s first reaches the duty-cycle gap."""
    return next((k for k in range(8) if 0.96 * 2**k >= gap_s), 7)


def classb_standing_j_per_s(dr: int) -> float:
    """Beacon tracking plus one empty ping-slot window per beacon period, per second (J/s)."""
    p = SX1262_RX_A * 3.3
    w = ping_window_s(EU868_SF[dr])
    return (beacon_time_on_air() + CLASSB_PERIODICITY_SLOTS_PER_BEACON * w) * p / BEACON_PERIOD_S


def lora_rows(scheme: str, kind: str, nbytes: int) -> list[dict]:
    rows = []
    for dr in (0, 3, 5):
        r = lorawan_eu868(dr)
        t_frame = r.airtime(r.frame_payload)
        e = lorawan_device_energy(nbytes, dr)
        frames = e["frames"]
        gap = t_frame / DUTY
        p = SX1262_RX_A * 3.3
        kb = classb_periodicity(gap)
        for devices in DEVICES_PER_GATEWAY:
            base = {"scheme": scheme, "kind": kind, "bytes": nbytes, "radio": f"LoRaWAN DR{dr}", "devices": devices,
                    "frames": frames, "airtime_s": e["downlink_airtime_s"]}
            uni = lorawan_cell(nbytes, devices, UPLINK_S, dr=dr, mode="unicast", seed=1)
            rows.append({**base, "rx_class": "A (piggyback, unicast)", "e_refresh_j": e["class_a_piggyback_j"],
                         "standing_j_per_day": 0.0, "cell_round_h": uni.last_s / 3600,
                         "cell_round_bound_h": devices * frames * gap / 3600,
                         "gateway_h_per_round": devices * frames * gap / 3600,
                         "device_delivery_h": frames * UPLINK_S / 3600, "classb_periodicity": ""})
            rows.append({**base, "rx_class": "B (standing group, multicast)", "e_refresh_j": frames * t_frame * p,
                         "standing_j_per_day": classb_standing_j_per_s(dr) * DAY,
                         "cell_round_h": frames * max(gap, BEACON_PERIOD_S) / 3600,
                         "cell_round_bound_h": frames * max(gap, BEACON_PERIOD_S) / 3600,
                         "gateway_h_per_round": frames * gap / 3600,
                         "device_delivery_h": frames * max(gap, BEACON_PERIOD_S) / 3600, "classb_periodicity": 7})
            cb = lorawan_classb_cell(nbytes, devices, UPLINK_S, dr, kb, seed=1)
            eb = lorawan_classb_energy(dr, frames_sent=cb["sent"], slots_opened=cb["slots_opened"],
                                       beacons=cb["beacons"], setup_frames=3)
            rows.append({**base, "rx_class": "B-od (session, multicast)", "e_refresh_j": eb["class_b_j"],
                         "standing_j_per_day": 0.0, "cell_round_h": cb["done_s"] / 3600,
                         "cell_round_bound_h": cb["done_s"] / 3600,
                         "gateway_h_per_round": (3 * devices + cb["sent"]) * gap / 3600,
                         "device_delivery_h": cb["broadcast_s"] / 3600, "classb_periodicity": kb})
            mc = lorawan_cell(nbytes, devices, UPLINK_S, dr=dr, mode="multicast", seed=1)
            rows.append({**base, "rx_class": "C (session, multicast)", "e_refresh_j": e["class_c_j"],
                         "standing_j_per_day": 0.0, "cell_round_h": mc.last_s / 3600,
                         "cell_round_bound_h": (3 * devices * gap + frames * gap) / 3600,
                         "gateway_h_per_round": (3 * devices + frames) * gap / 3600,
                         "device_delivery_h": frames * gap / 3600, "classb_periodicity": ""})
    return rows


def other_rows(scheme: str, kind: str, nbytes: int) -> list[dict]:
    rows = []
    for radio in (nbiot_bc66(), ieee802154(), ble_1m()):
        rx = radio.receive(nbytes)
        rows.append({"scheme": scheme, "kind": kind, "bytes": nbytes, "radio": radio.name.split(" (")[0],
                     "devices": "", "frames": rx["frames"], "airtime_s": rx["airtime_s"],
                     "rx_class": "receive airtime only", "e_refresh_j": rx["rx_energy_mj"] / 1e3,
                     "standing_j_per_day": 0.0, "cell_round_h": "", "cell_round_bound_h": "",
                     "gateway_h_per_round": "", "device_delivery_h": "", "classb_periodicity": ""})
    return rows


def batched_rows() -> list[dict]:
    """Clockless freshness batched over 1,000 devices: shared part by multicast, proof by unicast."""
    b = next(r for r in csv.DictReader(open(RESULTS / "freshness_nonce.csv"))
             if r["variant"] == "batched" and r["batch_size"] == "1000")
    shared, uni = int(b["shared_bytes"]), int(b["unicast_bytes"])
    rows = []
    for r in lora_rows(b["witness_scheme"], "clockless-batched", shared):
        if r["rx_class"].startswith("A"):
            continue  # the shared part is a multicast: piggybacked unicast would lose the batching
        dr = int(r["radio"][-1])
        u = lorawan_device_energy(uni, dr)
        ugap = lorawan_eu868(dr).airtime(lorawan_eu868(dr).frame_payload) / DUTY
        r["bytes"] = shared + uni
        r["e_refresh_j"] += u["class_a_piggyback_j"]
        r["device_delivery_h"] += u["frames"] * UPLINK_S / 3600
        extra = r["devices"] * u["frames"] * ugap / 3600
        r["cell_round_h"] += extra
        r["cell_round_bound_h"] += extra
        r["gateway_h_per_round"] += extra
        rows.append(r)
    return rows


def decade(row: dict, delta_d: float) -> float:
    """Energy (J) per device-decade with a refresh every delta / 2."""
    n = DECADE / (delta_d * DAY / 2)
    return n * row["e_refresh_j"] + row["standing_j_per_day"] * DECADE / DAY


def occupancy(row: dict, delta_d: float) -> float | str:
    """Share of the gateway's RX2 duty-cycle budget taken by refreshes every delta / 2."""
    if row["gateway_h_per_round"] == "":
        return ""
    return row["gateway_h_per_round"] / (delta_d * 24 / 2)


def fits(row: dict, delta_d: float) -> bool:
    """A refresh round, and one device's delivery, fit in delta / 2."""
    if row["cell_round_h"] == "":
        return True
    return max(row["cell_round_h"], row["device_delivery_h"]) <= delta_d * 24 / 2


def feasible(row: dict, delta_d: float) -> bool:
    """The round fits in delta / 2 and leaves the gateway at most OCCUPANCY_BUDGET of RX2 for refreshes."""
    occ = occupancy(row, delta_d)
    return fits(row, delta_d) and (occ == "" or occ <= OCCUPANCY_BUDGET)


RX_VARIANTS = (("4.6 mA", 4.6e-3, False), ("5.3 mA", 5.3e-3, False), ("10.1 mA", 10.1e-3, False),
               ("4.6 mA + host", 4.6e-3, True), ("10.1 mA + host", 10.1e-3, True))
PERS = (0.0, 0.01, 0.05)


def energy_scale(rx_a: float, host: bool) -> float:
    """Factor on the receive energy for receive current rx_a, plus the host MCU awake while receiving."""
    p = rx_a * 3.3 + (NRF52840.current_a * NRF52840.voltage if host else 0.0)
    return p / (SX1262_RX_A * 3.3)


def recommend(row: dict, scale: float = 1.0) -> float | str:
    """Smallest Delta_max on the menu that is feasible and costs at most 10% of the battery per decade."""
    return next((d for d in DELTAS_D if feasible(row, d) and scale * decade(row, d) <= 0.10 * BATTERY_J), "")


def sensitivity(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        if r["devices"] != 1000 or r["kind"] != "refresh" or r["scheme"] not in ("ml-dsa-44", "falcon-512"):
            continue
        for label, rx_a, host in RX_VARIANTS:
            k = energy_scale(rx_a, host)
            rec = recommend(r, k)
            out.append({"scheme": r["scheme"], "radio": r["radio"], "rx_class": r["rx_class"], "devices": 1000,
                        "variant": label, "energy_scale": k, "e_refresh_j": k * r["e_refresh_j"],
                        "recommended_delta_d": rec,
                        "battery_pct_at_recommended": "" if rec == "" else 100 * k * decade(r, rec) / BATTERY_J,
                        "battery_pct_delta90d": 100 * k * decade(r, 90) / BATTERY_J})
        rec0 = r["recommended_delta_d"]
        if rec0 != "":  # receive current at which the default recommendation would reach 10% per decade
            i_star = SX1262_RX_A * 0.10 * BATTERY_J / decade(r, rec0)
            out[-1 - len(RX_VARIANTS) + 1]["rx_current_ma_at_10pct"] = 1e3 * i_star
    return out


def changing(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        if (r["devices"] != 1000 or r["kind"] != "adopt" or r["scheme"] not in ("ml-dsa-44", "falcon-512")
                or r["rx_class"].startswith("B (")):
            continue
        multicast = r["rx_class"].startswith(("B-od", "C"))
        for per in PERS:
            if multicast:
                sent, _ = redundancy_for(r["frames"], per, 0.99)
                factor = sent / r["frames"]
                delivery = multicast_completion(r["frames"], sent, per)
                stale = (1 - delivery) ** 2
            else:
                factor, delivery, stale = 1 / (1 - per), 1.0, 0.0
            x = {**r, "e_refresh_j": factor * r["e_refresh_j"],
                 "gateway_h_per_round": factor * r["gateway_h_per_round"],
                 "cell_round_h": factor * r["cell_round_h"], "device_delivery_h": factor * r["device_delivery_h"]}
            rec = recommend(x)
            out.append({"scheme": r["scheme"], "radio": r["radio"], "rx_class": r["rx_class"], "devices": 1000,
                        "kind": "adopt every round", "per": per, "frames": r["frames"],
                        "frames_sent": round(factor * r["frames"]), "round_delivery": delivery,
                        "stale_fraction_per_round": stale, "e_refresh_j": x["e_refresh_j"],
                        "recommended_delta_d": rec,
                        "battery_pct_at_recommended": "" if rec == "" else 100 * decade(x, rec) / BATTERY_J,
                        "rx2_occupancy_pct_at_recommended": "" if rec == "" else 100 * occupancy(x, rec)})
    return out


def write_csv(name: str, rows: list[dict]) -> None:
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(RESULTS / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    sz = sizes()
    rows = []
    for scheme in SCHEMES:
        if scheme not in sz:
            continue
        for kind in ("refresh", "adopt"):
            b = sz[scheme][kind]
            rows += lora_rows(scheme, kind, b) + other_rows(scheme, kind, b)
    rows += batched_rows()
    for r in rows:
        r["min_feasible_delta_d"] = next((d for d in DELTAS_D if feasible(r, d)), "")
        for d in (1, 7, 30, 90):
            r[f"decade_j_delta{d}d"] = decade(r, d)
            r[f"decade_battery_pct_delta{d}d"] = 100 * decade(r, d) / BATTERY_J
            occ = occupancy(r, d)
            r[f"rx2_occupancy_pct_delta{d}d"] = "" if occ == "" else 100 * occ
        # the smallest Delta_max on the menu that the cell can serve within the occupancy budget and that costs
        # at most 10% of the battery per decade; and the same without the occupancy budget, for comparison
        r["recommended_delta_d"] = next((d for d in DELTAS_D if feasible(r, d) and decade(r, d) <= 0.10 * BATTERY_J), "")
        r["recommended_no_occupancy_delta_d"] = next((d for d in DELTAS_D if fits(r, d)
                                                      and decade(r, d) <= 0.10 * BATTERY_J), "")
        rd = r["recommended_delta_d"]
        r["rx2_occupancy_pct_at_recommended"] = "" if rd == "" or occupancy(r, rd) == "" else 100 * occupancy(r, rd)
        if r["scheme"].startswith("lms"):  # stateful witnesses: one heartbeat epoch per refresh of an idle log
            r["lms_h10_key_years_at_recommended"] = (2**10 * float(r["recommended_delta_d"]) / 2 / 365.25
                                                     if r["recommended_delta_d"] != "" else "")
        else:
            r["lms_h10_key_years_at_recommended"] = ""
    fields = list(rows[0])
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "freshness_budget.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["kind"] == "refresh" and r["scheme"] in ("ml-dsa-44", "falcon-512") and r["devices"] in ("", 1000):
            print(f"{r['scheme']:10s} {r['radio']:16s} {r['rx_class']:30s} {r['frames']:4d} fr "
                  f"E={r['e_refresh_j']:.4f} J  round={r['cell_round_h'] if r['cell_round_h'] == '' else round(r['cell_round_h'], 1)} h  "
                  f"min Dmax={r['min_feasible_delta_d']} d  rec={r['recommended_delta_d']} d  "
                  f"decade@7d={r['decade_j_delta7d']:.0f} J ({r['decade_battery_pct_delta7d']:.1f}%)")
    print("wrote results/freshness_budget.csv")
    sens, chg = sensitivity(rows), changing(rows)
    write_csv("freshness_sensitivity.csv", sens)
    write_csv("freshness_changing.csv", chg)
    for r in sens:
        if r["scheme"] == "ml-dsa-44":
            print(f"sens {r['radio']:14s} {r['rx_class'][:8]:8s} {r['variant']:15s} rec={r['recommended_delta_d']} d "
                  f"pct@rec={r['battery_pct_at_recommended'] if r['battery_pct_at_recommended'] == '' else round(r['battery_pct_at_recommended'], 1)} "
                  f"I*={round(r['rx_current_ma_at_10pct'], 2) if 'rx_current_ma_at_10pct' in r else ''}")
    for r in chg:
        if r["scheme"] == "ml-dsa-44":
            print(f"chg {r['radio']:14s} {r['rx_class'][:8]:8s} PER {r['per']:.2f}: sent {r['frames_sent']}/{r['frames']} "
                  f"stale/round {r['stale_fraction_per_round']:.1e} rec={r['recommended_delta_d']} d "
                  f"pct={r['battery_pct_at_recommended'] if r['battery_pct_at_recommended'] == '' else round(r['battery_pct_at_recommended'], 1)} "
                  f"occ={r['rx2_occupancy_pct_at_recommended'] if r['rx2_occupancy_pct_at_recommended'] == '' else round(r['rx2_occupancy_pct_at_recommended'], 1)}")
    print("wrote results/freshness_sensitivity.csv, results/freshness_changing.csv")


if __name__ == "__main__":
    main()
