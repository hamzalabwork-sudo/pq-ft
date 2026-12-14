"""RQ2: can a fleet migrate to PQ trust anchors before Q-day?

    python -m experiments.fleet_migration

Writes
  results/fleet_deadline.csv      fraction of devices migrated vs lead time, per contact model
  results/fleet_deadline_q.csv    lead time to reach 99% / 99.9% of the fleet; after the nine
                                  original rows (sigma 1.5, no dormant devices; unchanged),
                                  sensitivity rows: log-normal sigma 0.5/1.0/2.0 and dormant
                                  fractions 0.1% / 1% (same seeds, so paired with the originals;
                                  inf = the quantile is never reached)
  results/fleet_deadline_seeds.csv  10 seeds per original row: mean and 95% CI (t, 9 dof) of the
                                  99% / 99.9% lead times
  results/fleet_composed.csv      LoRaWAN fleet: contact-model migration time + per-device delivery
                                  time through one gateway (see composed())
  results/lorawan_migration.csv   time for one gateway to deliver the trust-anchor bundle
  results/lorawan_commitment.csv  the same for the 767-B deadline-critical commitment delivery (119-B logged entry, index, inclusion proof)
  results/lorawan_fragmentation.csv  with / without the 3-B TS004 DataFragment header per frame
  results/lorawan_seeds.csv       seeds 1-10 of the headline cells: mean and 95% CI
  results/lorawan_per.csv         frame-loss sweep (PER 0/1/5/10%), ML-DSA-44, DR0 and DR5
  results/lorawan_uplink_sweep.csv  uplink period 0.25/1/4/24 h: ML-DSA-44 update and commitment,
                                  DR0/3/5, 1,000 devices (seed 1, as the 1-h runs; the 1-h rows reproduce them)
  results/lorawan_classb.csv      Class B multicast (ping-slot periodicity k = 0..7) against Class A
                                  (piggybacked, dedicated) and Class C: ML-DSA-44 update, 1,000 devices,
                                  DR0/3/5, uplinks every 1 h (analytic model, see lbi/iot/fleet.py and radio.py)
  results/lorawan_adr.csv         one gateway, 1,000 devices, 1 h uplinks, seed 1: devices at a mix of data rates
                                  (scenario mixes, see fleet.ADR_MIXES), RX2 at the device's DR or at DR0, and the
                                  gateway answering in RX2 only or in RX1 (1% sub-band) then RX2; ML-DSA-44 update and
                                  commitment by unicast, Class C multicast (one session at the lowest DR / one per DR).
                                  The single-DR RX2-only rows reproduce the published cells.
  results/lorawan_gateways.csv    1, 2, 4 gateways on the disc geometry of Van den Abeele et al. (fleet.disc_geometry):
                                  all devices at DR0, or ADR; same outputs. G = 1, DR0, RX2 only is the published cell.

All contact-model and cell parameters are scenario assumptions (see lbi/iot/fleet.py).

    python -m experiments.fleet_migration [--only deadline,cells,commitment,frag,seeds,per,composed,uplink,classb,adr,gateways]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
from pathlib import Path

import numpy as np

from lbi.iot.fleet import (ADR_MIXES, DAY, HOUR, ContactModel, _unicast_schedule, anchor_commitment, anchor_policy,
                           commitment_bundle, commitment_delivery,
                           lorawan_cell, lorawan_cell_ext, lorawan_classb_cell, migration_times, multicast_completion,
                           redundancy_for)
from lbi.iot.radio import (EU868_DEFAULT_CHANNEL_BANDS, EU868_MAX_APP_PAYLOAD, TS004_FRAG_HEADER, lorawan_eu868,
                           TTN_EU868_CHANNEL_BANDS, lorawan_classb_energy, lorawan_device_energy, ping_period_slots,
                           PING_SLOT_S)
from lbi.log.checkpoint import KEY_ID_LEN
from lbi.pq import lms as L
from lbi.pq.schemes import get_scheme

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

N_DEVICES = 400_000
RAMP = 14 * DAY  # staged rollout: eligibility uniform over two weeks
MEANS = [1, 7, 30]  # mean days between contacts
DISTS = ["periodic", "poisson", "lognormal"]
LEADS = np.unique(np.round(np.logspace(0, np.log10(3650), 400), 2))

N_WITNESSES = 5
OPERATOR_PK = get_scheme("lms-m24_h10-w8").pk_size  # new log-indexed LMS operator key
VENDOR_PK = get_scheme("ml-dsa-44").pk_size  # new post-quantum vendor key (C3 migrates it too)
UPDATE_SIG = 64  # the trust-anchor update itself is authenticated by the current (Ed25519) key
WITNESS_SCHEMES = ["ed25519", "falcon-512", "lms-m24_h10-w8", "ml-dsa-44", "hybrid-ed25519-ml-dsa-44",
                   "ml-dsa-65", "ml-dsa-87", "slh-dsa-sha2-128s"]


SIGMAS = [0.5, 1.0, 2.0]  # log-normal shape sensitivity (1.5 is the default)
DORMANT = [0.001, 0.005, 0.01]  # fraction of devices that never contact the update service in the horizon
T95_9 = 2.262157  # Student t, 0.975 quantile, 9 degrees of freedom (10 seeds)


def _quantiles(t: np.ndarray, dormant: float = 0.0) -> tuple[float, float]:
    """Days until at least 99% / 99.9% of the devices are migrated. With an exact dormant fraction, a
    target equal to the reachable fraction 1 - dormant is met when the last reachable device migrates
    (the largest finite time); a larger target is never met (inf)."""
    out = []
    for q in (0.99, 0.999):
        reach = 1 - dormant
        if q > reach + 1e-12:
            v = np.inf
        elif q > reach - 1e-12:
            v = np.max(t[np.isfinite(t)])
        else:
            v = np.quantile(t, q)
        out.append(float(v) / DAY if np.isfinite(v) else float("inf"))
    return out[0], out[1]


def deadline() -> tuple[list[dict], list[dict]]:
    curve, quant = [], []
    for dist in DISTS:
        for m in MEANS:
            t = migration_times(ContactModel(dist, m * DAY), N_DEVICES, RAMP, seed=100 * DISTS.index(dist) + m)
            for lead in LEADS:
                curve.append({"dist": dist, "mean_days": m, "lead_days": lead,
                              "migrated": float(np.mean(t <= lead * DAY))})
            q99, q999 = np.quantile(t, [0.99, 0.999]) / DAY
            quant.append({"dist": dist, "mean_days": m, "ramp_days": RAMP / DAY,
                          "lead_99_days": q99, "lead_999_days": q999, "devices": N_DEVICES,
                          "sigma": 1.5 if dist == "lognormal" else "", "dormant": 0.0})
            print(f"{dist:9s} mean {m:2d} d: 99% after {q99:7.1f} d, 99.9% after {q999:7.1f} d")
    # sensitivity (appended; the rows above are unchanged)
    for sigma in SIGMAS:
        for m in MEANS:
            t = migration_times(ContactModel("lognormal", m * DAY, sigma), N_DEVICES, RAMP,
                                seed=100 * DISTS.index("lognormal") + m)
            q99, q999 = _quantiles(t)
            quant.append({"dist": "lognormal", "mean_days": m, "ramp_days": RAMP / DAY, "lead_99_days": q99,
                          "lead_999_days": q999, "devices": N_DEVICES, "sigma": sigma, "dormant": 0.0})
            print(f"lognormal sigma {sigma} mean {m:2d} d: 99% after {q99:9.1f} d, 99.9% after {q999:9.1f} d")
    for dormant in DORMANT:
        for dist in DISTS:
            for m in MEANS:
                t = migration_times(ContactModel(dist, m * DAY), N_DEVICES, RAMP, dormant=dormant,
                                    seed=100 * DISTS.index(dist) + m)
                q99, q999 = _quantiles(t, dormant)
                quant.append({"dist": dist, "mean_days": m, "ramp_days": RAMP / DAY, "lead_99_days": q99,
                              "lead_999_days": q999, "devices": N_DEVICES,
                              "sigma": 1.5 if dist == "lognormal" else "", "dormant": dormant})
                print(f"{dist:9s} dormant {dormant} mean {m:2d} d: 99% after {q99:9.1f} d, 99.9% after {q999:9.1f} d")
    return curve, quant


def deadline_seeds(n_seeds: int = 10) -> list[dict]:
    """Seed j = 0 is the published run; j = 1..9 add 10,000*j to the seed."""
    rows = []
    for dist in DISTS:
        for m in MEANS:
            q = np.array([np.quantile(migration_times(ContactModel(dist, m * DAY), N_DEVICES, RAMP,
                                                      seed=100 * DISTS.index(dist) + m + 10_000 * j),
                                      [0.99, 0.999]) / DAY for j in range(n_seeds)])
            mean, sd = q.mean(axis=0), q.std(axis=0, ddof=1)
            rows.append({"dist": dist, "mean_days": m, "sigma": 1.5 if dist == "lognormal" else "",
                         "seeds": n_seeds, "devices": N_DEVICES,
                         "lead_99_mean": mean[0], "lead_99_ci95": T95_9 * sd[0] / math.sqrt(n_seeds),
                         "lead_99_min": q[:, 0].min(), "lead_99_max": q[:, 0].max(),
                         "lead_999_mean": mean[1], "lead_999_ci95": T95_9 * sd[1] / math.sqrt(n_seeds),
                         "lead_999_min": q[:, 1].min(), "lead_999_max": q[:, 1].max()})
            print(f"seeds {dist:9s} mean {m:2d}: 99% {mean[0]:.1f} +- {rows[-1]['lead_99_ci95']:.1f} d, "
                  f"99.9% {mean[1]:.1f} +- {rows[-1]['lead_999_ci95']:.1f} d")
    return rows


def bundle_bytes() -> dict[str, int]:
    adopt = {r["witness_scheme"]: int(r["adopt_bytes"])
             for r in csv.DictReader(open(RESULTS / "bundle_sizes.csv"))}
    return {w: N_WITNESSES * get_scheme(w).pk_size + OPERATOR_PK + VENDOR_PK + UPDATE_SIG + adopt[w]
            for w in WITNESS_SCHEMES}


def cells() -> list[dict]:
    rows = []
    for w, b in bundle_bytes().items():
        for dr in (0, 3, 5):
            for devices in (100, 1000):
                uni = lorawan_cell(b, devices, HOUR, dr=dr, mode="unicast", seed=1)
                for red in (0.0, 0.25):
                    for setup in (3, 10):
                        if (red, setup) != (0.0, 3) and (devices != 1000 or w != "ml-dsa-44"):
                            continue  # sensitivity only for the headline configuration
                        mc = lorawan_cell(b, devices, HOUR, dr=dr, mode="multicast", seed=1, redundancy=red,
                                          setup_frames=setup)
                        e = lorawan_device_energy(b, dr, redundancy=red, setup_frames=setup)
                        rows.append({"witness_scheme": w, "bundle_bytes": b, "dr": dr, "devices": devices,
                                     "uplink_period_h": 1, "frames": uni.frames_per_device,
                                     "frame_airtime_s": uni.frame_airtime_s,
                                     "unicast_median_days": uni.median_s / DAY, "unicast_last_days": uni.last_s / DAY,
                                     "redundancy": red, "setup_frames": setup,
                                     "multicast_hours": mc.last_s / HOUR,
                                     "e_class_a_piggyback_j": e["class_a_piggyback_j"],
                                     "e_class_a_dedicated_j": e["class_a_dedicated_j"],
                                     "class_a_dedicated_min_hours": e["class_a_dedicated_min_hours"],
                                     "e_class_c_j": e["class_c_j"]})
                        print(f"{w:26s} {b:6,} B DR{dr} D={devices:4d} red={red} setup={setup}: unicast median "
                              f"{uni.median_s/DAY:6.1f} d, last {uni.last_s/DAY:6.1f} d; multicast "
                              f"{mc.last_s/HOUR:6.1f} h | E: A-piggy {e['class_a_piggyback_j']:.2f} J, "
                              f"A-ded {e['class_a_dedicated_j']:.2f} J, C {e['class_c_j']:.2f} J")
    return rows


# --- deadline-critical commitment bundle ------------------------------------------------------
VENDOR_SCHEME = "ml-dsa-44"
OPERATOR_LMS, OPERATOR_OTS = "LMS_SHA256_M24_H10", "LMOTS_SHA256_N24_W8"


COMMIT_LOG_SIZE = 1 << 20


def commitment_entry_bytes(witness_scheme: str = "ml-dsa-44") -> bytes:
    """A real logged commitment entry: size-exact stand-in public keys (their values do not affect
    the size) and a real Ed25519 signature by the current key."""
    def stand_in(tag: str, n: int) -> bytes:
        return hashlib.shake_256(tag.encode()).digest(n)
    wpks = [stand_in(f"witness-{i}", get_scheme(witness_scheme).pk_size) for i in range(N_WITNESSES)]
    policy = anchor_policy(4, N_WITNESSES, witness_scheme, L.lms_params(OPERATOR_LMS).typecode,
                           L.lmots_params(OPERATOR_OTS).typecode, VENDOR_SCHEME)
    digest = anchor_commitment(policy, wpks, stand_in("operator", OPERATOR_PK), stand_in("vendor", VENDOR_PK))
    ed = get_scheme("ed25519")
    kp = ed.keygen(b"current-update-key")
    out = commitment_bundle(1000, policy, digest, hashlib.sha256(kp.pk).digest()[:KEY_ID_LEN],
                            lambda body: ed.sign(kp.sk, body))
    assert ed.verify(kp.pk, out[:-64 - KEY_ID_LEN], out[-64:])
    return out


def commitment_bytes(witness_scheme: str = "ml-dsa-44") -> bytes:
    """The deadline-critical delivery: the logged entry, its leaf index and its inclusion proof in a
    2^20-entry log (20 sibling hashes). The checkpoint the proof is checked against comes with the
    routine refresh and is not counted here."""
    depth = (COMMIT_LOG_SIZE - 1).bit_length()
    proof = [hashlib.sha256(b"sibling%d" % i).digest() for i in range(depth)]
    return commitment_delivery(commitment_entry_bytes(witness_scheme), COMMIT_LOG_SIZE - 1, proof)


def cell_row(label: str, b: int, dr: int, devices: int, *, seed: int = 1, frag_header: int = 0,
             redundancy: float = 0.0, setup: int = 3) -> dict:
    uni = lorawan_cell(b, devices, HOUR, dr=dr, mode="unicast", seed=seed, frag_header=frag_header)
    mc = lorawan_cell(b, devices, HOUR, dr=dr, mode="multicast", seed=seed, redundancy=redundancy,
                      setup_frames=setup, frag_header=frag_header)
    e = lorawan_device_energy(b, dr, redundancy=redundancy, setup_frames=setup, frag_header=frag_header)
    return {"bundle": label, "bundle_bytes": b, "dr": dr, "devices": devices, "uplink_period_h": 1,
            "frag_header_bytes": frag_header, "data_bytes_per_frame": EU868_MAX_APP_PAYLOAD[dr] - frag_header,
            "frames": uni.frames_per_device, "frame_airtime_s": uni.frame_airtime_s,
            "unicast_median_days": uni.median_s / DAY, "unicast_last_days": uni.last_s / DAY,
            "unicast_median_hours": uni.median_s / HOUR, "unicast_last_hours": uni.last_s / HOUR,
            "redundancy": redundancy, "setup_frames": setup, "multicast_hours": mc.last_s / HOUR,
            "e_class_a_piggyback_j": e["class_a_piggyback_j"], "e_class_a_dedicated_j": e["class_a_dedicated_j"],
            "class_a_dedicated_min_hours": e["class_a_dedicated_min_hours"], "e_class_c_j": e["class_c_j"]}


def commitment_cells() -> list[dict]:
    rows = []
    cb = len(commitment_bytes())
    for dr in (0, 3, 5):
        for devices in (100, 1000):
            for setup in (3, 1):
                r = cell_row("commitment", cb, dr, devices, setup=setup)
                rows.append(r)
                print(f"commitment {cb} B DR{dr} D={devices:4d} setup={setup}: unicast median "
                      f"{r['unicast_median_hours']:.2f} h, last {r['unicast_last_hours']:.2f} h; multicast "
                      f"{r['multicast_hours']:.2f} h")
    return rows


def frag_cells() -> list[dict]:
    rows = []
    sizes = bundle_bytes()
    for label, b in [("ml-dsa-44", sizes["ml-dsa-44"]), ("ed25519", sizes["ed25519"]),
                     ("commitment", len(commitment_bytes()))]:
        for dr in (0, 3, 5):
            for devices in (100, 1000):
                for fh in (0, TS004_FRAG_HEADER):
                    r = cell_row(label, b, dr, devices, frag_header=fh)
                    rows.append(r)
                    print(f"frag {label:10s} {b:6,} B DR{dr} D={devices:4d} hdr={fh}: {r['frames']} frames, unicast "
                          f"median {r['unicast_median_days']:.2f} d, last {r['unicast_last_days']:.2f} d; "
                          f"multicast {r['multicast_hours']:.2f} h")
    return rows


def _ci(xs: list[float]) -> tuple[float, float]:
    a = np.array(xs)
    return float(a.mean()), float(T95_9 * a.std(ddof=1) / math.sqrt(len(a)))


def seed_cells(seeds: range = range(1, 11)) -> list[dict]:
    rows = []
    sizes = bundle_bytes()
    for w in ("ed25519", "ml-dsa-44"):
        for dr in (0, 3, 5):
            med, last, mc = [], [], []
            for s in seeds:
                uni = lorawan_cell(sizes[w], 1000, HOUR, dr=dr, mode="unicast", seed=s)
                m = lorawan_cell(sizes[w], 1000, HOUR, dr=dr, mode="multicast", seed=s)
                med.append(uni.median_s / DAY)
                last.append(uni.last_s / DAY)
                mc.append(m.last_s / HOUR)
            row = {"witness_scheme": w, "bundle_bytes": sizes[w], "dr": dr, "devices": 1000, "seeds": len(seeds)}
            for name, xs in (("unicast_median_days", med), ("unicast_last_days", last), ("multicast_hours", mc)):
                mean, ci = _ci(xs)
                row |= {f"{name}_mean": mean, f"{name}_ci95": ci, f"{name}_min": min(xs), f"{name}_max": max(xs)}
            rows.append(row)
            print(f"seeds {w:10s} DR{dr}: unicast median {row['unicast_median_days_mean']:.2f} +- "
                  f"{row['unicast_median_days_ci95']:.2f} d, last {row['unicast_last_days_mean']:.2f} +- "
                  f"{row['unicast_last_days_ci95']:.2f} d, multicast {row['multicast_hours_mean']:.2f} +- "
                  f"{row['multicast_hours_ci95']:.2f} h")
    return rows


PERS = [0.0, 0.01, 0.05, 0.10]


def per_cells() -> list[dict]:
    """Frame loss: unicast retransmits lost frames; multicast with an ideal erasure code."""
    rows = []
    b = bundle_bytes()["ml-dsa-44"]
    for dr in (0, 5):
        for per in PERS:
            uni = lorawan_cell(b, 1000, HOUR, dr=dr, mode="unicast", seed=1, per=per)
            frames = uni.frames_per_device
            sent99, red99 = redundancy_for(frames, per, 0.99)
            mc0 = lorawan_cell(b, 1000, HOUR, dr=dr, mode="multicast", seed=1, per=per, redundancy=0.0)
            mc25 = lorawan_cell(b, 1000, HOUR, dr=dr, mode="multicast", seed=1, per=per, redundancy=0.25)
            mc99 = lorawan_cell(b, 1000, HOUR, dr=dr, mode="multicast", seed=1, per=per, redundancy=red99)
            e99 = lorawan_device_energy(b, dr, redundancy=red99)
            rows.append({"witness_scheme": "ml-dsa-44", "bundle_bytes": b, "dr": dr, "devices": 1000, "per": per,
                         "frames": frames, "unicast_median_days": uni.median_s / DAY,
                         "unicast_last_days": uni.last_s / DAY,
                         "mc_complete_p_red0": multicast_completion(frames, frames, per),
                         "mc_complete_p_red25": multicast_completion(frames, math.ceil(frames * 1.25), per),
                         "mc_complete_sim_red0": mc0.fraction_done, "mc_complete_sim_red25": mc25.fraction_done,
                         "mc_hours_red25": mc25.last_s / HOUR if mc25.fraction_done == 1 else
                         float(np.max(mc25.completion_s[np.isfinite(mc25.completion_s)])) / HOUR,
                         "mc_frames_for_99pct": sent99, "mc_redundancy_for_99pct": red99,
                         "mc_hours_for_99pct": float(np.max(mc99.completion_s[np.isfinite(mc99.completion_s)])) / HOUR,
                         "mc_complete_sim_for_99pct": mc99.fraction_done,
                         "e_class_c_j_for_99pct": e99["class_c_j"]})
            r = rows[-1]
            print(f"PER {per:.2f} DR{dr}: unicast median {r['unicast_median_days']:.2f} d, last "
                  f"{r['unicast_last_days']:.2f} d; multicast complete p(red0) {r['mc_complete_p_red0']:.4f}, "
                  f"p(red25) {r['mc_complete_p_red25']:.4f}; 99% needs {sent99} frames (red {red99:.3f}), "
                  f"{r['mc_hours_for_99pct']:.2f} h")
    return rows


def commitment_per() -> list[dict]:
    """The logged commitment (16 frames at DR0) under independent frame loss: the probability that an
    unprotected broadcast arrives intact, the broadcast frames an ideal erasure code needs for 99% and
    99.9% of devices, and unicast with retransmission (the simulator retransmits lost frames)."""
    rows = []
    b = len(commitment_bytes())
    for dr in (0, 3, 5):
        for per in PERS:
            uni = lorawan_cell(b, 1000, HOUR, dr=dr, mode="unicast", seed=1, per=per)
            frames = uni.frames_per_device
            s99, r99 = redundancy_for(frames, per, 0.99)
            s999, r999 = redundancy_for(frames, per, 0.999)
            mc = lorawan_cell(b, 1000, HOUR, dr=dr, mode="multicast", seed=1, per=per, redundancy=r999)
            rows.append({"bundle": "commitment", "bundle_bytes": b, "dr": dr, "devices": 1000, "per": per,
                         "frames": frames, "p_intact_unprotected": (1 - per) ** frames,
                         "frames_for_99pct": s99, "frames_for_999pct": s999,
                         "mc_complete_sim_for_999pct": mc.fraction_done,
                         "mc_hours_for_999pct": float(np.max(mc.completion_s[np.isfinite(mc.completion_s)])) / HOUR,
                         "unicast_median_h": uni.median_s / HOUR, "unicast_last_h": uni.last_s / HOUR})
            r = rows[-1]
            print(f"commitment PER {per:.2f} DR{dr}: {frames} frames intact w.p. {r['p_intact_unprotected']:.3f}; "
                  f"99% needs {s99}, 99.9% needs {s999} frames; multicast {r['mc_hours_for_999pct']:.1f} h; "
                  f"unicast last {r['unicast_last_h']:.1f} h")
    return rows


SESSION_CADENCES_D = (0, 7)  # 0: back-to-back sessions


def _next_session(t: np.ndarray, period: float) -> np.ndarray:
    """Start of the first session at or after t, for sessions starting at 0, period, 2*period, ..."""
    return np.ceil(t / period) * period


def composed() -> list[dict]:
    """Lead time for a LoRaWAN fleet. A device becomes reachable at its contact-model migration
    time T (same seeds as fleet_deadline_q.csv) and from then on needs D, its delivery time through
    one gateway: D is drawn (with replacement, independently of T) from the per-device unicast
    completion times of a simulated 1,000-device cell (seed 1). The cell is simulated with all
    devices starting together, so D is pessimistic for a staggered rollout. Multicast: T + the
    cell's multicast completion time (all devices of a session finish together)."""
    rows = []
    sizes = {"ml-dsa-44": bundle_bytes()["ml-dsa-44"], "commitment": len(commitment_bytes())}
    cells = {}
    for label, b in sizes.items():
        for dr in (0, 3, 5):
            cells[label, dr] = (lorawan_cell(b, 1000, HOUR, dr=dr, mode="unicast", seed=1).completion_s,
                                lorawan_cell(b, 1000, HOUR, dr=dr, mode="multicast", seed=1).last_s)
    for dist in DISTS:
        for m in MEANS:
            seed = 100 * DISTS.index(dist) + m
            t = migration_times(ContactModel(dist, m * DAY), N_DEVICES, RAMP, seed=seed)
            c99, c999 = np.quantile(t, [0.99, 0.999]) / DAY
            rng = np.random.default_rng(seed + 555)
            for (label, dr), (uni, mc) in cells.items():
                tu = t + rng.choice(uni, size=t.size, replace=True)
                u99, u999 = np.quantile(tu, [0.99, 0.999]) / DAY
                row = {"dist": dist, "mean_days": m, "sigma": 1.5 if dist == "lognormal" else "",
                       "bundle": label, "bundle_bytes": sizes[label], "dr": dr, "cell_devices": 1000,
                       "lead_99_contact_days": c99, "lead_999_contact_days": c999,
                       "lead_99_unicast_days": u99, "lead_999_unicast_days": u999,
                       "lead_99_multicast_days": c99 + mc / DAY, "lead_999_multicast_days": c999 + mc / DAY}
                # scheduled sessions: a device reachable at T joins the next session, which starts every
                # max(cadence, session length) and lasts the whole cell's session (conservative for the
                # smaller groups of late arrivals); it is assumed to stay reachable once it has made contact
                for cad in SESSION_CADENCES_D:
                    period = max(cad * DAY, mc)
                    ts = _next_session(t, period) + mc
                    s99, s999 = np.quantile(ts, [0.99, 0.999]) / DAY
                    row[f"lead_99_mc_sched{cad}d_days"], row[f"lead_999_mc_sched{cad}d_days"] = s99, s999
                rows.append(row)
                print(f"composed {dist:9s} mean {m:2d} {label:10s} DR{dr}: 99% {c99:.1f} -> {u99:.1f} d (unicast), "
                      f"99.9% {c999:.1f} -> {u999:.1f} d")
    return rows


UPLINK_PERIODS_H = [0.25, 1, 4, 24]


def uplink_sweep() -> list[dict]:
    """Uplink-period sweep (simulation, same method and seed as the 1-h cells). loss_system_days: the
    one-server loss-system approximation frames * (P + D * airtime/duty) for the unicast median (a mean
    rate; close for many frames per device, loose for the 1-3-frame commitment)."""
    rows = []
    sizes = {"ml-dsa-44": bundle_bytes()["ml-dsa-44"], "commitment": len(commitment_bytes())}
    for label, b in sizes.items():
        for dr in (0, 3, 5):
            for ph in UPLINK_PERIODS_H:
                p = ph * HOUR
                uni = lorawan_cell(b, 1000, p, dr=dr, mode="unicast", seed=1)
                mc = lorawan_cell(b, 1000, p, dr=dr, mode="multicast", seed=1)
                gap = uni.frame_airtime_s / 0.10
                broadcast = uni.frames_per_device * gap
                rows.append({"bundle": label, "bundle_bytes": b, "dr": dr, "devices": 1000, "uplink_period_h": ph,
                             "frames": uni.frames_per_device, "frame_airtime_s": uni.frame_airtime_s,
                             "unicast_median_days": uni.median_s / DAY, "unicast_last_days": uni.last_s / DAY,
                             "unicast_median_hours": uni.median_s / HOUR, "unicast_last_hours": uni.last_s / HOUR,
                             "loss_system_days": uni.frames_per_device * (p + 1000 * gap) / DAY,
                             "setup_frames": 3, "multicast_setup_hours": (mc.last_s - broadcast) / HOUR,
                             "multicast_broadcast_hours": broadcast / HOUR, "multicast_hours": mc.last_s / HOUR})
                r = rows[-1]
                print(f"uplink {label:10s} DR{dr} P={ph:5.2f} h: unicast median {r['unicast_median_days']:7.2f} d, "
                      f"last {r['unicast_last_days']:7.2f} d (loss system {r['loss_system_days']:7.2f} d); multicast "
                      f"{r['multicast_hours']:7.2f} h (setup {r['multicast_setup_hours']:.2f} h)")
    return rows


CLASSB_K = range(8)
RX_ERROR_SENS = 0.010  # s, clock-error sensitivity of the ping-slot window (LoRaMac-node window formula)


def classb_cells() -> list[dict]:
    """Class B multicast against Class A (piggybacked, dedicated) and Class C for the ML-DSA-44 update.
    Analytic model (lbi.iot.fleet.lorawan_classb_cell, lbi.iot.radio.lorawan_classb_energy); not measured."""
    rows = []
    b = bundle_bytes()["ml-dsa-44"]
    for dr in (0, 3, 5):
        uni = lorawan_cell(b, 1000, HOUR, dr=dr, mode="unicast", seed=1)
        mc = lorawan_cell(b, 1000, HOUR, dr=dr, mode="multicast", seed=1)
        e = lorawan_device_energy(b, dr)
        gap = uni.frame_airtime_s / 0.10
        base = {"bundle": "ml-dsa-44", "bundle_bytes": b, "dr": dr, "devices": 1000, "uplink_period_h": 1,
                "frames": uni.frames_per_device, "frame_airtime_s": uni.frame_airtime_s}
        blank = {"periodicity": "", "ping_period_s": "", "setup_hours": "", "broadcast_hours": "",
                 "delivery_median_hours": "", "delivery_last_hours": "", "per_device_min_hours": "",
                 "slots_opened": "", "beacons": "", "e_frames_j": "", "e_idle_slots_j": "", "e_beacons_j": "",
                 "e_setup_j": "", "e_beacon_search_j": "", "energy_j": "", "energy_j_no_search": "",
                 "energy_j_rxerr10ms": "", "class_c_over_this": ""}
        rows.append(base | blank | {"mode": "class_a_piggyback", "delivery_median_hours": uni.median_s / HOUR,
                                    "delivery_last_hours": uni.last_s / HOUR, "energy_j": e["class_a_piggyback_j"]})
        rows.append(base | blank | {"mode": "class_a_dedicated", "per_device_min_hours": e["class_a_dedicated_min_hours"],
                                    "energy_j": e["class_a_dedicated_j"]})
        setup_c = mc.last_s - uni.frames_per_device * gap
        rows.append(base | blank | {"mode": "class_c", "setup_hours": setup_c / HOUR,
                                    "broadcast_hours": uni.frames_per_device * gap / HOUR,
                                    "delivery_median_hours": mc.last_s / HOUR, "delivery_last_hours": mc.last_s / HOUR,
                                    "energy_j": e["class_c_j"]})
        for k in CLASSB_K:
            c = lorawan_classb_cell(b, 1000, HOUR, dr, k, seed=1)
            eb = lorawan_classb_energy(dr, frames_sent=c["sent"], slots_opened=c["slots_opened"], beacons=c["beacons"])
            eb10 = lorawan_classb_energy(dr, frames_sent=c["sent"], slots_opened=c["slots_opened"],
                                         beacons=c["beacons"], rx_error_s=RX_ERROR_SENS)
            rows.append(base | blank | {
                "mode": "class_b", "periodicity": k, "ping_period_s": ping_period_slots(k) * PING_SLOT_S,
                "setup_hours": c["setup_s"] / HOUR, "broadcast_hours": c["broadcast_s"] / HOUR,
                "delivery_median_hours": c["done_s"] / HOUR, "delivery_last_hours": c["done_s"] / HOUR,
                "slots_opened": c["slots_opened"], "beacons": c["beacons"],
                **{x: eb[x] for x in ("e_frames_j", "e_idle_slots_j", "e_beacons_j", "e_setup_j", "e_beacon_search_j")},
                "energy_j": eb["class_b_j"], "energy_j_no_search": eb["class_b_j"] - eb["e_beacon_search_j"],
                "energy_j_rxerr10ms": eb10["class_b_j"], "class_c_over_this": e["class_c_j"] / eb["class_b_j"]})
        for r in rows[-11:]:
            print(f"classB DR{dr} {r['mode']:18s} k={r['periodicity']!s:1s}: last {r['delivery_last_hours'] or 0:8.2f} h, "
                  f"E {r['energy_j']:7.2f} J")
    return rows


def _dr_counts(drs: np.ndarray) -> str:
    c = np.bincount(drs, minlength=6)
    return ";".join(f"DR{d}:{int(c[d])}" for d in range(5, -1, -1) if c[d])


def ext_row(scenario: dict, *, devices: int = 1000, seed: int = 1, **cfg) -> dict:
    """One cell of lbi.iot.fleet.lorawan_cell_ext (simulation): the ML-DSA-44 update by Class A unicast,
    the 767-B commitment delivery by unicast, and Class C multicast with one session at the lowest DR and with one
    session per DR (setup simulated; broadcast analytic, see lbi/iot/fleet.py, B2)."""
    b, cb = bundle_bytes()["ml-dsa-44"], len(commitment_bytes())
    uni = lorawan_cell_ext(b, devices, HOUR, mode="unicast", seed=seed, **cfg)
    com = lorawan_cell_ext(cb, devices, HOUR, mode="unicast", seed=seed, **cfg)
    low = lorawan_cell_ext(b, devices, HOUR, mode="multicast", groups="lowest", seed=seed, **cfg)
    per = lorawan_cell_ext(b, devices, HOUR, mode="multicast", groups="per_dr", seed=seed, **cfg)
    rx2 = cfg.get("rx2_dr")
    row = scenario | {
        "kind": "simulated (unicast, multicast setup); analytic (multicast broadcast)",
        "gateways": cfg.get("gateways", 1), "rx2_dr": "device" if rx2 is None else rx2,
        "windows": "+".join(cfg.get("windows", ("rx2",))), "rx1_dr_offset": cfg.get("rx1_dr_offset", 0),
        "channels": len(cfg.get("channel_bands") or EU868_DEFAULT_CHANNEL_BANDS),
        "devices": devices, "uplink_period_h": 1, "seed": seed, "dr_counts": _dr_counts(uni.dev_dr),
        "mean_gateways_hearing": float(uni.n_heard.mean()), "heard_by_2plus": float(np.mean(uni.n_heard >= 2)),
        "update_bytes": b, "update_frames_sent": uni.frames, "update_rx1_share": uni.rx1_share,
        "update_unicast_median_days": uni.median_s / DAY, "update_unicast_last_days": uni.last_s / DAY,
        "update_e_piggy_median_j": float(np.median(uni.energy_j)), "update_e_piggy_min_j": float(uni.energy_j.min()),
        "update_e_piggy_max_j": float(uni.energy_j.max()),
        "commit_bytes": cb, "commit_rx1_share": com.rx1_share, "commit_unicast_median_hours": com.median_s / HOUR,
        "commit_unicast_last_hours": com.last_s / HOUR, "commit_e_piggy_median_j": float(np.median(com.energy_j)),
        "mc_setup_hours": low.setup_s / HOUR, "mc_setup_rx1_share": low.rx1_share,
        "mc_lowest_dr": int(low.dev_dr.min()), "mc_lowest_broadcast_hours": low.broadcast_s / HOUR,
        "mc_lowest_hours": low.last_s / HOUR, "mc_lowest_e_c_median_j": float(np.median(low.energy_j)),
        "mc_perdr_broadcast_hours": per.broadcast_s / HOUR, "mc_perdr_median_hours": per.median_s / HOUR,
        "mc_perdr_last_hours": per.last_s / HOUR, "mc_perdr_e_c_median_j": float(np.median(per.energy_j)),
        "mc_perdr_e_c_max_j": float(per.energy_j.max())}
    print(f"{scenario} G={row['gateways']} RX2={row['rx2_dr']} {row['windows']:8s} ch={row['channels']}: "
          f"[{row['dr_counts']}] heard {row['mean_gateways_hearing']:.2f} | update median "
          f"{row['update_unicast_median_days']:.2f} d, last {row['update_unicast_last_days']:.2f} d (RX1 "
          f"{row['update_rx1_share']:.1%}), E {row['update_e_piggy_median_j']:.2f} J | commitment last "
          f"{row['commit_unicast_last_hours']:.2f} h | mc setup {row['mc_setup_hours']:.2f} h, lowest DR"
          f"{row['mc_lowest_dr']} {row['mc_lowest_hours']:.2f} h, per-DR {row['mc_perdr_last_hours']:.2f} h")
    return row


def adr_cells() -> list[dict]:
    """Data-rate mix and RX1 on one gateway (lorawan_adr.csv). The single-DR rows with RX2 at the
    device's DR and windows = rx2 are the published cells (DR0/3/5 of Table lorawan)."""
    rows = []
    for dr in (0, 3, 5):
        for win in (("rx2",), ("rx1", "rx2")):
            rows.append(ext_row({"mix": f"all DR{dr}"}, dr=dr, windows=win))
    rows.append(ext_row({"mix": "all DR0"}, dr=0, windows=("rx1", "rx2"), channel_bands=TTN_EU868_CHANNEL_BANDS))
    for name, mix in ADR_MIXES.items():
        for rx2 in (None, 0):
            for win in (("rx2",), ("rx1", "rx2")):
                rows.append(ext_row({"mix": name}, dr_mix=mix, rx2_dr=rx2, windows=win))
    return rows


def gateway_cells() -> list[dict]:
    """1, 2 and 4 gateways on the disc geometry (lorawan_gateways.csv): every device at DR0 (SF12), or
    ADR on the geometry; RX2 only or RX1 + RX2. G = 1 at DR0 with RX2 only is the published cell."""
    rows = []
    for g in (1, 2, 4):
        for win in (("rx2",), ("rx1", "rx2")):
            rows.append(ext_row({"mix": "all DR0"}, gateways=g, dr=0, windows=win))
        for rx2 in (None, 0):
            for win in (("rx2",), ("rx1", "rx2")):
                rows.append(ext_row({"mix": "ADR (disc)"}, gateways=g, adr_geometry=True, rx2_dr=rx2, windows=win))
    return rows


def write(name: str, rows: list[dict]) -> None:
    with open(RESULTS / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote results/" + name)


def frozen_cells() -> list[dict]:
    """Commitment-first migration (lbi.app.migration): a device freezes adoption and installation when it
    accepts the commitment and thaws when the anchors arrive. Per strategy, the frozen interval of each
    of 1,000 devices behind one gateway (hourly uplinks, RX2 at the stated DR, 10% duty cycle):
      stream     unicast: each device receives the commitment frames, then the anchor frames, in one stream;
      classc     the commitment to the whole cell by unicast, then a Class C multicast session (3 setup
                 frames per device, then the broadcast) for the anchors;
      classb     the same with a Class B session (one ping slot per beacon period / periodicity 0);
      classc1    one Class C session carries the commitment and then the anchors (the inclusion proof is the
                 same for every device that trusts the same refresh checkpoint): each device is frozen from
                 the end of the commitment broadcast to the end of the anchor broadcast."""
    rows = []
    cb, ab = len(commitment_bytes()), bundle_bytes()["ml-dsa-44"]
    for dr in (0, 3, 5):
        payload = EU868_MAX_APP_PAYLOAD[dr]
        t_frame = lorawan_eu868(dr).airtime(payload)
        gap = t_frame / 0.10
        fc, fa = math.ceil(cb / payload), math.ceil(ab / payload)
        done, marked = _unicast_schedule(fc + fa, 1000, HOUR, gap, np.random.default_rng(1), mark=fc)
        commit = _unicast_schedule(fc, 1000, HOUR, gap, np.random.default_rng(1))
        cl = commit.max()
        mc = lorawan_cell(ab, 1000, HOUR, dr=dr, mode="multicast", seed=2)
        cb_cell = lorawan_classb_cell(ab, 1000, HOUR, dr, 0, seed=2)
        both = lorawan_cell(cb + ab, 1000, HOUR, dr=dr, mode="multicast", seed=2)
        conly = lorawan_cell(cb, 1000, HOUR, dr=dr, mode="multicast", seed=2)
        one_session = np.full(1000, both.last_s - conly.last_s)
        for strat, frozen in (("stream", done - marked), ("classc", cl + mc.last_s - commit),
                              ("classb", cl + cb_cell["done_s"] - commit), ("classc1", one_session)):
            rows.append({"strategy": strat, "dr": dr, "devices": 1000, "commitment_frames": fc, "anchor_frames": fa,
                         "commitment_last_h": float((conly.last_s if strat == "classc1" else cl) / HOUR), "frozen_median_h": float(np.median(frozen) / HOUR),
                         "frozen_max_h": float(frozen.max() / HOUR), "frozen_median_days": float(np.median(frozen) / DAY),
                         "frozen_max_days": float(frozen.max() / DAY)})
            print(f"frozen {strat:6s} DR{dr}: median {np.median(frozen) / HOUR:8.1f} h, max {frozen.max() / HOUR:8.1f} h")
    return rows


PARTS = ["deadline", "cells", "commitment", "frag", "seeds", "per", "composed", "uplink", "classb", "adr", "gateways",
         "frozen", "commitper"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(PARTS), help="comma-separated subset of " + ",".join(PARTS))
    parts = ap.parse_args().only.split(",")
    if "deadline" in parts:
        curve, quant = deadline()
        write("fleet_deadline.csv", curve)
        write("fleet_deadline_q.csv", quant)
        write("fleet_deadline_seeds.csv", deadline_seeds())
    if "cells" in parts:
        write("lorawan_migration.csv", cells())
    if "commitment" in parts:
        write("lorawan_commitment.csv", commitment_cells())
    if "frag" in parts:
        write("lorawan_fragmentation.csv", frag_cells())
    if "seeds" in parts:
        write("lorawan_seeds.csv", seed_cells())
    if "per" in parts:
        write("lorawan_per.csv", per_cells())
    if "composed" in parts:
        write("fleet_composed.csv", composed())
    if "uplink" in parts:
        write("lorawan_uplink_sweep.csv", uplink_sweep())
    if "classb" in parts:
        write("lorawan_classb.csv", classb_cells())
    if "adr" in parts:
        write("lorawan_adr.csv", adr_cells())
    if "gateways" in parts:
        write("lorawan_gateways.csv", gateway_cells())
    if "frozen" in parts:
        write("lorawan_frozen.csv", frozen_cells())
    if "commitper" in parts:
        write("lorawan_commitment_per.csv", commitment_per())


if __name__ == "__main__":
    main()
