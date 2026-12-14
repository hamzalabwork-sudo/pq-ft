"""Device cost of one firmware-update check (adopt checkpoint + inclusion +
non-revocation) per witness scheme, operator LMS setting, radio and platform.

cycles = (SHA-256 blocks counted exactly by the hash meter) x SHA256_BLOCK_CYCLES_M4
         + k x published verify cycles for non-hash-based witness schemes.
Radio: lower-bound airtime/energy for receiving the bundle (lbi.iot.radio).

One cost basis (revision 2): every LMS verification, the operator's and any LMS witness's, uses the
EXPECTED SHA-256 block count over uniform message digests (lbi.pq.costs.lms_verify_blocks, the basis
of Table I). cycles_p95 / cycles_max give the 95th percentile and the largest attainable count of the
same check (exact distribution, lbi.pq.costs.lms_verify_blocks_quantile and case "max"); the blocks
metered on our one checkpoint are kept in cycles_metered and witness_sha256_blocks_metered.

Columns added in the revision (all earlier columns keep their meaning):
  <MCU>|cpu_ms_lo/_hi, |cpu_mj_lo/_hi   per-block constant at the two calibration points
                                        (4,718 / 5,029 cycles per SHA-256 block)
  <MCU>|cpu_ms_cpbN, |cpu_mj_cpbN      per-block constant N = 1,000 / 2,500 (optimised or
                                        accelerated SHA-256); published verify cycles unchanged
  <LoRaWAN DRx>|class_a_piggyback_j     receive only (each frame on an existing uplink; = rx_mj)
  <LoRaWAN DRx>|class_a_dedicated_j     one extra uplink + RX window per frame
  <LoRaWAN DRx>|class_c_j               Class C multicast listening (3 setup frames, no redundancy)
  skipop_*                              device neither receives nor verifies the operator signature
Also results/winternitz_breakeven.csv: w=4 vs w=8 operator break-even (uJ/B) per platform and
per-block constant, on the metered (one checkpoint) and the expected operator block counts.

Usage:  python -m experiments.device_energy [--log2-size 20]
Output: results/device_energy.csv, results/winternitz_breakeven.csv, LaTeX table bodies on stdout.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from experiments.bundle_sizes import run as bundle_run
from lbi.iot.radio import NRF52840, STM32F407, all_radios, lorawan_device_energy, lorawan_eu868
from lbi.pq import lms as L
from lbi.pq.costs import (COSTS, SHA256_BLOCK_CYCLES_M4, lms_scheme_params, lms_verify_blocks,
                         lms_verify_blocks_quantile)

OPERATORS = ["lms-m24_h10-w4", "lms-m24_h10-w8"]
CYC_BAND = {"lo": 4718, "hi": 5029}  # the two calibration points of SHA256_BLOCK_CYCLES_M4
CYC_SENS = (1000, 2500)  # optimised / accelerated SHA-256 (sensitivity)
LORA_DRS = (0, 5)


def lms_expected_blocks(scheme: str, msg_len: int) -> float:
    lp, op = (f(x) for f, x in zip((L.lms_params, L.lmots_params), lms_scheme_params(scheme)))
    return lms_verify_blocks(lp, op, msg_len, "expected")["total"]


def check_cycles(b: dict, k: int, cpb: float, *, skip_op: bool = False, op_basis: str = "metered") -> float:
    """Cycles of one update check at cpb cycles per SHA-256 block. Hash blocks: metered, except
    LMS witness verifications (expected count) and, if op_basis == 'expected', the operator's."""
    blocks = b["adopt_sha256_blocks"] + b["inclusion_sha256_blocks"] + b["nonrevocation_sha256_blocks"]
    blocks -= b["witness_sha256_blocks_metered"]
    if b["witness_scheme"].startswith("lms-"):
        blocks += k * lms_expected_blocks(b["witness_scheme"], b["cosig_msg_bytes"])
    if skip_op or op_basis == "expected":
        blocks -= b["operator_verify_sha256_blocks"]
    if op_basis == "expected" and not skip_op:
        blocks += lms_expected_blocks(b["operator_scheme"], b["log_msg_bytes"])
    return blocks * cpb + k * witness_cycles(b["witness_scheme"])


def _blocks_pmf(scheme: str, msg_len: int):
    """Distribution (numpy array indexed by SHA-256 blocks) of one LMS verification."""
    import numpy as np
    from lbi.pq.costs import MSG_PREFIX, lms_verify_steps_pmf, sha256_blocks
    lp, op = (f(x) for f, x in zip((L.lms_params, L.lmots_params), lms_scheme_params(scheme)))
    fixed = lms_verify_blocks(lp, op, msg_len, "min")
    base = fixed["total"] - fixed["chains"]
    per = sha256_blocks(MSG_PREFIX + 1 + op.n)
    pmf = lms_verify_steps_pmf(op)
    arr = np.zeros(int(base + per * max(pmf)) + 1)
    for steps, pr in pmf.items():
        arr[int(base + per * steps)] += pr
    return arr


def check_cycles_case(b: dict, k: int, cpb: float, case: str) -> float:
    """Cycles of one update check with its LMS verifications (operator, and LMS witnesses) at the 95th
    percentile of their joint distribution (case 'p95') or at the largest attainable count ('max')."""
    import numpy as np
    exp = check_cycles(b, k, cpb, op_basis="expected")
    parts = [(b["operator_scheme"], b["log_msg_bytes"])]
    if b["witness_scheme"].startswith("lms-"):
        parts += [(b["witness_scheme"], b["cosig_msg_bytes"])] * k
    e_blocks = sum(lms_expected_blocks(sc, ml) for sc, ml in parts)
    if case == "max":
        c_blocks = sum(lms_verify_blocks(*(f(x) for f, x in zip((L.lms_params, L.lmots_params),
                                                                lms_scheme_params(sc))), ml, "max")["total"]
                       for sc, ml in parts)
    else:
        dist = np.array([1.0])
        for sc, ml in parts:
            dist = np.convolve(dist, _blocks_pmf(sc, ml))
        c_blocks = float(np.searchsorted(np.cumsum(dist), 0.95))
    return exp + (c_blocks - e_blocks) * cpb


def witness_cycles(name: str) -> int:
    """Signature-verification cycles NOT already captured by the hash meter."""
    if name.startswith("lms-"):
        return 0  # hash-based: counted via SHA-256 blocks
    if name.startswith("hybrid-ed25519-"):
        return COSTS["ed25519"].verify_cycles_m4 + COSTS[name.removeprefix("hybrid-ed25519-")].verify_cycles_m4
    return COSTS[name].verify_cycles_m4


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log2-size", type=int, default=20)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--n", type=int, default=5)
    a = ap.parse_args()
    rows = []
    for op in OPERATORS:
        for b in bundle_run(a.log2_size, a.k, a.n, 1000, 256, operator=op):
            blocks = b["adopt_sha256_blocks"] + b["inclusion_sha256_blocks"] + b["nonrevocation_sha256_blocks"]
            cycles = round(check_cycles(b, a.k, SHA256_BLOCK_CYCLES_M4, op_basis="expected"))
            nbytes = b["adopt_bytes"] + b["inclusion_bytes"] + b["nonrevocation_bytes"]
            base = {"operator": op, "witness": b["witness_scheme"], "modelled": b["modelled"],
                    "bytes": nbytes, "sha256_blocks": blocks, "cycles": cycles}
            for plat in (NRF52840, STM32F407):
                c = plat.run(cycles)
                base[f"{plat.name}|cpu_ms"] = c["cpu_s"] * 1e3
                base[f"{plat.name}|cpu_mj"] = c["cpu_energy_mj"]
            for r in all_radios():
                x = r.receive(nbytes)
                base[f"{r.name}|frames"] = x["frames"]
                base[f"{r.name}|airtime_s"] = x["airtime_s"]
                base[f"{r.name}|rx_mj"] = x["rx_energy_mj"]
                base[f"{r.name}|min_delivery_s"] = x["min_delivery_s"]
            # --- added in revision ---
            base["witness_sha256_blocks_metered"] = b["witness_sha256_blocks_metered"]
            base["cycles_basis"] = "expected (operator and LMS witnesses)"
            base["cycles_metered"] = round(check_cycles(b, a.k, SHA256_BLOCK_CYCLES_M4, op_basis="metered"))
            for case in ("p95", "max"):
                cc = check_cycles_case(b, a.k, SHA256_BLOCK_CYCLES_M4, case)
                base[f"cycles_{case}"] = round(cc)
                base[f"{STM32F407.name}|cpu_ms_{case}"] = STM32F407.run(cc)["cpu_s"] * 1e3
            base["witness_cycles_basis"] = b["witness_verify_basis"]
            for tag, cpb in [*CYC_BAND.items(), *((f"cpb{c}", c) for c in CYC_SENS)]:
                cyc = check_cycles(b, a.k, cpb, op_basis="expected")
                base[f"{STM32F407.name}|cpu_ms_{tag}"] = STM32F407.run(cyc)["cpu_s"] * 1e3
                base[f"{NRF52840.name}|cpu_mj_{tag}"] = NRF52840.run(cyc)["cpu_energy_mj"]
            for dr in LORA_DRS:
                e = lorawan_device_energy(nbytes, dr)
                name = lorawan_eu868(dr).name
                base[f"{name}|class_a_piggyback_j"] = e["class_a_piggyback_j"]
                base[f"{name}|class_a_dedicated_j"] = e["class_a_dedicated_j"]
                base[f"{name}|class_a_dedicated_min_hours"] = e["class_a_dedicated_min_hours"]
                base[f"{name}|class_c_j"] = e["class_c_j"]
            sk_bytes = nbytes - (b["adopt_bytes"] - b["adopt_bytes_skip_opsig"])
            sk_cyc = check_cycles(b, a.k, SHA256_BLOCK_CYCLES_M4, skip_op=True)
            base["skipop_bytes"] = sk_bytes
            base["skipop_sha256_blocks"] = blocks - b["operator_verify_sha256_blocks"]
            base["skipop_cycles"] = round(sk_cyc)
            base[f"skipop_{STM32F407.name}|cpu_ms"] = STM32F407.run(sk_cyc)["cpu_s"] * 1e3
            base[f"skipop_{NRF52840.name}|cpu_mj"] = NRF52840.run(sk_cyc)["cpu_energy_mj"]
            for dr in LORA_DRS:
                r0 = lorawan_eu868(dr)
                base[f"skipop_{r0.name}|rx_mj"] = r0.receive(sk_bytes)["rx_energy_mj"]
            base["_b"] = b
            rows.append(base)
    out = Path("results")
    out.mkdir(exist_ok=True)
    be = breakeven(rows, a.k)
    bundles = [r.pop("_b") for r in rows]
    del bundles
    with open(out / "device_energy.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / "winternitz_breakeven.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(be[0]))
        w.writeheader()
        w.writerows(be)
    for r in be:
        print("break-even", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    radios = all_radios()
    for r in rows:
        cells = [f"{r[f'{x.name}|frames']} / {r[f'{x.name}|airtime_s']:.2f} / {r[f'{x.name}|rx_mj']:.1f}" for x in radios]
        print(f"{r['operator']} {r['witness']} | {r['bytes']} B | {r['cycles']/1e6:.1f} Mcyc | "
              f"nRF {r['nRF52840 @64 MHz|cpu_ms']:.0f} ms {r['nRF52840 @64 MHz|cpu_mj']:.2f} mJ | " + " | ".join(cells))


RADIO_SHORT = {"LoRaWAN EU868 DR0 (SF12)": "SF12", "LoRaWAN EU868 DR5 (SF7)": "SF7",
               "NB-IoT (BC66, single-tone DL)": "NB-IoT", "IEEE 802.15.4 (6LoWPAN, secured)": "802.15.4",
               "BLE 1M (notifications)": "BLE"}


def breakeven(rows: list[dict], k: int) -> list[dict]:
    """Receive energy per byte (uJ/B) above which the w=8 operator beats w=4 (Ed25519 witnesses):
    (E_cpu(w8) - E_cpu(w4)) / (bytes(w4) - bytes(w8)). Radios sit at their receive energy per byte
    of the w=8 bundle (as in Fig. winternitz_crossover)."""
    by = {(r["operator"], r["witness"]): r for r in rows}
    r4, r8 = by[("lms-m24_h10-w4", "ed25519")], by[("lms-m24_h10-w8", "ed25519")]
    b4, b8 = r4["_b"], r8["_b"]
    d_bytes = r4["bytes"] - r8["bytes"]
    radios = {RADIO_SHORT[x.name]: r8[f"{x.name}|rx_mj"] / r8["bytes"] * 1e3 for x in all_radios()}
    out = []
    for basis in ("metered", "expected"):
        for cpb in (SHA256_BLOCK_CYCLES_M4, CYC_BAND["lo"], CYC_BAND["hi"], *CYC_SENS):
            c4 = check_cycles(b4, k, cpb, op_basis=basis)
            c8 = check_cycles(b8, k, cpb, op_basis=basis)
            for plat in (NRF52840, STM32F407):
                d_mj = plat.run(c8)["cpu_energy_mj"] - plat.run(c4)["cpu_energy_mj"]
                x = d_mj / d_bytes * 1e3
                row = {"operator_blocks_basis": basis, "cycles_per_block": cpb, "platform": plat.name,
                       "delta_bytes_w4_minus_w8": d_bytes, "delta_sha256_blocks_w8_minus_w4": round((c8 - c4) / cpb, 2),
                       "delta_cpu_ms": (plat.run(c8)["cpu_s"] - plat.run(c4)["cpu_s"]) * 1e3,
                       "delta_cpu_mj": d_mj, "breakeven_uj_per_byte": x}
                for name, e in radios.items():
                    row[f"{name}|uj_per_byte"] = e
                    row[f"{name}|preferred_w"] = 8 if e > x else 4
                out.append(row)
    return out


if __name__ == "__main__":
    main()
