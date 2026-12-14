"""Paper figures (vector PDF) from the result CSVs.

    python -m experiments.plots            # reads results/*.csv, writes paper/figures/*.pdf

Fig. energy_breakdown: receive + CPU energy of one update check, per witness scheme, per radio.
Fig. winternitz_crossover: operator LMS w=8 vs w=4 total energy as a function of the radio's
receive cost per byte, for both MCUs.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = ROOT / "paper" / "figures"

# Validated categorical slots 1-2 (dataviz reference palette, light mode) + text/grid inks.
C_RADIO, C_CPU = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"

COL_W, TEXT_W = 3.5, 7.16  # IEEEtran column / text width (inches)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

NAMES = {
    "ed25519": "Ed25519", "falcon-512": "Falcon-512$^\\dagger$", "lms-m24_h10-w8": "LMS $w{=}8$",
    "ml-dsa-44": "ML-DSA-44", "hybrid-ed25519-ml-dsa-44": "Hybrid (Ed+ML-DSA-44)",
    "ml-dsa-65": "ML-DSA-65", "ml-dsa-87": "ML-DSA-87", "slh-dsa-sha2-128s": "SLH-DSA-128s$^\\dagger$",
}
RADIOS = [  # (CSV prefix, panel title, unit divisor, unit label)
    ("LoRaWAN EU868 DR0 (SF12)", "LoRaWAN SF12", 1000.0, "J"),
    ("LoRaWAN EU868 DR5 (SF7)", "LoRaWAN SF7", 1.0, "mJ"),
    ("NB-IoT (BC66, single-tone DL)", "NB-IoT (RX only)", 1.0, "mJ"),
    ("IEEE 802.15.4 (6LoWPAN, secured)", "IEEE 802.15.4", 1.0, "mJ"),
    ("BLE 1M (notifications)", "BLE 1M", 1.0, "mJ"),
]
CPU = "nRF52840 @64 MHz"
MCUS = [("nRF52840 @64 MHz", "nRF52840"), ("STM32F407 @168 MHz", "STM32F407")]


def load(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fmt(v: float) -> str:
    return f"{v:,.0f}" if v >= 100 else f"{v:.1f}" if v >= 10 else f"{v:.2f}"


def energy_breakdown(rows: list[dict]) -> Path:
    rows = sorted((r for r in rows if r["operator"] == "lms-m24_h10-w8"), key=lambda r: int(r["bytes"]))
    labels = [NAMES[r["witness"]] for r in rows]
    y = np.arange(len(rows))[::-1]
    fig, axes = plt.subplots(1, len(RADIOS), figsize=(TEXT_W, 2.15), sharey=True)
    for ax, (key, title, div, unit) in zip(axes, RADIOS):
        rx = np.array([float(r[f"{key}|rx_mj"]) for r in rows]) / div
        cpu = np.array([float(r[f"{CPU}|cpu_mj"]) for r in rows]) / div
        kw = dict(height=0.62, edgecolor="white", linewidth=1.0)
        ax.barh(y, rx, color=C_RADIO, label="Radio receive", **kw)
        ax.barh(y, cpu, left=rx, color=C_CPU, label="CPU (nRF52840)", **kw)
        tot = rx + cpu
        xmax = tot.max() * 1.42
        for yi, t in zip(y, tot):
            ax.text(t + xmax * 0.02, yi, fmt(t), va="center", ha="left", fontsize=6.5, color=INK)
        ax.set_xlim(0, xmax)
        ax.set_title(title, color=INK, pad=3)
        ax.set_xlabel(f"Energy ({unit})")
        ax.xaxis.grid(True, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.locator_params(axis="x", nbins=3)
    axes[0].set_yticks(y, labels)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.07),
               handlelength=1.2, columnspacing=1.5)
    fig.tight_layout(w_pad=0.6)
    out = FIGS / "energy_breakdown.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def winternitz_crossover(rows: list[dict]) -> Path:
    by = {(r["operator"], r["witness"]): r for r in rows}
    w4, w8 = by[("lms-m24_h10-w4", "ed25519")], by[("lms-m24_h10-w8", "ed25519")]
    b4, b8 = int(w4["bytes"]), int(w8["bytes"])
    e = np.logspace(-1, 3.3, 400)  # receive cost, uJ per byte
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    ax.axhline(1.0, color=INK2, linewidth=0.6)
    styles = {"nRF52840": dict(color=C_RADIO), "STM32F407": dict(color=C_CPU, linestyle=(0, (4, 1.5)))}
    for key, name in MCUS:
        c4, c8 = float(w4[f"{key}|cpu_mj"]), float(w8[f"{key}|cpu_mj"])
        ratio = (b8 * e / 1000 + c8) / (b4 * e / 1000 + c4)
        ax.plot(e, ratio, linewidth=1.5, **styles[name])
        xc = (c8 - c4) / (b4 - b8) * 1000  # break-even, uJ/B
        ax.plot([xc], [1.0], marker="o", markersize=4.5, color=styles[name]["color"],
                markeredgecolor="white", markeredgewidth=0.8, zorder=5)
        ax.annotate(f"{xc:.1f} µJ/B", (xc, 1.0), xytext=(4, 5), textcoords="offset points",
                    fontsize=6.5, color=INK)
        i = int(np.searchsorted(e, 0.5 if name == "STM32F407" else 1.2))
        above = name == "STM32F407"
        ax.annotate(name, (e[i], ratio[i]), xytext=(3 if above else -3, 4 if above else -4),
                    textcoords="offset points", fontsize=7, color=INK,
                    ha="left" if above else "right", va="bottom" if above else "top")
    # Where each radio sits (receive energy per byte of the w=8 bundle).
    for key, title, _, _ in RADIOS:
        x = float(w8[f"{key}|rx_mj"]) / b8 * 1000
        ax.axvline(x, color=GRID, linewidth=0.8, zorder=0)
        ax.text(x, 1.02, title.replace(" (RX only)", ""), transform=ax.get_xaxis_transform(),
                rotation=90, fontsize=6, color=INK2, ha="center", va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(e[0], e[-1])
    ax.set_xlabel("Receive energy per byte (µJ/B)")
    ax.set_ylabel("Energy ratio, $w{=}8$ / $w{=}4$")
    ax.annotate("$w{=}8$ cheaper below 1", (e[0], 1.0), xytext=(3, -3), textcoords="offset points",
                ha="left", va="top", fontsize=6.5, color=INK2)
    out = FIGS / "winternitz_crossover.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


GW_SERIES = [  # (scheme, label, colour slot, marker) — validated slots 1-5, markers as 2nd encoding
    ("ed25519", "Ed25519", "#257de0", "o"),
    ("falcon-512", "Falcon-512$^\\dagger$", "#f47230", "s"),
    ("ml-dsa-44", "ML-DSA-44", "#00b894", "^"),
    ("ml-dsa-87", "ML-DSA-87", "#f2a600", "D"),
    ("slh-dsa-sha2-128s", "SLH-DSA-128s", "#ee7fac", "v"),
]
GW_PROTOCOLS = [("pbft", "PBFT (all-to-all)"), ("hotstuff", "HotStuff (linear, no aggregation)"),
                ("cosign", "Witness cosigning ($k$-of-$n$)")]


def gateway_agreement(rows: list[dict]) -> Path:
    def pick(proto, scheme, **kw):
        out = [r for r in rows if r["protocol"] == proto and (scheme is None or r["scheme"] == scheme)
               and all(float(r[k]) == v for k, v in kw.items())]
        return sorted(out, key=lambda r: (int(r["n"]), float(r["bandwidth_mbps"])))

    raft_bytes = pick("raft", None, bandwidth_mbps=10.0)
    raft_lat = pick("raft", None, n=13)
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_W, 3.9), sharey="row")
    for col, (proto, title) in enumerate(GW_PROTOCOLS):
        ax_b, ax_l = axes[0, col], axes[1, col]
        ax_b.plot([int(r["n"]) for r in raft_bytes], [int(r["bytes"]) / 1e3 for r in raft_bytes],
                  color=INK2, linewidth=1.0, linestyle=(0, (3, 2)), label="Raft (unsigned, CFT)")
        ax_l.plot([float(r["bandwidth_mbps"]) for r in raft_lat], [float(r["latency_ms"]) for r in raft_lat],
                  color=INK2, linewidth=1.0, linestyle=(0, (3, 2)))
        for scheme, label, colour, marker in GW_SERIES:
            b = pick(proto, scheme, bandwidth_mbps=10.0)
            ax_b.plot([int(r["n"]) for r in b], [int(r["bytes"]) / 1e3 for r in b], color=colour,
                      marker=marker, markersize=3.5, linewidth=1.3, label=label,
                      markeredgecolor="white", markeredgewidth=0.4)
            lt = pick(proto, scheme, n=13)
            x = [float(r["bandwidth_mbps"]) for r in lt]
            y = [float(r["latency_ms"]) for r in lt]
            e = [float(r["latency_ci95_ms"]) for r in lt]
            ax_l.errorbar(x, y, yerr=e, color=colour, marker=marker, markersize=3.5, linewidth=1.3,
                          capsize=0, elinewidth=0.8, markeredgecolor="white", markeredgewidth=0.4)
        ax_b.set_title(title, color=INK, pad=3)
        ax_b.set_yscale("log")
        ax_b.set_xticks([4, 7, 10, 13])
        ax_b.set_xlabel("Gateways $n$ (10 Mbit/s uplink)")
        ax_l.set_xscale("log")
        ax_l.set_yscale("log")
        ax_l.set_xticks([1, 10, 100], ["1", "10", "100"])
        ax_l.set_xlabel("Uplink per node (Mbit/s), $n{=}13$")
        for ax in (ax_b, ax_l):
            ax.yaxis.grid(True, which="major", color=GRID, linewidth=0.5)
            ax.set_axisbelow(True)
    axes[0, 0].set_ylabel("Bytes per decision (kB)")
    axes[1, 0].set_ylabel("Decision latency (ms)")
    h, l = axes[0, 0].get_legend_handles_labels()
    order = list(range(1, len(h))) + [0]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, 1.04), handlelength=1.8, columnspacing=1.2)
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    out = FIGS / "gateway_agreement_full.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


GW_MAIN = [  # (protocol, label, colour slot, marker, dashed) - all with ML-DSA-44 signatures
    ("cosign", "Witness cosigning", "#257de0", "o", False),
    ("pbft-mac-collector", "MAC-PBFT (collector)", "#f2a600", "D", False),
    ("pbft-mac", "MAC-PBFT", "#00b894", "^", False),
    ("pbft", "PBFT", "#f47230", "s", False),
    ("hotstuff", "HotStuff", "#ee7fac", "v", False),
]


def gateway_agreement_main(rows: list[dict]) -> Path:
    """Fig. 4 of the paper: ML-DSA-44 only, every protocol; the full grid is gateway_agreement_full."""
    def pick(proto, **kw):
        out = [r for r in rows if r["protocol"] == proto
               and (proto == "raft" or r["scheme"] == "ml-dsa-44")
               and all(float(r[k]) == v for k, v in kw.items())]
        return sorted(out, key=lambda r: (int(r["n"]), float(r["bandwidth_mbps"])))

    def cert(r):  # time until a transferable certificate exists (Raft: commit time, no certificate)
        return float(r["cert_ms"]) if r.get("cert_ms") else float(r["latency_ms"])

    fig, (ax_b, ax_l) = plt.subplots(1, 2, figsize=(COL_W, 1.95))
    raft_b, raft_l = pick("raft", bandwidth_mbps=10.0), pick("raft", n=13)
    ax_b.plot([int(r["n"]) for r in raft_b], [int(r["bytes"]) / 1e3 for r in raft_b], color=INK2,
              linewidth=1.0, linestyle=(0, (3, 2)), label="Raft (unsigned, CFT)")
    ax_l.plot([float(r["bandwidth_mbps"]) for r in raft_l], [cert(r) for r in raft_l], color=INK2,
              linewidth=1.0, linestyle=(0, (3, 2)))
    for proto, label, colour, marker, _ in GW_MAIN:
        b = pick(proto, bandwidth_mbps=10.0)
        ax_b.plot([int(r["n"]) for r in b], [int(r["bytes"]) / 1e3 for r in b], color=colour, marker=marker,
                  markersize=3.2, linewidth=1.2, label=label, markeredgecolor="white", markeredgewidth=0.4)
        lt = pick(proto, n=13)
        ax_l.plot([float(r["bandwidth_mbps"]) for r in lt], [cert(r) for r in lt], color=colour, marker=marker,
                  markersize=3.2, linewidth=1.2, markeredgecolor="white", markeredgewidth=0.4)
    ax_b.set_yscale("log")
    ax_b.set_xticks([4, 7, 10, 13])
    ax_b.set_xlabel("Gateways $n$ (10 Mbit/s)")
    ax_b.set_ylabel("Bytes per decision (kB)")
    ax_l.set_xscale("log")
    ax_l.set_yscale("log")
    ax_l.set_xticks([1, 10, 100], ["1", "10", "100"])
    ax_l.set_xlabel("Uplink (Mbit/s), $n{=}13$")
    ax_l.set_ylabel("Certificate (ms)")
    for ax in (ax_b, ax_l):
        ax.yaxis.grid(True, which="major", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
    h, l = ax_b.get_legend_handles_labels()
    order = list(range(1, len(h))) + [0]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.13), handlelength=1.6, columnspacing=0.9, fontsize=6.5)
    fig.tight_layout(w_pad=0.8)
    out = FIGS / "gateway_agreement.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def fleet_deadline(rows: list[dict]) -> Path:
    series = [(1, "mean gap 1 day", "#257de0", "-"), (7, "7 days", "#f47230", (0, (5, 1.5))),
              (30, "30 days", "#00b894", (0, (1.5, 1.2)))]
    titles = {"periodic": "Periodic contacts", "poisson": "Poisson contacts",
              "lognormal": "Log-normal gaps ($\\sigma{=}1.5$)"}
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 1.95), sharey=True)
    for ax, dist in zip(axes, titles):
        for m, label, colour, ls in series:
            pts = sorted((float(r["lead_days"]), 1 - float(r["migrated"])) for r in rows
                         if r["dist"] == dist and int(r["mean_days"]) == m)
            x = [a for a, b in pts if b > 0]
            y = [b for a, b in pts if b > 0]
            ax.plot(x, y, color=colour, linestyle=ls, linewidth=1.5, label=label)
        for level in (1e-2, 1e-3):
            ax.axhline(level, color=GRID, linewidth=0.8, zorder=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 1.2)
        ax.set_xlim(1, 3650)
        ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
        ax.set_title(titles[dist], color=INK, pad=3)
        ax.set_xlabel("Lead time before Q-day (days)")
    axes[0].set_ylabel("Devices not migrated")
    axes[0].set_yticks([1, 1e-1, 1e-2, 1e-3, 1e-4], ["100%", "10%", "1%", "0.1%", "0.01%"])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.08),
               handlelength=2.2, columnspacing=1.5)
    fig.tight_layout(w_pad=0.6)
    out = FIGS / "fleet_deadline.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def amortisation(rows: list[dict]) -> Path:
    """Per-check cost when one checkpoint adoption serves m inclusion + non-revocation checks."""
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.75))
    panels = [("bytes_per_check", "Bytes per check (kB)", 1e3), ("ms_per_check", "Cortex-M4 time per check (ms)", 1.0)]
    for ax, (col, label, div) in zip(axes, panels):
        for scheme, _, colour, marker in GW_SERIES:
            name = NAMES[scheme]
            pts = sorted((int(r["checks_per_adoption"]), float(r[col]) / div) for r in rows if r["witness_scheme"] == scheme)
            ax.plot([a for a, _ in pts], [b for _, b in pts], color=colour, marker=marker, markersize=3,
                    linewidth=1.2, label=name, markeredgecolor="white", markeredgewidth=0.4)
        # Hash-only floor: inclusion + non-revocation proof, from the measured bundle.
        br = load(RESULTS / "bundle_sizes.csv")[0]
        floor = ((int(br["inclusion_bytes"]) + int(br["nonrevocation_bytes"])) / 1e3 if col == "bytes_per_check"
                 else (int(br["inclusion_sha256_blocks"]) + int(br["nonrevocation_sha256_blocks"])) * 4870 / 168e3)
        ax.axhline(floor, color=INK2, linewidth=0.9, linestyle=(0, (3, 2)), label="Hash-only proofs")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([1, 10, 100], ["1", "10", "100"])
        ax.set_xlabel("Checks per adoption $m$")
        ticks = [1, 3, 10, 30] if col == "bytes_per_check" else [3, 10, 30, 100, 300]
        ax.set_yticks(ticks, [str(v) for v in ticks])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(label, color=INK, pad=3)
        ax.yaxis.grid(True, which="major", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.2),
               handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(w_pad=0.8)
    out = FIGS / "amortisation.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def tornado(rows: list[dict], stem: Path = RESULTS / "fig_tornado") -> list[Path]:
    """Tornado chart of results/sensitivity_tornado.csv (experiments.sensitivity_tornado): one panel per
    output; per constant, a bar from the default to the output at the constant's low value and one to the
    output at its high value, as a ratio to the default on a log axis; sorted by swing."""
    import math

    outs = list(dict.fromkeys(r["output"] for r in rows))
    ncol = 2
    nrow = math.ceil(len(outs) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(TEXT_W, 2.0 * nrow + 0.3), squeeze=False)

    def num(v) -> float:
        return float(v)

    def rng(r) -> str:
        lo, hi, unit = num(r["low"]), num(r["high"]), r["constant_unit"]
        f = (lambda v: f"{v:,.0f}") if max(lo, hi) >= 100 else (lambda v: f"{v:g}")
        return f"{f(lo)}–{f(hi)} {unit}"

    for ax, out in zip(axes.flat, outs):
        rs = sorted((r for r in rows if r["output"] == out), key=lambda r: num(r["swing_pct"]))
        y = np.arange(len(rs))
        base = num(rs[0]["out_default"])
        lo = np.array([num(r["out_low"]) / base for r in rs])
        hi = np.array([num(r["out_high"]) / base for r in rs])
        kw = dict(height=0.62, edgecolor="white", linewidth=0.8)
        ax.barh(y, lo - 1, left=1, color=C_RADIO, label="Constant at its low value", **kw)
        ax.barh(y, hi - 1, left=1, color=C_CPU, label="Constant at its high value", **kw)
        ax.axvline(1, color=INK, linewidth=0.7)
        ax.set_xscale("log")
        ax.set_xlim(0.2, 25)
        ax.set_xticks([0.25, 0.5, 1, 2, 4, 8], ["0.25\u00d7", "0.5\u00d7", "1\u00d7", "2\u00d7", "4\u00d7", "8\u00d7"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        for yi, a, b in zip(y, lo, hi):
            if max(abs(a - 1), abs(b - 1)) < 1e-3:
                ax.text(1.06, yi, "no effect (<0.1%)", va="center", ha="left", fontsize=6, color=INK2)
                continue
            for v in (a, b):
                if abs(v - 1) > 5e-3:
                    ax.text(v * (1.06 if v > 1 else 1 / 1.06), yi, f"{v:.2f}\u00d7",
                            va="center", ha="left" if v > 1 else "right", fontsize=6, color=INK2)
        ax.set_yticks(y, [f"{r['constant_label']}\n{rng(r)}" for r in rs], fontsize=6.5, linespacing=1.0)
        unit = rs[0]["output_unit"]
        ax.set_title(f"{rs[0]['output_label']}\n(default {base:,.4g} {unit})", color=INK, pad=3, linespacing=1.0)
        ax.xaxis.grid(True, which="major", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    for ax in list(axes.flat)[len(outs):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Output relative to the default")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.03),
               handlelength=1.8, columnspacing=1.2)
    fig.tight_layout(w_pad=1.0, h_pad=0.8)
    paths = []
    for ext in ("pdf", "png"):
        p = stem.with_suffix(f".{ext}")
        fig.savefig(p, dpi=300)
        paths.append(p)
    plt.close(fig)
    return paths


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    rows = load(RESULTS / "device_energy.csv")
    paths = [energy_breakdown(rows), winternitz_crossover(rows)]
    if (RESULTS / "gateway_agreement.csv").exists():
        paths.append(gateway_agreement(load(RESULTS / "gateway_agreement.csv")))
        paths.append(gateway_agreement_main(load(RESULTS / "gateway_agreement.csv")))
    if (RESULTS / "fleet_deadline.csv").exists():
        paths.append(fleet_deadline(load(RESULTS / "fleet_deadline.csv")))
    if (RESULTS / "sweep_amortisation.csv").exists():
        paths.append(amortisation(load(RESULTS / "sweep_amortisation.csv")))
    for path in paths:
        print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
