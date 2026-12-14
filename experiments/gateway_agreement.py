"""RQ4: cost of agreement among gateways with classical vs post-quantum signatures.

    python -m experiments.gateway_agreement [--seeds 10] [--quick]
                                            [--cpu-time {median,empirical}] [--samples CSV]

Reads results/liboqs_speed.csv (Falcon-512 CPU time; ``python -m experiments.liboqs_speed``).

CPU time per signature / verification (``--cpu-time``):
  median     (default) every operation costs the median measured time; the 95% CIs then
             reflect network jitter only.
  empirical  every sign and verify event draws its time from the measured samples (resampled
             with replacement by a CPU stream of the run's seeded RNG). Per-call samples for
             Ed25519, ML-DSA, the hybrid and the operator's LMS; for SLH-DSA (openssl speed) and
             Falcon-512 (liboqs) only per-run averages exist, and those are resampled. The same
             measurement is also run in median mode, so the two grids differ only in how CPU
             time is charged.
``--samples CSV`` reuses the samples of an earlier run instead of measuring again.

Writes (median mode)
  results/gateway_crypto_timing.csv  sign/verify time per scheme on this host: median (used by
                                     the simulator), mean, p5/p95, min/max, repetitions, source;
                                     includes the operator's log-indexed LMS (pure Python)
  results/gateway_crypto_samples.csv every measured sample (seconds), reusable with --samples
  results/gateway_agreement.csv      per (protocol, scheme, n, bandwidth): bytes and messages
                                     per decision, certificate size, latency mean and 95% CI
  results/gateway_safety.csv         equivocation attack outcomes vs number of Byzantine nodes
Writes (empirical mode; the median-mode files above are not touched)
  results/gateway_crypto_timing_cpudist.csv   the measurement used (as gateway_crypto_timing.csv)
  results/gateway_crypto_samples_cpudist.csv  its samples (unless --samples was given)
  results/gateway_agreement_cpudist.csv       grid with resampled CPU times
  results/gateway_agreement_cpudist_median.csv  the same grid and measurement, median CPU times
  results/gateway_safety_cpudist.csv          safety runs with resampled CPU times

Every protocol agrees on a checkpoint carrying the log operator's log-indexed LMS
signature (signed by the leader/log at t=0, verified once by every honest node).

Network scenario (parameters, not measurements): one-way delay 25 ms +/- 5 ms
between gateway sites; per-node uplink 1, 10 or 100 Mbit/s.
"""
from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

from lbi.consensus.cputime import host_cpu, load_samples, timing_table, write_samples
from lbi.consensus.protocols import OPERATOR_SIG_BYTES, PROTOCOLS
from lbi.consensus.sim import OPERATOR_SCHEME, NetParams
from lbi.pq.schemes import get_scheme

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

SCHEMES = ["ed25519", "falcon-512", "ml-dsa-44", "ml-dsa-65", "ml-dsa-87",
           "hybrid-ed25519-ml-dsa-44", "slh-dsa-sha2-128s"]
SIZES = [4, 7, 10, 13]
BANDWIDTHS = [1e6, 10e6, 100e6]
T95 = {2: 12.706, 3: 4.303, 5: 2.776, 10: 2.262, 20: 2.093}  # two-sided t, df = seeds-1


def ci95(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    return T95.get(len(xs), 1.96) * statistics.stdev(xs) / len(xs) ** 0.5


def with_draw(timings, draw: str) -> dict:
    """The timing table charged by median or by resampling (``draw``)."""
    return {k: (v.empirical() if draw == "empirical" else v.median()) for k, v in timings.items()}


def cost_grid(timings, seeds: int, sizes, bandwidths, draw: str = "median") -> list[dict]:
    rows = []
    timings = with_draw(timings, draw)
    op = timings[OPERATOR_SCHEME]
    for proto, run in PROTOCOLS.items():
        for scheme_name in (["ed25519"] if proto == "raft" else SCHEMES):
            scheme, timing = get_scheme(scheme_name), timings[scheme_name]
            for n in sizes:
                for bw in bandwidths:
                    outs = [run(scheme, timing, n, NetParams(bandwidth_bps=bw), seed=s, op_timing=op)
                            for s in range(seeds)]
                    assert all(o.safe for o in outs)
                    o0 = outs[0]
                    assert all(o.stats.bytes == o0.stats.bytes for o in outs)  # bytes are deterministic
                    lat = [o.decision_latency for o in outs]
                    certs = [min(o.certified.values()) for o in outs] if all(o.certified for o in outs) else []
                    alld = [o.all_decided_latency for o in outs if o.all_decided_latency is not None]
                    rows.append({
                        "protocol": proto, "scheme": "n/a (unsigned)" if proto == "raft" else scheme_name,
                        "timing_source": "" if proto == "raft" else timing.source,
                        "n": n, "f": o0.f, "fault_model": "crash" if proto == "raft" else "byzantine",
                        "quorum": o0.quorum, "bandwidth_mbps": bw / 1e6,
                        "messages": o0.stats.messages, "bytes": o0.stats.bytes,
                        "signs": o0.stats.signs, "verifies": o0.stats.verifies,
                        "operator_signs": o0.stats.op_signs, "operator_verifies": o0.stats.op_verifies,
                        "operator_sig_bytes": OPERATOR_SIG_BYTES,
                        "cert_bytes": o0.cert_bytes,
                        "cert_ms": (1e3 * statistics.mean(min(o.certified.values()) for o in outs)
                                    if all(o.certified for o in outs) else ""),
                        "latency_ms": 1e3 * statistics.mean(lat), "latency_ci95_ms": 1e3 * ci95(lat),
                        "all_decided_ms": 1e3 * statistics.mean(alld) if alld else "",
                        "all_decided_ci95_ms": 1e3 * ci95(alld) if alld else "",
                        "seeds": seeds,
                        "cert_ci95_ms": 1e3 * ci95(certs) if certs else "",
                        "cpu_time": draw,
                    })
                    print(f"{proto:18s} {scheme_name:26s} n={n:2d} {bw/1e6:5.0f} Mb/s  "
                          f"{o0.stats.bytes:>9,} B  cert {o0.cert_bytes:>7,} B  "
                          f"lat {rows[-1]['latency_ms']:8.1f} ms")
    return rows


def safety_matrix(timings, seeds: int, sizes, draw: str = "median") -> list[dict]:
    """Equivocating leader/primary/log plus `extra` Byzantine replicas/witnesses.

    f_design is the number of *Byzantine* faults the configuration tolerates (0 for
    Raft, which is crash-tolerant); f_crash the number of crash faults. A safety
    violation needs two honest nodes that decide differently or two conflicting
    transferable certificates; Raft has no certificates, so with fewer than two
    honest nodes (n=4, 3 Byzantine) it cannot be observed (split_possible=False)."""
    scheme = get_scheme("ed25519")
    timings = with_draw(timings, draw)
    op = timings[OPERATOR_SCHEME]
    rows = []
    for n in sizes:
        f = (n - 1) // 3
        for proto, run in PROTOCOLS.items():
            for extra in (0, f - 1, f, f + 1):
                if extra < 0 or (proto != "cosign" and extra + 1 > n - 1):
                    continue
                # cosign: the log (node 0) is Byzantine *in addition to* `extra` witnesses
                byz = (0,) + tuple(range(1, extra + 1))
                outs = [run(scheme, timings["ed25519"], n, seed=s, byzantine=byz, op_timing=op)
                        for s in range(seeds)]
                honest = n - extra if proto == "cosign" else n - 1 - extra  # cosign: n witnesses + the log
                certifies = proto != "raft"
                rows.append({"protocol": proto, "n": n, "f_design": 0 if proto == "raft" else f,
                             "f_crash": (n - 1) // 2 if proto == "raft" else f,
                             "byzantine_leader": True, "byzantine_others": extra, "honest_nodes": honest,
                             "split_possible": honest >= 2 or certifies,
                             "runs_with_decision": sum(bool(o.decided or o.certified) for o in outs),
                             "unsafe_runs": sum(not o.safe for o in outs), "runs": seeds,
                             "cpu_time": draw})
    # dedupe (f-1 may equal 0)
    seen, out = set(), []
    for r in rows:
        key = (r["protocol"], r["n"], r["byzantine_others"])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def safety_splits(timings, seeds: int, sizes) -> list[dict]:
    """As safety_matrix, but the equivocating leader/log sends A to a honest nodes and B to the rest,
    for every a in 1..honest-1 (protocols.SPLIT_A). Reports, per configuration, how many splits were
    unsafe in some run and how many runs reached a decision (a run without any decision or
    certificate is trivially safe)."""
    from lbi.consensus import protocols as P
    scheme = get_scheme("ed25519")
    timings = with_draw(timings, "median")
    op = timings[OPERATOR_SCHEME]
    rows = []
    for n in sizes:
        f = (n - 1) // 3
        for proto, run in PROTOCOLS.items():
            for extra in sorted({0, max(f - 1, 0), f, f + 1}):
                if proto != "cosign" and extra + 1 > n - 1:
                    continue
                byz = (0,) + tuple(range(1, extra + 1))
                honest = n - extra if proto == "cosign" else n - 1 - extra
                unsafe_splits, decided, runs = [], 0, 0
                for a in range(1, honest):
                    P.SPLIT_A = a
                    try:
                        outs = [run(scheme, timings["ed25519"], n, seed=s, byzantine=byz, op_timing=op)
                                for s in range(seeds)]
                    finally:
                        P.SPLIT_A = None
                    runs += len(outs)
                    decided += sum(bool(o.decided or o.certified) for o in outs)
                    if any(not o.safe for o in outs):
                        unsafe_splits.append(a)
                rows.append({"protocol": proto, "n": n, "f_design": 0 if proto == "raft" else f,
                             "byzantine_leader": True, "byzantine_others": extra, "honest_nodes": honest,
                             "splits": max(honest - 1, 0), "unsafe_splits": len(unsafe_splits),
                             "unsafe_split_sizes": " ".join(map(str, unsafe_splits)),
                             "runs": runs, "runs_with_decision": decided, "seeds_per_split": seeds})
                print(f"splits {proto:18s} n={n:2d} byz=1+{extra}: {len(unsafe_splits)}/{max(honest - 1, 0)} "
                      f"splits unsafe, {decided}/{runs} runs decided")
    return rows


def write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path.relative_to(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--quick", action="store_true", help="n in {4,7}, 10 Mb/s only, 3 seeds")
    ap.add_argument("--cpu-time", choices=["median", "empirical"], default="median",
                    help="charge each operation the median measured time (default) or a resampled one")
    ap.add_argument("--samples", type=Path, help="reuse the samples CSV of an earlier run instead of measuring")
    ap.add_argument("--splits", action="store_true",
                    help="only the uneven-split safety sweep (results/gateway_safety_splits.csv), 3 seeds per split")
    a = ap.parse_args()
    if a.splits:
        timings = load_samples(a.samples) if a.samples else timing_table(RESULTS / "liboqs_speed.csv")
        write(RESULTS / "gateway_safety_splits.csv", safety_splits(timings, 3, SIZES))
        return
    sizes, bws, seeds = (SIZES, BANDWIDTHS, a.seeds) if not a.quick else ([4, 7], [10e6], 3)
    sfx = "" if a.cpu_time == "median" else "_cpudist"
    RESULTS.mkdir(exist_ok=True)
    timings = load_samples(a.samples) if a.samples else timing_table(RESULTS / "liboqs_speed.csv")
    cpu = host_cpu()
    trows = []
    for k, v in timings.items():
        r = {"scheme": k, "sign_ms": v.sign_s * 1e3, "verify_ms": v.verify_s * 1e3}
        for op in ("sign", "verify"):
            sp = v.spread.get(op, {})
            for stat in ("mean", "p5", "p95", "min", "max"):
                r[f"{op}_{stat}_ms"] = sp.get(stat, "")
        r.update({"reps": v.spread.get("reps", ""), "statistic_used": "median",
                  "source": v.source, "host_cpu": cpu, "samples_kind": v.samples_kind})
        trows.append(r)
        print(f"{k:26s} sign {r['sign_ms']:9.4f} ms  verify {r['verify_ms']:8.4f} ms  ({v.source})")
    write(RESULTS / f"gateway_crypto_timing{sfx}.csv", trows)
    if not a.samples:
        write_samples(RESULTS / f"gateway_crypto_samples{sfx}.csv", timings)
        print("wrote", (RESULTS / f"gateway_crypto_samples{sfx}.csv").relative_to(ROOT))
    write(RESULTS / f"gateway_agreement{sfx}.csv", cost_grid(timings, seeds, sizes, bws, a.cpu_time))
    if a.cpu_time == "empirical":  # paired baseline: same measurement, median CPU times
        write(RESULTS / "gateway_agreement_cpudist_median.csv", cost_grid(timings, seeds, sizes, bws))
    write(RESULTS / f"gateway_safety{sfx}.csv", safety_matrix(timings, seeds, sizes, a.cpu_time))


if __name__ == "__main__":
    main()
