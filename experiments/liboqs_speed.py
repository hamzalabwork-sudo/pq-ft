"""Falcon-512 CPU time on the gateway host, measured with liboqs (RQ4 input).

    python -m experiments.liboqs_speed [--runs 7] [--seconds 3] [--src DIR]

No Python binding with optimised Falcon code is available on Windows, so liboqs (pinned
tag ``TAG``) is built in a Linux container (Docker; on Windows the container runs in the
WSL2 VM on the same CPU). The source is cloned on the host and mounted read-only, so the
container needs no outbound TLS. Two builds, both with gcc -O3 (CMake Release):

  liboqs-avx2     distributable build; Falcon-512 and ML-DSA-44 select their AVX2 code at
                  run time (``CPU exts active`` is recorded)
  liboqs-generic  ``OQS_OPT_TARGET=generic``: portable C only (PQClean "clean" Falcon, which
                  emulates floating point in integer arithmetic)

Method, as for ``openssl speed`` in ``lbi.consensus.cputime``: liboqs' ``speed_sig -d S``
repeats keygen, sign and verify for about S seconds each and reports the iteration count and
the total time; one run gives total/iterations per operation. ``runs`` runs, interleaved
across builds and schemes. ML-DSA-44 is measured too, and with ``openssl speed`` on the host,
as a cross-check of the harness against the ML-DSA-44 numbers the simulator uses.

Writes results/liboqs_speed.csv (one row per implementation, scheme and run) and the raw
speed_sig output to results/liboqs_speed.log; the simulator
(``lbi.consensus.cputime.timing_table``) uses the median over runs of ``liboqs-avx2``.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import subprocess
import tempfile
from pathlib import Path

from lbi.consensus.cputime import host_cpu

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "liboqs_speed.csv"
LOG = RESULTS / "liboqs_speed.log"
TAG = "0.17.0"
REPO = "https://github.com/open-quantum-safe/liboqs.git"
IMAGE = "ubuntu:24.04"
VOLUME = f"lbi-liboqs-{TAG}"
ALGS = {"falcon-512": "Falcon-512", "ml-dsa-44": "ML-DSA-44"}
BUILDS = {"liboqs-avx2": "-DOQS_DIST_BUILD=ON",
          "liboqs-generic": "-DOQS_DIST_BUILD=OFF -DOQS_OPT_TARGET=generic"}

BUILD_SH = """set -eu
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null
apt-get install -y -qq --no-install-recommends cmake ninja-build gcc libc6-dev >/dev/null 2>&1
rm -rf /work/src && cp -a /src /work/src
for b in {builds}; do
  name=${{b%%=*}}; flags=$(echo "${{b#*=}}" | tr , ' ')
  cmake -S /work/src -B /work/$name -G Ninja -DCMAKE_BUILD_TYPE=Release -DOQS_USE_OPENSSL=OFF \\
        -DOQS_MINIMAL_BUILD='SIG_falcon_512;SIG_ml_dsa_44' $flags >/dev/null
  ninja -C /work/$name speed_sig >/dev/null
done
"""

BENCH_SH = """set -eu
for r in $(seq 1 {runs}); do
  for name in {names}; do
    for alg in {algs}; do
      echo "=== $name $alg $r"
      /work/$name/tests/speed_sig -d {seconds} $alg
    done
  done
done
"""


def sh(*args: str, timeout: int = 3600) -> str:
    r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", timeout=timeout)
    if r.returncode:
        raise RuntimeError(f"{args[0]} failed: {r.stderr.strip()[-2000:] or r.stdout.strip()[-2000:]}")
    return r.stdout


def docker(script: str, src: Path, timeout: int = 3600) -> str:
    return sh("docker", "run", "--rm", "-v", f"{src}:/src:ro", "-v", f"{VOLUME}:/work", IMAGE,
              "sh", "-c", script, timeout=timeout)


def clone(src: Path) -> None:
    if not (src / ".git").exists():
        sh("git", "-c", "core.autocrlf=false", "clone", "-q", "--depth", "1", "--branch", TAG, REPO, str(src))
    head = sh("git", "-C", str(src), "describe", "--tags", "--exact-match").strip()
    if head != TAG:
        raise RuntimeError(f"{src} is at {head}, expected {TAG}")


def parse_speed_sig(text: str) -> tuple[dict, list[dict]]:
    """Per-run rows from concatenated ``speed_sig`` outputs separated by ``=== name alg run``."""
    info, rows, cur = {}, [], None
    for line in text.splitlines():
        if line.startswith("=== "):
            _, name, alg, run = line.split()
            cur = {"implementation": name, "alg": alg, "run": int(run)}
            rows.append(cur)
            continue
        if ":" in line and "|" not in line:
            k, v = (x.strip() for x in line.split(":", 1))
            if k in ("OQS version", "Compiler", "CPU exts active", "CPU exts compile-time", "OQS build flags",
                     "Target platform"):
                info.setdefault(cur["implementation"], {})[k] = v
            continue
        cells = [c.strip() for c in line.split("|")]
        if cur is not None and len(cells) == 7 and cells[0] in ("keypair", "sign", "verify"):
            iters, total = int(cells[1]), float(cells[2])
            cur[cells[0]] = (iters, total)
    return info, rows


def openssl_runs(alg: str, seconds: int, runs: int) -> tuple[str, list[tuple[float, float, float]]]:
    ver = " ".join(sh("openssl", "version").split()[:2])
    out = []
    for _ in range(runs):
        for line in sh("openssl", "speed", "-seconds", str(seconds), alg, timeout=600).splitlines():
            p = line.split()
            if p and p[0] == alg and len(p) >= 4:
                out.append(tuple(float(x.rstrip("s")) for x in p[1:4]))
                break
    return ver, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=7)
    ap.add_argument("--seconds", type=int, default=3)
    ap.add_argument("--src", type=Path, default=Path(tempfile.gettempdir()) / f"liboqs-{TAG}",
                    help="host directory for the liboqs clone (created if missing)")
    a = ap.parse_args()
    clone(a.src)
    builds = " ".join(f"{k}={v.replace(' ', ',')}" for k, v in BUILDS.items())
    docker(BUILD_SH.format(builds=builds), a.src)
    text = docker(BENCH_SH.format(runs=a.runs, names=" ".join(BUILDS), algs=" ".join(ALGS.values()),
                                  seconds=a.seconds), a.src)
    RESULTS.mkdir(exist_ok=True)
    LOG.write_text(text, encoding="utf-8")  # raw speed_sig output, kept for provenance
    info, runs = parse_speed_sig(text)
    cpu = host_cpu()
    scheme = {v: k for k, v in ALGS.items()}
    rows = []
    for r in runs:
        meta = info[r["implementation"]]
        row = {"implementation": r["implementation"], "scheme": scheme[r["alg"]], "run": r["run"]}
        for op in ("keypair", "sign", "verify"):
            iters, total = r[op]
            row[f"{'keygen' if op == 'keypair' else op}_ms"] = 1e3 * total / iters
            row[f"{'keygen' if op == 'keypair' else op}_iterations"] = iters
        row.update({"seconds": a.seconds, "version": f"liboqs {meta['OQS version'].split()[0]}",
                    "compiler": meta["Compiler"],
                    "cpu_exts": meta.get("CPU exts active", meta.get("CPU exts compile-time", "")),
                    "build_flags": meta["OQS build flags"], "environment": f"Docker {IMAGE} ({meta['Target platform']})",
                    "host_cpu": cpu})
        rows.append(row)
    ver, ossl = openssl_runs("ML-DSA-44", a.seconds, a.runs)
    for i, (kg, sg, vf) in enumerate(ossl, 1):
        rows.append({"implementation": "openssl", "scheme": "ml-dsa-44", "run": i, "keygen_ms": 1e3 * kg,
                     "keygen_iterations": "", "sign_ms": 1e3 * sg, "sign_iterations": "", "verify_ms": 1e3 * vf,
                     "verify_iterations": "", "seconds": a.seconds, "version": ver, "compiler": "",
                     "cpu_exts": "", "build_flags": "", "environment": "host (openssl speed)",
                     "host_cpu": cpu})
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", OUT.relative_to(ROOT))
    med = {}
    for impl in [*BUILDS, "openssl"]:
        for s in ALGS:
            sel = [r for r in rows if r["implementation"] == impl and r["scheme"] == s]
            if sel:
                med[impl, s] = {op: statistics.median(r[f"{op}_ms"] for r in sel) for op in ("keygen", "sign", "verify")}
                m = med[impl, s]
                print(f"{impl:15s} {s:11s} keygen {m['keygen']:8.4f} ms  sign {m['sign']:7.4f} ms  "
                      f"verify {m['verify']:7.4f} ms  (median of {len(sel)} runs of {a.seconds} s)")
    for impl in BUILDS:
        if (impl, "ml-dsa-44") in med and ("openssl", "ml-dsa-44") in med:
            o, l = med["openssl", "ml-dsa-44"], med[impl, "ml-dsa-44"]
            print(f"ML-DSA-44 openssl/{impl}: sign {o['sign'] / l['sign']:.2f}x  verify {o['verify'] / l['verify']:.2f}x")


if __name__ == "__main__":
    main()
