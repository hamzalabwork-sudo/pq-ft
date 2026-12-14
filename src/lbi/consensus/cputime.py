"""Sign/verify time on a gateway-class CPU, for the consensus simulator.

* Schemes with a real implementation (Ed25519, ML-DSA via OpenSSL in
  ``cryptography``, and the Ed25519+ML-DSA hybrid) are *measured* on the host.
  The schemes are measured *interleaved* (one sign and one verify sample of every
  scheme per round, many rounds, garbage collector off), so that frequency
  scaling and background load hit all schemes alike. The simulator uses the
  **median** by default; the mean, p5/p95 and min/max are reported alongside,
  and the per-call samples are kept (``CryptoTiming.sign_samples_s`` /
  ``verify_samples_s``) so that ``CryptoTiming.empirical()`` can resample them
  instead (one draw per sign or verify event). ML-DSA
  signing uses rejection sampling with fresh randomness, so its time per call is
  genuinely spread (a geometric number of iterations), not only noise.
* SLH-DSA has no Python binding here but the system OpenSSL (>= 3.5) implements
  FIPS 205: its time is taken from repeated ``openssl speed`` runs on the same
  host (median of the per-run averages; spread = min/max over runs).
* The log operator's log-indexed LMS (``lms-m24_h10-w8``) is our pure-Python
  prototype: ``sign_at(q, ...)`` at distinct one-time indices q over distinct
  checkpoints, and the matching verifications. LM-OTS signing depends on the
  message digest, so it cannot be precomputed (only the authentication path is
  stored), and its time is charged.
* Falcon-512 has no binding with optimised code here: it is measured with liboqs'
  ``speed_sig`` (AVX2 code, built and run in a Linux container on the same CPU) by
  ``experiments/liboqs_speed.py``, which writes ``results/liboqs_speed.csv``; the
  simulator uses the median of the per-run averages, as for ``openssl speed``.
* For ``openssl speed`` and liboqs only run-level values exist (one average per
  run of several seconds): in empirical mode the simulator resamples these
  per-run averages (``samples_kind="run-level"``), which captures run-to-run
  variation but not the spread of single calls.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import platform
import statistics
import subprocess
import time
from functools import lru_cache
from pathlib import Path

from ..log.checkpoint import LOG_SIG_HEADER, Checkpoint
from ..pq.schemes import get_scheme
from .sim import OPERATOR_SCHEME, CryptoTiming, operator_key

MEASURED = ("ed25519", "ml-dsa-44", "ml-dsa-65", "ml-dsa-87", "hybrid-ed25519-ml-dsa-44")
OPENSSL_SPEED = {"slh-dsa-sha2-128s": "SLH-DSA-SHA2-128s"}
LIBOQS = {"falcon-512": "liboqs-avx2"}  # scheme -> implementation row in liboqs_speed.csv
MSG = b"lbi-consensus/v1|commit|1|1|" + bytes(32)
REPS = 5000  # interleaved rounds (one sign + one verify sample per scheme per round)


def host_cpu() -> str:
    try:
        if platform.system() == "Windows":
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor).Name"],
                                 capture_output=True, text=True, timeout=20).stdout.strip()
            if out:
                return out
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or platform.machine()


def _pct(xs: list[float], p: float) -> float:
    """Percentile with linear interpolation (xs sorted)."""
    k = (len(xs) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarise(samples_s: list[float]) -> dict:
    xs = sorted(1e3 * x for x in samples_s)
    return {"median": statistics.median(xs), "mean": statistics.fmean(xs), "p5": _pct(xs, 0.05),
            "p95": _pct(xs, 0.95), "min": xs[0], "max": xs[-1], "n": len(xs)}


def _timed(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def measure_interleaved(names, reps: int = REPS) -> dict[str, CryptoTiming]:
    ops = {}
    for name in names:
        s = get_scheme(name)
        kp = s.keygen(b"timing")
        sig = s.sign(kp.sk, MSG)
        assert s.verify(kp.pk, MSG, sig)
        ops[name] = (lambda s=s, kp=kp: s.sign(kp.sk, MSG), lambda s=s, kp=kp, sig=sig: s.verify(kp.pk, MSG, sig))
    samples = {name: ([], []) for name in names}
    for sign, verify in ops.values():  # warm-up
        for _ in range(20):
            sign(), verify()
    was = gc.isenabled()
    gc.disable()
    try:
        for _ in range(reps):
            for name, (sign, verify) in ops.items():
                samples[name][0].append(_timed(sign))
                samples[name][1].append(_timed(verify))
    finally:
        if was:
            gc.enable()
    out = {}
    for name, (ss, vs) in samples.items():
        out[name] = CryptoTiming(statistics.median(ss), statistics.median(vs), "measured (median)",
                                 {"sign": summarise(ss), "verify": summarise(vs), "reps": reps},
                                 tuple(ss), tuple(vs), "per-call")
    return out


def measure(name: str, reps: int = REPS) -> CryptoTiming:
    return measure_interleaved([name], reps)[name]


def openssl_speed(alg: str, seconds: int = 3, runs: int = 7) -> CryptoTiming | None:
    """Sign/verify time from repeated ``openssl speed`` runs (None if unavailable).

    Each run reports an average over ``seconds``; we use the median of the runs and
    report min/max over runs (and p5/p95 = min/max: too few runs for percentiles)."""
    signs, verifies = [], []
    try:
        ver = subprocess.run(["openssl", "version"], capture_output=True, text=True, timeout=10).stdout.strip()
        for _ in range(runs):
            out = subprocess.run(["openssl", "speed", "-seconds", str(seconds), alg],
                                 capture_output=True, text=True, timeout=300).stdout
            for line in out.splitlines():
                parts = line.split()
                if parts and parts[0] == alg and len(parts) >= 4:
                    signs.append(float(parts[2].rstrip("s")))
                    verifies.append(float(parts[3].rstrip("s")))
                    break
    except (OSError, subprocess.SubprocessError):
        return None
    if not signs:
        return None
    sp = {"sign": summarise(signs), "verify": summarise(verifies), "reps": len(signs)}
    for k in ("sign", "verify"):
        sp[k]["p5"], sp[k]["p95"] = sp[k]["min"], sp[k]["max"]
    return CryptoTiming(statistics.median(signs), statistics.median(verifies),
                        f"measured with openssl speed ({' '.join(ver.split()[:2])}; median of {len(signs)} "
                        f"runs of {seconds} s)", sp, tuple(signs), tuple(verifies), "run-level")


@lru_cache(maxsize=None)
def operator_timing(reps: int = 1000) -> CryptoTiming:
    """Log-indexed LMS signing/verification of the operator, pure-Python prototype.

    Signs ``reps`` distinct checkpoints at distinct one-time indices 2..reps+1 of the
    simulator's operator key (index 1 = the simulated epoch is left to the simulator)."""
    s, kp = get_scheme(OPERATOR_SCHEME), operator_key()
    reps = min(reps, kp.sk.lms.capacity - 2)
    ss, vs = [], []
    was = gc.isenabled()
    gc.disable()
    try:
        for i in range(reps):
            q = i + 2
            msg = LOG_SIG_HEADER + Checkpoint("gw.example/fw-log", 2**20 + i,
                                              hashlib.sha256(b"cp%d" % i).digest(), epoch=q).body()
            t0 = time.perf_counter()
            sig = kp.sk.sign_at(q, msg, unsafe=True)
            ss.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            ok = s.verify(kp.pk, msg, sig)
            vs.append(time.perf_counter() - t0)
            assert ok
    finally:
        if was:
            gc.enable()
    return CryptoTiming(statistics.median(ss), statistics.median(vs),
                        "measured (median; pure-Python prototype, log-indexed sign_at)",
                        {"sign": summarise(ss), "verify": summarise(vs), "reps": reps},
                        tuple(ss), tuple(vs), "per-call")


def liboqs_timing(path: Path, scheme: str, implementation: str) -> CryptoTiming:
    """Sign/verify time from the ``speed_sig`` runs recorded by ``experiments/liboqs_speed.py``.

    Each run is an average over ``seconds``; we use the median of the runs and report min/max
    over runs (and p5/p95 = min/max), as in :func:`openssl_speed`."""
    with open(path, newline="") as fh:
        runs = [r for r in csv.DictReader(fh) if r["scheme"] == scheme and r["implementation"] == implementation]
    if not runs:
        raise LookupError(f"no {implementation} runs of {scheme} in {path}; run experiments/liboqs_speed.py")
    signs = [float(r["sign_ms"]) / 1e3 for r in runs]
    verifies = [float(r["verify_ms"]) / 1e3 for r in runs]
    sp = {"sign": summarise(signs), "verify": summarise(verifies), "reps": len(runs)}
    for k in ("sign", "verify"):
        sp[k]["p5"], sp[k]["p95"] = sp[k]["min"], sp[k]["max"]
    r = runs[0]
    code = "AVX2" if implementation.endswith("avx2") and "AVX2" in r["cpu_exts"].split() else "portable C"
    where = "Docker in the WSL2 VM on the same CPU" if "WSL2" in r["environment"] else r["environment"]
    compiler = r["compiler"].replace("(", "").replace(")", "")
    return CryptoTiming(statistics.median(signs), statistics.median(verifies),
                        f"measured with {r['version']} speed_sig ({code}, {compiler}; {where}); "
                        f"median of {len(runs)} runs of {r['seconds']} s", sp,
                        tuple(signs), tuple(verifies), "run-level")


def timing_table(liboqs_csv: Path, reps: int = REPS) -> dict[str, CryptoTiming]:
    table = measure_interleaved(MEASURED, reps)
    for n, alg in OPENSSL_SPEED.items():
        t = openssl_speed(alg)
        if t is None:
            raise RuntimeError(f"openssl speed {alg} failed: {n} needs OpenSSL >= 3.5 on the PATH")
        table[n] = t
    for n, impl in LIBOQS.items():
        table[n] = liboqs_timing(liboqs_csv, n, impl)
    table[OPERATOR_SCHEME] = operator_timing()
    return table


SAMPLE_FIELDS = ["scheme", "op", "index", "time_s", "samples_kind", "source"]


def write_samples(path: Path, table: dict[str, CryptoTiming]) -> None:
    """Every measured sample (seconds, full precision), so a run can be repeated without re-measuring."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(SAMPLE_FIELDS)
        for name, t in table.items():
            for op, xs in (("sign", t.sign_samples_s), ("verify", t.verify_samples_s)):
                for i, x in enumerate(xs):
                    w.writerow([name, op, i, repr(x), t.samples_kind, t.source])


def load_samples(path: Path) -> dict[str, CryptoTiming]:
    """Inverse of :func:`write_samples`: medians and spread recomputed from the samples
    (run-level samples get p5/p95 = min/max, as when they were measured)."""
    data: dict[str, dict] = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            d = data.setdefault(r["scheme"], {"sign": [], "verify": [], "kind": r["samples_kind"],
                                              "source": r["source"]})
            d[r["op"]].append((int(r["index"]), float(r["time_s"])))
    out = {}
    for name, d in data.items():
        ss = [x for _, x in sorted(d["sign"])]
        vs = [x for _, x in sorted(d["verify"])]
        sp = {"sign": summarise(ss), "verify": summarise(vs), "reps": len(ss)}
        if d["kind"] == "run-level":
            for k in ("sign", "verify"):
                sp[k]["p5"], sp[k]["p95"] = sp[k]["min"], sp[k]["max"]
        out[name] = CryptoTiming(statistics.median(ss), statistics.median(vs), d["source"], sp,
                                 tuple(ss), tuple(vs), d["kind"])
    return out
