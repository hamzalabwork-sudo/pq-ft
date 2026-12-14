"""LMS key-generation time on the operator host, measured with liboqs (Key lifecycle, Sec. III-D).

    python -m experiments.lms_keygen [--max-h 20] [--skip liboqs-c:20:8] [--src DIR]

liboqs (pinned tag ``TAG``, the Cisco hash-sigs LMS code) is built with stateful signatures
(``OQS_ENABLE_SIG_STFL_LMS``, ``OQS_HAZARDOUS_EXPERIMENTAL_ENABLE_SIG_STFL_KEY_SIG_GEN``) in a
Linux container, exactly as ``experiments.liboqs_speed``: the source is cloned on the host and
mounted read-only, so the container needs no outbound TLS. Two builds, gcc -O3 (CMake Release):

  liboqs-c        ``OQS_USE_OPENSSL=OFF``: liboqs' portable C SHA-256
  liboqs-openssl  ``OQS_USE_SHA2_OPENSSL=ON``: SHA-256 from the distribution's OpenSSL 3
                  (SHA-NI on this CPU), called through EVP once per hash

liboqs offers only the SHA-256/256 (N32) LMS sets; the paper's operator uses SHA-256/192 (N24).
A small C driver (``BENCH_C``) links the static library and

  time   runs ``OQS_SIG_STFL_keypair`` (single-level LMS, single-threaded: liboqs compiles
         hash-sigs with ``hss_thread_single.c``) and reports wall and CPU time per run;
  count  installs counting SHA-256 callbacks (``OQS_SHA2_set_callbacks``) that delegate to the
         library's own implementation, and reports the exact number of hash calls, SHA-256
         compressions and the histogram of hash-input lengths of one key generation;
  sha    times the hss_hash call sequence (inc_init, inc, finalize) on one input length.

Measured: N32 keygen for h = 5, 10, 15 (and 20 unless ``--max-h 15``), w = 4 and 8.
Extrapolated (``kind=extrapolated``): N24, and N32 beyond the measured heights. The hash-call
structure of keygen is modelled per leaf (p(2^w-1) chain steps and p seed derivations of 23+n
bytes, one OTS public-key hash of 22+pn bytes, one leaf hash of 22+n bytes) and per interior
node (22+2n bytes); the script checks the model against the counted N32 histograms. The time per
SHA-256 compression (or per hash call) is calibrated on the largest measured N32 height for the
same w and build, and multiplied by the model's compression (or call) count for the target set.
The pure-Python implementation (``lbi.pq.lms``, SHA-256/192 supported) is timed on the host as a
cross-check, and its metered N24 hash counts are compared with the model.

Writes results/lms_keygen.csv and the raw output to results/lms_keygen.log.
"""
from __future__ import annotations

import argparse
import csv
import math
import platform
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from experiments.liboqs_speed import IMAGE, TAG, clone, sh
from lbi.consensus.cputime import host_cpu

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "lms_keygen.csv"
LOG = RESULTS / "lms_keygen.log"
VOLUME = f"lbi-liboqs-{TAG}-lms"
HEIGHTS = (5, 10, 15, 20)
WS = (4, 8)
REPS = {5: 20, 10: 7, 15: 3, 20: 1}
TARGET_H = (20, 25)
BUILDS = {"liboqs-c": "-DOQS_USE_OPENSSL=OFF",
          "liboqs-openssl": "-DOQS_USE_OPENSSL=ON -DOQS_USE_SHA2_OPENSSL=ON"}
LINK = {"liboqs-c": "", "liboqs-openssl": "-DWITH_OSSL -lcrypto"}
SHA_LENS = (55, 47, 2166)  # N32 chain step, N24 chain step, N32 w=4 OTS public-key hash
SHA_ITERS = 2_000_000


def alg(h: int, w: int) -> str:
    return f"LMS_SHA256_H{h}_W{w}"


BUILD_SH = """set -eu
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null
apt-get install -y -qq --no-install-recommends cmake ninja-build gcc libc6-dev libssl-dev openssl >/dev/null 2>&1
cat > /work/lms_bench.c
rm -rf /work/src && cp -a /src /work/src
for b in {builds}; do
  name=${{b%%=*}}; rest=${{b#*=}}; flags=$(echo "${{rest%%@*}}" | tr , ' '); link=$(echo "${{rest#*@}}" | tr , ' ')
  rm -rf /work/$name
  cmake -S /work/src -B /work/$name -G Ninja -DCMAKE_BUILD_TYPE=Release -DOQS_BUILD_ONLY_LIB=ON \\
        -DOQS_ENABLE_SIG_STFL_LMS=ON -DOQS_HAZARDOUS_EXPERIMENTAL_ENABLE_SIG_STFL_KEY_SIG_GEN=ON \\
        -DOQS_MINIMAL_BUILD='{algs}' $flags >/dev/null
  ninja -C /work/$name >/dev/null
  gcc -O3 -Wall -o /work/$name/lms_bench /work/lms_bench.c -I/work/$name/include /work/$name/lib/liboqs.a $link
  echo "BUILD $name cmake: -DCMAKE_BUILD_TYPE=Release -DOQS_BUILD_ONLY_LIB=ON -DOQS_ENABLE_SIG_STFL_LMS=ON -DOQS_HAZARDOUS_EXPERIMENTAL_ENABLE_SIG_STFL_KEY_SIG_GEN=ON $flags"
  grep -E '^#define OQS_(USE_SHA2_OPENSSL|DIST_BUILD|ALLOW_LMS_KEY_AND_SIG_GEN|ENABLE_SIG_STFL_LMS)\\b' /work/$name/include/oqs/oqsconfig.h | sed "s/^/CONFIG $name /"
done
echo "ENV gcc $(gcc -dumpfullversion)"
echo "ENV cmake $(cmake --version | head -1)"
echo "ENV openssl $(openssl version)"
echo "ENV kernel $(uname -r)"
echo "ENV cpu $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //')"
echo "ENV sha_ni $(grep -m1 -o -w sha_ni /proc/cpuinfo || echo absent)"
"""

BENCH_C = r"""/* LMS key-generation benchmark on liboqs (see experiments/lms_keygen.py). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <oqs/oqs.h>
#include <oqs/sha2_ops.h>
#ifdef WITH_OSSL
#include <openssl/crypto.h>
#endif

/* liboqs-internal SHA-256 API (src/common/sha2/sha2_local.h), linked from the static library */
extern struct OQS_SHA2_callbacks sha2_default_callbacks;
void OQS_SHA2_sha256_inc_init(OQS_SHA2_sha256_ctx *state);
void OQS_SHA2_sha256_inc(OQS_SHA2_sha256_ctx *state, const uint8_t *in, size_t len);
void OQS_SHA2_sha256_inc_finalize(uint8_t *out, OQS_SHA2_sha256_ctx *state, const uint8_t *in, size_t inlen);

static double now(clockid_t c) {
	struct timespec t;
	clock_gettime(c, &t);
	return t.tv_sec + 1e-9 * t.tv_nsec;
}

/* ---- counting callbacks: track the bytes absorbed per context, delegate to liboqs ---- */
#define MAXCTX 1024
#define MAXLEN 16384
static const void *ctx_ptr[MAXCTX];
static size_t ctx_len[MAXCTX];
static unsigned long long n_calls, n_blocks, hist[MAXLEN + 1];

static size_t *slot(const void *p, int create) {
	int free_i = -1;
	for (int i = 0; i < MAXCTX; i++) {
		if (ctx_ptr[i] == p) return &ctx_len[i];
		if (free_i < 0 && ctx_ptr[i] == NULL) free_i = i;
	}
	if (!create || free_i < 0) { fprintf(stderr, "context table error\n"); exit(2); }
	ctx_ptr[free_i] = p;
	ctx_len[free_i] = 0;
	return &ctx_len[free_i];
}
static void drop(const void *p) {
	for (int i = 0; i < MAXCTX; i++) if (ctx_ptr[i] == p) { ctx_ptr[i] = NULL; return; }
}
static void record(size_t len) {
	n_calls++;
	n_blocks += (len + 9 + 63) / 64;
	hist[len < MAXLEN ? len : MAXLEN]++;
}
static void c_sha256(uint8_t *o, const uint8_t *in, size_t len) {
	record(len);
	sha2_default_callbacks.SHA2_sha256(o, in, len);
}
static void c_init(OQS_SHA2_sha256_ctx *s) {
	*slot(s, 1) = 0;
	sha2_default_callbacks.SHA2_sha256_inc_init(s);
}
static void c_clone(OQS_SHA2_sha256_ctx *d, const OQS_SHA2_sha256_ctx *s) {
	size_t l = *slot(s, 0);
	*slot(d, 1) = l;
	sha2_default_callbacks.SHA2_sha256_inc_ctx_clone(d, s);
}
static void c_inc(OQS_SHA2_sha256_ctx *s, const uint8_t *in, size_t len) {
	*slot(s, 0) += len;
	sha2_default_callbacks.SHA2_sha256_inc(s, in, len);
}
static void c_blocks(OQS_SHA2_sha256_ctx *s, const uint8_t *in, size_t nb) {
	*slot(s, 0) += 64 * nb;
	sha2_default_callbacks.SHA2_sha256_inc_blocks(s, in, nb);
}
static void c_final(uint8_t *o, OQS_SHA2_sha256_ctx *s, const uint8_t *in, size_t len) {
	record(*slot(s, 0) + len);
	drop(s);
	sha2_default_callbacks.SHA2_sha256_inc_finalize(o, s, in, len);
}
static void c_release(OQS_SHA2_sha256_ctx *s) {
	drop(s);
	sha2_default_callbacks.SHA2_sha256_inc_ctx_release(s);
}

static int keygen(const char *alg) {
	OQS_SIG_STFL *sig = OQS_SIG_STFL_new(alg);
	if (!sig) { fprintf(stderr, "%s not enabled\n", alg); return 0; }
	OQS_SIG_STFL_SECRET_KEY *sk = OQS_SIG_STFL_SECRET_KEY_new(alg);
	uint8_t *pk = malloc(sig->length_public_key);
	int ok = sk && pk && OQS_SIG_STFL_keypair(sig, pk, sk) == OQS_SUCCESS;
	free(pk);
	OQS_SIG_STFL_SECRET_KEY_free(sk);
	OQS_SIG_STFL_free(sig);
	return ok;
}

int main(int argc, char **argv) {
	if (argc != 4) { fprintf(stderr, "usage: %s time|count|sha ARG N\n", argv[0]); return 1; }
	OQS_init();
#ifdef WITH_OSSL
	printf("INFO %s oqs %s sha256 %s\n", argv[1], OQS_version(), OpenSSL_version(OPENSSL_VERSION));
#else
	printf("INFO %s oqs %s sha256 liboqs-c\n", argv[1], OQS_version());
#endif
	if (!strcmp(argv[1], "time")) {
		int reps = atoi(argv[3]);
		for (int r = 1; r <= reps; r++) {
			double w0 = now(CLOCK_MONOTONIC), c0 = now(CLOCK_PROCESS_CPUTIME_ID);
			if (!keygen(argv[2])) { fprintf(stderr, "keygen failed\n"); return 1; }
			double w1 = now(CLOCK_MONOTONIC), c1 = now(CLOCK_PROCESS_CPUTIME_ID);
			printf("TIME %s %d %.6f %.6f\n", argv[2], r, w1 - w0, c1 - c0);
			fflush(stdout);
		}
	} else if (!strcmp(argv[1], "count")) {
		struct OQS_SHA2_callbacks cb = sha2_default_callbacks;
		cb.SHA2_sha256 = c_sha256;
		cb.SHA2_sha256_inc_init = c_init;
		cb.SHA2_sha256_inc_ctx_clone = c_clone;
		cb.SHA2_sha256_inc = c_inc;
		cb.SHA2_sha256_inc_blocks = c_blocks;
		cb.SHA2_sha256_inc_finalize = c_final;
		cb.SHA2_sha256_inc_ctx_release = c_release;
		OQS_SHA2_set_callbacks(&cb);
		if (!keygen(argv[2])) { fprintf(stderr, "keygen failed\n"); return 1; }
		OQS_SHA2_set_callbacks(&sha2_default_callbacks);
		printf("COUNT %s %llu %llu\n", argv[2], n_calls, n_blocks);
		for (int l = 0; l <= MAXLEN; l++) if (hist[l]) printf("LEN %s %d %llu\n", argv[2], l, hist[l]);
	} else if (!strcmp(argv[1], "sha")) {
		size_t len = (size_t)atol(argv[2]);
		long iters = atol(argv[3]);
		uint8_t *buf = calloc(len + 32, 1), out[32] = {0};
		OQS_SHA2_sha256_ctx ctx;
		double w0 = now(CLOCK_MONOTONIC), c0 = now(CLOCK_PROCESS_CPUTIME_ID);
		for (long i = 0; i < iters; i++) {  /* chained like an LM-OTS hash chain */
			memcpy(buf + (len >= 32 ? len - 32 : 0), out, len >= 32 ? 32 : len);
			OQS_SHA2_sha256_inc_init(&ctx);
			OQS_SHA2_sha256_inc(&ctx, buf, len);
			OQS_SHA2_sha256_inc_finalize(out, &ctx, NULL, 0);
		}
		double w1 = now(CLOCK_MONOTONIC), c1 = now(CLOCK_PROCESS_CPUTIME_ID);
		printf("SHA %zu %ld %.6f %.6f %02x\n", len, iters, w1 - w0, c1 - c0, out[0]);
		free(buf);
	}
	OQS_destroy();
	return 0;
}
"""


# --- hash-call model of LMS key generation ------------------------------------
def blocks(nbytes: int) -> int:
    return (nbytes + 9 + 63) // 64  # SHA-256 padding: 0x80 byte + 8-byte length


def lmots_p(n: int, w: int) -> int:
    """Number of Winternitz chains p (RFC 8554 Appendix B / SP 800-208)."""
    u = math.ceil(8 * n / w)
    v = math.ceil((math.floor(math.log2(u * (2**w - 1))) + 1) / w)
    return u + v


def model_hist(n: int, w: int, h: int) -> dict[int, int]:
    """Hash-input-length histogram of LMS keygen without the implementation's fixed overhead.

    Per leaf: p(2^w-1) chain steps H(I||q||i||j||tmp) and p seed derivations
    H(I||q||i||0xff||SEED), each 23+n bytes; one OTS public-key hash H(I||q||D_PBLC||y_0..y_p-1),
    22+pn bytes; one leaf hash H(I||r||D_LEAF||K), 22+n bytes. Per interior node:
    H(I||r||D_INTR||left||right), 22+2n bytes."""
    p, leaves = lmots_p(n, w), 2**h
    hist: dict[int, int] = {}
    for length, cnt in ((23 + n, leaves * p * (2**w - 1)), (23 + n, leaves * p), (22 + p * n, leaves),
                        (22 + n, leaves), (22 + 2 * n, leaves - 1)):
        hist[length] = hist.get(length, 0) + cnt
    return hist


def totals(hist: dict[int, int]) -> tuple[int, int]:
    return sum(hist.values()), sum(c * blocks(l) for l, c in hist.items())


# --- running ------------------------------------------------------------------
class Log:
    def __init__(self, path: Path):
        self.fh = open(path, "w", encoding="utf-8")

    def __call__(self, line: str) -> None:
        self.fh.write(line.rstrip("\n") + "\n")
        self.fh.flush()


def docker_stream(script: str, src: Path, log: Log, stdin: str | None = None) -> list[str]:
    """Run ``script`` in the container, copying its stdout line by line to the log."""
    args = ["docker", "run", "--rm", "-i" if stdin is not None else "", "-v", f"{src}:/src:ro",
            "-v", f"{VOLUME}:/work", IMAGE, "sh", "-c", script]
    proc = subprocess.Popen([a for a in args if a], stdin=subprocess.PIPE if stdin is not None else None,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
    if stdin is not None:
        proc.stdin.write(stdin)
        proc.stdin.close()
    lines = []
    for line in proc.stdout:
        log(line)
        lines.append(line.rstrip("\n"))
        if line.startswith("TIME"):
            print(" ", line.rstrip())
    err = proc.stderr.read()
    if proc.wait():
        raise RuntimeError(f"container failed: {err.strip()[-2000:]}")
    if err.strip():
        log("STDERR " + err.strip().replace("\n", "\nSTDERR "))
    return lines


def python_crosscheck(log: Log) -> list[dict]:
    """Pure-Python SHA-256/192 keygen on the host (lbi.pq.lms): time and metered hash counts."""
    from lbi.crypto.hashing import metered
    from lbi.pq.lms import LmsPrivateKey

    rows = []
    for w in WS:
        for h, reps in ((5, 5), (10, 1)):
            lms, ots = f"LMS_SHA256_M24_H{h}", f"LMOTS_SHA256_N24_W{w}"
            with metered() as m:
                LmsPrivateKey.generate(lms, ots)
            calls, blks = totals(model_hist(24, w, h))
            if (m.calls, m.blocks) != (calls, blks):
                raise AssertionError(f"python N24 h={h} w={w}: metered {m.calls}/{m.blocks}, model {calls}/{blks}")
            log(f"PYCOUNT {lms} {ots} calls {m.calls} blocks {m.blocks} (model {calls} {blks})")
            for r in range(1, reps + 1):
                t0, c0 = time.perf_counter(), time.process_time()
                LmsPrivateKey.generate(lms, ots)
                wall, cpu = time.perf_counter() - t0, time.process_time() - c0
                log(f"PYTIME {lms} {ots} {r} {wall:.6f} {cpu:.6f}")
                rows.append({"kind": "measured", "implementation": "lbi.pq.lms (pure Python)",
                             "sha256": f"hashlib (Python {platform.python_version()})", "n": 24, "w": w, "h": h,
                             "param_set": f"{lms}/{ots}", "rep": r, "wall_s": wall, "cpu_s": cpu,
                             "hash_calls": m.calls, "sha256_blocks": m.blocks,
                             "environment": f"host {platform.system()} {platform.release()}",
                             "method": "LmsPrivateKey.generate; counts from lbi.crypto.hashing.metered"})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-h", type=int, default=20, choices=HEIGHTS)
    ap.add_argument("--builds", default=",".join(BUILDS))
    ap.add_argument("--skip-python", action="store_true")
    ap.add_argument("--skip", default="liboqs-c:20:8",
                    help="comma-separated build:h:w timings to leave out (default: the ~45 min liboqs-c h=20 w=8 run)")
    ap.add_argument("--src", type=Path, default=Path(tempfile.gettempdir()) / f"liboqs-{TAG}",
                    help="host directory for the liboqs clone (created if missing)")
    a = ap.parse_args()
    builds = [b for b in a.builds.split(",") if b]
    heights = [h for h in HEIGHTS if h <= a.max_h]
    clone(a.src)
    RESULTS.mkdir(exist_ok=True)
    log = Log(LOG)
    cpu = host_cpu()
    log(f"HOST {cpu} | {platform.platform()} | docker {sh('docker', 'version', '--format', '{{.Server.Version}}').strip()}")

    algs = ";".join(f"SIG_STFL_lms_sha256_h{h}_w{w}" for h in heights for w in WS)
    spec = " ".join(f"{b}={BUILDS[b].replace(' ', ',')}@{LINK[b].replace(' ', ',')}" for b in builds)
    out = docker_stream(BUILD_SH.format(builds=spec, algs=algs), a.src, log, stdin=BENCH_C)
    env = {l.split()[1]: l.split(" ", 2)[2] for l in out if l.startswith("ENV ")}
    environment = f"Docker {IMAGE}, gcc {env['gcc']}, kernel {env['kernel']}"

    # counts (h=5 and 10, every w), SHA-256 micro-benchmark, then keygen timings, smallest h first
    bench = ["set -eu"]
    for b in builds:
        bench.append(f"echo '=== {b}'")
        bench += [f"/work/{b}/lms_bench count {alg(h, w)} 0" for w in WS for h in (5, 10)]
        bench += [f"/work/{b}/lms_bench sha {length} {SHA_ITERS}" for length in SHA_LENS]
    for h in heights:
        for w in WS:
            for b in builds:
                if f"{b}:{h}:{w}" not in a.skip.split(","):
                    bench += [f"echo '=== {b}'", f"/work/{b}/lms_bench time {alg(h, w)} {REPS[h]}"]
    lines = docker_stream("\n".join(bench), a.src, log)

    rows: list[dict] = []
    counted: dict[tuple, dict[int, int]] = {}
    times: dict[tuple, list[tuple[float, float]]] = {}
    sha: dict[tuple, float] = {}
    backend: dict[str, str] = {}
    cur = None
    for line in lines:
        f = line.split()
        if line.startswith("=== "):
            cur = f[1]
        elif f[0] == "INFO":
            backend[cur] = line.split(" sha256 ", 1)[1]
        elif f[0] == "LEN":
            counted.setdefault((cur, f[1]), {})[int(f[2])] = int(f[3])
        elif f[0] == "TIME":
            times.setdefault((cur, f[1]), []).append((float(f[3]), float(f[4])))
        elif f[0] == "SHA":
            sha[cur, int(f[1])] = float(f[3]) / int(f[2])

    # validate the hash-call model against the counted N32 histograms
    fixed: dict[tuple, tuple[int, int]] = {}
    for (b, name), hist in counted.items():
        h, w = int(name.split("_H")[1].split("_")[0]), int(name.split("_W")[1])
        model = model_hist(32, w, h)
        extra = {l: hist.get(l, 0) - model.get(l, 0) for l in set(hist) | set(model)}
        extra = {l: c for l, c in extra.items() if c}
        if any(c < 0 for c in extra.values()) or sum(extra.values()) > 8:
            raise AssertionError(f"{b} {name}: counted histogram deviates from model: {extra}")
        fixed[b, w, h] = totals(extra) if extra else (0, 0)
        c, k = totals(hist)
        log(f"MODEL {b} {name}: counted {c} calls {k} blocks; model {totals(model)}; fixed overhead {extra}")
        rows.append({"kind": "hash_count", "implementation": f"{b} {TAG}", "sha256": backend[b], "n": 32, "w": w,
                     "h": h, "param_set": name, "rep": "", "wall_s": "", "cpu_s": "", "hash_calls": c,
                     "sha256_blocks": k, "environment": environment,
                     "method": f"counting SHA-256 callbacks; model + fixed overhead {sorted(extra.items())}"})
    for (b, length), t in sorted(sha.items()):
        rows.append({"kind": "sha256_microbench", "implementation": f"{b} {TAG}", "sha256": backend[b], "n": "",
                     "w": "", "h": "", "param_set": f"{length}-byte message", "rep": 1, "wall_s": t, "cpu_s": "",
                     "hash_calls": 1, "sha256_blocks": blocks(length), "environment": environment,
                     "method": f"inc_init+inc+finalize, chained, {SHA_ITERS} iterations; wall_s per call"})

    def n32_counts(b: str, w: int, h: int) -> tuple[int, int]:
        fc, fb = fixed.get((b, w, 10), (0, 0))
        c, k = totals(model_hist(32, w, h))
        return c + fc, k + fb

    med: dict[tuple, float] = {}
    spread: dict[tuple, tuple] = {}
    for (b, name), ts in times.items():
        h, w = int(name.split("_H")[1].split("_")[0]), int(name.split("_W")[1])
        c, k = n32_counts(b, w, h)
        for r, (wall, cpu_s) in enumerate(ts, 1):
            rows.append({"kind": "measured", "implementation": f"{b} {TAG}", "sha256": backend[b], "n": 32, "w": w,
                         "h": h, "param_set": f"LMS_SHA256_M32_H{h}/LMOTS_SHA256_N32_W{w} ({name})", "rep": r,
                         "wall_s": wall, "cpu_s": cpu_s, "hash_calls": c, "sha256_blocks": k,
                         "environment": environment,
                         "method": "OQS_SIG_STFL_keypair, single thread; counts from the validated model"})
        med[b, w, h] = statistics.median(x[0] for x in ts)
        spread[b, w, h] = (min(x[0] for x in ts), max(x[0] for x in ts), len(ts))

    # extrapolation: per-compression (and per-call) time from the largest measured N32 height
    for b in builds:
        for w in WS:
            h0 = max(h for (bb, ww, h) in med if bb == b and ww == w)
            t0 = med[b, w, h0]
            c0, k0 = n32_counts(b, w, h0)
            fc, fb = fixed.get((b, w, 10), (0, 0))
            for n in (24, 32):
                for ht in TARGET_H:
                    if n == 32 and ht <= h0:
                        continue
                    c, k = totals(model_hist(n, w, ht))
                    c, k = c + fc, k + fb
                    for basis, num, den in (("per SHA-256 compression", k, k0), ("per hash call", c, c0)):
                        rows.append({"kind": "extrapolated", "implementation": f"{b} {TAG}", "sha256": backend[b],
                                     "n": n, "w": w, "h": ht,
                                     "param_set": f"LMS_SHA256_M{n}_H{ht}/LMOTS_SHA256_N{n}_W{w}", "rep": "",
                                     "wall_s": t0 * num / den, "cpu_s": "", "hash_calls": c, "sha256_blocks": k,
                                     "environment": environment,
                                     "method": f"median measured N32 h={h0} w={w} ({t0:.3f} s) scaled {basis}"})

    if not a.skip_python:
        rows += python_crosscheck(log)

    for r in rows:
        r["host_cpu"] = cpu
    with open(OUT, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print("wrote", OUT.relative_to(ROOT), "and", LOG.relative_to(ROOT))

    print("\nmeasured N32 keygen (median wall time, single thread):")
    for (b, w, h), t in sorted(med.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        c, k = n32_counts(b, w, h)
        prev = med.get((b, w, h - 5))
        sc = f"  x{t / prev:5.1f} vs h={h - 5} (model x{k / n32_counts(b, w, h - 5)[1]:.1f})" if prev else ""
        lo, hi, nr = spread[b, w, h]
        print(f"  {b:15s} h={h:2d} w={w}  {t:10.3f} s  [min {lo:.3f}, max {hi:.3f}, {nr} runs]"
              f"  {1e9 * t / k:6.1f} ns/compression{sc}")
    print("\nextrapolated (per-compression basis):")
    for r in rows:
        if r["kind"] == "extrapolated" and r["method"].endswith("compression"):
            print(f"  {r['implementation']:21s} N{r['n']} h={r['h']} w={r['w']}  {r['wall_s']:10.0f} s"
                  f" = {r['wall_s'] / 3600:7.2f} h   ({r['sha256_blocks']:.3e} compressions)")


if __name__ == "__main__":
    main()
