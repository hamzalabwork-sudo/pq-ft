#!/usr/bin/env bash
# Build and benchmark the Plonky2 (FRI/Goldilocks/Poseidon) version of the patch-compliance
# statement in Docker, and write results/zk_stark.csv.
#
#   zk/stark/run.sh [RUNS]          (default RUNS=20 for multi-threaded, 10 for single-threaded)
#
# No host Rust toolchain is needed. Crates are cached in the Docker volume pqft-stark-cargo and
# build output in pqft-stark-target. If a TLS-intercepting proxy/antivirus is in the way, set
# PQFT_CA_PEM to its root certificate (PEM); it is added to the container's trust store only.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
runs="${1:-20}"
runs1="${RUNS_SINGLE:-10}"
image="${RUST_IMAGE:-rust:1-bookworm}"
mkdir -p "$repo/results"
out="$repo/results/zk_stark.csv"

to_docker_path() { if command -v cygpath >/dev/null 2>&1; then cygpath -m "$1"; else echo "$1"; fi; }
work="$(to_docker_path "$here")"
ca_args=()
if [[ -n "${PQFT_CA_PEM:-}" ]]; then ca_args=(-v "$(to_docker_path "$PQFT_CA_PEM"):/ca/extra.pem:ro"); fi

export MSYS_NO_PATHCONV=1
docker run --rm "${ca_args[@]}" \
  -v "$work:/work" -v pqft-stark-cargo:/usr/local/cargo/registry -v pqft-stark-target:/target \
  -e CARGO_TARGET_DIR=/target -e RUSTC_BOOTSTRAP=1 -w /work "$image" bash -c '
set -euo pipefail
if [[ -f /ca/extra.pem ]]; then
  cp /ca/extra.pem /usr/local/share/ca-certificates/extra.crt && update-ca-certificates >/dev/null 2>&1
  export CARGO_HTTP_CAINFO=/etc/ssl/certs/ca-certificates.crt
fi
cargo build --release --locked >&2
echo "# host: $(grep -m1 "model name" /proc/cpuinfo | cut -d: -f2 | xargs); nproc=$(nproc); $(rustc --version)"
echo "system,version,config,zk,threads,rows_statement,degree_bits,rate_bits,queries,pow_bits,cap_height,fri_arity_bits,num_challenges,conj_bits,unique_decoding_bits,johnson_query_bits,runs,prove_med_s,prove_min_s,prove_max_s,witgen_med_ms,witgen_min_ms,witgen_max_ms,verify_med_ms,verify_min_ms,verify_max_ms,proof_bytes,compressed_proof_bytes,public_field_elems,rss_after_build_mb,peak_rss_mb,build_s"
B=/target/release/pqft-stark
$B conj zk '"$runs"' neg
$B prov zk '"$runs"' neg
$B conj nozk '"$runs"'
$B prov nozk '"$runs"'
RAYON_NUM_THREADS=1 $B conj zk '"$runs1"'
RAYON_NUM_THREADS=1 $B prov zk '"$runs1"'
' > "$out"
echo "wrote $out" >&2
