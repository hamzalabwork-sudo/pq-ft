#!/usr/bin/env bash
# Reproduce the Tamarin analysis of formal/pqft.spthy.
#
#   ./formal/run.sh            # build the image (if needed) and run all configurations
#   TIMEOUT=3600 ./formal/run.sh
#
# Requires: docker, curl, sha256sum (Linux, macOS with coreutils, or Git Bash).
# Results go to formal/output/: one log and one proof file (*.proofs.spthy)
# per configuration, plus summary.txt with the verdicts and wall-clock times.
set -euo pipefail

cd "$(dirname "$0")"
export MSYS_NO_PATHCONV=1                 # Git Bash: do not rewrite /work
HERE="$(pwd -W 2>/dev/null || pwd)"       # Windows path under Git Bash

IMAGE=pqft-tamarin:1.12.0
TIMEOUT="${TIMEOUT:-3600}"                # seconds per configuration
TAMARIN_URL=https://github.com/tamarin-prover/tamarin-prover/releases/download/1.12.0/tamarin-prover-1.12.0-linux64-ubuntu.tar.gz
TAMARIN_SHA256=201be06f469e47cff554df6ca93db8366fc2c69d70c61fcbd1370a1074b469c6
MAUDE_URL=https://github.com/maude-lang/Maude/releases/download/Maude3.5.1/Maude-3.5.1-linux-x86_64.zip
MAUDE_SHA256=72ed1ca87e3b3d0dfc6ee1436baf154bf04c45ff97d521bec040c5e8dfc8f92c

fetch() {  # url sha256 file
  if [ ! -f "$3" ] || ! echo "$2  $3" | sha256sum -c - >/dev/null 2>&1; then
    curl -fsSL -o "$3" "$1"
  fi
  echo "$2  $3" | sha256sum -c -
}

mkdir -p .cache output
fetch "$TAMARIN_URL" "$TAMARIN_SHA256" .cache/tamarin-prover-1.12.0-linux64-ubuntu.tar.gz
fetch "$MAUDE_URL"   "$MAUDE_SHA256"   .cache/Maude-3.5.1-linux-x86_64.zip
docker build -q -t "$IMAGE" . >/dev/null

tamarin() {  # tamarin-prover arguments...
  docker run --rm -v "$HERE:/work" --entrypoint timeout "$IMAGE" \
    --signal=KILL "$TIMEOUT" tamarin-prover --derivcheck-timeout=120 "$@"
}

SUMMARY=output/summary.txt
{
  echo "Tamarin analysis of pqft.spthy, $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  tamarin --version 2>&1 | grep -E '^(Tamarin|Maude) version'
  echo "Timeout per configuration: ${TIMEOUT}s"
  echo "Host: $(uname -srm); CPUs visible to Docker: $(docker info --format '{{.NCPU}}')"
} > "$SUMMARY"

# configuration name, then tamarin-prover flags
run() {
  local name=$1; shift
  local t0 t1 rc=0
  t0=$(date +%s)
  tamarin "$@" --output="output/$name.proofs.spthy" pqft.spthy \
    > "output/$name.log" 2>&1 || rc=$?
  t1=$(date +%s)
  {
    echo
    echo "== $name: tamarin-prover $* pqft.spthy"
    echo "   wall clock $((t1 - t0)) s, exit code $rc$( [ $rc -eq 137 ] && echo ' (killed by timeout)')"
    sed -n '/summary of summaries/,$p' "output/$name.log" \
      | grep -E 'processing time|\((all-traces|exists-trace)\)' || true
  } >> "$SUMMARY"
}

# 1. Main model: n = 5, k = 4, f = 2.  All lemmas of the default variant.
run core_n5_k4_f2 --prove

# 2. Append-only variant (W5 with abstract histories), n = 5, k = 4, f = 2.
run append_n5_k4_f2 -D=APPEND \
  --prove=exec_honest_accept --prove=exec_two_epochs \
  --prove=witness_epochs_increase --prove=witness_unique_per_epoch \
  --prove=witness_history_grows \
  --prove=non_equivocation --prove=append_only_no_fork

# 3. Negative sanity check: f = 3 >= 2k - n.  The attack must be found.
run attack_n5_k4_f3 -D=F3 \
  --prove=witness_epochs_increase --prove=witness_unique_per_epoch \
  --prove=equivocation_attack_epoch2 --prove=non_equivocation

cat "$SUMMARY"
