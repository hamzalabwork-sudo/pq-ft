#!/usr/bin/env sh
# Static analysis of the patch-compliance circuit with circomspect (Trail of Bits).
#
#   sh zk/circomspect.sh            (from the repository root; needs Docker, no host Rust)
#
# circomspect 0.9.0 is built from crates.io (cargo install --locked) inside the official rust image,
# pinned by digest below, and run with the repository mounted read-only. Output at all levels
# (--level INFO) goes to results/circomspect.txt.
#
#   run 1  zk/circuits/compliance.circom, with -L node_modules so that its circomlib includes resolve.
#          circomspect reports only on templates defined in its input files (here Compliance and
#          MerkleRoot); included library templates are parsed but not reported on.
#   run 2  the 14 circomlib 2.0.5 files that compliance.circom includes, directly or transitively,
#          given as input files so that their templates are analysed and reported on too.
#   run 3  the main component compiled for the default configuration by experiments/zk_compliance.py
#          (zk/build/main/compliance_l20_s32.circom: Compliance(20, 20, 32, 32), public logRoot, devRoot,
#          revRoot, vMin, epoch).
#   run 4  zk/circuits/compliance_bound.circom (device-rooted binding: ComplianceBound, which includes
#          compliance.circom and circomlib's EdDSAPoseidonVerifier).
#   run 5  the 6 further circomlib 2.0.5 files that EdDSAPoseidonVerifier includes (eddsaposeidon,
#          escalarmulany, escalarmulfix, babyjub, montgomery, mux3).
#   run 6  the main component compiled by experiments/zk_log_compliance.py for the bound circuit
#          (zk/build/main/logc_bound_l20_s32.circom: ComplianceBound(20, 20, 32, 32)); skipped if absent.
#   run 7  zk/circuits/compliance_policy.circom (per-class policy: PolicyMinimum, CompliancePolicy and
#          ComplianceBoundPolicy; it includes compliance_bound.circom, so no further circomlib files).
#   run 8  the main component compiled by experiments/zk_policy_compliance.py for the bound policy circuit
#          (zk/build/main/logc_policy_bound_l20_s32_p8.circom: ComplianceBoundPolicy(20, 20, 32, 32, 8));
#          skipped if absent.
#
# EXTRA_CA: optional path to a PEM root certificate appended to the container's CA bundle, for hosts
# whose antivirus or proxy intercepts TLS (on the authors' host: Avast Web/Mail Shield). Not needed
# otherwise. The compiled circomspect is cached in the docker volume pqft-circomspect-cargo.
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
IMAGE="rust:1.100.1-slim-bookworm@sha256:e7e97f5b70b6b2ddad4aa07a235d2cf56863618ea254483aebf9e93fbac6f3bc"
VERSION=0.9.0
OUT="$ROOT/results/circomspect.txt"

set --
if [ -n "${EXTRA_CA:-}" ]; then set -- -v "$EXTRA_CA:/extra-ca.pem:ro"; fi

# MSYS_NO_PATHCONV stops Git Bash on Windows from rewriting the container paths.
MSYS_NO_PATHCONV=1 docker run --rm \
  -v "$ROOT:/repo:ro" \
  -v pqft-circomspect-cargo:/opt/cargo \
  "$@" \
  -e CARGO_HOME=/opt/cargo/home \
  "$IMAGE" sh -c '
    set -eu
    if [ -f /extra-ca.pem ]; then
      cat /etc/ssl/certs/ca-certificates.crt /extra-ca.pem > /tmp/ca.pem
      export CARGO_HTTP_CAINFO=/tmp/ca.pem SSL_CERT_FILE=/tmp/ca.pem
    fi
    cargo install circomspect --version '"$VERSION"' --locked --root /opt/cargo/cs >/dev/null 2>&1 \
      || cargo install circomspect --version '"$VERSION"' --locked --root /opt/cargo/cs
    CS=/opt/cargo/cs/bin/circomspect
    cd /repo/zk
    echo "# circomspect: $(cargo install --list --root /opt/cargo/cs | head -1) (cargo install circomspect --version '"$VERSION"' --locked)"
    echo "# image: '"$IMAGE"', $(rustc --version)"
    echo "# circomlib: $(grep "\"version\"" node_modules/circomlib/package.json | tr -d " ,")"
    LIB=node_modules/circomlib/circuits
    CIRCOMLIB="$LIB/aliascheck.circom $LIB/binsum.circom $LIB/bitify.circom $LIB/comparators.circom
      $LIB/compconstant.circom $LIB/gates.circom $LIB/poseidon.circom $LIB/poseidon_constants.circom
      $LIB/switcher.circom $LIB/smt/smthash_poseidon.circom $LIB/smt/smtlevins.circom
      $LIB/smt/smtverifier.circom $LIB/smt/smtverifierlevel.circom $LIB/smt/smtverifiersm.circom"
    run() { echo; echo "## $1: circomspect --level INFO -L node_modules $2" | tr -s " \n" " "; echo
            shift; $CS --level INFO -L node_modules $1 2>&1 || echo "# exit status $?"; }
    run "run 1" "circuits/compliance.circom"
    run "run 2" "$CIRCOMLIB"
    run "run 3" "build/main/compliance_l20_s32.circom"
    run "run 4" "circuits/compliance_bound.circom"
    run "run 5" "$LIB/eddsaposeidon.circom $LIB/escalarmulany.circom $LIB/escalarmulfix.circom $LIB/babyjub.circom
      $LIB/montgomery.circom $LIB/mux3.circom"
    if [ -f build/main/logc_bound_l20_s32.circom ]; then run "run 6" "build/main/logc_bound_l20_s32.circom"; fi
    run "run 7" "circuits/compliance_policy.circom"
    if [ -f build/main/logc_policy_bound_l20_s32_p8.circom ]; then
      run "run 8" "build/main/logc_policy_bound_l20_s32_p8.circom"; fi
  ' > "$OUT"
echo "wrote $OUT"
