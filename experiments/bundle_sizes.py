"""Exact byte sizes of a device update bundle for each witness signature scheme.

Builds a real log of `size` manifests, publishes checkpoints with real (or, for
Falcon/SLH-DSA, size-accurate modelled) signatures, and measures what a device
downloads to (a) adopt a new checkpoint and (b) check one manifest's inclusion
and non-revocation. Also reports Cortex-M4 verification cycles for the k witness
signatures from published pqm4 numbers (lbi.pq.costs).

LMS witnesses: witness_verify_cycles_m4 uses the EXPECTED SHA-256 block count of one
verification of the actual cosignature message (lbi.pq.costs.lms_verify_blocks, exact
expectation over message digests) x SHA256_BLOCK_CYCLES_M4, the same basis as Table I. The
metered blocks of the k cosignatures on this checkpoint are reported alongside
(witness_sha256_blocks_metered), as are the largest attainable count and the loose
p*(2^w-1) bound for one verification. Hybrid witnesses: Ed25519 + ML-DSA-44 published cycles.

Skip-operator-signature variant (*_skip_opsig): the device does not receive or verify the
operator's signature (non-equivocation rests on the k cosignatures alone): the adoption
bundle shrinks by KEY_ID_LEN + |sigma_L| bytes and the metered operator-verification blocks.

Usage:  python -m experiments.bundle_sizes [--log2-size 20] [--k 4] [--n 5]
Output: results/bundle_sizes.csv and a LaTeX table body on stdout.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

from lbi.app.firmware import Manifest
from lbi.crypto.hashing import metered
from lbi.log.checkpoint import KEY_ID_LEN, cosig_message
from lbi.log.tlog import TransparencyLog
from lbi.log.verifier import DeviceVerifier, TrustPolicy
from lbi.log.witness import Witness
from lbi.merkle.sparse import SparseMerkleTree, key_of, verify_non_membership
from lbi.pq import lms as L
from lbi.pq.costs import COSTS, SHA256_BLOCK_CYCLES_M4, lms_scheme_params, lms_verify_blocks
from lbi.pq.schemes import get_scheme

WITNESS_SCHEMES = ["ed25519", "ml-dsa-44", "ml-dsa-65", "ml-dsa-87", "falcon-512",
                   "slh-dsa-sha2-128s", "lms-m24_h10-w8", "hybrid-ed25519-ml-dsa-44"]
OPERATOR = "lms-m24_h10-w8"  # log-indexed operator key (C2)


def run(log2_size: int, k: int, n: int, revoked: int, smt_depth: int, operator: str = OPERATOR) -> list[dict]:
    size = 1 << log2_size
    op_scheme = get_scheme(operator)
    op_key = op_scheme.keygen(b"operator")
    origin = "fleet.example/firmware"

    # the revocation tree (R revoked manifests) is committed in every checkpoint
    smt = SparseMerkleTree(smt_depth)
    for i in range(revoked):
        smt.set(key_of(b"revoked-%d" % i, smt_depth), b"r")
    # the target entry is a realistic signed manifest: encoding + ML-DSA-44 vendor signature.
    # The device receives it anyway (common to every design, not counted in the bundle bytes),
    # but hashing it into the inclusion leaf is part of the inclusion check.
    manifest = Manifest("sensor-v2", 7, hashlib.sha256(b"image").digest())
    entry = manifest.encode() + hashlib.shake_256(b"vendor-sig").digest(get_scheme("ml-dsa-44").sig_size)

    log = TransparencyLog(origin, op_scheme, op_key, log_indexed=True)
    log.revocations = smt
    for i in range(size - 64):
        log.append(b"manifest-%d" % i)
    first = log.checkpoint()
    for i in range(size - 64, size - 1):
        log.append(b"manifest-%d" % i)
    log.append(entry)
    second = log.checkpoint()
    cons = log.consistency_proof(first.checkpoint.size, second.checkpoint.size)
    incl = log.inclusion_proof(size - 1, size)

    target = key_of(manifest.encode(), smt_depth)
    nonmem = smt.prove(target)
    with metered() as m_smt:
        assert verify_non_membership(target, nonmem, smt.root, smt_depth)

    # the device's operator-signature check alone (for the skip-operator-signature variant)
    with metered() as m_op:
        assert op_scheme.verify(op_key.pk, second.checkpoint.log_message(), second.log_sig)

    rows = []
    for wname in WITNESS_SCHEMES:
        ws_scheme = get_scheme(wname)
        witnesses = [Witness(f"w{i}", ws_scheme, ws_scheme.keygen(b"w%d" % i), op_scheme, op_key.pk,
                             origin, log_indexed=True) for i in range(n)]
        for w in witnesses:  # witnesses already saw `first`
            w.last = first
            w.seen[first.checkpoint.epoch] = first
        scp = second.with_cosigs([])
        for w in witnesses[:k]:
            cs, why = w.cosign(scp, cons, now=1)
            assert cs is not None, why
            scp.cosigs.append(cs)
        policy = TrustPolicy(origin, op_scheme, op_key.pk, {w.name: (w.scheme, w.key.pk) for w in witnesses},
                             k, log_indexed=True)
        dev = DeviceVerifier(policy, trusted=first.checkpoint)
        with metered() as m_adopt:
            ok, why = dev.adopt(scp, cons)
        assert ok, why
        with metered() as m_incl:
            assert dev.check_inclusion(entry, size - 1, incl)

        with metered() as m_wit:  # the k cosignature verifications alone
            for c in scp.cosigs:
                assert ws_scheme.verify(ws_scheme_pk(witnesses, c.witness), cosig_message(scp.checkpoint, c.time), c.sig)
        cosig_msg = len(cosig_message(scp.checkpoint, scp.cosigs[0].time))
        cost = COSTS.get(wname)
        lms_blocks = {}
        if cost and cost.verify_cycles_m4:
            wcyc, basis = cost.verify_cycles_m4 * k, "published cycles (lbi.pq.costs)"
        elif wname.startswith("hybrid-ed25519-"):
            wcyc = k * (COSTS["ed25519"].verify_cycles_m4 + COSTS[wname.removeprefix("hybrid-ed25519-")].verify_cycles_m4)
            basis = "published cycles, Ed25519 + PQ component"
        elif wname.startswith("lms-"):
            lp, op = (f(x) for f, x in zip((L.lms_params, L.lmots_params), lms_scheme_params(wname)))
            lms_blocks = {c: lms_verify_blocks(lp, op, cosig_msg, c)["total"] for c in ("expected", "max", "bound")}
            wcyc = round(k * lms_blocks["expected"] * SHA256_BLOCK_CYCLES_M4)
            basis = f"expected SHA-256 blocks x {SHA256_BLOCK_CYCLES_M4}"
        else:
            wcyc, basis = None, ""
        rows.append({
            "operator_scheme": operator,
            "witness_scheme": wname,
            "modelled": ws_scheme.modelled,
            "k": k, "n": n, "log_size": size,
            "checkpoint_bytes": scp.wire_size(),
            "operator_sig_bytes": len(scp.log_sig),
            "cosig_bytes_total": sum(len(c.sig) + 12 for c in scp.cosigs),
            "consistency_bytes": 32 * len(cons),
            "adopt_bytes": scp.wire_size() + 32 * len(cons),
            "inclusion_bytes": 32 * len(incl),
            "nonrevocation_bytes": nonmem.wire_size(),
            "adopt_sha256_blocks": m_adopt.blocks,  # hashing done by the device (LMS op sig + proofs)
            "inclusion_sha256_blocks": m_incl.blocks,  # includes hashing the entry into its leaf
            "entry_bytes": len(entry),  # signed manifest: common to all designs, not in the bundle
            "nonrevocation_sha256_blocks": m_smt.blocks,
            "witness_verify_cycles_m4": wcyc,
            # --- added in revision (columns appended; earlier columns unchanged) ---
            "witness_verify_basis": basis,
            "log_msg_bytes": len(second.checkpoint.log_message()),
            "cosig_msg_bytes": cosig_msg,
            "witness_sha256_blocks_metered": m_wit.blocks,
            "lms_witness_verify_blocks_expected": round(lms_blocks["expected"], 2) if lms_blocks else "",
            "lms_witness_verify_blocks_max": lms_blocks.get("max", ""),
            "lms_witness_verify_blocks_bound": lms_blocks.get("bound", ""),
            "operator_verify_sha256_blocks": m_op.blocks,
            "adopt_bytes_skip_opsig": scp.wire_size() + 32 * len(cons) - (KEY_ID_LEN + len(scp.log_sig)),
            "adopt_sha256_blocks_skip_opsig": m_adopt.blocks - m_op.blocks,
        })
    return rows


def ws_scheme_pk(witnesses: list, name: str) -> bytes:
    return next(w.key.pk for w in witnesses if w.name == name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log2-size", type=int, default=20)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--revoked", type=int, default=1000)
    ap.add_argument("--smt-depth", type=int, default=256)
    a = ap.parse_args()
    rows = run(a.log2_size, a.k, a.n, a.revoked, a.smt_depth)
    out = Path("results")
    out.mkdir(exist_ok=True)
    with open(out / "bundle_sizes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        cyc = r["witness_verify_cycles_m4"]
        ms = f"{cyc / 168e3:.1f}" if cyc else "--"
        mark = "$^\\dagger$" if r["modelled"] else ""
        print(f"{r['witness_scheme']}{mark} & {r['cosig_bytes_total']:,} & {r['adopt_bytes']:,} & "
              f"{r['inclusion_bytes']} & {r['nonrevocation_bytes']} & {ms} \\\\")


if __name__ == "__main__":
    main()
