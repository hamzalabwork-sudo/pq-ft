"""Challenge-response freshness for clockless devices (lbi.log.freshness, rule W11): cost and the
clockless variant of the A7 freeze attack.

    python -m experiments.freshness_nonce

Cost (results/freshness_nonce.csv). Everything a device receives or hashes is produced and checked
by the real code: k = 4 of n = 5 ML-DSA-44 witnesses sign real freshness messages, the device runs
ClocklessFreshness.accept, and a hash meter counts its SHA-256 compression blocks (nonce PRF,
inclusion proof). Bytes on the wire:
  per_device  k x (4-B key id + signature); the device's own checkpoint is not resent;
  batched     the same k signatures over the batch root (identical for every device of the batch,
              so they can be multicast) + a unicast part per device: 4-B leaf index, 4-B batch size
              and the inclusion proof (32 B per hash). The root is recomputed, not sent.
Device cycles: k x the pqm4 ML-DSA-44 verification figure (lbi.pq.costs; the device stops after the
k-th valid signature, checked via stats) + metered SHA-256 blocks x SHA256_BLOCK_CYCLES_M4, the
conventions of experiments/bundle_sizes.py; ms at 168 MHz. pqm4 measures verification of a short
fixed message; the ~150-B freshness message adds at most a few Keccak permutations to ML-DSA's
message hash, which is not modelled. Witness work: signatures per 1,000 device checks, and the
time of one ML-DSA-44 signature taken from results/liboqs_speed.csv (median of the measured runs,
liboqs 0.17.0 AVX2 and OpenSSL), not re-measured here. LoRaWAN: EU868 DR0 (51-B application
payload), frames without and with the 3-B TS004 fragment header, downlink airtime and receive
energy from lbi.iot.radio. The 16-B nonce is piggybacked on an existing uplink.

A7, clockless (results/freshness_nonce_a7.csv). The attack harness's PQ-FT world
(experiments.attacks.LogWorld: log-indexed LMS operator, ML-DSA-44 vendor and witnesses, k = 4 of
n = 5), with devices that have no clock (no max_age, now = None). The network withholds checkpoint
C2 that logs a security patch and keeps serving C1; several adversary strategies are executed.
"""
from __future__ import annotations

import copy
import csv
import math
import os
import statistics
from pathlib import Path

from lbi.app.firmware import UpdatePackage
from lbi.crypto.hashing import metered
from lbi.iot.radio import (EU868_MAX_APP_PAYLOAD, EU868_SF, TS004_FRAG_HEADER, LORAWAN_OVERHEAD, frag_frames,
                           lora_time_on_air, lorawan_eu868)
from lbi.log.checkpoint import KEY_ID_LEN, TIME_LEN
from lbi.log.freshness import (INDEX_LEN, NONCE_LEN, ClocklessFreshness, FreshnessCosignature, NonceBatch,
                               freshness_batch_message, freshness_message)
from lbi.log.tlog import TransparencyLog
from lbi.log.verifier import DeviceVerifier, TrustPolicy
from lbi.log.witness import Witness
from lbi.merkle.sparse import SparseMerkleTree
from lbi.pq.costs import COSTS, SHA256_BLOCK_CYCLES_M4
from lbi.pq.schemes import get_scheme

ROOT = Path(__file__).resolve().parents[1]
ML = get_scheme("ml-dsa-44")
K, N = 4, 5
BATCHES = [1, 10, 100, 1000, 10000]
DR = 0
F_HZ = 168e6


# --- cost ---------------------------------------------------------------------------------------
def _world(log2_size: int = 20):
    """A checkpoint of a 2^20-entry log, cosigned by n ML-DSA-44 witnesses (log-indexed LMS operator,
    as in bundle_sizes). The tree is built from leaf hashes only (no entries stored)."""
    op = get_scheme("lms-m24_h10-w8")
    ok = op.keygen(b"operator")
    log = TransparencyLog("fleet.example/firmware", op, ok, log_indexed=True)
    log.revocations = SparseMerkleTree(256)  # checkpoints carry a revocation root, as in bundle_sizes
    for i in range(1 << log2_size):
        log.append(b"manifest-%d" % i)
    scp = log.checkpoint()
    ws = [Witness(f"w{i}", ML, ML.keygen(b"w%d" % i), op, ok.pk, log.origin, log_indexed=True) for i in range(N)]
    for w in ws:
        cs, why = w.cosign(scp, [], now=1)
        assert cs is not None, why
        scp.cosigs.append(cs)
    policy = TrustPolicy(log.origin, op, ok.pk, {w.name: (w.scheme, w.key.pk) for w in ws}, K, log_indexed=True)
    return scp, ws, policy


def _device(scp, policy, secret: bytes) -> ClocklessFreshness:
    dev = DeviceVerifier(copy.deepcopy(policy))
    ok, why = dev.adopt(scp, [], now=None)
    assert ok, why
    return ClocklessFreshness(dev, secret)


def _dr0(nbytes: int) -> dict:
    """Downlink frames, airtime and receive energy at EU868 DR0, without and with the TS004 header."""
    radio = lorawan_eu868(DR)
    payload = EU868_MAX_APP_PAYLOAD[DR]
    rx = radio.receive(nbytes)
    frames_h, full, last = frag_frames(nbytes, payload, TS004_FRAG_HEADER)
    t_h = full * radio.airtime(payload) + (radio.airtime(last + TS004_FRAG_HEADER) if last else 0.0)
    return {"frames": rx["frames"], "airtime_s": rx["airtime_s"], "rx_energy_mj": rx["rx_energy_mj"],
            "frames_ts004": frames_h, "airtime_s_ts004": t_h,
            "rx_energy_mj_ts004": t_h * radio.rx_current_a * radio.voltage * 1e3}


def _sign_ms() -> dict[str, float]:
    path = ROOT / "results" / "liboqs_speed.csv"
    out = {}
    if path.exists():
        with open(path) as fh:
            rows = [r for r in csv.DictReader(fh) if r["scheme"] == "ml-dsa-44"]
        for impl in ("liboqs-avx2", "openssl"):
            xs = [float(r["sign_ms"]) for r in rows if r["implementation"] == impl]
            if xs:
                out[impl] = statistics.median(xs)
    return out


def _adopt_bytes_mldsa() -> int | str:
    path = ROOT / "results" / "bundle_sizes.csv"
    if not path.exists():
        return ""
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r["witness_scheme"] == "ml-dsa-44":
                return int(r["adopt_bytes"])
    return ""


def cost_rows() -> list[dict]:
    scp, ws, policy = _world()
    cp = scp.checkpoint
    verify_cyc = COSTS["ml-dsa-44"].verify_cycles_m4
    sign_ms = _sign_ms()
    adopt_bytes = _adopt_bytes_mldsa()
    radio = lorawan_eu868(DR)
    sf = EU868_SF[DR]
    # the nonce rides on an existing uplink: extra time on air for 16 more bytes (here: on an
    # otherwise empty uplink of LORAWAN_OVERHEAD + 1 bytes)
    up0 = LORAWAN_OVERHEAD + 1
    uplink_extra_s = lora_time_on_air(up0 + NONCE_LEN, sf, crc=True) - lora_time_on_air(up0, sf, crc=True)
    rows = []

    def row(variant, batch, unicast, shared, blocks, verifies, msg_len, witness_sigs_per_1000, agg_blocks, note):
        total = unicast + shared
        cyc = verifies * verify_cyc + blocks * SHA256_BLOCK_CYCLES_M4
        r = {"variant": variant, "witness_scheme": "ml-dsa-44", "k": K, "n": N, "batch_size": batch,
             "uplink_nonce_bytes": NONCE_LEN, "uplink_extra_airtime_s_dr0": round(uplink_extra_s, 4),
             "signed_message_bytes": msg_len,
             "shared_bytes": shared, "unicast_bytes": unicast, "device_bytes_total": total,
             "inclusion_proof_hashes": (unicast - 2 * INDEX_LEN) // 32 if batch else 0,
             "device_ml_dsa_verifies": verifies, "device_sha256_blocks": blocks,
             "device_cycles_m4": cyc, "device_ms_168mhz": round(cyc / F_HZ * 1e3, 2),
             "witness_signatures_per_1000_checks": witness_sigs_per_1000,
             "witness_sign_ms_liboqs_avx2_per_1000_checks": (round(witness_sigs_per_1000 * sign_ms["liboqs-avx2"], 3)
                                                              if "liboqs-avx2" in sign_ms else ""),
             "witness_sign_ms_openssl_per_1000_checks": (round(witness_sigs_per_1000 * sign_ms["openssl"], 3)
                                                          if "openssl" in sign_ms else ""),
             "aggregator_sha256_blocks_per_1000_checks": agg_blocks,
             "time_based_refresh_bytes": K * (KEY_ID_LEN + TIME_LEN + ML.sig_size),
             "adopt_bytes_if_new_checkpoint": adopt_bytes,
             "note": note}
        for tag, nbytes in (("unicast", unicast), ("total", total)):
            for k2, v in _dr0(nbytes).items():
                r[f"dr0_{tag}_{k2}"] = round(v, 4) if isinstance(v, float) else v
        # gateway downlink for 1,000 checks: the shared part once per batch (multicast), the unicast
        # part once per device (no retransmissions, no MAC commands)
        uni, sh = _dr0(unicast), (_dr0(shared) if shared else None)
        per_batch = 1000 / batch if batch else 0
        r["gateway_dr0_frames_per_1000_checks"] = round(1000 * uni["frames"] + (per_batch * sh["frames"] if sh else 0), 1)
        r["gateway_dr0_airtime_s_per_1000_checks"] = round(
            1000 * uni["airtime_s"] + (per_batch * sh["airtime_s"] if sh else 0), 1)
        rows.append(r)

    # per-device responses
    fd = _device(scp, policy, b"dev-0")
    with metered() as m_nonce:
        nonce = fd.challenge()
    resp = [w.cosign_nonce(nonce)[0] for w in ws]
    with metered() as m:
        ok, why = fd.accept(resp)
    assert ok, why
    assert fd.stats["sig_verifies"] == K
    wire = K * (KEY_ID_LEN + ML.sig_size)
    assert wire == sum(KEY_ID_LEN + len(r.sig) for r in resp[:K])
    row("per_device", 0, wire, 0, m.blocks + m_nonce.blocks, fd.stats["sig_verifies"],
        len(freshness_message(cp, nonce)), 1000, 0,
        f"nonce PRF {m_nonce.blocks} SHA-256 block(s); unicast = k signatures with key ids")

    # batched responses
    for b in BATCHES:
        devs = [_device(scp, policy, b"dev-%d" % i) for i in range(min(b, 3))]
        mine = [d.challenge() for d in devs]
        nonces = mine + [os.urandom(NONCE_LEN) for _ in range(b - len(mine))]
        with metered() as m_agg:
            batch = NonceBatch(nonces)
            proofs = [batch.proof(i) for i in range(b)]
        sigs = [w.cosign_nonce_batch(batch.root, batch.size)[0] for w in ws]
        shared = K * (KEY_ID_LEN + ML.sig_size)
        blocks, unicast = [], []
        for i, d in enumerate(devs):
            with metered() as m:
                ok, why = d.accept(sigs, batch=proofs[i])
            assert ok, why
            assert d.stats["sig_verifies"] == K
            blocks.append(m.blocks)
            unicast.append(proofs[i].wire_size())
        worst = max(range(len(devs)), key=lambda i: (unicast[i], blocks[i]))
        hashes = math.ceil(math.log2(b)) if b > 1 else 0
        assert max(len(p.proof) for p in proofs) == hashes
        # the largest proof in the batch (RFC 9162 trees: some leaves have one hash less)
        p_max = max(proofs, key=lambda p: len(p.proof))
        assert len(proofs[worst].proof) == len(p_max.proof)  # the measured device has a longest proof
        agg_per_1000 = round(m_agg.blocks * 1000 / b, 1)
        row("batched", b, p_max.wire_size(), shared, blocks[worst] + m_nonce.blocks, K,
            len(freshness_batch_message(cp, batch.root, b)), round(1000 / b, 3), agg_per_1000,
            f"shared part multicast once per batch; aggregator blocks: building the tree and all {b} inclusion "
            f"proofs with the prototype's MerkleTree; "
            f"device blocks: nonce PRF + leaf + {len(proofs[worst].proof)} node hashes (measured device)")

    # LMS witnesses: the cosigning key cannot sign per nonce; a separate stateless ML-DSA-44 key answers
    r = dict(rows[0])
    r.update(variant="per_device_lms_witnesses", witness_scheme="lms-m24_h10-w8 + ml-dsa-44 freshness key",
             note=f"stateful witness keys never sign per nonce; each witness also holds an ML-DSA-44 freshness key; "
                  f"device stores n x {ML.pk_size} B = {N * ML.pk_size} B of extra public keys; same response "
                  f"bytes and device cost as per_device (structure checked in tests/test_freshness_nonce.py)")
    rows.append(r)
    return rows


# --- A7 for a clockless device ------------------------------------------------------------------
def a7_rows() -> list[dict]:
    from experiments.attacks import LogWorld  # the harness's PQ-FT world (log-indexed LMS, ML-DSA-44)

    def world():
        w = LogWorld("pqft")
        s1 = w.release(1, b"fw v1")
        c1 = w.publish(0)
        dev = w.device()
        dev.verifier.policy.max_age = None  # no clock
        ok, why = dev.install(w.package(s1, dev), now=None)
        assert ok, why
        patch = w.release(2, b"security patch")
        c2 = w.publish(10)
        return w, dev, c1, c2, patch

    def clockless_install(dev, fd, pkg):
        if fd is not None and not fd.fresh:
            return False, "stale view: freshness check failed (possible censorship)"
        return dev.install(pkg, now=None)

    rows = []

    def add(strategy, outcome, why, note=""):
        rows.append({"attack": "A7-clockless", "design": "pqft", "strategy": strategy, "outcome": outcome,
                     "device_result": why, "note": note})
        print(f"  {strategy:58s} {outcome:3s} {why}")

    # (0) no challenge-response: the clockless device has no freshness check at all
    w, dev, c1, c2, patch = world()
    ok, why = dev.install(UpdatePackage(patch, 0, [], None, c1, []), now=None)
    add("no challenge-response (clockless baseline)", "X" if "stale view" not in why else "D", why,
        "censorship undetected: the device keeps its old view indefinitely")

    def fresh_dev():
        w, dev, c1, c2, patch = world()
        return w, dev, ClocklessFreshness(dev.verifier, b"victim"), c1, c2, patch

    # (1) the adversary relays the nonce to all witnesses but withholds C2
    w, dev, fd, c1, c2, patch = fresh_dev()
    nonce = fd.challenge()
    honest = [x.cosign_nonce(nonce)[0] for x in w.witnesses]
    _, why = fd.accept(honest)
    ok, why2 = clockless_install(dev, fd, UpdatePackage(patch, 0, [], None, c1, []))
    add("relay nonce, withhold C2", "D" if not fd.fresh and "stale view" in why2 else "X", why)

    # (2) plus the two Byzantine witnesses sign (C1, N)
    w, dev, fd, c1, c2, patch = fresh_dev()
    nonce = fd.challenge()
    byz = [FreshnessCosignature(x.name, c1.checkpoint, x.scheme.sign(x.key.sk, freshness_message(c1.checkpoint, nonce)))
           for x in w.witnesses[:2]]
    honest = [x.cosign_nonce(nonce)[0] for x in w.witnesses[2:]]
    _, why = fd.accept(byz + honest)
    add("2 Byzantine witnesses sign (C1, N), withhold C2", "D" if not fd.fresh else "X", why)

    # (3) replay responses recorded at an earlier check (before C2)
    w = LogWorld("pqft")
    s1 = w.release(1, b"fw v1")
    c1 = w.publish(0)
    dev = w.device()
    dev.verifier.policy.max_age = None
    dev.install(w.package(s1, dev), now=None)
    fd = ClocklessFreshness(dev.verifier, b"victim")
    old_nonce = fd.challenge()
    recorded = [x.cosign_nonce(old_nonce)[0] for x in w.witnesses]
    assert fd.accept(recorded)[0]
    w.release(2, b"security patch")
    w.publish(10)
    fd.challenge()
    _, why = fd.accept(recorded)
    add("replay responses from an earlier check", "D" if not fd.fresh else "X", why)

    # (4) batched responses, withhold C2
    w, dev, fd, c1, c2, patch = fresh_dev()
    nonce = fd.challenge()
    batch = NonceBatch([os.urandom(NONCE_LEN) for _ in range(500)] + [nonce] + [os.urandom(NONCE_LEN) for _ in range(499)])
    sigs = [x.cosign_nonce_batch(batch.root, batch.size)[0] for x in w.witnesses]
    byz = [FreshnessCosignature(x.name, c1.checkpoint, x.scheme.sign(
        x.key.sk, freshness_batch_message(c1.checkpoint, batch.root, batch.size))) for x in w.witnesses[:2]]
    _, why = fd.accept(byz + sigs, batch=batch.proof(500))
    add("batched (1,000 nonces), 2 Byzantine sign C1, withhold C2", "D" if not fd.fresh else "X", why)

    # (5) the adversary forwards the honest answers with C2: the device adopts C2 and sees the patch
    w, dev, fd, c1, c2, patch = fresh_dev()
    nonce = fd.challenge()
    honest = [x.cosign_nonce(nonce)[0] for x in w.witnesses]
    cons = w.log.consistency_proof(c1.checkpoint.size, c2.checkpoint.size)
    ok, why = fd.accept(honest, scp=c2, consistency=cons)
    ok2, why2 = clockless_install(dev, fd, w.package(patch, dev))
    add("forward honest answers with C2 (no attack)", "ok" if ok and ok2 else "fail", f"{why}; install: {why2}",
        "the device adopts C2 and installs the patch")

    # (6) beyond the bound: 3 Byzantine witnesses (f = 3 >= 2k - n) and one honest witness that lags
    w = LogWorld("pqft")
    s1 = w.release(1, b"fw v1")
    c1 = w.publish(0)
    dev = w.device()
    dev.verifier.policy.max_age = None
    dev.install(w.package(s1, dev), now=None)
    w.release(2, b"security patch")
    c2 = w.log.checkpoint()
    w.cosign_all(c2, w.log, 10, witnesses=[w.witnesses[i] for i in (0, 2, 3, 4)])  # w1 (honest) lags
    fd = ClocklessFreshness(dev.verifier, b"victim")
    nonce = fd.challenge()
    lag = w.witnesses[1].cosign_nonce(nonce)[0]
    byz = [FreshnessCosignature(x.name, c1.checkpoint, x.scheme.sign(x.key.sk, freshness_message(c1.checkpoint, nonce)))
           for x in w.witnesses[2:]]
    _, why = fd.accept([lag] + byz)
    add("f = 3 Byzantine + 1 lagging honest witness (outside f < 2k - n)", "X" if fd.fresh else "D", why,
        "shows the bound is needed")
    return rows


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    print("A7 for a clockless device (PQ-FT world of experiments.attacks):")
    a7 = a7_rows()
    _write(ROOT / "results" / "freshness_nonce_a7.csv", a7)
    rows = cost_rows()
    _write(ROOT / "results" / "freshness_nonce.csv", rows)
    for r in rows:
        print(f"{r['variant']:26s} B={r['batch_size']:>6} shared {r['shared_bytes']:>6,} B unicast {r['unicast_bytes']:>6,} B "
              f"blocks {r['device_sha256_blocks']:>3} cycles {r['device_cycles_m4']:>10,.0f} ({r['device_ms_168mhz']} ms) "
              f"DR0 unicast {r['dr0_unicast_frames']} frames ({r['dr0_unicast_frames_ts004']} w/ TS004), "
              f"total {r['dr0_total_frames']} ({r['dr0_total_frames_ts004']}); witness sigs/1000 checks "
              f"{r['witness_signatures_per_1000_checks']}")
    print("wrote results/freshness_nonce.csv and results/freshness_nonce_a7.csv")


if __name__ == "__main__":
    main()
