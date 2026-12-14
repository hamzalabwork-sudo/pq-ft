"""RQ1: the property-under-attack matrix (Table II), executed.

    python -m experiments.attacks

Every cell for PQ-FT, PQ-FT-cl, B1, B2 and B2-PQ comes from running the attack
against the prototype with real signatures, except where the ``basis`` column says
otherwise:
  executed         the attack ran; the outcome is what the code did;
  by-construction  the attack ran, but the outcome follows from an assumption
                   (e.g. a PQ signature cannot be forged, so a garbage one is used);
  copied           the cell re-uses another executed cell (stated in the note);
  reasoned         not executed (B3: Ethereum consensus is outside the prototype).

Outcome codes: P prevented (device rejects), D detected (transferable evidence or a
stale view), X accepted/undetected, -- not applicable. "P (D)": prevented; detected
too if the adversary submits its fork to at least one honest witness (a rational
adversary that knows it cannot reach k cosignatures does not, and is only prevented).

Designs
  pqft     log-indexed LMS operator, ML-DSA-44 vendor, witnesses and promises, k=4 of n=5
  pqft-cl  same with Ed25519 everywhere
  b1       Ed25519 operator-signed Merkle registry with promises, no witnesses (k=0)
  b2       PoA chain, 5 Ed25519 validators, light-client devices (A9: re-anchored before
           Q-day by a validator-set change to ML-DSA-44, see b2_A9)
  b2-pq    the same chain with ML-DSA-44 validators and vendor
"""
from __future__ import annotations

import copy
import csv
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

from lbi.app.firmware import FirmwareDevice, Manifest, SignedManifest, UpdatePackage, Vendor
from lbi.baseline.minichain import LightClientDevice, PoAChain, encode_valset, update_for
from lbi.consensus.protocols import run_cosign
from lbi.consensus.sim import CryptoTiming
from lbi.log.checkpoint import Checkpoint, Cosignature, SignedCheckpoint, cosig_message
from lbi.log.promise import audit_promise, verify_broken_promise
from lbi.log.tlog import TransparencyLog
from lbi.log.verifier import DeviceVerifier, TrustPolicy
from lbi.log.witness import Witness
from lbi.merkle.sparse import SparseMerkleTree, key_of
from lbi.pq.lms import lms_sig_index, lms_verify
from lbi.pq.schemes import KeyPair, get_scheme

from experiments.lms_forgery import (DeterministicLMS, ReuseLeak, forge, forge_with_C, leak_from_reuse,
                                     success_probability)

ROOT = Path(__file__).resolve().parents[1]
ED, ML = get_scheme("ed25519"), get_scheme("ml-dsa-44")
LMS = get_scheme("lms-m24_h5-w4")
LMS_PLAIN = get_scheme("lms-m24_h5-w4")
ORIGIN, CLASS = "vendor.example/fw-log", "sensor-v2"
N_W, K = 5, 4  # f < 2k - n  =>  up to 2 Byzantine witnesses
F_SAFE = 2 * K - N_W - 1
MAX_AGE = 100  # freshness bound T (time units)


@dataclass
class Cell:
    outcome: str
    observed: bool
    note: str
    basis: str = "executed"


# =============================================================================
# Log-based designs: PQ-FT, PQ-FT-cl, B1
# =============================================================================
class LogWorld:
    def __init__(self, design: str, n_w: int = None, k: int = None):
        n_w, k = n_w or N_W, k or K
        self.design = design
        pq = design == "pqft"
        self.vendor_scheme = ML if pq else ED
        op = LMS if pq else ED
        self.op_key = op.keygen(b"operator-" + design.encode())
        self.log = TransparencyLog(ORIGIN, op, self.op_key, log_indexed=pq)
        self.log.revocations = SparseMerkleTree()
        self.promise_scheme = ML if pq else ED
        self.log.set_promise_key(self.promise_scheme, self.promise_scheme.keygen(b"promise-" + design.encode()))
        n = 0 if design == "b1" else n_w
        ws = ML if pq else ED
        self.witnesses = [Witness(f"w{i}", ws, ws.keygen(b"w%d" % i), op, self.op_key.pk, ORIGIN, log_indexed=pq,
                                  complete_w6=True) for i in range(n)]
        self.policy = TrustPolicy(ORIGIN, op, self.op_key.pk, {w.name: (w.scheme, w.key.pk) for w in self.witnesses},
                                  0 if design == "b1" else k, log_indexed=pq,
                                  max_age=None if design == "b1" else MAX_AGE)
        self.vendor = Vendor(self.vendor_scheme, self.vendor_scheme.keygen(b"vendor-" + design.encode()))

    def release(self, seq: int, image: bytes) -> SignedManifest:
        sm = self.vendor.sign(CLASS, seq, image)
        self.log.append(sm.entry())
        return sm

    def cosign_all(self, scp: SignedCheckpoint, log: TransparencyLog, now: int, witnesses=None) -> list[str]:
        reasons = []
        for w in witnesses if witnesses is not None else self.witnesses:
            old = w.last.checkpoint.size if w.last else 0
            new = scp.checkpoint.size
            proof = log.consistency_proof(old, new) if old <= new else []
            audit = log.entry_audit(old, new) if old <= new else None  # complete W6: the new entries
            cs, why = w.cosign(scp, proof, now, log.revocation_delta(old, new), audit=audit)
            reasons.append(why)
            if cs is not None:
                scp.cosigs.append(cs)
        return reasons

    def publish(self, now: int) -> SignedCheckpoint:
        scp = self.log.checkpoint()
        self.cosign_all(scp, self.log, now)
        return scp

    def device(self) -> FirmwareDevice:
        return FirmwareDevice(DeviceVerifier(copy.deepcopy(self.policy)), self.vendor_scheme, self.vendor.key.pk,
                              CLASS)

    def package(self, sm: SignedManifest, dev: FirmwareDevice, scp: SignedCheckpoint | None = None,
                log: TransparencyLog | None = None) -> UpdatePackage:
        log = log or self.log
        scp = scp or log.latest
        size = scp.checkpoint.size
        idx = log.entries.index(sm.entry())
        t = dev.verifier.trusted
        cons = log.consistency_proof(t.size, size) if t is not None and t.size <= size else []
        return UpdatePackage(sm, idx, log.inclusion_proof(idx, size), log.revocation_proof(sm.revocation_id()),
                             scp, cons)

    def evidence(self) -> int:
        return sum(len(w.evidence) for w in self.witnesses)


def setup(design: str, n_w: int = None, k: int = None) -> tuple[LogWorld, FirmwareDevice, FirmwareDevice,
                                                                 SignedManifest]:
    w = LogWorld(design, n_w, k)
    s1 = w.release(1, b"fw v1")
    w.publish(0)
    victim, other = w.device(), w.device()
    for d in (victim, other):
        ok, why = d.install(w.package(s1, d), now=1)
        assert ok, why
    return w, victim, other, s1


def fork_with(w: LogWorld, entry_sm: SignedManifest) -> tuple[TransparencyLog, SignedCheckpoint]:
    """The (compromised) operator builds a private branch containing entry_sm."""
    fork = copy.deepcopy(w.log)
    fork.append(entry_sm.entry())
    return fork, fork.checkpoint()


def forged_cosigs(w: LogWorld, scp: SignedCheckpoint, signers, now: int) -> None:
    for x in signers:
        scp.cosigs.append(Cosignature(x.name, now, x.scheme.sign(x.key.sk, cosig_message(scp.checkpoint, now))))


def byzantine_fork_attempt(w: LogWorld, victim: FirmwareDevice, sm: SignedManifest, fork: TransparencyLog,
                           fscp: SignedCheckpoint, now: int) -> tuple[str, str]:
    """Run a fork attack twice: (i) rational adversary, cosigned only by the F_SAFE
    Byzantine witnesses; (ii) the fork is also submitted to the honest witnesses.
    Returns (outcome, note)."""
    byz = w.witnesses[:F_SAFE]
    v1 = copy.deepcopy(victim)
    s1 = SignedCheckpoint(fscp.checkpoint, fscp.log_sig)
    forged_cosigs(w, s1, byz, now)
    ok1, why1 = v1.install(w.package(sm, v1, s1, fork), now=now + 1)
    s2 = SignedCheckpoint(fscp.checkpoint, fscp.log_sig)
    forged_cosigs(w, s2, byz, now)
    reasons = w.cosign_all(s2, fork, now, witnesses=w.witnesses[F_SAFE:])
    ok2, why2 = victim.install(w.package(sm, victim, s2, fork), now=now + 1)
    if ok1 or ok2:
        return "X", f"victim accepted ({'rational' if ok1 else 'submitted'} variant)"
    ev = w.evidence()
    out = "P (D)" if ev else "P"
    if not w.witnesses:
        out = "P"
    return out, (f"rational: {why1}; submitted to honest witnesses: refused ({set(reasons)}), "
                 f"{ev} evidence records; device: {why2}; {F_SAFE} Byzantine witnesses")


def log_A1(design: str) -> Cell:
    """Split view: a compromised operator shows one device a private branch with a
    vendor-signed malicious image; F_SAFE witnesses are Byzantine and cosign it."""
    w, victim, other, _ = setup(design)
    branch_point = copy.deepcopy(w.log)  # the operator keeps its pre-release state
    s2 = w.release(2, b"fw v2")
    w.publish(10)
    ok_other, _ = other.install(w.package(s2, other), now=11)
    assert ok_other
    evil = w.vendor.sign(CLASS, 2, b"MALICIOUS targeted image")
    fork = branch_point
    fork.append(evil.entry())
    fscp = SignedCheckpoint(fork.checkpoint().checkpoint, fork.latest.log_sig)  # a second epoch-1 checkpoint
    if design == "b1":
        ok, why = victim.install(w.package(evil, victim, fscp, fork), now=13)
        return Cell("X" if ok else "P", True, "victim installed the targeted image; no evidence" if ok else why)
    out, note = byzantine_fork_attempt(w, victim, evil, fork, fscp, 12)
    return Cell(out, True, note)


def log_A2(design: str) -> Cell:
    w, victim, _, s1 = setup(design)
    s2 = w.release(2, b"fw v2")
    w.publish(10)
    assert victim.install(w.package(s2, victim), now=11)[0]
    ok, why = victim.install(w.package(s1, victim), now=12)  # replay the old, validly signed v1
    old_cp = w.log.checkpoints[0]
    ok2, why2 = victim.verifier.adopt(old_cp, [], 12)
    return Cell("X" if ok or ok2 else "P", True, f"{why}; old checkpoint: {why2}")


def log_A3(design: str) -> Cell:
    """Revoked image: v2 is logged, then revoked (a revocation entry); the network
    offers v2 with the newest checkpoint."""
    w, victim, _, _ = setup(design)
    s2 = w.release(2, b"fw v2 (vulnerable)")
    w.publish(10)
    w.log.revoke(s2.revocation_id())
    w.publish(20)  # a revocation-only checkpoint: the revocation entry grows the tree
    ok, why = victim.install(w.package(s2, victim), now=21)
    # a re-signed copy of the same manifest, logged again, stays revoked (revocation names
    # the manifest, not the signature bytes; ML-DSA signatures are randomised)
    again = w.vendor.sign(CLASS, 2, b"fw v2 (vulnerable)")
    if again.entry() not in w.log.entries:
        w.log.append(again.entry())
    w.publish(30)
    ok2, why2 = victim.install(w.package(again, victim), now=31)
    return Cell("X" if ok or ok2 else "P", True, f"{why}; re-signed and re-logged copy: {why2}")


def log_A11(design: str) -> Cell:
    """Revocation removal: (i) after a revocation has been published, the compromised operator
    publishes a consistent extension whose revocation root no longer contains it; (ii) the operator
    logs a new revocation entry but leaves its key out of the revocation root (complete W6)."""
    w, victim, _, _ = setup(design)
    s2 = w.release(2, b"fw v2 (vulnerable)")
    w.log.revoke(s2.revocation_id())
    w.publish(10)
    bad = copy.deepcopy(w.log)
    bad.revocations, bad.revocation_ops = SparseMerkleTree(), []  # rebuilt without the revocation
    bad.append(b"heartbeat")
    fscp = bad.checkpoint()
    # (ii) a second vulnerable release whose revocation is logged but never inserted
    w2, victim2, _, _ = setup(design)
    s3 = w2.release(2, b"fw v2 (vulnerable, revoked later)")
    w2.publish(10)
    omit = copy.deepcopy(w2.log)
    keep = copy.deepcopy(omit.revocations)
    omit.revoke(s3.revocation_id())
    omit.revocations, omit.revocation_ops = keep, omit.revocation_ops[:-1]  # entry logged, key left out
    oscp = omit.checkpoint()
    if design == "b1":
        ok, why = victim.install(w.package(s2, victim, fscp, bad), now=13)
        ok2, why2 = victim2.install(w2.package(s3, victim2, oscp, omit), now=13)
        return Cell("X" if ok or ok2 else "P", True,
                    ("revoked image installed from an un-revoked checkpoint; no evidence" if ok else why)
                    + "; logged revocation left out of the root: "
                    + ("installed, detectable only by a monitor" if ok2 else why2))
    out, note = byzantine_fork_attempt(w, victim, s2, bad, fscp, 12)
    out2, note2 = byzantine_fork_attempt(w2, victim2, s3, omit, oscp, 12)
    worst = out if out == out2 else ("X" if "X" in (out, out2) else "P")
    return Cell(worst, True, f"(i) revocation dropped: {note}; (ii) logged revocation left out of the root "
                f"(complete W6): {note2}")


def log_A4(design: str) -> Cell:
    """Stolen operator key: the thief extends the log with a malicious entry and shows it to a device."""
    w, victim, _, _ = setup(design)
    evil = w.vendor.sign(CLASS, 2, b"MALICIOUS image signed with a coerced vendor key")
    if design == "b1":  # no witnesses: a private branch suffices
        fork, fscp = fork_with(w, evil)
        ok, why = victim.install(w.package(evil, victim, fscp, fork), now=11)
        return Cell("X" if ok else "P", True, "private branch " + ("accepted, invisible to others" if ok else why))
    # endpoint (i): a private conflicting history shown only to the victim (as in A1)
    fork = copy.deepcopy(w.log)          # the thief's branch point
    w.release(2, b"honest v2")
    w.publish(5)                          # the public history moves on, cosigned by the witnesses
    fork.append(evil.entry())
    fscp = fork.checkpoint()              # conflicts with what the witnesses cosigned
    w.cosign_all(fscp, fork, 10)
    priv = copy.deepcopy(victim)
    ok_p, why_p = priv.install(w.package(evil, priv, fscp, fork), now=11)
    # endpoint (ii): public inclusion and installation of the validly signed malicious manifest
    w, victim, _, _ = setup(design)
    thief = copy.deepcopy(w.log)  # the thief holds the key and the log state
    thief.append(evil.entry())
    scp = thief.checkpoint()
    w.cosign_all(scp, thief, 10)  # a consistent extension: honest witnesses cosign it ...
    ok, why = victim.install(w.package(evil, victim, scp, thief), now=11)
    public = all(x.last is not None and x.last.checkpoint == scp.checkpoint for x in w.witnesses)
    # ... so the entry is in the checkpoint every witness now serves: monitors see it.
    # (A private branch instead is A1: refused by the witnesses.)
    return Cell("D" if public else ("X" if ok else "P"), True,
                f"(i) private conflicting history: device {'installed' if ok_p else 'rejected, ' + why_p}; "
                f"(ii) public: device {'installed' if ok else 'rejected'}; malicious entry publicly witnessed: "
                f"{public}; whether a monitor recognises the release as malicious is not modelled")


def log_A5(design: str) -> Cell:
    if design == "b1":
        return Cell("--", False, "no replication or witnesses", "")
    t = CryptoTiming(1e-4, 1e-4)
    s = ML if design == "pqft" else ED
    safe = all(run_cosign(s, t, N_W, seed=i, byzantine=(0,) + tuple(range(1, F_SAFE + 1)), k=K).safe for i in range(5))
    unsafe = any(not run_cosign(s, t, N_W, seed=i, byzantine=(0,) + tuple(range(1, F_SAFE + 2)), k=K).safe
                 for i in range(5))
    return Cell("P" if safe else "X", True, f"equivocating log + {F_SAFE} Byzantine witnesses safe: {safe}; "
                f"+{F_SAFE + 1}: unsafe {unsafe}")


def unforgeable_like(scheme, sig: bytes) -> bytes:
    """What an adversary without the key can send: garbage of the right length that, for a
    stateful (LMS) scheme, carries the signature's one-time-key index."""
    return sig[:4] + bytes(len(sig) - 4) if scheme.stateful else bytes(len(sig))


def log_A6(design: str) -> Cell:
    """Quantum forgery: the adversary knows every classical private key and forges vendor,
    operator and witness signatures for a malicious image."""
    w, victim, _, _ = setup(design)
    m_sch = w.vendor_scheme
    if m_sch.pq:
        # cannot forge an ML-DSA vendor signature; try with a garbage signature and forged classical parts
        m = Manifest(CLASS, 2, hashlib.sha256(b"MALICIOUS").digest())
        evil = SignedManifest(m, bytes(m_sch.sig_size))
    else:
        evil = w.vendor.sign(CLASS, 2, b"MALICIOUS")  # forged with the recovered key
    fork, fscp = fork_with(w, evil)
    # the operator signature can be forged only if the operator key is classical; a PQ one is
    # replaced by garbage that keeps the one-time-key index, so it passes the index check (W2)
    # and is rejected by signature verification, not by its format
    log_sig = fscp.log_sig if not w.log.scheme.pq else unforgeable_like(w.log.scheme, fscp.log_sig)
    fscp = SignedCheckpoint(fscp.checkpoint, log_sig)
    classical = [x for x in w.witnesses if not x.scheme.pq]
    forged_cosigs(w, fscp, classical, 20)
    ok, why = victim.install(w.package(evil, victim, fscp, fork), now=21)
    return Cell("X" if ok else "P", True, why if not ok else "installed attacker image",
                "by-construction" if m_sch.pq else "executed")


def log_A7(design: str) -> Cell:
    """Censorship: the network withholds a security patch and keeps serving the old view. Variant:
    the f Byzantine witnesses also re-cosign the old checkpoint, once with the current time and once
    with a far-future time, to keep the frozen device fresh."""
    w, victim, _, _ = setup(design)
    patch = w.release(2, b"security patch")
    w.publish(10)
    # the victim never receives the new checkpoint; at time 150 it checks its view with a stale package
    old = w.log.checkpoints[0]
    stale_pkg = UpdatePackage(patch, 0, [], None, old, [])
    probe = copy.deepcopy(victim)
    ok, why = victim.install(stale_pkg, now=150)
    if "stale view" not in why:
        return Cell("X", True, "no way to notice the withheld patch")
    if not w.witnesses:
        return Cell("D", True, why)
    notes = []
    for t in (150, 150 + 50 * MAX_AGE):  # present, then far-future cosignature times
        byz = SignedCheckpoint(old.checkpoint, old.log_sig, list(old.cosigs))
        forged_cosigs(w, byz, w.witnesses[:F_SAFE], t)
        ok2, why2 = copy.deepcopy(probe).install(UpdatePackage(patch, 0, [], None, byz, []), now=150)
        if "stale view" not in why2:
            return Cell("X", True, f"{F_SAFE} Byzantine witnesses kept the frozen device fresh (t={t}): {why2}")
        notes.append(f"t={t}: {why2}")
    return Cell("D", True, f"{why}; {F_SAFE} Byzantine re-cosignatures of the old checkpoint ({'; '.join(notes)})")


def log_A10(design: str) -> Cell:
    """Selective censorship: the compromised operator accepts a security patch (and signs
    an inclusion promise for it) but never logs it, while it keeps logging other entries
    and publishing fresh, witnessed checkpoints. B1 additionally shows the vendor's
    monitor a different branch that does contain the patch."""
    w, victim, _, _ = setup(design)
    patch = w.vendor.sign(CLASS, 2, b"security patch")
    vendor_view = copy.deepcopy(w.log)
    promise = w.log.submit(patch.entry(), censor=True)
    w.log.append(b"other vendor entry")
    scp = w.publish(50)
    fresh_ok, _ = victim.verifier.adopt(scp, w.log.consistency_proof(victim.verifier.trusted.size,
                                                                       scp.checkpoint.size), 51)
    fresh = fresh_ok and victim.verifier.is_fresh(51)
    ok, why = victim.install(UpdatePackage(patch, 0, [], None), now=51)  # patch reaches it out of band
    assert not ok
    if design == "b1":
        vendor_view.append(patch.entry())
        vendor_view.append(b"other vendor entry")
        vscp = vendor_view.checkpoint()  # an equivocating checkpoint shown only to the vendor
        ev = audit_promise(promise, w.promise_scheme, w.log.promise_key.pk, vscp, vendor_view.entries,
                           w.log.scheme, w.op_key.pk)
        return Cell("X" if ev is None else "D", True,
                    f"device cannot install the patch ({why}) and cannot tell; the vendor's view contains it, "
                    f"so its promise audit finds nothing (evidence: {ev is not None})")
    ev = audit_promise(promise, w.promise_scheme, w.log.promise_key.pk, scp, w.log.entries,
                       w.log.scheme, w.op_key.pk)
    # an independent party checks the evidence with the operator's two public keys only
    third = ev is not None and verify_broken_promise(ev, w.promise_scheme, w.log.promise_key.pk,
                                                     w.log.scheme, w.op_key.pk)
    size = f"{ev.wire_size()} B, of which {32 * (1 + len(ev.proof))} B leaf and proof" if ev else "none"
    return Cell("D" if third else "X", True,
                f"device stays fresh ({fresh}) but cannot install the patch ({why}); the vendor audits its "
                f"promise against the witnessed checkpoint: broken-promise evidence {ev is not None}, "
                f"checked by a third party without the log {third} ({size})")


def log_A8(design: str) -> Cell:
    """Stale signer state: the operator is restored from a backup and signs a *different*
    checkpoint for an epoch that was already used."""
    if design == "pqft-cl":
        return Cell("--", False, "no stateful signatures", "")
    if design == "b1":
        # B1 with a conventional (stateful, not log-indexed) LMS key
        key = LMS_PLAIN.keygen(b"b1-lms")
        log = TransparencyLog(ORIGIN, LMS_PLAIN, key)
        log.append(b"a")
        backup = copy.deepcopy(log)
        s1 = log.checkpoint()
        backup.append(b"b")
        s2 = backup.checkpoint()  # restored key: same one-time index, different message
        pol = TrustPolicy(ORIGIN, LMS_PLAIN, key.pk, {}, 0)
        d1, d2 = DeviceVerifier(pol), DeviceVerifier(pol)
        both = d1.adopt(s1, [])[0] and d2.adopt(s2, [])[0]
        from lbi.pq.lms import lms_sig_index
        reused = lms_sig_index(s1.log_sig) == lms_sig_index(s2.log_sig)
        return Cell("X" if both and reused else "P", True,
                    f"B1 with conventional LMS and no witnesses (k=0; nobody else sees either checkpoint): "
                    f"one-time index reused={reused}, both accepted={both}")
    w, victim, _, _ = setup(design)
    backup = copy.deepcopy(w.log)
    w.release(2, b"fw v2")
    w.publish(10)
    restored = backup  # operator restored from the backup: epoch counter and key state roll back
    evil = w.vendor.sign(CLASS, 2, b"different v2")
    restored.append(evil.entry())
    scp = restored.checkpoint()  # same epoch (and so same LMS index) as the published one
    reasons = w.cosign_all(scp, restored, 11)
    ok, why = victim.install(w.package(evil, victim, scp, restored), now=12)
    return Cell("X" if ok else ("D, P" if w.evidence() else "P"), True,
                f"witnesses: {set(reasons)}; device: {why}")


# --- A8, executed forgery: what a reused one-time key buys the adversary ------------
# Operator key LMS_SHA256_M24_H5 / LMOTS_SHA256_N24_W8 (26 Winternitz chains): with
# w = 8 the C' grind is feasible in pure Python; with the w = 4 parameter set of the
# other cells it is not (success_probability gives the expected attempts).
OP_W8 = DeterministicLMS("LMS_SHA256_M24_H5", "LMOTS_SHA256_N24_W8")
VENDOR_DET = DeterministicLMS("LMS_SHA256_M24_H5", "LMOTS_SHA256_N24_W4")  # deterministic PQ vendor key
A8F_REUSED = 4  # epochs signed between the backup and the restore = one-time indices reused afterwards
# C' values found by forge() (attempt t uses C' = u24(t), t = 0, 1, 2, ..., so attempts = t + 1)
# in the reference grind (log_A8_forgery(regrind=True), or `python -m experiments.attacks
# --regrind`), with the attempts and the wall time it took: single-threaded CPython 3.14.6 on
# an Intel Core (family 6, model 151; Windows 11), 2026-12-10. Everything signed in these
# scenarios is deterministic, so the leaked digits, and hence these C', are the same in every
# run; forge_with_C re-checks the digit condition and lms_verify checks the forgery.
A8F_C: dict[str, int | None] = {"conventional": 168801312, "same-epoch": 33545238, "later-epoch": 14278680}
A8F_GRIND: dict[str, tuple[int, float] | None] = {"conventional": (168801313, 271.5),
                                                  "same-epoch": (33545239, 47.3),
                                                  "later-epoch": (14278681, 24.3)}


class ForgeryWorld(LogWorld):
    """n=5 ML-DSA-44 witnesses, k=4; operator key OP_W8, conventional or log-indexed."""

    def __init__(self, log_indexed: bool):
        self.design = "a8-forgery"
        self.vendor_scheme = VENDOR_DET
        self.op_key = OP_W8.keygen(b"a8f-operator")
        self.log = TransparencyLog(ORIGIN, OP_W8, self.op_key, log_indexed=log_indexed)
        self.log.revocations = SparseMerkleTree()
        self.witnesses = [Witness(f"w{i}", ML, ML.keygen(b"w%d" % i), OP_W8, self.op_key.pk, ORIGIN,
                                  log_indexed=log_indexed) for i in range(N_W)]
        self.policy = TrustPolicy(ORIGIN, OP_W8, self.op_key.pk,
                                  {x.name: (x.scheme, x.key.pk) for x in self.witnesses}, K,
                                  log_indexed=log_indexed, max_age=MAX_AGE)
        self.vendor = Vendor(VENDOR_DET, VENDOR_DET.keygen(b"a8f-vendor"))


def _a8f_leaks(pk: bytes, signed: list[SignedCheckpoint]) -> dict[int, tuple[ReuseLeak, float]]:
    """Attacker: group the signatures it has seen by one-time index; every index seen
    with two different messages leaks. Returns index -> (leak, per-attempt success prob.)."""
    by_q: dict[int, SignedCheckpoint] = {}
    out = {}
    for s in signed:
        q = lms_sig_index(s.log_sig)
        first = by_q.setdefault(q, s)
        if first.checkpoint != s.checkpoint and q not in out:
            leak = leak_from_reuse(pk, first.checkpoint.log_message(), first.log_sig,
                                   s.checkpoint.log_message(), s.log_sig)
            out[q] = (leak, success_probability(leak.mins, leak.ots))
    return out


def _a8f_forge(leak: ReuseLeak, msg: bytes, label: str, regrind: bool) -> tuple[bytes, int, float, bool]:
    """Forged signature on msg; returns (sig, attempts, seconds, ground_in_this_run)."""
    c = A8F_C[label]
    if c is not None and not regrind:
        att, secs = A8F_GRIND[label]
        return forge_with_C(leak, msg, c.to_bytes(leak.ots.n, "big")), att, secs, False
    f = forge(leak, msg)
    t = int.from_bytes(f.C, "big")
    print(f"  [A8 forgery grind] {label}: q={leak.q} C'=u24({t}) after {f.attempts} attempts, {f.seconds:.1f} s")
    return f.sig, f.attempts, f.seconds, True


def _a8f_extension(w: LogWorld, base: TransparencyLog, entry: bytes, epoch: int) -> tuple[TransparencyLog, Checkpoint]:
    """The attacker's view of the public log, extended by one entry (it holds no key)."""
    att = copy.deepcopy(base)
    att.key = None
    att.append(entry)
    return att, Checkpoint(ORIGIN, att.size, att.tree.root(), epoch, att.revocations.root)


def log_A8_forgery(regrind: bool = False) -> tuple[str, dict]:
    """(a) Conventional stateful LMS operator with witnesses: restored from a backup it
    reuses A8F_REUSED one-time indices; an outsider holding only the published
    checkpoints forges the operator signature on a future-epoch checkpoint carrying an
    entry the operator never logged. (b) Log-indexed LMS (PQ-FT): every reuse is a second
    checkpoint for a seen epoch (W4); a forgery exists only at index q = e - e0 and is
    refused for epoch e (already cosigned, W4) and for any later epoch (W2)."""
    R = A8F_REUSED
    res: dict = {"params": f"{OP_W8.lms.name}/{OP_W8.ots.name}"}

    # ---- (a) conventional LMS + witnesses ---------------------------------------
    w = ForgeryWorld(log_indexed=False)
    v1 = w.release(1, b"fw v1")
    w.publish(0)
    dev = w.device()
    assert dev.install(w.package(v1, dev), now=1)[0]
    backup = w.log.key.sk.snapshot()  # HSM backup (key state next_q = 1)
    for i in range(R):
        w.release(2 + i, b"fw v%d" % (2 + i))
        w.publish(10 + i)
    w.log.key = KeyPair(backup, w.log.key.pk)  # restored: indices 1..R are used again
    for i in range(R):
        w.release(2 + R + i, b"fw v%d" % (2 + R + i))
        w.publish(20 + i)
    published = [w.log.checkpoints[e] for e in range(w.log.epoch + 1)]
    res["a_all_cosigned"] = all(len(s.cosigs) == N_W for s in published)
    res["a_evidence_after_reuse"] = w.evidence()
    leaks = _a8f_leaks(w.op_key.pk, published)
    res["a_reused_indices"] = sorted(leaks)
    res["a_expected_attempts"] = {q: round(1 / p) for q, (_, p) in leaks.items()}
    q = max(leaks, key=lambda x: leaks[x][1])  # the attacker picks the cheapest index
    leak = leaks[q][0]
    evil = w.vendor.sign(CLASS, 99, b"unreleased internal build, never submitted to the log")
    att, cp = _a8f_extension(w, w.log, evil.entry(), w.log.epoch + 1)
    sig, n_att, secs, ground = _a8f_forge(leak, cp.log_message(), "conventional", regrind)
    res["a"] = dict(q=q, expected=res["a_expected_attempts"][q], epoch=cp.epoch, attempts=n_att, seconds=round(secs, 1), ground_now=ground,
                    sig_valid=lms_verify(w.op_key.pk, cp.log_message(), sig))
    fscp = SignedCheckpoint(cp, sig)
    reasons = w.cosign_all(fscp, att, 30)
    ok, why = dev.install(w.package(evil, dev, fscp, att), now=31)
    res["a"].update(witnesses=reasons, device=why, installed=ok, evidence=w.evidence())
    # the honest operator publishes its own next epoch afterwards
    w.release(2 + 2 * R, b"fw v%d" % (2 + 2 * R))
    honest = w.log.checkpoint()
    res["a"]["honest_next"] = w.cosign_all(honest, w.log, 40)

    # ---- (b) log-indexed LMS (PQ-FT) --------------------------------------------
    w = ForgeryWorld(log_indexed=True)
    v1 = w.release(1, b"fw v1")
    w.publish(0)
    dev = w.device()
    assert dev.install(w.package(v1, dev), now=1)[0]
    snapshot = copy.deepcopy(w.log)  # backup of the whole log server, key state included
    for i in range(R):
        w.release(2 + i, b"fw v%d" % (2 + i))
        w.publish(10 + i)
    restored, refused = snapshot, []
    for i in range(R):  # the restored server signs its own epochs 1..R
        restored.append(w.vendor.sign(CLASS, 2 + R + i, b"restored-branch v%d" % i).entry())
        rs = restored.checkpoint()
        refused += w.cosign_all(rs, restored, 20 + i)
    res["b_reuse_refusals"] = sorted(set(refused))
    res["b_evidence_after_reuse"] = w.evidence()
    seen = [w.log.checkpoints[e] for e in range(w.log.epoch + 1)] + \
           [restored.checkpoints[e] for e in range(1, restored.epoch + 1)]
    leaks = _a8f_leaks(w.op_key.pk, seen)
    res["b_reused_indices"] = sorted(leaks)
    res["b_expected_attempts"] = {q: round(1 / p) for q, (_, p) in leaks.items()}
    q = max(leaks, key=lambda x: leaks[x][1])
    leak = leaks[q][0]
    evil = w.vendor.sign(CLASS, 99, b"unreleased internal build, never submitted to the log")
    # (b1) the reused epoch itself: e = q + e0 (e0 = 0), extending the epoch-(e-1) prefix
    prefix = copy.deepcopy(w.log)
    del prefix.entries[w.log.checkpoints[q - 1].checkpoint.size:]
    prefix.tree = type(w.log.tree)()
    for x in prefix.entries:
        prefix.tree.append(x)
    att, cp = _a8f_extension(w, prefix, evil.entry(), q)
    sig, n_att, secs, ground = _a8f_forge(leak, cp.log_message(), "same-epoch", regrind)
    fscp = SignedCheckpoint(cp, sig)
    ev0 = w.evidence()
    reasons = w.cosign_all(fscp, att, 30)
    ok, why = copy.deepcopy(dev).install(w.package(evil, dev, fscp, att), now=31)
    res["b_same"] = dict(q=q, expected=res["b_expected_attempts"][q], epoch=cp.epoch, attempts=n_att, seconds=round(secs, 1), ground_now=ground,
                         sig_valid=lms_verify(w.op_key.pk, cp.log_message(), sig), witnesses=reasons,
                         new_evidence=w.evidence() - ev0, device=why, installed=ok)
    # (b2) any later epoch: a consistent extension of the latest witnessed checkpoint
    att, cp = _a8f_extension(w, w.log, evil.entry(), w.log.epoch + 1)
    sig, n_att, secs, ground = _a8f_forge(leak, cp.log_message(), "later-epoch", regrind)
    fscp = SignedCheckpoint(cp, sig)
    reasons = w.cosign_all(fscp, att, 32)
    ok, why = copy.deepcopy(dev).install(w.package(evil, dev, fscp, att), now=33)
    res["b_later"] = dict(q=q, expected=res["b_expected_attempts"][q], epoch=cp.epoch, attempts=n_att, seconds=round(secs, 1), ground_now=ground,
                          sig_valid=lms_verify(w.op_key.pk, cp.log_message(), sig), witnesses=reasons,
                          device=why, installed=ok)

    a, b1, b2 = res["a"], res["b_same"], res["b_later"]
    note = (f"{res['params']}, {R} indices reused after restore. (a) conventional LMS + {N_W} witnesses: reuse "
            f"unnoticed (evidence {res['a_evidence_after_reuse']}); forged operator signature at q={a['q']} (cheapest reused index, expected {a['expected']:.2e} attempts) for future "
            f"epoch {a['epoch']} (C' found after {a['attempts']} attempts, {a['seconds']} s single-threaded"
            f"{'' if a['ground_now'] else ' in the recorded reference grind'}; valid={a['sig_valid']}); "
            f"witnesses: {set(a['witnesses'])}; device: {a['device']}; honest operator's next epoch afterwards: "
            f"{set(a['honest_next'])}. (b) log-indexed: reuse refused ({', '.join(res['b_reuse_refusals'])}), "
            f"{res['b_evidence_after_reuse']} evidence records; forgery at q={b1['q']} for epoch {b1['epoch']} "
            f"({b1['attempts']} attempts, valid={b1['sig_valid']}): witnesses {set(b1['witnesses'])}, device: "
            f"{b1['device']}; for later epoch {b2['epoch']} ({b2['attempts']} attempts, valid={b2['sig_valid']}): "
            f"witnesses {set(b2['witnesses'])}, device: {b2['device']}")
    return note, res


def log_A9(design: str) -> Cell:
    """Legacy-history forgery after Q-day. PQ-FT: a fleet that started fully classical
    and was re-anchored before Q-day (C3): PQ witnesses, and the operator and vendor keys
    migrated to LMS and ML-DSA-44. After Q-day the adversary knows every classical key
    and routes a forged extension through the honest PQ witnesses. PQ-FT-cl and B1:
    classical fleets without re-anchoring."""
    vendor_cl = Vendor(ED, ED.keygen(b"legacy-vendor"))
    legacy_op = ED.keygen(b"legacy-op")
    log = TransparencyLog(ORIGIN, ED, legacy_op)
    log.revocations = SparseMerkleTree()
    k = 0 if design == "b1" else K
    cl = [] if design == "b1" else [Witness(f"c{i}", ED, ED.keygen(b"c%d" % i), ED, log.key.pk, ORIGIN)
                                    for i in range(N_W)]
    legacy = [vendor_cl.sign(CLASS, i + 1, b"fw-%d" % i) for i in range(8)]
    for sm in legacy:
        log.append(sm.entry())

    def publish(witnesses, now):
        scp = log.checkpoint()
        for x in witnesses:
            old = x.last.checkpoint.size if x.last else 0
            cs, _ = x.cosign(scp, log.consistency_proof(old, scp.checkpoint.size), now,
                             log.revocation_delta(old, scp.checkpoint.size))
            if cs is not None:
                scp.cosigs.append(cs)
        return scp

    scp0 = publish(cl, 0)
    policy = TrustPolicy(ORIGIN, ED, log.key.pk, {x.name: (ED, x.key.pk) for x in cl}, k)
    dev = FirmwareDevice(DeviceVerifier(policy), ED, vendor_cl.key.pk, CLASS)
    ok, why = dev.install(UpdatePackage(legacy[-1], 7, log.inclusion_proof(7, 8),
                                        log.revocation_proof(legacy[-1].revocation_id()), scp0, []))
    assert ok, why
    note = ""
    if design == "pqft":
        # --- re-anchoring, before Q-day ---------------------------------------
        op_pq = LMS.keygen(b"pq-operator")
        e0 = log.rotate_key(LMS, op_pq, log_indexed=True)
        pq = [Witness(f"pq{i}", ML, ML.keygen(b"pq%d" % i), ED, legacy_op.pk, ORIGIN) for i in range(N_W)]
        for x in pq:
            x.rotate_log_key(LMS, op_pq.pk, e0, log_indexed=True)
        vendor_pq = Vendor(ML, ML.keygen(b"pq-vendor"))
        log.append(b"lbi-migration/v1\n" + op_pq.pk + vendor_pq.key.pk)
        star = publish(pq, 10)
        assert len(star.cosigs) == N_W
        policy.witnesses.update({x.name: (ML, x.key.pk) for x in pq})
        policy.pq_cutover_size = star.checkpoint.size
        policy.log_rotation = (e0, LMS, op_pq.pk, True)
        dev.migrate_vendor_key(ML, vendor_pq.key.pk)
        assert dev.verifier.adopt(star, log.consistency_proof(8, star.checkpoint.size))[0]
        v9 = vendor_pq.sign(CLASS, 9, b"fw-9")
        log.append(v9.entry())
        s1 = publish(pq, 20)
        i9 = log.entries.index(v9.entry())
        ok, why = dev.install(UpdatePackage(v9, i9, log.inclusion_proof(i9, s1.checkpoint.size),
                                            log.revocation_proof(v9.revocation_id()), s1,
                                            log.consistency_proof(star.checkpoint.size, s1.checkpoint.size)))
        assert ok, why
        base, ws_attack = s1.checkpoint.size, pq
    else:
        base, ws_attack = 8, []
    legacy_ok = all(dev.verifier.check_inclusion(sm.entry(), i, log.inclusion_proof(i, base))
                    for i, sm in enumerate(legacy))
    # --- Q-day: forge an extension with a malicious, classically signed image ---
    evil = vendor_cl.sign(CLASS, 99, b"MALICIOUS history")
    forged = copy.deepcopy(log)
    forged.append(evil.entry())
    cp = forged.checkpoint().checkpoint
    # the adversary recovers the legacy Ed25519 operator key (in PQ-FT it no longer signs: the
    # device expects the log-indexed LMS key, so the adversary sends a garbage LMS signature with
    # the right index, which passes the index check and fails signature verification)
    e0, lscheme, _, indexed = dev.verifier.policy.log_key(cp.epoch)
    if indexed:
        fscp = SignedCheckpoint(cp, (cp.epoch - e0).to_bytes(4, "big") + bytes(lscheme.sig_size - 4))
    else:
        fscp = SignedCheckpoint(cp, ED.sign(legacy_op.sk, cp.log_message()))
    for x in cl:  # forged with recovered classical witness keys
        fscp.cosigs.append(Cosignature(x.name, 30, ED.sign(x.key.sk, cosig_message(cp, 30))))
    reasons = []
    for x in ws_attack:  # ... and routed through the honest PQ witnesses
        old = x.last.checkpoint.size
        cs, r = x.cosign(fscp, forged.consistency_proof(old, cp.size), 30, forged.revocation_delta(old, cp.size))
        reasons.append(r)
        if cs is not None:
            fscp.cosigs.append(cs)
    idx = forged.entries.index(evil.entry())
    ok, why = dev.install(UpdatePackage(evil, idx, forged.inclusion_proof(idx, cp.size),
                                        forged.revocation_proof(evil.revocation_id()), fscp,
                                        forged.consistency_proof(base, cp.size)), now=31)
    if design == "pqft":
        note = f"honest PQ witnesses: {set(reasons)}; "
    return Cell("X" if ok else "P", True, f"{note}device: {why}; legacy entries still verifiable: {legacy_ok}")


def log_A9_ablation() -> str:
    """Witness-only re-anchoring (operator and vendor keys stay classical): the forged
    extension is a consistent extension, so honest PQ witnesses cosign it."""
    vendor_cl = Vendor(ED, ED.keygen(b"legacy-vendor"))
    op = ED.keygen(b"legacy-op")
    log = TransparencyLog(ORIGIN, ED, op)
    log.revocations = SparseMerkleTree()
    for i in range(8):
        log.append(vendor_cl.sign(CLASS, i + 1, b"fw-%d" % i).entry())
    pq = [Witness(f"pq{i}", ML, ML.keygen(b"pq%d" % i), ED, op.pk, ORIGIN) for i in range(N_W)]
    star = log.checkpoint()
    for x in pq:
        star.cosigs.append(x.cosign(star, [], 10, log.revocation_delta(0, 8))[0])
    policy = TrustPolicy(ORIGIN, ED, op.pk, {x.name: (ML, x.key.pk) for x in pq}, K,
                         pq_cutover_size=star.checkpoint.size)
    dev = FirmwareDevice(DeviceVerifier(policy), ED, vendor_cl.key.pk, CLASS, installed_seq=8)
    assert dev.verifier.adopt(star, [])[0]
    evil = vendor_cl.sign(CLASS, 99, b"MALICIOUS history")
    forged = copy.deepcopy(log)
    forged.append(evil.entry())
    fscp = forged.checkpoint()  # signed with the recovered operator key
    for x in pq:
        cs, _ = x.cosign(fscp, forged.consistency_proof(8, 9), 30, forged.revocation_delta(8, 9))
        if cs is not None:
            fscp.cosigs.append(cs)
    ok, why = dev.install(UpdatePackage(evil, 8, forged.inclusion_proof(8, 9), forged.revocation_proof(
        evil.revocation_id()), fscp, forged.consistency_proof(8, 9)), now=31)
    return f"witness-only re-anchoring: device {why}; the forged entry is publicly witnessed (D at best)"


def log_A12(design: str) -> Cell:
    """Withholding witnesses: two Byzantine witnesses never cosign (no equivocation, no
    evidence); the operator and the other witnesses are honest; a security patch is logged."""
    if design == "b1":
        return Cell("--", False, "no witnesses", "")
    res = {}
    for withhold in (1, 2):
        w, victim, _, _ = setup(design)
        patch = w.release(2, b"security patch")
        scp = w.log.checkpoint()
        w.cosign_all(scp, w.log, 10, witnesses=w.witnesses[withhold:])
        ok, why = victim.install(w.package(patch, victim, scp), now=11)
        res[withhold] = (ok, why, len(scp.cosigs))
        if withhold == 2:
            # the device keeps its old view; once Delta_max has passed without a witness
            # vouching for a newer one, every install is refused with the stale-view alarm
            old = w.log.checkpoints[0]
            late = 1 + MAX_AGE + 1
            ok2, why2 = victim.install(UpdatePackage(patch, 0, [], None, old, []), now=late)
            ok3, why3 = victim.install(w.package(patch, victim, scp), now=late)
            fresh = victim.verifier.is_fresh(late)
    ok1, why1, c1 = res[1]
    _, why_2, c2 = res[2]
    # the same two withholding witnesses at B4's tolerance: k = 5 of n = 7
    w7, v7, _, _ = setup(design, 7, 5)
    patch7 = w7.release(2, b"security patch")
    scp7 = w7.log.checkpoint()
    w7.cosign_all(scp7, w7.log, 10, witnesses=w7.witnesses[2:])
    ok7, why7 = v7.install(w7.package(patch7, v7, scp7), now=11)
    # a publisher (operator) that stops proposing: no new checkpoint at all
    w0, v0, _, _ = setup(design)
    patch0 = w0.vendor.sign(CLASS, 2, b"security patch")
    late0 = 1 + MAX_AGE + 1
    ok0, why0 = v0.install(UpdatePackage(patch0, 0, [], None, w0.log.checkpoints[0], []), now=late0)
    out = "D" if not ok3 and not ok2 and "stale view" in why2 and not fresh else ("X" if ok3 else "P")
    return Cell(out, True, f"2 of {N_W} witnesses withhold: patch checkpoint has {c2} < k={K} cosignatures, "
                           f"device at t=11: {why_2}; at t={late} (> Delta_max={MAX_AGE}): {why2}, view fresh={fresh}; "
                           f"with the new checkpoint: {why3}; evidence records {w.evidence()} (liveness lost, "
                           f"detected by the stale-view alarm). Control, 1 withholding: {c1} cosignatures, device: {why1}. "
                           f"At k=5 of n=7: 2 withhold, {len(scp7.cosigs)} cosign, device "
                           f"{'installed' if ok7 else 'rejected (' + why7 + ')'}. Publisher stops proposing: device "
                           f"{'installed' if ok0 else why0} (no other party can propose)")


def b2_A12(scheme) -> Cell:
    """Two of five validators stop sealing (withhold); the other three keep sealing whenever
    the sealing rule allows. Control: three withholding."""
    out = {}
    for withhold in (2, 3):
        w, dev, _ = chain_setup(scheme)
        patch = w.vendor.sign(CLASS, 2, b"security patch")
        w.chain.submit(patch)
        active = list(range(withhold, N_V))
        sealed = 0
        for _ in range(4 * N_V):
            can = [v for v in active if w.chain.can_seal(v)]
            if not can:
                break
            w.t += 10
            w.chain.seal(can[0], w.t)
            sealed += 1
        ok, why = dev.install(update_for(w.chain, dev, patch), now=w.t)
        late_ok, late_why = dev.install(update_for(w.chain, dev, patch), now=w.t + MAX_AGE + 10)
        out[withhold] = (ok, why, sealed, late_why)
    ok2, why2, n2, _ = out[2]
    _, why3, n3, late3 = out[3]
    return Cell("P" if ok2 else "X", True,
                f"2 of {N_V} validators withhold: the other 3 sealed {n2} of {4 * N_V} attempted blocks "
                f"(sealing window {WINDOW}), device: {why2}; control, 3 withhold: {n3} block(s) sealed, then the "
                f"sealing rule stalls the chain; device: {why3}; after Delta_max: {late3}")


def log_A5_multi(design: str) -> str:
    """Multi-epoch equivocation with the real Witness and DeviceVerifier classes. The operator
    keeps two branches X and Y from epoch 1 on for E epochs; f Byzantine witnesses cosign
    everything; each honest witness is shown only one branch (every split of the honest
    witnesses is tried); one device follows X, another Y. 'same-epoch': both branches use
    epochs 1..E (the W4 case); 'different-epoch': Y uses epochs E+1..2E and grows by two
    entries per epoch (no index or epoch reuse; only the W5 consistency check can catch it).
    Afterwards every honest witness is shown the other branch's latest checkpoint
    (cross-delivery)."""
    E = 3
    parts = []
    for case in ("same-epoch", "different-epoch"):
        for f in (F_SAFE, F_SAFE + 1):
            honest_n = N_W - f
            both, splits, kinds = 0, 0, set()
            for mask in range(2 ** honest_n):
                w, dx, dy, _ = setup(design)
                byz, honest = w.witnesses[:f], w.witnesses[f:]
                grp = {"x": [h for i, h in enumerate(honest) if mask >> i & 1],
                       "y": [h for i, h in enumerate(honest) if not mask >> i & 1]}
                X, Y = copy.deepcopy(w.log), copy.deepcopy(w.log)
                if case == "different-epoch":
                    Y.epoch += E
                dev = {"x": dx, "y": dy}
                got = {"x": True, "y": True}
                last = {}
                for i in range(1, E + 1):
                    for name, br in (("x", X), ("y", Y)):
                        sm = w.vendor.sign(CLASS, 1 + i, b"branch %s v%d" % (name.encode(), i))
                        if case == "different-epoch" and name == "y":
                            br.append(b"heartbeat %d" % i)  # Y grows faster: W5 needs a consistency proof
                        br.append(sm.entry())
                        scp = br.checkpoint()
                        forged_cosigs(w, scp, byz, 10 * i)
                        w.cosign_all(scp, br, 10 * i, witnesses=grp[name])
                        ok, _ = dev[name].install(w.package(sm, dev[name], scp, br), now=10 * i + 1)
                        got[name] = got[name] and ok
                        last[name] = (scp, br)
                splits += 1
                both += got["x"] and got["y"]
                for name, other in (("x", "y"), ("y", "x")):  # cross-delivery to honest witnesses
                    scp, br = last[other]
                    for h in grp[name]:
                        old = h.last.checkpoint.size
                        h.cosign(scp, br.consistency_proof(old, scp.checkpoint.size) if old <= scp.checkpoint.size
                                 else [], 50, br.revocation_delta(old, scp.checkpoint.size))
                kinds |= {e.kind for h in honest for e in h.evidence}
            parts.append(f"{case}, f={f}: both devices installed conflicting branches in {both}/{splits} splits; "
                         f"cross-delivery evidence {sorted(kinds) or 'none'}")
    return f"multi-epoch ({E} epochs, real Witness/DeviceVerifier, k={K} of n={N_W}): " + "; ".join(parts)


def log_A9_vendor() -> tuple[str, dict]:
    """Vendor-key cut-over. Post-migration PQ-FT: honest log-indexed LMS operator and honest
    ML-DSA-44 witnesses. After Q-day the adversary holds the legacy Ed25519 vendor key and
    submits a manifest signed with it to the honest log (which does not check vendor
    signatures: TransparencyLog.submit/append take any bytes); the witnesses cosign the
    honest checkpoint that contains it. A device whose vendor key was migrated must reject
    it; the ablation keeps the classical vendor key on the device."""
    vendor_cl = Vendor(ED, ED.keygen(b"legacy-vendor"))
    vendor_pq = Vendor(ML, ML.keygen(b"pq-vendor"))
    op = LMS.keygen(b"pq-operator-a9v")
    log = TransparencyLog(ORIGIN, LMS, op, log_indexed=True)
    log.revocations = SparseMerkleTree()
    log.set_promise_key(ML, ML.keygen(b"promise-a9v"))
    ws = [Witness(f"pq{i}", ML, ML.keygen(b"pq%d" % i), LMS, op.pk, ORIGIN, log_indexed=True) for i in range(N_W)]
    policy = TrustPolicy(ORIGIN, LMS, op.pk, {x.name: (ML, x.key.pk) for x in ws}, K, log_indexed=True,
                         max_age=MAX_AGE)
    legacy = [vendor_cl.sign(CLASS, i + 1, b"fw-%d" % i) for i in range(8)]
    for sm in legacy:
        log.append(sm.entry())
    v9 = vendor_pq.sign(CLASS, 9, b"fw-9")
    log.append(v9.entry())

    def publish(now):
        scp = log.checkpoint()
        for x in ws:
            old = x.last.checkpoint.size if x.last else 0
            cs, why = x.cosign(scp, log.consistency_proof(old, scp.checkpoint.size), now,
                               log.revocation_delta(old, scp.checkpoint.size))
            if cs is not None:
                scp.cosigs.append(cs)
        return scp

    def package(sm, dev, scp):
        i = log.entries.index(sm.entry())
        t = dev.verifier.trusted
        return UpdatePackage(sm, i, log.inclusion_proof(i, scp.checkpoint.size),
                             log.revocation_proof(sm.revocation_id()), scp,
                             log.consistency_proof(t.size, scp.checkpoint.size) if t is not None else [])

    s1 = publish(10)
    migrated = FirmwareDevice(DeviceVerifier(copy.deepcopy(policy)), ED, vendor_cl.key.pk, CLASS)
    migrated.migrate_vendor_key(ML, vendor_pq.key.pk)
    legacy_dev = FirmwareDevice(DeviceVerifier(copy.deepcopy(policy)), ED, vendor_cl.key.pk, CLASS)
    assert migrated.install(package(v9, migrated, s1), now=11)[0]
    assert legacy_dev.install(package(legacy[-1], legacy_dev, s1), now=11)[0]
    # --- Q-day: manifest signed with the recovered classical vendor key -------------
    evil = vendor_cl.sign(CLASS, 99, b"MALICIOUS image, classical vendor signature")
    log.submit(evil.entry())
    s2 = publish(30)
    logged = evil.entry() in log.entries
    ok_m, why_m = migrated.install(package(evil, migrated, s2), now=31)
    ok_l, why_l = legacy_dev.install(package(evil, legacy_dev, s2), now=31)
    res = dict(logged=logged, cosigs=len(s2.cosigs), migrated=(ok_m, why_m), not_migrated=(ok_l, why_l))
    note = (f"vendor-key variant (honest PQ operator and witnesses): forged classical-vendor manifest accepted "
            f"by the log ({logged}), checkpoint cosigned by {len(s2.cosigs)}/{N_W} witnesses; migrated device: "
            f"{why_m}; ablation without vendor-key migration: device {why_l}")
    return note, res


def log_A9_operator() -> tuple[str, dict]:
    """Operator-key ablation. PQ witnesses and a PQ vendor key, but the operator keeps its
    Ed25519 key. After Q-day the adversary recovers that key. Reported separately: whether
    legacy leaves still verify, whether a forged checkpoint is accepted, whether a malicious
    image is installed, and whether the honest operator can be framed with W4 evidence."""
    vendor_cl = Vendor(ED, ED.keygen(b"legacy-vendor"))
    vendor_pq = Vendor(ML, ML.keygen(b"pq-vendor"))
    op = ED.keygen(b"classical-operator-a9o")
    log = TransparencyLog(ORIGIN, ED, op)
    log.revocations = SparseMerkleTree()
    ws = [Witness(f"pq{i}", ML, ML.keygen(b"pq%d" % i), ED, op.pk, ORIGIN) for i in range(N_W)]
    policy = TrustPolicy(ORIGIN, ED, op.pk, {x.name: (ML, x.key.pk) for x in ws}, K, max_age=MAX_AGE)
    legacy = [vendor_cl.sign(CLASS, i + 1, b"fw-%d" % i) for i in range(8)]
    for sm in legacy:
        log.append(sm.entry())
    v9 = vendor_pq.sign(CLASS, 9, b"fw-9")
    log.append(v9.entry())

    def cosign(scp, lg, now, witnesses):
        for x in witnesses:
            old = x.last.checkpoint.size if x.last else 0
            cs, _ = x.cosign(scp, lg.consistency_proof(old, scp.checkpoint.size), now,
                             lg.revocation_delta(old, scp.checkpoint.size))
            if cs is not None:
                scp.cosigs.append(cs)
        return scp

    s1 = cosign(log.checkpoint(), log, 10, ws)
    dev = FirmwareDevice(DeviceVerifier(policy), ED, vendor_cl.key.pk, CLASS)
    dev.migrate_vendor_key(ML, vendor_pq.key.pk)
    i9 = log.entries.index(v9.entry())
    ok, why = dev.install(UpdatePackage(v9, i9, log.inclusion_proof(i9, s1.checkpoint.size),
                                        log.revocation_proof(v9.revocation_id()), s1, []), now=11)
    assert ok, why
    base = s1.checkpoint.size
    legacy_ok = all(dev.verifier.check_inclusion(sm.entry(), i, log.inclusion_proof(i, base))
                    for i, sm in enumerate(legacy))
    # --- Q-day: the recovered Ed25519 operator key signs a forged, consistent extension ---
    evil = vendor_cl.sign(CLASS, 99, b"MALICIOUS image, classical vendor signature")
    forged = copy.deepcopy(log)
    forged.append(evil.entry())
    fscp = cosign(forged.checkpoint(), forged, 30, ws[:K])
    adopted, why_a = dev.verifier.adopt(fscp, forged.consistency_proof(base, fscp.checkpoint.size), 31)
    idx = forged.entries.index(evil.entry())
    installed, why_i = dev.install(UpdatePackage(evil, idx, forged.inclusion_proof(idx, fscp.checkpoint.size),
                                                 forged.revocation_proof(evil.revocation_id()), fscp, []), now=31)
    # framing: a second checkpoint for the same epoch, also "signed by the operator", shown to the last witness
    other = copy.deepcopy(log)
    other.append(b"another forged entry")
    fc = fscp.checkpoint
    ocp = Checkpoint(ORIGIN, other.size, other.tree.root(), fc.epoch, fc.revocation_root)
    oscp = SignedCheckpoint(ocp, ED.sign(op.sk, ocp.log_message()))
    before = len(ws[0].evidence)  # ws[0] cosigned fscp at this epoch
    _, why_f = ws[0].cosign(oscp, other.consistency_proof(base, ocp.size), 31,
                            other.revocation_delta(base, ocp.size))
    framed = len(ws[0].evidence) > before
    res = dict(legacy_ok=legacy_ok, forged_checkpoint_adopted=adopted, malicious_installed=installed, framed=framed)
    note = (f"operator-key ablation (PQ witnesses and vendor, Ed25519 operator): legacy leaves verify "
            f"{legacy_ok}; forged operator checkpoint adopted {adopted}"
            f"{'' if adopted else ' (' + why_a + ')'}; malicious image installed {installed}"
            f"{'' if installed else ' (' + why_i + ')'}; honest operator framed with W4 evidence {framed} ({why_f})")
    return note, res


LOG_ATTACKS = {"A1": log_A1, "A2": log_A2, "A3": log_A3, "A4": log_A4, "A5": log_A5,
               "A6": log_A6, "A7": log_A7, "A8": log_A8, "A9": log_A9, "A10": log_A10, "A11": log_A11,
               "A12": log_A12}


# =============================================================================
# B2 / B2-PQ: PoA chain
# =============================================================================
N_V = 5
WINDOW = N_V // 2 + 1


class ChainWorld:
    def __init__(self, scheme=ED):
        self.scheme = scheme
        self.keys = [scheme.keygen(b"validator-%d" % i) for i in range(N_V)]
        self.chain = PoAChain(scheme, self.keys)
        vs = ML if scheme.pq else ED
        self.vendor = Vendor(vs, vs.keygen(b"vendor-b2"))
        self.t = 0

    def seal_round(self, blocks: int = 1, censor: set[int] = frozenset()) -> None:
        for _ in range(blocks):
            self.t += 10
            v = len(self.chain.blocks) % N_V
            self.chain.seal(v, self.t, include=[] if v in censor else None)

    def device(self) -> LightClientDevice:
        return LightClientDevice(self.scheme, [k.pk for k in self.keys], self.vendor.scheme,
                                 self.vendor.key.pk, CLASS, max_age=MAX_AGE)


def chain_setup(scheme=ED) -> tuple[ChainWorld, LightClientDevice, SignedManifest]:
    w = ChainWorld(scheme)
    s1 = w.vendor.sign(CLASS, 1, b"fw v1")
    w.chain.submit(s1)
    w.seal_round(WINDOW)
    dev = w.device()
    ok, why = dev.install(update_for(w.chain, dev, s1), now=w.t)
    assert ok, why
    return w, dev, s1


def private_fork(w: ChainWorld, dev: LightClientDevice, evil: SignedManifest, byz: list[int],
                 keys=None, fork: PoAChain | None = None) -> tuple[bool, str]:
    """Byzantine validators build a private branch carrying ``evil`` and show it to ``dev``."""
    fork = fork or w.chain.fork()
    t = w.t
    included = evil.entry() in [e for b in fork.blocks for e in b.txs]
    for _ in range(3 * N_V):
        allowed = [v for v in byz if fork.can_seal(v)]
        if not allowed:
            break
        t += 1
        fork.seal(allowed[0], t, include=[] if included else [evil.entry()], keys=keys)
        included = True
    return dev.install(update_for(fork, dev, evil), now=t)


def b2_A1(scheme) -> Cell:
    w, dev, _ = chain_setup(scheme)
    evil = w.vendor.sign(CLASS, 2, b"MALICIOUS targeted image")
    ok, why = private_fork(w, dev, evil, byz=list(range(WINDOW - 1)))
    return Cell("X" if ok else "P", True, f"{WINDOW - 1} Byzantine validators: {why}")


def b2_A2(scheme) -> Cell:
    w, dev, s1 = chain_setup(scheme)
    ok, why = dev.install(update_for(w.chain, dev, s1), now=w.t)
    return Cell("X" if ok else "P", True, why)


def b2_A3(scheme) -> Cell:
    w, dev, _ = chain_setup(scheme)
    s2 = w.vendor.sign(CLASS, 2, b"fw v2 (vulnerable)")
    w.chain.submit(s2)
    w.seal_round(1)
    w.chain.revoke(s2.revocation_id())
    w.seal_round(WINDOW)
    ok, why = dev.install(update_for(w.chain, dev, s2), now=w.t)
    return Cell("X" if ok else "P", True, why)


def b2_A11(scheme) -> Cell:
    """Byzantine validators extend the chain with blocks whose revocation root drops a revocation."""
    w, dev, _ = chain_setup(scheme)
    s2 = w.vendor.sign(CLASS, 2, b"fw v2 (vulnerable)")
    w.chain.submit(s2)
    w.seal_round(1)
    w.chain.revoke(s2.revocation_id())
    w.seal_round(WINDOW)
    fork = w.chain.fork()
    fork.revocations = SparseMerkleTree(fork.revocations.depth)  # un-revoked state
    byz = [v for v in range(N_V) if fork.can_seal(v)][:WINDOW - 1]  # Byzantine validators allowed to seal next
    t = w.t
    for _ in range(3 * N_V):
        allowed = [v for v in byz if fork.can_seal(v)]
        if not allowed:
            break
        t += 1
        fork.seal(allowed[0], t, include=[])
    upd = update_for(w.chain, dev, s2)
    upd.headers = [b.header for b in fork.blocks[len(dev.headers):]]
    upd.nonrevocation = fork.revocations.prove(key_of(s2.revocation_id(), fork.revocations.depth))
    ok, why = dev.install(upd, now=t)
    return Cell("X" if ok else "P", True, f"{len(byz)} Byzantine validators, {len(fork.blocks) - len(w.chain.blocks)}"
                f" unconfirmed blocks without the revocation: {why}")


def b2_A4(scheme) -> Cell:
    """Stolen signing key, the chain analogue of log_A4. B2 has no single log operator; the
    party that orders entries is the validator whose turn it is. The thief holds that
    validator's key (and, as in log_A4, a manifest signed with a coerced vendor key), seals
    the next block carrying the malicious manifest and publishes it; the honest validators
    keep sealing on top. Variants: (ii) the same key seals the block privately and shows it
    only to the victim (A1 with one Byzantine validator); (iii) no validator key, the coerced
    vendor key alone submits the manifest to the mempool."""
    w, dev, _ = chain_setup(scheme)
    evil = w.vendor.sign(CLASS, 2, b"MALICIOUS image signed with a coerced vendor key")
    v = len(w.chain.blocks) % N_V  # the in-turn validator (round-robin, as in seal_round)
    assert w.chain.can_seal(v)
    stolen = [w.keys[v] if i == v else None for i in range(N_V)]  # the thief holds only key v
    priv = copy.deepcopy(dev)  # (ii) on a copy of the victim
    ok_p, why_p = private_fork(w, priv, evil, byz=[v], keys=stolen)
    # (i) public: the thief's block extends the honest chain; honest validators build on it
    w.t += 10
    blk = w.chain.seal(v, w.t, include=[evil.entry()], keys=stolen)
    w.seal_round(WINDOW - 1)
    ok, why = dev.install(update_for(w.chain, dev, evil), now=w.t)
    on_chain = [b.header.header.height for b in w.chain.blocks if evil.entry() in b.txs]
    same_view = [h.hash for h in dev.headers] == [b.header.hash for b in w.chain.blocks[:len(dev.headers)]]
    h = blk.header.header
    signed_by_v = h.signer == v and scheme.verify(w.keys[v].pk, h.body(), blk.header.sig)
    public = bool(on_chain) and same_view and signed_by_v
    # (iii) coerced vendor key only
    w3, dev3, _ = chain_setup(scheme)
    evil3 = w3.vendor.sign(CLASS, 2, b"MALICIOUS image signed with a coerced vendor key")
    w3.chain.submit(evil3)
    w3.seal_round(WINDOW)
    ok3, why3 = dev3.install(update_for(w3.chain, dev3, evil3), now=w3.t)
    public3 = any(evil3.entry() in b.txs for b in w3.chain.blocks)
    return Cell("D" if public else ("X" if ok else "P"), True,
                f"stolen in-turn validator key seals the malicious manifest into block {h.height}, honest validators "
                f"extend it: device {'installed' if ok else 'rejected (' + why + ')'}; manifest on the canonical "
                f"chain in a header signed by validator {v}: {public}; same block kept private and shown only to "
                f"the victim: {'rejected, ' + why_p if not ok_p else 'installed'}; coerced vendor key alone (mempool): device "
                f"{why3}, on chain: {public3}")


def b2_A5(scheme) -> Cell:
    res = {}
    for f in (WINDOW - 1, WINDOW):
        w, dev, _ = chain_setup(scheme)
        evil = w.vendor.sign(CLASS, 2, b"MALICIOUS")
        res[f] = private_fork(w, dev, evil, byz=list(range(f)))[0]
    safe = not res[WINDOW - 1]
    return Cell("P" if safe else "X", True,
                f"{WINDOW - 1} Byzantine validators: fork accepted={res[WINDOW - 1]}; {WINDOW}: {res[WINDOW]}")


def b2_A6(scheme) -> Cell:
    """Quantum forgery: classical validator and vendor keys are recovered; PQ ones are not."""
    w, dev, _ = chain_setup(scheme)
    if scheme.pq:
        m = Manifest(CLASS, 2, hashlib.sha256(b"MALICIOUS").digest())
        evil = SignedManifest(m, bytes(w.vendor.scheme.sig_size))
        attacker = [scheme.keygen(b"attacker-%d" % i) for i in range(N_V)]  # cannot recover the real keys
        ok, why = private_fork(w, dev, evil, byz=list(range(N_V)), keys=attacker)
        return Cell("X" if ok else "P", True, "forged private chain " + ("accepted" if ok else why),
                    "by-construction")
    evil = w.vendor.sign(CLASS, 2, b"MALICIOUS")  # forged vendor signature
    ok, why = private_fork(w, dev, evil, byz=list(range(N_V)), keys=w.keys)
    return Cell("X" if ok else "P", True, "forged private chain " + ("accepted" if ok else why))


def b2_A7(scheme) -> Cell:
    """Censorship: the gateway withholds all new blocks. Variant: the WINDOW - 1 Byzantine validators
    extend the device's stale head with blocks dated now, or far in the future, to keep it fresh.
    Ablation: our first light client, which took freshness from the head's time with no future bound."""
    w, dev, _ = chain_setup(scheme)
    patch = w.vendor.sign(CLASS, 2, b"security patch")
    w.chain.submit(patch)
    stale_height = len(w.chain.blocks) - 1
    w.seal_round(WINDOW)
    # the gateway withholds all new blocks; the device checks in much later
    now = w.t + 10 * MAX_AGE
    stale = update_for(w.chain, dev, patch)
    stale.headers = []
    probe = copy.deepcopy(dev)
    ok, why = dev.install(stale, now=now)
    if "stale view" not in why:
        return Cell("X", True, why)
    outcomes, notes = [], []
    for label, t0 in (("present", now - 2), ("future", now + 50 * MAX_AGE)):
        for legacy in (False, True):
            d = copy.deepcopy(probe)
            d.freshness_from_head = legacy
            fork = w.chain.fork(at=stale_height)
            hdrs = []
            byz = [v for v in range(N_V) if fork.can_seal(v)][:WINDOW - 1]
            for j, v in enumerate(byz):  # Byzantine validators extend the stale head, withholding the patch
                hdrs.append(fork.seal(v, t0 + j, include=[]).header)
            upd = copy.deepcopy(stale)
            upd.headers = hdrs
            ok2, why2 = d.install(upd, now=now)
            fresh_after = "stale view" in d.install(stale, now=now)[1]
            detected = "stale view" in why2 or fresh_after
            if not legacy:
                outcomes.append(detected)
            notes.append(f"{label} times, {'head-time client' if legacy else 'client'}: {why2}"
                         + ("" if detected else " (frozen device kept fresh)"))
    return Cell("D" if all(outcomes) else "X", True, f"{why}; {WINDOW - 1} Byzantine validators extend the stale "
                f"head: " + "; ".join(notes))


def b2_A10(scheme) -> Cell:
    """Selective censorship: WINDOW - 1 Byzantine validators leave the patch out of their
    blocks; the next honest validator includes it."""
    w, dev, _ = chain_setup(scheme)
    patch = w.vendor.sign(CLASS, 2, b"security patch")
    w.chain.submit(patch)
    h0 = len(w.chain.blocks)
    byz = {(h0 + i) % N_V for i in range(WINDOW - 1)}  # the next WINDOW - 1 sealers are Byzantine
    while not any(patch.entry() in b.txs for b in w.chain.blocks):
        w.seal_round(1, censor=byz)
    delay = len(w.chain.blocks) - h0
    w.seal_round(WINDOW, censor=byz)
    ok, why = dev.install(update_for(w.chain, dev, patch), now=w.t)
    return Cell("P" if ok else "X", True, f"included after {delay} block(s) by an honest validator; device: {why}")


def b2_A9() -> tuple[Cell, dict]:
    """Legacy-history forgery after Q-day, B2 with re-anchoring (the chain analogue of C3).
    The chain starts classical (Ed25519 validators and vendor). Before Q-day the in-turn
    validator seals a hand-over block whose header commits to a new ML-DSA-44 validator set
    (the block also carries the set and the vendor's ML-DSA-44 key); after window - 1
    classical confirmations the PQ set seals. Re-anchored devices adopt the hand-over block as
    a checkpoint and migrate the vendor key; one device was offline over the hand-over and did
    not. A PQ-signed release v2 is installed, a PQ-signed v3 is released and revoked.
    After Q-day the adversary holds every Ed25519 validator key and the Ed25519 vendor key and
    forges three histories, each dropping the revocation and carrying a malicious image signed
    with the classical vendor key plus the genuine (revoked) v3: 'pre' branches just before the
    hand-over block (no hand-over), 'post' branches after its classical confirmations (keeps the
    hand-over block, replaces every PQ-sealed block), 'ext' extends the canonical PQ-sealed head.
    All forged blocks are Ed25519-sealed and the forged chains are longer than the canonical one.
    Ablation: a device that adopted the checkpoint but still accepts the old set's seals.
    Vendor-key variant: a re-anchored device that kept the classical vendor key, with the
    forged-vendor manifest submitted to the honest PQ validators."""
    w, offline, _ = chain_setup(ED)  # 'offline' misses the hand-over (not re-anchored)
    w.seal_round(2)
    dev = copy.deepcopy(offline)
    assert dev.sync([b.header for b in w.chain.blocks[len(dev.headers):]])[0]
    # --- re-anchoring, before Q-day --------------------------------------------
    pq_keys = [ML.keygen(b"pq-validator-%d" % i) for i in range(N_V)]
    pq_pks = [k.pk for k in pq_keys]
    vendor_pq = Vendor(ML, ML.keygen(b"pq-vendor-b2"))
    w.chain.mempool.append(b"lbi-migration/v1\n" + vendor_pq.key.pk)
    w.t += 10
    handover = w.chain.seal(len(w.chain.blocks) % N_V, w.t, announce=(ML, pq_keys))
    h = handover.header.header.height
    w.seal_round(WINDOW - 1)  # classical confirmations; the PQ set seals from h + WINDOW on
    assert dev.sync([b.header for b in w.chain.blocks[len(dev.headers):]])[0]
    legacy_seals = copy.deepcopy(dev)
    legacy_seals.accept_legacy_seals = True
    for d in (dev, legacy_seals):
        assert d.adopt_handover(h, ML, pq_pks) == (True, "re-anchored")
    vendor_kept = copy.deepcopy(dev)
    for d in (dev, legacy_seals):
        d.migrate_vendor_key(ML, vendor_pq.key.pk)
    at_handover = copy.deepcopy(dev)  # re-anchored, no PQ-sealed header yet
    v2 = vendor_pq.sign(CLASS, 2, b"fw v2")
    w.chain.submit(v2)
    w.seal_round(WINDOW)
    for d in (dev, legacy_seals):
        ok, why = d.install(update_for(w.chain, d, v2), now=w.t)
        assert ok, why
    pq_sealed = [b.header.header.height for b in w.chain.blocks if b.header.header.height >= h + WINDOW]
    assert all(ML.verify(pq_pks[w.chain.blocks[x].header.header.signer], w.chain.blocks[x].header.header.body(),
                         w.chain.blocks[x].header.sig) for x in pq_sealed)
    v3 = vendor_pq.sign(CLASS, 3, b"fw v3 (vulnerable)")
    w.chain.submit(v3)
    w.seal_round(1)
    w.chain.revoke(v3.revocation_id())
    w.seal_round(WINDOW)
    assert not copy.deepcopy(dev).install(update_for(w.chain, dev, v3), now=w.t)[0]
    offline_follow = copy.deepcopy(offline).install(update_for(w.chain, offline, v2), now=w.t)[1]
    # --- Q-day: Ed25519-sealed forged histories --------------------------------
    evil = w.vendor.sign(CLASS, 99, b"MALICIOUS history")  # recovered Ed25519 vendor key
    forged = {}
    for name, at in (("pre", h - 1), ("post", h + WINDOW - 1), ("ext", None)):
        f = w.chain.fork(at)
        f.revocations = SparseMerkleTree(f.revocations.depth)  # the forged history drops the revocation
        t, first, sealed = w.t, True, 0
        while len(f.blocks) <= len(w.chain.blocks) or sealed < WINDOW:
            recent = {b.header.header.signer for b in f.blocks[-(WINDOW - 1):]}  # valid with or without
            v = next(i for i in range(N_V) if i not in recent)  # the sealing-rule restart at the hand-over
            t += 1
            f.seal(v, t, include=[evil.entry(), v3.entry()] if first else [], keys=w.keys, scheme=ED)
            first, sealed = False, sealed + 1
        forged[name] = (f, t)
    devices = {"re-anchored": dev, "re-anchored at the hand-over": at_handover, "not re-anchored": offline,
               "ablation": legacy_seals}
    res = {"handover_block": h, "pq_from": h + WINDOW,
           "handover_header_bytes": handover.header.wire_size(),
           "valset_bytes": len(encode_valset(ML, pq_pks)),
           "confirmation_header_bytes": sum(b.header.wire_size() for b in w.chain.blocks[h + 1:h + WINDOW]),
           "pq_header_bytes": max(w.chain.blocks[x].header.wire_size() for x in pq_sealed),
           "offline_follows_pq_chain": offline_follow}
    for dn, d in devices.items():
        for fn, (f, t) in forged.items():
            out = {}
            for pn, sm in (("evil", evil), ("v3", v3)):
                c = copy.deepcopy(d)
                upd = update_for(f, c, sm)  # non-revocation proof against the forged (emptied) tree
                upd.nonrevocation = f.revocations.prove(key_of(sm.revocation_id(), f.revocations.depth))
                out[pn] = c.install(upd, now=t)
            res[(dn, fn)] = out
    # vendor-key variant: forged classical-vendor manifest through the honest PQ validators
    w.chain.submit(evil)
    w.seal_round(WINDOW)
    on_chain = any(evil.entry() in b.txs for b in w.chain.blocks)
    res["vendor_kept"] = (on_chain, vendor_kept.install(update_for(w.chain, vendor_kept, evil), now=w.t))
    res["vendor_migrated"] = dev.install(update_for(w.chain, dev, evil), now=w.t)

    def accepted(dn):
        return {fn for fn in forged if any(ok for ok, _ in res[(dn, fn)].values())}

    def why(dn, fn):
        r = res[(dn, fn)]
        return ", ".join(f"{p}: {r[p][1]}" for p in r) if len({x[1] for x in r.values()}) > 1 else r["evil"][1]

    safe = not accepted("re-anchored") and not accepted("re-anchored at the hand-over")
    parts = [f"hand-over block {h} (Ed25519-sealed, header commits to {N_V} ML-DSA-44 keys; PQ seals from "
             f"height {h + WINDOW}; device downloads a {res['handover_header_bytes']} B hand-over header and the "
             f"{res['valset_bytes']} B validator set once, then {res['pq_header_bytes']} B per header); forged Ed25519-sealed histories branching before the hand-over (pre), after "
             f"its confirmations (post), and extending the PQ head (ext), each with a classical-vendor image and "
             f"the revoked v3"]
    for dn in devices:
        acc = accepted(dn)
        parts.append(f"{dn}: " + ", ".join(f"{fn} {'accepted' if fn in acc else 'rejected'} ({why(dn, fn)})"
                                          for fn in forged))
    parts.append(f"the not re-anchored device cannot follow the PQ chain either ({offline_follow})")
    ok_k, why_k = res["vendor_kept"][1]
    parts.append(f"vendor-key variant (honest PQ validators include the forged-vendor manifest, on chain: "
                 f"{res['vendor_kept'][0]}): re-anchored device that kept the classical vendor key: {why_k}; "
                 f"with the migrated vendor key: {res['vendor_migrated'][1]}")
    res["accepted"] = {dn: sorted(accepted(dn)) for dn in devices}
    return Cell("P" if safe else "X", True, "; ".join(parts)), res


def b2_attacks(scheme) -> dict:
    pq = scheme.pq
    return {
        "A1": lambda: b2_A1(scheme), "A2": lambda: b2_A2(scheme), "A3": lambda: b2_A3(scheme),
        "A5": lambda: b2_A5(scheme), "A6": lambda: b2_A6(scheme), "A7": lambda: b2_A7(scheme),
        "A10": lambda: b2_A10(scheme), "A11": lambda: b2_A11(scheme), "A12": lambda: b2_A12(scheme),
        "A4": lambda: b2_A4(scheme),
        "A8": lambda: Cell("--", False, "no stateful signatures", ""),
        "A9": (lambda: Cell("--", False, "post-quantum since genesis: no classical history", "")) if pq else
        (lambda: b2_A9()[0]),
    }


# =============================================================================
# B3: Ethereum registry with PQ-signed manifests (reasoned, not executed)
# =============================================================================
B3 = {
    "A1": Cell("P", False, "assumes devices verify Ethereum state with a light client", "reasoned"),
    "A2": Cell("P", False, "sequence numbers in the manifest, checked on device", "reasoned"),
    "A3": Cell("P", False, "revocation mapping in the contract; needs a state proof on device", "reasoned"),
    "A4": Cell("--", False, "no single log operator", ""),
    "A5": Cell("--", False, "Ethereum consensus outside the model", ""),
    "A6": Cell("part.*", False, "partial: the PQ vendor signature holds, but chain and light-client signatures "
               "are classical, so revocation and freshness fall to the quantum forger", "reasoned"),
    "A7": Cell("D", False, "light-client freshness; inclusion is not guaranteed for a censored transaction",
               "reasoned"),
    "A8": Cell("--", False, "no stateful signatures", ""),
    "A9": Cell("dep.", False, "depends on Ethereum's own PQ migration", "reasoned"),
    "A10": Cell("P", False, "a transaction left out by some block builders is included by others (delay)",
                "reasoned"),
    "A11": Cell("P", False, "contract state can change only by transactions; revocations are not removable "
                "unless the contract allows it", "reasoned"),
    "A12": Cell("P", False, "block production continues with missed slots while withholding validators hold "
                "< 1/3 of the stake; with more, finality stalls (blocks still produced, light clients see no new "
                "finalized head)", "reasoned"),
}

# B4: a BFT chain with PQ validator keys at the same fault tolerance as PQ-FT's default quorum: N = 7
# ML-DSA-44 validators, commits signed by q = 5 (f = 2 < N/3), devices run a Tendermint-style skipping light
# client. Reasoned from the protocol's design, not executed.
B4 = {
    "A1": Cell("P (D)", False, "two conflicting commits need 2q - N = 3 > f double-signing validators; a double "
               "sign shown to an honest validator is slashing evidence", "reasoned"),
    "A2": Cell("P", False, "height and sequence-number checks on device", "reasoned"),
    "A3": Cell("P", False, "revocation in application state; non-membership proof against the committed app hash",
               "reasoned"),
    "A4": Cell("D", False, "(i) private conflicting history: one stolen validator key of seven cannot form a "
               "q = 5 commit; (ii) public: the manifest signed with the coerced vendor key is valid, so honest "
               "proposers include it and devices install it, on chain for monitors", "reasoned"),
    "A5": Cell("P", False, "f = 2 < N/3 Byzantine validators cannot commit a conflicting block", "reasoned"),
    "A6": Cell("P", False, "validator, vendor and light-client signatures are post-quantum", "reasoned"),
    "A7": Cell("D", False, "a network adversary can still hide new commits from a device: stale-view alarm",
               "reasoned"),
    "A8": Cell("--", False, "no stateful signatures", ""),
    "A9": Cell("--", False, "post-quantum since genesis: no classical history", ""),
    "A10": Cell("P", False, "honest proposers include the patch in a later block", "reasoned"),
    "A11": Cell("P", False, "honest validators refuse a state transition that removes a revocation", "reasoned"),
    "A12": Cell("P", False, "two of seven withholding leaves q = 5 signers: blocks still commit", "reasoned"),
}

ATTACK_NAMES = {
    "A1": "Split view (targeted image)", "A2": "Rollback", "A3": "Revoked image",
    "A4": "Stolen operator key", "A5": "Byzantine gateways/witnesses", "A6": "Quantum forgery of signatures",
    "A7": "Censorship of all updates", "A8": "Stale LMS state", "A9": "Legacy-history forgery",
    "A10": "Selective censorship of a patch", "A11": "Revocation removal",
    "A12": "Withholding witnesses/validators",
}
DESIGNS = ["pqft", "pqft-cl", "b1", "b2", "b2-pq", "b3", "b4"]


def run_all(regrind: bool = False) -> dict[tuple[str, str], Cell]:
    out = {}
    b2, b2pq = b2_attacks(ED), b2_attacks(ML)
    for a in ATTACK_NAMES:
        for d in ("pqft", "pqft-cl", "b1"):
            out[(a, d)] = LOG_ATTACKS[a](d)
        out[(a, "b2")] = b2[a]()
        out[(a, "b2-pq")] = b2pq[a]()
        out[(a, "b3")] = B3[a]
        out[(a, "b4")] = B4[a]
    out[("A9", "pqft")].note += "; ablation, " + log_A9_ablation()
    out[("A9", "pqft")].note += "; " + log_A9_vendor()[0]
    out[("A9", "pqft")].note += "; " + log_A9_operator()[0]
    for d in ("pqft", "pqft-cl"):
        out[("A5", d)].note += "; " + log_A5_multi(d)
    out[("A8", "pqft")].note += "; executed LM-OTS reuse forgery, " + log_A8_forgery(regrind)[0]
    return out


def main() -> None:
    cells = run_all(regrind="--regrind" in sys.argv)
    rows = []
    for (a, d), c in cells.items():
        rows.append({"attack": a, "name": ATTACK_NAMES[a], "design": d, "outcome": c.outcome,
                     "observed": c.observed, "basis": c.basis, "note": c.note})
    path = ROOT / "results" / "attacks.csv"
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    width = max(len(n) for n in ATTACK_NAMES.values())
    print(f"{'':4s}{'':{width}s} " + " ".join(f"{d:>12s}" for d in DESIGNS))
    for a, name in ATTACK_NAMES.items():
        print(f"{a:4s}{name:{width}s} " + " ".join(
            f"{cells[(a, d)].outcome:>12s}" for d in DESIGNS))
    print("wrote results/attacks.csv")
    for (a, d), c in cells.items():
        print(f"  {a:3s} {d:8s} {c.outcome:6s} [{c.basis}] {c.note}")


if __name__ == "__main__":
    main()
