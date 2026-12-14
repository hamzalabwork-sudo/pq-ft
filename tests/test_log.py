import copy
import os

import pytest

from lbi.log.checkpoint import Checkpoint, Cosignature, SignedCheckpoint
from lbi.log.tlog import TransparencyLog
from lbi.log.verifier import DeviceVerifier, TrustPolicy
from lbi.log.witness import Witness, find_split_view, quorum_is_safe
from lbi.pq.lms import lms_sig_index
from lbi.pq.schemes import get_scheme

ORIGIN = "example.org/firmware-log"
ML = get_scheme("ml-dsa-44")
LMS = get_scheme("lms-m24_h5-w4")


def make_setup(log_scheme=ML, log_indexed=False, n_witnesses=3, k=2, witness_scheme=ML):
    lk = log_scheme.keygen(b"log")
    log = TransparencyLog(ORIGIN, log_scheme, lk, log_indexed=log_indexed)
    ws = []
    for i in range(n_witnesses):
        wk = witness_scheme.keygen(b"w%d" % i)
        ws.append(Witness(f"w{i}", witness_scheme, wk, log_scheme, lk.pk, ORIGIN, log_indexed=log_indexed))
    policy = TrustPolicy(ORIGIN, log_scheme, lk.pk, {w.name: (w.scheme, w.key.pk) for w in ws}, k,
                         log_indexed=log_indexed)
    return log, ws, policy


def publish(log, ws, now=0, old_size=0):
    """Honest publication: checkpoint, collect cosignatures from all witnesses."""
    scp = log.checkpoint()
    proof = log.consistency_proof(old_size, scp.checkpoint.size)
    for w in ws:
        cs, why = w.cosign(scp, proof, now)
        assert cs is not None, why
        log.add_cosignature(scp.checkpoint.epoch, cs)
    return scp


def test_honest_flow_and_amortised_inclusion():
    log, ws, policy = make_setup()
    for i in range(10):
        log.append(b"manifest-%d" % i)
    s1 = publish(log, ws)
    dev = DeviceVerifier(policy)
    assert dev.adopt(s1, []) == (True, "adopted")
    for i in range(10, 25):
        log.append(b"manifest-%d" % i)
    s2 = publish(log, ws, now=5, old_size=10)
    ok, why = dev.adopt(s2, log.consistency_proof(10, 25))
    assert ok, why
    before = dev.stats["sig_verifies"]
    for i in range(25):  # many manifest checks, zero signature verifications
        assert dev.check_inclusion(b"manifest-%d" % i, i, log.inclusion_proof(i, 25))
    assert dev.stats["sig_verifies"] == before
    assert not dev.check_inclusion(b"evil", 3, log.inclusion_proof(3, 25))


def test_idle_log_reuses_checkpoint():
    log, ws, _ = make_setup(LMS, log_indexed=True)
    log.append(b"a")
    s1 = log.checkpoint()
    assert log.checkpoint() is s1 and log.epoch == 0


def test_equivocation_detected_and_rejected():
    log, ws, policy = make_setup(n_witnesses=3, k=2)
    log.append(b"good")
    good = publish(log, ws)
    # operator signs a different checkpoint for the same epoch (split view)
    fake_cp = Checkpoint(ORIGIN, 1, b"\x11" * 32, good.checkpoint.epoch)
    fake = SignedCheckpoint(fake_cp, log.sign_checkpoint(fake_cp))
    cs, why = ws[0].cosign(fake, [], 1)
    assert cs is None and "equivocation" in why and ws[0].evidence
    # even with one colluding witness the device (k=2) rejects it
    bad_w = ws[2]
    colluding = Cosignature(bad_w.name, 1, bad_w.scheme.sign(bad_w.key.sk, b""))  # garbage cosig
    dev = DeviceVerifier(policy)
    assert not dev.adopt(fake.with_cosigs([colluding]), [])[0]
    assert find_split_view([good, fake])


def test_fork_detected():
    log, ws, _ = make_setup()
    log.append(b"a")
    publish(log, ws)
    other = TransparencyLog(ORIGIN, ML, log.key)  # same key, rewritten history
    other.append(b"rewritten")
    other.append(b"b")
    other.epoch = 0
    scp = other.checkpoint()  # epoch 1, size 2, inconsistent with size-1 root
    cs, why = ws[0].cosign(scp, other.consistency_proof(1, 2), 1)
    assert cs is None and why.startswith("fork")


def test_log_indexed_rejects_wrong_index():
    log, ws, policy = make_setup(LMS, log_indexed=True)
    log.append(b"x")
    cp = Checkpoint(ORIGIN, 1, log.tree.root(), 0)
    sig = log.key.sk.sign_at(3, cp.log_message())  # index 3 but epoch 0
    scp = SignedCheckpoint(cp, sig)
    assert ws[0].cosign(scp, [], 0) == (None, "one-time-key index != epoch")


def test_A8_conventional_lms_silently_reuses_index():
    """Baseline: LMS with its internal counter. Restoring the signing key from a
    backup makes the operator reuse a one-time key; witnesses cannot notice."""
    log, ws, _ = make_setup(LMS, log_indexed=False)
    log.append(b"e0")
    s0 = publish(log, ws)
    backup = log.key.sk.snapshot()
    log.append(b"e1")
    s1 = publish(log, ws, old_size=1)
    log.key = type(log.key)(backup, log.key.pk)  # HSM restored from backup
    log.append(b"e2")
    s2 = publish(log, ws, old_size=2)  # all witnesses cosign
    assert lms_sig_index(s2.log_sig) == lms_sig_index(s1.log_sig)  # one-time key reused
    assert s2.checkpoint != s1.checkpoint
    assert all(not w.evidence for w in ws)  # ...and nobody noticed


def test_A8_log_indexed_reuse_becomes_detectable_equivocation():
    """C2: index = epoch. (a) A restored key cannot reuse an index, because the
    index comes from the witnessed log state. (b) If the whole log state is rolled
    back, reuse requires a second checkpoint for a seen epoch -> witnesses refuse."""
    log, ws, policy = make_setup(LMS, log_indexed=True)
    log.append(b"e0")
    publish(log, ws)
    snapshot = copy.deepcopy(log)  # backup of the whole log server, key included
    log.append(b"e1")
    s1 = publish(log, ws, old_size=1)

    # (a) key restored, log state intact: next epoch -> fresh index, no reuse
    log.key = type(log.key)(snapshot.key.sk.snapshot(), log.key.pk)
    log.append(b"e2")
    s2 = publish(log, ws, old_size=2)
    assert lms_sig_index(s2.log_sig) == s2.checkpoint.epoch == 2

    # (b) whole server restored, diverging history: epoch 1 reused with new root
    snapshot.append(b"different-e1")
    forked = snapshot.checkpoint()
    assert forked.checkpoint.epoch == 1 and lms_sig_index(forked.log_sig) == lms_sig_index(s1.log_sig)
    for w in ws:
        cs, why = w.cosign(forked, [], 9)
        assert cs is None and "equivocation" in why and w.evidence
    assert not DeviceVerifier(policy).adopt(forked, [])[0]


def test_quorum_safety():
    assert quorum_is_safe(3, 2, 0) and not quorum_is_safe(3, 2, 1)
    assert quorum_is_safe(5, 4, 2) and not quorum_is_safe(5, 4, 3)


def test_device_policy_details():
    log, ws, policy = make_setup(n_witnesses=3, k=2)
    policy.max_age = 10
    log.append(b"a")
    scp = publish(log, ws, now=100)
    dup = scp.with_cosigs([scp.cosigs[0], scp.cosigs[0]])
    assert not DeviceVerifier(policy).adopt(dup, [], now=100)[0]  # same witness twice
    assert not DeviceVerifier(policy).adopt(scp, [], now=200)[0]  # stale cosigs
    assert DeviceVerifier(policy).adopt(scp, [], now=105)[0]
    dev = DeviceVerifier(policy)
    dev.adopt(scp, [], now=105)
    assert dev.stats["sig_verifies"] == 1 + 2  # log sig + stops after k cosigs


def test_stateful_witness_never_resigns_epoch():
    log, ws, _ = make_setup(witness_scheme=LMS)
    log.append(b"a")
    scp = log.checkpoint()
    a, _ = ws[0].cosign(scp, [], 1)
    b, why = ws[0].cosign(scp, [], 2)
    assert why == "re-cosigned" and a == b


def test_wire_size():
    log, ws, _ = make_setup(n_witnesses=5, k=3)
    log.append(b"a")
    scp = publish(log, ws)
    body = len(scp.checkpoint.body())
    assert scp.wire_size() == body + 4 + 2420 + 5 * (4 + 8 + 2420)


def test_A9_quantum_forgery_with_and_without_pq_reanchoring():
    """Fleet starts classical (Ed25519 log + witnesses). Before Q-day, PQ witness
    keys are added and the device adopts one PQ-cosigned checkpoint at size N*
    (C3 re-anchoring). After Q-day the adversary knows every Ed25519 private key
    (simulated quantum forgery) and forges a consistent-looking extension that
    contains malicious firmware."""
    ED = get_scheme("ed25519")
    log, classical, policy = make_setup(ED, n_witnesses=3, k=2, witness_scheme=ED)
    for i in range(8):
        log.append(b"fw-%d" % i)
    publish(log, classical)

    # --- migration (pre-Q-day): PQ witnesses, cut-over at N* = current size ---
    n_star = log.size
    pq_ws = [Witness(f"pq{i}", ML, ML.keygen(b"pq%d" % i), ED, log.key.pk, ORIGIN) for i in range(3)]
    s_pq = log.checkpoint()
    for w in pq_ws:
        cs, why = w.cosign(s_pq, [], 10)
        assert cs is not None, why
        log.add_cosignature(s_pq.checkpoint.epoch, cs)
    migrated = TrustPolicy(ORIGIN, ED, log.key.pk,
                           {**policy.witnesses, **{w.name: (ML, w.key.pk) for w in pq_ws}}, 2,
                           pq_cutover_size=n_star)
    dev_pq, dev_classic = DeviceVerifier(migrated), DeviceVerifier(policy)
    assert dev_pq.adopt(s_pq, [])[0] and dev_classic.adopt(s_pq, [])[0]

    # --- Q-day: adversary forges operator + classical witness signatures ---
    evil = copy.deepcopy(log)
    evil.append(b"MALICIOUS-firmware")
    fake = evil.checkpoint()
    fake.cosigs = []
    from lbi.log.checkpoint import cosig_message
    for w in classical:  # forged with the (quantum-recovered) private keys
        fake.cosigs.append(Cosignature(w.name, 20, ED.sign(w.key.sk, cosig_message(fake.checkpoint, 20))))
    proof = evil.consistency_proof(n_star, evil.size)

    assert dev_classic.adopt(fake, proof)[0]  # classical fleet installs attacker history
    ok, why = dev_pq.adopt(fake, proof)
    assert not ok and "k=2" in why  # re-anchored fleet rejects: no PQ cosignatures

    # legacy history (before N*) is still verifiable with hash-only proofs
    for i in range(8):
        assert dev_pq.check_inclusion(b"fw-%d" % i, i, log.inclusion_proof(i, n_star))


# --- revision: mechanisms added after the blind review ------------------------
def test_future_timestamp_cannot_keep_device_fresh():
    """One Byzantine witness signs a far-future time: the view time is the oldest of the
    k verified cosignatures, and future times beyond max_skew are ignored."""
    log, ws, policy = make_setup(n_witnesses=3, k=2)
    policy.max_age, policy.max_skew = 10, 1
    log.append(b"a")
    scp = log.checkpoint()
    from lbi.log.checkpoint import cosig_message
    liar = Cosignature(ws[0].name, 10_000, ML.sign(ws[0].key.sk, cosig_message(scp.checkpoint, 10_000)))
    honest, _ = ws[1].cosign(scp, [], 100)
    honest2, _ = ws[2].cosign(scp, [], 100)
    dev = DeviceVerifier(policy)
    # the future cosignature is skipped; two honest ones give view time 100
    assert dev.adopt(scp.with_cosigs([liar, honest, honest2]), [], now=101)[0]
    assert dev.trusted_time == 100 and not dev.is_fresh(200)
    # a liar inside the skew window still cannot raise the view time above the honest one
    near = Cosignature(ws[0].name, 102, ML.sign(ws[0].key.sk, cosig_message(scp.checkpoint, 102)))
    dev2 = DeviceVerifier(policy)
    assert dev2.adopt(scp.with_cosigs([near, honest]), [], now=101)[0] and dev2.trusted_time == 100


def test_revocation_is_logged_and_add_only():
    from lbi.merkle.sparse import SparseMerkleTree
    log, ws, policy = make_setup(n_witnesses=3, k=2)
    log.revocations = SparseMerkleTree()
    log.append(b"m1")
    publish(log, ws)
    size = log.size
    log.revoke(b"m1")  # a revocation-only checkpoint must be accepted: the tree grows
    assert log.size == size + 1
    scp = log.checkpoint()
    for w in ws:
        cs, why = w.cosign(scp, log.consistency_proof(size, log.size), 1, log.revocation_delta(size, log.size))
        assert cs is not None, why
    # the operator drops the revocation in the next checkpoint
    bad = copy.deepcopy(log)
    bad.revocations, bad.revocation_ops = SparseMerkleTree(), []
    bad.append(b"heartbeat")
    b = bad.checkpoint()
    cs, why = ws[0].cosign(b, bad.consistency_proof(size + 1, bad.size), 2, [])
    assert cs is None and "add-only" in why and ws[0].evidence[-1].kind == "revocation"
    # an insertion not backed by a logged revocation entry is refused too
    sneaky = copy.deepcopy(log)
    sneaky.append(b"plain entry")
    from lbi.merkle.sparse import key_of
    k = key_of(b"other", 256)
    proof = sneaky.revocations.prove(k)
    sneaky.revocations.set(k, b"revoked")
    s = sneaky.checkpoint()
    from lbi.log.tlog import RevocationOp
    op = RevocationOp(size + 1, k, proof, tuple(sneaky.inclusion_proof(size + 1, sneaky.size)))
    cs, why = ws[1].cosign(s, sneaky.consistency_proof(size + 1, sneaky.size), 2, [op])
    assert cs is None and "logged revocation entry" in why


def test_inclusion_promise_turns_omission_into_evidence():
    from lbi.log.promise import audit_promise
    ED = get_scheme("ed25519")
    log, ws, policy = make_setup(n_witnesses=3, k=2)
    log.set_promise_key(ED, ED.keygen(b"promise"))
    kept = log.submit(b"patch-1")
    broken = log.submit(b"patch-2", censor=True)
    log.append(b"other")
    scp = publish(log, ws)
    args = (ED, log.promise_key.pk, scp, log.entries, ML, log.key.pk)
    assert audit_promise(kept, *args) is None
    ev = audit_promise(broken, *args)
    assert ev is not None and ev.checkpoint is scp
    # a forged entry list does not make evidence
    assert audit_promise(broken, ED, log.promise_key.pk, scp, log.entries[:-1] + [b"x"], ML, log.key.pk) is None


def test_broken_promise_evidence_is_compact_and_checkable_without_the_log():
    import dataclasses
    from lbi.crypto.hashing import leaf_hash
    from lbi.log.promise import BrokenPromise, audit_promise, verify_broken_promise
    ED = get_scheme("ed25519")
    log, ws, policy = make_setup(n_witnesses=3, k=2)
    log.set_promise_key(ED, ED.keygen(b"promise"))
    for i in range(37):
        log.append(b"filler %d" % i)
    broken = log.submit(b"patch", censor=True)
    assert broken.index == 37 and broken.leaf == leaf_hash(b"patch")
    keys = (ED, log.promise_key.pk, ML, log.key.pk)

    # (a) the checkpoint at the deadline is too small to hold index 37
    small = publish(log, ws)
    ev = audit_promise(broken, ED, log.promise_key.pk, small, log.entries, ML, log.key.pk)
    assert ev is not None and ev.found_leaf is None and verify_broken_promise(ev, *keys)

    # (b) the index is filled by another entry: evidence is one leaf and its proof
    for i in range(30):
        log.append(b"later %d" % i)
    later = publish(log, ws, old_size=small.checkpoint.size)
    ev = audit_promise(broken, ED, log.promise_key.pk, later, log.entries, ML, log.key.pk)
    assert ev is not None and ev.found_leaf == leaf_hash(b"later 0")
    assert verify_broken_promise(ev, *keys)
    assert len(ev.proof) <= (later.checkpoint.size - 1).bit_length() + 1
    extra = ev.wire_size() - ev.promise.wire_size() - later.wire_size()
    assert extra == 32 * (1 + len(ev.proof)) <= 32 * ((later.checkpoint.size - 1).bit_length() + 2)

    # forged evidence is refused: the promised leaf itself, a wrong proof, a deadline not yet due
    assert not verify_broken_promise(dataclasses.replace(ev, found_leaf=broken.leaf), *keys)
    assert not verify_broken_promise(dataclasses.replace(ev, proof=ev.proof[:-1]), *keys)
    early = dataclasses.replace(broken, deadline=later.checkpoint.epoch + 1)
    assert not verify_broken_promise(BrokenPromise(early, later, ev.found_leaf, ev.proof), *keys)
    assert not verify_broken_promise(dataclasses.replace(ev, found_leaf=None, proof=()), *keys)

    # a kept promise yields no evidence
    kept = log.submit(b"patch-2")
    log.append(b"after")
    assert audit_promise(kept, ED, log.promise_key.pk, publish(log, ws, old_size=later.checkpoint.size), log.entries,
                         ML, log.key.pk) is None


def test_operator_key_rotation_and_stateful_witness_index():
    ED = get_scheme("ed25519")
    log, ws, policy = make_setup(ED, n_witnesses=3, k=2, witness_scheme=LMS)
    log.append(b"a")
    publish(log, ws)
    new = LMS.keygen(b"pq-op")
    e0 = log.rotate_key(LMS, new, log_indexed=True)
    for w in ws:
        w.rotate_log_key(LMS, new.pk, e0, log_indexed=True)
    policy.log_rotation = (e0, LMS, new.pk, True)
    log.append(b"b")
    scp = publish(log, ws, now=1, old_size=1)
    assert lms_sig_index(scp.log_sig) == 0 and scp.checkpoint.epoch == e0
    dev = DeviceVerifier(policy)
    assert dev.adopt(scp, [])[0]
    # a checkpoint for epoch >= e0 signed with the old classical key is refused
    forged = SignedCheckpoint(scp.checkpoint, ED.sign(ED.keygen(b"log").sk, scp.checkpoint.log_message()))
    assert ws[0].cosign(forged, [], 2)[1] == "bad log signature"
    # refused by the cheap index check (Algorithm 3) before the signature is verified
    assert DeviceVerifier(policy).adopt(forged.with_cosigs(scp.cosigs), [])[1] in (
        "one-time-key index != epoch", "bad log signature")
    # a stateful witness cosignature made at the wrong one-time index is not counted
    from lbi.log.checkpoint import cosig_message
    wrong = Cosignature(ws[0].name, 5, LMS.sign(ws[0].key.sk, cosig_message(scp.checkpoint, 5), index=7))
    d = DeviceVerifier(policy)
    ok, why = d.adopt(scp.with_cosigs([wrong, scp.cosigs[1]]), [])
    assert not ok and "k=2" in why


# --- logged operator-key rotation (C3): the announcement is a witnessed log entry ----
def publish_rot(log, ws, now):
    """Publication that hands witnesses the revocation and rotation entries since their last cosign."""
    scp = log.checkpoint()
    for w in ws:
        old = w.last.checkpoint.size if w.last else 0
        new = scp.checkpoint.size
        cs, why = w.cosign(scp, log.consistency_proof(old, new), now, rotations=log.rotation_delta(old, new))
        assert cs is not None, why
        log.add_cosignature(scp.checkpoint.epoch, cs)
    return scp


def rotation_world():
    ED = get_scheme("ed25519")
    log, ws, policy = make_setup(ED, n_witnesses=3, k=2)
    log.append(b"fw-0")
    s0 = publish_rot(log, ws, 0)
    dev = DeviceVerifier(copy.deepcopy(policy))
    assert dev.adopt(s0, [])[0]  # the device goes offline here
    log.append(b"fw-1")
    publish_rot(log, ws, 1)
    new = LMS.keygen(b"pq-operator")
    e0 = log.rotate_key(LMS, new, log_indexed=True, logged=True)
    ann = publish_rot(log, ws, 2)  # epoch e0 - 1: old key, contains the rotation entry
    assert ann.checkpoint.epoch == e0 - 1 and ED.verify(policy.log_pk, ann.checkpoint.log_message(), ann.log_sig)
    for i in range(2):
        log.append(b"fw-%d" % (2 + i))
        publish_rot(log, ws, 3 + i)  # new key; witnesses learned it from the entry
    return log, ws, policy, dev, new, e0, ann


def test_logged_rotation_witnesses_learn_it_and_offline_device_catches_up():
    from lbi.log.tlog import parse_rotation_entry
    log, ws, policy, dev, new, e0, ann = rotation_world()
    latest = log.latest
    assert lms_sig_index(latest.log_sig) == latest.checkpoint.epoch - e0 == 1
    assert all(w._log_key(e0)[2] == new.pk for w in ws)
    # the device slept through the rotation: the newest checkpoint does not verify under the old key
    size0 = dev.trusted.size
    assert dev.adopt(latest, log.consistency_proof(size0, latest.checkpoint.size)) == (False, "bad log signature")
    # catch-up: adopt the announcing checkpoint, apply the rotation package, adopt the newest
    assert dev.adopt(ann, log.consistency_proof(size0, ann.checkpoint.size))[0]
    pkg = log.rotation_package(e0)
    assert parse_rotation_entry(pkg.entry) == (e0, LMS.name, True, new.pk)
    assert dev.apply_rotation(pkg.entry, pkg.index, list(pkg.inclusion)) == (True, "rotation applied")
    ok, why = dev.adopt(latest, log.consistency_proof(ann.checkpoint.size, latest.checkpoint.size))
    assert ok, why
    # an index != epoch - e0 under the new key is refused
    cp = Checkpoint(ORIGIN, latest.checkpoint.size + 1, b"\x00" * 32, latest.checkpoint.epoch + 1)
    bad = SignedCheckpoint(cp, new.sk.sign_at(cp.epoch, cp.log_message()))
    assert ws[0].cosign(bad, [], 9)[1] == "one-time-key index != epoch"


def test_rotation_entry_not_in_accepted_checkpoint_is_rejected():
    from lbi.log.tlog import RotationOp, rotation_entry
    log, ws, policy, dev, new, e0, ann = rotation_world()
    size0 = dev.trusted.size
    pkg = log.rotation_package(e0)
    # before adopting the announcing checkpoint, the package does not apply
    assert not dev.apply_rotation(pkg.entry, pkg.index, list(pkg.inclusion))[0]
    assert dev.adopt(ann, log.consistency_proof(size0, ann.checkpoint.size))[0]
    # an attacker's rotation entry (its own key) that was never logged
    evil = LMS.keygen(b"attacker")
    fake = rotation_entry(e0, LMS.name, evil.pk, True)
    ok, why = dev.apply_rotation(fake, pkg.index, list(pkg.inclusion))
    assert not ok and why == "rotation entry not in the trusted checkpoint"
    assert dev.policy.rotations == []
    # nobody but the operator can get a rotation entry logged
    with pytest.raises(ValueError):
        log.submit(fake)
    # a witness handed a rotation entry that is not in the checkpoint refuses it
    log2, ws2, _ = make_setup(get_scheme("ed25519"), n_witnesses=1, k=1)
    log2.append(b"a")
    scp = log2.checkpoint()
    op = RotationOp(0, rotation_entry(scp.checkpoint.epoch + 1, LMS.name, evil.pk, True), ())
    assert ws2[0].cosign(scp, [], 0, rotations=[op]) == (None, "rotation entry not logged in this checkpoint")


def test_witness_refuses_checkpoint_signed_by_unannounced_key():
    ED = get_scheme("ed25519")
    log, ws, _ = make_setup(ED, n_witnesses=2, k=2)
    log.append(b"a")
    publish_rot(log, ws, 0)
    # (1) the operator switches keys without logging an announcement
    log.rotate_key(LMS, LMS.keygen(b"unannounced"), log_indexed=True, logged=False)
    log.append(b"b")
    scp = log.checkpoint()
    assert ws[0].cosign(scp, log.consistency_proof(1, 2), 1, rotations=log.rotation_delta(1, 2)) == \
        (None, "bad log signature")
    # (2) a logged rotation whose entry the witness was not shown when cosigning e0 - 1
    log, ws, _ = make_setup(ED, n_witnesses=2, k=2)
    log.append(b"a")
    publish_rot(log, ws, 0)
    e0 = log.rotate_key(LMS, LMS.keygen(b"pq"), log_indexed=True, logged=True)
    ann = log.checkpoint()
    for w in ws[:1]:
        assert w.cosign(ann, log.consistency_proof(1, ann.checkpoint.size), 1,
                        rotations=log.rotation_delta(1, ann.checkpoint.size))[1] == "ok"
    assert ws[1].cosign(ann, log.consistency_proof(1, ann.checkpoint.size), 1)[1] == "ok"  # not told
    log.append(b"b")
    nxt = log.checkpoint()
    assert nxt.checkpoint.epoch == e0
    proof = log.consistency_proof(ann.checkpoint.size, nxt.checkpoint.size)
    assert ws[0].cosign(nxt, proof, 2)[1] == "ok"
    assert ws[1].cosign(nxt, proof, 2) == (None, "bad log signature")


def test_same_size_different_root_at_later_epoch_is_fork_evidence():
    """W5: a later-epoch checkpoint of the same size but a different root is refused AND kept as
    evidence (two operator-signed checkpoints that cannot both be prefixes of one log)."""
    log, ws, _ = make_setup(n_witnesses=1, k=1)
    log.append(b"a")
    publish(log, ws)
    other = copy.deepcopy(log)
    other.entries, other.tree, other.checkpoints = [], type(log.tree)(), {}
    other.append(b"b")
    scp = other.checkpoint()  # epoch 1, size 1, different root
    assert scp.checkpoint.epoch == 1 and scp.checkpoint.size == 1
    assert ws[0].cosign(scp, [], 1) == (None, "tree did not grow")
    assert ws[0].evidence and ws[0].evidence[-1].kind == "fork"


# --- executed LM-OTS one-time-key-reuse forgery (A8) ----------------------------------
def test_lmots_reuse_forgery_mechanism():
    """Two signatures at one index -> a valid signature on a new message (small grind:
    the message pair is chosen so the expected attempts are below 2e4)."""
    from experiments.lms_forgery import forge, leak_from_reuse, success_probability
    from lbi.pq.lms import lms_verify
    from lbi.pq.schemes import LMSScheme
    S = LMSScheme("LMS_SHA256_M24_H5", "LMOTS_SHA256_N24_W8")
    kp = S.keygen(b"unit-forgery")
    for t in range(200):
        ma, mb = b"a-%d" % t, b"b-%d" % t
        sa, sb = kp.sk.sign_at(3, ma, unsafe=True), kp.sk.sign_at(3, mb, unsafe=True)
        leak = leak_from_reuse(kp.pk, ma, sa, mb, sb)
        if success_probability(leak.mins, S.ots) > 5e-5:
            break
    target = b"attacker-chosen message"
    f = forge(leak, target, max_attempts=2_000_000)
    assert f is not None and lms_verify(kp.pk, target, f.sig) and lms_sig_index(f.sig) == 3
    assert not lms_verify(kp.pk, target + b"!", f.sig)
    with pytest.raises(ValueError):  # one signature per index leaks nothing usable
        leak_from_reuse(kp.pk, ma, sa, b"x", kp.sk.sign_at(4, b"x"))


def check_A8_forgery(res):
    a, b1, b2 = res["a"], res["b_same"], res["b_later"]
    # (a) conventional stateful LMS + witnesses: reuse unnoticed, forgery cosigned and installed
    assert res["a_all_cosigned"] and res["a_evidence_after_reuse"] == 0 and res["a_reused_indices"] == [1, 2, 3, 4]
    assert a["sig_valid"] and set(a["witnesses"]) == {"ok"} and a["installed"] and a["evidence"] == 0
    # (b) log-indexed: every reuse is equivocation evidence; forgeries confined to epoch q + e0
    assert res["b_reuse_refusals"] == ["equivocation: second checkpoint for a seen epoch"]
    assert res["b_evidence_after_reuse"] == 20
    assert b1["sig_valid"] and b1["epoch"] == b1["q"] and not b1["installed"]
    assert set(b1["witnesses"]) == {"equivocation: second checkpoint for a seen epoch"} and b1["new_evidence"] == 5
    assert b2["sig_valid"] and b2["epoch"] > b2["q"] and not b2["installed"]
    assert set(b2["witnesses"]) == {"one-time-key index != epoch"}
    assert b2["device"] == "checkpoint rejected: one-time-key index != epoch"


def test_A8_executed_forgery_with_recorded_C():
    """Uses the C' values recorded from the reference grind (see attacks.A8F_C); the forged
    signatures are rebuilt from the leaked chain values and checked with lms_verify."""
    from experiments import attacks
    _, res = attacks.log_A8_forgery()
    check_A8_forgery(res)
    assert (res["a"]["attempts"], res["b_same"]["attempts"], res["b_later"]["attempts"]) == \
        (168801313, 33545239, 14278681)


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("LBI_REGRIND"), reason="set LBI_REGRIND=1 (about 6 minutes)")
def test_A8_executed_forgery_regrind():
    """Re-runs the three grinds from C' = 0 (about 6 minutes single-threaded)."""
    from experiments import attacks
    _, res = attacks.log_A8_forgery(regrind=True)
    check_A8_forgery(res)
    assert res["a"]["ground_now"] and res["a"]["attempts"] == attacks.A8F_GRIND["conventional"][0]
    assert res["b_same"]["attempts"] == attacks.A8F_GRIND["same-epoch"][0]
    assert res["b_later"]["attempts"] == attacks.A8F_GRIND["later-epoch"][0]


def test_checkpoint_origin_must_be_single_line():
    import pytest
    from lbi.log.checkpoint import Checkpoint
    for bad in ("", "log\nevil", "log\r"):
        with pytest.raises(ValueError):
            Checkpoint(bad, 1, bytes(32), 0)
    Checkpoint("example.org/log", 1, bytes(32), 0)
