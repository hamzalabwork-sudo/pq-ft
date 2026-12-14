"""Challenge-response freshness for devices without a clock (lbi.log.freshness, rule W11).

What the mechanism guarantees (module docstring of lbi.log.freshness): if a device accepts its
checkpoint C for nonce N, then >= k - f honest witnesses signed (C, N) after N was drawn, C was
the latest checkpoint each of them had cosigned at that moment, and (for f < 2k - n) no checkpoint
newer than C had k cosignatures when N was drawn. No device clock is used anywhere below
(``now=None``, ``max_age=None``).
"""
import os

from lbi.log.checkpoint import Cosignature
from lbi.log.freshness import (BatchProof, ClocklessFreshness, FreshnessCosignature, NonceBatch,
                               freshness_batch_message, freshness_message)
from lbi.log.tlog import TransparencyLog
from lbi.log.verifier import DeviceVerifier, TrustPolicy
from lbi.log.witness import Witness
from lbi.pq.schemes import get_scheme

ORIGIN = "example.org/firmware-log"
ML = get_scheme("ml-dsa-44")
LMS = get_scheme("lms-m24_h5-w4")
N, K = 5, 4  # f < 2k - n = 3: up to 2 Byzantine witnesses


def world(witness_scheme=ML, fresh_keys=False):
    lk = ML.keygen(b"log")
    log = TransparencyLog(ORIGIN, ML, lk)
    ws = [Witness(f"w{i}", witness_scheme, witness_scheme.keygen(b"w%d" % i), ML, lk.pk, ORIGIN) for i in range(N)]
    if fresh_keys:
        for i, w in enumerate(ws):
            w.fresh_key = (ML, ML.keygen(b"fresh-w%d" % i))
    policy = TrustPolicy(ORIGIN, ML, lk.pk, {w.name: (w.scheme, w.key.pk) for w in ws}, K)  # no max_age: no clock
    return log, ws, policy


def publish(log, ws, now=0):
    scp = log.checkpoint()
    for w in ws:
        old = w.last.checkpoint.size if w.last else 0
        cs, why = w.cosign(scp, log.consistency_proof(old, scp.checkpoint.size), now)
        assert cs is not None, why
        scp.cosigs.append(cs)
    return scp


def device(policy, scp, secret=b"device-secret", **kw):
    dev = DeviceVerifier(policy)
    assert dev.adopt(scp, [], now=None) == (True, "adopted")
    return ClocklessFreshness(dev, secret, **kw)


def answers(ws, nonce):
    out = []
    for w in ws:
        r, why = w.cosign_nonce(nonce)
        assert r is not None, why
        out.append(r)
    return out


def byzantine_answer(w, cp, nonce):
    """A Byzantine witness signs any checkpoint it likes, e.g. the old one."""
    return FreshnessCosignature(w.name, cp, w.scheme.sign(w.key.sk, freshness_message(cp, nonce)))


def two_checkpoints(cosign_c2=None):
    """C1 cosigned by all; C2 (with a patch) cosigned by ``cosign_c2`` (default: all)."""
    log, ws, policy = world()
    for i in range(8):
        log.append(b"manifest-%d" % i)
    s1 = publish(log, ws)
    fd = device(policy, s1)
    log.append(b"security patch")
    s2 = publish(log, ws if cosign_c2 is None else [ws[i] for i in cosign_c2], now=10)
    return log, ws, fd, s1, s2


# --- honest flow ----------------------------------------------------------------------------
def test_honest_flow():
    log, ws, policy = world()
    log.append(b"manifest-0")
    s1 = publish(log, ws)
    fd = device(policy, s1)
    assert not fd.fresh
    nonce = fd.challenge()
    assert len(nonce) == 16
    ok, why = fd.accept(answers(ws, nonce))
    assert (ok, why) == (True, "fresh") and fd.fresh
    assert fd.stats["sig_verifies"] == K  # stops after the k-th valid signature
    # a second check needs a new nonce; the previous result does not carry over
    n2 = fd.challenge()
    assert n2 != nonce and not fd.fresh
    assert fd.accept(answers(ws, n2))[0]


def test_nonces_are_unpredictable_and_never_repeat():
    log, ws, policy = world()
    log.append(b"m")
    s1 = publish(log, ws)
    a, b = device(policy, s1, secret=b"a"), device(policy, s1, secret=b"b")
    na = [a.challenge() for _ in range(100)]
    assert len(set(na)) == 100
    assert a.counter == 100
    assert b.challenge() != na[0]  # depends on the device secret, not only on the counter


# --- replay -----------------------------------------------------------------------------------
def test_replayed_response_rejected():
    log, ws, policy = world()
    log.append(b"m")
    s1 = publish(log, ws)
    fd = device(policy, s1)
    n1 = fd.challenge()
    old = answers(ws, n1)
    assert fd.accept(old)[0]
    # single use: the nonce is retired once answered
    ok, why = fd.accept(old)
    assert not ok and "single use" in why
    # responses to an earlier nonce do not answer a new one
    fd.challenge()
    ok, why = fd.accept(old)
    assert not ok and "stale view" in why and not fd.fresh
    # nor do responses to another device's nonce
    other = device(policy, s1, secret=b"other")
    theirs = answers(ws, other.challenge())
    assert not fd.accept(theirs)[0]
    # a failed attempt keeps the nonce outstanding: the genuine answers still arrive
    assert fd.accept(answers(ws, fd.outstanding))[0]


def test_unanswered_check_after_new_challenge_is_rejected():
    log, ws, policy = world()
    log.append(b"m")
    s1 = publish(log, ws)
    fd = device(policy, s1)
    n1 = fd.challenge()
    delayed = answers(ws, n1)  # the adversary holds these back ...
    fd.challenge()  # ... until the device's next check
    assert not fd.accept(delayed)[0]


# --- freeze attack (A7 for a clockless device) ------------------------------------------------
def test_freeze_older_checkpoint_rejected():
    """C2 (a patch) has k cosignatures; the network withholds it and serves the old view C1."""
    log, ws, fd, s1, s2 = two_checkpoints()
    nonce = fd.challenge()
    honest = answers(ws, nonce)  # every witness's latest is now C2
    assert all(r.checkpoint == s2.checkpoint for r in honest)
    ok, why = fd.accept(honest)  # the device cannot use them for C1 ...
    assert not ok and "stale view" in why
    # ... and two Byzantine witnesses signing (C1, N) are not enough
    byz = [byzantine_answer(w, s1.checkpoint, nonce) for w in ws[3:]]
    assert not fd.accept(byz + honest)[0]
    # forwarding the honest answers with C2 itself makes the device adopt C2: the patch is visible
    ok, why = fd.accept(honest, scp=s2, consistency=log.consistency_proof(s1.checkpoint.size, s2.checkpoint.size))
    assert (ok, why) == (True, "fresh")
    assert fd.verifier.trusted == s2.checkpoint


def test_freeze_with_byzantine_and_lagging_witnesses_rejected():
    """Tight case for f = 2 < 2k - n = 3: C2 is cosigned by honest w0, w1 and Byzantine w3, w4; honest
    w2 lags and still answers with C1. The adversary gets at most 3 < k signatures over (C1, N)."""
    log, ws, fd, s1, s2 = two_checkpoints(cosign_c2=[0, 1, 3, 4])
    assert len(s2.cosigs) == K
    nonce = fd.challenge()
    lag, why = ws[2].cosign_nonce(nonce)
    assert lag.checkpoint == s1.checkpoint  # an honest, lagging witness
    byz = [byzantine_answer(w, s1.checkpoint, nonce) for w in ws[3:]]
    ok, why = fd.accept([lag] + byz + answers(ws[:2], nonce))
    assert not ok and "stale view" in why


def test_freeze_succeeds_beyond_the_threshold():
    """With f = 3 >= 2k - n the freeze works: the bound f < 2k - n is needed."""
    log, ws, fd, s1, s2 = two_checkpoints(cosign_c2=[0, 2, 3, 4])  # w2, w3, w4 Byzantine; w1 lags
    nonce = fd.challenge()
    lag, _ = ws[1].cosign_nonce(nonce)
    byz = [byzantine_answer(w, s1.checkpoint, nonce) for w in ws[2:]]
    assert fd.accept([lag] + byz) == (True, "fresh")


def test_predictable_nonce_allows_preplay():
    """Why nonces must be unpredictable: with a plain counter, the adversary asks the witnesses for
    the next counter value while C1 is still the latest checkpoint and replays that answer later."""
    log, ws, policy = world()
    log.append(b"m")
    s1 = publish(log, ws)
    fd = device(policy, s1)
    guess = (fd.counter + 1).to_bytes(16, "big")
    preplayed = answers(ws, guess)  # obtained before C2 exists
    log.append(b"security patch")
    publish(log, ws, now=10)
    fd.challenge(nonce=(fd.counter + 1).to_bytes(16, "big"))  # a naive counter nonce
    assert fd.accept(preplayed)[0]  # the frozen view passes
    fd2 = device(policy, s1)
    fd2.challenge()  # PRF nonce
    assert not fd2.accept(preplayed)[0]


# --- quorum -----------------------------------------------------------------------------------
def test_k_minus_1_responses_rejected():
    log, ws, policy = world()
    log.append(b"m")
    s1 = publish(log, ws)
    fd = device(policy, s1)
    nonce = fd.challenge()
    rs = answers(ws, nonce)
    ok, why = fd.accept(rs[:K - 1])
    assert not ok and f"k={K}" in why
    assert not fd.accept(rs[:K - 1] + [rs[0]] * 3)[0]  # duplicates count once
    stranger = Witness("w9", ML, ML.keygen(b"w9"), ML, ws[0].log_pk, ORIGIN)
    stranger.last, stranger._cosigned = s1, {s1.checkpoint.epoch}
    assert not fd.accept(rs[:K - 1] + [stranger.cosign_nonce(nonce)[0]])[0]  # not in the policy
    forged = FreshnessCosignature("w4", s1.checkpoint, rs[3].sig)  # w3's signature, claimed as w4's
    assert not fd.accept(rs[:K - 1] + [forged])[0]
    assert fd.accept(rs[:K])[0]


def test_freshness_signature_is_not_a_cosignature():
    """Domain separation: a freshness signature over (C, N) cannot stand in for a cosignature."""
    log, ws, policy = world()
    log.append(b"m")
    s1 = publish(log, ws)
    fd = device(policy, s1)
    log.append(b"m2")
    scp = log.checkpoint()
    for w in ws:  # the witnesses cosign C2 normally; the adversary keeps the cosignatures
        w.cosign(scp, log.consistency_proof(1, 2), 5)
    nonce = fd.challenge()
    fake = [Cosignature(r.witness, 0, r.sig) for r in answers(ws, nonce)]
    ok, why = DeviceVerifier(policy).adopt(scp.with_cosigs(fake), [])
    assert not ok and "fewer than k" in why


def test_witness_answers_only_for_its_latest_cosigned_checkpoint():
    log, ws, policy = world()
    w = ws[0]
    assert w.cosign_nonce(os.urandom(16)) == (None, "no cosigned checkpoint")
    assert w.cosign_nonce(b"short")[1] == "malformed nonce"
    log.append(b"m")
    s1 = publish(log, ws)
    log.append(b"m2")
    s2 = publish(log, ws, now=5)
    r, _ = w.cosign_nonce(os.urandom(16))
    assert r.checkpoint == s2.checkpoint != s1.checkpoint


# --- stateful witness keys --------------------------------------------------------------------
def test_lms_witnesses_need_a_stateless_freshness_key():
    log, ws, policy = world(witness_scheme=LMS)
    log.append(b"m")
    s1 = publish(log, ws)
    nonce = os.urandom(16)
    assert ws[0].cosign_nonce(nonce) == (None, "no stateless key for freshness")
    # deployment: each LMS witness also holds a stateless (ML-DSA-44) key for freshness, and
    # devices store its public key next to the witness key
    for i, w in enumerate(ws):
        w.fresh_key = (ML, ML.keygen(b"fresh-w%d" % i))
    issued = {w.name: dict(w._issued) for w in ws}
    fd = device(policy, s1)
    nonce = fd.challenge()
    rs = answers(ws, nonce)
    assert not fd.accept(rs)[0]  # the device does not know the freshness keys
    fd.fresh_keys = {w.name: (ML, w.fresh_key[1].pk) for w in ws}
    assert fd.accept(rs) == (True, "fresh")
    assert {w.name: dict(w._issued) for w in ws} == issued  # no LMS one-time key was spent


# --- batched responses ------------------------------------------------------------------------
def test_batched_responses():
    log, ws, policy = world()
    log.append(b"m")
    s1 = publish(log, ws)
    fd, other = device(policy, s1), device(policy, s1, secret=b"other")
    mine, theirs = fd.challenge(), other.challenge()
    nonces = [os.urandom(16) for _ in range(1000)]
    nonces[517], nonces[42] = mine, theirs
    batch = NonceBatch(nonces)
    sigs = []
    for w in ws:
        r, why = w.cosign_nonce_batch(batch.root, batch.size)
        assert r is not None, why
        sigs.append(r)
    p = batch.proof(517)
    assert len(p.proof) == 10 and p.wire_size() == 8 + 320
    assert not fd.accept(sigs[:K - 1], batch=p)[0]  # k - 1 batch signatures
    assert not fd.accept(sigs, batch=batch.proof(42))[0]  # another device's proof
    assert not fd.accept(sigs, batch=BatchProof(517, 999, p.proof))[0]  # wrong batch size
    assert not fd.accept(sigs)[0]  # batch signatures are not per-device signatures
    assert fd.accept(sigs, batch=p) == (True, "fresh")
    assert not fd.accept(sigs, batch=p)[0]  # single use
    fd.challenge()
    assert not fd.accept(sigs, batch=p)[0]  # replay to a later check
    assert other.accept(sigs, batch=batch.proof(42))[0]  # the other device of the batch


def test_batched_freeze_rejected():
    log, ws, fd, s1, s2 = two_checkpoints()
    nonce = fd.challenge()
    batch = NonceBatch([os.urandom(16), nonce, os.urandom(16)])
    sigs = [w.cosign_nonce_batch(batch.root, batch.size)[0] for w in ws]
    assert all(r.checkpoint == s2.checkpoint for r in sigs)
    byz = [FreshnessCosignature(w.name, s1.checkpoint,
                                w.scheme.sign(w.key.sk, freshness_batch_message(s1.checkpoint, batch.root, 3)))
           for w in ws[3:]]
    assert not fd.accept(byz + sigs, batch=batch.proof(1))[0]
    cons = log.consistency_proof(s1.checkpoint.size, s2.checkpoint.size)
    assert fd.accept(sigs, batch=batch.proof(1), scp=s2, consistency=cons) == (True, "fresh")
