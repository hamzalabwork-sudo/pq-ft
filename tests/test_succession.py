"""Origin succession (paper, "Reconfiguration and recovery"): after a quorum split, a whole-
operator restore or a lost signer state, a vendor-signed succession entry retires the origin.
It is the first entry of the successor log, whose tree extends the last checkpoint that
gathered k cosignatures (the base)."""
import copy

from lbi.app.firmware import FirmwareDevice, UpdatePackage, Vendor
from lbi.log.tlog import SuccessionOp, Succession, TransparencyLog
from lbi.log.verifier import DeviceVerifier, TrustPolicy
from lbi.log.witness import Witness
from lbi.merkle.sparse import SparseMerkleTree
from lbi.pq.lms import lms_sig_index
from lbi.pq.schemes import get_scheme

ED, ML, LMS = get_scheme("ed25519"), get_scheme("ml-dsa-44"), get_scheme("lms-m24_h5-w4")
ORIGIN, SUCC, CLASS = "example.org/firmware-log", "example.org/firmware-log/2", "sensor"


class World:
    """Ed25519 operator, n ML-DSA-44 witnesses (k of n), ML-DSA-44 vendor, revocation enabled."""

    def __init__(self, n=3, k=2):
        self.vendor = Vendor(ML, ML.keygen(b"vendor"))
        op = ED.keygen(b"operator")
        self.log = TransparencyLog(ORIGIN, ED, op)
        self.log.revocations = SparseMerkleTree()
        self.ws = [Witness(f"w{i}", ML, ML.keygen(b"w%d" % i), ED, op.pk, ORIGIN, vendor=(ML, self.vendor.key.pk))
                   for i in range(n)]
        self.policy = TrustPolicy(ORIGIN, ED, op.pk, {w.name: (w.scheme, w.key.pk) for w in self.ws}, k)

    def device(self) -> FirmwareDevice:
        return FirmwareDevice(DeviceVerifier(copy.deepcopy(self.policy)), ML, self.vendor.key.pk, CLASS)

    def release(self, seq, log=None):
        sm = self.vendor.sign(CLASS, seq, b"image %d" % seq)
        (log or self.log).append(sm.entry())
        return sm

    def cosign(self, log, scp, now, ws=None, op=None):
        """Every witness cosigns scp; with a succession op, proofs start at the base."""
        out = []
        for w in self.ws if ws is None else ws:
            old = op_base(op) if op is not None else (w.last.checkpoint.size if w.last else 0)
            new = scp.checkpoint.size
            cs, why = w.cosign(scp, log.consistency_proof(old, new), now, log.revocation_delta(old, new),
                               log.rotation_delta(old, new), succession=op)
            out.append(why)
            if cs is not None:
                log.add_cosignature(scp.checkpoint.epoch, cs)
        return out

    def publish(self, now, log=None):
        log = log or self.log
        scp = log.checkpoint()
        assert set(self.cosign(log, scp, now)) <= {"ok", "re-cosigned"}
        return scp

    def succession(self, base, epoch0, key, successor=SUCC, witnesses=None, k=2, signer=None):
        """A succession entry signed by the vendor (or by `signer`)."""
        ws = self.ws if witnesses is None else witnesses
        s = Succession(ORIGIN, successor, base.size, base.root, base.revocation_root, epoch0, LMS.name, key.pk,
                       True, tuple((w.name, w.scheme.name, w.key.pk) for w in ws), k)
        return s.entry(ML.sign((signer or self.vendor.key).sk, s.body()))

    def package(self, dev, sm, log, scp=None):
        scp = scp or log.latest
        idx, size, t = log.entries.index(sm.entry()), scp.checkpoint.size, dev.verifier.trusted
        return UpdatePackage(sm, idx, log.inclusion_proof(idx, size), log.revocation_proof(sm.revocation_id()),
                             scp, log.consistency_proof(t.size, size) if t is not None else [])


def op_base(op: SuccessionOp) -> int:
    return op.index  # the succession entry sits at index base_size


def follow(dev, log, scp, w: World):
    return dev.verifier.follow_succession(scp, log.consistency_proof(dev.verifier.trusted.size, scp.checkpoint.size),
                                          log.succession_package(), (ML, w.vendor.key.pk))


def recovered(w: World, n_releases=2):
    """Releases and a revocation, published; then the operator loses its signer state and
    the vendor starts a successor with a fresh log-indexed LMS operator key."""
    dev = w.device()
    sms = [w.release(i + 1) for i in range(n_releases)]
    w.publish(0)
    assert dev.install(w.package(dev, sms[0], w.log), now=1) == (True, "installed")
    w.log.revoke(sms[1].revocation_id())
    base = w.publish(1).checkpoint
    key = LMS.keygen(b"successor-operator")
    entry = w.succession(base, w.log.epoch + 1, key)
    new = w.log.succeed(entry, LMS, key)
    return dev, sms, base, key, new


def test_succession_happy_path_device_follows_and_installs_from_successor():
    w = World()
    dev, sms, base, key, new = recovered(w)
    first = new.checkpoint()
    e0 = first.checkpoint.epoch
    assert e0 == base.epoch + 1 and first.checkpoint.origin == SUCC and lms_sig_index(first.log_sig) == 0
    assert new.entries[:base.size] == w.log.entries[:base.size] and new.succession == (base.size, e0)
    assert w.cosign(new, first, 2, op=new.succession_package()) == ["succession followed"] * 3
    assert all(x.origin == SUCC and x.successions[ORIGIN][1] is first for x in w.ws)
    # the device adopts the successor's first checkpoint (current witnesses) and applies the entry
    assert follow(dev, new, first, w) == (True, "succession followed")
    p = dev.verifier.policy
    assert (p.origin, p.log_scheme.name, p.log_pk, p.epoch0, p.k) == (SUCC, LMS.name, key.pk, e0, 2)
    assert dev.verifier.retired == {ORIGIN: new.succession_package().entry}
    # history carries over: old entries verify against the successor; revocations stay
    i = new.entries.index(sms[0].entry())
    assert dev.verifier.check_inclusion(sms[0].entry(), i, new.inclusion_proof(i, new.size))
    pkg = w.package(dev, sms[1], new)
    assert dev.install(pkg, now=2) == (False, "revoked (or no valid non-revocation proof)")
    # the successor's operator signs epoch e at index e - e0; the device installs a new release
    sm3 = w.release(3, new)
    nxt = w.publish(3, new)
    assert lms_sig_index(nxt.log_sig) == nxt.checkpoint.epoch - e0 == 1
    assert dev.install(w.package(dev, sm3, new), now=4) == (True, "installed")


def test_retired_origin_checkpoints_are_refused():
    w = World()
    dev, _, base, _, new = recovered(w)
    before = copy.deepcopy(w.ws)  # witnesses as they were before following the succession
    first = new.checkpoint()
    w.cosign(new, first, 2, op=new.succession_package())
    assert follow(dev, new, first, w)[0]
    # the old operator (e.g. restored) keeps publishing the retired origin
    w.release(9)
    old = w.log.checkpoint()
    assert old.checkpoint.origin == ORIGIN and old.checkpoint.epoch > base.epoch
    assert set(w.cosign(w.log, old, 3)) == {"origin retired"}
    # even with k cosignatures (from witnesses that never followed), devices refuse it
    w.cosign(w.log, old, 3, ws=before)
    assert len(old.cosigs) == 3
    assert dev.verifier.adopt(old, w.log.consistency_proof(base.size, old.checkpoint.size)) == \
        (False, "origin retired")
    assert dev.verifier.adopt(w.log.checkpoints[base.epoch], []) == (False, "origin retired")


def test_succession_not_logged_or_not_adopted_is_refused():
    w = World()
    dev, _, base, key, new = recovered(w)
    first = new.checkpoint()
    op = new.succession_package()
    # (1) a vendor-signed entry that the successor's checkpoint does not include
    other = w.succession(base, first.checkpoint.epoch, LMS.keygen(b"other-operator"))
    fake = SuccessionOp(op.index, other, op.inclusion)
    assert w.ws[0].cosign(first, new.consistency_proof(base.size, new.size), 2, succession=fake) == \
        (None, "succession entry not logged as the successor's first entry")
    proof = new.consistency_proof(base.size, new.size)
    assert dev.verifier.follow_succession(first, proof, fake, (ML, w.vendor.key.pk)) == \
        (False, "succession entry not logged as the successor's first entry")
    # (2) only the operator appends succession entries
    try:
        w.log.submit(other)
        raise AssertionError("submit accepted a succession entry")
    except ValueError:
        pass
    # (3) logged, but the checkpoint that includes it was not adopted: fewer than k cosignatures
    w.cosign(new, first, 2, ws=w.ws[:1], op=op)
    ok, why = follow(dev, new, first, w)
    assert not ok and "fewer than k=2" in why
    assert dev.verifier.policy.origin == ORIGIN and not dev.verifier.retired
    # (4) logged and cosigned, but not signed by the vendor: witnesses and devices refuse it
    w2 = World()
    dev2, _, base2, _, _ = recovered(w2)
    evil_key = LMS.keygen(b"evil-operator")
    evil = w2.log.succeed(w2.succession(base2, w2.log.epoch + 1, evil_key, signer=ML.keygen(b"evil")), LMS, evil_key)
    scp = evil.checkpoint()
    assert set(w2.cosign(evil, scp, 2, op=evil.succession_package())) == {"succession entry not signed by the vendor"}
    for x in w2.ws:  # even if k witnesses had cosigned it
        scp.cosigs.append(x._issue(scp.checkpoint, 2))
    assert follow(dev2, evil, scp, w2) == (False, "succession entry not signed by the vendor")
    # (5) a successor epoch that a witness already used is refused (stateful keys sign an epoch once)
    w3 = World()
    _, _, base3, k3, _ = recovered(w3)
    stale = w3.log.succeed(w3.succession(base3, base3.epoch, k3), LMS, k3)
    assert set(w3.cosign(stale, stale.checkpoint(), 2, op=stale.succession_package())) == {"stale epoch"}


def test_conflicting_second_succession_is_evidence_and_refused():
    w = World()
    dev, _, base, _, new = recovered(w)
    first = new.checkpoint()
    op = new.succession_package()
    w.cosign(new, first, 2, op=op)
    assert follow(dev, new, first, w)[0]
    # re-sending the same succession is an ordinary request, not a conflict
    assert w.ws[0].cosign(first, new.consistency_proof(base.size, new.size), 2, succession=op)[1] == "re-cosigned"
    assert not w.ws[0].evidence
    # the vendor signs a second, different succession of the same origin
    key2 = LMS.keygen(b"second-successor")
    log2 = w.log.succeed(w.succession(base, base.epoch + 1, key2, successor=SUCC + "b"), LMS, key2)
    second = log2.checkpoint()
    assert set(w.cosign(log2, second, 3, op=log2.succession_package())) == \
        {"conflicting succession: origin already retired"}
    ev = w.ws[0].evidence[-1]
    assert ev.kind == "succession" and ev.a is first and ev.b is second
    assert all(len(x.evidence) == 1 for x in w.ws)
    ok, why = dev.verifier.follow_succession(second, [], log2.succession_package(), (ML, w.vendor.key.pk))
    assert (ok, why) == (False, "origin already retired (a succession is single use)")


def test_device_offline_across_succession_catches_up():
    w = World()
    dev = w.device()
    sm1 = w.release(1)
    w.publish(0)
    assert dev.install(w.package(dev, sm1, w.log), now=1)[0]  # the device goes offline here
    w.release(2)
    base = w.publish(1).checkpoint
    # successor with a new witness set: w2 is replaced by w3, k = 2
    key, e0 = LMS.keygen(b"successor-operator"), base.epoch + 1
    w3 = Witness("w3", ML, ML.keygen(b"w3"), LMS, key.pk, SUCC, log_indexed=True, epoch0=e0)
    new = w.log.succeed(w.succession(base, e0, key, witnesses=w.ws[:2] + [w3]), LMS, key)
    first = new.checkpoint()
    w.cosign(new, first, 2, op=new.succession_package())
    assert w3.cosign(first, [], 2)[1] == "ok"  # the new witness starts from the successor's first checkpoint
    w.ws = w.ws[:2] + [w3]
    for i in range(2):
        last_sm = w.release(10 + i, new)
        w.publish(3 + i, new)
    latest = new.latest
    # the newest checkpoint is of an origin the device does not know yet
    assert dev.verifier.adopt(latest, [])[1] == "wrong origin"
    # catch-up: follow the succession from the trusted (pre-base) checkpoint, then adopt the newest
    assert dev.verifier.trusted.size < base.size
    assert follow(dev, new, first, w) == (True, "succession followed")
    assert set(dev.verifier.policy.witnesses) == {"w0", "w1", "w3"}
    assert dev.install(w.package(dev, last_sm, new), now=6) == (True, "installed")
    assert dev.verifier.trusted == latest.checkpoint


def test_quorum_split_recovers_through_succession():
    w = World(n=4, k=3)  # f < 2k - n = 2
    dev = w.device()
    sm1 = w.release(1)
    base = w.publish(0)
    assert dev.install(w.package(dev, sm1, w.log), now=1)[0]
    # the operator equivocates at epoch 1; each branch gets 2 < k cosignatures
    a, b = copy.deepcopy(w.log), copy.deepcopy(w.log)
    w.release(2, a)
    w.release(2, b)
    b.append(b"other")
    ca, cb = a.checkpoint(), b.checkpoint()
    assert w.cosign(a, ca, 1, ws=w.ws[:2]) == ["ok", "ok"] and w.cosign(b, cb, 1, ws=w.ws[2:]) == ["ok", "ok"]
    assert set(w.cosign(b, cb, 1, ws=w.ws[:2])) == {"equivocation: second checkpoint for a seen epoch"}
    assert not dev.verifier.adopt(ca, a.consistency_proof(base.checkpoint.size, ca.checkpoint.size))[0]
    # recovery: the successor extends the base (the last checkpoint with k cosignatures),
    # and every witness follows it although its own last checkpoint lies on a branch
    key = LMS.keygen(b"successor-operator")
    new = w.log.succeed(w.succession(base.checkpoint, 2, key, k=3), LMS, key)
    first = new.checkpoint()
    assert w.cosign(new, first, 2, op=new.succession_package()) == ["succession followed"] * 4
    assert follow(dev, new, first, w) == (True, "succession followed")
    sm2 = w.release(2, new)
    w.publish(3, new)
    assert dev.install(w.package(dev, sm2, new), now=4) == (True, "installed")
