"""Commitment-first migration (lbi.app.migration): a classical fleet receives, before Q-day, a logged,
Ed25519-signed commitment to its post-quantum anchors; the anchors arrive after Q-day. The device
accepts the commitment only with an inclusion proof, freezes on accepting it, accepts only anchors that
hash to it, adopts C* whether its trusted checkpoint is older or newer than C*, and then enforces the C3
cut-over. A kept classical view must be extended by a PQ-cosigned checkpoint before anything installs."""
import copy

from lbi.app.firmware import FirmwareDevice, UpdatePackage, Vendor
from lbi.app.migration import Anchors, MigratingDevice, commitment_body, commitment_entry
from lbi.log.checkpoint import Cosignature, SignedCheckpoint, cosig_message
from lbi.log.tlog import TransparencyLog
from lbi.log.verifier import DeviceVerifier, TrustPolicy
from lbi.log.witness import Witness
from lbi.merkle.sparse import SparseMerkleTree
from lbi.pq.schemes import get_scheme

ED, ML, LMS = get_scheme("ed25519"), get_scheme("ml-dsa-44"), get_scheme("lms-m24_h5-w4")
ORIGIN, CLASS, N, K = "example.org/firmware-log", "sensor", 5, 4


class Fleet:
    def __init__(self):
        self.op = ED.keygen(b"op")
        self.log = TransparencyLog(ORIGIN, ED, self.op)
        self.log.revocations = SparseMerkleTree()
        self.vendor = Vendor(ED, ED.keygen(b"vendor"))
        self.cl = [Witness(f"c{i}", ED, ED.keygen(b"c%d" % i), ED, self.op.pk, ORIGIN) for i in range(N)]
        self.policy = TrustPolicy(ORIGIN, ED, self.op.pk, {w.name: (ED, w.key.pk) for w in self.cl}, K, max_age=1000)
        self.pq: list[Witness] = []

    def publish(self, now, ws=None, log=None):
        log = log or self.log
        scp = log.checkpoint()
        for w in (self.cl + self.pq) if ws is None else ws:
            old = w.last.checkpoint.size if w.last else 0
            cs, why = w.cosign(scp, log.consistency_proof(old, scp.checkpoint.size), now,
                               log.revocation_delta(old, scp.checkpoint.size),
                               rotations=log.rotation_delta(old, scp.checkpoint.size) if w.last else [],
                               audit=None if w.last else log.entry_audit(0, scp.checkpoint.size))
            assert cs is not None, (w.name, why)
            log.add_cosignature(scp.checkpoint.epoch, cs)
        return scp

    def release(self, seq, vendor=None):
        sm = (vendor or self.vendor).sign(CLASS, seq, b"image %d" % seq)
        self.log.append(sm.entry())
        return sm

    def package(self, dev, sm, scp=None, log=None):
        log = log or self.log
        scp = scp or log.latest
        idx, size, t = log.entries.index(sm.entry()), scp.checkpoint.size, dev.verifier.trusted
        return UpdatePackage(sm, idx, log.inclusion_proof(idx, size), log.revocation_proof(sm.revocation_id()),
                             scp, log.consistency_proof(t.size, size) if t is not None else [])

    def migrate(self, now):
        """Before Q-day: a logged commitment (epoch ec) to the PQ anchors, a logged rotation to a
        log-indexed LMS operator key (announced at ec+1), PQ witnesses, PQ vendor key, and C* (epoch
        e0 = ec+2) cosigned by the PQ witnesses."""
        self.op_pq = LMS.keygen(b"pq-op")
        self.vendor_pq = Vendor(ML, ML.keygen(b"pq-vendor"))
        pq_keys = [ML.keygen(b"pq%d" % i) for i in range(N)]
        ec = self.log.epoch + 1
        e0 = ec + 2
        planned = Anchors(tuple((f"pq{i}", ML, k.pk) for i, k in enumerate(pq_keys)), K, (LMS, self.op_pq.pk),
                          (ML, self.vendor_pq.key.pk), None)
        body = commitment_body(planned, e0)
        sig = self.vendor.scheme.sign(self.vendor.key.sk, body)
        self.log.append(commitment_entry(body, sig))
        self.commit_idx = len(self.log.entries) - 1
        self.commit_scp = self.publish(now)
        assert self.commit_scp.checkpoint.epoch == ec
        self.commit_msg = (body, sig)
        self.log.rotate_key(LMS, self.op_pq, log_indexed=True, logged=True)
        ann = self.publish(now)  # epoch e0 - 1, signed by the old key, announces the rotation
        assert ann.checkpoint.epoch + 1 == e0
        self.pq = [Witness(f"pq{i}", ML, pq_keys[i], ED, self.op.pk, ORIGIN, bootstrap_audit=True) for i in range(N)]
        for w in self.pq:
            w.rotate_log_key(LMS, self.op_pq.pk, e0, log_indexed=True)
        self.log.append(b"lbi-migration/v1\n" + self.op_pq.pk + self.vendor_pq.key.pk)
        self.cstar = self.publish(now + 1)
        assert self.cstar.checkpoint.epoch == e0
        star = SignedCheckpoint(self.cstar.checkpoint, self.cstar.log_sig,
                                [c for c in self.cstar.cosigs if c.witness.startswith("pq")])
        self.anchors = Anchors(tuple((w.name, ML, w.key.pk) for w in self.pq), K, (LMS, self.op_pq.pk),
                               (ML, self.vendor_pq.key.pk), star)
        assert commitment_body(self.anchors) == body
        return ann, body, sig

    def commit(self, dev, now):
        """Deliver the logged commitment: adopt the checkpoint that contains it if the device's view is
        older (a routine refresh), then the commitment with its inclusion proof."""
        v = dev.device.verifier
        t = v.trusted
        if t is None or t.epoch < self.commit_scp.checkpoint.epoch:
            cons = [] if t is None else self.log.consistency_proof(t.size, self.commit_scp.checkpoint.size)
            ok, why = v.adopt(self.commit_scp, cons, now)
            assert ok, why
        size = v.trusted.size
        return dev.receive_commitment(*self.commit_msg, self.commit_idx,
                                      self.log.inclusion_proof(self.commit_idx, size), now)

    def device(self):
        return MigratingDevice(FirmwareDevice(DeviceVerifier(copy.deepcopy(self.policy)), ED,
                                              self.vendor.key.pk, CLASS))


def started():
    f = Fleet()
    sm = f.release(1)
    f.publish(0)
    dev = f.device()
    assert dev.install(f.package(dev.device, sm), now=1) == (True, "installed")
    return f, dev


def forge_classical(f, now, seq=99):
    """After Q-day: every classical key is known. A consistent extension with a malicious image,
    operator-signed with the legacy Ed25519 key and cosigned by all classical witness keys."""
    forged = copy.deepcopy(f.log)
    evil = f.vendor.sign(CLASS, seq, b"MALICIOUS")
    forged.append(evil.entry())
    cp = forged.checkpoint().checkpoint
    scp = SignedCheckpoint(cp, ED.sign(f.op.sk, cp.log_message()))
    for w in f.cl:
        scp.cosigs.append(Cosignature(w.name, now, ED.sign(w.key.sk, cosig_message(cp, now))))
    return forged, evil, scp


def test_commitment_freezes_then_anchors_after_qday_restore_updates():
    f, dev = started()
    ann, body, sig = f.migrate(now=2)
    # an unlogged (or wrongly proved) commitment is refused, even with a valid vendor signature
    assert dev.receive_commitment(body, sig, f.commit_idx, [], now=3) == (
        False, "commitment not logged in the trusted checkpoint")
    assert f.commit(dev, now=3)[0] and dev.state == "committed"
    # frozen: even a genuine classical checkpoint and manifest are refused from now on
    sm2 = f.release(2)
    f.publish(4)
    assert dev.install(f.package(dev.device, sm2), now=5) == (False, "frozen: waiting for the committed PQ anchors")
    # --- Q-day: the adversary forges a commitment, anchors and a classical history ---
    fake_body = commitment_body(Anchors(f.anchors.witnesses, 1, f.anchors.operator, f.anchors.operator,
                                        f.anchors.cstar))
    assert dev.receive_commitment(fake_body, ED.sign(f.vendor.key.sk, fake_body), 0, []) == (
        False, "a commitment is already held: changes need the committed PQ anchors")
    forged, evil, fscp = forge_classical(f, 6)
    assert dev.install(f.package(dev.device, evil, fscp, forged), now=6)[0] is False
    mine = [ML.keygen(b"attacker-%d" % i) for i in range(N)]
    fake = Anchors(tuple((f"pq{i}", ML, k.pk) for i, k in enumerate(mine)), K, f.anchors.operator,
                   f.anchors.vendor, f.anchors.cstar)
    t = dev.device.verifier.trusted
    cons = f.log.consistency_proof(t.size, f.cstar.checkpoint.size)
    assert dev.receive_anchors(fake, cons) == (False, "anchors do not match the commitment")
    # --- the genuine anchors arrive (any route, any time) ---
    assert dev.receive_anchors(f.anchors, cons) == (True, "anchored")
    assert dev.device.verifier.trusted == f.cstar.checkpoint
    # the forged classical history is now refused by the cut-over rule
    forged, evil, fscp = forge_classical(f, 7)
    ok, why = dev.install(f.package(dev.device, evil, fscp, forged), now=7)
    assert (ok, why) == (False, "checkpoint rejected: one-time-key index != epoch")  # operator key migrated
    e0 = f.cstar.checkpoint.epoch  # an LMS-shaped garbage signature with the right index: the cosignatures fail
    garbage = (fscp.checkpoint.epoch - e0).to_bytes(4, "big") + bytes(LMS.sig_size - 4)
    ok, why = dev.install(f.package(dev.device, evil, SignedCheckpoint(fscp.checkpoint, garbage, fscp.cosigs),
                                    forged), now=7)
    assert (ok, why) == (False, "checkpoint rejected: fewer than k=4 valid, fresh witness cosignatures")
    # a PQ-cosigned checkpoint and a PQ-signed manifest install
    v3 = f.release(3, f.vendor_pq)
    f.publish(8)
    assert dev.install(f.package(dev.device, v3), now=9) == (True, "installed")
    # the classically signed manifest v2, logged before the migration, is no longer installable
    # (the vendor-key migration is global: authenticity of old entries remains, installability does not)
    assert dev.install(f.package(dev.device, sm2), now=9)[1] in ("rollback: sequence number not higher than installed",
                                                               "bad vendor signature")


def test_cstar_older_than_the_trusted_checkpoint_is_adopted_by_a_prefix_proof():
    f, dev = started()
    ann, body, sig = f.migrate(now=2)
    # the device kept adopting classical checkpoints (it learned the logged rotation) past C* ...
    sm2 = f.release(2)
    later = f.publish(3)
    d = dev.device
    t = d.verifier.trusted
    assert d.verifier.adopt(ann, f.log.consistency_proof(t.size, ann.checkpoint.size), now=3)[0]
    entry_idx = next(i for i, e in enumerate(f.log.entries) if e.startswith(b"lbi-rotate/v1"))
    assert d.verifier.apply_rotation(f.log.entries[entry_idx], entry_idx,
                                     f.log.inclusion_proof(entry_idx, ann.checkpoint.size))[0]
    assert dev.install(f.package(d, sm2, later), now=4) == (True, "installed")
    assert d.verifier.trusted.epoch > f.cstar.checkpoint.epoch
    # ... and only then accepted the commitment: Algorithm 3 would refuse C* as a rollback
    assert f.commit(dev, now=5)[0]
    assert d.verifier.adopt(f.cstar, [], now=5)[1] == "not newer than trusted checkpoint (rollback?)"
    # the anchors are adopted with a consistency proof C* -> C_d; C_d stays trusted
    bad = dev.receive_anchors(f.anchors, [])
    assert bad == (False, "the trusted checkpoint does not extend C*")
    cons = f.log.consistency_proof(f.cstar.checkpoint.size, later.checkpoint.size)
    assert dev.receive_anchors(f.anchors, cons) == (True, "anchored; trusted checkpoint kept (it extends C*)")
    assert d.verifier.trusted == later.checkpoint and d.verifier.policy.pq_cutover_size == f.cstar.checkpoint.size
    # the kept classical view needs a PQ-cosigned extension before anything installs
    assert dev.install(f.package(d, sm2, later), now=6) == (
        False, "kept classical view not yet extended by a PQ-cosigned checkpoint")
    v3 = f.release(3, f.vendor_pq)
    f.publish(7)
    assert dev.install(f.package(d, v3), now=8) == (True, "installed")


def test_kept_classical_view_on_a_branch_the_pq_witnesses_never_cosigned_installs_nothing():
    """A malicious operator shows the classical witnesses branch A and the PQ witnesses branch B, both
    extending C*. A device that froze late keeps C_d on A; after the anchors it installs nothing from A
    and cannot adopt B: a liveness failure the device detects, not a split view."""
    f, _ = started()
    dev = f.device()
    dev.freeze_at = 50
    ann, body, sig = f.migrate(now=2)
    d = dev.device
    assert f.commit(dev, now=3) == (True, "committed")
    t = d.verifier.trusted
    assert d.verifier.adopt(ann, f.log.consistency_proof(t.size, ann.checkpoint.size), now=3)[0]
    ridx = next(i for i, e in enumerate(f.log.entries) if e.startswith(b"lbi-rotate/v1"))
    assert d.verifier.apply_rotation(f.log.entries[ridx], ridx, f.log.inclusion_proof(ridx, ann.checkpoint.size))[0]
    log_a = copy.deepcopy(f.log)
    sm_a = f.vendor_pq.sign(CLASS, 2, b"image on branch A")
    log_a.append(sm_a.entry())
    a = f.publish(4, ws=f.cl, log=log_a)  # classical witnesses only
    sm_b = f.release(2, f.vendor_pq)  # branch B: the PQ witnesses only
    f.publish(4, ws=f.pq)
    t = d.verifier.trusted
    assert d.verifier.adopt(a, log_a.consistency_proof(t.size, a.checkpoint.size), now=4)[0]
    cons = log_a.consistency_proof(f.cstar.checkpoint.size, a.checkpoint.size)
    assert dev.receive_anchors(f.anchors, cons, now=60) == (True, "anchored; trusted checkpoint kept (it extends C*)")
    pkg_a = UpdatePackage(sm_a, log_a.entries.index(sm_a.entry()), log_a.inclusion_proof(
        log_a.entries.index(sm_a.entry()), a.checkpoint.size), log_a.revocation_proof(sm_a.revocation_id()))
    assert dev.install(pkg_a, now=61) == (False, "kept classical view not yet extended by a PQ-cosigned checkpoint")
    f.release(3, f.vendor_pq)
    b2 = f.publish(62, ws=f.pq)  # newer PQ-cosigned checkpoint on B: not an extension of C_d
    pkg_b = f.package(d, sm_b, b2)
    pkg_b.consistency = f.log.consistency_proof(a.checkpoint.size, b2.checkpoint.size)
    ok, why = dev.install(pkg_b, now=63)
    assert not ok and why.startswith("checkpoint rejected"), why
    assert d.verifier.trusted == a.checkpoint


def test_without_a_commitment_before_qday_a_forged_one_is_accepted():
    """The precondition of the extended Theorem 2: the commitment must be accepted before Q-day.
    A device that never received it accepts a forged one (ablation)."""
    f, dev = started()
    f.migrate(now=2)
    mine = [ML.keygen(b"attacker-%d" % i) for i in range(N)]
    fake = Anchors(tuple((f"pq{i}", ML, k.pk) for i, k in enumerate(mine)), K, f.anchors.operator,
                   f.anchors.vendor, f.anchors.cstar)
    body = commitment_body(fake)
    sig = ED.sign(f.vendor.key.sk, body)  # forged with the classical vendor key
    # after Q-day the adversary also forges a classical checkpoint that "logs" it
    forged = copy.deepcopy(started()[0].log)
    forged.append(commitment_entry(body, sig))
    cp = forged.checkpoint().checkpoint
    scp = SignedCheckpoint(cp, ED.sign(f.op.sk, cp.log_message()))
    for w in f.cl:
        scp.cosigs.append(Cosignature(w.name, 5, ED.sign(w.key.sk, cosig_message(cp, 5))))
    v = dev.device.verifier
    assert v.adopt(scp, forged.consistency_proof(v.trusted.size, cp.size), now=5)[0]
    idx = len(forged.entries) - 1
    assert dev.receive_commitment(body, sig, idx, forged.inclusion_proof(idx, cp.size), now=5)[0]


def test_provisioned_freeze_date_keeps_classical_updates_until_then():
    f, _ = started()
    dev = f.device()
    dev.freeze_at = 50
    sm = f.release(2)
    f.publish(0)
    ann, body, sig = f.migrate(now=2)
    assert f.commit(dev, now=3) == (True, "committed")
    # before the provisioned date the device still adopts classical checkpoints and installs
    i = f.log.entries.index(sm.entry())
    size = f.commit_scp.checkpoint.size
    pkg = UpdatePackage(sm, i, f.log.inclusion_proof(i, size), f.log.revocation_proof(sm.revocation_id()))
    assert dev.install(pkg, now=4) == (True, "installed")
    assert dev.install(f.package(dev.device, sm), now=60) == (False, "frozen: waiting for the committed PQ anchors")


def test_revocations_carry_across_the_handover_to_pq_witnesses():
    """An image revoked before the migration stays revoked afterwards: a PQ witness that starts at C*
    without history recomputes the revocation root from the prefix's entries (complete W6 from the
    empty tree), so it refuses a C* whose revocation root drops a logged revocation even when the
    operator hands it no insertions, and the device refuses the image even when it is re-signed with
    the PQ vendor key."""
    f, dev = started()
    bad = f.release(2)
    f.publish(2)
    f.log.revoke(bad.revocation_id())
    f.publish(3)
    # a fresh PQ witness refuses a checkpoint whose revocation root omits the logged revocation
    dropped = copy.deepcopy(f.log)
    dropped.revocations = SparseMerkleTree()
    dropped.append(b"filler")
    dscp = dropped.checkpoint()
    fresh = Witness("probe", ML, ML.keygen(b"probe"), ED, f.op.pk, ORIGIN, bootstrap_audit=True)
    size = dscp.checkpoint.size
    assert fresh.cosign(dscp, [], 4, [])[1] == "complete W6 needs the entries since the last cosigned checkpoint"
    cs, why = fresh.cosign(dscp, [], 4, [], audit=dropped.entry_audit(0, size))
    assert cs is None and why == "revocation logged but not inserted (or inserted twice)"
    # the genuine migration: the PQ witnesses check the inherited root and cosign C*
    f.migrate(now=4)
    assert f.commit(dev, now=5)[0]
    t = dev.device.verifier.trusted
    assert dev.receive_anchors(f.anchors, f.log.consistency_proof(t.size, f.cstar.checkpoint.size)) == (
        True, "anchored")
    assert f.cstar.checkpoint.revocation_root == f.log.revocations.root
    # the same image, re-released under the PQ vendor key, is still refused as revoked
    again = f.release(3, f.vendor_pq)
    again_bad = f.vendor_pq.sign(CLASS, 4, b"image 2")
    f.log.append(again_bad.entry())
    f.publish(6)
    assert dev.install(f.package(dev.device, again_bad), now=7) == (False, "revoked (or no valid non-revocation proof)")
    assert dev.install(f.package(dev.device, again), now=7) == (True, "installed")
