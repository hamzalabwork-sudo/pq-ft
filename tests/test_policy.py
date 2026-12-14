"""Witness-set and threshold changes (paper, "Reconfiguration and recovery"): a vendor-signed
policy entry, logged by the operator, announced by checkpoint e0 - 1 and in force from e0 on.
Witnesses check it under W9, and every cosignature names the policy in force and the announced
one. Devices apply an entry only together with its announcing checkpoint, whose cosignatures under
their current policy must name it, so they walk through changes in order; a new policy needs only
2k' - |W'| > f."""
import copy

import pytest

from lbi.app.firmware import FirmwareDevice, UpdatePackage, Vendor
from lbi.log.tlog import Policy, PolicyOp, TransparencyLog
from lbi.log.verifier import DeviceVerifier, TrustPolicy, policy_is_safe
from lbi.log.witness import Witness
from lbi.merkle.sparse import SparseMerkleTree
from lbi.pq.lms import lms_sig_index
from lbi.pq.schemes import get_scheme

ED, ML, LMS = get_scheme("ed25519"), get_scheme("ml-dsa-44"), get_scheme("lms-m24_h5-w4")
ORIGIN, CLASS = "example.org/firmware-log", "sensor"


class World:
    """Ed25519 operator, n ML-DSA-44 witnesses (k of n), ML-DSA-44 vendor, revocation enabled."""

    def __init__(self, n=3, k=2, f=None):
        self.vendor = Vendor(ML, ML.keygen(b"vendor"))
        self.op = ED.keygen(b"operator")
        self.log = TransparencyLog(ORIGIN, ED, self.op)
        self.log.revocations = SparseMerkleTree()
        self.ws = [self.witness(f"w{i}") for i in range(n)]
        self.policy = TrustPolicy(ORIGIN, ED, self.op.pk, {w.name: (w.scheme, w.key.pk) for w in self.ws}, k, f=f)

    def witness(self, name):
        return Witness(name, ML, ML.keygen(name.encode()), ED, self.op.pk, ORIGIN, vendor=(ML, self.vendor.key.pk))

    def device(self) -> FirmwareDevice:
        return FirmwareDevice(DeviceVerifier(copy.deepcopy(self.policy)), ML, self.vendor.key.pk, CLASS)

    def release(self, seq):
        sm = self.vendor.sign(CLASS, seq, b"image %d" % seq)
        self.log.append(sm.entry())
        return sm

    def cosign(self, scp, now, ws=None, policies=True):
        """Every witness cosigns scp, handed the revocation, rotation and (if `policies`)
        policy entries logged since its last cosigned checkpoint."""
        out, log = [], self.log
        for w in self.ws if ws is None else ws:
            old, new = (w.last.checkpoint.size if w.last else 0), scp.checkpoint.size
            cs, why = w.cosign(scp, log.consistency_proof(old, new), now, log.revocation_delta(old, new),
                               log.rotation_delta(old, new), policies=log.policy_delta(old, new) if policies else None)
            out.append(why)
            if cs is not None:
                log.add_cosignature(scp.checkpoint.epoch, cs)
        return out

    def publish(self, now):
        scp = self.log.checkpoint()
        assert set(self.cosign(scp, now)) <= {"ok", "re-cosigned"}, self.cosign(scp, now)
        return scp

    def entry(self, ws, k, e0=None, signer=None, origin=ORIGIN):
        """A policy entry signed by the vendor (or by `signer`), by default for the epoch after the
        next checkpoint."""
        p = Policy(origin, self.log.epoch + 2 if e0 is None else e0,
                   tuple((w.name, w.scheme.name, w.key.pk) for w in ws), k)
        return p.entry(ML.sign((signer or self.vendor.key).sk, p.body()))

    def change(self, ws, k, now):
        """The vendor changes the policy; the operator logs it and publishes the announcing checkpoint."""
        idx = self.log.log_policy(self.entry(ws, k))
        e0 = self.log.policy_ops[-1][1]
        assert self.log.policy_ops[-1][0] == idx
        ann = self.publish(now)
        assert ann.checkpoint.epoch == e0 - 1
        return e0, ann

    def join(self, w, e0):
        """An added witness starts from the announcing checkpoint."""
        ann = self.log.checkpoints[e0 - 1]
        return w.join(ann, self.log.policy_package(e0), self.log.rotation_delta(0, ann.checkpoint.size))

    def announce(self, e0=None, scp=None, op=None):
        """The policy entry for e0 (or ``op``), with an inclusion proof against scp, as a device takes it."""
        op = op or self.log.policy_package(e0, scp.checkpoint.size)
        return op.entry, op.index, list(op.inclusion), (ML, self.vendor.key.pk)

    def adopt(self, dev, scp, e0=None, op=None):
        """Adopt scp; with e0 (or op), together with the policy entry that scp announces."""
        t = dev.verifier.trusted
        ann = self.announce(e0, scp, op) if (e0 is not None or op is not None) else None
        return dev.verifier.adopt(scp, self.log.consistency_proof(t.size, scp.checkpoint.size) if t else [],
                                  announce=ann)

    def package(self, dev, sm, scp=None):
        log = self.log
        scp = scp or log.latest
        idx, size, t = log.entries.index(sm.entry()), scp.checkpoint.size, dev.verifier.trusted
        return UpdatePackage(sm, idx, log.inclusion_proof(idx, size), log.revocation_proof(sm.revocation_id()),
                             scp, log.consistency_proof(t.size, size) if t is not None else [])


def names(scp):
    return {c.witness for c in scp.cosigs}


def started(**kw):
    w = World(**kw)
    dev = w.device()
    sm = w.release(1)
    w.publish(0)
    assert dev.install(w.package(dev, sm), now=1) == (True, "installed")
    return w, dev


def test_add_witness_and_raise_k_then_install():
    w, dev = started()  # k = 2 of {w0, w1, w2}
    w3 = w.witness("w3")
    e0, ann = w.change(w.ws + [w3], 3, now=1)
    new = frozenset({"w0", "w1", "w2", "w3"})
    assert all(x._policies == [(e0, new)] for x in w.ws)  # W9: learned when cosigning e0 - 1
    assert w.join(w3, e0) == "joined" and w3.last is ann  # the added witness starts from the announcing checkpoint
    w.ws.append(w3)
    # the announcing checkpoint's cosignatures name the entry: without it the device cannot adopt it
    assert w.adopt(copy.deepcopy(dev), ann)[1] == "fewer than k=2 valid, fresh witness cosignatures"
    # the device adopts it under the current policy together with the entry
    assert w.adopt(dev, ann, e0) == (True, "adopted; policy applied")
    ws, k = dev.verifier.policy.quorum(e0)
    assert set(ws) == new and k == 3 and dev.verifier.policy.quorum(e0 - 1)[1] == 2
    sm2 = w.release(2)
    nxt = w.publish(2)
    assert nxt.checkpoint.epoch == e0 and names(nxt) == new
    # from e0 on, two cosignatures no longer suffice, and w3's cosignature counts
    two = nxt.with_cosigs([c for c in nxt.cosigs if c.witness in ("w0", "w1")])
    assert w.adopt(dev, two) == (False, "fewer than k=3 valid, fresh witness cosignatures")
    three = nxt.with_cosigs([c for c in nxt.cosigs if c.witness != "w0"])
    assert dev.install(w.package(dev, sm2, three), now=3) == (True, "installed")
    assert dev.verifier.trusted == nxt.checkpoint


def test_remove_compromised_witness():
    w, dev = started(n=4, k=3)  # f = 2k - n - 1 = 1
    old_dev = copy.deepcopy(dev)  # a device that misses the change
    e0, ann = w.change(w.ws[:3], 3, now=1)  # w3 is compromised: 3 of {w0, w1, w2}
    assert w.adopt(dev, ann, e0) == (True, "adopted; policy applied")
    sm2 = w.release(2)
    scp = w.log.checkpoint()
    # the removed witness stops cosigning from e0 on
    assert w.cosign(scp, 2) == ["ok", "ok", "ok", "not in the witness set for this epoch"]
    assert w.ws[3].cosign(scp, [], 2) == (None, "not in the witness set for this epoch")
    # the compromised key still signs, outside the protocol, naming the old policy: it does not count
    # for the device on the new policy, and the device that missed the change cannot count the honest
    # witnesses, whose cosignatures name the new policy
    evil = w.ws[3]._issue(scp.checkpoint, 2)
    with_evil = scp.with_cosigs(scp.cosigs[:2] + [evil])
    proof = w.log.consistency_proof(ann.checkpoint.size, scp.checkpoint.size)
    assert dev.verifier.adopt(with_evil, proof) == (False, "fewer than k=3 valid, fresh witness cosignatures")
    old_proof = w.log.consistency_proof(old_dev.verifier.trusted.size, scp.checkpoint.size)
    assert old_dev.verifier.adopt(with_evil, old_proof) == (False, "fewer than k=3 valid, fresh witness cosignatures")
    assert dev.install(w.package(dev, sm2, scp), now=3) == (True, "installed")


def test_unsigned_unlogged_replayed_and_foreign_entries_are_refused():
    w, dev = started()
    w3 = w.witness("w3")
    good = w.entry(w.ws + [w3], 3)
    t = dev.verifier.trusted
    w.release(2)
    scp = w.log.checkpoint()
    # (1) not logged: witnesses refuse it, and so do devices
    assert w.ws[0].cosign(scp, w.log.consistency_proof(t.size, scp.checkpoint.size), 1,
                          policies=[PolicyOp(t.size, good, ())]) == (None, "policy entry not logged in this checkpoint")
    with pytest.raises(ValueError):
        w.log.submit(good)  # only the operator appends policy entries
    w.publish(1)
    fake = PolicyOp(0, good, tuple(w.log.inclusion_proof(0, scp.checkpoint.size)))
    assert w.adopt(copy.deepcopy(dev), scp, op=fake) == (False, "policy entry not in this checkpoint")
    assert w.adopt(dev, scp)[0]
    # (2) logged, but not signed by the vendor: witnesses refuse the announcing checkpoint ...
    unsigned = w.entry(w.ws + [w3], 3, signer=ML.keygen(b"attacker"))
    e0 = w.log.epoch + 2
    w.log.log_policy(unsigned)  # the operator does not check vendor signatures
    ann = w.log.checkpoint()
    assert set(w.cosign(ann, 2)) == {"policy entry not signed by the vendor"}
    assert w.join(w3, e0) == "policy entry not signed by the vendor"
    # ... and devices refuse the entry, even in a checkpoint with k cosignatures (witnesses not shown it)
    assert set(w.cosign(ann, 2, policies=False)) == {"ok"}
    assert w.adopt(copy.deepcopy(dev), ann, e0) == (False, "policy entry not signed by the vendor")
    assert w.adopt(dev, ann) == (True, "adopted")  # the entry is dead: the cosignatures do not name it
    assert dev.verifier.policy.policies == [] and all(not x._policies for x in w.ws)
    # (3) an entry for another origin
    with pytest.raises(ValueError):
        w.log.log_policy(w.entry(w.ws, 2, origin="other.org/log"))
    i = w.log.append(w.entry(w.ws, 2, origin="other.org/log"))
    scp = w.log.checkpoint()
    foreign = PolicyOp(i, w.log.entries[i], tuple(w.log.inclusion_proof(i, scp.checkpoint.size)))
    assert w.cosign(scp, 3, ws=w.ws[:1], policies=False) == ["ok"]
    assert w.ws[1].cosign(scp, w.log.consistency_proof(ann.checkpoint.size, scp.checkpoint.size), 3,
                          policies=[foreign])[1].startswith("policy entry does not announce the next epoch")
    w.cosign(scp, 3, ws=w.ws[1:], policies=False)
    assert w.adopt(copy.deepcopy(dev), scp, op=foreign) == (False, "policy entry for another origin")
    assert w.adopt(dev, scp)[0]
    # (4) replay: a valid change, applied, then re-logged at a later epoch
    w4 = w.witness("w4")
    e1, ann1 = w.change(w.ws + [w4], 3, now=4)
    assert w.adopt(dev, ann1, e1) == (True, "adopted; policy applied")
    assert w.join(w4, e1) == "joined"
    w.ws.append(w4)
    replayed = w.log.entries[w.log.policy_ops[-1][0]]
    j = w.log.append(replayed)
    scp = w.log.checkpoint()
    op = PolicyOp(j, replayed, tuple(w.log.inclusion_proof(j, scp.checkpoint.size)))
    assert w.ws[0].cosign(scp, w.log.consistency_proof(ann1.checkpoint.size, scp.checkpoint.size), 5,
                          policies=[op])[1].startswith("policy entry does not announce the next epoch")
    assert set(w.cosign(scp, 5, policies=False)) == {"ok"}
    assert w.adopt(copy.deepcopy(dev), scp, op=op) == (False, "not newer than the policy in force (replay?)")
    assert w.adopt(dev, scp)[0]
    assert len(dev.verifier.policy.policies) == 1


def test_new_policy_must_satisfy_its_own_condition():
    # replacing w2 by w3 at k = 2 (f = 0): no condition between old and new policy is needed
    w, dev = started()
    e0, ann = w.change(w.ws[:2] + [w.witness("w3")], 2, now=1)
    assert w.adopt(dev, ann, e0) == (True, "adopted; policy applied")
    # the new policy alone must satisfy the theorem's condition: 2k' - |W'| > f (configured f = 0)
    w, dev = started(n=3, k=3, f=0)
    e0, ann = w.change(w.ws + [w.witness("w3")], 2, now=1)  # 2k' - |W'| = 0
    assert w.adopt(copy.deepcopy(dev), ann, e0) == (False, "policy violates 2k' - |W'| > f for f=0")
    # the device cannot adopt the announcing checkpoint without the entry either: it stays live only
    # by refusing the change, never by counting cosignatures that name a policy it does not hold
    assert w.adopt(dev, ann)[1] == "fewer than k=3 valid, fresh witness cosignatures"
    # the condition itself, with the paper's k = 4 of n = 5 (f = 2)
    ws = {f"w{i}": (ML, b"%d" % i) for i in range(7)}
    five = {n: ws[n] for n in ("w0", "w1", "w2", "w3", "w4")}
    assert policy_is_safe(five, 4, 2) and not policy_is_safe(five, 3, 2) and not policy_is_safe(five, 6, 2)
    assert policy_is_safe({n: five[n] for n in ("w0", "w1", "w2", "w3")}, 4, 2)  # drop one
    assert policy_is_safe({**{n: five[n] for n in ("w0", "w1", "w2", "w3")}, "w5": ws["w5"]}, 4, 2)  # replace one


def test_f_is_fixed_at_provisioning():
    # f = 1 for 3 of 4; removing a witness must not raise f, so a replacement can be added at the same k
    w, dev = started(n=4, k=3)
    e1, ann1 = w.change(w.ws[:3], 3, now=1)
    assert w.adopt(dev, ann1, e1) == (True, "adopted; policy applied")
    w.ws = w.ws[:3]
    w.release(2)
    w.publish(2)
    w4 = w.witness("w4")
    e2, ann2 = w.change(w.ws + [w4], 3, now=3)
    assert dev.verifier.policy.tolerated_f() == 1
    assert w.adopt(dev, ann2, e2) == (True, "adopted; policy applied")


def test_device_offline_across_two_changes_catches_up():
    w, dev = started()  # dev goes offline here
    dev_b = copy.deepcopy(dev)
    w3 = w.witness("w3")
    e1, ann1 = w.change(w.ws + [w3], 3, now=1)  # add w3, k = 3
    assert w.join(w3, e1) == "joined"
    w.ws.append(w3)
    w.release(2)
    w.publish(2)
    e2, ann2 = w.change([x for x in w.ws if x.name != "w2"], 3, now=3)  # remove w2 (f = 1 under k = 3 of 4)
    w.ws = [x for x in w.ws if x.name != "w2"]
    for i in range(2):
        last_sm = w.release(10 + i)
        w.publish(4 + i)
    latest = w.log.latest
    assert names(latest) == {"w0", "w1", "w3"}
    # (A) catch up change by change: adopt each announcing checkpoint together with its entry
    assert w.adopt(dev, ann1, e1) == (True, "adopted; policy applied")
    assert w.adopt(dev, ann2, e2) == (True, "adopted; policy applied")
    assert dev.install(w.package(dev, last_sm), now=6) == (True, "installed")
    assert dev.verifier.trusted == latest.checkpoint
    # (B) a device cannot skip a change: honest cosignatures of later checkpoints name the newer policy
    assert dev_b.install(w.package(dev_b, last_sm), now=6)[0] is False
    assert w.adopt(dev_b, ann2, e2)[1] == "fewer than k=2 valid, fresh witness cosignatures"
    assert w.adopt(dev_b, ann1, e1)[0] and w.adopt(dev_b, ann2, e2)[0]
    assert set(dev_b.verifier.policy.quorum(latest.checkpoint.epoch + 1)[0]) == {"w0", "w1", "w3"}
    sm = w.release(20)
    scp = w.publish(7)
    without_w3 = scp.with_cosigs([c for c in scp.cosigs if c.witness != "w3"])
    assert w.adopt(dev_b, without_w3)[1] == "fewer than k=3 valid, fresh witness cosignatures"
    assert dev_b.install(w.package(dev_b, sm, scp), now=8) == (True, "installed")


def test_lagging_device_cannot_be_split_from_an_up_to_date_one():
    """Two changes that each pass the old pairwise condition, 3 of {w0..w3} -> 4 of +w4 -> 4 of +w5
    (f = 1), compose to a pair without quorum intersection. With policy-bound cosignatures, one
    Byzantine witness can no longer make a device that missed both changes and an up-to-date device
    adopt different checkpoints of the same epoch."""
    w = World(n=4, k=3, f=1)
    lag, cur = w.device(), w.device()
    sm = w.release(1)
    w.publish(0)
    for d in (lag, cur):
        assert d.install(w.package(d, sm), now=1) == (True, "installed")
    for name, now in (("w4", 2), ("w5", 4)):
        new = w.witness(name)
        e0, ann = w.change(w.ws + [new], 4, now=now)
        assert w.join(new, e0) == "joined"
        w.ws.append(new)
        assert w.adopt(cur, ann, e0) == (True, "adopted; policy applied")
        w.release(now)
        w.publish(now + 1)
    t_lag, t_cur = lag.verifier.trusted.size, cur.verifier.trusted.size
    log_a, log_b = w.log, copy.deepcopy(w.log)
    log_a.append(w.vendor.sign(CLASS, 50, b"image A").entry())
    log_b.append(w.vendor.sign(CLASS, 50, b"image B").entry())
    scp_a, scp_b = log_a.checkpoint(), log_b.checkpoint()
    assert scp_a.checkpoint.epoch == scp_b.checkpoint.epoch and scp_a.checkpoint.root != scp_b.checkpoint.root
    W = {x.name: x for x in w.ws}
    byz = copy.deepcopy(W["w2"])  # the Byzantine witness cosigns both branches

    def cosign(log, ws, scp):
        for x in ws:
            old = x.last.checkpoint.size
            cs, why = x.cosign(scp, log.consistency_proof(old, scp.checkpoint.size), 6,
                               log.revocation_delta(old, scp.checkpoint.size), log.rotation_delta(old, scp.checkpoint.size),
                               policies=log.policy_delta(old, scp.checkpoint.size))
            assert why == "ok"
            log.add_cosignature(scp.checkpoint.epoch, cs)
        return log.latest

    a = cosign(log_a, [W["w0"], W["w1"], W["w2"]], scp_a)
    b = cosign(log_b, [byz, W["w3"], W["w4"], W["w5"]], scp_b)
    # the Byzantine witness signs branch A again, naming the policy the lagging device holds
    a = a.with_cosigs(a.cosigs + [W["w2"]._issue(a.checkpoint, 6)])
    assert cur.verifier.adopt(b, log_b.consistency_proof(t_cur, b.checkpoint.size)) == (True, "adopted")
    assert lag.verifier.adopt(a, log_a.consistency_proof(t_lag, a.checkpoint.size)) == (
        False, "fewer than k=3 valid, fresh witness cosignatures")


def test_policy_change_and_operator_key_rotation_in_one_checkpoint():
    w, dev = started()  # dev goes offline here
    new_key = LMS.keygen(b"pq-operator")
    e0 = w.log.rotate_key(LMS, new_key, log_indexed=True, logged=True)
    w3 = w.witness("w3")
    w.log.log_policy(w.entry(w.ws + [w3], 3))
    assert w.log.policy_ops[-1][1] == e0  # both announced by checkpoint e0 - 1
    ann = w.publish(1)
    assert w.join(w3, e0) == "joined"
    assert w3._log_key(e0)[2] == new_key.pk  # the added witness learned the rotation from the same checkpoint
    w.ws.append(w3)
    sm = w.release(2)
    nxt = w.publish(2)
    assert nxt.checkpoint.epoch == e0 and lms_sig_index(nxt.log_sig) == 0 and len(nxt.cosigs) == 4
    # the offline device cannot adopt it: the cosignatures name the new policy (and the log
    # signature is under the new key)
    assert w.adopt(copy.deepcopy(dev), nxt) == (False, "fewer than k=2 valid, fresh witness cosignatures")
    assert w.adopt(dev, ann, e0) == (True, "adopted; policy applied")
    rot = w.log.rotation_package(e0)
    assert dev.verifier.apply_rotation(rot.entry, rot.index, list(rot.inclusion)) == (True, "rotation applied")
    assert dev.install(w.package(dev, sm, nxt.with_cosigs(nxt.cosigs[1:])), now=3) == (True, "installed")
    assert dev.verifier.trusted == nxt.checkpoint


def test_stateful_witness_added_later_signs_at_an_offset_index():
    """A stateful (LMS) witness added by a policy entry for epoch e0 signs epoch e at one-time
    index e - e0 (e0_w), so a key added late is not exhausted by the epochs before it joined;
    devices learn e0_w from the entry and count a cosignature only at that index."""
    w, dev = started()  # k = 2 of {w0, w1, w2}, ML-DSA-44 witnesses
    for _ in range(3):  # a few epochs pass before the change
        w.release(len(w.log.entries) + 10)
        w.publish(1)
        assert w.adopt(dev, w.log.latest)[0]
    lw = Witness("lms", LMS, LMS.keygen(b"lms-witness"), ED, w.op.pk, ORIGIN, vendor=(ML, w.vendor.key.pk))
    e0, ann = w.change(w.ws + [lw], 3, now=2)
    assert e0 > 1 and w.join(lw, e0) == "joined" and lw.key_epoch0 == e0
    w.ws.append(lw)
    assert w.adopt(dev, ann, e0) == (True, "adopted; policy applied")
    assert dev.verifier.policy.witness_e0[("lms", lw.key.pk)] == e0
    sm = w.release(50)
    scp = w.publish(3)
    assert scp.checkpoint.epoch == e0
    mine = next(c for c in scp.cosigs if c.witness == "lms")
    assert lms_sig_index(mine.sig) == 0  # e - e0_w, not the absolute epoch
    # the LMS cosignature is needed for k = 3 together with two others, and it counts
    three = scp.with_cosigs([c for c in scp.cosigs if c.witness in ("w0", "w1", "lms")])
    probe = copy.deepcopy(dev)
    assert w.adopt(probe, three) == (True, "adopted")
    # the same witness signing at the absolute epoch as index is not counted
    from lbi.log.checkpoint import Cosignature, cosig_message
    tag = (dev.verifier.policy.policy_tag(scp.checkpoint.epoch), None)
    absolute = Cosignature("lms", mine.time, LMS.sign(lw.key.sk, cosig_message(scp.checkpoint, mine.time, tag),
                                                      index=scp.checkpoint.epoch))
    bad = scp.with_cosigs([c for c in scp.cosigs if c.witness in ("w0", "w1")] + [absolute])
    assert w.adopt(copy.deepcopy(dev), bad) == (False, "fewer than k=3 valid, fresh witness cosignatures")
    assert dev.install(w.package(dev, sm, three), now=4) == (True, "installed")
