"""Revocation (paper, Revocation): keyed by the image digest, and complete W6, in which witnesses that
read the new entries refuse a checkpoint that leaves a logged revocation out of its revocation root."""
import copy

from lbi.app.firmware import FirmwareDevice, UpdatePackage, Vendor
from lbi.log.tlog import TransparencyLog
from lbi.log.verifier import DeviceVerifier, TrustPolicy
from lbi.log.witness import Witness
from lbi.merkle.sparse import REVOKED, SparseMerkleTree
from lbi.pq.schemes import get_scheme

ED, ML = get_scheme("ed25519"), get_scheme("ml-dsa-44")
ORIGIN, CLASS = "example.org/firmware-log", "sensor"


def world(complete=True, n=3, k=2):
    log = TransparencyLog(ORIGIN, ED, ED.keygen(b"op"))
    log.revocations = SparseMerkleTree()
    ws = [Witness(f"w{i}", ML, ML.keygen(b"w%d" % i), ED, log.key.pk, ORIGIN, complete_w6=complete)
          for i in range(n)]
    pol = TrustPolicy(ORIGIN, ED, log.key.pk, {w.name: (w.scheme, w.key.pk) for w in ws}, k)
    return log, ws, pol


def cosign(log, ws, scp, now=1, audit=True):
    out = []
    for w in ws:
        old, new = (w.last.checkpoint.size if w.last else 0), scp.checkpoint.size
        cs, why = w.cosign(scp, log.consistency_proof(old, new), now, log.revocation_delta(old, new),
                           audit=log.entry_audit(old, new) if audit else None)
        out.append(why)
        if cs is not None:
            log.add_cosignature(scp.checkpoint.epoch, cs)
    return out


def test_complete_w6_refuses_a_logged_but_uninserted_revocation():
    log, ws, _ = world()
    log.append(b"fw 1")
    assert cosign(log, ws, log.checkpoint()) == ["ok"] * 3
    # honest: the revocation entry and its insertion travel together
    log.revoke(b"image-a")
    assert cosign(log, ws, log.checkpoint(), 2) == ["ok"] * 3
    # malicious: log a revocation entry but leave the key out of the root (drop the insertion)
    bad = copy.deepcopy(log)
    bad.revoke(b"image-b")
    key = bad.revocation_ops[-1].key
    bad.revocations = copy.deepcopy(log.revocations)  # root without image-b
    bad.revocation_ops = bad.revocation_ops[:-1]
    assert bad.revocations.get(key) is None
    scp = bad.checkpoint()
    assert cosign(bad, ws, scp, 3) == ["revocation logged but not inserted (or inserted twice)"] * 3
    assert all(w.evidence and w.evidence[-1].kind == "revocation" for w in ws)
    # witnesses without complete W6 cannot tell: they cosign it (detected later by a monitor)
    log2, ws2, _ = world(complete=False)
    log2.append(b"fw 1")
    cosign(log2, ws2, log2.checkpoint(), audit=False)
    bad2 = copy.deepcopy(log2)
    bad2.revoke(b"image-b")
    bad2.revocations, bad2.revocation_ops = copy.deepcopy(log2.revocations), []
    assert cosign(bad2, ws2, bad2.checkpoint(), 2, audit=False) == ["ok"] * 3


def test_complete_w6_checks_the_entries_and_reuses_its_compact_range():
    log, ws, _ = world()
    for i in range(5):
        log.append(b"fw %d" % i)
    assert cosign(log, ws, log.checkpoint()) == ["ok"] * 3
    assert all(w.frontier is not None for w in ws)
    log.append(b"fw 5")
    log.append(b"fw 6")
    scp = log.checkpoint()
    w = ws[0]
    good = log.entry_audit(5, 7)
    # wrong entries, a missing entry, a forged compact range: refused
    forged = type(good)(good.compact, (b"fw 5", b"evil"))
    assert w.cosign(scp, log.consistency_proof(5, 7), 2, [], audit=forged)[1] == \
        "entries do not extend the last cosigned tree to this checkpoint"
    short = type(good)(good.compact, good.entries[:1])
    assert w.cosign(scp, log.consistency_proof(5, 7), 2, [], audit=short)[1] == \
        "entries do not extend the last cosigned tree to this checkpoint"
    assert w.cosign(scp, log.consistency_proof(5, 7), 2, [], audit=None)[1] == \
        "complete W6 needs the entries since the last cosigned checkpoint"
    # the stored compact range is used, so a bogus one from the operator does not matter
    bogus = type(good)((b"\x00" * 32,), good.entries)
    assert w.cosign(scp, log.consistency_proof(5, 7), 2, [], audit=bogus)[1] == "ok"
    # a fresh witness (no stored range) checks the operator's compact range against its last root
    fresh = Witness("w9", ML, ML.keygen(b"w9"), ED, log.key.pk, ORIGIN, complete_w6=True)
    fresh.last = log.checkpoints[0]
    assert fresh.cosign(scp, log.consistency_proof(5, 7), 2, [], audit=bogus)[1] == "compact range does not match the last cosigned tree"
    assert fresh.cosign(scp, log.consistency_proof(5, 7), 2, [], audit=good)[1] == "ok"


def test_revocation_names_the_image_so_resigning_it_does_not_help():
    log, ws, pol = world()
    vendor = Vendor(ML, ML.keygen(b"vendor"))
    dev = FirmwareDevice(DeviceVerifier(copy.deepcopy(pol)), ML, vendor.key.pk, CLASS)
    v1 = vendor.sign(CLASS, 1, b"vulnerable image")
    log.append(v1.entry())
    log.revoke(v1.revocation_id())
    # the vendor key is stolen: the same image is re-signed with a higher sequence number
    again = vendor.sign(CLASS, 7, b"vulnerable image")
    log.append(again.entry())
    scp = log.checkpoint()
    assert cosign(log, ws, scp) == ["ok"] * 3
    idx = log.entries.index(again.entry())
    pkg = UpdatePackage(again, idx, log.inclusion_proof(idx, scp.checkpoint.size),
                        log.revocation_proof(again.revocation_id()), scp, [])
    assert dev.install(pkg, now=2) == (False, "revoked (or no valid non-revocation proof)")
    assert log.revocations.get(log.revocation_ops[-1].key) == REVOKED
