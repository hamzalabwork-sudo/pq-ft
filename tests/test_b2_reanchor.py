"""B2 re-anchoring: a PQ validator-set change that light clients adopt as a checkpoint, and
B2's executed A9 (legacy-history forgery after Q-day)."""
import copy
import dataclasses

import pytest

from experiments import attacks
from lbi.app.firmware import Vendor
from lbi.baseline.minichain import (LightClientDevice, PoAChain, encode_valset, update_for,
                                    valset_digest)
from lbi.pq.schemes import get_scheme

ED, ML = get_scheme("ed25519"), get_scheme("ml-dsa-44")
N, W = 5, 3  # validators, sealing window / confirmation run


@pytest.fixture(scope="module")
def world():
    """Classical chain, hand-over at height 3 to an ML-DSA-44 set, which seals from 3 + W = 6."""
    ed = [ED.keygen(b"v%d" % i) for i in range(N)]
    pq = [ML.keygen(b"pq%d" % i) for i in range(N)]
    vendor = Vendor(ED, ED.keygen(b"vendor"))
    chain = PoAChain(ED, ed)
    s1 = vendor.sign("c", 1, b"fw1")
    chain.submit(s1)
    for i in range(3):
        chain.seal(i, i + 1)
    dev = LightClientDevice(ED, [k.pk for k in ed], ED, vendor.key.pk, "c")
    assert dev.install(update_for(chain, dev, s1)) == (True, "installed")
    h = len(chain.blocks)
    chain.seal(h % N, 10, announce=(ML, pq))
    for i in range(1, W):
        chain.seal((h + i) % N, 10 + i)
    return dict(ed=ed, pq=pq, vendor=vendor, chain=chain, dev=dev, h=h)


def sync_all(dev, chain):
    return dev.sync([b.header for b in chain.blocks[len(dev.headers):]])


def honest_pq_blocks(chain, n, t0=100):
    c = chain.fork()
    for i in range(n):
        c.seal(len(c.blocks) % N, t0 + i)
    return c


def free_signer(c):
    """A signer allowed by the sealing rule whether or not the hand-over restarted it."""
    recent = {b.header.header.signer for b in c.blocks[-(W - 1):]}
    return next(j for j in range(N) if j not in recent)


def forged_classical_blocks(chain, ed, n, include=(), t0=100):
    c = chain.fork()
    for i in range(n):
        v = free_signer(c)
        c.seal(v, t0 + i, include=list(include) if i == 0 else [], keys=ed, scheme=ED)
    return c


def test_ordinary_headers_unchanged_and_handover_commits_to_set(world):
    chain, h, pq = world["chain"], world["h"], world["pq"]
    plain, hand = chain.blocks[h - 1].header, chain.blocks[h].header
    assert plain.header.next_validators == b""
    assert plain.header.body().endswith(plain.header.revocation_root)
    assert hand.header.next_validators == valset_digest(ML, [k.pk for k in pq])
    assert hand.wire_size() - len(hand.header.body()) == ED.sig_size  # sealed by the classical set
    assert len(hand.header.body()) == len(dataclasses.replace(hand.header, next_validators=b"").body()) + 32
    assert encode_valset(ML, [k.pk for k in pq]) in chain.blocks[h].txs
    assert len(encode_valset(ML, [k.pk for k in pq])) == len(b"lbi-poa-valset/v1\nml-dsa-44\n5\n") + N * ML.pk_size


def test_chain_switches_set_after_confirmation(world):
    chain, h = world["chain"], world["h"]
    assert chain.set_at(h + W - 1)[1] is ED and chain.set_at(h + W)[1] is ML
    assert chain.scheme is ML and chain.recent_signers() == []  # sealing rule restarts with the new set
    c = honest_pq_blocks(chain, 2)
    assert all(len(b.header.sig) == ML.sig_size for b in c.blocks[h + W:])
    with pytest.raises(ValueError):  # one validator-set change at a time
        chain.fork(at=h).seal((h + 1) % N, 99, announce=(ML, world["pq"]))
    # a fork below the hand-over block does not know the new set
    assert len(chain.fork(at=h - 1).sets) == 1 and len(chain.fork(at=h).sets) == 2


def test_adoption_is_authenticated_by_the_old_set(world):
    chain, h, pq, ed = world["chain"], world["h"], world["pq"], world["ed"]
    dev = copy.deepcopy(world["dev"])
    pks = [k.pk for k in pq]
    other = [ML.keygen(b"attacker%d" % i).pk for i in range(N)]
    early = copy.deepcopy(dev)
    assert early.sync([b.header for b in chain.blocks[len(early.headers):h + 1]])[0]
    assert early.adopt_handover(h, ML, pks) == (False, f"hand-over block has fewer than {W - 1} confirmations")
    assert sync_all(dev, chain)[0]
    assert dev.adopt_handover(h, ML, other) == (False, "validator set does not match the hand-over header")
    assert dev.adopt_handover(h - 1, ML, pks)[0] is False  # not a hand-over block
    # a device that already synced classical blocks past the take-over height cannot adopt
    stale = copy.deepcopy(dev)
    assert sync_all(stale, forged_classical_blocks(chain, ed, 2))[0]
    ok, why = stale.adopt_handover(h, ML, pks)
    assert not ok and "bad validator signature" in why and stale.sets == []
    assert dev.adopt_handover(h, ML, pks) == (True, "re-anchored")
    assert dev.checkpoint == (h, chain.blocks[h].header.hash)


def test_reanchored_device_follows_pq_chain_and_rejects_classical_seals(world):
    chain, h, pq, ed, vendor = world["chain"], world["h"], world["pq"], world["ed"], world["vendor"]
    dev, legacy = copy.deepcopy(world["dev"]), copy.deepcopy(world["dev"])
    assert sync_all(dev, chain)[0] and sync_all(legacy, chain)[0]
    ablation = copy.deepcopy(dev)
    ablation.accept_legacy_seals = True
    for d in (dev, ablation):
        assert d.adopt_handover(h, ML, [k.pk for k in pq])[0]
    # honest PQ-sealed blocks: the re-anchored devices follow, the legacy device cannot
    honest = honest_pq_blocks(chain, 3)
    assert sync_all(copy.deepcopy(dev), honest) == (True, "synced")
    assert sync_all(copy.deepcopy(legacy), honest) == (False, "bad validator signature")
    # Q-day: an Ed25519-sealed extension carrying a classically signed image
    evil = vendor.sign("c", 99, b"MALICIOUS")
    forged = forged_classical_blocks(chain, ed, W, include=[evil.entry()])
    ok, why = copy.deepcopy(dev).install(update_for(forged, dev, evil))
    assert not ok and why == f"headers rejected: bad validator signature (only the ml-dsa-44 set seals from height {h + W})"
    assert copy.deepcopy(legacy).install(update_for(forged, legacy, evil)) == (True, "installed")
    assert copy.deepcopy(ablation).install(update_for(forged, ablation, evil)) == (True, "installed")


def test_checkpoint_pins_history_for_a_bootstrapping_device(world):
    """A device that kept only its re-anchoring checkpoint and validator sets (no headers)
    rejects any history without the hand-over block, but accepts the honest one."""
    chain, h, pq, ed, vendor = world["chain"], world["h"], world["pq"], world["ed"], world["vendor"]
    dev = copy.deepcopy(world["dev"])
    assert sync_all(dev, chain)[0] and dev.adopt_handover(h, ML, [k.pk for k in pq])[0]
    fresh = copy.deepcopy(dev)
    fresh.headers = []
    rewrite = chain.fork(at=h - 1)
    for i in range(W):  # replaces the hand-over block; stays below the take-over height
        rewrite.seal(free_signer(rewrite), 20 + i, keys=ed, scheme=ED)
    assert sync_all(copy.deepcopy(fresh), rewrite) == (False, "chain does not contain the re-anchoring checkpoint")
    assert sync_all(copy.deepcopy(fresh), honest_pq_blocks(chain, 2)) == (True, "synced")


def test_b2_A9_executed():
    cell, r = attacks.b2_A9()
    assert (cell.outcome, cell.basis, cell.observed) == ("P", "executed", True)
    assert r["accepted"] == {"re-anchored": [], "re-anchored at the hand-over": [],
                             "not re-anchored": ["post", "pre"], "ablation": ["ext"]}
    assert r[("ablation", "ext")]["v3"] == (True, "installed")  # the revoked, PQ-signed v3
    assert r["vendor_kept"] == (True, (True, "installed"))
    assert r["vendor_migrated"] == (False, "bad vendor signature")
    # bytes a device downloads for the re-anchoring: hand-over header + the announced set
    assert r["valset_bytes"] == len(b"lbi-poa-valset/v1\nml-dsa-44\n5\n") + 5 * ML.pk_size
    assert r["handover_header_bytes"] < 300 and r["pq_header_bytes"] > ML.sig_size
