"""Baselines (B2 PoA chain), the firmware install policy, and the executed attack matrix."""
import shutil
from pathlib import Path

import pytest

from experiments import attacks
from lbi.app.firmware import Vendor
from lbi.baseline.minichain import LightClientDevice, PoAChain, update_for
from lbi.pq.schemes import get_scheme

ED = get_scheme("ed25519")


def make_chain(n=5):
    keys = [ED.keygen(b"v%d" % i) for i in range(n)]
    vendor = Vendor(ED, ED.keygen(b"vendor"))
    chain = PoAChain(ED, keys)
    dev = LightClientDevice(ED, [k.pk for k in keys], ED, vendor.key.pk, "c")
    return chain, keys, vendor, dev


def test_sealing_rule():
    chain, *_ = make_chain(5)
    chain.seal(0, 1)
    chain.seal(1, 2)
    with pytest.raises(ValueError):
        chain.seal(0, 3)  # within floor(5/2)+1 = 3 consecutive blocks
    chain.seal(2, 3)
    chain.seal(0, 4)


def test_light_client_needs_confirmations():
    chain, _, vendor, dev = make_chain(5)
    sm = vendor.sign("c", 1, b"img")
    chain.submit(sm)
    chain.seal(0, 1)
    chain.seal(1, 2)
    ok, why = dev.install(update_for(chain, dev, sm))
    assert not ok and "confirmations" in why
    chain.seal(2, 3)
    assert dev.install(update_for(chain, dev, sm)) == (True, "installed")


def test_light_client_rejects_bad_headers():
    chain, keys, vendor, dev = make_chain(5)
    sm = vendor.sign("c", 1, b"img")
    chain.submit(sm)
    for i in range(3):
        chain.seal(i, i + 1)
    upd = update_for(chain, dev, sm)
    tampered = upd.headers[1].__class__(upd.headers[1].header, bytes(64))
    upd.headers[1] = tampered
    ok, why = dev.install(upd)
    assert not ok and "signature" in why


EXPECTED = {  # pqft, pqft-cl, b1, b2, b2-pq
    "A1": ["P (D)", "P (D)", "X", "P", "P"], "A2": ["P", "P", "P", "P", "P"], "A3": ["P", "P", "P", "P", "P"],
    "A4": ["D", "D", "X", "D", "D"], "A5": ["P", "P", "--", "P", "P"], "A6": ["P", "X", "X", "X", "P"],
    "A7": ["D", "D", "X", "D", "D"], "A8": ["D, P", "--", "X", "--", "--"], "A9": ["P", "X", "X", "P", "--"],
    "A10": ["D", "D", "X", "P", "P"], "A11": ["P (D)", "P (D)", "X", "P", "P"],
    "A12": ["D", "D", "--", "P", "P"],
}


def test_attack_matrix_matches_expected_outcomes():
    cells = attacks.run_all()
    for a, outcomes in EXPECTED.items():
        ds = ("pqft", "pqft-cl", "b1", "b2", "b2-pq")
        got = [cells[(a, d)].outcome for d in ds]
        assert got == outcomes, (a, got, [cells[(a, d)].note for d in ds])


def test_A4_chain_stolen_validator_key_is_public():
    """B2 analogue of A4: a stolen in-turn validator key gets the malicious manifest installed,
    but only on the canonical chain under a header that key signed; kept private, it lacks
    confirmations."""
    c = attacks.b2_A4(attacks.ED)
    assert c.outcome == "D" and c.basis == "executed"
    assert "device installed; manifest on the canonical chain in a header signed by validator" in c.note
    assert "shown only to the victim: rejected, fewer than 2 confirmations" in c.note
    assert "coerced vendor key alone (mempool): device installed, on chain: True" in c.note


def test_A9_vendor_key_cutover():
    """Forged classical-vendor manifest is logged and cosigned by the honest PQ log; only the
    vendor-key migration on the device stops it."""
    _, r = attacks.log_A9_vendor()
    assert r["logged"] and r["cosigs"] == attacks.N_W
    assert r["migrated"] == (False, "bad vendor signature")
    assert r["not_migrated"] == (True, "installed")


def test_A5_multi_epoch_equivocation_with_real_witnesses():
    note = attacks.log_A5_multi("pqft-cl")
    for case, ev in (("same-epoch", "equivocation"), ("different-epoch", "fork")):
        assert f"{case}, f=2: both devices installed conflicting branches in 0/8 splits; " \
               f"cross-delivery evidence ['{ev}']" in note
        assert f"{case}, f=3: both devices installed conflicting branches in 2/4 splits" in note


@pytest.mark.eth
@pytest.mark.skipif(not (shutil.which("anvil") or (Path.home() / ".foundry" / "bin").exists()),
                    reason="Foundry not installed")
def test_eth_gas_runs():
    from experiments import eth_gas
    eth_gas.main()


def test_light_client_recovers_from_an_unconfirmed_private_block():
    """Fork choice: a device shown a private, unconfirmed block by one validator still follows
    the longer honest chain and installs the next honest release (no lock-out)."""
    from experiments.attacks import chain_setup, private_fork, CLASS, N_V
    from lbi.baseline.minichain import update_for
    from lbi.pq.schemes import get_scheme
    w, dev, _ = chain_setup(get_scheme("ed25519"))
    evil = w.vendor.sign(CLASS, 2, b"MALICIOUS")
    v = len(w.chain.blocks) % N_V
    keys = [w.keys[v] if i == v else None for i in range(N_V)]
    ok, why = private_fork(w, dev, evil, byz=[v], keys=keys)
    assert not ok and "confirmations" in why
    good = w.vendor.sign(CLASS, 2, b"honest patch")
    w.chain.submit(good)
    w.seal_round(N_V)
    assert dev.install(update_for(w.chain, dev, good), now=w.t) == (True, "installed")
