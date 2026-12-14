"""SSZ size arithmetic of the B3 light-client model (experiments/b3_light_client.py).

Expected values are computed by hand from the consensus-specs containers (Altair/Capella/Deneb/
Electra; Fulu adds no light-client change) and cross-checked against real mainnet objects fetched
on 2026-12-11 from the Beacon API of a public Lodestar node (Fulu fork digest 0x8c9f62fe):
  /eth/v1/beacon/light_client/updates (SSZ): three LightClientUpdates of 26,920, 26,920 and 26,906 B
      (extra_data of attested/finalized execution headers: 24/24, 24/24 and 24/10 B), first offset 25,216
  /eth/v1/beacon/light_client/finality_update: 2,076 B (extra_data 10/10), first offset 400
  /eth/v1/beacon/light_client/optimistic_update: 1,024 B (extra_data 24), first offset 172
"""

import pytest

from experiments import b3_light_client as b3


def test_fixed_containers():
    assert b3.beacon_block_header_bytes() == 8 + 8 + 3 * 32 == 112
    assert b3.sync_committee_bytes() == 512 * 48 + 48 == 24_624
    assert b3.sync_aggregate_bytes() == 512 // 8 + 96 == 160
    # 17 fields; extra_data is variable (4-B offset in the fixed part)
    assert len(b3.EXEC_HEADER_FIELDS) == 17
    assert b3.execution_payload_header_bytes(0) == 584
    assert b3.execution_payload_header_bytes(32) == 616
    with pytest.raises(AssertionError):
        b3.execution_payload_header_bytes(33)


def test_branch_lengths_from_gindices():
    # floorlog2 of the generalized indices in the Capella/Electra light-client specs
    assert b3.floorlog2(b3.EXECUTION_PAYLOAD_GINDEX) == 4  # 25
    assert b3.floorlog2(b3.NEXT_SYNC_COMMITTEE_GINDEX) == 6  # 87
    assert b3.floorlog2(b3.FINALIZED_ROOT_GINDEX) == 7  # 169
    assert b3.floorlog2(b3.CURRENT_SYNC_COMMITTEE_GINDEX) == 6  # 86
    assert [b3.floorlog2(g) for g in (105, 55, 54)] == [6, 5, 5]  # Altair values, for reference


def test_light_client_header():
    # beacon 112 + offset 4 + execution_branch 4*32 + execution header 584 + extra_data
    assert b3.light_client_header_bytes(0) == 112 + 4 + 128 + 584 == 828
    assert b3.light_client_header_bytes(24) == 852  # observed attested header
    assert b3.light_client_header_bytes(10) == 838  # observed finalized header ("BuilderNet")


def test_light_client_update():
    fixed = 4 + 24_624 + 6 * 32 + 4 + 7 * 32 + 160 + 8
    assert fixed == 25_216  # = the first SSZ offset in the observed updates
    assert b3.light_client_update_bytes(0, 0) == fixed + 2 * 828 == 26_872
    assert b3.light_client_update_bytes(24, 24) == 26_920  # observed
    assert b3.light_client_update_bytes(24, 10) == 26_906  # observed
    assert b3.light_client_update_bytes() == 26_936  # model default: extra_data 32 + 32


def test_finality_optimistic_bootstrap():
    assert 4 + 4 + 7 * 32 + 160 + 8 == 400  # observed first offset of a finality update
    assert b3.finality_update_bytes(0, 0) == 400 + 2 * 828 == 2_056
    assert b3.finality_update_bytes(10, 10) == 2_076  # observed
    assert 4 + 160 + 8 == 172  # observed first offset of an optimistic update
    assert b3.optimistic_update_bytes(0) == 1_000
    assert b3.optimistic_update_bytes(24) == 1_024  # observed
    assert b3.bootstrap_bytes(0) == 4 + 828 + 24_624 + 6 * 32 == 25_648


def test_period_and_catchup_counts():
    assert b3.PERIOD_S == 12 * 32 * 256 == 98_304  # 27.31 h
    assert b3.period_updates(3600) == (0, 1)
    assert b3.period_updates(24 * 3600) == (0, 1)
    assert b3.period_updates(7 * 24 * 3600) == (6, 7)
    assert b3.period_updates(30 * 24 * 3600) == (26, 27)  # 30 d / 27.31 h = 26.4


def test_ssz_hash_counts():
    assert b3.merkle_internal_nodes(1) == 0
    assert b3.merkle_internal_nodes(5) == 7
    assert b3.merkle_internal_nodes(17) == 31
    assert b3.merkle_internal_nodes(512) == 511
    assert b3.htr_sync_committee_hashes() == 512 + 511 + 1 + 1
    assert b3.NODE_BLOCKS == 2  # SHA-256 over 64 B = 2 compression blocks
    assert b3.htr_execution_header_hashes() == 31 + 7 + 1
    assert b3.lc_header_hashes() == 39 + 4 + 7
    # expand_message_xmd, 256 output bytes, 43-B DST: b_0 143 B (3 blocks) + 8 x 77 B (2 blocks)
    assert b3.DST_LEN == 43 and b3.H2F_SHA256_BLOCKS == 3 + 8 * 2
    assert b3.sha_blocks_finality_update() == (2 * 50 + 7 + 2) * 2 + 19 == 237
    assert b3.sha_blocks_committee_update() == 237 + (1025 + 6) * 2 == 2_299


def test_keccak_and_mpt_sample():
    assert b3.keccak_perms(135) == 1 and b3.keccak_perms(136) == 2 and b3.keccak_perms(532) == 4
    s = b3.mpt_sample_stats()
    assert s["account_bytes"] == b3.MPT_ACCOUNT_PROOF_BYTES
    assert s["storage_bytes"] == b3.MPT_STORAGE_PROOF_BYTES
    assert s["account_perms"] == b3.MPT_ACCOUNT_KECCAK_PERMS
    assert s["storage_perms"] == b3.MPT_STORAGE_KECCAK_PERMS


def test_b3_bytes_compose():
    mpt = {"account_bytes": 3847, "storage_bytes": 1473, "account_perms": 30, "storage_perms": 12}
    for n in (0, 1, 26, 27):
        c = b3.b3_costs(n, mpt=mpt)
        assert c["bytes_sync"] == n * (26_936 + 12) + 2_120
        assert c["bytes_total"] == c["bytes_sync"] + 3847 + 2 * 1473
        assert c["pairing_checks"] == n + 1
        assert c["cycles_lo"] < c["cycles_hi"]
    y = b3.b3_costs(1, mpt=mpt, y_supplied=True)
    assert y["bytes_sync"] - b3.b3_costs(1, mpt=mpt)["bytes_sync"] == 512 * 48
    assert y["cycles_lo"] < b3.b3_costs(1, mpt=mpt)["cycles_lo"]


def test_bls_constants_from_sources():
    # Scott, ePrint 2020/514, Table 4 (Nano 33 BLE, 64 MHz) and Table 5 (Teensy 3.2, 24 MHz)
    assert b3.pairing_cycles("nano33ble_64MHz") == pytest.approx((0.514 + 0.713) * 64e6)
    assert b3.pairing_check_cycles("teensy32_24MHz") == pytest.approx((2 * 1.109 + 1.567) * 24e6)
    assert b3.BLS_X.bit_length() == 64 and bin(b3.BLS_X).count("1") == 6
    assert b3.mul_by_x(b3.G2_ADD, b3.G2_DBL) == 63 * 16 + 5 * 43
