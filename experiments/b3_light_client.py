"""B3 device side: what a microcontroller pays to follow Ethereum with the sync-committee light client
(Altair light-client protocol, containers as of Electra/Fulu) and to check one FirmwareRegistry entry.

THIS IS A MODEL, NOT A MEASUREMENT ON HARDWARE. Byte counts are exact SSZ arithmetic from the
consensus specs (cross-checked against real mainnet updates, tests/test_b3_light_client.py) plus
eth_getProof sizes sampled on mainnet. CPU cycles combine published Cortex-M4 timings (MIRACL Core
BLS12-381 pairings, XKCP Keccak-f[1600]) with operation counts; every derived step is stated below.
Radio and CPU energy use the repository's models (lbi.iot.radio), as for PQ-FT and B2.

Usage:  python -m experiments.b3_light_client
Output: results/b3_light_client.csv (B3, PQ-FT and B2 rows), a summary table on stdout.

Rows (column `design`, `variant`, `scenario`):
  scenario "check"    one update check by a device that is in sync:
                      B3   one LightClientFinalityUpdate + account proof + 2 storage proofs
                           (releases[manifestHash], latestSeq[deviceClass]), 1 BLS verification
                      PQ-FT one adoption + inclusion + non-revocation (results/device_energy.csv)
                      B2   no single-check figure (depends on the blocks since the last sync);
                           see the 1 h catch-up row
  scenario "per_period_upkeep"  B3 only: one LightClientUpdate (+ its BLS verification and the
                      decompression of the new committee), which a device that stays in sync pays every
                      27.3 h whether or not it checks an update
  scenario "catchup"  after `offline_hours` offline. B3 needs one LightClientUpdate per sync-committee
                      period boundary crossed: floor(T/P) or ceil(T/P) of them depending on the phase
                      (variants n=min / n=max), then the "check". PQ-FT: one adoption with the
                      worst-case consistency proof (as results/catchup.csv) + inclusion + non-revocation.
                      B2: every PoA header since the last sync (results/catchup.csv); BFT skipping
                      light client: newest header + commit.
  bytes_sync   light-client / log sync only (what results/catchup.csv counts)
  bytes_total  bytes_sync + entry-specific proofs (B3: MPT proofs; PQ-FT: inclusion + non-revocation;
               B2: not counted, as in results/catchup.csv)
  cycles_lo/hi Cortex-M4 cycles; the B3 range comes from two published boards (see BLS below)
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from lbi.iot.radio import NRF52840, STM32F407, all_radios
from lbi.pq.costs import COSTS, SHA256_BLOCK_CYCLES_M4, sha256_blocks

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# =============================================================================================
# 1. Bytes: SSZ sizes (consensus-specs, master, read 2026-12-11)
#    https://github.com/ethereum/consensus-specs/blob/master/specs/altair/light-client/sync-protocol.md
#    https://github.com/ethereum/consensus-specs/blob/master/specs/capella/light-client/sync-protocol.md
#    https://github.com/ethereum/consensus-specs/blob/master/specs/electra/light-client/sync-protocol.md
#    Mainnet runs Fulu (FULU_FORK_EPOCH 411392, Dec 3 2025; GLOAS_FORK_EPOCH unset) per
#    https://github.com/ethereum/consensus-specs/blob/master/configs/mainnet.yaml ; Fulu has no
#    light-client changes, so the Electra containers apply. (Gloas, not scheduled, would replace the
#    ExecutionPayloadHeader in LightClientHeader by a block hash and lengthen the branches.)
# =============================================================================================
OFFSET = 4  # SSZ offset of a variable-size field inside a container
SLOT = VALIDATOR_INDEX = UINT64 = 8
ROOT_BYTES = 32  # Root / Bytes32 / Hash32
BLS_PUBKEY = 48  # phase0 beacon-chain.md: BLSPubkey = Bytes48 (compressed G1)
BLS_SIGNATURE = 96  # phase0 beacon-chain.md: BLSSignature = Bytes96 (compressed G2)
SYNC_COMMITTEE_SIZE = 512  # presets/mainnet/altair.yaml
MAX_EXTRA_DATA_BYTES = 32  # presets/mainnet/bellatrix.yaml
EXECUTION_ADDRESS = 20  # bellatrix: ExecutionAddress = Bytes20
LOGS_BLOOM = 256  # bellatrix: ByteVector[BYTES_PER_LOGS_BLOOM = 256]
UINT256 = 32
# Generalized indices: capella EXECUTION_PAYLOAD_GINDEX = 25; electra NEXT_SYNC_COMMITTEE_GINDEX_ELECTRA
# = 87, FINALIZED_ROOT_GINDEX_ELECTRA = 169, CURRENT_SYNC_COMMITTEE_GINDEX_ELECTRA = 86. Branch length
# = floorlog2(gindex) (sync-protocol.md, Types).
EXECUTION_PAYLOAD_GINDEX = 25
NEXT_SYNC_COMMITTEE_GINDEX = 87
FINALIZED_ROOT_GINDEX = 169
CURRENT_SYNC_COMMITTEE_GINDEX = 86
# Beacon API getLightClientUpdatesByRange, SSZ response: per update an 8-B length and a 4-B ForkDigest
# https://github.com/ethereum/beacon-APIs/blob/master/apis/beacon/light_client/updates.yaml
REST_CHUNK_OVERHEAD = 8 + 4
# Timing: SLOT_DURATION_MS 12000 (configs/mainnet.yaml), SLOTS_PER_EPOCH 32 (presets phase0),
# EPOCHS_PER_SYNC_COMMITTEE_PERIOD 256 (presets altair) -> 98,304 s = 27.31 h per period.
SECONDS_PER_SLOT, SLOTS_PER_EPOCH, EPOCHS_PER_SYNC_COMMITTEE_PERIOD = 12, 32, 256
PERIOD_S = SECONDS_PER_SLOT * SLOTS_PER_EPOCH * EPOCHS_PER_SYNC_COMMITTEE_PERIOD


def floorlog2(x: int) -> int:
    return x.bit_length() - 1


def branch_bytes(gindex: int) -> int:
    return floorlog2(gindex) * ROOT_BYTES


def beacon_block_header_bytes() -> int:
    """phase0 BeaconBlockHeader: slot, proposer_index, parent_root, state_root, body_root."""
    return SLOT + VALIDATOR_INDEX + 3 * ROOT_BYTES  # 112


EXEC_HEADER_FIELDS = [  # deneb ExecutionPayloadHeader (unchanged in Electra/Fulu): (name, fixed bytes)
    ("parent_hash", 32), ("fee_recipient", EXECUTION_ADDRESS), ("state_root", 32), ("receipts_root", 32),
    ("logs_bloom", LOGS_BLOOM), ("prev_randao", 32), ("block_number", 8), ("gas_limit", 8),
    ("gas_used", 8), ("timestamp", 8), ("extra_data", OFFSET), ("base_fee_per_gas", UINT256),
    ("block_hash", 32), ("transactions_root", 32), ("withdrawals_root", 32), ("blob_gas_used", 8),
    ("excess_blob_gas", 8)]


def execution_payload_header_bytes(extra_data: int = MAX_EXTRA_DATA_BYTES) -> int:
    """584 fixed bytes + extra_data (0..32)."""
    assert 0 <= extra_data <= MAX_EXTRA_DATA_BYTES
    return sum(b for _, b in EXEC_HEADER_FIELDS) + extra_data


def light_client_header_bytes(extra_data: int = MAX_EXTRA_DATA_BYTES) -> int:
    """capella LightClientHeader: beacon, execution (variable: offset), execution_branch."""
    return (beacon_block_header_bytes() + OFFSET + branch_bytes(EXECUTION_PAYLOAD_GINDEX)
            + execution_payload_header_bytes(extra_data))  # 828 + extra_data


def sync_committee_bytes() -> int:
    """altair SyncCommittee: 512 pubkeys + aggregate_pubkey."""
    return SYNC_COMMITTEE_SIZE * BLS_PUBKEY + BLS_PUBKEY  # 24,624


def sync_aggregate_bytes() -> int:
    """altair SyncAggregate: Bitvector[512] + BLSSignature."""
    return SYNC_COMMITTEE_SIZE // 8 + BLS_SIGNATURE  # 160


def light_client_update_bytes(extra_att: int = MAX_EXTRA_DATA_BYTES, extra_fin: int = MAX_EXTRA_DATA_BYTES) -> int:
    """LightClientUpdate: attested_header, next_sync_committee, next_sync_committee_branch,
    finalized_header, finality_branch, sync_aggregate, signature_slot."""
    return (OFFSET + light_client_header_bytes(extra_att) + sync_committee_bytes()
            + branch_bytes(NEXT_SYNC_COMMITTEE_GINDEX) + OFFSET + light_client_header_bytes(extra_fin)
            + branch_bytes(FINALIZED_ROOT_GINDEX) + sync_aggregate_bytes() + SLOT)  # 26,872 + extras


def finality_update_bytes(extra_att: int = MAX_EXTRA_DATA_BYTES, extra_fin: int = MAX_EXTRA_DATA_BYTES) -> int:
    """LightClientFinalityUpdate: attested_header, finalized_header, finality_branch, sync_aggregate,
    signature_slot."""
    return (OFFSET + light_client_header_bytes(extra_att) + OFFSET + light_client_header_bytes(extra_fin)
            + branch_bytes(FINALIZED_ROOT_GINDEX) + sync_aggregate_bytes() + SLOT)  # 2,056 + extras


def optimistic_update_bytes(extra_att: int = MAX_EXTRA_DATA_BYTES) -> int:
    """LightClientOptimisticUpdate (one slot): attested_header, sync_aggregate, signature_slot."""
    return OFFSET + light_client_header_bytes(extra_att) + sync_aggregate_bytes() + SLOT  # 1,000 + extra


def bootstrap_bytes(extra: int = MAX_EXTRA_DATA_BYTES) -> int:
    """LightClientBootstrap: header, current_sync_committee, current_sync_committee_branch."""
    return OFFSET + light_client_header_bytes(extra) + sync_committee_bytes() + branch_bytes(CURRENT_SYNC_COMMITTEE_GINDEX)


def period_updates(offline_s: float) -> tuple[int, int]:
    """(min, max) LightClientUpdates for an offline gap: one per period boundary crossed, which is
    floor(T/P) or ceil(T/P) depending on where in the period the device went offline. The device
    then knows the committees up to the current period's next one (steady state restored)."""
    return math.floor(offline_s / PERIOD_S), math.ceil(offline_s / PERIOD_S)


# --- Execution-layer proof of the registry slots (MPT, eth_getProof) ---------------------------
# Sampled on mainnet, results/b3_mpt_sample.json (40 accounts, 36 non-empty storage proofs of 18
# contracts, public RPC https://ethereum-rpc.publicnode.com, 2026-12-11, head block 26,605,953).
# Account proof: 8-11 nodes, 3,674-4,005 B, median 3,847 B (9 nodes). Storage proof: 1-8 nodes,
# 36-3,328 B, median 1,473 B (4 nodes); its depth depends on the contract's number of slots.
# B3 needs 2 slots (FirmwareRegistry.isInstallable reads releases[manifestHash] and
# latestSeq[deviceClass]); nodes shared by the two storage proofs are not deduplicated.
MPT_SAMPLE = RESULTS / "b3_mpt_sample.json"
MPT_ACCOUNT_PROOF_BYTES = 3847  # median of the sample (refreshed from the JSON when present)
MPT_STORAGE_PROOF_BYTES = 1473
MPT_ACCOUNT_KECCAK_PERMS = 30  # sum over nodes of floor(len/136)+1, median
MPT_STORAGE_KECCAK_PERMS = 12
REGISTRY_SLOTS = 2
# key hashing: keccak(address) once; per slot keccak(key || slot) for the mapping slot and
# keccak(slot) for the secure-trie path: one permutation each (inputs < 136 B)
MPT_KEY_PERMS = 1 + 2 * REGISTRY_SLOTS
KECCAK_RATE = 136  # Keccak-256 rate in bytes (FIPS 202)


def keccak_perms(nbytes: int) -> int:
    """Keccak-f[1600] permutations to absorb nbytes with Keccak-256 (pad10*1 adds >= 1 byte)."""
    return nbytes // KECCAK_RATE + 1


def mpt_sample_stats(path: Path = MPT_SAMPLE) -> dict:
    """Median bytes and Keccak permutations of the sampled account and storage proofs."""
    import statistics as st
    if not path.exists():
        return {"account_bytes": MPT_ACCOUNT_PROOF_BYTES, "storage_bytes": MPT_STORAGE_PROOF_BYTES,
                "account_perms": MPT_ACCOUNT_KECCAK_PERMS, "storage_perms": MPT_STORAGE_KECCAK_PERMS}
    d = json.loads(path.read_text())
    acc = [a["account_nodes"] for a in d["accounts"]]
    sto = [s for a in d["accounts"] if a["is_contract"] for s in a["storage_nodes"] if s]
    return {"account_bytes": st.median(sum(n) for n in acc),
            "storage_bytes": st.median(sum(n) for n in sto),
            "account_perms": st.median(sum(keccak_perms(x) for x in n) for n in acc),
            "storage_perms": st.median(sum(keccak_perms(x) for x in n) for n in sto)}


# =============================================================================================
# 2. CPU
# =============================================================================================
# --- SHA-256 (SSZ hash_tree_root, Merkle branches, hash_to_field) -----------------------------
# Same per-block constant as PQ-FT (lbi.pq.costs.SHA256_BLOCK_CYCLES_M4 = 4,870, reference C).
# An SSZ internal node hashes 64 B -> 2 compression blocks (sha256_blocks(64) == 2).
NODE_BLOCKS = sha256_blocks(64)


def merkle_internal_nodes(leaves: int) -> int:
    """Internal nodes of the SSZ Merkle tree over `leaves` chunks (padded to a power of two)."""
    return max(1, 1 << (leaves - 1).bit_length()) - 1


def htr_sync_committee_hashes() -> int:
    """hash_tree_root(SyncCommittee): each 48-B pubkey is 2 chunks -> 1 hash; Vector[512] -> 511;
    aggregate_pubkey -> 1; container of 2 fields -> 1."""
    return SYNC_COMMITTEE_SIZE + merkle_internal_nodes(SYNC_COMMITTEE_SIZE) + 1 + 1  # 1,025


def htr_beacon_header_hashes() -> int:
    return merkle_internal_nodes(5)  # 5 fields -> 8 leaves -> 7


def htr_execution_header_hashes() -> int:
    """17 fields -> 32 leaves (31); logs_bloom 256 B = 8 chunks (7); extra_data ByteList[32]: one
    chunk + mix_in_length (1). Other fields fit one chunk."""
    return merkle_internal_nodes(len(EXEC_HEADER_FIELDS)) + merkle_internal_nodes(LOGS_BLOOM // 32) + 1  # 39


def lc_header_hashes() -> int:
    """is_valid_light_client_header + hash_tree_root(beacon): execution root, its 4-step branch,
    and the beacon header root."""
    return htr_execution_header_hashes() + floorlog2(EXECUTION_PAYLOAD_GINDEX) + htr_beacon_header_hashes()  # 50


# hash_to_field for BLS_SIG_BLS12381G2_XMD:SHA-256_SSWU_RO_POP_ (IETF draft-irtf-cfrg-bls-signature-05
# s4.2.3; RFC 9380 s5.3.1 expand_message_xmd): len_in_bytes = 2 * m(2) * L(64) = 256 -> ell = 8;
# DST' = 43-B DST || 1; b_0 = H(Z_pad(64) || msg(32) || I2OSP(256,2) || 0 || DST') = 143 B -> 3 blocks;
# b_1..b_8 = H(32 || 1 || DST') = 77 B -> 2 blocks each.
DST_LEN = len("BLS_SIG_BLS12381G2_XMD:SHA-256_SSWU_RO_POP_")
H2F_SHA256_BLOCKS = sha256_blocks(64 + 32 + 2 + 1 + DST_LEN + 1) + 8 * sha256_blocks(32 + 1 + DST_LEN + 1)
SIGNING_ROOT_HASHES = 2  # compute_signing_root (SigningData) + compute_domain (ForkData); domain cacheable


def sha_blocks_finality_update() -> int:
    """Attested + finalized header validation, finality branch, signing root, hash_to_field."""
    return (2 * lc_header_hashes() + floorlog2(FINALIZED_ROOT_GINDEX) + SIGNING_ROOT_HASHES) * NODE_BLOCKS \
        + H2F_SHA256_BLOCKS


def sha_blocks_committee_update() -> int:
    """LightClientUpdate: as a finality update + hash_tree_root(next_sync_committee) + its branch."""
    return sha_blocks_finality_update() + (htr_sync_committee_hashes()
                                           + floorlog2(NEXT_SYNC_COMMITTEE_GINDEX)) * NODE_BLOCKS


# --- Keccak-f[1600] on Cortex-M4 ---------------------------------------------------------------
# 12,969 cycles: XKCP ARMv7-M assembly, Keccak-f[1600] (24 rounds), quoted by Huang et al.,
# "Revisiting Keccak and Dilithium Implementations on ARMv7-M", TCHES 2024(2):1-24,
# DOI 10.46586/tches.v2024.i2.1-24, slides https://iacr.org/submit/files/slides/2024/tches/tches2024/2_2/slides.pdf
# (slide 11; their setup: STM32F407VG). Their optimisations save up to 21.4% on the M4.
KECCAK_F1600_CYCLES_M4 = 12_969

# --- BLS12-381 on Cortex-M4 ------------------------------------------------------------------
# No assembly-optimised Cortex-M4 BLS12-381 figure was found. Published portable-C figures:
# M. Scott, "On the Deployment of curve based cryptography for the Internet of Things",
# IACR ePrint 2020/514 (version of 2 May 2020), https://eprint.iacr.org/2020/514 , MIRACL Core C/C++,
# GCC. Table 4: Arduino Nano 33 BLE (nRF52840, Cortex-M4F) at 64 MHz; Table 5: Teensy 3.2
# (Cortex-M4) at 24..120 MHz. Seconds: "pairing ate" = Miller loop, "pairing fexp" = final exp.
SCOTT = {
    "nano33ble_64MHz": {"hz": 64e6, "ate": 0.514, "fexp": 0.713, "g1_mul": 0.141, "g2_mul": 0.311},
    "teensy32_24MHz": {"hz": 24e6, "ate": 1.109, "fexp": 1.567, "g1_mul": 0.295, "g2_mul": 0.670},
    "teensy32_120MHz": {"hz": 120e6, "ate": 0.297, "fexp": 0.418, "g1_mul": 0.085, "g2_mul": 0.184},
}
BLS_LO, BLS_HI = "teensy32_24MHz", "nano33ble_64MHz"  # range used for cycles_lo / cycles_hi
# Cross-check, Cortex-M0+: JEDI (Kumar et al., USENIX Security 2019, https://arxiv.org/abs/1905.13369,
# Table 1) with hand-written assembly takes 4.99 s per BLS12-381 pairing at 48 MHz; Scott's portable
# MIRACL Core takes 3.387 + 4.188 = 7.575 s on a 48-MHz Cortex-M0+ (Table 3): assembly gains ~1.5x.
JEDI_M0P_PAIRING_S, SCOTT_M0P_PAIRING_S = 4.99, 3.387 + 4.188
# Fp-multiplication count of one BLS12-381 pairing (Miller loop 7,050 + final exp 8,339 = 15,389
# equivalent Fp multiplications): Banerjee & Chandrakasan, "A Low-Power BLS12-381 Pairing
# Cryptoprocessor for Internet-of-Things Security Applications", IEEE Solid-State Circuits Letters 4:190-193,
# 2021, DOI 10.1109/LSSC.2021.3124074; read in the preprint https://arxiv.org/abs/2201.07496 (s. II-B).
# We use it ONLY to convert Scott's pairing time into
# cycles per Fp-multiplication equivalent, for the curve operations Scott does not time (a model).
PAIRING_FP_MULS = 15_389


def pairing_cycles(board: str) -> float:
    s = SCOTT[board]
    return (s["ate"] + s["fexp"]) * s["hz"]


def pairing_check_cycles(board: str) -> float:
    """e(H(m), aggPK) == e(sig, g1) as two Miller loops and one final exponentiation."""
    s = SCOTT[board]
    return (2 * s["ate"] + s["fexp"]) * s["hz"]


def fp_mul_cycles(board: str) -> float:
    return pairing_cycles(board) / PAIRING_FP_MULS


# Operation counts in Fp-multiplication equivalents (squaring counted as a multiplication):
# Fp2 multiplication = 3, Fp2 squaring = 2 (Karatsuba / complex squaring).
# Jacobian a=0 formulas, Explicit-Formulas Database, https://hyperelliptic.org/EFD/g1p/auto-shortw-jacobian-0.html :
# madd-2007-bl 7M+4S (mixed addition), add-2007-bl 11M+5S, dbl-2009-l 2M+5S.
G1_MADD = 7 + 4
G1_ADD, G1_DBL = 11 + 5, 2 + 5
G2_ADD, G2_DBL = 11 * 3 + 5 * 2, 2 * 3 + 5 * 2
BLS_X = 0xD201000000010000  # |x|, the BLS12-381 parameter (RFC 9380 Appendix G.3, c1)


def mul_by_x(add: int, dbl: int) -> int:
    """Scalar multiplication by |x| (64 bits, Hamming weight 6) by double-and-add."""
    return (BLS_X.bit_length() - 1) * dbl + (bin(BLS_X).count("1") - 1) * add


def fp_exp(bits: int, window: int = 5) -> int:
    """Sliding-window exponentiation: bits squarings + bits/(w+1) multiplications + 2^(w-1) table."""
    return bits + math.ceil(bits / (window + 1)) + 2 ** (window - 1)


FP_SQRT = fp_exp(379) + 2  # p = 3 mod 4: x^((p+1)/4) (RFC 9380 I.1), 379-bit exponent; + check
FP2_SQRT = 2 * 758 + 3 * (math.ceil(758 / 6) + 16) + 4 * 3  # q = p^2 = 9 mod 16: x^((q+7)/16) (RFC 9380 I.3)
G1_DECOMPRESS = FP_SQRT + 3  # y^2 = x^3 + 4
G2_DECOMPRESS = FP2_SQRT + 3 * 3
# Subgroup checks as in zkcrypto/bls12_381 (src/g1.rs, src/g2.rs, after ePrint 2021/1130):
# G2: psi(P) == [x]P; G1: endo(P) == -[x^2]P.  https://github.com/zkcrypto/bls12_381
G2_SUBGROUP = mul_by_x(G2_ADD, G2_DBL) + 2 * 3
G1_SUBGROUP = 2 * mul_by_x(G1_ADD, G1_DBL) + 1
# hash_to_G2 (RFC 9380 s8.8.2, BLS12381G2_XMD:SHA-256_SSWU_RO_): 2 x simplified SWU on Fp2 (one
# sqrt_ratio = one Fp2 exponentiation as FP2_SQRT, + ~20 Fp2 ops) + 3-isogeny map (~15 Fp2 mults),
# one G2 addition, clear_cofactor by Budroni-Pintore (RFC 9380 Appendix G.3): 2 x [x], psi, psi2, 5 adds.
SSWU_FP2 = FP2_SQRT + 20 * 3 + 15 * 3
HASH_TO_G2 = 2 * SSWU_FP2 + G2_ADD + 2 * mul_by_x(G2_ADD, G2_DBL) + 5 * G2_ADD + 3 * 3 * 2


def bls_verify_fp_muls(participants: int = SYNC_COMMITTEE_SIZE) -> int:
    """FastAggregateVerify (draft-irtf-cfrg-bls-signature-05 s3.3.4, CoreVerify s2.7) except the two
    pairings: aggregate the participants' pubkeys (mixed additions; pubkeys held in affine form),
    decompress + subgroup-check the signature, KeyValidate the aggregate (subgroup check), hash_to_G2.
    Per-pubkey KeyValidate is skipped: committee keys come with proofs of possession (validator
    deposits), as FastAggregateVerify's precondition allows."""
    return (participants - 1) * G1_MADD + G2_DECOMPRESS + G2_SUBGROUP + G1_SUBGROUP + HASH_TO_G2


def committee_adoption_fp_muls(y_supplied: bool = False) -> int:
    """Decompress the 512 new committee pubkeys once per period (kept in affine form for the period).
    y_supplied: non-standard variant where a helper also sends each y (48 B); the device only checks
    y^2 == x^3 + 4 and the sign flag."""
    return SYNC_COMMITTEE_SIZE * (3 if y_supplied else G1_DECOMPRESS)


def b3_costs(n_updates: int, *, participants: int = SYNC_COMMITTEE_SIZE, y_supplied: bool = False,
             extra: int = MAX_EXTRA_DATA_BYTES, mpt: dict | None = None) -> dict:
    """Bytes and cycles (lo/hi) for n_updates LightClientUpdates + 1 finality update + MPT proofs."""
    mpt = mpt or mpt_sample_stats()
    upd = light_client_update_bytes(extra, extra) + (SYNC_COMMITTEE_SIZE * BLS_PUBKEY if y_supplied else 0)
    fin = finality_update_bytes(extra, extra)
    sync = n_updates * (upd + REST_CHUNK_OVERHEAD) + fin
    proofs = mpt["account_bytes"] + REGISTRY_SLOTS * mpt["storage_bytes"]
    sha = n_updates * sha_blocks_committee_update() + sha_blocks_finality_update()
    kec = mpt["account_perms"] + REGISTRY_SLOTS * mpt["storage_perms"] + MPT_KEY_PERMS
    fpm = (n_updates + 1) * bls_verify_fp_muls(participants) + n_updates * committee_adoption_fp_muls(y_supplied)
    out = {"bytes_sync": sync, "bytes_proofs": proofs, "bytes_total": sync + proofs, "sha256_blocks": sha,
           "keccak_perms": kec, "fp_mul_equiv": fpm, "pairing_checks": n_updates + 1}
    for tag, board in (("lo", BLS_LO), ("hi", BLS_HI)):
        parts = {"pairings": (n_updates + 1) * pairing_check_cycles(board),
                 "bls_other": (n_updates + 1) * bls_verify_fp_muls(participants) * fp_mul_cycles(board),
                 "committee_decompress": n_updates * committee_adoption_fp_muls(y_supplied) * fp_mul_cycles(board),
                 "sha256": sha * SHA256_BLOCK_CYCLES_M4, "keccak": kec * KECCAK_F1600_CYCLES_M4}
        out[f"cycles_{tag}"] = sum(parts.values())
        for k, v in parts.items():
            out[f"cycles_{k}_{tag}"] = v
    return out


def b3_upkeep(y_supplied: bool = False) -> dict:
    """Per-period upkeep of a device that stays in sync: one LightClientUpdate (no registry check)."""
    both = b3_costs(1, y_supplied=y_supplied)
    check = b3_costs(0, y_supplied=y_supplied)
    return {k: both[k] - check[k] for k in both}


# =============================================================================================
# 3. PQ-FT and B2 from the repository's results
# =============================================================================================
OFFLINE_HOURS = (1, 24, 24 * 7, 24 * 30)
PQFT_OPERATOR = "lms-m24_h10-w8"  # bundle_sizes.OPERATOR, the basis of results/catchup.csv
WITNESSES = ("ed25519", "ml-dsa-44")


def _csv(name: str) -> list[dict]:
    with open(RESULTS / name, newline="") as fh:
        return list(csv.DictReader(fh))


def pqft_rows() -> list[dict]:
    bundles = {r["witness_scheme"]: r for r in _csv("bundle_sizes.csv") if r["operator_scheme"] == PQFT_OPERATOR}
    energy = {r["witness"]: r for r in _csv("device_energy.csv") if r["operator"] == PQFT_OPERATOR}
    catch = _csv("catchup.csv")
    rows = []
    for w in WITNESSES:
        b, e = bundles[w], energy[w]
        proofs = int(b["inclusion_bytes"]) + int(b["nonrevocation_bytes"])
        cyc = float(e["cycles"])
        rows.append({"design": "PQ-FT", "variant": f"{w} witnesses, {PQFT_OPERATOR} operator", "scenario": "check",
                     "offline_hours": 0, "bytes_sync": int(b["adopt_bytes"]), "bytes_proofs": proofs,
                     "bytes_total": int(e["bytes"]), "sha256_blocks": int(e["sha256_blocks"]),
                     "cycles_lo": cyc, "cycles_hi": cyc, "source": "results/device_energy.csv"})
        # catch-up: worst-case consistency proof (results/catchup.csv); up to 2 extra hashes of 2 blocks
        # per extra proof element when the device recomputes both roots (cycles_hi only)
        extra_hashes = (int(catch[0][f"log_{w}"]) - int(b["adopt_bytes"])) // 32
        hi = cyc + 2 * extra_hashes * NODE_BLOCKS * SHA256_BLOCK_CYCLES_M4
        for c in catch:
            sync = int(c[f"log_{w}"])
            rows.append({"design": "PQ-FT", "variant": f"{w} witnesses, {PQFT_OPERATOR} operator",
                         "scenario": "catchup", "offline_hours": int(c["offline_hours"]), "bytes_sync": sync,
                         "bytes_proofs": proofs, "bytes_total": sync + proofs,
                         "cycles_lo": cyc, "cycles_hi": hi, "source": "results/catchup.csv + device_energy.csv"})
    return rows


def b2_rows() -> list[dict]:
    """PoA light client: every header since the last sync (verify the seal, hash the header);
    BFT skipping light client: newest header + > 2/3 of 5 validators' signatures (4)."""
    rows = []
    for c in _csv("catchup.csv"):
        blocks = int(c["blocks_missed"])
        for v in WITNESSES:
            hdr = int(c[f"poa_{v}"]) / blocks
            ver = COSTS[v].verify_cycles_m4
            cyc = blocks * (ver + sha256_blocks(round(hdr)) * SHA256_BLOCK_CYCLES_M4)
            rows.append({"design": "B2", "variant": f"PoA, {v} validators", "scenario": "catchup",
                         "offline_hours": int(c["offline_hours"]), "bytes_sync": int(c[f"poa_{v}"]),
                         "bytes_proofs": "", "bytes_total": int(c[f"poa_{v}"]),
                         "sha256_blocks": blocks * sha256_blocks(round(hdr)),
                         "cycles_lo": cyc, "cycles_hi": cyc, "source": "results/catchup.csv; lbi.pq.costs"})
            bft = int(c[f"bft_skip_{v}"])
            cyc = 4 * ver + sha256_blocks(bft) * SHA256_BLOCK_CYCLES_M4
            rows.append({"design": "B2-BFT-skip", "variant": f"BFT skipping LC, {v} validators",
                         "scenario": "catchup", "offline_hours": int(c["offline_hours"]), "bytes_sync": bft,
                         "bytes_proofs": "", "bytes_total": bft, "sha256_blocks": sha256_blocks(bft),
                         "cycles_lo": cyc, "cycles_hi": cyc, "source": "results/catchup.csv; lbi.pq.costs"})
    return rows


def b3_rows() -> list[dict]:
    mpt = mpt_sample_stats()
    rows = []
    c = b3_costs(0, mpt=mpt)
    rows.append({"design": "B3", "variant": "sync-committee LC", "scenario": "check", "offline_hours": 0,
                 "period_updates": 0, **c, "source": "model (this script)"})
    for ys in (False, True):
        var = "sync-committee LC" + (" (non-standard: y-coordinates supplied)" if ys else "")
        rows.append({"design": "B3", "variant": var, "scenario": "per_period_upkeep",
                     "offline_hours": PERIOD_S / 3600, "period_updates": 1, **b3_upkeep(ys),
                     "source": "model (this script)"})
        for h in OFFLINE_HOURS:
            lo, hi = period_updates(h * 3600)
            for tag, n in (("n=min", lo), ("n=max", hi)):
                c = b3_costs(n, y_supplied=ys, mpt=mpt)
                rows.append({"design": "B3", "variant": f"{var}, {tag}", "scenario": "catchup", "offline_hours": h,
                             "period_updates": n, **c, "source": "model (this script)"})
    return rows


def with_device_costs(r: dict) -> dict:
    for tag in ("lo", "hi"):
        for plat in (STM32F407, NRF52840):
            x = plat.run(r[f"cycles_{tag}"])
            r[f"{plat.name}|cpu_ms_{tag}"] = x["cpu_s"] * 1e3
            r[f"{plat.name}|cpu_mj_{tag}"] = x["cpu_energy_mj"]
    for radio in all_radios():
        x = radio.receive(int(math.ceil(r["bytes_total"])))
        for k, src in (("frames", "frames"), ("airtime_s", "airtime_s"), ("rx_mj", "rx_energy_mj"),
                       ("min_delivery_s", "min_delivery_s")):
            r[f"{radio.name}|{k}"] = x[src]
    return r


FIELDS = ["design", "variant", "scenario", "offline_hours", "period_updates", "bytes_sync", "bytes_proofs",
          "bytes_total", "sha256_blocks", "keccak_perms", "fp_mul_equiv", "pairing_checks", "cycles_lo",
          "cycles_hi", "source"]


def main() -> None:
    rows = [with_device_costs(r) for r in b3_rows() + pqft_rows() + b2_rows()]
    fields = FIELDS + [k for k in rows[0] if k not in FIELDS]
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "b3_light_client.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)
    print(f"LightClientUpdate {light_client_update_bytes()} B (extra_data 32+32; 26,872 B + extras), "
          f"finality update {finality_update_bytes()} B, optimistic {optimistic_update_bytes()} B, "
          f"bootstrap {bootstrap_bytes()} B, period {PERIOD_S / 3600:.2f} h")
    print(f"BLS verify (excl. pairings) {bls_verify_fp_muls()} Fp-mul eq; committee decompression "
          f"{committee_adoption_fp_muls()}; cycles/Fp-mul {fp_mul_cycles(BLS_LO):.0f}-{fp_mul_cycles(BLS_HI):.0f}; "
          f"pairing check {pairing_check_cycles(BLS_LO) / 1e6:.1f}-{pairing_check_cycles(BLS_HI) / 1e6:.1f} Mcyc")
    sf12, ms = "LoRaWAN EU868 DR0 (SF12)", f"{STM32F407.name}|cpu_ms"
    for r in rows:
        print(f"{r['design']:11} {r['variant'][:58]:58} {r['scenario']:7} {r['offline_hours']:>5.1f} h "
              f"{r['bytes_total']:>11,.0f} B  {r['cycles_lo'] / 1e6:9.1f}-{r['cycles_hi'] / 1e6:9.1f} Mcyc  "
              f"{r[ms + '_lo'] / 1e3:7.2f}-{r[ms + '_hi'] / 1e3:7.2f} s@168MHz  SF12 rx {r[sf12 + '|rx_mj']:9.1f} mJ")
    print("wrote results/b3_light_client.csv")


if __name__ == "__main__":
    main()
