# Patch-compliance statement in a transparent, hash-based proof system (Plonky2)

This directory re-implements the patch-compliance statement of the supplement (Sec. "Patch-Compliance
Proofs and On-Chain Costs", `zk/circuits/compliance.circom`, default configuration without the device
signature) in **Plonky2 1.1.0** (PLONK arithmetisation, FRI over the Goldilocks field, Poseidon).
Plonky2 needs no trusted setup, and its soundness rests only on the hash function (Poseidon over
Goldilocks), so it stays sound against quantum adversaries (random-oracle/QROM model), unlike Groth16.

Run: `zk/stark/run.sh [RUNS]` (Docker only, no host Rust). It writes `results/zk_stark.csv`.
Set `PQFT_CA_PEM=/path/to/root.pem` if a TLS-intercepting proxy is in the way; the certificate is
added to the container's trust store only. Plonky2's field crate uses `#![feature(specialization)]`;
the script builds it with the stable `rust:1-bookworm` compiler and `RUSTC_BOOTSTRAP=1` instead of a
nightly toolchain.

## Statement mapping

| circom (BN254, Groth16)                                   | Plonky2 (Goldilocks, FRI)                                                  |
|-----------------------------------------------------------|----------------------------------------------------------------------------|
| Poseidon (BN254), 1 field element (~254 bits) per digest   | Poseidon (Goldilocks, width 12, rate 8), 4 elements (~256 bits) per digest |
| manifest leaf Poseidon(1, c, v, d0, d1)                    | H_1(c, v, d0..d7), d as 8 x 32-bit limbs (2 permutations)                  |
| depth-20 log tree, Poseidon(2) nodes                       | depth-20 tree, Plonky2 Poseidon compression (path bit = swap flag of the Poseidon gate, constrained Boolean) |
| seq, vMin: Num2Bits(32); digest halves: Num2Bits(128)      | seq, vMin, each digest limb: 32-bit range checks                            |
| GreaterEqThan(32)                                          | range check of v - vMin to 32 bits (wraps to ~2^64 if v < vMin)              |
| circomlib SMTVerifier(32), exclusion                       | fixed-depth 32-level sparse Merkle tree indexed by the low 32 bits of leaf_m[0] (canonical split enforced); slot empty, or holds H_4(oldKey) with oldKey != leaf_m |
| device leaf Poseidon(2, x_dev, c)                          | H_2(x_0..x_3, c), x_dev = 4 Goldilocks elements                             |
| depth-20 device tree                                       | depth-20 tree                                                               |
| nullifier Poseidon(3, x_dev, e)                            | H_3(x_0..x_3, e)                                                            |
| 6 public signals (logRoot, devRoot, revRoot, vMin, e, N)   | the same 6 public values = 18 Goldilocks elements (roots and N are 4 elements each) |

H_t is the Poseidon sponge in overwrite mode with the tag t in the first capacity element; Merkle
nodes use capacity 0, so manifest leaves, device leaves, revocation leaves, nullifiers and nodes are
domain-separated as in the circom circuit. The trees are different from the BN254 ones (different
field and hash); only the statement shape is the same. The trees hold 1,000 manifests (10 classes,
sequence numbers 1-100), 1,000 enrolled devices and 1,000 revoked manifests (the 100 logged releases
with sequence number ending in 9 plus 900 random keys); empty leaves are zero.

## Parameter sets

Both use rate 1/8 (blowup 8), Merkle caps of height 4, FRI folding arity 16, 16 bits of grinding,
and FRI challenges in the quadratic extension of Goldilocks (~2^128).

* `conj`: Plonky2's `standard_recursion_config`: 28 queries, 2 base-field permutation challenges.
  28 x 3 + 16 = 100 bits under the ethSTARK conjecture (proximity gaps / list decoding up to
  capacity), which recent preprints question. Under the provable unique-decoding analysis the same
  28 queries give only 28 x 0.830 + 16 = 39 bits.
* `prov`: 102 queries counted in the unique-decoding regime (delta = (1-rho)/2, per-query error
  (1+rho)/2 = 0.5625, i.e. 0.830 bits): 102 x 0.830 + 16 = 100.7 bits without any proximity-gap
  conjecture; 3 instead of 2 base-field permutation challenges. This is our estimate from the
  standard FRI bounds, not a machine-checked proof for Plonky2.

`zk` uses Plonky2's zero-knowledge mode (blinding rows and salted Merkle leaves), which the
compliance proofs need; `nozk` is reported only to show what the blinding costs.

## Negative tests (`neg`)

Rejected at proving (the witness is inconsistent with the constraints): a revoked manifest (both
with its own key as the slot content and with an "empty slot" claim), a sequence number below vMin,
a manifest of another class (with the device's class in the manifest leaf, and with the manifest's
class in the device leaf), and a manifest not in the log. Rejected by the verifier: a valid proof
with an altered log root, epoch, or vMin. A proof with v = vMin is accepted.
