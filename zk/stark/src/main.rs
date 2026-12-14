//! Patch-compliance statement of the PQ-FT supplement (Sec. "Patch-Compliance Proofs"),
//! re-implemented in Plonky2 (PLONK arithmetisation + FRI over Goldilocks, Poseidon hashing):
//! a transparent, hash-based proof system with no trusted setup.
//!
//! Statement (same shape as zk/circuits/compliance.circom, default configuration):
//!   public : logRoot, devRoot, revRoot, vMin, epoch, nullifier   (six signals; a root or the
//!            nullifier is one 4-element Goldilocks Poseidon digest, so 18 field elements)
//!   private: device secret x (4 Goldilocks elements, ~256 bits), class c, sequence number v,
//!            SHA-256 image digest d (8 x 32-bit limbs), two depth-20 Merkle paths and one
//!            32-level sparse-Merkle-tree exclusion proof.
//!   (1) leaf_m = H_1(c, v, d) is a leaf of the depth-20 manifest tree with root logRoot
//!   (2) v >= vMin, with v and vMin range-checked to 32 bits (and d's limbs to 32 bits)
//!   (3) leaf_m is not in the 32-level revocation SMT with root revRoot (exclusion)
//!   (4) H_2(x, c) is a leaf of the depth-20 device tree with root devRoot
//!   nullifier = H_3(x, epoch)
//! H_t is the Poseidon (Goldilocks, width 12, rate 8) sponge in overwrite mode with the domain
//! tag t in the first capacity element; Merkle nodes are Plonky2's native Poseidon compression
//! (capacity 0), so leaves, nullifiers and nodes are domain-separated as in the circom circuit.
//! Unlike circomlib's compressed SMT, the revocation tree is a fixed-depth-32 sparse Merkle
//! tree indexed by the low 32 bits of leaf_m[0] (canonical decomposition enforced); the slot of
//! leaf_m is either empty or holds a different revoked key. Both variants hash 32 levels and fail
//! (denial of service, not soundness) when two revoked keys share a 32-bit path.

use std::collections::HashMap;
use std::time::Instant;

use anyhow::Result;
use plonky2::field::types::{Field, PrimeField64};
use plonky2::fri::reduction_strategies::FriReductionStrategy;
use plonky2::fri::FriConfig;
use plonky2::hash::hash_types::{HashOut, HashOutTarget};
use plonky2::hash::hashing::PlonkyPermutation;
use plonky2::hash::poseidon::{PoseidonHash, PoseidonPermutation};
use plonky2::iop::generator::generate_partial_witness;
use plonky2::iop::target::{BoolTarget, Target};
use plonky2::iop::witness::{PartialWitness, WitnessWrite};
use plonky2::plonk::circuit_builder::CircuitBuilder;
use plonky2::plonk::circuit_data::{CircuitConfig, CircuitData};
use plonky2::plonk::config::{AlgebraicHasher, GenericConfig, Hasher, PoseidonGoldilocksConfig};
use plonky2::plonk::proof::ProofWithPublicInputs;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const D: usize = 2;
type C = PoseidonGoldilocksConfig;
type F = <C as GenericConfig<D>>::F;
type H = PoseidonHash;
type Digest = HashOut<F>;

const LOG_DEPTH: usize = 20;
const DEV_DEPTH: usize = 20;
const SMT_LEVELS: usize = 32;
const SEQ_BITS: usize = 32;
const DIGEST_LIMBS: usize = 8; // SHA-256 digest as 8 x 32-bit limbs

const TAG_MANIFEST: u64 = 1;
const TAG_DEVICE: u64 = 2;
const TAG_NF: u64 = 3;
const TAG_REVLEAF: u64 = 4;
const CAP_IDX: usize = 8; // first capacity element of the width-12 Poseidon state

// ---------------------------------------------------------------- native hashing

fn h_tag(tag: u64, inputs: &[F]) -> Digest {
    let mut st = PoseidonPermutation::<F>::new(core::iter::repeat(F::ZERO));
    st.set_elt(F::from_canonical_u64(tag), CAP_IDX);
    for chunk in inputs.chunks(8) {
        st.set_from_slice(chunk, 0);
        st.permute();
    }
    HashOut::from_partial(&st.squeeze()[..4])
}

fn node(l: Digest, r: Digest) -> Digest {
    H::two_to_one(l, r)
}

fn zero_digest() -> Digest {
    HashOut::from_partial(&[F::ZERO; 4])
}

/// Sparse fixed-depth binary Merkle tree; empty leaves are the zero digest.
struct SparseTree {
    depth: usize,
    levels: Vec<HashMap<u64, Digest>>, // levels[0] = leaves
    empty: Vec<Digest>,
}

impl SparseTree {
    fn new(depth: usize) -> Self {
        let mut empty = vec![zero_digest()];
        for i in 0..depth {
            empty.push(node(empty[i], empty[i]));
        }
        Self { depth, levels: vec![HashMap::new(); depth + 1], empty }
    }
    fn get(&self, level: usize, idx: u64) -> Digest {
        *self.levels[level].get(&idx).unwrap_or(&self.empty[level])
    }
    fn insert(&mut self, idx: u64, leaf: Digest) {
        self.levels[0].insert(idx, leaf);
        let mut i = idx;
        for lvl in 0..self.depth {
            let (l, r) = if i & 1 == 0 {
                (self.get(lvl, i), self.get(lvl, i ^ 1))
            } else {
                (self.get(lvl, i ^ 1), self.get(lvl, i))
            };
            i >>= 1;
            self.levels[lvl + 1].insert(i, node(l, r));
        }
    }
    fn root(&self) -> Digest {
        self.get(self.depth, 0)
    }
    fn path(&self, idx: u64) -> (Vec<Digest>, Vec<bool>) {
        let mut sib = Vec::new();
        let mut bits = Vec::new();
        let mut i = idx;
        for lvl in 0..self.depth {
            sib.push(self.get(lvl, i ^ 1));
            bits.push(i & 1 == 1);
            i >>= 1;
        }
        (sib, bits)
    }
}

// ---------------------------------------------------------------- data

#[derive(Clone)]
struct Manifest {
    class: u64,
    seq: u64,
    digest: [u32; DIGEST_LIMBS],
}
impl Manifest {
    fn leaf(&self) -> Digest {
        let mut v = vec![F::from_canonical_u64(self.class), F::from_canonical_u64(self.seq)];
        v.extend(self.digest.iter().map(|&x| F::from_canonical_u32(x)));
        h_tag(TAG_MANIFEST, &v)
    }
}

#[derive(Clone)]
struct Device {
    secret: [F; 4],
    class: u64,
}
impl Device {
    fn leaf(&self) -> Digest {
        let mut v = self.secret.to_vec();
        v.push(F::from_canonical_u64(self.class));
        h_tag(TAG_DEVICE, &v)
    }
}

fn rev_leaf(key: Digest) -> Digest {
    h_tag(TAG_REVLEAF, &key.elements)
}
fn smt_index(key: Digest) -> u64 {
    key.elements[0].to_canonical_u64() & 0xffff_ffff
}

struct World {
    manifests: Vec<Manifest>,
    devices: Vec<Device>,
    log: SparseTree,
    dev: SparseTree,
    rev: SparseTree,
    rev_keys: HashMap<u64, Digest>, // smt slot -> revoked key
}

fn build_world(seed: u64) -> World {
    let mut rng = StdRng::seed_from_u64(seed);
    // 1,000 manifests: 10 classes, sequence numbers 1..100 (as in the running-log experiment).
    let manifests: Vec<Manifest> = (0..1000u64)
        .map(|i| Manifest {
            class: i % 10,
            seq: i / 10 + 1,
            digest: core::array::from_fn(|_| rng.gen::<u32>()),
        })
        .collect();
    let devices: Vec<Device> = (0..1000u64)
        .map(|j| Device {
            secret: core::array::from_fn(|_| F::from_noncanonical_u64(rng.gen::<u64>())),
            class: j % 10,
        })
        .collect();
    let mut log = SparseTree::new(LOG_DEPTH);
    for (i, m) in manifests.iter().enumerate() {
        log.insert(i as u64, m.leaf());
    }
    let mut dev = SparseTree::new(DEV_DEPTH);
    for (j, d) in devices.iter().enumerate() {
        dev.insert(j as u64, d.leaf());
    }
    // 1,000 revoked manifests: the 100 logged releases whose sequence number ends in 9,
    // plus 900 random (unlogged) manifest keys.
    let mut rev = SparseTree::new(SMT_LEVELS);
    let mut rev_keys = HashMap::new();
    let mut keys: Vec<Digest> =
        manifests.iter().filter(|m| m.seq % 10 == 9).map(|m| m.leaf()).collect();
    while keys.len() < 1000 {
        keys.push(HashOut::from_partial(&core::array::from_fn::<F, 4, _>(|_| {
            F::from_noncanonical_u64(rng.gen::<u64>())
        })));
    }
    for k in keys {
        let s = smt_index(k);
        assert!(!rev_keys.contains_key(&s), "32-bit SMT slot collision; change seed");
        rev_keys.insert(s, k);
        rev.insert(s, rev_leaf(k));
    }
    World { manifests, devices, log, dev, rev, rev_keys }
}

// ---------------------------------------------------------------- circuit

struct Targets {
    log_root: HashOutTarget,
    dev_root: HashOutTarget,
    rev_root: HashOutTarget,
    vmin: Target,
    epoch: Target,
    secret: [Target; 4],
    class: Target,
    seq: Target,
    digest: [Target; DIGEST_LIMBS],
    log_sib: Vec<HashOutTarget>,
    log_bits: Vec<BoolTarget>,
    dev_sib: Vec<HashOutTarget>,
    dev_bits: Vec<BoolTarget>,
    rev_sib: Vec<HashOutTarget>,
    rev_is_empty: BoolTarget,
    rev_old_key: HashOutTarget,
    key_lo: Target,
    key_hi: Target,
}

fn c_tag_hash(b: &mut CircuitBuilder<F, D>, tag: u64, inputs: &[Target]) -> HashOutTarget {
    let zero = b.zero();
    let mut st = <H as AlgebraicHasher<F>>::AlgebraicPermutation::new(core::iter::repeat(zero));
    let t = b.constant(F::from_canonical_u64(tag));
    st.set_elt(t, CAP_IDX);
    for chunk in inputs.chunks(8) {
        st.set_from_slice(chunk, 0);
        st = b.permute::<H>(st);
    }
    HashOutTarget::from_vec(st.squeeze()[..4].to_vec())
}

/// Root of a binary Merkle tree from a leaf and its path; bit i = 1 means the current node is
/// the right child at height i. The swap is done (and constrained Boolean) in the Poseidon gate.
fn c_merkle_root(
    b: &mut CircuitBuilder<F, D>,
    leaf: HashOutTarget,
    sib: &[HashOutTarget],
    bits: &[BoolTarget],
) -> HashOutTarget {
    let zero = b.zero();
    let mut cur = leaf;
    for (s, &bit) in sib.iter().zip(bits) {
        let mut st = <H as AlgebraicHasher<F>>::AlgebraicPermutation::new(core::iter::repeat(zero));
        st.set_from_slice(&cur.elements, 0);
        st.set_from_slice(&s.elements, 4);
        let out = <H as AlgebraicHasher<F>>::permute_swapped(st, bit, b);
        cur = HashOutTarget::from_vec(out.squeeze()[..4].to_vec());
    }
    cur
}

fn build_circuit(config: CircuitConfig) -> (CircuitData<F, C, D>, Targets, usize) {
    let mut b = CircuitBuilder::<F, D>::new(config);
    // public inputs
    let log_root = b.add_virtual_hash();
    let dev_root = b.add_virtual_hash();
    let rev_root = b.add_virtual_hash();
    let vmin = b.add_virtual_target();
    let epoch = b.add_virtual_target();
    b.register_public_inputs(&log_root.elements);
    b.register_public_inputs(&dev_root.elements);
    b.register_public_inputs(&rev_root.elements);
    b.register_public_input(vmin);
    b.register_public_input(epoch);
    // private inputs
    let secret: [Target; 4] = core::array::from_fn(|_| b.add_virtual_target());
    let class = b.add_virtual_target();
    let seq = b.add_virtual_target();
    let digest: [Target; DIGEST_LIMBS] = core::array::from_fn(|_| b.add_virtual_target());
    let log_sib: Vec<_> = (0..LOG_DEPTH).map(|_| b.add_virtual_hash()).collect();
    let log_bits: Vec<_> = (0..LOG_DEPTH).map(|_| b.add_virtual_bool_target_safe()).collect();
    let dev_sib: Vec<_> = (0..DEV_DEPTH).map(|_| b.add_virtual_hash()).collect();
    let dev_bits: Vec<_> = (0..DEV_DEPTH).map(|_| b.add_virtual_bool_target_safe()).collect();
    let rev_sib: Vec<_> = (0..SMT_LEVELS).map(|_| b.add_virtual_hash()).collect();
    let rev_is_empty = b.add_virtual_bool_target_safe();
    let rev_old_key = b.add_virtual_hash();
    let key_lo = b.add_virtual_target();
    let key_hi = b.add_virtual_target();

    // range checks (circom: Num2Bits(32) on seq and vMin, Num2Bits(128) on the digest halves)
    b.range_check(seq, SEQ_BITS);
    b.range_check(vmin, SEQ_BITS);
    for &l in &digest {
        b.range_check(l, 32);
    }

    // (1) manifest leaf in the log
    let mut m_in = vec![class, seq];
    m_in.extend_from_slice(&digest);
    let leaf_m = c_tag_hash(&mut b, TAG_MANIFEST, &m_in);
    let lr = c_merkle_root(&mut b, leaf_m, &log_sib, &log_bits);
    b.connect_hashes(lr, log_root);

    // (2) v >= vMin: both < 2^32, so v - vMin < 2^32 iff v >= vMin (else it wraps to ~2^64)
    let diff = b.sub(seq, vmin);
    b.range_check(diff, SEQ_BITS);

    // (3) leaf_m not in the revocation SMT.
    // Canonical split leaf_m[0] = lo + 2^32 hi (lo, hi < 2^32; hi = 2^32-1 forces lo = 0),
    // so the slot index lo is uniquely determined by leaf_m.
    let lo_bits = b.split_le(key_lo, SMT_LEVELS); // also range-checks lo < 2^32
    b.range_check(key_hi, 32);
    let two32 = b.constant(F::from_canonical_u64(1u64 << 32));
    let recomposed = b.mul_add(key_hi, two32, key_lo);
    b.connect(recomposed, leaf_m.elements[0]);
    let maxhi = b.constant(F::from_canonical_u64(0xffff_ffff));
    let hi_is_max = b.is_equal(key_hi, maxhi);
    let bad = b.mul(hi_is_max.target, key_lo);
    b.assert_zero(bad);
    // slot content: empty (zero digest) or H_4(oldKey) with oldKey != leaf_m
    let occ = c_tag_hash(&mut b, TAG_REVLEAF, &rev_old_key.elements);
    let not_empty = b.not(rev_is_empty);
    let slot_elems: Vec<Target> = occ.elements.iter().map(|&e| b.mul(e, not_empty.target)).collect();
    let slot = HashOutTarget::from_vec(slot_elems);
    let mut all_eq = b._true();
    for i in 0..4 {
        let e = b.is_equal(rev_old_key.elements[i], leaf_m.elements[i]);
        all_eq = b.and(all_eq, e);
    }
    let clash = b.mul(all_eq.target, not_empty.target);
    b.assert_zero(clash);
    let rr = c_merkle_root(&mut b, slot, &rev_sib, &lo_bits);
    b.connect_hashes(rr, rev_root);

    // (4) device enrolled with the manifest's class
    let mut d_in = secret.to_vec();
    d_in.push(class);
    let leaf_d = c_tag_hash(&mut b, TAG_DEVICE, &d_in);
    let dr = c_merkle_root(&mut b, leaf_d, &dev_sib, &dev_bits);
    b.connect_hashes(dr, dev_root);

    // nullifier
    let mut n_in = secret.to_vec();
    n_in.push(epoch);
    let nf = c_tag_hash(&mut b, TAG_NF, &n_in);
    b.register_public_inputs(&nf.elements);

    let gates = b.num_gates();
    let data = b.build::<C>();
    (
        data,
        Targets {
            log_root, dev_root, rev_root, vmin, epoch, secret, class, seq, digest, log_sib,
            log_bits, dev_sib, dev_bits, rev_sib, rev_is_empty, rev_old_key, key_lo, key_hi,
        },
        gates,
    )
}

// ---------------------------------------------------------------- witness

struct Claim {
    manifest: Manifest,
    log_idx: u64,     // position whose path is used
    device_idx: usize,
    class_override: Option<u64>,
    vmin: u64,
    epoch: u64,
    force_empty_slot: bool,
}

fn witness(w: &World, t: &Targets, cl: &Claim) -> Result<PartialWitness<F>> {
    let mut pw = PartialWitness::new();
    pw.set_hash_target(t.log_root, w.log.root())?;
    pw.set_hash_target(t.dev_root, w.dev.root())?;
    pw.set_hash_target(t.rev_root, w.rev.root())?;
    pw.set_target(t.vmin, F::from_canonical_u64(cl.vmin))?;
    pw.set_target(t.epoch, F::from_canonical_u64(cl.epoch))?;
    let d = &w.devices[cl.device_idx];
    for i in 0..4 {
        pw.set_target(t.secret[i], d.secret[i])?;
    }
    let class = cl.class_override.unwrap_or(cl.manifest.class);
    pw.set_target(t.class, F::from_canonical_u64(class))?;
    pw.set_target(t.seq, F::from_canonical_u64(cl.manifest.seq))?;
    for i in 0..DIGEST_LIMBS {
        pw.set_target(t.digest[i], F::from_canonical_u32(cl.manifest.digest[i]))?;
    }
    let (s, bts) = w.log.path(cl.log_idx);
    for i in 0..LOG_DEPTH {
        pw.set_hash_target(t.log_sib[i], s[i])?;
        pw.set_bool_target(t.log_bits[i], bts[i])?;
    }
    let (s, bts) = w.dev.path(cl.device_idx as u64);
    for i in 0..DEV_DEPTH {
        pw.set_hash_target(t.dev_sib[i], s[i])?;
        pw.set_bool_target(t.dev_bits[i], bts[i])?;
    }
    // revocation exclusion witness for the claimed manifest
    let m = Manifest { class, ..cl.manifest.clone() };
    let key = m.leaf();
    let k0 = key.elements[0].to_canonical_u64();
    pw.set_target(t.key_lo, F::from_canonical_u64(k0 & 0xffff_ffff))?;
    pw.set_target(t.key_hi, F::from_canonical_u64(k0 >> 32))?;
    let slot = smt_index(key);
    let (s, _) = w.rev.path(slot);
    for i in 0..SMT_LEVELS {
        pw.set_hash_target(t.rev_sib[i], s[i])?;
    }
    match (w.rev_keys.get(&slot), cl.force_empty_slot) {
        (Some(old), false) => {
            pw.set_bool_target(t.rev_is_empty, false)?;
            pw.set_hash_target(t.rev_old_key, *old)?;
        }
        _ => {
            pw.set_bool_target(t.rev_is_empty, true)?;
            pw.set_hash_target(t.rev_old_key, zero_digest())?;
        }
    }
    Ok(pw)
}

// ---------------------------------------------------------------- configs

fn config(name: &str, zk: bool) -> CircuitConfig {
    let base = CircuitConfig::standard_recursion_config();
    match name {
        // Plonky2's standard parameters: rate 1/8, 28 queries, 16 PoW bits.
        // 28*3 + 16 = 100 bits under the ethSTARK "up to capacity" conjecture.
        "conj" => CircuitConfig { zero_knowledge: zk, ..base },
        // Conservative: FRI queries counted only in the unique-decoding regime
        // (delta = (1-rho)/2, error (1+rho)/2 = 0.5625 per query, 0.830 bits), so
        // 102 queries * 0.830 + 16 PoW = 100.7 bits without any proximity-gap conjecture;
        // three base-field permutation challenges instead of two.
        "prov" => CircuitConfig {
            zero_knowledge: zk,
            num_challenges: 3,
            security_bits: 100,
            fri_config: FriConfig {
                rate_bits: 3,
                cap_height: 4,
                proof_of_work_bits: 16,
                reduction_strategy: FriReductionStrategy::ConstantArityBits(4, 5),
                num_query_rounds: 102,
            },
            ..base
        },
        _ => panic!("unknown config {name}"),
    }
}

// ---------------------------------------------------------------- helpers

fn stats(v: &mut [f64]) -> (f64, f64, f64) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    let med = if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 };
    (med, v[0], v[n - 1])
}

fn peak_rss_mb() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1).map(|x| x.parse::<f64>().unwrap() / 1024.0))
        })
        .unwrap_or(f64::NAN)
}

/// Try to prove a (possibly false) claim; return a description of how it was rejected.
fn try_false(
    data: &CircuitData<F, C, D>,
    w: &World,
    t: &Targets,
    cl: &Claim,
) -> String {
    let pw = match witness(w, t, cl) {
        Ok(pw) => pw,
        Err(e) => return format!("rejected (witness assignment: {e})"),
    };
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| data.prove(pw)));
    match r {
        Err(_) => "rejected (prover panicked: witness inconsistent)".into(),
        Ok(Err(e)) => format!("rejected at proving ({})", e.to_string().lines().next().unwrap_or("")),
        Ok(Ok(p)) => match data.verify(p) {
            Err(_) => "rejected by verifier (proof produced but invalid)".into(),
            Ok(()) => "ACCEPTED (soundness bug!)".into(),
        },
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let cfg_name = args.get(1).map(String::as_str).unwrap_or("conj").to_string();
    let zk = args.get(2).map(|s| s != "nozk").unwrap_or(true);
    let runs: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(10);
    let negative = args.get(4).map(|s| s == "neg").unwrap_or(false);
    let threads = rayon_threads();

    std::panic::set_hook(Box::new(|_| {})); // silence expected panics in negative tests

    let t0 = Instant::now();
    let w = build_world(20261211);
    let world_s = t0.elapsed().as_secs_f64();

    let conf = config(&cfg_name, zk);
    let fri = conf.fri_config.clone();
    let num_challenges = conf.num_challenges;
    let t0 = Instant::now();
    let (data, t, gates) = build_circuit(conf);
    let build_s = t0.elapsed().as_secs_f64();
    let rss_build = peak_rss_mb();
    let common = &data.common;
    let degree_bits = common.degree_bits();

    // honest claim: device 7 (class 7) runs the newest class-7 release (seq 100), vMin = 90
    let honest_idx = w.manifests.iter().position(|m| m.class == 7 && m.seq == 100).unwrap();
    let honest = Claim {
        manifest: w.manifests[honest_idx].clone(),
        log_idx: honest_idx as u64,
        device_idx: 7,
        class_override: None,
        vmin: 90,
        epoch: 2,
        force_empty_slot: false,
    };
    assert!(!w.rev_keys.contains_key(&smt_index(honest.manifest.leaf())));

    // warm-up
    let pw = witness(&w, &t, &honest)?;
    let p = data.prove(pw)?;
    data.verify(p.clone())?;

    let mut wit = Vec::new();
    let mut prove = Vec::new();
    let mut proofs: Vec<ProofWithPublicInputs<F, C, D>> = Vec::new();
    for _ in 0..runs {
        let pw = witness(&w, &t, &honest)?;
        let s = Instant::now();
        let _pwit = generate_partial_witness::<F, C, D>(pw.clone(), &data.prover_only, common)?;
        wit.push(s.elapsed().as_secs_f64() * 1e3);
        let s = Instant::now();
        let p = data.prove(pw)?;
        prove.push(s.elapsed().as_secs_f64());
        proofs.push(p);
    }
    // all proofs verify; time 200 verifications
    for p in &proofs {
        data.verify(p.clone())?;
    }
    let mut ver = Vec::new();
    for i in 0..200 {
        let p = proofs[i % proofs.len()].clone();
        let s = Instant::now();
        data.verify(p)?;
        ver.push(s.elapsed().as_secs_f64() * 1e3);
    }
    let proof_bytes = proofs[0].to_bytes().len();
    let pis = proofs[0].public_inputs.len();
    let cp = proofs[0].clone().compress(&data.verifier_only.circuit_digest, common)?;
    let cproof_bytes = cp.to_bytes().len();
    data.verify_compressed(cp)?;
    let proof_bytes_max = proofs.iter().map(|p| p.to_bytes().len()).max().unwrap();

    let (pm, pmin, pmax) = stats(&mut prove);
    let (wm, wmin, wmax) = stats(&mut wit);
    let (vm, vmin_, vmax) = stats(&mut ver);
    let rss = peak_rss_mb();

    let rho = 1.0 / (1u64 << fri.rate_bits) as f64;
    let conj_bits = (fri.num_query_rounds * fri.rate_bits) as f64 + fri.proof_of_work_bits as f64;
    let ud_bits =
        fri.num_query_rounds as f64 * -((1.0 + rho) / 2.0).log2() + fri.proof_of_work_bits as f64;
    let jb_bits = fri.num_query_rounds as f64 * -(rho.sqrt()).log2() + fri.proof_of_work_bits as f64;

    eprintln!(
        "config={cfg_name} zk={zk} threads={threads} gates={gates} degree_bits={degree_bits} \
         reduction_arity_bits={:?} build={build_s:.2}s world={world_s:.2}s",
        common.fri_params.reduction_arity_bits
    );
    eprintln!(
        "prove median {pm:.3}s [{pmin:.3},{pmax:.3}] (n={runs}); witness gen median {wm:.1}ms; \
         verify median {vm:.2}ms [{vmin_:.2},{vmax:.2}] (n=200)"
    );
    eprintln!(
        "proof {proof_bytes} B (max {proof_bytes_max}), compressed {cproof_bytes} B, {pis} public field elements; \
         peak RSS {rss:.0} MB (after circuit build {rss_build:.0} MB); FRI bits: conjectured {conj_bits:.1}, unique-decoding {ud_bits:.1}, Johnson-query-only {jb_bits:.1}"
    );

    // CSV row on stdout
    println!(
        "plonky2,1.1.0,{cfg_name},{zk},{threads},{gates},{degree_bits},{},{},{},{},{},{num_challenges},\
         {conj_bits:.1},{ud_bits:.1},{jb_bits:.1},{runs},{pm:.4},{pmin:.4},{pmax:.4},{wm:.2},{wmin:.2},{wmax:.2},\
         {vm:.3},{vmin_:.3},{vmax:.3},{proof_bytes},{cproof_bytes},{pis},{rss_build:.0},{rss:.0},{build_s:.2}",
        fri.rate_bits,
        fri.num_query_rounds,
        fri.proof_of_work_bits,
        fri.cap_height,
        common.fri_params.reduction_arity_bits.iter().map(|x| x.to_string()).collect::<Vec<_>>().join("-"),
    );

    if negative {
        let neg = negative_tests(&data, &w, &t, &honest, &proofs[0]);
        for (name, res) in neg {
            eprintln!("NEG {name}: {res}");
            println!("#NEG,{cfg_name},{zk},{name},{res}");
        }
    }
    Ok(())
}

fn negative_tests(
    data: &CircuitData<F, C, D>,
    w: &World,
    t: &Targets,
    honest: &Claim,
    good: &ProofWithPublicInputs<F, C, D>,
) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let find = |class: u64, seq: u64| {
        let i = w.manifests.iter().position(|m| m.class == class && m.seq == seq).unwrap();
        (i as u64, w.manifests[i].clone())
    };
    // 1a. revoked manifest (class 7, seq 99), slot content honestly given (its own key)
    let (i, m) = find(7, 99);
    assert!(w.rev_keys.contains_key(&smt_index(m.leaf())));
    let cl = Claim { manifest: m.clone(), log_idx: i, ..clone_claim(honest) };
    out.push(("revoked_manifest_occupied_slot".into(), try_false(data, w, t, &cl)));
    // 1b. revoked manifest, prover claims the slot is empty
    let cl = Claim { manifest: m, log_idx: i, force_empty_slot: true, ..clone_claim(honest) };
    out.push(("revoked_manifest_claim_empty".into(), try_false(data, w, t, &cl)));
    // 2. sequence number below vMin (class 7, seq 85 < 90; not revoked)
    let (i, m) = find(7, 85);
    let cl = Claim { manifest: m, log_idx: i, ..clone_claim(honest) };
    out.push(("seq_below_vmin".into(), try_false(data, w, t, &cl)));
    // 3a. manifest of another device class (class-8 release, device of class 7): the class
    //     in the manifest leaf is the device's class 7, so the leaf is not in the log
    let (i, m) = find(8, 100);
    let cl = Claim { manifest: m, log_idx: i, class_override: Some(7), ..clone_claim(honest) };
    out.push(("other_class_manifest".into(), try_false(data, w, t, &cl)));
    // 3b. same, but the class-8 leaf is used, so the device leaf H_2(x, 8) is not enrolled
    let (i, m) = find(8, 100);
    let cl = Claim { manifest: m, log_idx: i, ..clone_claim(honest) };
    out.push(("other_class_claimed_for_device".into(), try_false(data, w, t, &cl)));
    // 4. manifest not in the log (class 7, seq 101, fresh digest), honest leaf's path
    let m = Manifest { class: 7, seq: 101, digest: [0xdead_beef; DIGEST_LIMBS] };
    let cl = Claim { manifest: m, ..clone_claim(honest) };
    out.push(("manifest_not_in_log".into(), try_false(data, w, t, &cl)));
    // 5. valid proof checked against a wrong log root (public input altered)
    let mut p = good.clone();
    p.public_inputs[0] += F::ONE;
    out.push((
        "wrong_log_root_at_verify".into(),
        match data.verify(p) { Ok(()) => "ACCEPTED (bug!)".into(), Err(_) => "rejected by verifier".into() },
    ));
    // 6. valid proof replayed for another epoch (public epoch altered)
    let mut p = good.clone();
    p.public_inputs[13] = F::from_canonical_u64(honest.epoch + 1);
    out.push((
        "replay_other_epoch_at_verify".into(),
        match data.verify(p) { Ok(()) => "ACCEPTED (bug!)".into(), Err(_) => "rejected by verifier".into() },
    ));
    // 7. valid proof with a different vMin claimed (public input altered)
    let mut p = good.clone();
    p.public_inputs[12] = F::from_canonical_u64(80);
    out.push((
        "altered_vmin_at_verify".into(),
        match data.verify(p) { Ok(()) => "ACCEPTED (bug!)".into(), Err(_) => "rejected by verifier".into() },
    ));
    // sanity: the honest claim with v = vMin exactly is accepted (boundary of the range check)
    let cl = Claim { vmin: 100, ..clone_claim(honest) };
    let ok = witness(w, t, &cl)
        .and_then(|pw| data.prove(pw))
        .and_then(|p| data.verify(p))
        .map(|_| "accepted (expected)".to_string())
        .unwrap_or_else(|e| format!("REJECTED (unexpected: {e})"));
    out.push(("boundary_v_equals_vmin".into(), ok));
    out
}

fn clone_claim(c: &Claim) -> Claim {
    Claim {
        manifest: c.manifest.clone(),
        log_idx: c.log_idx,
        device_idx: c.device_idx,
        class_override: c.class_override,
        vmin: c.vmin,
        epoch: c.epoch,
        force_empty_slot: c.force_empty_slot,
    }
}

fn rayon_threads() -> usize {
    std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))
}
