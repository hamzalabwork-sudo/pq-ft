pragma circom 2.1.0;

// Patch-compliance statement for PQ-FT (paper, System Design: Privacy-Preserving Patch Compliance).
//
// A gateway proves, for one enrolled device, that the manifest the device runs
//   (1) is a leaf of the log's Poseidon manifest tree with root logRoot,
//   (2) has sequence number >= vMin,
//   (3) is absent from the revocation sparse Merkle tree with root revRoot,
//   (4) is for the device's class, and the device is enrolled under devRoot,
// without revealing the device, its class or the exact manifest. The public
// nullifier Poseidon(TAG_NF, devSecret, epoch) lets a verifier count each device
// once per epoch.
//
// Domain separation: manifest leaves, device leaves and nullifiers each hash a
// distinct constant tag first (and Merkle nodes use Poseidon(2), a different
// width). Without the tags, Poseidon(devSecret, epoch) equals the device leaf
// Poseidon(devSecret, devClass) whenever epoch == devClass, which would publish
// the device's enrolment leaf as its nullifier.
//
// Provenance of the public roots. logRoot (Poseidon manifest tree) and revRoot
// (revocation SMT) are deterministic functions of the SHA-256 log contents at the
// epoch, so any auditor can recompute them (or witnesses can cosign them as a
// checkpoint extension line). devRoot is NOT derived from the log: it is the
// device-enrolment root published by the fleet operator, so the statement is
// only as good as the operator's enrolment list (the proof shows membership in
// the published set, not that the set is correct or complete).
//
// The constraint system is checked by bench.mjs with negative tests and with
// witness-mutation tests (single private signals altered in a valid witness must
// fail the R1CS check). Compiled with circom --O2.

include "../node_modules/circomlib/circuits/poseidon.circom";
include "../node_modules/circomlib/circuits/comparators.circom";
include "../node_modules/circomlib/circuits/bitify.circom";
include "../node_modules/circomlib/circuits/smt/smtverifier.circom";

function TAG_MANIFEST() { return 1; }
function TAG_DEVICE() { return 2; }
function TAG_NF() { return 3; }

// Root of a binary Poseidon Merkle tree from a leaf and its authentication path.
template MerkleRoot(depth) {
    signal input leaf;
    signal input siblings[depth];
    signal input pathBits[depth];   // 0: current node is the left child
    signal output root;

    component h[depth];
    signal cur[depth + 1];
    signal left[depth];
    signal right[depth];
    cur[0] <== leaf;
    for (var i = 0; i < depth; i++) {
        pathBits[i] * (pathBits[i] - 1) === 0;
        left[i] <== cur[i] + pathBits[i] * (siblings[i] - cur[i]);
        right[i] <== siblings[i] + cur[i] - left[i];
        h[i] = Poseidon(2);
        h[i].inputs[0] <== left[i];
        h[i].inputs[1] <== right[i];
        cur[i + 1] <== h[i].out;
    }
    root <== cur[depth];
}

template Compliance(logDepth, devDepth, smtLevels, seqBits) {
    // public
    signal input logRoot;
    signal input devRoot;
    signal input revRoot;
    signal input vMin;
    signal input epoch;
    signal output nullifier;

    // private: device
    signal input devSecret;
    signal input devClass;
    signal input devSiblings[devDepth];
    signal input devPathBits[devDepth];
    // private: manifest
    signal input seq;
    signal input digest[2];          // SHA-256 image digest as two 128-bit halves
    signal input logSiblings[logDepth];
    signal input logPathBits[logDepth];
    // private: non-revocation (circomlib SMT exclusion proof)
    signal input revSiblings[smtLevels];
    signal input revOldKey;
    signal input revOldValue;
    signal input revIsOld0;

    // Range checks: comparators are only sound on inputs below 2^seqBits.
    component seqRange = Num2Bits(seqBits);
    seqRange.in <== seq;
    component vMinRange = Num2Bits(seqBits);
    vMinRange.in <== vMin;
    component d0 = Num2Bits(128);
    d0.in <== digest[0];
    component d1 = Num2Bits(128);
    d1.in <== digest[1];

    // (1) manifest leaf is in the log
    component leaf = Poseidon(5);
    leaf.inputs[0] <== TAG_MANIFEST();
    leaf.inputs[1] <== devClass;
    leaf.inputs[2] <== seq;
    leaf.inputs[3] <== digest[0];
    leaf.inputs[4] <== digest[1];
    component logTree = MerkleRoot(logDepth);
    logTree.leaf <== leaf.out;
    for (var i = 0; i < logDepth; i++) {
        logTree.siblings[i] <== logSiblings[i];
        logTree.pathBits[i] <== logPathBits[i];
    }
    logTree.root === logRoot;

    // (2) seq >= vMin
    component fresh = GreaterEqThan(seqBits);
    fresh.in[0] <== seq;
    fresh.in[1] <== vMin;
    fresh.out === 1;

    // (3) manifest not revoked
    component rev = SMTVerifier(smtLevels);
    rev.enabled <== 1;
    rev.fnc <== 1;                   // exclusion
    rev.root <== revRoot;
    for (var i = 0; i < smtLevels; i++) {
        rev.siblings[i] <== revSiblings[i];
    }
    rev.oldKey <== revOldKey;
    rev.oldValue <== revOldValue;
    revIsOld0 * (revIsOld0 - 1) === 0;
    rev.isOld0 <== revIsOld0;
    rev.key <== leaf.out;
    rev.value <== 0;

    // (4) device enrolled with the manifest's class
    component devLeaf = Poseidon(3);
    devLeaf.inputs[0] <== TAG_DEVICE();
    devLeaf.inputs[1] <== devSecret;
    devLeaf.inputs[2] <== devClass;
    component devTree = MerkleRoot(devDepth);
    devTree.leaf <== devLeaf.out;
    for (var i = 0; i < devDepth; i++) {
        devTree.siblings[i] <== devSiblings[i];
        devTree.pathBits[i] <== devPathBits[i];
    }
    devTree.root === devRoot;

    component nf = Poseidon(3);
    nf.inputs[0] <== TAG_NF();
    nf.inputs[1] <== devSecret;
    nf.inputs[2] <== epoch;
    nullifier <== nf.out;
}
