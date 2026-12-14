pragma circom 2.1.0;

// Patch-compliance statement with device-rooted binding (supplement, Sec. "Patch-Compliance Proofs").
//
// Same statement, trees, range checks and nullifier as Compliance (compliance.circom), plus:
//   (5) the device signed (its installed manifest, epoch): an EdDSA-Poseidon signature over Baby
//       Jubjub on M = Poseidon(TAG_REPORT, manifestLeaf, epoch), verified under the public key
//       (devPubAx, devPubAy) that the device's enrolment leaf commits to:
//           devLeaf = Poseidon(TAG_DEVICE, devSecret, devClass, devPubAx, devPubAy).
// A gateway that knows devSecret but not the device's signing key cannot prove a manifest the device
// did not sign for this epoch. The signing key is the device's; the enrolment (and so the validity of
// the enrolled public key) is the fleet operator's, as for the rest of the device tree.
//
// Domain separation: tags 1 (manifest leaf, 5 inputs), 2 (device leaf, 5 inputs), 3 (nullifier,
// 3 inputs) and 4 (report message, 3 inputs) are distinct; Merkle nodes use Poseidon(2).
// Public signals are unchanged: nullifier, logRoot, devRoot, revRoot, vMin, epoch.
//
// circomlib's EdDSAPoseidonVerifier range-checks S < subgroup order and rejects A of small order
// (it checks that 4A has x != 0, so 8A is not the identity); it does not check that R8 or A are on
// the curve. A is fixed by the enrolment leaf (the fleet operator enrols a valid key)
// and R8 is bound by the hash h = Poseidon(R8, A, M), as in circomlib.

include "compliance.circom";
include "../node_modules/circomlib/circuits/eddsaposeidon.circom";

function TAG_REPORT() { return 4; }

template ComplianceBound(logDepth, devDepth, smtLevels, seqBits) {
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
    signal input devPubAx;           // device's Baby Jubjub public key, committed in its enrolment leaf
    signal input devPubAy;
    signal input sigR8x;             // device's EdDSA-Poseidon signature on Poseidon(4, manifestLeaf, epoch)
    signal input sigR8y;
    signal input sigS;
    // private: manifest
    signal input seq;
    signal input digest[2];
    signal input logSiblings[logDepth];
    signal input logPathBits[logDepth];
    // private: non-revocation
    signal input revSiblings[smtLevels];
    signal input revOldKey;
    signal input revOldValue;
    signal input revIsOld0;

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
    rev.fnc <== 1;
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

    // (4) device enrolled with the manifest's class and with its public key
    component devLeaf = Poseidon(5);
    devLeaf.inputs[0] <== TAG_DEVICE();
    devLeaf.inputs[1] <== devSecret;
    devLeaf.inputs[2] <== devClass;
    devLeaf.inputs[3] <== devPubAx;
    devLeaf.inputs[4] <== devPubAy;
    component devTree = MerkleRoot(devDepth);
    devTree.leaf <== devLeaf.out;
    for (var i = 0; i < devDepth; i++) {
        devTree.siblings[i] <== devSiblings[i];
        devTree.pathBits[i] <== devPathBits[i];
    }
    devTree.root === devRoot;

    // (5) the device signed (manifest, epoch)
    component msg = Poseidon(3);
    msg.inputs[0] <== TAG_REPORT();
    msg.inputs[1] <== leaf.out;
    msg.inputs[2] <== epoch;
    component sig = EdDSAPoseidonVerifier();
    sig.enabled <== 1;
    sig.Ax <== devPubAx;
    sig.Ay <== devPubAy;
    sig.S <== sigS;
    sig.R8x <== sigR8x;
    sig.R8y <== sigR8y;
    sig.M <== msg.out;

    component nf = Poseidon(3);
    nf.inputs[0] <== TAG_NF();
    nf.inputs[1] <== devSecret;
    nf.inputs[2] <== epoch;
    nullifier <== nf.out;
}
