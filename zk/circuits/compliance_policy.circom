pragma circom 2.1.0;

// Patch-compliance statement with a per-class policy (supplement, Sec. "Patch-Compliance Proofs").
//
// The single public vMin of Compliance / ComplianceBound is replaced by the public root of a policy
// tree: a binary Poseidon Merkle tree (MerkleRoot, as for the log and device trees) whose leaves are
//     Poseidon(TAG_POLICY = 5, classId, vMin(classId)),
// sorted by classId, empty leaves 0. The policy authority logs the (class, vMin) list in a signed
// "lbi-zkpolicy/v1" entry; auditors and witnesses recompute the root from the log and witnesses sign
// it in the ZkRoots statement (lbi.zk.auditor). The recomputation rule rejects a policy that lists a
// class twice, so a class has one vMin; a class without an entry cannot be proved compliant.
//
// The circuit proves, in addition to (1), (3), (4) [and (5) for the bound variant]:
//   (2') Poseidon(5, devClass, vMinC) is a leaf of the tree with root policyRoot, and seq >= vMinC,
// for the device's own (hidden) class devClass: the same devClass signal enters the manifest leaf,
// the device leaf and the policy leaf, so a prover cannot use another class's (lower) minimum.
//
// Public signals: nullifier, logRoot, devRoot, revRoot, policyRoot, epoch (six, as before).
// Domain separation: tags 1 (manifest, 5 inputs), 2 (device, 3 or 5 inputs), 3 (nullifier, 3 inputs),
// 4 (report, 3 inputs) and 5 (policy leaf, 3 inputs) are distinct; Merkle nodes use Poseidon(2).

include "compliance_bound.circom";

function TAG_POLICY() { return 5; }

// v >= vMin(devClass) under the policy root; vMinC is range-checked before the comparison.
template PolicyMinimum(policyDepth, seqBits) {
    signal input policyRoot;
    signal input devClass;
    signal input seq;                // range-checked by the caller
    signal input vMinC;
    signal input siblings[policyDepth];
    signal input pathBits[policyDepth];

    component vRange = Num2Bits(seqBits);
    vRange.in <== vMinC;
    component leaf = Poseidon(3);
    leaf.inputs[0] <== TAG_POLICY();
    leaf.inputs[1] <== devClass;
    leaf.inputs[2] <== vMinC;
    component tree = MerkleRoot(policyDepth);
    tree.leaf <== leaf.out;
    for (var i = 0; i < policyDepth; i++) {
        tree.siblings[i] <== siblings[i];
        tree.pathBits[i] <== pathBits[i];
    }
    tree.root === policyRoot;
    component fresh = GreaterEqThan(seqBits);
    fresh.in[0] <== seq;
    fresh.in[1] <== vMinC;
    fresh.out === 1;
}

template CompliancePolicy(logDepth, devDepth, smtLevels, seqBits, policyDepth) {
    // public
    signal input logRoot;
    signal input devRoot;
    signal input revRoot;
    signal input policyRoot;
    signal input epoch;
    signal output nullifier;

    // private: device
    signal input devSecret;
    signal input devClass;
    signal input devSiblings[devDepth];
    signal input devPathBits[devDepth];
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
    // private: the class's minimum and its policy path
    signal input vMinC;
    signal input policySiblings[policyDepth];
    signal input policyPathBits[policyDepth];

    component seqRange = Num2Bits(seqBits);
    seqRange.in <== seq;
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

    // (2') seq >= vMin(devClass) under the cosigned policy root
    component pol = PolicyMinimum(policyDepth, seqBits);
    pol.policyRoot <== policyRoot;
    pol.devClass <== devClass;
    pol.seq <== seq;
    pol.vMinC <== vMinC;
    for (var i = 0; i < policyDepth; i++) {
        pol.siblings[i] <== policySiblings[i];
        pol.pathBits[i] <== policyPathBits[i];
    }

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

template ComplianceBoundPolicy(logDepth, devDepth, smtLevels, seqBits, policyDepth) {
    // public
    signal input logRoot;
    signal input devRoot;
    signal input revRoot;
    signal input policyRoot;
    signal input epoch;
    signal output nullifier;

    // private: device
    signal input devSecret;
    signal input devClass;
    signal input devSiblings[devDepth];
    signal input devPathBits[devDepth];
    signal input devPubAx;
    signal input devPubAy;
    signal input sigR8x;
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
    // private: the class's minimum and its policy path
    signal input vMinC;
    signal input policySiblings[policyDepth];
    signal input policyPathBits[policyDepth];

    component seqRange = Num2Bits(seqBits);
    seqRange.in <== seq;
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

    // (2') seq >= vMin(devClass) under the cosigned policy root
    component pol = PolicyMinimum(policyDepth, seqBits);
    pol.policyRoot <== policyRoot;
    pol.devClass <== devClass;
    pol.seq <== seq;
    pol.vMinC <== vMinC;
    for (var i = 0; i < policyDepth; i++) {
        pol.siblings[i] <== policySiblings[i];
        pol.pathBits[i] <== policyPathBits[i];
    }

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
