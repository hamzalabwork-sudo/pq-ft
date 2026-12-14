// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

/// Test double for the Groth16 verifier (tests only): accepts every proof, so that the tests of
/// WitnessedComplianceAttestor exercise the root and signature checks alone.
contract AcceptAllVerifier {
    function verifyProof(uint256[2] calldata, uint256[2][2] calldata, uint256[2] calldata, uint256[6] calldata)
        external pure returns (bool)
    {
        return true;
    }
}
