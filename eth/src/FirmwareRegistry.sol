// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

/// Baseline B3: every firmware release is a transaction on Ethereum.
/// The vendor registers each manifest; devices (via a light client or a trusted RPC)
/// check that a manifest is registered, current and not revoked.
contract FirmwareRegistry {
    struct Release {
        uint64 seq;
        uint64 blockNumber;
        bool revoked;
    }

    address public immutable vendor;
    mapping(bytes32 => uint64) public latestSeq; // device class => highest sequence number
    mapping(bytes32 => Release) public releases; // manifest hash => release

    event Registered(bytes32 indexed deviceClass, uint64 seq, bytes32 indexed manifestHash);
    event RegisteredWithSignature(bytes32 indexed deviceClass, uint64 seq, bytes32 indexed manifestHash,
                                  bytes signature);
    event Revoked(bytes32 indexed manifestHash);

    constructor() {
        vendor = msg.sender;
    }

    modifier onlyVendor() {
        require(msg.sender == vendor, "not vendor");
        _;
    }

    function _register(bytes32 deviceClass, uint64 seq, bytes32 manifestHash) internal {
        require(seq > latestSeq[deviceClass], "rollback");
        require(releases[manifestHash].seq == 0, "exists");
        latestSeq[deviceClass] = seq;
        // forge-lint: disable-next-line(unsafe-typecast)
        releases[manifestHash] = Release(seq, uint64(block.number), false); // block numbers fit in 64 bits
    }

    /// Hash only: the (PQ) vendor signature travels off-chain with the image.
    function register(bytes32 deviceClass, uint64 seq, bytes32 manifestHash) external onlyVendor {
        _register(deviceClass, seq, manifestHash);
        emit Registered(deviceClass, seq, manifestHash);
    }

    /// The vendor signature is published on-chain (in the event log) for auditability.
    function registerWithSignature(bytes32 deviceClass, uint64 seq, bytes32 manifestHash,
                                   bytes calldata signature) external onlyVendor {
        _register(deviceClass, seq, manifestHash);
        emit RegisteredWithSignature(deviceClass, seq, manifestHash, signature);
    }

    function revoke(bytes32 manifestHash) external onlyVendor {
        require(releases[manifestHash].seq != 0, "unknown");
        releases[manifestHash].revoked = true;
        emit Revoked(manifestHash);
    }

    function isInstallable(bytes32 deviceClass, bytes32 manifestHash, uint64 installedSeq)
        external view returns (bool)
    {
        Release memory r = releases[manifestHash];
        return r.seq != 0 && !r.revoked && r.seq > installedSeq && r.seq <= latestSeq[deviceClass];
    }
}
