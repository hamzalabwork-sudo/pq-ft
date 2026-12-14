// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

/// Hybrid design: the transparency log periodically anchors its checkpoint on Ethereum.
/// Cost is per anchored checkpoint, independent of how many releases it covers.
contract RootAnchor {
    address public immutable operator;
    uint64 public epoch;
    uint64 public size;
    bytes32 public root;

    event Anchored(uint64 indexed epoch, uint64 size, bytes32 root);

    constructor() {
        operator = msg.sender;
    }

    function anchor(uint64 newEpoch, uint64 newSize, bytes32 newRoot) external {
        require(msg.sender == operator, "not operator");
        require(newEpoch > epoch || (epoch == 0 && root == bytes32(0)), "stale epoch");
        require(newSize >= size, "shrinking log");
        epoch = newEpoch;
        size = newSize;
        root = newRoot;
        emit Anchored(newEpoch, newSize, newRoot);
    }
}
