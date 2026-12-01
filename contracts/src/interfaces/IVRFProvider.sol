// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

/// @notice Minimal verifiable-randomness provider. The provider later calls
///         IVRFConsumer.fulfillRandomness(batchId, randomWord) on the requester.
interface IVRFProvider {
    function requestRandomness(uint256 batchId) external;
}

interface IVRFConsumer {
    function fulfillRandomness(uint256 batchId, uint256 randomWord) external;
}
