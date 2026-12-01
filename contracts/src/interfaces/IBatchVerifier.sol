// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

/// @notice Verifier for the receipt-free coordinator (TEE attestation or ZK proof).
/// @dev Statement the proof must establish for pool `pool`, batch `batchId` (public inputs below):
///   there exist a base fee b and the coordinator's committed secret s (keccak256(s) == secretCommitment) such that
///     1. b is the fee in the LAST VALID encrypted override for the batch, decrypted with the coordinator key and
///        authenticated under the fee setter's CURRENT (possibly rotated) key; if there is none, b is the opening of
///        the public quote commitment; if that is unopened, b is the pool's default fee;
///     2. the override set is exactly the one hashed into `overrideAccumulator` (no message dropped or injected);
///     3. effectiveFeeBps == clamp(b + PerturbationLib.eta(keccak256(randomWord, s), sigmaMaxBps), minFee, maxFee).
///   The proof reveals neither b, s, nor which overrides were valid. Because s is secret, eta cannot be recomputed
///   from the public VRF word, so b cannot be recovered as effective - eta (see test_literalPublicPerturbationLeaksBaseFee).
interface IBatchVerifier {
    struct BatchStatement {
        address pool;
        uint256 batchId;
        uint256 randomWord;
        bytes32 secretCommitment;
        bytes32 quoteCommitment;
        bytes32 overrideAccumulator;
        uint16 sigmaMaxBps;
        uint16 minFeeBps;
        uint16 maxFeeBps;
        uint16 defaultFeeBps;
        uint16 effectiveFeeBps;
    }

    function verifyBatch(BatchStatement calldata statement, bytes calldata proof) external view returns (bool);
}
