// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

/// @notice Verifier for the receipt-free coordinator (ZK proof; see zk/batch_fee and docs/MATH_SPEC.md section 12).
/// @dev Statement for pool `pool`, batch `batchId`, given the public fields below. There exist coord_sk, the fee
///      setter's active key pk_in at batch start and its salt, such that:
///   1. coord_sk * G == (coordPkX, coordPkY)                                   (coordinator key binding)
///   2. keyStateIn == poseidon2(pk_in, salt)                                   (fee setter key carried forward)
///   3. starting from (pk_in, publicQuoteBps), each ciphertext in `overrides` (the exact on-chain queue, zero-padded)
///      is decrypted with coord_sk and applied in order; only messages Schnorr-signed by the CURRENT active key,
///      for this batch, with an in-range fee, take effect (KEY_ROTATE replaces the key, FEE_OVERRIDE the fee);
///      everything else is silently ignored
///   4. keyStateOut == poseidon2(final key, poseidon2(coord_sk, batchId))
///   5. effectiveFeeBps == clamp(base + eta, min, max), eta from poseidon2(randomWord mod r, coord_sk, batchId)
///      on [-sigmaMaxBps, sigmaMaxBps].
///   `secretCommitment` and `defaultFeeBps` are used only by the reference (mock) verifier and the pool respectively.
interface IBatchVerifier {
    struct BatchStatement {
        address pool;
        uint256 batchId;
        uint256 randomWord;
        bytes32 secretCommitment;
        uint256 coordPkX;
        uint256 coordPkY;
        bytes32 keyStateIn;
        bytes32 keyStateOut;
        uint16 publicQuoteBps;
        uint16 sigmaMaxBps;
        uint16 minFeeBps;
        uint16 maxFeeBps;
        uint16 defaultFeeBps;
        uint16 effectiveFeeBps;
        uint256[36] overrides;
    }

    function verifyBatch(BatchStatement calldata statement, bytes calldata proof) external view returns (bool);
}
