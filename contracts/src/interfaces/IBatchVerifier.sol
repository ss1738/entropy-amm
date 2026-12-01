// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

/// @notice Verifier for the receipt-free coordinator (ZK proof; see zk/batch_fee and docs/MATH_SPEC.md sections 12-13).
/// @dev v2 (section 13): the coordinator is a 2-of-3 committee. Statement items 1 and 5 below are replaced by: the
///      subset's Lagrange combination of pkShares equals (coordPkX, coordPkY); every effective ciphertext is decrypted
///      with DLEQ-verified partial decryptions of the subset; eta and the key-state salt derive from the subset's
///      committed noise shares (noiseCommitA/B) instead of a single coordinator secret.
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
        uint256[6] pkShares; // v2: committee public key shares PK_1..PK_3
        uint8 subset; // v2: signing subset (0: {1,2}, 1: {1,3}, 2: {2,3}), fixed by first two noise commitments
        bytes32 noiseCommitA; // v2: poseidon2(r_a, a, batchId)
        bytes32 noiseCommitB; // v2: poseidon2(r_b, b, batchId)
    }

    function verifyBatch(BatchStatement calldata statement, bytes calldata proof) external view returns (bool);
}
