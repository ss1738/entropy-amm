// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import {IBatchVerifier} from "./interfaces/IBatchVerifier.sol";
import {IVerifier} from "./verifiers/HonkVerifier.sol";

/// @title ZKBatchVerifier
/// @notice IBatchVerifier backed by a real UltraHonk proof of the zk/batch_fee Noir circuit. The circuit proves,
///         with base_fee and coordinator_secret private:
///           poseidon2(secret) == secretCommitment, min <= base <= max,
///           effective == clamp(base + eta, min, max), eta from poseidon2(vrfWord, secret, batchId) on [-sigma, sigma].
/// @dev Public-input order MUST match zk/batch_fee/src/main.nr:
///        [secret_commitment, vrf_word, batch_id, effective_fee, min_fee, max_fee, sigma_max].
///      The VRF word is a uint256; the circuit works in the BN254 scalar field, so it is reduced mod r here and the
///      coordinator proves against the same reduced value (loses < 2 bits of a 256-bit word).
///      NOT proven by this circuit (statement items 1-2 of IBatchVerifier): that base_fee is the fee setter's last
///      valid encrypted override. The coordinator is trusted for override selection; see MATH_SPEC section 11.
contract ZKBatchVerifier is IBatchVerifier {
    uint256 internal constant R = 21888242871839275222246405745257275088548364400416034343698204186575808495617;
    uint256 public constant NUM_PUBLIC_INPUTS = 7;

    IVerifier public immutable honk;

    constructor(IVerifier _honk) {
        honk = _honk;
    }

    function publicInputs(BatchStatement calldata st) public pure returns (bytes32[] memory pi) {
        pi = new bytes32[](NUM_PUBLIC_INPUTS);
        pi[0] = st.secretCommitment;
        pi[1] = bytes32(st.randomWord % R);
        pi[2] = bytes32(st.batchId);
        pi[3] = bytes32(uint256(st.effectiveFeeBps));
        pi[4] = bytes32(uint256(st.minFeeBps));
        pi[5] = bytes32(uint256(st.maxFeeBps));
        pi[6] = bytes32(uint256(st.sigmaMaxBps));
    }

    /// @notice Returns false (never reverts) on any invalid proof, so EntropyAMM reports InvalidProof.
    function verifyBatch(BatchStatement calldata st, bytes calldata proof) external view returns (bool) {
        if (uint256(st.secretCommitment) >= R || st.batchId >= R) return false;
        try honk.verify(proof, publicInputs(st)) returns (bool ok) {
            return ok;
        } catch {
            return false;
        }
    }
}
