// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import {IBatchVerifier} from "./interfaces/IBatchVerifier.sol";
import {IVerifier} from "./verifiers/HonkVerifier.sol";

/// @title ZKBatchVerifier
/// @notice IBatchVerifier backed by a real UltraHonk proof of the zk/batch_fee Noir circuit (statement in
///         IBatchVerifier). The coordinator is bound to the fee setter's actual encrypted overrides: it cannot pick
///         the base fee, only decrypt and apply the on-chain queue.
/// @dev Public-input order MUST match zk/batch_fee/src/main.nr:
///        [joint_pk_x, joint_pk_y, pk_shares[6], subset, noise_commit_a, noise_commit_b, key_state_in,
///         key_state_out, public_quote, overrides[36], vrf_word, batch_id, effective_fee, min_fee, max_fee,
///         sigma_max]   (56 inputs; v2 threshold committee, MATH_SPEC section 13)
///      The VRF word is reduced mod r (the circuit's field); the coordinator proves against the same value.
contract ZKBatchVerifier is IBatchVerifier {
    uint256 internal constant R = 21888242871839275222246405745257275088548364400416034343698204186575808495617;
    uint256 public constant NUM_PUBLIC_INPUTS = 56;

    IVerifier public immutable honk;

    constructor(IVerifier _honk) {
        honk = _honk;
    }

    function publicInputs(BatchStatement calldata st) public pure returns (bytes32[] memory pi) {
        pi = new bytes32[](NUM_PUBLIC_INPUTS);
        pi[0] = bytes32(st.coordPkX);
        pi[1] = bytes32(st.coordPkY);
        for (uint256 i; i < 6; ++i) {
            pi[2 + i] = bytes32(st.pkShares[i]);
        }
        pi[8] = bytes32(uint256(st.subset));
        pi[9] = st.noiseCommitA;
        pi[10] = st.noiseCommitB;
        pi[11] = st.keyStateIn;
        pi[12] = st.keyStateOut;
        pi[13] = bytes32(uint256(st.publicQuoteBps));
        for (uint256 i; i < 36; ++i) {
            pi[14 + i] = bytes32(st.overrides[i]);
        }
        pi[50] = bytes32(st.randomWord % R);
        pi[51] = bytes32(st.batchId);
        pi[52] = bytes32(uint256(st.effectiveFeeBps));
        pi[53] = bytes32(uint256(st.minFeeBps));
        pi[54] = bytes32(uint256(st.maxFeeBps));
        pi[55] = bytes32(uint256(st.sigmaMaxBps));
    }

    /// @notice Returns false (never reverts) on any invalid proof or non-canonical input, so EntropyAMM reports
    ///         InvalidProof.
    function verifyBatch(BatchStatement calldata st, bytes calldata proof) external view returns (bool) {
        if (st.coordPkX >= R || st.coordPkY >= R || uint256(st.keyStateIn) >= R || uint256(st.keyStateOut) >= R) {
            return false;
        }
        if (st.batchId >= R || uint256(st.noiseCommitA) >= R || uint256(st.noiseCommitB) >= R) return false;
        for (uint256 i; i < 6; ++i) {
            if (st.pkShares[i] >= R) return false;
        }
        for (uint256 i; i < 36; ++i) {
            if (st.overrides[i] >= R) return false;
        }
        try honk.verify(proof, publicInputs(st)) returns (bool ok) {
            return ok;
        } catch {
            return false;
        }
    }
}
