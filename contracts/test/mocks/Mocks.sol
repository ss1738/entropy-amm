// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import {IVRFProvider, IVRFConsumer} from "../../src/interfaces/IVRFProvider.sol";
import {IBatchVerifier} from "../../src/interfaces/IBatchVerifier.sol";
import {PerturbationLib} from "../../src/libraries/PerturbationLib.sol";

contract MockERC20 {
    string public name;
    mapping(address => uint256) public balanceOf;
    mapping(address => mapping(address => uint256)) public allowance;
    uint256 public totalSupply;

    constructor(string memory n) {
        name = n;
    }

    function mint(address to, uint256 v) external {
        balanceOf[to] += v;
        totalSupply += v;
    }

    function approve(address s, uint256 v) external returns (bool) {
        allowance[msg.sender][s] = v;
        return true;
    }

    function transfer(address to, uint256 v) external returns (bool) {
        balanceOf[msg.sender] -= v;
        balanceOf[to] += v;
        return true;
    }

    function transferFrom(address f, address to, uint256 v) external returns (bool) {
        if (allowance[f][msg.sender] != type(uint256).max) allowance[f][msg.sender] -= v;
        balanceOf[f] -= v;
        balanceOf[to] += v;
        return true;
    }
}

/// @notice Test VRF: records requests; the test drives fulfilment. `offline` makes requests revert.
contract MockVRF is IVRFProvider {
    bool public offline;
    uint256 public lastRequest;

    function setOffline(bool o) external {
        offline = o;
    }

    function requestRandomness(uint256 batchId) external {
        require(!offline, "vrf offline");
        lastRequest = batchId;
    }

    function fulfill(IVRFConsumer pool, uint256 batchId, uint256 word) external {
        pool.fulfillRandomness(batchId, word);
    }
}

/// @notice REFERENCE-ONLY verifier. "proof" = abi.encode(baseFeeBps, coordinatorSecret) and the check recomputes
///         statement item 3 of IBatchVerifier. It is NOT receipt-free: the proof itself reveals the base fee and
///         the secret, and it does not check override validity (items 1-2). A production verifier is a TEE
///         attestation or a ZK proof of the same statement with (base, secret, overrides) as private witnesses.
contract ReferenceBatchVerifier is IBatchVerifier {
    bool public rejectAll;

    function setRejectAll(bool r) external {
        rejectAll = r;
    }

    function verifyBatch(BatchStatement calldata st, bytes calldata proof) external view returns (bool) {
        if (rejectAll) return false;
        (uint16 base, bytes32 secret) = abi.decode(proof, (uint16, bytes32));
        if (keccak256(abi.encode(secret)) != st.secretCommitment) return false;
        if (base < st.minFeeBps || base > st.maxFeeBps) return false;
        uint16 eff = PerturbationLib.perturbedFee(
            base, PerturbationLib.seed(st.randomWord, secret), st.sigmaMaxBps, st.minFeeBps, st.maxFeeBps
        );
        return eff == st.effectiveFeeBps;
    }
}
