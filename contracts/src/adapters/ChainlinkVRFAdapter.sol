// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import {IVRFProvider, IVRFConsumer} from "../interfaces/IVRFProvider.sol";

/// @dev Minimal copies of Chainlink VRF v2.5 types, verbatim in layout and encoding from
///      smartcontractkit/chainlink-evm contracts/src/v0.8/vrf/libraries/VRFV2PlusClient.sol and
///      interfaces/IVRFCoordinatorV2Plus.sol (requestRandomWords), checked 2026-12-01. Kept local so the reference
///      implementation has no external dependencies.
library VRFV2PlusClient {
    bytes4 public constant EXTRA_ARGS_V1_TAG = bytes4(keccak256("VRF ExtraArgsV1"));

    struct ExtraArgsV1 {
        bool nativePayment;
    }

    struct RandomWordsRequest {
        bytes32 keyHash;
        uint256 subId;
        uint16 requestConfirmations;
        uint32 callbackGasLimit;
        uint32 numWords;
        bytes extraArgs;
    }

    function _argsToBytes(ExtraArgsV1 memory extraArgs) internal pure returns (bytes memory bts) {
        return abi.encodeWithSelector(EXTRA_ARGS_V1_TAG, extraArgs);
    }
}

interface IVRFCoordinatorV2Plus {
    function requestRandomWords(VRFV2PlusClient.RandomWordsRequest calldata req) external returns (uint256 requestId);
}

/// @title ChainlinkVRFAdapter
/// @notice IVRFProvider for EntropyAMM backed by a Chainlink VRF v2.5 subscription. The pool calls
///         requestRandomness(batchId) from closeBatch; the VRF coordinator later calls rawFulfillRandomWords, which
///         forwards the first word to the pool. The subscription owner must add this adapter as a consumer.
/// @dev The callback never reverts on a consumer-side failure (e.g. the batch already timed out to the refund
///      path): Chainlink does not retry fulfilments, so the adapter records the failure instead.
contract ChainlinkVRFAdapter is IVRFProvider {
    IVRFCoordinatorV2Plus public immutable coordinator;
    bytes32 public immutable keyHash;
    uint256 public immutable subId;
    uint16 public immutable requestConfirmations;
    uint32 public immutable callbackGasLimit;
    bool public immutable nativePayment;
    address public immutable deployer;

    IVRFConsumer public consumer;
    mapping(uint256 => uint256) internal _batchPlusOne; // requestId -> batchId + 1 (0 = unknown)

    event ConsumerSet(address consumer);
    event RandomnessRequested(uint256 indexed batchId, uint256 indexed requestId);
    event RandomnessDelivered(uint256 indexed batchId, uint256 indexed requestId, bool consumerAccepted);

    error OnlyCoordinatorCanFulfill(address have, address want);
    error OnlyConsumer();
    error ConsumerAlreadySet();
    error UnknownRequest();

    constructor(
        IVRFCoordinatorV2Plus _coordinator,
        bytes32 _keyHash,
        uint256 _subId,
        uint16 _requestConfirmations,
        uint32 _callbackGasLimit,
        bool _nativePayment
    ) {
        coordinator = _coordinator;
        keyHash = _keyHash;
        subId = _subId;
        requestConfirmations = _requestConfirmations;
        callbackGasLimit = _callbackGasLimit;
        nativePayment = _nativePayment;
        deployer = msg.sender;
    }

    /// @notice One-time binding to the pool (the pool needs this adapter's address at construction).
    function setConsumer(IVRFConsumer _consumer) external {
        if (msg.sender != deployer) revert OnlyConsumer();
        if (address(consumer) != address(0)) revert ConsumerAlreadySet();
        consumer = _consumer;
        emit ConsumerSet(address(_consumer));
    }

    function requestRandomness(uint256 batchId) external override {
        if (msg.sender != address(consumer)) revert OnlyConsumer();
        uint256 requestId = coordinator.requestRandomWords(
            VRFV2PlusClient.RandomWordsRequest({
                keyHash: keyHash,
                subId: subId,
                requestConfirmations: requestConfirmations,
                callbackGasLimit: callbackGasLimit,
                numWords: 1,
                extraArgs: VRFV2PlusClient._argsToBytes(VRFV2PlusClient.ExtraArgsV1({nativePayment: nativePayment}))
            })
        );
        _batchPlusOne[requestId] = batchId + 1;
        emit RandomnessRequested(batchId, requestId);
    }

    /// @notice Chainlink VRF v2.5 consumer callback (same signature and sender check as VRFConsumerBaseV2Plus).
    function rawFulfillRandomWords(uint256 requestId, uint256[] calldata randomWords) external {
        if (msg.sender != address(coordinator)) revert OnlyCoordinatorCanFulfill(msg.sender, address(coordinator));
        uint256 bp = _batchPlusOne[requestId];
        if (bp == 0) revert UnknownRequest();
        delete _batchPlusOne[requestId];
        bool ok;
        try consumer.fulfillRandomness(bp - 1, randomWords[0]) {
            ok = true;
        } catch {}
        emit RandomnessDelivered(bp - 1, requestId, ok);
    }

    function batchOfRequest(uint256 requestId) external view returns (bool known, uint256 batchId) {
        uint256 bp = _batchPlusOne[requestId];
        return (bp != 0, bp == 0 ? 0 : bp - 1);
    }
}
