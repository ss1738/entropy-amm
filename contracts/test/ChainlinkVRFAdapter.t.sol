// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import {Test} from "forge-std/Test.sol";
import {console2} from "forge-std/console2.sol";
import {EntropyAMM} from "../src/EntropyAMM.sol";
import {ChainlinkVRFAdapter, IVRFCoordinatorV2Plus, VRFV2PlusClient} from "../src/adapters/ChainlinkVRFAdapter.sol";
import {IERC20} from "../src/interfaces/IERC20.sol";
import {IVRFProvider} from "../src/interfaces/IVRFProvider.sol";
import {IBatchVerifier} from "../src/interfaces/IBatchVerifier.sol";
import {MockERC20, ReferenceBatchVerifier} from "./mocks/Mocks.sol";
import {PerturbationLib} from "../src/libraries/PerturbationLib.sol";

/// Mock of the Chainlink VRF v2.5 coordinator: records requests and calls the consumer back like the real one.
contract MockVRFCoordinatorV2Plus is IVRFCoordinatorV2Plus {
    uint256 public nextId = 1;
    VRFV2PlusClient.RandomWordsRequest public last;
    address public lastSender;

    function requestRandomWords(VRFV2PlusClient.RandomWordsRequest calldata req) external returns (uint256 id) {
        last = req;
        lastSender = msg.sender;
        id = nextId++;
    }

    function fulfill(ChainlinkVRFAdapter adapter, uint256 requestId, uint256 word) external returns (uint256 gasUsed) {
        uint256[] memory words = new uint256[](1);
        words[0] = word;
        uint256 g = gasleft();
        adapter.rawFulfillRandomWords(requestId, words);
        gasUsed = g - gasleft();
    }
}

contract ChainlinkVRFAdapterTest is Test {
    bytes32 constant GAS_LANE = 0x9e1344a1247c8a1785d0a4681a27152bffdb43666ae5bf7d14d24a5efd44bf71; // Base Sepolia 30 gwei
    MockVRFCoordinatorV2Plus coord;
    ChainlinkVRFAdapter adapter;
    EntropyAMM pool;
    MockERC20 t0;
    MockERC20 t1;
    ReferenceBatchVerifier verifier;
    address trader = makeAddr("trader");
    bytes32 constant SECRET = keccak256("adapter test coordinator secret");

    function setUp() public {
        vm.roll(1000);
        coord = new MockVRFCoordinatorV2Plus();
        adapter = new ChainlinkVRFAdapter(coord, GAS_LANE, 42, 3, 200_000, true);
        t0 = new MockERC20("T0");
        t1 = new MockERC20("T1");
        verifier = new ReferenceBatchVerifier();
        pool = new EntropyAMM(
            EntropyAMM.Params({
                token0: IERC20(address(t0)),
                token1: IERC20(address(t1)),
                vrf: IVRFProvider(address(adapter)),
                verifier: IBatchVerifier(address(verifier)),
                feeSetter: makeAddr("feeSetter"),
                secretCommitment: keccak256(abi.encode(SECRET)),
                coordPkX: 0,
                coordPkY: 0,
                minFeeBps: 1,
                maxFeeBps: 200,
                sigmaMaxBps: 14,
                defaultFeeBps: 30,
                pkShares: [uint256(0), 0, 0, 0, 0, 0],
                committee: [makeAddr("m1"), makeAddr("m2"), makeAddr("m3")],
                overrideBond: 0.001 ether,
                treasury: makeAddr("treasury")
            })
        );
        adapter.setConsumer(pool);
        t0.mint(trader, 1e30);
        vm.prank(trader);
        t0.approve(address(pool), type(uint256).max);
    }

    function _closedBatch() internal returns (uint256 b) {
        vm.prank(trader);
        (b,) = pool.submitSwap(true, 1e18, 0);
        vm.roll(pool.batchEnd(b));
        pool.closeBatch(b);
    }

    /// Regression for audit finding B1 (v2.0.2): no gas limit can close a batch without a VRF request. Every attempt
    /// either succeeds with the request made, or reverts and leaves the batch open; afterwards it settles normally.
    function test_closeBatchRevertsOnVrfOutOfGas() public {
        address lp = makeAddr("lp");
        t0.mint(lp, 1e30);
        t1.mint(lp, 1e30);
        vm.startPrank(lp);
        t0.approve(address(pool), type(uint256).max);
        t1.approve(address(pool), type(uint256).max);
        pool.addLiquidity(1e24, 1e24, 0);
        vm.stopPrank();
        vm.prank(trader);
        (uint256 b,) = pool.submitSwap(true, 1e18, 0);
        vm.prank(pool.committeeMember(1));
        pool.commitNoiseShare(b, 1, bytes32(uint256(11)));
        vm.prank(pool.committeeMember(2));
        pool.commitNoiseShare(b, 2, bytes32(uint256(22)));
        vm.roll(pool.batchEnd(b));

        uint256 reverted;
        for (uint256 g = 30_000; g < 400_000; g += 1_000) {
            uint256 snap = vm.snapshotState();
            (bool ok,) = address(pool).call{gas: g}(abi.encodeCall(EntropyAMM.closeBatch, (b)));
            (,,, bool closed,,,,,,,) = pool.batches(b);
            (bool requested,) = adapter.batchOfRequest(1);
            assertEq(closed, ok, "closed exactly when the call succeeded");
            assertEq(requested, ok, "closed implies a VRF request was made");
            if (!ok) ++reverted;
            if (g == 57_000) assertFalse(ok, "the former griefing gas limit now reverts");
            vm.revertToState(snap);
        }
        assertGt(reverted, 0);

        pool.closeBatch(b); // normal close afterwards
        coord.fulfill(adapter, 1, 0xC0FFEE);
        (,,,,,,,,,, uint256 word) = pool.batches(b);
        uint16 eff = PerturbationLib.perturbedFee(30, PerturbationLib.seed(word, SECRET), 14, 1, 200);
        uint256[36] memory none;
        pool.settleBatch(b, eff, bytes32(0), none, abi.encode(uint16(30), SECRET));
        assertGt(pool.claimable1(trader), 0, "batch settled normally");
    }

    function test_requestUsesV25RequestFormat() public {
        uint256 b = _closedBatch();
        (bytes32 kh, uint256 sub, uint16 conf, uint32 cbGas, uint32 nWords, bytes memory extra) = coord.last();
        assertEq(coord.lastSender(), address(adapter));
        assertEq(kh, GAS_LANE);
        assertEq(sub, 42);
        assertEq(conf, 3);
        assertEq(cbGas, 200_000);
        assertEq(nWords, 1);
        assertEq(extra, abi.encodeWithSelector(bytes4(keccak256("VRF ExtraArgsV1")), true));
        (bool known, uint256 batchId) = adapter.batchOfRequest(1);
        assertTrue(known);
        assertEq(batchId, b);
    }

    function test_fulfilmentReachesPool() public {
        uint256 b = _closedBatch();
        uint256 gasUsed = coord.fulfill(adapter, 1, 0xBEEF);
        console2.log("VRF callback gas (adapter + pool.fulfillRandomness)", gasUsed);
        (,,,, bool ready,,,,,, uint256 word) = pool.batches(b);
        assertTrue(ready);
        assertEq(word, 0xBEEF);
        assertLt(gasUsed, 200_000, "fits the configured callbackGasLimit");
    }

    /// Per-batch overhead gas with the adapter in the loop (mock coordinator: the real requestRandomWords costs more).
    function test_gas_batchOverheads() public {
        vm.prank(trader);
        (uint256 b,) = pool.submitSwap(true, 1e18, 0);
        address m1 = pool.committeeMember(1);
        vm.prank(m1);
        uint256 g = gasleft();
        pool.commitNoiseShare(b, 1, bytes32(uint256(11)));
        console2.log("commitNoiseShare gas (first member)", g - gasleft());
        vm.roll(pool.batchEnd(b));
        g = gasleft();
        pool.closeBatch(b);
        console2.log("closeBatch gas incl. adapter request (mock coordinator)", g - gasleft());
    }

    function test_onlyCoordinatorCanFulfil() public {
        _closedBatch();
        uint256[] memory w = new uint256[](1);
        vm.expectRevert(abi.encodeWithSelector(ChainlinkVRFAdapter.OnlyCoordinatorCanFulfill.selector, address(this),
                                               address(coord)));
        adapter.rawFulfillRandomWords(1, w);
    }

    function test_onlyConsumerCanRequest() public {
        vm.expectRevert(ChainlinkVRFAdapter.OnlyConsumer.selector);
        adapter.requestRandomness(1);
    }

    function test_consumerSetOnce() public {
        vm.expectRevert(ChainlinkVRFAdapter.ConsumerAlreadySet.selector);
        adapter.setConsumer(pool);
    }

    function test_unknownAndReplayedRequestsRejected() public {
        _closedBatch();
        coord.fulfill(adapter, 1, 7);
        vm.expectRevert(ChainlinkVRFAdapter.UnknownRequest.selector);
        coord.fulfill(adapter, 1, 8); // replay
        vm.expectRevert(ChainlinkVRFAdapter.UnknownRequest.selector);
        coord.fulfill(adapter, 99, 8);
    }

    /// A fulfilment that arrives after the batch was refunded must not revert the coordinator's callback.
    function test_lateFulfilmentDoesNotRevert() public {
        uint256 b = _closedBatch();
        vm.roll(pool.batchEnd(b) + pool.SETTLEMENT_TIMEOUT() + 1);
        pool.fallbackSettle(b);
        coord.fulfill(adapter, 1, 9); // pool rejects (batch done); adapter swallows and records it
        (bool known,) = adapter.batchOfRequest(1);
        assertFalse(known);
    }
}
