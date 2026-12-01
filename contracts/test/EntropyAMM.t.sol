// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import {console2} from "forge-std/console2.sol";
import {Fixture} from "./Base.t.sol";
import {EntropyAMM} from "../src/EntropyAMM.sol";
import {PerturbationLib} from "../src/libraries/PerturbationLib.sol";

contract EntropyAMMTest is Fixture {
    // ------------------------------------------------------------------ lifecycle

    function test_fullLifecycle() public {
        uint256 shares = _seedLiquidity(1_000_000e18, 1_000_000e18);
        uint256 k0 = pool.reserve0() * pool.reserve1();

        // fee setter posts a public quote (50 bps), then silently overrides it (encrypted, opaque on-chain)
        vm.prank(feeSetter);
        uint256 b = pool.submitPublicQuote(50);
        _submitOverride(feeSetter, _dummyCt(1)); // "real" override (mock coordinator settles at 30 bps)
        _submitOverride(makeAddr("anyone"), _dummyCt(2)); // cover traffic, indistinguishable on-chain

        vm.prank(trader);
        (uint256 b2, uint256 idx) = pool.submitSwap(true, 1_000e18, 0);
        assertEq(b2, b);
        assertEq(idx, 0);
        assertEq(pool.escrow0(), 1_000e18);

        _closeAndRandomise(b, 0xABCDEF);
        uint256 expectOut = pool.getAmountOut(1_000e18, pool.reserve0(), pool.reserve1(), _coordinatorFee(b, 30));
        uint16 eff = _settle(b, 30);
        assertGe(eff, MIN_FEE);
        assertLe(eff, MAX_FEE);
        assertTrue(eff >= 30 - SIGMA && eff <= 30 + SIGMA);

        assertEq(pool.claimable1(trader), expectOut);
        assertEq(pool.escrow0(), 0);
        assertGt(pool.reserve0() * pool.reserve1(), k0, "fees grow k");

        uint256 bal1 = t1.balanceOf(trader);
        vm.prank(trader);
        pool.claim();
        assertEq(t1.balanceOf(trader) - bal1, expectOut);

        // LP exit: receives its pro-rata reserves including the fee
        vm.prank(lp);
        (uint256 a0, uint256 a1) = pool.removeLiquidity(shares, 0, 0);
        assertGt(a0 * a1, (1_000_000e18 - 1e15) * (1_000_000e18 - 1e15), "LP value per share grew");
    }

    function test_publicQuoteBoundsAndDefault() public {
        vm.prank(trader);
        (uint256 b,) = pool.submitSwap(true, 1e18, 0);
        assertEq(pool.publicQuoteOf(b), DEFAULT_FEE, "no quote -> default fee");
        vm.prank(feeSetter);
        pool.submitPublicQuote(150);
        assertEq(pool.publicQuoteOf(b), 150);
        vm.prank(feeSetter);
        vm.expectRevert(EntropyAMM.FeeOutOfBounds.selector);
        pool.submitPublicQuote(MAX_FEE + 1);
    }

    // ------------------------------------------------------------------ override queue and key registration

    function test_overrideQueueValidation() public {
        for (uint256 i; i < 4; ++i) {
            _submitOverride(makeAddr("x"), _dummyCt(i));
        }
        vm.deal(address(this), 1 ether);
        vm.expectRevert(EntropyAMM.OverridesFull.selector);
        pool.submitEncryptedOverride{value: BOND}(_dummyCt(9));
        vm.roll(block.number + 4); // next batch
        uint256[9] memory bad = _dummyCt(1);
        bad[1] = 5; // ephemeral key off Grumpkin
        vm.expectRevert(EntropyAMM.BadCiphertext.selector);
        pool.submitEncryptedOverride{value: BOND}(bad);
        bad = _dummyCt(1);
        bad[4] = FIELD; // non-canonical field element
        vm.expectRevert(EntropyAMM.BadCiphertext.selector);
        pool.submitEncryptedOverride{value: BOND}(bad);
    }

    function test_settleRejectsWrongQueue() public {
        _seedLiquidity(1e24, 1e24);
        uint256 b = _submitOverride(makeAddr("x"), _dummyCt(1));
        vm.prank(trader);
        pool.submitSwap(true, 1e18, 0);
        _closeAndRandomise(b, 3);
        uint16 eff = _coordinatorFee(b, 30);
        uint256[36] memory q = _ov(b);
        q[5] ^= 1; // tamper one ciphertext field
        vm.expectRevert(EntropyAMM.OverridesMismatch.selector);
        pool.settleBatch(b, eff, bytes32(0), q, abi.encode(uint16(30), SECRET));
        q = _ov(b);
        q[9] = 1; // claim an extra (unsubmitted) slot
        vm.expectRevert(EntropyAMM.OverridesMismatch.selector);
        pool.settleBatch(b, eff, bytes32(0), q, abi.encode(uint16(30), SECRET));
        pool.settleBatch(b, eff, bytes32(uint256(77)), _ov(b), abi.encode(uint16(30), SECRET));
        assertEq(pool.keyState(), bytes32(uint256(77)), "key state advances on settlement");
    }

    function test_registerFeeSetterKeyOnce() public {
        vm.expectRevert(EntropyAMM.NotFeeSetter.selector);
        pool.registerFeeSetterKey(1, G_Y, bytes32(uint256(5)));
        vm.prank(feeSetter);
        vm.expectRevert(EntropyAMM.BadParams.selector);
        pool.registerFeeSetterKey(1, 5, bytes32(uint256(5))); // off curve
        vm.prank(feeSetter);
        pool.registerFeeSetterKey(1, G_Y, bytes32(uint256(5)));
        assertEq(pool.keyState(), bytes32(uint256(5)));
        vm.prank(feeSetter);
        vm.expectRevert(EntropyAMM.AlreadyRegistered.selector);
        pool.registerFeeSetterKey(1, G_Y, bytes32(uint256(6)));
    }

    // ------------------------------------------------------------------ liveness: funds can never be trapped

    function test_fallback_coordinatorOffline_refundsEverything() public {
        _seedLiquidity(1e24, 1e24);
        vm.prank(trader);
        (uint256 b,) = pool.submitSwap(true, 5e18, 0);
        vm.prank(trader);
        pool.submitSwap(false, 7e18, 0);
        _closeAndRandomise(b, 1);
        verifier.setRejectAll(true); // coordinator offline / proofs invalid
        uint16 eff = _coordinatorFee(b, 30);
        vm.expectRevert(EntropyAMM.InvalidProof.selector);
        pool.settleBatch(b, eff, bytes32(0), _ov(b), abi.encode(uint16(30), SECRET));

        vm.expectRevert(EntropyAMM.TimeoutNotReached.selector);
        pool.fallbackSettle(b);
        vm.roll(pool.batchEnd(b) + pool.SETTLEMENT_TIMEOUT() + 1);
        uint256 b0 = t0.balanceOf(trader);
        uint256 b1 = t1.balanceOf(trader);
        vm.prank(makeAddr("keeper"));
        pool.fallbackSettle(b);
        vm.prank(trader);
        pool.claim();
        assertEq(t0.balanceOf(trader) - b0, 5e18);
        assertEq(t1.balanceOf(trader) - b1, 7e18);
        assertEq(pool.escrow0() + pool.escrow1(), 0);
        assertEq(pool.nextToSettle(), b + 1);
    }

    /// VRF offline: closing reverts and leaves the batch open (retryable); the refund path still works.
    function test_fallback_vrfOffline_closeRevertsRefundStillWorks() public {
        _seedLiquidity(1e24, 1e24);
        vrf.setOffline(true);
        vm.prank(trader);
        (uint256 b,) = pool.submitSwap(true, 3e18, 0);
        vm.roll(pool.batchEnd(b));
        vm.expectRevert(bytes("vrf offline"));
        pool.closeBatch(b); // provider reverts, so closing reverts atomically
        (,,, bool closed,,,,,,,) = pool.batches(b);
        assertFalse(closed, "batch stays open for a retry");
        vm.roll(pool.batchEnd(b) + pool.SETTLEMENT_TIMEOUT() + 1);
        pool.fallbackSettle(b);
        assertEq(pool.claimable0(trader), 3e18);
    }

    function test_fallback_neverClosed() public {
        vm.prank(trader);
        (uint256 b,) = pool.submitSwap(true, 2e18, 0); // empty pool, nobody ever closes
        vm.roll(pool.batchEnd(b) + pool.SETTLEMENT_TIMEOUT() + 1);
        pool.fallbackSettle(b);
        assertEq(pool.claimable0(trader), 2e18);
    }

    // ------------------------------------------------------------------ access control and ordering

    function test_onlyVRFCanFulfil() public {
        vm.prank(trader);
        (uint256 b,) = pool.submitSwap(true, 1e18, 0);
        vm.roll(pool.batchEnd(b));
        pool.closeBatch(b);
        vm.expectRevert(EntropyAMM.NotVRF.selector);
        pool.fulfillRandomness(b, 5);
    }

    function test_onlyFeeSetterQuotes() public {
        vm.expectRevert(EntropyAMM.NotFeeSetter.selector);
        pool.submitPublicQuote(30);
    }

    function test_cannotCloseEarlyOrTwice() public {
        vm.prank(trader);
        (uint256 b,) = pool.submitSwap(true, 1e18, 0);
        vm.expectRevert(EntropyAMM.BatchNotOver.selector);
        pool.closeBatch(b);
        vm.roll(pool.batchEnd(b));
        pool.closeBatch(b);
        vm.expectRevert(EntropyAMM.AlreadyClosed.selector);
        pool.closeBatch(b);
    }

    function test_settleInOrderOnly() public {
        _seedLiquidity(1e24, 1e24);
        vm.prank(trader);
        (uint256 b1,) = pool.submitSwap(true, 1e18, 0);
        vm.roll(pool.batchEnd(b1));
        vm.prank(trader);
        (uint256 b2,) = pool.submitSwap(true, 1e18, 0);
        assertEq(b2, b1 + 1);
        pool.closeBatch(b1);
        _closeAndRandomise(b2, 9);
        vm.expectRevert(EntropyAMM.OutOfOrder.selector);
        pool.settleBatch(b2, 30, bytes32(0), _ov(b2), abi.encode(uint16(30), SECRET));
    }

    function test_feeOutOfBoundsRejected() public {
        _seedLiquidity(1e24, 1e24);
        vm.prank(trader);
        (uint256 b,) = pool.submitSwap(true, 1e18, 0);
        _closeAndRandomise(b, 3);
        vm.expectRevert(EntropyAMM.FeeOutOfBounds.selector);
        pool.settleBatch(b, MAX_FEE + 1, bytes32(0), _ov(b), "");
    }

    function test_slippageRefundsSingleSwapNotBatch() public {
        _seedLiquidity(1e24, 1e24);
        vm.prank(trader);
        (uint256 b,) = pool.submitSwap(true, 1e18, 1e30); // impossible minOut
        vm.prank(trader);
        pool.submitSwap(true, 1e18, 0);
        _closeAndRandomise(b, 4);
        _settle(b, 30);
        assertEq(pool.claimable0(trader), 1e18, "first swap refunded");
        assertGt(pool.claimable1(trader), 0, "second swap executed");
    }

    function test_batchCapBoundsSettlementGas() public {
        _seedLiquidity(1e24, 1e24);
        for (uint256 i; i < pool.MAX_SWAPS_PER_BATCH(); ++i) {
            vm.prank(trader);
            pool.submitSwap(true, 1e15, 0);
        }
        vm.prank(trader);
        vm.expectRevert(EntropyAMM.BatchFull.selector);
        pool.submitSwap(true, 1e15, 0);
    }

    // ------------------------------------------------------------------ v2: anti-DoS bond and committee quorum

    /// Exhausting the 4-slot queue costs the griefer exactly MAX_OVERRIDES * BOND per batch, all of it accrued
    /// to the treasury; without the bond the submission reverts; the fee setter is then locked out of that batch.
    function test_queueStuffingRequiresBond() public {
        address griefer = makeAddr("griefer");
        vm.deal(griefer, 1 ether);
        vm.prank(griefer);
        vm.expectRevert(EntropyAMM.BadBond.selector);
        pool.submitEncryptedOverride(_dummyCt(0));
        vm.prank(griefer);
        vm.expectRevert(EntropyAMM.BadBond.selector);
        pool.submitEncryptedOverride{value: BOND - 1}(_dummyCt(0));
        uint256 before = griefer.balance;
        for (uint256 i; i < pool.MAX_OVERRIDES(); ++i) {
            vm.prank(griefer);
            pool.submitEncryptedOverride{value: BOND}(_dummyCt(i));
        }
        uint256 cost = before - griefer.balance;
        console2.log("griefing cost to exhaust the queue for one batch (wei)", cost);
        assertEq(cost, pool.MAX_OVERRIDES() * BOND, "exact griefing cost");
        assertEq(pool.treasuryAccrued(), cost);
        assertEq(address(pool).balance, cost);
        vm.deal(feeSetter, 1 ether);
        vm.prank(feeSetter);
        vm.expectRevert(EntropyAMM.OverridesFull.selector);
        pool.submitEncryptedOverride{value: BOND}(_dummyCt(99));
        // treasury withdrawal
        vm.expectRevert(EntropyAMM.NotTreasury.selector);
        pool.withdrawTreasury();
        vm.prank(treasury);
        pool.withdrawTreasury();
        assertEq(treasury.balance, cost);
        assertEq(pool.treasuryAccrued(), 0);
    }

    function test_noiseCommitRulesAndCanonicalSubset() public {
        vm.prank(trader);
        (uint256 b,) = pool.submitSwap(true, 1e18, 0);
        vm.expectRevert(EntropyAMM.NotCommitteeMember.selector);
        pool.commitNoiseShare(b, 1, bytes32(uint256(5)));
        vm.prank(member3);
        pool.commitNoiseShare(b, 3, bytes32(uint256(33)));
        vm.expectRevert(EntropyAMM.NoQuorum.selector);
        pool.subsetOf(b);
        vm.prank(member1);
        pool.commitNoiseShare(b, 1, bytes32(uint256(11)));
        (uint8 subset, bytes32 ca, bytes32 cb) = pool.subsetOf(b);
        assertEq(subset, 1, "members {1,3}");
        assertEq(ca, bytes32(uint256(11)));
        assertEq(cb, bytes32(uint256(33)));
        vm.prank(member2);
        vm.expectRevert(EntropyAMM.SubsetFixed.selector); // a third member cannot change the subset
        pool.commitNoiseShare(b, 2, bytes32(uint256(22)));
        vm.roll(pool.batchEnd(b));
        pool.closeBatch(b);
        vm.prank(member2);
        vm.expectRevert(EntropyAMM.AlreadyClosed.selector);
        pool.commitNoiseShare(b, 2, bytes32(uint256(22)));
    }

    function test_settleRequiresQuorum() public {
        _seedLiquidity(1e24, 1e24);
        vm.prank(trader);
        (uint256 b,) = pool.submitSwap(true, 1e18, 0);
        vm.prank(member1);
        pool.commitNoiseShare(b, 1, bytes32(uint256(11))); // only one member committed
        vm.roll(pool.batchEnd(b));
        pool.closeBatch(b);
        vrf.fulfill(pool, b, 5);
        vm.expectRevert(EntropyAMM.NoQuorum.selector);
        pool.settleBatch(b, 30, bytes32(0), _ov(b), abi.encode(uint16(30), SECRET));
        vm.roll(pool.batchEnd(b) + pool.SETTLEMENT_TIMEOUT() + 1);
        pool.fallbackSettle(b); // liveness: refund path still works
        assertEq(pool.claimable0(trader), 1e18);
    }

    // ------------------------------------------------------------------ JIT-LP fix (MATH_SPEC section 11.4)

    /// An LP that adds liquidity after the batch closed (right before settleBatch) earns 0 of the batch's fees; the
    /// incumbent present before the batch owns every non-locked share at settlement, i.e. 100% of the fees
    /// (MINIMUM_LIQUIDITY = 1000 wei of shares are burned to 0xdead at pool creation).
    function test_jitLpCannotSnipeClosingBatchFees() public {
        (uint256 incShares,) = _seedLiquidityRet(1e24, 1e24);
        vm.prank(trader);
        (uint256 b,) = pool.submitSwap(true, 1e22, 0);
        _closeAndRandomise(b, 0xFEE);

        address jit = makeAddr("jit");
        uint256 depositId = _jitDepositBeforeSettle(jit);

        uint256 tsAtSettle = pool.totalSupply();
        uint256 r0Before = pool.reserve0();
        uint16 eff = _settle(b, 30);
        assertEq(incShares + pool.MINIMUM_LIQUIDITY(), tsAtSettle, "incumbent owns 100% of fee-eligible shares");
        assertEq(pool.reserve0() - r0Before, 1e22, "whole input, fee included, accrues to reserves");

        _assertJitEarnsZero(jit, depositId);
        _assertIncumbentGetsFee(incShares, eff);
    }

    function _jitDepositBeforeSettle(address jit) internal returns (uint256 depositId) {
        _fund(jit, 1e30);
        vm.prank(jit);
        uint256 jitShares;
        (jitShares, depositId) = pool.addLiquidity(1e24, 1e24, 0);
        assertEq(jitShares, 0, "JIT liquidity must not mint before the batch settles");
        assertGt(depositId, 0);
        vm.expectRevert(EntropyAMM.DepositNotActive.selector);
        pool.activateDeposit(depositId);
    }

    /// JIT activates after settlement at post-settlement reserves, then exits: gets back exactly its deposit.
    function _assertJitEarnsZero(address jit, uint256 depositId) internal {
        pool.activateDeposit(depositId);
        uint256 s = pool.balanceOf(jit);
        assertGt(s, 0);
        vm.prank(jit);
        (uint256 o0, uint256 o1) = pool.removeLiquidity(s, 0, 0);
        uint256 back0 = o0 + pool.claimable0(jit);
        uint256 back1 = o1 + pool.claimable1(jit);
        assertLe(back0, 1e24);
        assertLe(back1, 1e24);
        assertApproxEqAbs(back0, 1e24, 2, "JIT earned 0 fees (token0)");
        assertApproxEqAbs(back1, 1e24, 2, "JIT earned 0 fees (token1)");
    }

    /// Incumbent exits holding (1e24 + 1e22) token0 and (1e24 - feeOut) token1 (up to dust): it kept
    /// (noFeeOut - feeOut) > 0 more token1 than a zero-fee pool would have.
    function _assertIncumbentGetsFee(uint256 incShares, uint16 eff) internal {
        vm.prank(lp);
        (uint256 i0, uint256 i1) = pool.removeLiquidity(incShares, 0, 0);
        uint256 noFeeOut = pool.getAmountOut(1e22, 1e24, 1e24, 0);
        uint256 feeOut = pool.getAmountOut(1e22, 1e24, 1e24, eff);
        assertApproxEqAbs(i0, 1e24 + 1e22, 1e9);
        assertApproxEqAbs(i1, 1e24 - feeOut, 1e9);
        assertGt(noFeeOut - feeOut, 0);
    }

    function test_pendingDepositRules() public {
        _seedLiquidity(1e24, 1e24);
        vm.prank(trader);
        (uint256 b,) = pool.submitSwap(true, 1e18, 0); // batch open: deposits now queue
        address late = makeAddr("late");
        _fund(late, 1e30);
        vm.prank(late);
        (, uint256 id) = pool.addLiquidity(5e23, 7e23, 0);
        (address owner,,, uint64 afterBatch,) = pool.pendingDeposits(id);
        assertEq(owner, late);
        assertEq(afterBatch, b);
        assertEq(pool.pending0(), 5e23);
        _closeAndRandomise(b, 5);
        _settle(b, 30);
        pool.activateDeposit(id); // permissionless
        assertGt(pool.balanceOf(late), 0);
        assertEq(pool.pending0() + pool.pending1(), 0);
        assertGt(pool.claimable1(late), 0, "excess token1 refunded at the post-settlement ratio");
        vm.expectRevert(EntropyAMM.BadParams.selector);
        pool.activateDeposit(id);
    }

    function test_pendingDepositSurvivesTimeoutPath() public {
        _seedLiquidity(1e24, 1e24);
        vm.prank(trader);
        (uint256 b,) = pool.submitSwap(true, 1e18, 0);
        address late = makeAddr("late");
        _fund(late, 1e30);
        vm.prank(late);
        (, uint256 id) = pool.addLiquidity(1e22, 1e22, type(uint128).max); // impossible minShares
        vm.roll(pool.batchEnd(b) + pool.SETTLEMENT_TIMEOUT() + 1);
        pool.fallbackSettle(b);
        pool.activateDeposit(id);
        assertEq(pool.balanceOf(late), 0);
        assertEq(pool.claimable0(late), 1e22, "unmet minShares refunds everything");
        assertEq(pool.claimable1(late), 1e22);
    }

    // ------------------------------------------------------------------ why the perturbation must stay secret

    /// @notice The directive's literal design (eta derived from the PUBLIC VRF word alone) lets anyone recover the
    ///         base fee as effective - eta whenever the result is not clipped, i.e. the noise hides nothing. With the
    ///         committed-secret seed, the same attack recovers the base fee only by chance (~1/(2 sigma + 1)).
    function test_literalPublicPerturbationLeaksBaseFee() public pure {
        uint256 leakedPublic;
        uint256 leakedSecret;
        uint256 N = 2000;
        for (uint256 i; i < N; ++i) {
            uint256 word = uint256(keccak256(abi.encode("vrf", i)));
            uint16 base = uint16(20 + (i % 100));
            uint16 effPublic = PerturbationLib.perturbedFee(base, word, SIGMA, MIN_FEE, MAX_FEE);
            uint16 effSecret = PerturbationLib.perturbedFee(base, PerturbationLib.seed(word, SECRET), SIGMA, MIN_FEE, MAX_FEE);
            // attacker knows the public word, not the secret
            if (int256(uint256(effPublic)) - PerturbationLib.eta(word, SIGMA) == int256(uint256(base))) ++leakedPublic;
            if (int256(uint256(effSecret)) - PerturbationLib.eta(word, SIGMA) == int256(uint256(base))) ++leakedSecret;
        }
        assertEq(leakedPublic, N, "public-word design leaks every base fee");
        assertLt(leakedSecret, N / 10, "secret-seeded design leaks only by chance");
    }

    // ------------------------------------------------------------------ gas benchmarks (also in forge --gas-report)

    function test_gas_settlementBySize() public {
        uint256[4] memory sizes = [uint256(1), 8, 32, 64];
        for (uint256 j; j < sizes.length; ++j) {
            setUp();
            _seedLiquidity(1e24, 1e24);
            uint256 b;
            for (uint256 i; i < sizes[j]; ++i) {
                address tr = address(uint160(0xA000 + i)); // distinct traders: cold claimable slots (realistic)
                _fund(tr, 1e24);
                vm.prank(tr);
                (b,) = pool.submitSwap(i % 2 == 0, 1e18, 0);
            }
            _submitOverride(feeSetter, _dummyCt(j));
            _closeAndRandomise(b, 77);
            uint16 eff = _coordinatorFee(b, 30);
            bytes memory proof = abi.encode(uint16(30), SECRET);
            uint256[36] memory q = _ov(b);
            uint256 g = gasleft();
            pool.settleBatch(b, eff, bytes32(0), q, proof);
            console2.log("settleBatch gas (distinct traders), swaps =", sizes[j], g - gasleft());
        }
    }

    function test_gas_perAction() public {
        _seedLiquidity(1e24, 1e24);
        vm.prank(trader);
        pool.submitSwap(true, 1e18, 0); // opens the batch (first-touch costs excluded below)
        vm.startPrank(trader);
        uint256 g = gasleft();
        pool.submitSwap(true, 1e18, 0);
        console2.log("submitSwap gas (warm batch)", g - gasleft());
        uint256[9] memory ct = _dummyCt(7);
        vm.deal(trader, 1 ether);
        g = gasleft();
        pool.submitEncryptedOverride{value: BOND}(ct);
        console2.log("submitEncryptedOverride gas (9-field ciphertext, first slot)", g - gasleft());
        vm.stopPrank();
    }
}
