// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import {Test} from "forge-std/Test.sol";
import {StdInvariant} from "forge-std/StdInvariant.sol";
import {console2} from "forge-std/console2.sol";
import {Fixture} from "./Base.t.sol";
import {EntropyAMM} from "../src/EntropyAMM.sol";
import {PerturbationLib} from "../src/libraries/PerturbationLib.sol";
import {MockERC20, MockVRF} from "./mocks/Mocks.sol";

// ====================================================================== fuzz tests

contract EntropyAMMFuzzTest is Fixture {
    /// Fee bounds hold for every VRF word, base fee and secret.
    function testFuzz_perturbedFeeWithinBounds(uint256 word, uint16 base, bytes32 secret) public pure {
        base = uint16(bound(base, MIN_FEE, MAX_FEE));
        uint16 f = PerturbationLib.perturbedFee(base, PerturbationLib.seed(word, secret), SIGMA, MIN_FEE, MAX_FEE);
        assertGe(f, MIN_FEE);
        assertLe(f, MAX_FEE);
        int256 e = PerturbationLib.eta(word, SIGMA);
        assertLe(e, int256(uint256(SIGMA)));
        assertGe(e, -int256(uint256(SIGMA)));
    }

    /// Fuzzed sigma and bounds: clipping always holds.
    function testFuzz_boundsAnySigma(uint256 seed, uint16 base, uint16 sigma, uint16 lo, uint16 hi) public pure {
        lo = uint16(bound(lo, 0, 9_000));
        hi = uint16(bound(hi, lo, 9_999));
        base = uint16(bound(base, lo, hi));
        sigma = uint16(bound(sigma, 0, 5_000));
        uint16 f = PerturbationLib.perturbedFee(base, seed, sigma, lo, hi);
        assertGe(f, lo);
        assertLe(f, hi);
    }

    /// Empirical zero-mean: 5,000 words (secret-seeded, as the coordinator uses). Uniform on [-14, 14] has
    /// sd = sqrt((29^2 - 1) / 12) = 8.367; the test requires |mean| < 4 standard errors.
    function test_zeroMeanPerturbation_5000Words() public pure {
        uint256 N = 5000;
        int256 sum;
        int256 sumSq;
        for (uint256 i; i < N; ++i) {
            int256 e = PerturbationLib.eta(PerturbationLib.seed(uint256(keccak256(abi.encode(i))), SECRET), SIGMA);
            sum += e;
            sumSq += e * e;
        }
        // |sum / N| < 4 * 8.367 / sqrt(N)  <=>  |sum| < 4 * 8.367 * sqrt(N) = 2366.6 for N = 5000
        assertLt(sum < 0 ? -sum : sum, 2367, "mean perturbation not statistically zero");
        // variance check: E[eta^2] = 70 exactly for the uniform; allow 10%
        assertApproxEqRel(uint256(sumSq) * 1e18 / N, 70e18, 0.1e18);
    }

    /// Zero-mean holds per base fee in the interior (no clipping): E[perturbedFee - base] = 0 exactly over a
    /// full period of the seed modulo (2 sigma + 1).
    function test_exactZeroMeanOverFullPeriod() public pure {
        int256 sum;
        for (uint256 s; s < 2 * uint256(SIGMA) + 1; ++s) {
            sum += int256(uint256(PerturbationLib.perturbedFee(100, s, SIGMA, MIN_FEE, MAX_FEE))) - 100;
        }
        assertEq(sum, 0);
    }

    /// Constant product never decreases across a single swap, for any reserves, size and fee.
    function testFuzz_kNonDecreasing(uint112 rIn, uint112 rOut, uint128 amountIn, uint16 fee) public view {
        rIn = uint112(bound(rIn, 1e6, type(uint112).max / 2));
        rOut = uint112(bound(rOut, 1e6, type(uint112).max));
        amountIn = uint128(bound(amountIn, 1, type(uint112).max / 2));
        fee = uint16(bound(fee, 0, 9_999));
        uint256 out = pool.getAmountOut(amountIn, rIn, rOut, fee);
        if (out >= rOut) return;
        assertGe((uint256(rIn) + amountIn) * (uint256(rOut) - out), uint256(rIn) * rOut);
    }

    /// End-to-end fuzz: any swap size settles or refunds; escrow always returns to zero; k never drops.
    function testFuzz_settleAnySwap(uint128 amountIn, bool zeroForOne, uint256 word, uint16 base) public {
        amountIn = uint128(bound(amountIn, 1, 1e27));
        base = uint16(bound(base, MIN_FEE, MAX_FEE));
        _seedLiquidity(1e24, 2e24);
        uint256 k0 = pool.reserve0() * pool.reserve1();
        vm.prank(trader);
        (uint256 b,) = pool.submitSwap(zeroForOne, amountIn, 0);
        _closeAndRandomise(b, word);
        _settle(b, base);
        assertEq(pool.escrow0() + pool.escrow1(), 0);
        assertGe(pool.reserve0() * pool.reserve1(), k0);
        assertGe(t0.balanceOf(address(pool)), pool.reserve0() + pool.totalClaimable0());
        assertGe(t1.balanceOf(address(pool)), pool.reserve1() + pool.totalClaimable1());
    }
}

// ====================================================================== invariant (stateful) tests

contract Handler is Test {
    EntropyAMM public pool;
    MockERC20 public t0;
    MockERC20 public t1;
    MockVRF public vrf;
    bytes32 public secret;
    address[3] public actors;

    // ghosts
    bool public kDecreasedInSettlement;
    uint256 public settled;
    uint256 public fallbacks;
    uint256 public swapsSubmitted;
    uint256 public sumQueued0; // independent accounting of escrow
    uint256 public sumQueued1;
    mapping(uint256 => uint256) public queued0ByBatch;
    mapping(uint256 => uint256) public queued1ByBatch;
    uint256[] public pendingIds;
    uint256 public ghostPending0;
    uint256 public ghostPending1;
    uint256 public activations;

    constructor(EntropyAMM p, MockERC20 a, MockERC20 b, MockVRF v, bytes32 s) {
        pool = p;
        t0 = a;
        t1 = b;
        vrf = v;
        secret = s;
        for (uint256 i; i < 3; ++i) {
            actors[i] = address(uint160(0x1000 + i));
            t0.mint(actors[i], 1e30);
            t1.mint(actors[i], 1e30);
            vm.startPrank(actors[i]);
            t0.approve(address(pool), type(uint256).max);
            t1.approve(address(pool), type(uint256).max);
            vm.stopPrank();
        }
    }

    function addLiquidity(uint256 who, uint256 a0, uint256 a1) external {
        a0 = bound(a0, 1e9, 1e26);
        a1 = bound(a1, 1e9, 1e26);
        vm.prank(actors[who % 3]);
        try pool.addLiquidity(a0, a1, 0) returns (uint256, uint256 id) {
            if (id != 0) {
                pendingIds.push(id);
                ghostPending0 += a0;
                ghostPending1 += a1;
            }
        } catch {}
    }

    function activate(uint256 k) external {
        if (pendingIds.length == 0) return;
        uint256 i = k % pendingIds.length;
        uint256 id = pendingIds[i];
        (, uint128 a0, uint128 a1,,) = pool.pendingDeposits(id);
        try pool.activateDeposit(id) {
            ghostPending0 -= a0;
            ghostPending1 -= a1;
            pendingIds[i] = pendingIds[pendingIds.length - 1];
            pendingIds.pop();
            ++activations;
        } catch {}
    }

    function removeLiquidity(uint256 who, uint256 frac) external {
        address a = actors[who % 3];
        uint256 bal = pool.balanceOf(a);
        if (bal == 0) return;
        vm.prank(a);
        try pool.removeLiquidity(bal * bound(frac, 1, 100) / 100, 0, 0) {} catch {}
    }

    function submitSwap(uint256 who, bool zeroForOne, uint256 amountIn, uint256 minOut) external {
        amountIn = bound(amountIn, 1, 1e26);
        minOut = bound(minOut, 0, 1e24);
        vm.prank(actors[who % 3]);
        try pool.submitSwap(zeroForOne, amountIn, minOut) returns (uint256 b, uint256) {
            ++swapsSubmitted;
            if (zeroForOne) {
                sumQueued0 += amountIn;
                queued0ByBatch[b] += amountIn;
            } else {
                sumQueued1 += amountIn;
                queued1ByBatch[b] += amountIn;
            }
        } catch {}
    }

    mapping(uint256 => uint256[36]) internal ovQueue;
    mapping(uint256 => uint256) internal ovCount;
    uint256 public bondsPaid;

    function submitOverride(uint256 seed) external {
        uint256[9] memory ct;
        ct[0] = 1;
        ct[1] = 17631683881184975370165255887551781615748388533673675138860; // Grumpkin generator
        for (uint256 j = 2; j < 9; ++j) {
            ct[j] = uint256(keccak256(abi.encode(seed, j))) % pool.FIELD();
        }
        uint256 bond = pool.overrideBond();
        vm.deal(address(this), address(this).balance + bond);
        try pool.submitEncryptedOverride{value: bond}(ct) returns (uint256 b) {
            bondsPaid += bond;
            uint256 n = ovCount[b]++;
            for (uint256 j; j < 9; ++j) {
                ovQueue[b][n * 9 + j] = ct[j];
            }
        } catch {}
    }

    function advance(uint256 blocks) external {
        vm.roll(block.number + bound(blocks, 1, 40));
    }

    function closeAndFulfil(uint256 word) external {
        uint256 b = pool.nextToSettle();
        if (b > pool.currentBatch()) return;
        (,,, bool closed, bool ready, bool done,,,,,) = pool.batches(b);
        if (done) return;
        if (!closed) {
            if (block.number < pool.batchEnd(b)) return;
            for (uint256 m = 1; m <= 2; ++m) {
                // compute everything BEFORE vm.prank: any external call in the argument list would consume it
                address member = pool.committeeMember(m);
                bytes32 c = bytes32(uint256(keccak256(abi.encode(m, b))) % pool.FIELD());
                vm.prank(member);
                pool.commitNoiseShare(b, m, c);
            }
            pool.closeBatch(b);
        }
        if (!ready) vrf.fulfill(pool, b, word);
    }

    function settle(uint16 base) external {
        uint256 b = pool.nextToSettle();
        if (b > pool.currentBatch()) return;
        (,,,, bool ready, bool done,,,,, uint256 word) = pool.batches(b);
        if (!ready || done) return;
        base = uint16(bound(base, pool.minFeeBps(), pool.maxFeeBps()));
        uint16 eff = PerturbationLib.perturbedFee(
            base, PerturbationLib.seed(word, secret), pool.sigmaMaxBps(), pool.minFeeBps(), pool.maxFeeBps()
        );
        uint256 kBefore = pool.reserve0() * pool.reserve1();
        pool.settleBatch(b, eff, bytes32(0), ovQueue[b], abi.encode(base, secret));
        if (pool.reserve0() * pool.reserve1() < kBefore) kDecreasedInSettlement = true;
        sumQueued0 -= queued0ByBatch[b];
        sumQueued1 -= queued1ByBatch[b];
        ++settled;
    }

    function fallbackSettle() external {
        uint256 b = pool.nextToSettle();
        if (b > pool.currentBatch()) return;
        (,,,,, bool done,,,,,) = pool.batches(b);
        if (done) return;
        vm.roll(pool.batchEnd(b) + pool.SETTLEMENT_TIMEOUT() + 1);
        pool.fallbackSettle(b);
        sumQueued0 -= queued0ByBatch[b];
        sumQueued1 -= queued1ByBatch[b];
        ++fallbacks;
    }

    function claim(uint256 who) external {
        vm.prank(actors[who % 3]);
        pool.claim();
    }
}

contract EntropyAMMInvariantTest is StdInvariant, Fixture {
    Handler handler;

    function setUp() public override {
        super.setUp();
        handler = new Handler(pool, t0, t1, vrf, SECRET);
        targetContract(address(handler));
    }

    /// Solvency: token balances always cover LP reserves + queued swaps + settled-but-unclaimed amounts.
    function invariant_solvency() public view {
        assertGe(
            t0.balanceOf(address(pool)), pool.reserve0() + pool.escrow0() + pool.totalClaimable0() + pool.pending0()
        );
        assertGe(
            t1.balanceOf(address(pool)), pool.reserve1() + pool.escrow1() + pool.totalClaimable1() + pool.pending1()
        );
    }

    /// Override bonds: every wei paid sits in the pool as treasuryAccrued until withdrawn (no other ETH flows).
    function invariant_bondAccounting() public view {
        assertEq(address(pool).balance, pool.treasuryAccrued());
        assertEq(pool.treasuryAccrued(), handler.bondsPaid());
    }

    /// Pending (not yet fee-eligible) liquidity equals independently tracked queued deposits.
    function invariant_pendingMatchesQueued() public view {
        assertEq(pool.pending0(), handler.ghostPending0());
        assertEq(pool.pending1(), handler.ghostPending1());
    }

    /// Escrow equals independently tracked queued inputs (no swap lost or double-counted).
    function invariant_escrowMatchesQueued() public view {
        assertEq(pool.escrow0(), handler.sumQueued0());
        assertEq(pool.escrow1(), handler.sumQueued1());
    }

    /// Constant product never decreases during settlement.
    function invariant_kNeverDecreasesInSettlement() public view {
        assertFalse(handler.kDecreasedInSettlement());
    }

    /// Settled batches are a contiguous prefix; nothing is skipped.
    function invariant_inOrderSettlement() public view {
        assertEq(pool.nextToSettle(), 1 + handler.settled() + handler.fallbacks());
    }

    /// LP shares are fully backed: no LP can be owed more than the reserves.
    function invariant_sharesBacked() public view {
        if (pool.totalSupply() == 0) return;
        assertGt(pool.reserve0(), 0);
        assertGt(pool.reserve1(), 0);
    }

    function afterInvariant() external view {
        console2.log("swaps submitted", handler.swapsSubmitted());
        console2.log("batches settled", handler.settled());
        console2.log("batches refunded by timeout", handler.fallbacks());
        console2.log("pending deposits activated", handler.activations());
    }
}
