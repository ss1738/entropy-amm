// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import {Test} from "forge-std/Test.sol";
import {EntropyAMM} from "../src/EntropyAMM.sol";
import {IERC20} from "../src/interfaces/IERC20.sol";
import {IVRFProvider} from "../src/interfaces/IVRFProvider.sol";
import {IBatchVerifier} from "../src/interfaces/IBatchVerifier.sol";
import {PerturbationLib} from "../src/libraries/PerturbationLib.sol";
import {MockERC20, MockVRF, ReferenceBatchVerifier} from "./mocks/Mocks.sol";

/// @dev Shared fixture. Fee parameters are illustrative, not derived from data: default 30 bps, bounds [1, 200],
///      sigmaMax 14 bps (uniform half-width; std ~8.1 bps, about the sim's sigma = 0.13 relative to its Nash fee
///      0.50, scaled to a 30 bps Nash fee).
abstract contract Fixture is Test {
    EntropyAMM pool;
    MockERC20 t0;
    MockERC20 t1;
    MockVRF vrf;
    ReferenceBatchVerifier verifier;
    bytes32 constant SECRET = keccak256("coordinator secret");
    address feeSetter = makeAddr("feeSetter");
    address lp = makeAddr("lp");
    address trader = makeAddr("trader");
    uint16 constant MIN_FEE = 1;
    uint16 constant MAX_FEE = 200;
    uint16 constant SIGMA = 14;
    uint16 constant DEFAULT_FEE = 30;
    uint256 constant BOND = 0.001 ether;
    address member1 = makeAddr("member1");
    address member2 = makeAddr("member2");
    address member3 = makeAddr("member3");
    address treasury = makeAddr("treasury");

    function setUp() public virtual {
        vm.roll(1000);
        t0 = new MockERC20("T0");
        t1 = new MockERC20("T1");
        vrf = new MockVRF();
        verifier = new ReferenceBatchVerifier();
        pool = new EntropyAMM(
            EntropyAMM.Params({
                token0: IERC20(address(t0)),
                token1: IERC20(address(t1)),
                vrf: IVRFProvider(address(vrf)),
                verifier: IBatchVerifier(address(verifier)),
                feeSetter: feeSetter,
                secretCommitment: keccak256(abi.encode(SECRET)),
                coordPkX: 0,
                coordPkY: 0,
                minFeeBps: MIN_FEE,
                maxFeeBps: MAX_FEE,
                sigmaMaxBps: SIGMA,
                defaultFeeBps: DEFAULT_FEE,
                pkShares: [uint256(0), 0, 0, 0, 0, 0],
                committee: [member1, member2, member3],
                overrideBond: BOND,
                treasury: treasury
            })
        );
        _fund(lp, 1e30);
        _fund(trader, 1e30);
        for (uint256 i; i < 32; ++i) {
            // setUp() is re-run inside loops (gas benchmarks): batch ids restart at 1 with each fresh pool
            delete ovQueue[i];
            delete ovCount[i];
        }
    }

    // ------------------------------------------------------------------ override queue bookkeeping (mock-verifier tests)

    uint256 constant FIELD = 21888242871839275222246405745257275088548364400416034343698204186575808495617;
    uint256 constant G_Y = 17631683881184975370165255887551781615748388533673675138860; // Grumpkin generator y (x = 1)
    mapping(uint256 => uint256[36]) internal ovQueue;
    mapping(uint256 => uint256) internal ovCount;

    /// @dev Structurally valid ciphertext (on-curve ephemeral key, canonical fields) with an arbitrary payload.
    function _dummyCt(uint256 seed) internal pure returns (uint256[9] memory ct) {
        ct[0] = 1;
        ct[1] = G_Y;
        for (uint256 j = 2; j < 9; ++j) {
            ct[j] = uint256(keccak256(abi.encode(seed, j))) % FIELD;
        }
    }

    function _submitOverride(address who, uint256[9] memory ct) internal returns (uint256 b) {
        vm.deal(who, who.balance + BOND);
        vm.prank(who);
        b = pool.submitEncryptedOverride{value: BOND}(ct);
        uint256 n = ovCount[b]++;
        for (uint256 j; j < 9; ++j) {
            ovQueue[b][n * 9 + j] = ct[j];
        }
    }

    function _ov(uint256 b) internal view returns (uint256[36] memory) {
        return ovQueue[b];
    }

    function _fund(address who, uint256 amt) internal {
        t0.mint(who, amt);
        t1.mint(who, amt);
        vm.startPrank(who);
        t0.approve(address(pool), type(uint256).max);
        t1.approve(address(pool), type(uint256).max);
        vm.stopPrank();
    }

    function _seedLiquidityRet(uint256 a0, uint256 a1) internal returns (uint256 shares, uint256 depositId) {
        vm.prank(lp);
        (shares, depositId) = pool.addLiquidity(a0, a1, 0);
    }

    function _seedLiquidity(uint256 a0, uint256 a1) internal returns (uint256 shares) {
        vm.prank(lp);
        (shares,) = pool.addLiquidity(a0, a1, 0);
    }

    /// @dev Off-chain coordinator: effective fee from the base fee, the VRF word and the secret.
    function _coordinatorFee(uint256 batchId, uint16 base) internal view returns (uint16) {
        (,,,,,,,,,, uint256 word) = pool.batches(batchId);
        return PerturbationLib.perturbedFee(base, PerturbationLib.seed(word, SECRET), SIGMA, MIN_FEE, MAX_FEE);
    }

    /// @dev Members 1 and 2 commit noise shares (subset {1,2}) before the batch closes, as the protocol requires.
    function _commitNoise(uint256 batchId) internal {
        vm.prank(member1);
        pool.commitNoiseShare(batchId, 1, bytes32(uint256(keccak256(abi.encode("r1", batchId))) % FIELD));
        vm.prank(member2);
        pool.commitNoiseShare(batchId, 2, bytes32(uint256(keccak256(abi.encode("r2", batchId))) % FIELD));
    }

    function _closeAndRandomise(uint256 batchId, uint256 word) internal {
        vm.roll(pool.batchEnd(batchId));
        _commitNoise(batchId);
        pool.closeBatch(batchId);
        vrf.fulfill(pool, batchId, word);
    }

    function _settle(uint256 batchId, uint16 base) internal returns (uint16 eff) {
        eff = _coordinatorFee(batchId, base);
        pool.settleBatch(batchId, eff, bytes32(0), _ov(batchId), abi.encode(base, SECRET));
    }
}
