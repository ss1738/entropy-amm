// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import {IERC20} from "./interfaces/IERC20.sol";
import {IVRFProvider, IVRFConsumer} from "./interfaces/IVRFProvider.sol";
import {IBatchVerifier} from "./interfaces/IBatchVerifier.sol";

/// @title EntropyAMM
/// @notice Reference implementation of the Phase 2.6 mechanism (docs/MATH_SPEC.md sections 8-10):
///         constant-product pool + 4-block batched clearing + hidden fee quotes with receipt-free encrypted
///         overrides + VRF-seeded fee perturbation whose realisation stays secret + timeout refunds.
/// @dev Roles. One `feeSetter` per pool is the strategic agent of the simulations (it chooses the fee);
///      passive LPs enter and exit freely. Two competing EntropyAMM pools for one pair are the N = 2 game.
///      Settlement credits outputs and refunds to `claimable` (pull payments), so no token transfer can block
///      a batch from settling and queued funds can always be recovered.
contract EntropyAMM is IVRFConsumer {
    // ------------------------------------------------------------------ LP share token (minimal ERC-20)
    string public constant name = "EntropyAMM LP";
    string public constant symbol = "EAMM-LP";
    uint8 public constant decimals = 18;
    uint256 public totalSupply;
    mapping(address => uint256) public balanceOf;
    mapping(address => mapping(address => uint256)) public allowance;

    event Transfer(address indexed from, address indexed to, uint256 value);
    event Approval(address indexed owner, address indexed spender, uint256 value);

    // ------------------------------------------------------------------ parameters
    uint256 public constant BATCH_BLOCKS = 4;
    uint256 public constant SETTLEMENT_TIMEOUT = 256; // blocks after a batch ends
    uint256 public constant MAX_SWAPS_PER_BATCH = 64; // bounds settlement gas
    uint256 public constant MINIMUM_LIQUIDITY = 1000;
    uint256 public constant BPS = 10_000;

    IERC20 public immutable token0;
    IERC20 public immutable token1;
    IVRFProvider public immutable vrf;
    IBatchVerifier public immutable verifier;
    address public immutable feeSetter;
    bytes32 public immutable secretCommitment; // keccak256(coordinator secret); the secret is never revealed
    uint16 public immutable minFeeBps;
    uint16 public immutable maxFeeBps;
    uint16 public immutable sigmaMaxBps;
    uint16 public immutable defaultFeeBps;

    // ------------------------------------------------------------------ state
    uint256 public reserve0;
    uint256 public reserve1;
    uint256 public escrow0; // queued swap inputs, not yet settled
    uint256 public escrow1;
    uint256 public totalClaimable0; // settled outputs and refunds awaiting claim
    uint256 public totalClaimable1;
    mapping(address => uint256) public claimable0;
    mapping(address => uint256) public claimable1;

    struct Swap {
        address trader;
        bool zeroForOne;
        uint128 amountIn;
        uint128 minAmountOut;
    }

    struct Batch {
        uint64 startBlock;
        uint32 nSwaps;
        uint32 nOverrides;
        bool closed;
        bool randomReady;
        bool done;
        uint16 effectiveFeeBps;
        uint256 randomWord;
        bytes32 quoteCommitment;
        bytes32 overrideAccumulator;
    }

    mapping(uint256 => Batch) public batches;
    mapping(uint256 => mapping(uint256 => Swap)) public swaps;
    uint256 public currentBatch; // id of the newest batch (0 = none yet)
    uint256 public nextToSettle = 1; // batches settle strictly in order

    /// @dev JIT-LP fix (MATH_SPEC section 11.4): liquidity offered while any batch is unsettled is held outside the
    ///      reserves, earns nothing, and becomes shares only after every batch that existed at deposit time settled.
    struct PendingDeposit {
        address owner;
        uint128 amount0;
        uint128 amount1;
        uint64 afterBatch;
        uint128 minShares;
    }

    mapping(uint256 => PendingDeposit) public pendingDeposits;
    uint256 public nextDepositId = 1;
    uint256 public pending0;
    uint256 public pending1;

    uint256 private _lock = 1;

    event SwapSubmitted(uint256 indexed batchId, uint256 index, address indexed trader, bool zeroForOne, uint256 amountIn, uint256 minAmountOut);
    event QuoteCommitted(uint256 indexed batchId, bytes32 commitment);
    event QuoteRevealed(uint256 indexed batchId, uint16 feeBps);
    event OverrideSubmitted(uint256 indexed batchId, uint256 index, bytes32 accumulator, bytes ciphertext);
    event BatchClosed(uint256 indexed batchId, bool vrfRequested);
    event RandomnessFulfilled(uint256 indexed batchId, uint256 randomWord);
    event BatchSettled(uint256 indexed batchId, uint16 effectiveFeeBps, uint256 executed, uint256 refunded);
    event BatchRefunded(uint256 indexed batchId, uint256 refunded);
    event LiquidityAdded(address indexed provider, uint256 amount0, uint256 amount1, uint256 shares);
    event DepositQueued(uint256 indexed depositId, address indexed owner, uint256 amount0, uint256 amount1, uint256 afterBatch);
    event DepositActivated(uint256 indexed depositId, uint256 shares, uint256 refund0, uint256 refund1);
    event LiquidityRemoved(address indexed provider, uint256 amount0, uint256 amount1, uint256 shares);

    error Locked();
    error BadParams();
    error NotFeeSetter();
    error NotVRF();
    error BatchFull();
    error BatchNotOver();
    error AlreadyClosed();
    error NotReady();
    error OutOfOrder();
    error FeeOutOfBounds();
    error InvalidProof();
    error TimeoutNotReached();
    error Slippage();
    error InsufficientLiquidity();
    error TransferFailed();
    error Overflow();
    error DepositNotActive();

    modifier lock() {
        if (_lock != 1) revert Locked();
        _lock = 2;
        _;
        _lock = 1;
    }

    constructor(
        IERC20 _token0,
        IERC20 _token1,
        IVRFProvider _vrf,
        IBatchVerifier _verifier,
        address _feeSetter,
        bytes32 _secretCommitment,
        uint16 _minFeeBps,
        uint16 _maxFeeBps,
        uint16 _sigmaMaxBps,
        uint16 _defaultFeeBps
    ) {
        if (
            address(_token0) == address(_token1) || _minFeeBps > _maxFeeBps || _maxFeeBps >= BPS
                || _defaultFeeBps < _minFeeBps || _defaultFeeBps > _maxFeeBps
        ) revert BadParams();
        token0 = _token0;
        token1 = _token1;
        vrf = _vrf;
        verifier = _verifier;
        feeSetter = _feeSetter;
        secretCommitment = _secretCommitment;
        minFeeBps = _minFeeBps;
        maxFeeBps = _maxFeeBps;
        sigmaMaxBps = _sigmaMaxBps;
        defaultFeeBps = _defaultFeeBps;
    }

    // ------------------------------------------------------------------ batch timing

    function batchEnd(uint256 batchId) public view returns (uint256) {
        return uint256(batches[batchId].startBlock) + BATCH_BLOCKS;
    }

    /// @dev Batches cover aligned 4-block windows; a new id opens lazily on the first action in a new window.
    function _activeBatch() internal returns (uint256 b) {
        b = currentBatch;
        if (b == 0 || block.number >= batchEnd(b)) {
            b = ++currentBatch;
            batches[b].startBlock = uint64(block.number - (block.number % BATCH_BLOCKS));
        }
    }

    // ------------------------------------------------------------------ trader / fee-setter / coordinator inputs

    function submitSwap(bool zeroForOne, uint256 amountIn, uint256 minAmountOut)
        external
        lock
        returns (uint256 batchId, uint256 index)
    {
        if (amountIn == 0 || amountIn > type(uint128).max || minAmountOut > type(uint128).max) revert BadParams();
        batchId = _activeBatch();
        Batch storage bt = batches[batchId];
        if (bt.nSwaps >= MAX_SWAPS_PER_BATCH) revert BatchFull();
        IERC20 tin = zeroForOne ? token0 : token1;
        uint256 before = tin.balanceOf(address(this));
        _pull(tin, msg.sender, amountIn);
        uint256 received = tin.balanceOf(address(this)) - before; // robust to fee-on-transfer tokens
        if (received == 0 || received > type(uint128).max) revert BadParams();
        if (zeroForOne) escrow0 += received;
        else escrow1 += received;
        index = bt.nSwaps++;
        // forge-lint: disable-next-line(unsafe-typecast) -- both bounded by type(uint128).max checks above
        swaps[batchId][index] = Swap(msg.sender, zeroForOne, uint128(received), uint128(minAmountOut));
        emit SwapSubmitted(batchId, index, msg.sender, zeroForOne, received, minAmountOut);
    }

    /// @notice Disclosable quote commitment keccak256(abi.encode(feeBps, salt)). It can be opened by anyone holding
    ///         the opening, but it binds nothing: a later encrypted override may silently replace it.
    function submitPublicQuote(bytes32 commitment) external returns (uint256 batchId) {
        if (msg.sender != feeSetter) revert NotFeeSetter();
        batchId = _activeBatch();
        batches[batchId].quoteCommitment = commitment;
        emit QuoteCommitted(batchId, commitment);
    }

    /// @notice Voluntary disclosure channel: proves what the QUOTE was, never what fee was executed.
    function revealPublicQuote(uint256 batchId, uint16 feeBps, bytes32 salt) external {
        if (keccak256(abi.encode(feeBps, salt)) != batches[batchId].quoteCommitment) revert BadParams();
        emit QuoteRevealed(batchId, feeBps);
    }

    /// @notice Permissionless: anyone may post ciphertexts (cover traffic). Only the coordinator can decrypt and
    ///         decide which, if any, are valid overrides from the fee setter's current key. On-chain observers see
    ///         an opaque, append-only accumulator.
    function submitEncryptedOverride(bytes calldata ciphertext) external returns (uint256 batchId) {
        batchId = _activeBatch();
        Batch storage bt = batches[batchId];
        bytes32 acc = keccak256(abi.encode(bt.overrideAccumulator, keccak256(ciphertext)));
        bt.overrideAccumulator = acc;
        emit OverrideSubmitted(batchId, bt.nOverrides++, acc, ciphertext);
    }

    // ------------------------------------------------------------------ batch close, randomness, settlement

    /// @notice Anyone may close a finished batch. A reverting VRF provider cannot block closing; the batch then
    ///         settles through the timeout refund path.
    function closeBatch(uint256 batchId) external {
        Batch storage bt = batches[batchId];
        if (batchId == 0 || batchId > currentBatch) revert BadParams();
        if (block.number < batchEnd(batchId)) revert BatchNotOver();
        if (bt.closed) revert AlreadyClosed();
        bt.closed = true;
        bool ok;
        try vrf.requestRandomness(batchId) {
            ok = true;
        } catch {}
        emit BatchClosed(batchId, ok);
    }

    function fulfillRandomness(uint256 batchId, uint256 randomWord) external override {
        if (msg.sender != address(vrf)) revert NotVRF();
        Batch storage bt = batches[batchId];
        if (!bt.closed || bt.randomReady || bt.done) revert NotReady();
        bt.randomWord = randomWord;
        bt.randomReady = true;
        emit RandomnessFulfilled(batchId, randomWord);
    }

    /// @notice Settle with the coordinator's verified effective fee. Only the perturbed fee becomes public; the
    ///         base fee and the perturbation stay hidden (IBatchVerifier statement).
    function settleBatch(uint256 batchId, uint16 effectiveFeeBps, bytes calldata proof) external lock {
        if (batchId != nextToSettle) revert OutOfOrder();
        Batch storage bt = batches[batchId];
        if (!bt.randomReady || bt.done) revert NotReady();
        if (effectiveFeeBps < minFeeBps || effectiveFeeBps > maxFeeBps) revert FeeOutOfBounds();
        IBatchVerifier.BatchStatement memory st = IBatchVerifier.BatchStatement({
            pool: address(this),
            batchId: batchId,
            randomWord: bt.randomWord,
            secretCommitment: secretCommitment,
            quoteCommitment: bt.quoteCommitment,
            overrideAccumulator: bt.overrideAccumulator,
            sigmaMaxBps: sigmaMaxBps,
            minFeeBps: minFeeBps,
            maxFeeBps: maxFeeBps,
            defaultFeeBps: defaultFeeBps,
            effectiveFeeBps: effectiveFeeBps
        });
        if (!verifier.verifyBatch(st, proof)) revert InvalidProof();
        bt.done = true;
        bt.effectiveFeeBps = effectiveFeeBps;
        nextToSettle = batchId + 1;
        (uint256 executed, uint256 refunded) = _execute(batchId, effectiveFeeBps);
        emit BatchSettled(batchId, effectiveFeeBps, executed, refunded);
    }

    /// @notice Liveness: if a batch is unsettled SETTLEMENT_TIMEOUT blocks after it ended (VRF or coordinator
    ///         offline), anyone can refund every queued swap. Funds are never trapped.
    function fallbackSettle(uint256 batchId) external lock {
        if (batchId != nextToSettle || batchId > currentBatch) revert OutOfOrder();
        Batch storage bt = batches[batchId];
        if (bt.done) revert NotReady();
        if (block.number <= batchEnd(batchId) + SETTLEMENT_TIMEOUT) revert TimeoutNotReached();
        bt.done = true;
        nextToSettle = batchId + 1;
        uint256 n = bt.nSwaps;
        for (uint256 i; i < n; ++i) {
            _refund(swaps[batchId][i]);
        }
        emit BatchRefunded(batchId, n);
    }

    function _execute(uint256 batchId, uint256 fee) internal returns (uint256 executed, uint256 refunded) {
        uint256 n = batches[batchId].nSwaps;
        for (uint256 i; i < n; ++i) {
            Swap memory s = swaps[batchId][i];
            (uint256 rIn, uint256 rOut) = s.zeroForOne ? (reserve0, reserve1) : (reserve1, reserve0);
            uint256 out = getAmountOut(s.amountIn, rIn, rOut, fee);
            if (out == 0 || out < s.minAmountOut || out >= rOut || rIn + s.amountIn > type(uint112).max) {
                _refund(s);
                ++refunded;
                continue;
            }
            uint256 kBefore = rIn * rOut;
            rIn += s.amountIn;
            rOut -= out;
            if (rIn * rOut < kBefore) revert InsufficientLiquidity(); // unreachable: fee >= 0 keeps k non-decreasing
            if (s.zeroForOne) {
                escrow0 -= s.amountIn;
                (reserve0, reserve1) = (rIn, rOut);
                claimable1[s.trader] += out;
                totalClaimable1 += out;
            } else {
                escrow1 -= s.amountIn;
                (reserve1, reserve0) = (rIn, rOut);
                claimable0[s.trader] += out;
                totalClaimable0 += out;
            }
            ++executed;
        }
    }

    function _refund(Swap memory s) internal {
        if (s.zeroForOne) {
            escrow0 -= s.amountIn;
            claimable0[s.trader] += s.amountIn;
            totalClaimable0 += s.amountIn;
        } else {
            escrow1 -= s.amountIn;
            claimable1[s.trader] += s.amountIn;
            totalClaimable1 += s.amountIn;
        }
    }

    function claim() external lock returns (uint256 a0, uint256 a1) {
        a0 = claimable0[msg.sender];
        a1 = claimable1[msg.sender];
        claimable0[msg.sender] = 0;
        claimable1[msg.sender] = 0;
        totalClaimable0 -= a0;
        totalClaimable1 -= a1;
        if (a0 > 0) _push(token0, msg.sender, a0);
        if (a1 > 0) _push(token1, msg.sender, a1);
    }

    /// @notice Uniswap-v2 style output with the fee in basis points. k = reserveIn * reserveOut never decreases.
    function getAmountOut(uint256 amountIn, uint256 reserveIn, uint256 reserveOut, uint256 feeBps)
        public
        pure
        returns (uint256)
    {
        if (reserveIn == 0 || reserveOut == 0) return 0;
        uint256 inWithFee = amountIn * (BPS - feeBps);
        return (inWithFee * reserveOut) / (reserveIn * BPS + inWithFee);
    }

    // ------------------------------------------------------------------ liquidity (permissionless entry / exit)

    /// @notice True when no batch is open or awaiting settlement: liquidity can then enter immediately.
    function fullySettled() public view returns (bool) {
        return nextToSettle > currentBatch;
    }

    /// @notice Permissionless LP entry. If every batch is settled, shares mint immediately (depositId = 0).
    ///         Otherwise the tokens are queued as a pending deposit (shares = 0) that earns no fees from any batch
    ///         existing now; anyone can activate it once those batches settle (activateDeposit).
    function addLiquidity(uint256 amount0Desired, uint256 amount1Desired, uint256 minShares)
        external
        lock
        returns (uint256 shares, uint256 depositId)
    {
        if (amount0Desired == 0 || amount1Desired == 0) revert BadParams();
        if (fullySettled()) {
            uint256 a0;
            uint256 a1;
            (a0, a1, shares) = _quoteShares(amount0Desired, amount1Desired);
            if (shares == 0 || shares < minShares) revert Slippage();
            _pullExact(token0, msg.sender, a0);
            _pullExact(token1, msg.sender, a1);
            _addReserves(msg.sender, a0, a1, shares);
            return (shares, 0);
        }
        if (amount0Desired > type(uint128).max || amount1Desired > type(uint128).max || minShares > type(uint128).max) {
            revert BadParams();
        }
        _pullExact(token0, msg.sender, amount0Desired);
        _pullExact(token1, msg.sender, amount1Desired);
        pending0 += amount0Desired;
        pending1 += amount1Desired;
        depositId = nextDepositId++;
        // forge-lint: disable-next-line(unsafe-typecast) -- amounts and minShares checked <= uint128 max above
        pendingDeposits[depositId] = PendingDeposit(
            msg.sender, uint128(amount0Desired), uint128(amount1Desired), uint64(currentBatch), uint128(minShares)
        );
        emit DepositQueued(depositId, msg.sender, amount0Desired, amount1Desired, currentBatch);
    }

    /// @notice Converts a pending deposit into shares at current reserves once every batch that existed at deposit
    ///         time has settled. Excess of either token, or everything if minShares is not met, is credited to the
    ///         owner's claimable balance, so activation never traps funds and anyone may call it.
    function activateDeposit(uint256 depositId) external lock returns (uint256 shares) {
        PendingDeposit memory d = pendingDeposits[depositId];
        if (d.owner == address(0)) revert BadParams();
        if (nextToSettle <= d.afterBatch) revert DepositNotActive();
        delete pendingDeposits[depositId];
        pending0 -= d.amount0;
        pending1 -= d.amount1;
        (uint256 a0, uint256 a1, uint256 s) = _quoteShares(d.amount0, d.amount1);
        if (s == 0 || s < d.minShares) {
            (a0, a1, s) = (0, 0, 0);
        } else {
            _addReserves(d.owner, a0, a1, s);
        }
        uint256 r0 = d.amount0 - a0;
        uint256 r1 = d.amount1 - a1;
        if (r0 > 0) {
            claimable0[d.owner] += r0;
            totalClaimable0 += r0;
        }
        if (r1 > 0) {
            claimable1[d.owner] += r1;
            totalClaimable1 += r1;
        }
        emit DepositActivated(depositId, s, r0, r1);
        return s;
    }

    function _quoteShares(uint256 amount0Desired, uint256 amount1Desired)
        internal
        view
        returns (uint256 a0, uint256 a1, uint256 shares)
    {
        uint256 ts = totalSupply;
        if (ts == 0) {
            (a0, a1) = (amount0Desired, amount1Desired);
            shares = _sqrt(a0 * a1);
            shares = shares > MINIMUM_LIQUIDITY ? shares - MINIMUM_LIQUIDITY : 0;
        } else {
            uint256 r0 = reserve0;
            uint256 r1 = reserve1;
            uint256 a1Opt = (amount0Desired * r1) / r0;
            if (a1Opt <= amount1Desired) (a0, a1) = (amount0Desired, a1Opt);
            else (a0, a1) = ((amount1Desired * r0) / r1, amount1Desired);
            uint256 s0 = (a0 * ts) / r0;
            uint256 s1 = (a1 * ts) / r1;
            shares = s0 < s1 ? s0 : s1;
        }
    }

    function _addReserves(address to, uint256 a0, uint256 a1, uint256 shares) internal {
        if (reserve0 + a0 > type(uint112).max || reserve1 + a1 > type(uint112).max) revert Overflow();
        if (totalSupply == 0) _mint(address(0xdead), MINIMUM_LIQUIDITY);
        reserve0 += a0;
        reserve1 += a1;
        _mint(to, shares);
        emit LiquidityAdded(to, a0, a1, shares);
    }

    function removeLiquidity(uint256 shares, uint256 min0, uint256 min1)
        external
        lock
        returns (uint256 a0, uint256 a1)
    {
        uint256 ts = totalSupply;
        a0 = (shares * reserve0) / ts;
        a1 = (shares * reserve1) / ts;
        if (a0 < min0 || a1 < min1 || (a0 == 0 && a1 == 0)) revert Slippage();
        _burn(msg.sender, shares);
        reserve0 -= a0;
        reserve1 -= a1;
        _push(token0, msg.sender, a0);
        _push(token1, msg.sender, a1);
        emit LiquidityRemoved(msg.sender, a0, a1, shares);
    }

    // ------------------------------------------------------------------ ERC-20 (LP shares)

    function transfer(address to, uint256 value) external returns (bool) {
        _transfer(msg.sender, to, value);
        return true;
    }

    function approve(address spender, uint256 value) external returns (bool) {
        allowance[msg.sender][spender] = value;
        emit Approval(msg.sender, spender, value);
        return true;
    }

    function transferFrom(address from, address to, uint256 value) external returns (bool) {
        uint256 a = allowance[from][msg.sender];
        if (a != type(uint256).max) allowance[from][msg.sender] = a - value;
        _transfer(from, to, value);
        return true;
    }

    function _transfer(address from, address to, uint256 value) internal {
        balanceOf[from] -= value;
        balanceOf[to] += value;
        emit Transfer(from, to, value);
    }

    function _mint(address to, uint256 value) internal {
        totalSupply += value;
        balanceOf[to] += value;
        emit Transfer(address(0), to, value);
    }

    function _burn(address from, uint256 value) internal {
        balanceOf[from] -= value;
        totalSupply -= value;
        emit Transfer(from, address(0), value);
    }

    // ------------------------------------------------------------------ token helpers

    function _pull(IERC20 t, address from, uint256 v) internal {
        (bool ok, bytes memory data) =
            address(t).call(abi.encodeWithSelector(IERC20.transferFrom.selector, from, address(this), v));
        if (!ok || (data.length != 0 && !abi.decode(data, (bool)))) revert TransferFailed();
    }

    function _pullExact(IERC20 t, address from, uint256 v) internal {
        uint256 before = t.balanceOf(address(this));
        _pull(t, from, v);
        if (t.balanceOf(address(this)) - before != v) revert TransferFailed(); // no fee-on-transfer LP tokens
    }

    function _push(IERC20 t, address to, uint256 v) internal {
        (bool ok, bytes memory data) = address(t).call(abi.encodeWithSelector(IERC20.transfer.selector, to, v));
        if (!ok || (data.length != 0 && !abi.decode(data, (bool)))) revert TransferFailed();
    }

    function _sqrt(uint256 y) internal pure returns (uint256 z) {
        if (y > 3) {
            z = y;
            uint256 x = y / 2 + 1;
            while (x < z) {
                z = x;
                x = (y / x + x) / 2;
            }
        } else if (y != 0) {
            z = 1;
        }
    }
}
