// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import {IERC20} from "./interfaces/IERC20.sol";
import {IVRFProvider, IVRFConsumer} from "./interfaces/IVRFProvider.sol";
import {IBatchVerifier} from "./interfaces/IBatchVerifier.sol";

/// @title EntropyAMM
/// @notice Reference implementation of the Phase 2.6 mechanism (docs/MATH_SPEC.md sections 8-12):
///         constant-product pool + 4-block batched clearing + public quote with receipt-free encrypted overrides
///         (MACI-style key rotation, verified in zero knowledge) + VRF-seeded fee perturbation whose realisation
///         stays secret + timeout refunds.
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
    uint256 public constant MAX_OVERRIDES = 4; // fixed queue capacity per batch (circuit size scales with it)
    uint256 public constant CT_LEN = 9; // ciphertext = [eph_x, eph_y, c0..c6] in the BN254 scalar field
    uint256 public constant FIELD = 21888242871839275222246405745257275088548364400416034343698204186575808495617;

    IERC20 public immutable token0;
    IERC20 public immutable token1;
    IVRFProvider public immutable vrf;
    IBatchVerifier public immutable verifier;
    address public immutable feeSetter;
    bytes32 public immutable secretCommitment; // reference-verifier pools only: keccak256(coordinator secret)
    uint256 public immutable coordPkX; // joint committee Grumpkin key (encryption target, bound in the proof)
    uint256 public immutable coordPkY;
    uint256 public constant COMMITTEE_SIZE = 3; // 2-of-3 threshold committee (MATH_SPEC section 13)
    uint256 internal immutable pkShare0; // committee public key shares PK_1..PK_3 (x, y)
    uint256 internal immutable pkShare1;
    uint256 internal immutable pkShare2;
    uint256 internal immutable pkShare3;
    uint256 internal immutable pkShare4;
    uint256 internal immutable pkShare5;
    address internal immutable member1;
    address internal immutable member2;
    address internal immutable member3;
    uint256 public immutable overrideBond; // flat, non-refundable fee per override submission (anti-DoS)
    address public immutable treasury;
    uint16 public immutable minFeeBps;
    uint16 public immutable maxFeeBps;
    uint16 public immutable sigmaMaxBps;
    uint16 public immutable defaultFeeBps;

    // ------------------------------------------------------------------ state
    uint256 public reserve0;
    uint256 public reserve1;
    uint256 public escrow0; // queued swap inputs, not yet settled
    uint256 public escrow1;
    /// @notice Hiding commitment to the fee setter's ACTIVE signing key: poseidon2(pk.x, pk.y, salt). Registered once
    ///         by the fee setter (salt 0), then replaced at every verified settlement by a re-salted commitment, so
    ///         observers cannot tell whether a key rotation happened (MACI-style receipt-freeness across batches).
    bytes32 public keyState;
    uint256 public treasuryAccrued; // override bonds awaiting treasury withdrawal (ETH)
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
        uint16 publicQuoteBps; // 0 = none posted (the default fee applies)
        uint8 firstCommitter; // committee members (1-based) whose noise shares fix the subset, in arrival order
        uint8 secondCommitter;
        uint256 randomWord;
    }

    mapping(uint256 => Batch) public batches;
    mapping(uint256 => mapping(uint256 => Swap)) public swaps;
    /// @dev keccak256 of each submitted ciphertext, in submission order; settlement must present the preimages.
    mapping(uint256 => bytes32[MAX_OVERRIDES]) internal _overrideHashes;
    /// @dev Per-batch noise-share commitments poseidon2(r_j, j, batchId), indexed by member - 1.
    mapping(uint256 => bytes32[3]) internal _noiseCommits;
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
    event QuoteSubmitted(uint256 indexed batchId, uint16 feeBps);
    event OverrideSubmitted(uint256 indexed batchId, uint256 index, uint256[CT_LEN] ciphertext);
    event FeeSetterKeyRegistered(uint256 pkX, uint256 pkY, bytes32 keyState);
    event NoiseShareCommitted(uint256 indexed batchId, uint256 member, bytes32 commitment);
    event TreasuryWithdrawn(address to, uint256 amount);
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
    error OverridesFull();
    error BadCiphertext();
    error OverridesMismatch();
    error AlreadyRegistered();
    error NotCommitteeMember();
    error BadBond();
    error NoQuorum();
    error SubsetFixed();
    error NotTreasury();

    modifier lock() {
        if (_lock != 1) revert Locked();
        _lock = 2;
        _;
        _lock = 1;
    }

    struct Params {
        IERC20 token0;
        IERC20 token1;
        IVRFProvider vrf;
        IBatchVerifier verifier;
        address feeSetter;
        bytes32 secretCommitment;
        uint256 coordPkX;
        uint256 coordPkY;
        uint16 minFeeBps;
        uint16 maxFeeBps;
        uint16 sigmaMaxBps;
        uint16 defaultFeeBps;
        uint256[6] pkShares;
        address[3] committee;
        uint256 overrideBond;
        address treasury;
    }

    constructor(Params memory p) {
        if (
            address(p.token0) == address(p.token1) || p.minFeeBps > p.maxFeeBps || p.maxFeeBps >= BPS
                || p.defaultFeeBps < p.minFeeBps || p.defaultFeeBps > p.maxFeeBps
                || ((p.coordPkX | p.coordPkY) != 0 && !onCurve(p.coordPkX, p.coordPkY))
        ) revert BadParams();
        token0 = p.token0;
        token1 = p.token1;
        vrf = p.vrf;
        verifier = p.verifier;
        feeSetter = p.feeSetter;
        secretCommitment = p.secretCommitment;
        coordPkX = p.coordPkX;
        coordPkY = p.coordPkY;
        minFeeBps = p.minFeeBps;
        maxFeeBps = p.maxFeeBps;
        sigmaMaxBps = p.sigmaMaxBps;
        defaultFeeBps = p.defaultFeeBps;
        for (uint256 i; i < 6; i += 2) {
            if ((p.pkShares[i] | p.pkShares[i + 1]) != 0 && !onCurve(p.pkShares[i], p.pkShares[i + 1])) revert BadParams();
        }
        (pkShare0, pkShare1, pkShare2, pkShare3, pkShare4, pkShare5) =
            (p.pkShares[0], p.pkShares[1], p.pkShares[2], p.pkShares[3], p.pkShares[4], p.pkShares[5]);
        if (p.committee[0] == address(0) || p.committee[1] == address(0) || p.committee[2] == address(0)) {
            revert BadParams();
        }
        (member1, member2, member3) = (p.committee[0], p.committee[1], p.committee[2]);
        if (p.treasury == address(0)) revert BadParams();
        overrideBond = p.overrideBond;
        treasury = p.treasury;
    }

    function pkShares() public view returns (uint256[6] memory) {
        return [pkShare0, pkShare1, pkShare2, pkShare3, pkShare4, pkShare5];
    }

    function committeeMember(uint256 member) public view returns (address) {
        if (member == 1) return member1;
        if (member == 2) return member2;
        if (member == 3) return member3;
        revert BadParams();
    }

    /// @notice Grumpkin membership: y^2 == x^3 - 17 over the BN254 scalar field, coordinates canonical.
    function onCurve(uint256 x, uint256 y) public pure returns (bool) {
        if (x >= FIELD || y >= FIELD) return false;
        return mulmod(y, y, FIELD) == addmod(mulmod(mulmod(x, x, FIELD), x, FIELD), FIELD - 17, FIELD);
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

    /// @notice One-time registration of the fee setter's initial signing key. Only the commitment is stored; the
    ///         key is emitted so the coordinator can open it. Later rotations happen privately inside encrypted
    ///         overrides and are carried forward by `keyState`.
    function registerFeeSetterKey(uint256 pkX, uint256 pkY, bytes32 initialKeyState) external {
        if (msg.sender != feeSetter) revert NotFeeSetter();
        if (keyState != bytes32(0)) revert AlreadyRegistered();
        if (!onCurve(pkX, pkY) || initialKeyState == bytes32(0) || uint256(initialKeyState) >= FIELD) revert BadParams();
        keyState = initialKeyState;
        emit FeeSetterKeyRegistered(pkX, pkY, initialKeyState);
    }

    /// @notice Public, non-binding quote: the starting base fee for the batch. A later valid encrypted override
    ///         replaces it without anyone being able to tell, which makes disclosure cheap talk.
    function submitPublicQuote(uint16 feeBps) external returns (uint256 batchId) {
        if (msg.sender != feeSetter) revert NotFeeSetter();
        if (feeBps < minFeeBps || feeBps > maxFeeBps) revert FeeOutOfBounds();
        batchId = _activeBatch();
        batches[batchId].publicQuoteBps = feeBps;
        emit QuoteSubmitted(batchId, feeBps);
    }

    /// @notice Permissionless: anyone may post ciphertexts (cover traffic). Only the coordinator can decrypt them;
    ///         the circuit applies only messages signed by the fee setter's current key and silently ignores the
    ///         rest. Each field must be canonical and the ephemeral key on Grumpkin, so no submission can make the
    ///         settlement proof unsatisfiable.
    function submitEncryptedOverride(uint256[CT_LEN] calldata ciphertext) external payable returns (uint256 batchId) {
        if (msg.value != overrideBond) revert BadBond();
        treasuryAccrued += msg.value; // flat and non-refundable: refunding valid overrides would reveal them
        batchId = _activeBatch();
        Batch storage bt = batches[batchId];
        uint256 idx = bt.nOverrides;
        if (idx >= MAX_OVERRIDES) revert OverridesFull();
        if (!onCurve(ciphertext[0], ciphertext[1])) revert BadCiphertext();
        for (uint256 j = 2; j < CT_LEN; ++j) {
            if (ciphertext[j] >= FIELD) revert BadCiphertext();
        }
        _overrideHashes[batchId][idx] = keccak256(abi.encode(ciphertext));
        // forge-lint: disable-next-line(unsafe-typecast) -- idx < MAX_OVERRIDES (4), checked above
        bt.nOverrides = uint32(idx + 1);
        emit OverrideSubmitted(batchId, idx, ciphertext);
    }

    /// @notice A committee member commits to its secret per-batch noise share r_j (poseidon2(r_j, j, batchId)). Only
    ///         allowed until the batch is closed, i.e. before the VRF word can exist. The first two members to
    ///         commit form the batch's signing subset; it cannot be changed afterwards, so the prover cannot pick
    ///         among subsets to steer eta.
    function commitNoiseShare(uint256 batchId, uint256 member, bytes32 commitment) external {
        if (msg.sender != committeeMember(member)) revert NotCommitteeMember();
        if (batchId == 0 || batchId > currentBatch) revert BadParams();
        Batch storage bt = batches[batchId];
        if (bt.closed) revert AlreadyClosed();
        if (commitment == bytes32(0) || uint256(commitment) >= FIELD) revert BadParams();
        if (bt.secondCommitter != 0) revert SubsetFixed();
        if (_noiseCommits[batchId][member - 1] != bytes32(0)) revert SubsetFixed();
        _noiseCommits[batchId][member - 1] = commitment;
        // forge-lint: disable-next-line(unsafe-typecast) -- member is 1..3
        if (bt.firstCommitter == 0) bt.firstCommitter = uint8(member);
        // forge-lint: disable-next-line(unsafe-typecast) -- member is 1..3
        else bt.secondCommitter = uint8(member);
        emit NoiseShareCommitted(batchId, member, commitment);
    }

    /// @notice Subset index used by the circuit: (1,2) -> 0, (1,3) -> 1, (2,3) -> 2; and the two commitments in
    ///         member order.
    function subsetOf(uint256 batchId) public view returns (uint8 subset, bytes32 commitA, bytes32 commitB) {
        Batch storage bt = batches[batchId];
        if (bt.secondCommitter == 0) revert NoQuorum();
        (uint8 a, uint8 b) = bt.firstCommitter < bt.secondCommitter
            ? (bt.firstCommitter, bt.secondCommitter)
            : (bt.secondCommitter, bt.firstCommitter);
        subset = a == 1 ? (b == 2 ? 0 : 1) : 2;
        commitA = _noiseCommits[batchId][a - 1];
        commitB = _noiseCommits[batchId][b - 1];
    }

    function withdrawTreasury() external lock {
        if (msg.sender != treasury) revert NotTreasury();
        uint256 amt = treasuryAccrued;
        treasuryAccrued = 0;
        (bool ok,) = treasury.call{value: amt}("");
        if (!ok) revert TransferFailed();
        emit TreasuryWithdrawn(treasury, amt);
    }

    function overrideHash(uint256 batchId, uint256 index) external view returns (bytes32) {
        return _overrideHashes[batchId][index];
    }

    function publicQuoteOf(uint256 batchId) public view returns (uint16) {
        uint16 q = batches[batchId].publicQuoteBps;
        return q == 0 ? defaultFeeBps : q;
    }

    // ------------------------------------------------------------------ batch close, randomness, settlement

    /// @notice Anyone may close a finished batch. Closing and the VRF request are atomic: if the request fails (for
    ///         example out of gas, or an unfunded subscription) the whole call reverts and the batch stays open, so
    ///         anyone can retry. Swallowing the failure would let a caller pick a gas limit that closes the batch
    ///         without randomness, forcing it into the refund path (v2.0.2 audit finding B1). If the VRF stays
    ///         unavailable, fallbackSettle still refunds every swap after the timeout (it does not require closing).
    function closeBatch(uint256 batchId) external {
        Batch storage bt = batches[batchId];
        if (batchId == 0 || batchId > currentBatch) revert BadParams();
        if (block.number < batchEnd(batchId)) revert BatchNotOver();
        if (bt.closed) revert AlreadyClosed();
        bt.closed = true;
        vrf.requestRandomness(batchId);
        emit BatchClosed(batchId, true);
    }

    function fulfillRandomness(uint256 batchId, uint256 randomWord) external override {
        if (msg.sender != address(vrf)) revert NotVRF();
        Batch storage bt = batches[batchId];
        if (!bt.closed || bt.randomReady || bt.done) revert NotReady();
        bt.randomWord = randomWord;
        bt.randomReady = true;
        emit RandomnessFulfilled(batchId, randomWord);
    }

    /// @notice Settle with the coordinator's verified effective fee. The caller supplies the batch's ciphertext
    ///         queue (checked against the stored hashes, zero-padded to MAX_OVERRIDES) and the new key-state
    ///         commitment; the proof binds both. Only the perturbed fee becomes public.
    function settleBatch(
        uint256 batchId,
        uint16 effectiveFeeBps,
        bytes32 keyStateOut,
        uint256[MAX_OVERRIDES * CT_LEN] calldata overrides,
        bytes calldata proof
    ) external lock {
        if (batchId != nextToSettle) revert OutOfOrder();
        Batch storage bt = batches[batchId];
        if (!bt.randomReady || bt.done) revert NotReady();
        if (effectiveFeeBps < minFeeBps || effectiveFeeBps > maxFeeBps) revert FeeOutOfBounds();
        if (bt.secondCommitter == 0) revert NoQuorum();
        _checkOverrides(batchId, bt.nOverrides, overrides);
        if (!verifier.verifyBatch(_statement(batchId, effectiveFeeBps, keyStateOut, overrides), proof)) {
            revert InvalidProof();
        }
        keyState = keyStateOut;
        bt.done = true;
        bt.effectiveFeeBps = effectiveFeeBps;
        nextToSettle = batchId + 1;
        (uint256 executed, uint256 refunded) = _execute(batchId, effectiveFeeBps);
        emit BatchSettled(batchId, effectiveFeeBps, executed, refunded);
    }

    function _checkOverrides(uint256 batchId, uint256 n, uint256[MAX_OVERRIDES * CT_LEN] calldata ov) internal view {
        for (uint256 i; i < MAX_OVERRIDES; ++i) {
            uint256[CT_LEN] memory ct;
            for (uint256 j; j < CT_LEN; ++j) {
                ct[j] = ov[i * CT_LEN + j];
            }
            if (i < n) {
                if (keccak256(abi.encode(ct)) != _overrideHashes[batchId][i]) revert OverridesMismatch();
            } else {
                for (uint256 j; j < CT_LEN; ++j) {
                    if (ct[j] != 0) revert OverridesMismatch();
                }
            }
        }
    }

    function _statement(
        uint256 batchId,
        uint16 effectiveFeeBps,
        bytes32 keyStateOut,
        uint256[MAX_OVERRIDES * CT_LEN] calldata overrides
    ) internal view returns (IBatchVerifier.BatchStatement memory st) {
        st.pool = address(this);
        st.batchId = batchId;
        st.randomWord = batches[batchId].randomWord;
        st.secretCommitment = secretCommitment;
        st.coordPkX = coordPkX;
        st.coordPkY = coordPkY;
        st.keyStateIn = keyState;
        st.keyStateOut = keyStateOut;
        st.publicQuoteBps = publicQuoteOf(batchId);
        st.sigmaMaxBps = sigmaMaxBps;
        st.minFeeBps = minFeeBps;
        st.maxFeeBps = maxFeeBps;
        st.defaultFeeBps = defaultFeeBps;
        st.effectiveFeeBps = effectiveFeeBps;
        st.overrides = overrides;
        st.pkShares = pkShares();
        (st.subset, st.noiseCommitA, st.noiseCommitB) = subsetOf(batchId);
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
        pendingDeposits[depositId] = PendingDeposit(
            // forge-lint: disable-next-line(unsafe-typecast) -- uint128 bounds checked above; batch counter << 2^64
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
