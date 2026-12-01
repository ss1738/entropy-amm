// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import {Script} from "forge-std/Script.sol";
import {console2} from "forge-std/console2.sol";
import {stdJson} from "forge-std/StdJson.sol";
import {EntropyAMM} from "../src/EntropyAMM.sol";
import {ZKBatchVerifier} from "../src/ZKBatchVerifier.sol";
import {HonkVerifier, IVerifier} from "../src/verifiers/HonkVerifier.sol";
import {ChainlinkVRFAdapter, IVRFCoordinatorV2Plus} from "../src/adapters/ChainlinkVRFAdapter.sol";
import {IERC20} from "../src/interfaces/IERC20.sol";
import {IVRFProvider} from "../src/interfaces/IVRFProvider.sol";
import {IBatchVerifier} from "../src/interfaces/IBatchVerifier.sol";
import {MockERC20} from "../test/mocks/Mocks.sol";

/// @notice Base Sepolia (chain 84532) deployment of the v2 stack. Dry run (no broadcast):
///   forge script script/DeployL2.s.sol --rpc-url https://sepolia.base.org
/// Chainlink VRF v2.5 Base Sepolia values (public gas-lane hash and coordinator) from docs.chain.link (source: smartcontractkit/documentation,
/// src/content/vrf/v2-5/supported-networks.mdx, checked 2026-12-01; coordinator code verified on-chain).
/// Environment (all optional for a dry run):
///   VRF_SUB_ID   Chainlink VRF v2.5 subscription id (the subscription owner must then addConsumer(adapter))
///   MEMBER1..3   committee addresses; defaults are placeholders
///   TREASURY     bond recipient; defaults to the deployer
/// The committee key shares default to the TEST committee in test/fixtures/registration.json: a real deployment
/// must run the DKG (mpc/dkg.py) with fresh per-member randomness and pass its shares instead.
contract DeployL2 is Script {
    using stdJson for string;

    address constant VRF_COORDINATOR = 0x5C210eF41CD1a72de73bF76eC39637bB0d3d7BEE;
    bytes32 constant GAS_LANE_30_GWEI = 0x9e1344a1247c8a1785d0a4681a27152bffdb43666ae5bf7d14d24a5efd44bf71;
    uint16 constant CONFIRMATIONS = 1; // docs: min 0, max 200
    uint32 constant CALLBACK_GAS = 100_000; // measured callback 28,711 gas (test_fulfilmentReachesPool); docs max 2.5M

    function run() external returns (EntropyAMM pool, ChainlinkVRFAdapter adapter) {
        require(block.chainid == 84532, "Base Sepolia only");
        string memory reg = vm.readFile("test/fixtures/registration.json");
        bytes32[] memory s = reg.readBytes32Array(".pk_shares");
        uint256[6] memory shares;
        for (uint256 i; i < 6; ++i) {
            shares[i] = uint256(s[i]);
        }
        vm.startBroadcast();
        address me = msg.sender;
        ZKBatchVerifier verifier = new ZKBatchVerifier(IVerifier(address(new HonkVerifier())));
        adapter = new ChainlinkVRFAdapter(IVRFCoordinatorV2Plus(VRF_COORDINATOR), GAS_LANE_30_GWEI,
            vm.envOr("VRF_SUB_ID", uint256(0)), CONFIRMATIONS, CALLBACK_GAS, false);
        MockERC20 t0 = new MockERC20("EntropyAMM Test Token 0");
        MockERC20 t1 = new MockERC20("EntropyAMM Test Token 1");
        pool = new EntropyAMM(
            EntropyAMM.Params({
                token0: IERC20(address(t0)),
                token1: IERC20(address(t1)),
                vrf: IVRFProvider(address(adapter)),
                verifier: IBatchVerifier(address(verifier)),
                feeSetter: me,
                secretCommitment: bytes32(0),
                coordPkX: uint256(reg.readBytes32(".joint_pk_x")),
                coordPkY: uint256(reg.readBytes32(".joint_pk_y")),
                minFeeBps: 1,
                maxFeeBps: 200,
                sigmaMaxBps: 14,
                defaultFeeBps: 30,
                pkShares: shares,
                committee: [vm.envOr("MEMBER1", address(0x1001)), vm.envOr("MEMBER2", address(0x1002)),
                            vm.envOr("MEMBER3", address(0x1003))],
                overrideBond: 0.0001 ether,
                treasury: vm.envOr("TREASURY", me)
            })
        );
        adapter.setConsumer(pool);
        vm.stopBroadcast();
        console2.log("ZKBatchVerifier", address(verifier));
        console2.log("ChainlinkVRFAdapter", address(adapter));
        console2.log("EntropyAMM", address(pool));
        console2.log("NEXT: subscription owner calls addConsumer(subId, adapter) on", VRF_COORDINATOR);
    }
}
