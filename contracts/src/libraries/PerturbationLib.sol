// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

/// @notice Zero-mean, bounded fee perturbation. eta is uniform on the integers [-sigmaMax, +sigmaMax], so
///         E[eta] = 0 exactly up to the modulo bias of 2^256 mod (2*sigmaMax + 1), which is < 2^-240.
///         Uniform with half-width sigmaMax has standard deviation sigmaMax * sqrt((sigmaMax + 1) / (3 * sigmaMax)).
library PerturbationLib {
    function eta(uint256 seed, uint16 sigmaMaxBps) internal pure returns (int256) {
        uint256 width = 2 * uint256(sigmaMaxBps) + 1;
        // forge-lint: disable-next-line(unsafe-typecast) -- seed % width < 2^17 and sigmaMaxBps < 2^16 fit int256
        return int256(seed % width) - int256(uint256(sigmaMaxBps));
    }

    function perturbedFee(uint256 baseFeeBps, uint256 seed, uint16 sigmaMaxBps, uint16 minFeeBps, uint16 maxFeeBps)
        internal
        pure
        returns (uint16)
    {
        // forge-lint: disable-next-line(unsafe-typecast) -- callers pass fees < 2^16, far below 2^255
        int256 f = int256(baseFeeBps) + eta(seed, sigmaMaxBps);
        // forge-lint: disable-next-line(unsafe-typecast) -- uint16 widened, always fits int256
        if (f < int256(uint256(minFeeBps))) return minFeeBps;
        if (f > int256(uint256(maxFeeBps))) return maxFeeBps;
        // forge-lint: disable-next-line(unsafe-typecast) -- f is clamped to [minFeeBps, maxFeeBps], both uint16
        return uint16(uint256(f));
    }

    /// @notice Seed the coordinator uses: public VRF word mixed with a secret that is committed but never revealed.
    function seed(uint256 randomWord, bytes32 coordinatorSecret) internal pure returns (uint256) {
        return uint256(keccak256(abi.encode(randomWord, coordinatorSecret)));
    }
}
