# contracts/: EntropyAMM reference implementation (unaudited)

Unlocked by the project owner after the Phase 2.6b convergence control (docs/MATH_SPEC.md section 9.4).
This is a self-contained constant-product AMM with 4-block batches, hidden quotes, receipt-free encrypted
overrides, a secret-seeded VRF fee perturbation, and timeout refunds. See docs/MATH_SPEC.md section 10 for the
model-to-contract mapping, the deliberate deviation on perturbation secrecy, test results, gas numbers and
known limitations. Settlement is verified by a real UltraHonk proof (`src/ZKBatchVerifier.sol` + generated
`src/verifiers/HonkVerifier.sol`, circuit in `../zk`). The proof binds the coordinator to the fee setter's actual
encrypted overrides, with MACI-style key rotation. Not for deployment: it is unaudited, and coordinator privacy still
needs a TEE or MPC committee (MATH_SPEC section 12.5).

```
forge test
forge test --gas-report
```
