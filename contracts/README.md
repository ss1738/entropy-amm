# contracts/: EntropyAMM reference implementation (unaudited)

Unlocked by the project owner after the Phase 2.6b convergence control (docs/MATH_SPEC.md section 9.4).
This is a self-contained constant-product AMM with 4-block batches, hidden quotes, receipt-free encrypted
overrides, a secret-seeded VRF fee perturbation, and timeout refunds. See docs/MATH_SPEC.md section 10 for the
model-to-contract mapping, the deliberate deviation on perturbation secrecy, test results, gas numbers and
known limitations. Not for deployment: the batch verifier is a reference mock and there is no audit.

```
forge test
forge test --gas-report
```
