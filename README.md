# ENTROPY-AMM: falsification study of noise- and privacy-based anti-collusion mechanisms

Research result, not a product. Final status (section 9.5): hidden quotes + batching + VRF noise + receipt-free
overrides keep converged RL market makers near competitive fees (Phi <= 0.20) in both test environments, and raise
net retail surplus. The GO gate is met only with converged learners. The owner then unlocked `contracts/`, which now
holds an unaudited Foundry reference implementation (sections 10-12):

- The perturbation is secret-seeded, because a public-VRF-only perturbation leaks the base fee (section 10.2).
- Liquidity added while a batch is unsettled earns no fees from that batch (JIT-LP fix, section 11.4).
- Settlement is verified by a real UltraHonk proof of a Noir circuit that decrypts the on-chain encrypted override
  queue, checks Schnorr signatures under the fee setter's current key (MACI-style key rotation, chained across
  batches), and applies the VRF perturbation (section 12). The coordinator cannot choose the fee.

Remaining gap (v2.0.0): the coordinator is a 2-of-3 threshold committee, so no party holds the coordinator key and a
single compromised member can neither decrypt overrides nor predict the fee noise. But the single SNARK prover that
generates a batch's proof still sees that batch's witness (decrypted overrides, base fee, noise) in plaintext. Hiding
it from the prover needs collaborative proving (a co-SNARK) or a TEE prover (section 13.1).

## v2.0.0

v2.0.0 replaces the single coordinator key with a 2-of-3 threshold committee. It uses a joint-Feldman DKG on Grumpkin
and DLEQ-verified threshold decryption, both checked in the circuit, plus committed per-member noise shares.
It also adds a flat anti-DoS override bond and a Chainlink VRF v2.5 adapter with a Base Sepolia deployment script.
Section 13 of `docs/MATH_SPEC.md` has the measurements. As of v2.0.2: 106 tests (26 simulation, 9 mpc, 15 Noir, 56 Foundry).

```
.venv/bin/python -m pytest mpc/tests -s                  # DKG, threshold ECDH, single-member attack tests
.venv/bin/python zk/gen_fixtures.py                      # v2 threshold fixtures + verifier
cd contracts && forge test --force                       # 56 tests
forge script script/DeployL2.s.sol --rpc-url https://sepolia.base.org   # dry run, no broadcast
python3 script/l2_costs.py                               # Base L2 USD costs -> results/l2_costs.json
```

## Question
Can a mechanism (VRF fee noise, randomised routing, hidden or delayed or batched quotes, receipt-free overrides)
stop tabular RL market makers from learning tacit collusion (Calvano et al. 2020) while raising trader welfare?

## Findings (20 seeds per cell; the patient case is gamma_block = 0.999)
1. Execution noise with public quotes does not break collusion. If quotes are readable, noise cannot hide actions (proved, section 4.1), and the measured collusion index barely moves.
2. Randomised routing (softmax temperature) raises the competitive fee and lowers trader welfare.
3. Batching alone is a discount-rate artifact. With per-block discount 0.95 it looks decisive (Phi 0.095); at 0.999 converged learners re-collude (Phi 0.445) and punish defection.
4. At realistic patience only hidden quotes + batching + noise suppress collusion (Phi 0.110). Here noise is necessary.
5. Self-disclosure defeats hidden quotes. LPs learn to open their own commitments, and collusion returns. Default learning schedule (logit game): Phi 0.740. Slow schedule: Phi 0.796 in the logit game and 0.802 in a constant-product AMM with LVR and LP entry/exit.
6. Receipt-free overrides (unverifiable cheap talk) remove punishment. Messages become babble and secret undercuts go unpunished. At the pre-registered horizon Phi was 0.26-0.39, which fails the 0.20 gate. A convergence control (section 9.4), a 10x horizon added after that failure, shows it was a training-length artifact: with it 70% of logit and 95% of AMM sessions converge, Phi falls to 0.082 (logit) and 0.097 (AMM), level with no disclosure, and AMM net retail surplus rises from 0.578 to 1.452 (exact one-sided Mann-Whitney p = 7.3e-12: every receipt-free seed beats every clean-market seed).
7. Measurement lesson: a collusion index on realised profit, or against unperturbed benchmarks, is confounded under noise. Use posted fees against the perturbed game's own equilibrium (section 7.1).

## Reproduce
```
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python numpy scipy pytest numba matplotlib
.venv/bin/python -m pytest sim/tests          # 26 tests: exact equilibria (logit + AMM), Gate 2A, Pareto significance
.venv/bin/python -m sim.experiments sweep     # Phase 2 designs A/B/C (~45 s)
.venv/bin/python -m sim.experiments adversarial
.venv/bin/python -m sim.experiments ablation && .venv/bin/python -m sim.experiments ablation_slow
.venv/bin/python -m sim.strong_adversary      # tuned filter adversary + disclosure attack
.venv/bin/python -m sim.amm_experiments       # CPMM + LVR + entry/exit
.venv/bin/python -m sim.phase26 all           # receipt-free overrides
.venv/bin/python -m sim.phase26 controls      # convergence / initialisation controls (long: ~10 min)
```

## ZK circuit (`zk/`, Noir 1.0.0 + Barretenberg 6.0.0 UltraHonk)

Packages:
- `fee_lib`: Poseidon2, Grumpkin ECDH, Schnorr, DLEQ verification, Lagrange combination, the override state machine,
  threshold noise;
- `batch_fee`: the proving circuit, 40,965 gates (v2.0.0; v1.0.0 was 15,155);
- `key_helper`, `msg_helper`, `fee_helper`, `dleq_helper`, `noise_helper`: fixture helpers;
- `ks_helper`, `eta_batch_helper`: helpers for the single-member attack tests in `mpc/tests`.

```
curl -L https://raw.githubusercontent.com/noir-lang/noirup/refs/heads/main/install | bash && noirup   # nargo 1.0.0
curl -L https://raw.githubusercontent.com/AztecProtocol/aztec-packages/master/barretenberg/bbup/install | bash && bbup  # bb 6.0.0
cd zk
nargo test --workspace       # 15 circuit tests
../.venv/bin/python gen_fixtures.py   # 4 scenarios: DKG, encrypted and signed overrides, threshold partial
                             # decryptions; asserts dishonest-prover claims are unsatisfiable, proves and verifies
                             # natively, regenerates HonkVerifier.sol (overwrites the committed fixtures)
bb gates -b target/batch_fee.json
```

## Contracts (reference implementation, unaudited)
```
cd contracts
forge build
forge test --force         # 56 tests: 24 unit, 6 fuzz (1,000 runs), 7 invariant (256 x 64), 10 ZK (real proofs),
                           # 9 Chainlink VRF adapter. --force avoids a stale build cache reporting 0 tests
forge test --gas-report
forge test --match-test "test_gas" -vv   # per-action and per-batch gas, mock and real verifier
```
forge-std (v1.9.4) is vendored under `contracts/lib/forge-std`; `foundry.toml` sets `offline = true`.

## Paper (`paper/`)

*The Receipt-Freeness Barrier: Breaking Algorithmic Collusion in Automated Market Makers*: a 13-page preprint
draft. All of its numbers, tables and figures are generated from `results/`.

To reproduce the locked v1.0.0 paper and `results/implementation_metrics.json`, run `git checkout v1.0.0` first. On
`main` the code is v2.0.0, so the commands below would measure the v2 circuit and overwrite the paper's numbers.
```
.venv/bin/python paper/collect_impl_metrics.py   # re-measures circuit, gas and test counts -> results/implementation_metrics.json
.venv/bin/python paper/build_figures.py          # figures/*.pdf, generated/tables/*.tex, generated/numbers.tex
cd paper && latexmk -pdf main.tex
```

## Limits
- Tabular Q-learning and actor-critic only, with N = 2 LPs.
- The AMM is stylised and uncalibrated.
- The coordinator committee's privacy is assumed in the simulations, not modelled. In the implementation the batch
  prover still sees the witness (see above).
- No literature review was done for novelty. The delayed-monitoring results resemble Abreu-Milgrom-Pearce (1991) and Green-Porter (1984).
