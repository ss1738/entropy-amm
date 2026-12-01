# ENTROPY-AMM: falsification study of noise- and privacy-based anti-collusion mechanisms

Research result, not a product. Final status (section 9.5): hidden quotes + batching + VRF noise + receipt-free
overrides keep converged RL market makers near competitive fees (Phi <= 0.20) in both test environments, and raise
net retail surplus. The GO gate is met only with converged learners, and it depends on an unmodelled trust
assumption (an honest MACI coordinator or TEE/MPC committee). `contracts/` remains locked pending an owner decision.
Full derivations, pre-registered protocols, every table with 95% bootstrap CIs, and the disclosed post-hoc
changes are in `docs/MATH_SPEC.md` (sections 1-9). Each number there names the command that produced it.

## Question
Can a mechanism (VRF fee noise, randomised routing, hidden or delayed or batched quotes, receipt-free overrides)
stop tabular RL market makers from learning tacit collusion (Calvano et al. 2020) while raising trader welfare?

## Findings (20 seeds per cell; the patient case is gamma_block = 0.999)
1. Execution noise with public quotes does not break collusion. If quotes are readable, noise cannot hide actions (proved, section 4.1), and the measured collusion index barely moves.
2. Randomised routing (softmax temperature) raises the competitive fee and lowers trader welfare.
3. Batching alone is a discount-rate artifact. With per-block discount 0.95 it looks decisive (Phi 0.095); at 0.999 converged learners re-collude (Phi 0.445) and punish defection.
4. At realistic patience only hidden quotes + batching + noise suppress collusion (Phi 0.110). Here noise is necessary.
5. Self-disclosure defeats hidden quotes. LPs learn to open their own commitments, and collusion returns (Phi 0.740-0.802, in both the logit game and a constant-product AMM with LVR and LP entry/exit).
6. Receipt-free overrides (unverifiable cheap talk) remove punishment. Messages become babble and secret undercuts go unpunished. At the pre-registered horizon Phi was 0.26-0.39, which fails the 0.20 gate. A convergence control (section 9.4, 10x horizon) shows that was a training-length artifact. Converged learners reach Phi 0.082 (logit) and 0.097 (AMM), level with no disclosure. AMM net retail surplus rises from 0.578 to 1.452 (p = 5e-23).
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

## Limits
- Tabular Q-learning and actor-critic only, with N = 2 LPs.
- The AMM is stylised and uncalibrated.
- The receipt-free trust assumption (MACI coordinator or TEE/MPC committee) is assumed, not modelled.
- No literature review was done for novelty. The delayed-monitoring results resemble Abreu-Milgrom-Pearce (1991) and Green-Porter (1984).
