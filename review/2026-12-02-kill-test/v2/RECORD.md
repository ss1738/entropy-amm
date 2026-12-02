# Anti-collusion experiments: consolidated record (2026-12-02)

Internal review record, so evidence labels are kept here (MEASURED means a file in this directory or in `results/` shows it).
Nothing here is committed, published or deployed. Tracked files edited in the working tree: `README.md`,
`paper/main.tex`, `paper/build_figures.py`, `docs/MATH_SPEC.md` (text diff: `doc_corrections.patch`; revert with
`git checkout -- README.md paper docs`). `paper/main.pdf` and `paper/arxiv_bundle.tar.gz` were rebuilt (section 8). The
historical v2.0.2 release is preserved, with its hashes, in `paper/historical/v2.0.2-release/`.

## 0. Corrections to the previous review's statements

1. The task described "in-memory punishment and sub-tier probes from the latest review". The previous review ran no such
   probes. It ran a discounted-objective probe (`../repro_s013.py`) and a one-shot probe (`../oneshot_s013.py`). The
   punishment and sub-tier probes here are new, written from the task description, not transcribed.
2. The previous review called the CUSUM cartel "a valid counterexample ... in the equilibrium sense". The v2 probes
   (section 3) show the profile is not an equilibrium against punishment-phase and sub-tier deviations. That wording
   is withdrawn. The supportable statement is in section 4.
3. The previous review inferred that the loss per deviation event stays roughly constant, so that rarer deviations
   stay unprofitable. That holds for the one-tier undercut and fails for sub-tier undercuts (section 3).
4. Two defects in the previous probe harness (section 2) are fixed. They did not change its sign conclusions for the
   grid family.

## 1. Preserved artifacts (byte-for-byte; sha256 before and after this task are identical)

| file | sha256 |
|---|---|
| sim/kill_test.py | 1369d9be5f7c5caa5e262a1f0465a5b4a87dc579bb1f31484a436df0f9e92f54 |
| results/kill_test_sprt.csv | 3e640d8583dc4d47eaefadc65599e6441e74222246c4bf6e0e6cdbe98e27478e |
| results/kill_test_summary.csv | 71a46a5dd63c89418774093365a369743b4297407ea0803591721e8254ead44a |

Everything in `review/2026-12-02-kill-test/` outside `v2/` (previous review) is also unchanged. `hashes_*.txt` in `v2/results/`.
Historical verdict kept as is: `KILLED (monitor sustains collusion)` at sigma 0.13 in `results/kill_test_summary.csv`.

## 2. What was wrong with the previous probe harness, and why its numbers differ

| defect (previous `repro_s013.py`) | evidence | effect |
|---|---|---|
| "Bernoulli" from `((seed*1000003+t)*2654435761) mod 2^32` | deviation gaps are exactly {5, 8, 13} (`test_bernoulli_draws_are_independent_not_a_weyl_sequence`) | rho < 1 cells differ from corrected runs by up to 21 standard errors (`results/compare_historical.out`); rho = 1, gated and one-shot cells agree within about 1 |
| H + 1 rewards; loop range `T_burn + H` truncates late starts silently | `test_historical_play_disc_counts_H_plus_1_rewards_and_truncates_late_starts` | negligible numerically at gamma 0.996 and H 6000 (tail weight about e^-24); wrong for small H or gamma 1 |
| unreachable start scored as 0 (one-shot script) | `test_unreachable_start_is_rejected_and_reported` | none in the runs shown (all starts reachable) |
| historical `sim/kill_test.play` draws coin flips from the market-noise stream | code, `kill_test.py:204-206` | variance only; paired runs do not share noise. Not edited, per instruction |

The corrected harness (`harness.py`) keeps market noise on numpy's stream and deviation draws on SplitMix64, counts exactly
H rewards from the start, and reports NO_START repetitions. `test_harness.py` has 14 checks, all passing (`results/test_harness.out`),
including agreement with historical `kill_test.play` comply sums at gamma 1.

## 3. Corrected measurements (sigma 0.13; frozen cartel fee 1.6896, tau 4, K 20; gamma = 0.999^4; H = 6000)

All runs: status completed, 0 rejected rows, every valid row has exactly 6000 rewards (`results/*_meta.json`). Seeds start at 100,000.
Comply value is about 117. Gain = discounted profit of firm 0 minus the paired comply run.

| probe (tag) | reps | headline |
|---|---|---|
| family (`s013_family`) | 4,000 | 25 deviations, all negative: -1.5 (one tier below, rho 0.1) to -91 |
| one-shot, first cooperative period (`s013_oneshot_firstcoop`) | 20,000 | -0.045 (z -5.6) one tier below; -8.1 at Nash |
| one-shot, after punishment (`s013_oneshot_afterpun`) | 20,000 | -0.028 (z -3.5) one tier below; -7.7 at Nash |
| punishment episode (`s013_punish_episode`) | 8,000 | +0.114 (z +96) one tier above Nash; +0.096 half a tier above; +0.058 a quarter tier above |
| punishment, one period (`s013_punish_1period`) | 8,000 | +0.008 (z +31) one tier above Nash |
| sub-tier, permanent (`s013_subtier`, rho 1) | 20,000 | +0.52 (0.05 tier), +0.93 (0.1), +1.42 (0.25), -0.63 (0.5) |
| sub-tier, rho 0.1 / 0.01 / one-shot | 20,000 | positive at 0.05 to 0.25 tier (e.g. +0.056, +0.006, +0.003 at 0.05) |

Per-seed rows: `results/<tag>_seeds.csv` (start index, reward counts, both values, gain, deviation-period count, validity).
Summaries: `results/<tag>_summary.csv`. Metadata (hashes, environment, argv, seeds, parameters, start/finish, status): `results/<tag>_meta.json`.

## 4. Interpretation

1. **Low collusion among tested learners.** Tabular Q-learners, N = 2, receipt-free overrides, sigma 0.13: Phi 0.103
   (29 of 30 converged) against clean 0.869 (`../check_raw_vs_summary.out`). Applies to those learners.
2. **Resistance to a restricted deviation family.** The scripted CUSUM profile resists 25 grid-fee deviations and
   grid one-shot undercuts, under both the long-run average and the discounted objective.
3. **Profitable punishment and finer-action deviations.** Above-Nash play during punishment, and undercuts below one grid
   tier, are profitable. The profile is not an established equilibrium. The punishment result is partly an artefact of the
   script, which does not monitor during punishment. Sub-tier fees exist in the contract (integer bps; a grid tier is about 6 bps).
4. **Unresolved: other credible cartel strategies.** Not tested: finer monitoring alternatives, punishments that
   survive the check in 3, history-dependent responses, non-tabular or larger-N learners. Existence and non-existence are both open.

## 5. Gaps not simulated

Gaussian versus discrete uniform +/-14 bps noise (probably easier for a cartel); same-period demand response versus
escrow-before-fee; two-period lag versus 1 batch to 256 blocks; 15-point grid versus 1 bps. Also unresolved:
verifiable-disclosure Phi, 0.466 in the kill-test controls and 0.802 in `docs/MATH_SPEC.md` 9.1 (section 7 below).

## 7. Verifiable disclosure: 0.802 versus 0.466 (unresolved)

Earlier text in this record, in the README and in the paper attributed schedule effects to "training horizon". That label
is withdrawn for this gap. Evidence (MEASURED):

| run | beta | cap | seeds | benchmark | Phi | converged | median T |
|---|---|---|---|---|---|---|---|
| `results/phase26_amm_raw.csv`, C_verifiable | 4e-7 | 3e7 | 20 | continuous | 0.802 | 20/20 | 1.69e7 |
| `results/kill_test_sprt.csv`, verifiable, sigma 0.13 | 4e-8 | 3e8 | 30 | grid | 0.466 | 30/30 | 1.13e8 |
| `results/verifiable_gap_beta4e-7_T3e7` (kill-test code, old schedule) | 4e-7 | 3e7 | first 20 of 30 | continuous | 0.802 | 30/30 | 1.65e7 |

The third row reproduces the first with the second run's code, so code, seed count and benchmark convention do not explain
the gap (all-30 values 0.823 continuous, 0.814 grid). Sessions converged below the cap under both schedules, so earlier runs
were not cut short. Only the exploration decay differs. Slower exploration also lowers Phi without disclosure (0.147 to
0.109, MATH_SPEC 9.4). Unresolved: the cause, whether it also explains part of the receipt-free improvement, and which
schedule the barrier magnitude should be quoted at. Stable across schedules: verifiable disclosure stays far above the gate
and above receipt-free play at the same schedule.

## 6. Reproduction (all local, Python/numba, about two minutes in total; no cargo; no Mini needed)

```
cd ~/entropy-amm
.venv/bin/python -m pytest review/2026-12-02-kill-test/v2/test_harness.py -q
R=review/2026-12-02-kill-test/v2/run_probe.py
.venv/bin/python $R family     --sigma 0.13 --reps 4000  --tag s013_family
.venv/bin/python $R oneshot    --sigma 0.13 --reps 20000 --start first-coop       --tag s013_oneshot_firstcoop
.venv/bin/python $R oneshot    --sigma 0.13 --reps 20000 --start after-punishment --tag s013_oneshot_afterpun
.venv/bin/python $R punishment --sigma 0.13 --reps 8000  --pun-len 0 --tag s013_punish_episode
.venv/bin/python $R punishment --sigma 0.13 --reps 8000  --pun-len 1 --tag s013_punish_1period
.venv/bin/python $R subtier    --sigma 0.13 --reps 20000 --tag s013_subtier
.venv/bin/python review/2026-12-02-kill-test/v2/compare_historical.py
.venv/bin/python review/2026-12-02-kill-test/v2/verifiable_gap.py --beta 4e-7 --T-max 30000000 --tag verifiable_gap_beta4e-7_T3e7
.venv/bin/python review/2026-12-02-kill-test/v2/verify_release.py        # release and evidence verification
```
The runner refuses to overwrite existing outputs; use a new `--tag` or `--out-dir`. Environment: Python 3.12.13, numpy 2.5.5, numba 0.68.1, scipy 1.18.1, macOS arm64 (also in each meta file).

## 7. Proposed title change (not applied; needs a re-lock of the arXiv bundle)

"The Receipt-Freeness Barrier: Breaking Algorithmic Collusion in Automated Market Makers" claims more than section 4
supports. Suggested: "The Receipt-Freeness Barrier: Disrupting Learned Collusion in Automated Market Makers".

## 8. Scope consistency and release build (2026-12-02)

Title, abstract, introduction, conclusion, README and specification now say the same thing: the result concerns converged
tabular learners at the schedule measured; a scripted cartel is not excluded; the barrier magnitude is schedule dependent
and its cause unresolved; the simulation and the contract differ in noise, demand timing and lag. Title is now "The
Receipt-Freeness Barrier: Disrupting Learned Collusion in Automated Market Makers". New paper numbers are generated by
`paper/build_figures.py` from `results/kill_test_*.csv` and `v2/results/` (10 new macros, all other macros and all tables
byte-identical to the historical bundle's).

Build (existing process: `build_figures.py`, then `latexmk -pdf main.tex`, then the bundle with the historical tarball's 14
members in the same order plus the new `generated/tables/impl_versions.tex`, 15 in all; the original process is not scripted
anywhere in the repository, so the bundle command is reconstructed and is in `paper/RELEASE_NOTES_scope_corrected.txt`):
latexmk exit 0, 15 pages, 0 overfull boxes, 0 undefined references; the bundle compiles standalone to identical text;
abstract is 1,916 characters against the 1,920 limit. Checksums: `paper/SHA256SUMS`. Verification: `v2/verify_release.py`
(output `v2/results/verify_release.out`). Evidence manifest: `v2/results/EVIDENCE_SHA256SUMS`.

Not done: no commit, tag, upload or post. `outbox/x_thread.txt` and `outbox/ethresearch_post.md` (untracked drafts) still use
the old wording ("collusion returns (Phi = 0.802 ...)", "10x longer training horizon") and need the same scoping before any
use. The paper's test counts (81) are v1.0.0 values while the README says 106 at v2.0.2; that predates this work.

## 9. Implementation numbers by version, drafts, and the commit (2026-12-02)

**Version labelling.** The paper's implementation section, Table 3 and Table 4 are labelled v1.0.0 (single coordinator). New
Table 5 (`paper/generated/tables/impl_versions.tex`) keeps each version's circuit size, proving time, gas and tests together:
v1.0.0 15,155 gates, 78 ms, 2.42M verify gas, 81 tests; v2.0.2 40,965 gates, 142 ms, 2.56M, 106 tests. The v2 column is
`results/implementation_metrics_v2.json`, transcribed from MATH_SPEC 13.3 and the README, not re-measured: circuit and gas were
measured at v2.0.0, `zk/` is unchanged through v2.0.2, `EntropyAMM.sol` changed in v2.0.2 so v2 gas and bytecode are v2.0.0
values. Test counts: mpc 9 and simulation 26 re-collected today (`pytest --collect-only`, 35); Noir 15 and Foundry 56 are the
README's and were not re-run (forge and nargo belong on the Minis; no new experiment was started). MATH_SPEC 13.9 listed the
v2.0.0 counts (104) at v2.0.2; it now states both (104 at v2.0.0, 106 at v2.0.2).

**Drafts.** `outbox/x_thread.txt` (now 7 tweets, each within 280 characters) and `outbox/ethresearch_post.md` were rewritten for
learner-specific findings, schedule sensitivity, no established equilibrium, and the simulation/contract differences. The
originals are preserved in `paper/historical/v2.0.2-release/`. `outbox/` is excluded through `.git/info/exclude`, so the
drafts are local-only and are not in the commit. Nothing was posted or sent.

**Evidence size.** The per-seed CSVs total 197 MB raw. They are committed gzipped (49 MB, `gzip -n -9`, byte-reproducible);
the raw files stay on disk, ignored by `v2/results/.gitignore`. `EVIDENCE_SHA256SUMS` records the hash of each `.gz` and of
its uncompressed content, and `build_figures.py` reads the `.gz` when the raw file is absent.

**Intentionally uncommitted:** `paper/arxiv_bundle.tar.gz` and `paper/historical/v2.0.2-release/arxiv_bundle.tar.gz`
(gitignored by name; hashes in the two `SHA256SUMS` files), `outbox/`, the raw `*_seeds.csv`, and LaTeX build byproducts.
