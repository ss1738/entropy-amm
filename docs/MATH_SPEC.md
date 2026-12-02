# ENTROPY-AMM: Mathematical Specification

Draft v0.1, 2026-12-01. Tags: **[PROVEN]** derived here or a standard result with citation;
**[MEASURED]** produced by a command named next to it; **[CONJECTURED]** neither.

## 1. Stage game

$N$ LPs post fees $f_i$ on a grid (the "price" in Calvano et al. 2020). Marginal cost $c$ is the
per-unit cost of providing liquidity (LVR / adverse selection). Retail flow is multinomial logit
with an outside option:

$$q_i(f) = \frac{e^{(a - f_i)/\mu}}{\sum_j e^{(a - f_j)/\mu} + e^{a_0/\mu}}, \qquad \pi_i = (f_i - c)\,q_i .$$

Baseline (Calvano 2020): $N=2$, $a=2$, $a_0=0$, $c=1$, $\mu=0.25$, 15 fee tiers spanning
$[p^N - 0.1(p^M-p^N),\ p^M + 0.1(p^M-p^N)]$, tier step 0.0387.

**This is a relabelling, not an AMM microstructure model.** [PROVEN, by construction] Nothing here models
a constant-product curve, price impact, LVR as a function of volatility, or JIT liquidity. The
fee is a price and order flow is logit demand. Every result below inherits that limitation.

Human welfare, two measures:
- $CS(f) = \mu \log\!\big(\sum_j e^{(a-f_j)/\mu} + e^{a_0/\mu}\big)$: logit consumer surplus, which includes taste shocks.
- $W_H(f) = \sum_i q_i (a - f_i) + q_0 a_0$: realised value minus fees paid. $W_H$ is the **primary**
  measure because it stays meaningful under Design B, where the router, not traders' tastes, sets the split.

## 2. Exact benchmarks

**Nash.** [PROVEN] Own-fee FOC: $q_i + (f_i - c)\,\partial q_i/\partial f_i = 0$ with
$\partial q_i/\partial f_i = -q_i(1-q_i)/\mu$, so $f_i - c = \mu/(1-q_i)$. On the symmetric ray this is
a scalar equation, solved by Brent then Newton.

**Joint monopoly.** [PROVEN] Joint FOC on the symmetric ray: $f - c = \mu/(1 - Nq)$. With
$1 - Nq = e^{a_0/\mu}/(N e^{(a-f)/\mu} + e^{a_0/\mu})$ and $y = (f-c)/\mu - 1$:
$y e^{y} = N e^{(a - c - a_0)/\mu - 1}$, so

$$p^M = c + \mu\,\big(1 + W_0(N e^{(a-c-a_0)/\mu - 1})\big).$$

Cross-check: an independent damped-Newton solve of the full asymmetric $N$-dimensional FOC
system, started off the symmetric ray, with each FOC divided by $q_i > 0$ to remove a spurious
root at $f \to \infty$.

[MEASURED] `pytest sim/tests/test_equilibria.py`: 19 passed. Analytical vs numerical max error
$\le 4.4\times10^{-16}$ over $N\in\{2,3\}$ and four parameter sets. Baseline: $p^N = 1.472927$,
$p^M = 1.924981$, $\pi^N = 0.222927$, $\pi^M = 0.337490$. These match the published values 1.4729 / 1.9249.
Nash is also checked to be a global best response over a dense grid of 200,001 deviations, and monopoly
to beat 200,000 random joint perturbations.

Reference values [MEASURED, the command in section 7]: $W_H^N = 0.4969$, $W_H^M = 0.0547$,
$CS^N = 0.7151$, $CS^M = 0.3271$.

Collusion index: $\Delta = (\bar\pi - \pi^N)/(\pi^M - \pi^N)$, always against the **baseline**
($\mu=0.25$, noise-free) benchmarks, so it reads as an LP-profit level across all designs.

## 3. Learning agents

Tabular Q-learning, Calvano baseline: $\alpha = 0.15$, $\epsilon_t = e^{-\beta t}$ with
$\beta = 4\times10^{-6}$, discount $\delta = 0.95$. State is (own last fee, observed rival fee). Q is
initialised to the discounted payoff against a uniform rival. A session has converged when every
greedy action stays unchanged for $10^5$ periods, with a cap of $3\times10^6$ periods (the cap is
reported, not hidden).

Outcomes are measured on the converged greedy policies, with no learning and no exploration, over
50,000 periods.

## 4. Perturbation designs

### 4.1 The observation problem (applies to A and B)

[PROVEN] If posted quotes are public chain state (as they are in Uniswap-style pools), a perturbation
applied at execution does not change what an agent observes about its rival's **action**. The agent
can read $f_j$ from storage. So $I(a^{(i)}_t; a^{(j)}_{t+1})$ is not limited by execution noise. Noise can
only (i) make rewards noisier and (ii) change the payoff function.

The "information-theoretic contraction" in the hypothesis therefore requires **hidden quotes**:
commit-reveal, or an encrypted mempool, where the only public signal is the realised fee. Both
regimes are simulated:
- `hidden = 0`: the state uses the rival's posted fee.
- `hidden = 1`: the state uses the rival's realised effective fee.

### 4.2 Design A: stochastic fee jitter

$\tilde f_i = \mathrm{clip}(f_i + \eta_i, 1, 3)$ with $\eta_i \sim \mathcal N(0, \sigma^2)$ i.i.d. per LP per period.
(The Calvano runs use these bounds. The AMM runs use [0, 3]; see `sim/amm_experiments.py` and `sim/phase26.py`. The
contract draws $\eta$ from a discrete uniform distribution instead; see section 14.5.)
Clipping makes $\mathbb E[\eta] \ne 0$ near the bounds. The bounds are 13+ tiers from the grid, so the
effect is negligible for $\sigma \le 0.2$ [CONJECTURED; measured as part of $\bar\pi$].

[PROVEN] For fixed quotes and no clipping, $\mathbb E[CS(f + \eta)] \ge CS(f)$, since $CS$ is a
log-sum-exp of affine functions of $f$ and hence convex (Jensen). Jitter alone transfers *something*
to traders under the CS measure, before any effect on collusion.

### 4.3 Design B: Boltzmann routing at temperature $\tau$

Routing $p_i \propto e^{-f_i/\tau}$ together with the outside option **is** the logit demand with
$\mu = \tau$. [PROVEN, by inspection] The baseline already routes by softmax at $\tau = 0.25$, so
"Design B" is a change of $\tau$, plus optional sampling noise from routing $K$ discrete orders.

[MEASURED, section 7 command] Exact benchmarks as a function of $\tau$:

| $\tau$ | 0.05 | 0.10 | 0.15 | 0.25 | 0.50 | 1.00 |
|---|---|---|---|---|---|---|
| $p^N(\tau)$ | 1.1000 | 1.2000 | 1.2986 | 1.4729 | 1.7995 | 2.4011 |
| $p^M(\tau)$ | 1.8934 | 1.8657 | 1.8689 | 1.9250 | 2.1874 | 2.8526 |

**Prediction.** Raising routing entropy *raises* the competitive fee. More entropy in routing means
less elastic flow, which softens competition. Design B helps traders only by **lowering** $\tau$
toward winner-take-all, which is the opposite of the hypothesis's direction. [CONJECTURED until the
sweep measures it.]

### 4.4 Design C: batched, delayed, noisy revelation

Fees are committed per batch of $B$ blocks, with $\tilde f$ jittered as in A. The rival's realised fee is
revealed one batch late (`hidden = 1`, `delay = 1`). Batching also changes the per-decision discount
to $\delta^B$ (fewer decisions per unit time). The sweep isolates the two effects: $\sigma = 0$ with
$B > 1$ measures pure monitoring-frequency and discounting; $\sigma > 0$ adds noise.

## 5. Threat model: rolling-window punishment

Stylised grim trigger with detection lag. A defector gains $g = \pi_1(\mathrm{BR}(p^M), p^M) - \pi^M$
per period until detected after $W$ periods, then loses $\ell = \pi^M - \pi^N$ per period forever.

[PROVEN] Collusion is sustainable iff $\sum_{t<W}\gamma^t g \le \sum_{t\ge W}\gamma^t \ell$, i.e.
$\gamma^W \ge g/(g+\ell)$, i.e.

$$W \le W_{\max} = \frac{\ln(1 + \ell/g)}{\ln(1/\gamma)} .$$

A $W$-period mean of the rival's realised fee has noise $\sigma/\sqrt W$. Detecting a deviation of size
$d = p^M - \mathrm{BR}(p^M)$ at one-sided level $z$ needs $W \ge (z\sigma/d)^2$. Collusion remains
feasible while $(z\sigma/d)^2 \le W_{\max}$, so noise must satisfy

$$\sigma^* > \frac{d}{z}\sqrt{W_{\max}}$$

to make the cartel infeasible **for a filtering agent**.

[MEASURED, section 7 command] Baseline: $g = 0.0742$, $\ell = 0.1146$, $d = 0.2633$.

| $\gamma$ | $W_{\max}$ | $\sigma^*$ at $z=1.645$ | $\sigma^*$ at $z=2.326$ |
|---|---|---|---|
| 0.95 | 18.2 | 0.683 | 0.483 |
| $0.95^4$ (batch 4) | 4.55 | 0.341 | 0.242 |

**Prediction.** Against a patient agent that filters noise, the jitter needed is 6 to 18 fee tiers.
That is about 25 to 70% of the whole fee range $p^M - p^N = 0.45$. Such noise prices most trades
far from the posted quote. Myopic memory-one Q-learners may collapse at much smaller $\sigma$, but
that result would not be robust. [CONJECTURED until Gate 2C measures it.]

Ignored by this bound, in the agent's favour: Green and Porter (1984) show cartels survive noisy
monitoring by accepting occasional on-path price wars. The bound above says when grim trigger
*with reliable detection* fails, not when every collusive scheme fails.

## 6. Gates and pre-registered protocol

Fixed before any sweep was run:
- Seeds: 20 per configuration (the directive's minimum is 10), seeds 0 to 19, eval seeds 1000 + k.
- Gate 2A: baseline mean $\Delta \ge 0.60$, and IRF punishment (mean rival fee change at $t+1$ < 0)
  in a majority of seeds.
- Gate 2B: some configuration has mean $\Delta \le 0.20$ **and** mean $W_H$ above the $\sigma = 0$
  baseline with one-sided Welch $p < 0.01$ (Mann-Whitney reported alongside). Secondary: human cost
  $W_H^N - W_H(\sigma^*) \le 0.05\,(W_H^N - W_H(0))$.
- Sweep grid: A-public and A-hidden, $\sigma \in \{0.02, 0.05, 0.1, 0.2, 0.4\}$. B,
  $\tau \in \{0.05, 0.1, 0.15, 0.5, 1.0\}$, plus $K \in \{10, 100\}$ at $\tau = 0.25$. C, $B \in \{1, 4\}$
  × $\sigma \in \{0, 0.05, 0.1, 0.2, 0.4\}$ with `hidden = 1`, `delay = 1`.
- MI: $\hat I(a^{(1)}_t; a^{(2)}_{t+1})$ on probe periods, where agent 1 plays a uniform random action
  with probability 0.1 (200,000 eval periods). Transfer entropy conditions on $a^{(2)}_{t-1}$.
  Plug-in estimator with Miller-Madow correction.
- IRF: agent 1 is forced to its static best response for one period, with common random numbers
  across the deviation and no-deviation branches, 200 replications, horizon 15.

## 7. Results & Falsification Log

Commands:
- Gate 1: `.venv/bin/python -m pytest sim/tests/test_equilibria.py -s`
- Sweep: `.venv/bin/python -m sim.experiments`, output in `results/`

- Gate 2C: `.venv/bin/python -m sim.experiments adversarial`
- Perturbed-game benchmarks: `.venv/bin/python -m sim.perturbed_benchmarks`
- Own-game index tables: `results/sweep_own_game_index.txt`, `results/adversarial_own_game_index.txt`
- Tests: `.venv/bin/python -m pytest sim/tests` (22 passed)

All runs: 20 seeds; CIs are 95% bootstrap over seeds. Raw per-seed CSVs, configs, and Pareto plots are in `results/`.

### 7.1 Three collusion measures, and why the gate needs the third

Two confounds were found **after** the sweep ran. They are disclosed here, not quietly fixed.

1. **$\Delta_{\text{real}}$** (realised profit vs baseline benchmarks, the directive's $\Delta$). Noise destroys LP
   profit whether or not agents collude. Example: A-public at $\sigma=0.4$ has $\Delta_{\text{real}} = 0.109$, but its
   agents still **post** cartel fees (mean 1.829, the same as the baseline) and still respond to each other
   (MI 1.06 bits). Here $\Delta_{\text{real}}$ is a noise tax, not cartel collapse.
2. **$\Delta_{\text{post}}$**: noise-free baseline profit at the mean **posted** fees. It fixes confound 1, but
   jitter also changes the game. [MEASURED, `sim.perturbed_benchmarks`] The jittered stage game's grid Nash
   fee rises from 1.466 ($\sigma=0$) to 1.505 (0.1), 1.544–1.583 (0.2), 1.660 (0.4), and 1.699–1.893 (0.8).
   Noise makes flow less sensitive to the posted fee, so the competitive fee rises.
3. **$\Phi$** = (mean posted fee − lowest grid Nash fee of the *same* perturbed game) / (that game's grid monopoly
   fee − that Nash fee). This is the collusion measure used for verdicts. Using the lowest Nash makes it
   conservative: it counts as much as possible as collusion.

### 7.2 Gate results

| Gate | Criterion | Result |
|---|---|---|
| 1 | analytical vs numerical < 1e-9 | **PASS**. Max error 4.4e-16. [MEASURED] |
| 2A | baseline $\Delta \ge 0.60$ + punishment | **PASS**. $\Delta_{\text{real}} = 0.907$ [0.867, 0.942], 95% converged. Rival cuts its fee after a forced defection in 20/20 seeds (mean −0.285 at $t+1$). [MEASURED] |
| 2B | $\Delta \le 0.20$, $W_H$ up at $p < 0.01$ | **PASS, for Design C only.** Under $\Delta_{\text{real}}$ some A configurations pass too, but A-public passes only through the noise tax. Strict passers ($\Delta_{\text{post}} \le 0.2$): C_B1 at $\sigma$ 0.05 and 0.1; C_B4 at $\sigma$ 0, 0.05 and 0.1. [MEASURED, `test_pareto_significance_recomputed`] |
| 2B secondary | human cost ≤ 5% of cartel rent | C_B1 $\sigma=0.05$: 4.7%. C_B1 $\sigma=0.1$: 3.3%. A-hidden at best 11.6%. [MEASURED] |
| 2C | adaptive agents | **MIXED.** Details in 7.4. |

### 7.3 Pareto data, pre-registered sweep (means over 20 seeds)

| Config | $\Delta_{\text{real}}$ | $\Delta_{\text{post}}$ | $\Phi$ | $W_H$ | MI bits | rival IRF | conv |
|---|---|---|---|---|---|---|---|
| baseline | 0.907 | 0.915 | 0.780 | 0.141 | 1.490 | −0.285 | 0.95 |
| A-public $\sigma$=0.1 | 0.785 | 0.899 | 0.726 | 0.179 | 1.350 | −0.233 | 1.00 |
| A-public $\sigma$=0.4 | 0.109 | 0.928 | 0.545 | 0.335 | 1.059 | −0.131 | 0.75 |
| A-hidden $\sigma$=0.05 | 0.340 | 0.494 | 0.346 | 0.371 | 0.427 | −0.051 | 0.35 |
| A-hidden $\sigma$=0.1 | 0.103 | 0.244 | 0.102 | 0.456 | 0.133 | −0.007 | 0.00 |
| B $\tau$=0.1 | 0.749 | 0.573 | 0.700 | 0.350 | 1.257 | −0.149 | 1.00 |
| B $\tau$=0.5 | 0.850 | 0.988 | 0.288 | 0.064 | 1.391 | −0.136 | 1.00 |
| B $\tau$=1.0 | 0.905 | 0.987 | −0.954 | 0.020 | 0.517 | 0.000 | 1.00 |
| C_B1 $\sigma$=0 (delay only) | 0.419 | 0.480 | 0.333 | 0.357 | 1.115 | −0.084 | 0.90 |
| **C_B1 $\sigma$=0.05** | 0.043 | 0.110 | 0.083 | 0.480 | 0.411 | −0.005 | 0.00 |
| C_B1 $\sigma$=0.1 | 0.014 | 0.135 | 0.017 | 0.485 | 0.210 | −0.003 | 0.00 |
| C_B1 $\sigma$=0.4 | −0.120 | 0.732 | 0.162 | 0.442 | 0.025 | 0.003 | 0.15 |
| C_B4 $\sigma$=0 (delay + batch, **no noise**) | 0.118 | 0.131 | 0.095 | 0.461 | 1.323 | −0.021 | 1.00 |

Competitive reference: $W_H^N = 0.497$. The full 28-row table is in `results/sweep_own_game_index.txt`.

Findings:
- [MEASURED] **Design A only works with hidden quotes.** With public quotes, $\Phi$ stays at 0.73 at
  $\sigma=0.1$ and MI barely moves (1.49 → 1.35). This is what 4.1 predicts.
- [MEASURED] **Design B fails, in the predicted direction.** Raising routing entropy lowers trader welfare
  ($W_H$ 0.064 at $\tau=0.5$, 0.020 at 1.0). Lowering $\tau$ raises welfare (0.350 at 0.1) but leaves
  collusion intact ($\Phi$ 0.70). Sampled routing ($K$ = 10, 100) has almost no effect.
- [MEASURED] **Design C works on memory-one Q-learners, and much of the effect is not entropy.** Delay alone
  halves $\Phi$ (0.780 → 0.333). Delay plus a 4-block batch with **zero noise** reaches $\Phi = 0.095$. In
  C_B1, adding $\sigma = 0.05$ takes $\Phi$ from 0.333 to 0.083 and MI from 1.12 to 0.41 bits, so noise
  contributes there. Punishment depth collapses about 50× (−0.285 → −0.005).
- [CONJECTURED] This matches known theory on delayed and aggregated monitoring (Abreu, Milgrom and Pearce
  1991; Green and Porter 1984). No literature review was done for the "novel mechanism" claim.
- [MEASURED] Learners in the winning noisy configurations **did not converge** (conv 0.00). Gate 2C's slow
  learners address this: see C1s0.05|slow below, converged 20/20 and still competitive.

### 7.4 Gate 2C: adaptive agents ($\Phi$ = own-game posted-fee index; full table in `results/adversarial_own_game_index.txt`)

| Agent | baseline $\sigma$=0 | A-hidden 0.1 | C1 $\sigma$=0.05 | C1 0.1 | C1 0.2 | C1 0.4 |
|---|---|---|---|---|---|---|
| Q, Calvano | 0.780 | 0.102 | 0.083 | 0.017 | 0.114 | 0.162 |
| Q, slow exploration ($\beta$ = 4e-7, 3e7 periods) | 0.516 | 0.032 | 0.029 | −0.035 | 0.065 | 0.161 |
| Q, slow + $\alpha$ = 0.05 | 0.629 | 0.016 | 0.038 | −0.041 | 0.050 | 0.178 |
| Q, rolling-mean filter W=4 | 0.308 | 0.029 | 0.096 | −0.022 | 0.049 | 0.152 |
| Q, rolling-mean filter W=16 | 0.293 | 0.166 | **0.250** | 0.141 | 0.085 | 0.141 |
| Actor-critic (policy gradient) | 0.262 | 0.130 | 0.224 | 0.100 | 0.126 | 0.112 |

- [MEASURED] Patient and slow Q-learners do **not** re-collude against C. They converge (20/20 at $\sigma=0.05$)
  and stay competitive.
- [MEASURED] **The adversaries that partly resist are weak colluders to begin with.** In the deterministic
  market, the W=16 filter reaches only $\Phi = 0.29$ ($\Delta_{\text{post}}$ 0.44) and actor-critic only 0.26
  ($\Delta_{\text{real}}$ 0.38, **below the 0.60 bar Gate 2A sets for a valid colluder**). Against W=16, the
  winning C1 $\sigma=0.05$ moves $\Phi$ only from 0.29 to 0.25. Defeating it ($\Phi \le 0.1$) needs $\sigma = 0.2$,
  where human cost is 12.7% of cartel rent, failing the 5% bound.
- [MEASURED] Above $\sigma \approx 0.2$, $\Phi$ rises again for every agent, while MI is about 0. These are
  not cartels. Agents quote above the perturbed Nash fee without reacting to each other, which is
  consistent with learning failure under a weak payoff signal. [CONJECTURED, cause not isolated]
- [CONJECTURED] No agent here is a strong *and* noise-aware colluder. A filtering agent that colludes at
  $\Phi \ge 0.6$ in the clean market was not built, so Gate 2C says nothing about one. The section 5 bound
  predicts such an agent survives up to $\sigma \approx 0.48$–0.68.

### 7.5 Decision memo

**Verdict: do not proceed to Phase 3 as specified.** The narrow result that survived is real. It is a
different mechanism from the one hypothesised, and it rests on assumptions the on-chain design does not yet meet.

1. **What survived.** Against Calvano-style Q-learners in a logit fee game, *hidden* quotes revealed *one
   period late* with small jitter ($\sigma = 0.05$, about 1.3 fee tiers) cut collusion from $\Phi = 0.78$ to
   0.08 and raise trader welfare from 0.141 to 0.480 (Nash 0.497), at 4.7% human cost. The result holds for
   converged slow learners.
2. **What failed.** Entropy injected into public-quote execution (Design A public) and into routing
   (Design B) does not break collusion. Routing entropy harms traders.
3. **Not attributable to entropy.** Delay and batching do most of the work. Delay plus batching with zero
   noise passes Gate 2B on its own. The claim "VRF entropy breaks collusion" is not supported in isolation.
4. **Unmodelled requirements that could sink it:**
   - Hidden LP quotes need commit-reveal or an encrypted mempool. An LP can also voluntarily publish its
     own quotes, which reopens the monitoring channel. That isn't communication between LPs, so it
     arguably stays within "tacit" collusion.
   - The "AMM" is a relabelled logit price game. No curve, price impact, LVR dynamics, or LP entry and exit.
     At large $\sigma$, LPs earn below Nash ($\Delta_{\text{real}} < 0$) and would withdraw liquidity.
   - The batch effect operates through $\delta^B$, but a per-block discount of 0.95 has no economic basis.
5. **What would justify Phase 3:**
   - a noise-aware adversary that colludes strongly in the clean market (Gate 2A-valid), tested against C;
   - ablations separating delay, hiding and noise, with public-quote C included;
   - a literature check against Abreu–Milgrom–Pearce and the monitoring-delay results;
   - a microstructure model with LP participation.

`contracts/` remains locked.

## 8. Phase 2.5 Validation & Final Verdict

Designs A and B are killed (section 7). All Phase 2.5 runs use 20 seeds; CIs are 95% bootstrap over seeds.
$\Phi$ is the own-game posted-fee index of 7.1. Commands:
- `python -m sim.experiments ablation` (36 cells)
- `python -m sim.experiments ablation_slow`
- `python -m sim.strong_adversary`
- `python -m sim.amm_experiments`
- `pytest sim/tests` (26 passed)

### 8.1 Ablation: visibility × timing × noise × $\gamma_{\text{block}}$

Two structural facts first:
- [PROVEN, by construction] With $\sigma = 0$, *hidden* and *public* are the same observation (the realised fee
  equals the posted fee). Hiding matters only together with noise.
- A truly public on-chain quote cannot be revealed late. The `pub_d1` and `pub_B4` cells model "posted fee
  observed late", which is not physically realisable. They are kept only as controls.

Timing cells: d0 = immediate; d1 = one-period reveal delay; B4 = 4-block batch revealed one batch late,
per-decision discount $\gamma_{\text{block}}^4$.

$\Phi$ [95% CI], Calvano learners ($\beta$ = 4e-6, 3e6 periods). [MEASURED, `results/ablation_summary.csv`]

| cell | $\gamma$=0.95 | $\gamma$=0.99 | $\gamma$=0.999 |
|---|---|---|---|
| pub d0 $\sigma$0 (= hid d0 $\sigma$0) | 0.780 [0.715,0.846] | 0.779 [0.743,0.814] | 0.809 [0.771,0.846] |
| pub d0 $\sigma$.05 | 0.758 [0.700,0.819] | 0.862 [0.821,0.906] | 0.845 [0.813,0.879] |
| d1 $\sigma$0 | 0.333 [0.282,0.399] | 0.349 [0.272,0.437] | 0.422 [0.374,0.471] |
| pub d1 $\sigma$.05 | 0.330 [0.264,0.400] | 0.319 [0.263,0.392] | 0.414 [0.389,0.438] |
| B4 $\sigma$0 | **0.095** [0.072,0.118] | 0.469 [0.364,0.581] | 0.374 [0.318,0.448] |
| pub B4 $\sigma$.05 | 0.122 [0.103,0.141] | 0.425 [0.330,0.532] | 0.348 [0.299,0.405] |
| hid d0 $\sigma$.05 | 0.346 [0.295,0.403] | 0.326 [0.310,0.343] | 0.405 [0.398,0.413] |
| hid d1 $\sigma$.05 | 0.083 [0.067,0.099] | 0.268 [0.255,0.280] | 0.392 [0.382,0.401] |
| hid B4 $\sigma$.05 | 0.000 [−0.008,0.008] | 0.104 [0.082,0.126] | 0.366 [0.356,0.377] |

Trader welfare $W_H$ and MI with CIs for every cell are in `results/ablation_summary.csv`. Baseline
$W_H$ = 0.141; Nash 0.497.

At $\gamma$ = 0.999 the noisy hidden cells did not converge (conv 0.00), barely punished (IRF −0.002 to
−0.009) and had positive deviation gains. So they were re-run with slow learners ($\beta$ = 4e-7, 3e7 periods),
`results/ablation_slow_summary.csv` [MEASURED]:

| cell, $\gamma$=0.999, slow | $\Phi$ [CI] | $W_H$ | MI | rival IRF | dev gain | conv |
|---|---|---|---|---|---|---|
| pub d0 $\sigma$0 | 0.796 [0.763,0.829] | 0.130 | 1.83 | −0.205 | −0.212 | 1.00 |
| hid d1 $\sigma$0 | 0.541 [0.460,0.623] | 0.255 | 1.06 | −0.088 | −0.437 | 0.90 |
| **hid B4 $\sigma$0** | **0.445 [0.382,0.520]** | 0.300 | 1.11 | −0.097 | −0.442 | 1.00 |
| pub B4 $\sigma$.05 | 0.473 [0.396,0.564] | 0.295 | 1.10 | −0.131 | −0.419 | 1.00 |
| hid d1 $\sigma$.05 | 0.257 [0.244,0.269] | 0.415 | 0.24 | −0.008 | +0.008 | 0.00 |
| **hid B4 $\sigma$.05** | **0.110 [0.094,0.126]** | 0.468 | 0.37 | −0.005 | +0.007 | 0.00 |

**Answer to the key question.** [MEASURED] Hidden + B4 + $\sigma$=0 does **not** break collusion at
$\gamma_{\text{block}}$ = 0.999. Converged learners re-collude ($\Phi$ 0.445) with working punishment
(defecting costs −0.44). The Phase 2 batching result was a discount-rate artifact.

**Reversal of Phase 2's attribution.** [MEASURED] At realistic patience, noise is *strictly necessary*. The only
$\gamma$ = 0.999 cell under 0.2 is hidden + B4 + $\sigma$ = 0.05 ($\Phi$ 0.110). Removing noise gives 0.445;
removing hiding gives 0.473. Caveat: learners in that cell never converge, even with 3e7 periods. The low
$\Phi$ reflects the absence of any self-enforcing cartel (positive deviation gain), not a converged
competitive equilibrium.

### 8.2 Strong adversary and voluntary disclosure

**Strong adversary.** [MEASURED, `results/strong_tuning.csv`] Tuned on the clean market using seeds 100–119,
disjoint from the evaluation seeds. 36 candidates: EMA belief filter over W in {2, 4, 8}, $\lambda$, $\alpha$,
$\beta$. The best (W=2, EMA 0.5, $\alpha$ 0.15, $\beta$ 4e-6) reached $\Phi$ = 0.759 on the tuning seeds, so the
requirement was met there. On the evaluation seeds it reaches **0.675 [0.594, 0.753]**, punishing in 20/20
seeds. That is **below the 0.75 bar out of sample** (winner's curse). The adversary is valid in the sense of
colluding with punishment, but it is not as strong as required.

| target | Calvano $\Phi$ | strong $\Phi$ | strong $W_H$ |
|---|---|---|---|
| clean, $\gamma$ 0.95 | 0.780 [0.715,0.846] | 0.675 [0.594,0.753] | 0.196 |
| hid d1 $\sigma$.05, $\gamma$ 0.95 | 0.083 | 0.090 [0.076,0.106] | 0.475 |
| hid B4 $\sigma$.05, $\gamma$ 0.95 | 0.000 | 0.007 [−0.001,0.016] | 0.508 |
| hid d1 $\sigma$.05, $\gamma$ 0.999 | 0.392 | 0.376 [0.367,0.384] | 0.364 |
| hid B4 $\sigma$.05, $\gamma$ 0.999 | 0.366 | 0.308 [0.299,0.317] | 0.394 |

[MEASURED] Design C holds against the strong adversary at $\gamma$ 0.95. At $\gamma$ 0.999 with the default
schedule, neither learner gets below 0.2. Deviation gains are positive (+0.011 to +0.024), so the residual
$\Phi \approx 0.3$–0.4 is unenforced.

**Voluntary disclosure.** `sim/disclosure.py`. Action = (fee, disclose bit). Disclosure gives the rival
this period's exact posted fee, bypassing delay and jitter. [MEASURED, `results/disclosure.csv`]

| target | no disclosure | forced mutual | learned bit | learned disclose rate | LP profit none → learned |
|---|---|---|---|---|---|
| hid d1 $\sigma$.05, $\gamma$ 0.95 | 0.097 | 0.714 [0.673,0.752] | 0.550 [0.485,0.620] | 0.96 | 0.231 → 0.301 |
| hid B4 $\sigma$.05, $\gamma$ 0.95 | −0.002 | 0.446 [0.373,0.520] | 0.225 [0.153,0.314] | 0.70 | 0.216 → 0.252 |
| hid d1 $\sigma$.05, $\gamma$ 0.999 | 0.390 | 0.831 [0.795,0.867] | 0.397 [0.352,0.450] | 0.69 | 0.267 → 0.272 |
| **hid B4 $\sigma$.05, $\gamma$ 0.999** | 0.361 | 0.837 [0.800,0.874] | **0.740 [0.679,0.801]** | **0.97** | 0.264 → 0.322 |

[MEASURED] In the cell that survived $\gamma$ = 0.999, LPs that are merely *allowed* to disclose learn to do
so 97% of the time, restore $\Phi$ = 0.740 (≥ 0.60), and raise their profit 22%. Disclosure emerges without
communication. Each LP discloses unilaterally because being seen to comply is what sustains the high fee.

Note: the disclosure module uses a different random stream from `run_config`, so its mode-0 clean $\Phi$
(0.711) differs from 0.780. The CIs overlap.

### 8.3 Constant-product AMM with LVR and LP entry/exit

Model in `sim/amm_env.py`:
- price impact $s/L$;
- LVR net of arbitrage fees, $\ell L/(1 + f/\zeta)$;
- liquidity supply $L^* = L_0 e^{\kappa(r - r_0)}$, so liquidity exits when the return falls below $r_0$;
- liquidity adjusts at rate $\eta$ = 0.05 per period;
- net retail welfare = logit surplus over $a - f - s/L$, so fees and slippage both count.

Stylised and uncalibrated.

Benchmarks. [MEASURED, `pytest sim/tests/test_amm_equilibria.py`] Nash fee 0.4993288 (two independent
solvers agree to 2.4e-8; the tolerance is 1e-7, not 1e-9, because function-value optimisation bottoms out
near 1e-8). Monopoly 1.6728. At Nash: $L$ 6.90, slippage 0.145, CS 1.530. At monopoly: $L$ 12.03, slippage
0.083, CS 0.460. High fees attract liquidity, which partly offsets them through lower slippage.

[MEASURED, `results/amm_summary.csv`]

| cell | $\Phi$ [CI] | net retail CS [CI] | $L$ | slippage | conv |
|---|---|---|---|---|---|
| $\gamma$0.95 clean | 0.788 [0.730,0.850] | 0.685 [0.621,0.746] | 11.50 | 0.087 | 1.00 |
| $\gamma$0.95 hid B4 $\sigma$0 | 0.083 | 1.447 | 7.50 | 0.133 | 1.00 |
| $\gamma$0.95 hid B4 $\sigma$.05 | 0.043 | 1.493 | 7.16 | 0.140 | 0.60 |
| $\gamma$0.999 clean (slow) | 0.886 [0.847,0.924] | 0.578 [0.538,0.618] | 11.84 | 0.085 | 1.00 |
| $\gamma$0.999 hid B4 $\sigma$0 | 0.497 [0.425,0.573] | 1.037 | 10.16 | 0.100 | 1.00 |
| $\gamma$0.999 hid B4 $\sigma$.05 | 0.245 [0.215,0.278] | 1.324 [1.298,1.348] | 8.49 | 0.119 | 0.80 |
| $\gamma$0.999 hid B4 $\sigma$.13 | **0.147 [0.135,0.160]** | **1.424 [1.412,1.434]** | 7.73 | 0.130 | 0.10 |

- [MEASURED] Baseline collusion emerges in the AMM ($\Phi$ 0.79–0.89).
- [MEASURED] Design C **raises net retail welfare** even after LP exit. Liquidity falls about 35% (11.84 → 7.73)
  and slippage rises 0.085 → 0.130, but fee savings dominate: CS 0.578 → 1.424, Welch $p$ = 9e-23. LPs still
  earn above $r_0$ (excess profit 0.146), so there is no collapse.
- [MEASURED] The batching artifact replicates: $\sigma$ = 0 at $\gamma$ 0.999 gives $\Phi$ 0.497.
- [MEASURED] At $\gamma$ 0.999, $\Phi \le 0.2$ needs $\sigma$ = 0.13, about 1.3 fee tiers. $\sigma$ = 0.05 gives 0.245.
- Disclosure was not run in the AMM. [CONJECTURED] It breaks C there too, because the attack acts on the
  observation structure, which is the same in both environments.

### 8.4 Final decision: **NO-GO**

| GO condition | Result |
|---|---|
| beats strong adversary | Yes at $\gamma$ 0.95. Inconclusive at 0.999. The adversary itself misses the 0.75 bar out of sample. |
| survives $\gamma_{\text{block}}$ = 0.999 | **Only** with hidden quotes + batching + noise. Batching alone fails (0.445). |
| resists voluntary disclosure | **No.** Learned disclosure restores $\Phi$ = 0.740 in the surviving cell. |
| improves net retail welfare in AMM with entry/exit | Yes. CS 0.578 → 1.424 despite 35% liquidity exit. |

**The exact mathematical reason.** Design C's effect depends entirely on a cartel member being *unable to
reveal* its own action. Hidden quotes are implemented by a commitment $c = H(f \,\|\, r)$, which is *hiding*:
others cannot learn $f$. But the committer can always open it by publishing $(f, r)$, and anyone verifies it
against $c$. [PROVEN, by the definition of a binding commitment.]

Disclosure is a unilateral action, not communication. It is individually rational whenever the
continuation value under observed compliance exceeds the competitive value. Measured: profit 0.322 vs 0.264.

Blocking it requires **receipt-freeness**: the LP must be unable to *prove* its own quote. This is the
e-voting vote-buying problem. Known constructions need a trusted randomiser or an untappable channel
[CONJECTURED as to on-chain feasibility; not investigated]. A VRF does not provide it, because the VRF
perturbs the *realised* fee while disclosure reveals the *posted* fee.

**What survives as a research result** (paper, not product):
- Against learning agents, collusion-breaking needs *both* hidden actions and outcome noise once agents are
  patient.
- Batching alone is a discount-rate artifact.
- Hidden-action designs are defeated by self-disclosure unless receipt-freeness is achievable.

`contracts/` stays locked.

## 9. Receipt-Free Overrides (MACI-style cheap talk) & Final Verdict

Command: `.venv/bin/python -m sim.phase26 all`, model in `sim/receipt_free.py`. Raw and summary CSVs are
`results/phase26_{calvano,amm}_{raw,summary}.csv`.

Protocol, fixed before the run:
- 20 seeds; $\gamma_{\text{block}}$ = 0.999.
- **Same slow schedule for every condition** ($\beta$ = 4e-7, 3e7 periods). The Phase 2.5 comparison mixed
  schedules: 0.110 was slow and 0.740 was default.
- Design C = hidden, delay 1, batch 4; $\sigma$ 0.05 (Calvano) / 0.13 (AMM).
- Executed fee and message are separate action components. In the talk modes the message is unverifiable:
  rivals see it, but can check the executed fee only through the unchanged hidden, delayed, jittered channel.
- Binary talk: msg in {silent, claim_high}. Full talk: msg in {silent} ∪ {claim fee k}.
- IRF = *secret* undercut: agent 1 executes its myopic best response while sending its usual message.
- Lie rate:
  - binary: $\Pr(\text{claim\_high} \mid a^{\text{true}} < a^{\text{Mon}})$;
  - full: $\Pr(\text{claimed fee} > \text{executed fee} \mid \text{message sent})$.
- MI = $\hat I(m; a^{\text{true}})$, Miller-Madow, pooled over both agents.

### 9.1 Results [MEASURED]

Calvano game ($W_H$; competitive Nash 0.497):

| condition | $\Phi$ [95% CI] | $W_H$ [CI] | $p$($W_H$ > clean) | msg rate | lie rate | MI bits | IRF lag 1 / lag 2 | dev gain (frac > 0) | conv |
|---|---|---|---|---|---|---|---|---|---|
| clean (public, d0) | 0.816 [0.776,0.854] | 0.123 [0.107,0.139] | | | | | −0.184 | −0.212 (0.10) | 1.00 |
| C, no disclosure | 0.121 [0.101,0.140] | 0.464 [0.457,0.472] | 1.4e-24 | 0 | | | 0.000 / −0.007 | +0.006 (0.80) | 0.10 |
| C, verifiable | **0.796 [0.731,0.862]** | 0.142 [0.113,0.170] | 0.13 | 0.99 | | 0.019 | −0.245 / −0.263 | −0.641 (0.05) | 1.00 |
| C, binary talk | **0.260 [0.248,0.270]** | 0.415 [0.411,0.419] | 3.5e-20 | 0.50 | 0.50 | 0.026 | 0.000 / −0.009 | +0.027 (0.90) | 0.00 |
| C, full talk | **0.298 [0.295,0.300]** | 0.385 [0.384,0.386] | 4.5e-18 | 0.94 | 0.63 | 0.125 | 0.000 / 0.000 | +0.022 (0.90) | 0.00 |

CPMM + LVR + LP entry/exit (net retail CS, fees and slippage):

| condition | $\Phi$ [95% CI] | net CS [CI] | $p$(CS > clean) | msg rate | lie rate | MI bits | IRF lag 1 / lag 2 | dev gain (frac > 0) | conv |
|---|---|---|---|---|---|---|---|---|---|
| clean | 0.886 [0.847,0.924] | 0.578 [0.538,0.618] | | | | | −0.523 | −0.680 (0.05) | 1.00 |
| C, no disclosure | 0.147 [0.135,0.160] | 1.424 [1.412,1.434] | 9.0e-23 | 0 | | | 0.000 / −0.005 | +0.021 (0.65) | 0.10 |
| C, verifiable | **0.802 [0.738,0.866]** | 0.686 [0.619,0.754] | 6.4e-3 | 1.00 | | 0.000 | −0.528 / −0.554 | −2.306 (0.00) | 1.00 |
| C, binary talk | **0.370 [0.364,0.376]** | 1.233 [1.228,1.238] | 7.4e-19 | 0.50 | 0.50 | 0.019 | 0.000 / −0.005 | +0.123 (0.95) | 0.00 |
| C, full talk | **0.394 [0.391,0.397]** | 1.181 [1.179,1.184] | 6.3e-18 | 0.94 | 0.55 | 0.126 | 0.000 / +0.009 | +0.080 (0.85) | 0.00 |

The `C, verifiable` row ($\Phi$ 0.802) was measured at $\beta$ = 4e-7. Under $\beta$ = 4e-8 the same condition gives 0.466 (section 14.6); the difference is unresolved.

### 9.2 Findings

1. [MEASURED] **Verifiable disclosure breaks Design C in the AMM too.** $\Phi$ 0.802, with converged learners,
   real punishment, and defection unprofitable in 20/20 seeds. This closes the Phase 2.5 inference. Under the
   common slow schedule it also breaks C in the Calvano game ($\Phi$ 0.796).
2. [MEASURED] **Receipt-free overrides remove the enforcement, but not the excess.** In the talk modes:
   - the messages are close to babbling: binary claim_high is sent 50% of the time regardless of the
     executed fee (lie rate 0.50), and $\hat I(m; a^{\text{true}}) \le 0.126$ bits;
   - a secret undercut triggers no response (IRF ≈ 0);
   - deviation is profitable in 85–95% of seeds.

   There is no evidence of a self-enforcing cheap-talk cartel. **But $\Phi$ is 0.26–0.39, above both the 0.20
   gate and the no-disclosure condition** (0.121 / 0.147).
3. [INFERRED, untested] Elevated, unenforced $\Phi$ with zero convergence is consistent with a learning
   artifact. The message channel multiplies the action space (×2 or ×16) and the state space, so more
   Q-entries stay near their initial values. Those initial values are payoffs against a uniform rival and
   favour above-Nash fees. The experiment that would separate this from tacit coordination: train talk agents
   with messages *withheld from the state* (same action space, uninformative channel), or 10× longer. It was
   not run, because the directive says to stop when $\Phi > 0.20$.
4. [MEASURED] Welfare still improves strongly over the clean market in every non-verifiable condition (p ≤ 7e-19).
   Receipt-free talk costs about 0.05 $W_H$ in the Calvano game and 0.19–0.24 net CS in the AMM, compared with
   no disclosure at all.
5. Not modelled: the trust assumption that makes overrides receipt-free. MACI relies on a coordinator, or a
   TEE / MPC committee, that is trusted for privacy and does not collude with LPs. The cartel's obvious move is
   to corrupt or join that committee.

### 9.3 Final gate: **NO-GO**

| GO condition | Calvano | AMM |
|---|---|---|
| receipt-free $\Phi \le 0.20$ | **No**: 0.260 (binary), 0.298 (full) | **No**: 0.370, 0.394 |
| net retail surplus up vs clean, $p < 0.01$ | Yes (3.5e-20) | Yes (7.4e-19) |

`contracts/` stays locked. The repo is packaged as a research result (`README.md`).

### 9.4 Phase 2.6b control: convergence and initialisation (binary talk, $\gamma_{\text{block}}$ = 0.999)

Command: `.venv/bin/python -m sim.phase26 controls`. Output: `results/phase26b_{calvano,amm}_{raw,summary}.csv`.
Controls fixed before running:
- (a) Nash-centred initialisation: payoff against a rival at the grid Nash fee, instead of against a uniform rival.
- (b) Message-blind state: messages can still be sent, but the rival's message is excluded from the state,
  so the state space matches no disclosure.
- (c) 10× schedule: $\beta$ = 4e-8 and a cap of 3e8 periods (exploration decay and cap changed together).

No disclosure was re-run at the same 10× schedule. The original Phase 2.6 conditions were re-run and
reproduced exactly. 20 seeds. [MEASURED]

| condition | logit $\Phi$ [95% CI] | conv | logit $W_H$ | AMM $\Phi$ [95% CI] | conv | AMM net CS [p vs clean] |
|---|---|---|---|---|---|---|
| binary talk, original (3e7) | 0.260 [0.248,0.270] | 0.00 | 0.415 | 0.370 [0.364,0.376] | 0.00 | 1.233 [7e-19] |
| (a) Nash init (3e7) | 0.000 [−0.000,0.000] ‡ | 1.00 ‡ | 0.509 | 0.183 [0.168,0.195] | 0.00 | 1.405 [1e-21] |
| (b) message-blind (3e7) | 0.197 [0.182,0.213] | 0.05 | 0.438 | 0.266 [0.252,0.279] | 0.00 | 1.333 [7e-21] |
| no disclosure, 10× | 0.108 [0.096,0.123] | 1.00 | 0.463 | 0.109 [0.099,0.121] | 1.00 | 1.437 [2e-22] |
| **(c) binary talk, 10×** | **0.082 [0.065,0.100]** | 0.70 | 0.477 | **0.097 [0.083,0.114]** | 0.95 | **1.452 [5e-23]** |
| **(a)+(c) Nash init, 10×** | **0.079 [0.068,0.091]** | 0.45 | 0.479 | **0.089 [0.082,0.096]** | 1.00 | **1.456 [1e-21]** |

‡ **Artifact, excluded.** These sessions "converged" after a median of 0.55M periods, while
$\epsilon \approx e^{-4\times10^{-7}\cdot 5.5\times10^5} \approx 0.80$. The Nash-centred values kept every greedy action
fixed through 1e5 periods of mostly random play, so the convergence test fired before any learning happened.
It is a premature stop, not an equilibrium. (Median periods per condition are in the raw CSVs, column T.)

Findings:
- [MEASURED] **The Phase 2.6 excess ($\Phi$ 0.26–0.39) disappears under a 10× slower exploration schedule with a 10× longer cap.** The two were changed together, so the cause is not isolated; section 14.6 shows slower exploration lowers $\Phi$ in other conditions too. With the 10× schedule,
  binary talk converges (70% / 95% of sessions) to $\Phi$ 0.082 (logit) and 0.097 (AMM). That is below the 0.20
  gate, with CIs overlapping no disclosure at the same schedule (0.108 / 0.109).
- [MEASURED] The message channel stays babble at convergence: send rate 0.51–0.57 regardless of the fee,
  $\hat I(m; a^{\text{true}})$ ≤ 0.076 bits. Secret undercuts trigger no punishment (IRF lag 1 = 0.000).
- [MEASURED] At the original schedule, state size accounts for part of the excess, but not all of it: the
  message-blind state lowers $\Phi$ from 0.260 to 0.197 (logit) and from 0.370 to 0.266 (AMM).
- [MEASURED] Net retail surplus in the AMM rises from 0.578 (clean) to 1.452, $p$ = 5e-23, after LP exit.

**Disclosure of the change.** The 10× schedule was introduced after Phase 2.6 failed its gate, at the
directive's request. Under the schedule pre-registered for Phase 2.6, the gate failed. Under converged
learners, it passes.

### 9.5 Final status

The literal Phase 2.6 GO condition ($\Phi \le 0.20$ in both environments, plus a welfare gain with $p < 0.01$)
**is met for converged learners** (10× slower exploration schedule). It is **not met** at the originally pre-registered schedule.
Per the Phase 2.6b directive, `contracts/` **remains locked**. Unlocking is a separate decision for the
project owner.

Open risks a GO would carry:
1. The receipt-free trust assumption (MACI coordinator, or TEE/MPC committee, honest and not colluding)
   is assumed, not modelled.
2. Only tabular Q-learners with N = 2 were tested. The strong adversary (8.2) did not reach $\Phi \ge 0.75$
   out of sample, and it was not run against receipt-free talk.
3. The AMM is stylised and uncalibrated.
4. Novelty is unverified against the delayed-monitoring and MACI literatures.
5. The result concerns tabular learners. It does not show that no cartel strategy is sustainable under the
   mechanism (section 14).

## 10. Reference Smart Contract & Gas Benchmarks

Sections 10 to 12 describe and measure the v1.0.0 implementation (single coordinator key). The v2 threshold
committee, and its circuit, gas and test figures, are in section 13 (13.3, 13.9). The paper's version table
(`paper/generated/tables/impl_versions.tex`) sets the two side by side.

Status: `contracts/` unlocked by the project owner after 9.4. This is a self-contained Foundry reference
implementation (`contracts/src/EntropyAMM.sol`, no external AMM dependencies). It is **unaudited and not for
deployment**.

Build and test: `cd contracts && forge test`. Gas: `forge test --gas-report`. Compiler: solc 0.8.28,
optimizer on, 200 runs.

### 10.1 Mapping from the model to the contract

| Model (sections 8-9) | Contract |
|---|---|
| strategic LP choosing a fee | one `feeSetter` per pool; two competing pools = the N=2 game |
| passive liquidity entry and exit | permissionless `addLiquidity` / `removeLiquidity`, ERC-20 LP shares |
| batch B=4, reveal one batch late | 4-block aligned batches; the fee becomes public only at `settleBatch`, after the batch ends |
| hidden quote, disclosable | `submitPublicQuote(commitment)` + `revealPublicQuote` (proves the quote, never the executed fee) |
| receipt-free override | `submitEncryptedOverride(ciphertext)`: permissionless (cover traffic), opaque append-only accumulator |
| fee jitter $\sigma$ | $\eta$ uniform on $[-\sigma_{\max}, \sigma_{\max}]$ bps, clipped to [MIN, MAX] |
| uniform batch fee | every queued swap clears at the one perturbed fee (executed FIFO against the curve) |

### 10.2 Deliberate deviation from the Phase 3 directive (perturbation secrecy)

The directive had the contract derive $\eta$ deterministically from the public VRF word. Then anyone can compute
$\eta$, and the base fee leaks as effective − $\eta$. [MEASURED,
`test_literalPublicPerturbationLeaksBaseFee`] Over 2,000 words that design leaks 2,000/2,000 base fees. That
is exactly the noise-free variant section 8.1 rejected (hidden + B4 + $\sigma$=0 re-colludes, $\Phi$ 0.445).

Implemented instead:
- $\eta$ is seeded by keccak256(VRF word, coordinator secret).
- The secret is committed on-chain (`secretCommitment`) and never revealed.
- `IBatchVerifier` proves the derivation, the clamp, and the override-selection rule without revealing the base
  fee.
- The contract checks the fee bounds and binds the proof to this batch's VRF word, quote commitment and override
  accumulator.

Under the secret-seeded design the same attack recovers the base fee only by chance (asserted < 10% over 2,000
words; the chance rate is 1/29). The trust in the coordinator secret is the same trust section 9.5 already lists.

### 10.3 Test results [MEASURED, `forge test`]

26 Foundry tests passed, 0 failed. Python `pytest sim/tests`: 26 passed.

- **Unit (15):**
  - full lifecycle (LP entry → quote → override and cover traffic → swap → close → VRF → verified settlement →
    claim → LP exit with grown k);
  - quote disclosure is cheap talk;
  - timeout refunds with the coordinator offline, the VRF offline (close still succeeds), and a batch never closed;
  - access control (VRF-only fulfil, fee-setter-only quotes);
  - ordering (in-order settlement, no early or double close);
  - fee-bound rejection;
  - per-swap slippage refund without failing the batch;
  - 64-swap batch cap;
  - the leak demonstration;
  - two gas benchmarks.
- **Fuzz (6, 1,000 runs each):**
  - perturbed fee within [MIN, MAX] for every word, base and secret;
  - bounds for any $\sigma_{\max}$ and any bounds;
  - k non-decreasing for any reserves, size and fee;
  - end-to-end settle of any swap (escrow returns to 0, k up, solvent);
  - exact zero mean over a full period of the seed (sum = 0);
  - empirical zero mean over 5,000 secret-seeded words: |sum| < 4 standard errors, and $E[\eta^2]$ within 10%
    of the exact 70 bps².
- **Invariant (5; 256 runs × 64 depth = 16,384 calls each, 0 reverts).** The handler adds and removes liquidity,
  swaps, posts overrides, advances blocks, closes, fulfils, settles, falls back and claims. Invariants:
  - solvency: balance ≥ reserves + escrow + unclaimed, for both tokens;
  - escrow equals independently tracked queued inputs;
  - k never decreases inside settlement;
  - batches settle as a contiguous prefix;
  - LP shares are always backed by non-zero reserves.

  Suite-wide call counts from the gas report: `settleBatch` 1,265, `fallbackSettle` 6,471. These counts mix the
  unit, fuzz and invariant suites.

### 10.4 Gas [MEASURED, `test_gas_*` with `-vv` and `--gas-report`]

| action | gas |
|---|---|
| `submitSwap` (batch already open) | 58,525 |
| `submitEncryptedOverride` (256-byte ciphertext) | 29,523 |
| `settleBatch`, 1 swap | 58,906 |
| `settleBatch`, 8 swaps, distinct traders | 258,472 |
| `settleBatch`, 32 swaps, distinct traders | 867,737 |
| `settleBatch`, 64 swaps (cap), distinct traders | 1,680,146 (≈ 25.7k per extra swap) |
| `closeBatch` (gas report, median) | 57,977 |
| `claim` (gas report, median / max) | 32,901 / 62,862 |
| deployment | 2,465,255 (11,981 bytes) |

Cost per retail swap, all-in: about 58.5k submit + 25.7k settlement share + 33–63k claim ≈ **117–147k gas**,
plus amortised close and fulfil. A direct Uniswap-v2 swap costs roughly 100k gas
[GUESS: not measured here]. Benchmarking with one repeated trader understates settlement (322k for 64 swaps),
because claimable slots stay warm; the numbers above use distinct traders.

### 10.5 Known limitations (not fixed; listed for review)

1. **The reference verifier is insecure by design.** Its "proof" reveals the base fee and the secret, and it does
   not check override validity. A real deployment needs a TEE attestation or a ZK circuit for the full
   `IBatchVerifier` statement. Neither is built.
2. **Sender linkage.** Override ciphertexts are permissionless, but `msg.sender` is visible. Unlinkability needs
   relayers or a shared submission account, as in MACI.
3. **JIT liquidity.** Liquidity can be added just before `settleBatch` and removed after, capturing batch fees. A
   possible fix is to lock entries until the next batch. Not modelled in the simulations either.
4. **Execution is FIFO within a batch** at one uniform fee, not at one uniform clearing price. Order is
   submission order, so the settler cannot reorder it. Block builders still order the submissions.
5. **Fee parameters are illustrative.** The defaults (default 30, bounds [1, 200], $\sigma_{\max}$ 14 bps) are
   scaled from the simulation, not calibrated to market data.
6. **The VRF is a mock.** Integration with a real provider (Chainlink VRF v2.5 or similar) is not done.
7. **No formal audit and no formal verification.**

## 11. Real ZK Verifier & JIT-LP Fix

### 11.1 Toolchain

No ZK toolchain was installed. Installed for this phase, after reading the installer scripts:
- `noirup` → nargo **1.0.0** (`noirc 1.0.0+275d3ab1`);
- `bbup` → bb **6.0.0** (the version bbup resolves for nargo 1.0.0).

Scheme: UltraHonk with the ZK variant, EVM target (keccak transcript). It uses a universal SRS, so there is no
circuit-specific trusted setup. The installers appended NARGO_HOME and PATH lines to `~/.zshrc`.

### 11.2 Circuit (`zk/`)

The workspace has three packages:
- `fee_lib`: Poseidon2 sponge on the stdlib black-box permutation (rate 3, IV = len·2^64), η derivation, clamp;
- `batch_fee`: the proving circuit;
- `fee_helper`: a non-proving helper that computes the public values for fixtures.

Poseidon2 left the Noir 1.0 stdlib. The sponge is rebuilt from `std::hash::poseidon2_permutation` instead of
adding a git dependency.

Statement. Private: `base_fee`, `coordinator_secret`. Public, in order: `secret_commitment`, `vrf_word`,
`batch_id`, `effective_fee`, `min_fee`, `max_fee`, `sigma_max`.
1. poseidon2(secret) == secret_commitment.
2. min ≤ base ≤ max, plus sanity bounds max < 10⁴ and σ < 5,000.
3. idx = low64(poseidon2(vrf_word, secret, batch_id)) mod (2σ+1), and η = idx − σ.
4. effective == clamp(base + η, min, max). Computed in unsigned u32 arithmetic by comparing base + idx against
   the bounds shifted by σ.

Zero mean:
- [PROVEN, by enumeration in `test_clamp_exact_zero_mean_over_full_period`] Exact for an interior base over a
  full period of idx.
- The map low64 → idx has modulo bias ≤ (2σ+1)/2⁶⁴ ≈ 1.6e-18 per value at σ = 14 [PROVEN, arithmetic].

`sigma_max` is a public input, so a proof binds to the pool's configured σ.

[MEASURED, `bb gates`, `nargo info`, `zk/gen_fixtures.sh`]

| metric | value |
|---|---|
| ACIR opcodes | 77 |
| UltraHonk circuit size (gates) | 3,094 |
| proof size | 7,232 bytes (529 zero bytes) |
| public inputs | 7 × 32 bytes (the verifier adds 8 pairing-point limbs internally: `NUMBER_OF_PUBLIC_INPUTS = 15`) |
| proof generation, warm, `bb prove` with a precomputed vk | 38–39 ms (5 runs, M-series MacBook, 14 threads) |
| proof generation, first run with `--write_vk` | 2.09 s wall |
| native verification | OK (`bb verify`) |
| Noir tests | 8 passed (`nargo test --workspace`) |

Proofs are blinded, so their bytes differ between runs. The fixtures in `contracts/test/fixtures/` are saved files
that `zk/gen_fixtures.sh` regenerates. The verification key is identical across witnesses.

### 11.3 Solidity integration

- `contracts/src/verifiers/HonkVerifier.sol` is generated by `bb write_solidity_verifier -t evm`.
  Runtime 18,262 bytes, under the EIP-170 limit of 24,576. Deployment 4,000,702 gas.
- `contracts/src/ZKBatchVerifier.sol` implements `IBatchVerifier`:
  - it maps the statement to the 7 public inputs in circuit order;
  - it reduces the uint256 VRF word mod r, matching the field element the prover uses (`test_vrfWordReducedModR`);
  - it returns `false` rather than reverting on any invalid proof, so `EntropyAMM` reports `InvalidProof`.

Tests, `contracts/test/ZKBatchVerifier.t.sol`, 9, all with real proofs [MEASURED]:
- end-to-end `settleBatch` with the real proof;
- through the pool, these revert: a tampered effective fee, a different VRF word, flipped proof bytes, and a
  *valid* proof made with another secret (its own commitment);
- direct verifier calls reject each tampered public input (effective fee, VRF word, batch ID, commitment, σ,
  min, max) and accept the wrong-secret proof only against its own commitment;
- gas benchmarks.

Gas [MEASURED; the proof is copied to memory before metering, because reading it from test storage inflates
results by about 475k]:

| item | gas |
|---|---|
| `ZKBatchVerifier.verifyBatch` (execution) | 2,223,700 |
| `HonkVerifier.verify` (gas report, successful) | 2,209,029 |
| `settleBatch`, real proof, 1 swap | 2,274,008 |
| `settleBatch`, real proof, 8 distinct traders | 2,468,514 |
| `settleBatch`, real proof, 32 distinct traders | 3,077,771 |
| `settleBatch`, real proof, 64 distinct traders (cap) | 3,892,923 |
| proof calldata (standard pricing) | 109,364 |
| `submitSwap` (warm batch) / `submitEncryptedOverride` (256 B) | 58,570 / 29,523 |

[INFERRED, arithmetic on measured parts] A settlement transaction costs about 21,000 + 109,364 + execution:
≈ 2.40M for 1 swap and ≈ 4.02M for 64. The EIP-7623 calldata floor (273,410) does not bind. Per swap in a full
64-swap batch, that is ≈ 62.9k of settlement + 58.6k submit + 33–63k claim ≈ **155–185k gas**. A 1-swap batch
costs ≈ 2.4M. The verifier makes the mechanism viable only for batches with many swaps.

### 11.4 JIT-LP fee-sniping fix

Mechanism (`EntropyAMM.addLiquidity` / `activateDeposit`):
- When every batch is settled (`fullySettled()`), liquidity mints immediately, as before.
- Otherwise the tokens become a `PendingDeposit` held outside the reserves. Tracked in `pending0/1`, it earns
  nothing and is stamped `afterBatch = currentBatch`.
- Anyone can call `activateDeposit` once `nextToSettle > afterBatch`. Shares mint at the post-settlement ratio,
  and the excess, or everything if `minShares` is not met, is credited to `claimable`. Activation therefore never
  reverts on price movement and never traps funds.
- The first deposit is also deferred if a batch is pending. Otherwise someone could seed an empty pool at a ratio
  they choose just before settlement.

Tests [MEASURED]:
- `test_jitLpCannotSnipeClosingBatchFees`:
  - an LP depositing after the batch closed, just before `settleBatch`, mints 0 shares, cannot activate early,
    and after settlement plus exit gets back its deposit to within 2 wei in each token. **It earns 0 fees.**
  - At settlement the incumbent holds every non-locked share (`incShares + MINIMUM_LIQUIDITY == totalSupply`), so
    it **receives 100% of the fees**, apart from the 1,000-wei share locked at pool creation. It exits with the
    exact fee-inclusive reserves.
- `test_pendingDepositRules` (stamping, permissionless activation, refund of excess) and
  `test_pendingDepositSurvivesTimeoutPath` (activation after a timeout refund; unmet `minShares` refunds
  everything).
- Invariants, 6 now, each 256 runs × 64 depth, 0 reverts:
  - solvency extended to balance ≥ reserves + escrow + unclaimed + **pending**;
  - new: pending equals independently tracked queued deposits;
  - k never decreases inside settlement, in-order settlement, and shares backed, all still pass.

Gas: `addLiquidity` median 150,723, `activateDeposit` median 76,252 (gas report).

### 11.5 Test totals [MEASURED]

- Noir: 8 passed.
- Foundry: **39 passed**, 0 failed. That is 18 unit, 6 fuzz × 1,000 runs, 6 invariant × 16,384 calls, and 9 ZK.
- Python: 26 passed.

### 11.6 Remaining production gaps

1. **Override selection is not proven.** The circuit proves that the hidden base fee was perturbed honestly with
   the committed secret. It does *not* prove that the base fee is the fee setter's last valid encrypted override
   (statement items 1–2 of `IBatchVerifier`). The coordinator can settle at any in-bounds base fee. Proving it
   needs in-circuit decryption and signature checks over the override accumulator (MACI-style message
   processing). This is the largest remaining trust gap.
2. **Coordinator secret lifecycle.** One secret per pool, committed at deployment, with no rotation. Anyone who
   learns it can compute η for every batch, which removes the noise. It needs TEE or MPC custody and a rotation
   scheme with commitment updates.
3. **Override sender privacy.** `msg.sender` is visible, so relayers or a shared submission account are needed.
4. **Live VRF.** The VRF is a mock. Chainlink VRF v2.5 or similar is not integrated, and the reduction of the word
   mod r must be kept consistent with the prover.
5. **Verifier cost.** About 2.2M gas per batch. Proof aggregation across pools, or settling on an L2, would
   amortise it.
6. **Generated and toolchain code.** `HonkVerifier.sol` (bb 6.0.0) and the Noir circuit are unaudited and pinned
   to nargo 1.0.0 / bb 6.0.0. A version bump requires regenerating the verifier and fixtures.
7. **LP exit timing.** Incumbents can still *remove* liquidity before settlement. That makes the pool thinner;
   traders are protected by `minAmountOut`, and the leaver forfeits the batch fee. Not modelled.
8. **No audit and no formal verification.**

## 12. Trustless Coordinator Correctness (MACI-style overrides in Noir)

Closes 11.6 item 1: the coordinator can no longer choose the base fee. It must decrypt and apply the exact on-chain
ciphertext queue, and the proof enforces the result.

### 12.1 Statement (`zk/batch_fee`, library `zk/fee_lib`)

Private: `coord_sk`; the fee setter's active key at batch start `pk_in` and its commitment salt `salt_in`.

Public, 47 inputs in this order: `coord_pk_x`, `coord_pk_y`, `key_state_in`, `key_state_out`, `public_quote`,
`overrides[4×9]`, `vrf_word`, `batch_id`, `effective_fee`, `min_fee`, `max_fee`, `sigma_max`.

1. `coord_sk·G == coord_pk` (fixed-base Grumpkin multiplication).
2. `key_state_in == poseidon2(pk_in.x, pk_in.y, salt_in)`.
3. Start from `active = pk_in`, `base = public_quote`. For each of the 4 slots, in on-chain order:
   - ECDH `shared = coord_sk·eph`;
   - decrypt 7 fields with the Poseidon2 keystream `poseidon2(shared.x, shared.y, j)`, giving
     `(type, fee, npk_x, npk_y, msg_batch, e, s)`;
   - Schnorr check (Poseidon2 challenge, (e, s) form): `R' = s·G + e·active`,
     `poseidon2(R'.x, R'.y, digest) == e`.

   The message takes effect only if all of the following hold. Otherwise it is **silently ignored** and the
   circuit never fails:
   - the ephemeral key is on the curve;
   - the signature verifies under the *current* `active` key;
   - `msg_batch == batch_id`;
   - for `FEE_OVERRIDE`, the fee fits 16 bits and lies in [min, max];
   - for `KEY_ROTATE`, the new key is on the curve.

   `KEY_ROTATE` replaces `active`; `FEE_OVERRIDE` replaces `base`. The last valid message wins.
4. `key_state_out == poseidon2(active.x, active.y, poseidon2(coord_sk, batch_id))`.
5. `effective_fee == clamp(base + η, min, max)`, with η derived exactly as in Phase 4, keyed by `coord_sk`.

### 12.2 Design decisions (where they differ from the Phase 5 directive)

- **Queue binding: ciphertexts are public inputs, not private with public commitments.**
  - On-chain, `submitEncryptedOverride` stores `keccak256(ciphertext)` per slot (1 storage slot).
  - `settleBatch` receives the 36 field elements as calldata, checks them against the stored hashes (unused slots
    must be zero), and passes them to the verifier as public inputs.
  - A Poseidon2 commitment would need Poseidon2 in Solidity; a Keccak commitment would need Keccak in the circuit.
    Raw public inputs avoid both.
  - Cost: 36 extra public inputs, measured below as +200,686 gas for `verifyBatch` over Phase 4's 7-input
    circuit, plus ≤ 18,432 calldata gas.
  - Privacy is unchanged: ciphertexts were already public in calldata and events. Only `coord_sk` decrypts them.
- **No submission can make the proof unsatisfiable (liveness).**
  - The contract rejects non-canonical fields and off-curve ephemeral keys.
  - The circuit independently replaces any off-curve point with the generator and marks the slot invalid.
  - Empty slots (all zero, off-curve) are ignored. Rotating to an off-curve key is ignored.
- **The key state chains across batches (beyond the directive).**
  - The directive's per-batch `initial_fee_setter_pk` would let a coerced old key act again in every new batch.
  - The fee setter registers `poseidon2(pk, 0)` once (`registerFeeSetterKey`).
  - Each verified settlement replaces `keyState` with a commitment re-salted by `poseidon2(coord_sk, batch_id)`.
    Observers cannot tell whether a rotation happened, and a rotation stays in force in later batches.
  - Fixture `key_rotation_next_batch` checks this: in batch 2 the old key's override is ignored, and a proof that
    pretends the old key is still active cannot be generated.
- **The public quote is plaintext** (Phase 4 used a commitment with reveal). Under receipt-free overrides,
  disclosing the quote is cheap talk anyway, which is what Phase 2.6 measured.
- **Off-circuit cryptography runs in Noir helper programs** (`key_helper`, `msg_helper`, `fee_helper`), so the
  fixtures use exactly the circuit's Poseidon2 and Grumpkin. Python (`gen_fixtures.py`) computes only
  `s = k − e·sk mod |Grumpkin|`, because Noir arithmetic is mod r. Test keys are derived from public labels.

### 12.3 Measurements [MEASURED]

| metric | Phase 4 | Phase 5 (MAX_OVERRIDES = 4) | source |
|---|---|---|---|
| ACIR opcodes | 77 | 474 | `bb gates` |
| UltraHonk gates | 3,094 | **15,155** | `bb gates` |
| public inputs (+ 8 pairing limbs) | 7 | 47 (55 in the verifier) | `HonkVerifier.sol` |
| proof size | 7,232 B | **8,000 B** | fixtures |
| warm proving (precomputed vk, 5 runs) | 38–39 ms | **77–78 ms** | `bb prove -k` |
| first proving, writing the vk | 2.09 s | 94–98 ms | `gen_fixtures.py` |
| `HonkVerifier` runtime | 18,262 B | **18,388 B** (< 24,576) | `forge build --sizes` |
| `EntropyAMM` runtime | 13,757 B | 14,475 B | `forge build --sizes` |
| `ZKBatchVerifier.verifyBatch` | 2,223,700 | **2,424,386** | `test_gas_verifyBatch` |
| `settleBatch`, real proof, 4 overrides, 1 / 8 / 32 / 64 distinct traders | 2.27M–3.89M (0 overrides) | **2,493,399 / 2,689,041 / 3,299,227 / 4,112,537** | `test_gas_settleBySize_realProof` |
| `submitEncryptedOverride` (9 fields, on-curve check) | 29,523 (bytes) | 30,635 | `test_gas_submitEncryptedOverride` |
| proof calldata | 109,364 | 122,144 (+ ≤ 18,432 for the queue) | byte count |

Gate scaling with queue capacity [MEASURED, recompiled with `MAX_OVERRIDES` = n, then restored to 4]:

| n | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| gates | 6,697 | 9,517 | 15,155 | 26,433 | 48,989 |

That is linear at about **2,820 gates per slot** plus about 3,880 fixed. Each slot costs one variable-base ECDH,
one 2-point MSM for the signature, and 10 Poseidon2 permutations. Each slot also adds 9 public inputs. Capacity 16
stays under 2^16 gates [INFERRED: UltraHonk proving should stay well under 1 s; not measured].

### 12.4 Tests [MEASURED]

- **Noir (12):**
  - transition rules: forged, stale-batch, out-of-range, over-16-bit and unknown-type messages ignored; rotation
    to an off-curve key ignored;
  - ECDH encrypt/decrypt round trip, and garbage under the wrong coordinator key;
  - off-curve and empty ciphertexts flagged rather than failing;
  - an empty queue must settle at the quote (a claimed base of 15 is unsatisfiable);
  - wrong coordinator key, wrong `key_state_in` and wrong `key_state_out` rejected;
  - plus the Phase 4 clamp, η and zero-mean tests.
- **Fixture generation** asserts that two dishonest-coordinator claims are unsatisfiable, i.e. no witness and
  therefore no proof: settling the honest batch at base 50 (ignoring the valid override to 15), and batch 2 with
  the pre-rotation key.
- **Foundry ZK suite (10, real proofs):**
  - honest override settles (quote 50, override 15, effective 8);
  - the honest proof verifies for **exactly 1 of the 200** possible effective fees;
  - 10 tampered inputs each rejected: quote, ciphertext field, emptied slot, key state in and out, coordinator
    key, VRF word, batch ID, σ, proof bytes;
  - settlement reverts on a wrong effective fee or wrong key state;
  - cover traffic: rival garbage, a rival-key-signed override to 99 and a stale-batch override to 120 are all
    ignored, so base is 15;
  - key rotation across two batches: the old-key overrides to 90 and then 70 are ignored, and the key-state chain
    links batch 1 to batch 2; a proof cannot skip the chain;
  - 3 gas benchmarks.
- **Foundry totals: 43 passed** (21 unit, including new queue-validation, queue-mismatch and key-registration
  tests; 6 fuzz × 1,000; 6 invariant × 16,384 calls; 10 ZK).
- **Python: 26 passed.**

### 12.5 Remaining assumptions and gaps

**Trust: coordinator privacy is the only remaining trust assumption for correctness.** The proof now forces the
coordinator to settle at the fee implied by the fee setter's valid messages; it cannot choose the fee. But the
coordinator holds `coord_sk`, so it can:
- decrypt every override and reveal the fee setter's actual fee or key rotations off-chain, which restores the
  monitoring channel the mechanism removes (the Phase 2.5 disclosure attack);
- compute η for every batch, which removes the noise.

Production needs `coord_sk` inside a TEE, or split across a threshold-MPC committee. This is the same assumption
MACI makes about its coordinator.

Not trust assumptions, but still open:
1. **Availability.** The coordinator can refuse to settle. Funds are then refunded after `SETTLEMENT_TIMEOUT`;
   the coordinator cannot settle incorrectly.
2. **Queue exhaustion (DoS).** `MAX_OVERRIDES = 4` per batch, and submission is permissionless. A rival can fill
   all 4 slots first, so the fee setter cannot override and the batch settles at the public quote. Mitigations
   (none implemented): a submission fee or bond, larger capacity (≈2.8k gates per slot), or recursive proofs over
   an unbounded queue as in MACI.
3. **Sender privacy.** `msg.sender` is visible on override submissions. Relayers or a shared submission account
   are needed.
4. **Registration integrity.** The contract cannot check that `initialKeyState == poseidon2(pk, 0)` (no on-chain
   Poseidon2). A wrong registration only stalls the fee setter's own pool into timeout refunds.
5. **Signer hygiene.** The Schnorr challenge does not include the public key; this is standard for single-key
   use. Nonce reuse by the fee setter leaks its key, as in any Schnorr scheme.
6. **Live VRF** not integrated; **coordinator key rotation** not supported; **unaudited**, and pinned to
   nargo 1.0.0 / bb 6.0.0.

## 13. v2.0: Threshold-MPC Coordinator, Anti-DoS and L2 Economics

Branch `v2-threshold-mpc`. `main` and `v1.0.0` are unchanged. Commands:
- `.venv/bin/python -m pytest mpc/tests -s` (8 tests)
- `cd zk && nargo test --workspace` (15)
- `.venv/bin/python zk/gen_fixtures.py`
- `cd contracts && forge test` (55)
- `python3 contracts/script/l2_costs.py`
- `forge script script/DeployL2.s.sol --rpc-url https://sepolia.base.org` (dry run)

### 13.1 What v2 achieves, and what it does not

**Achieved.**
- No standing single key. The coordinator key is Shamir-shared 2-of-3 (joint-Feldman DKG), and no party ever
  holds `coord_sk`.
- Overrides are decrypted only by combining two members' DLEQ-proven partial decryptions, verified in-circuit.
- The noise and the key-state salt come from two members' per-batch secrets, each committed on-chain before the
  batch closes.
- Compromising one member's long-term key share and noise secret (sk₁, r₁) reveals nothing [MEASURED, 13.4].

**Not achieved: the prover still sees the plaintext.** A SNARK prover must hold the full witness, which here
includes the decrypted overrides, the base fee, and r_a and r_b. Whichever party generates a batch's proof
therefore learns that batch's fee setter messages and η. v2 replaces "one key holder sees every batch forever"
with "the prover of a batch sees that batch". Removing the prover's view needs collaborative proving (an MPC
co-SNARK, where the committee computes the UltraHonk proof jointly without anyone holding the witness) or a TEE
prover. Neither is built. Until one is, the coordinator-privacy assumption of 12.5 is reduced in scope, not
eliminated.

### 13.2 Protocol (`mpc/`)

- **DKG.** Each member deals a degree-1 polynomial and publishes Feldman commitments. Each recipient checks its
  share against the commitments, so a cheating dealer is detected (`test_feldman_detects_cheating_dealer`).
  - Result: sk_j = Σ_i f_i(j), PK_j = sk_j·G, joint PK = Σ_i A_i0.
  - Shares are re-drawn in the negligible case sk_j ≥ r, because circuit scalars travel as field elements.
  - Test randomness is derived from labels; a deployment needs a CSPRNG per member.
- **Threshold ECDH.** For an ephemeral key E, member j publishes D_j = sk_j·E with a Chaum-Pedersen proof (c, s),
  s = k − c·sk_j mod |Grumpkin|, with a Poseidon2 challenge computed by the circuit's own code
  (`dleq_helper`). The Lagrange combination λ_a D_a + λ_b D_b equals joint_sk·E. The coefficients for the three
  subsets are fixed constants (mod-q limbs), checked against Python (`test_lagrange_constants_match_circuit`).
- **Noise shares.** Each member j commits to its per-batch secret as `commitNoiseShare(batchId, j,
  poseidon2(r_j, j, batchId))`.
  - Commitments are accepted only from the registered member address and only until the batch is closed, which is
    before the VRF word can exist.
  - **Canonical subset:** the first two members to commit fix the subset, and a third commitment reverts
    (`SubsetFixed`). Otherwise a prover with three commitments could choose among three values of η.
  - Without two commitments there is no quorum: `settleBatch` reverts and the timeout refund applies.
- **Combined values.** η = idx − σ with idx = low64(poseidon2(poseidon2(vrf, batch, r_a), r_b)) mod (2σ+1). The
  key-state salt is poseidon2(r_a, r_b, batch).

### 13.3 Circuit (`zk/batch_fee`, v2)

The statement is in the header of `main.nr`. The circuit additionally checks that:
1. the subset's Lagrange combination of the public key shares equals the public joint key;
2. both noise commitments open correctly;
3. every slot with an on-curve ephemeral key carries two valid DLEQ proofs.

Invalid or empty slots need no proof: they are ignored whatever they decrypt to, and an outsider still cannot
make the proof unsatisfiable. The v1 override state machine is unchanged.

[MEASURED]

| metric | v1.0.0 | v2 | source |
|---|---|---|---|
| UltraHonk gates / ACIR opcodes | 15,155 / 474 | **40,965 / 728** | `bb gates` |
| public inputs (verifier adds 8 pairing limbs) | 47 | **56** | `HonkVerifier.sol` (64) |
| proof size | 8,000 B | **8,768 B** | fixtures |
| warm proving, 5 runs | 77–87 ms | **140–149 ms** (median 142) | `bb prove -k` |
| `HonkVerifier` runtime | 18,388 B | **18,388 B** (< 24,576) | `forge build --sizes` |
| `EntropyAMM` runtime | 14,475 B | 17,640 B | `forge build --sizes` |
| `verifyBatch` gas | 2,424,386 | **2,563,958** (+5.8%) | `test_gas_verifyBatch` |
| `settleBatch`, real proof, 1 / 8 / 32 / 64 distinct traders | 2.49M / 2.69M / 3.30M / 4.11M | **2,635,021 / 2,830,990 / 3,441,746 / 4,255,321** | `test_gas_settleBySize_realProof` |
| `submitEncryptedOverride` (with bond) | 30,635 | 59,474 | `test_gas_submitEncryptedOverride` |

Gate scaling [MEASURED, recompiled, restored to 4]: 13,855 / 22,892 / 40,965 / 77,111 gates at 1 / 2 / 4 / 8
slots. That is about **9,040 gates per slot** (two DLEQ proofs, a Lagrange MSM and the signature check) plus
about 4,820 fixed, against about 2,820 per slot in v1. Eight slots would cross 2^16 gates.

### 13.4 Security tests [MEASURED, `mpc/tests/test_mpc.py`, `zk/gen_fixtures.py`]

- **One member cannot decrypt.** Member 1, holding only sk₁, tried three strategies on 12 ciphertexts encrypted to
  the joint key: sk₁·E, and λ·sk₁·E for both subsets containing member 1. **0/36** decryptions succeeded. The
  two-member combination decrypted **12/12** (control).
- **One member cannot recover the base fee.** Member 1 knows r₁, the VRF word, the batch ID and the effective fee;
  r₂ is secret. Over 2,048 trials with interior base fees (no clipping), its best guess recovered the base fee
  **3.08%** of the time, against a chance rate of 1/29 = 3.45%. The difference is within 4 standard errors
  (0.016). Knowing both shares recovers 100% (control).
- **Dishonest provers cannot produce a witness** (asserted by `gen_fixtures.py`). Each of the following is
  unsatisfiable:
  1. settling at the public quote while ignoring a valid override;
  2. a prover holding only member 1's noise secret guessing r₂;
  3. a prover replacing member 2's partial decryption with member 1's;
  4. pretending the pre-rotation key is still active in batch 2.
- **On-chain (Foundry, real proofs).** These are each rejected:
  - a different signing subset;
  - a substituted noise commitment;
  - a substituted key share;
  - every v1 tamper (quote, ciphertext, emptied slot, key states, VRF word, batch, σ, proof bytes).

  Batch 2 is settled by subset {2,3} with member 1 offline. The honest proof verifies for exactly 1 of the 200
  possible effective fees.

### 13.5 Anti-DoS bond: exact cost and trade-off

`submitEncryptedOverride` is `payable` and requires `msg.value == overrideBond`. The bond is non-refundable and
accrues to a treasury, withdrawable only by the treasury.

**Why a flat, non-refundable fee.** A refund conditioned on validity would publicly mark which ciphertexts were
genuine overrides. That is exactly what receipt-freeness must hide. So genuine overrides, cover traffic and
attacks all pay the same fee, and observers learn nothing.

[MEASURED, `test_queueStuffingRequiresBond`]
- Exhausting the 4-slot queue costs the griefer exactly 4 × bond per batch; all of it reaches the treasury, after
  which the fee setter's own override reverts with `OverridesFull`.
- Submitting without the bond, or with 1 wei less, reverts.
- `invariant_bondAccounting` holds over 16,384 calls with 0 reverts: pool ETH balance == `treasuryAccrued` ==
  bonds paid.

Economics [INFERRED]:
- An attacker must pay 4·bond in **every** batch it wants to force to the public quote.
- On Base, with 2-second blocks and 4-block batches, that is about 450 batches per hour. Forcing every batch costs
  about 1,800·bond per hour: 1.8 ETH per hour at the test bond of 0.001 ETH, or 0.18 ETH per hour at the
  deployment script's 0.0001 ETH.
- The defender's cost is 1 bond per genuine override, and cover traffic costs its senders the same.
- The bond prices the attack but does not prevent it. A sufficiently funded attacker still forces settlement at
  the public quote. That outcome is safe (it is the fee setter's announced price) but removes the override
  option.
- Larger capacity costs about 9k gates per slot. Recursive or aggregated proofs over an unbounded queue (MACI
  style) would remove the cap. Neither is built.

### 13.6 Chainlink VRF v2.5 adapter and Base Sepolia deployment

`src/adapters/ChainlinkVRFAdapter.sol` implements `IVRFProvider`. Its types (`RandomWordsRequest`,
`ExtraArgsV1`, the `"VRF ExtraArgsV1"` tag) and its callback (`rawFulfillRandomWords` with the coordinator sender
check) were copied from `smartcontractkit/chainlink-evm` and checked 2026-12-01.
- The adapter binds once to its consumer pool, maps request IDs to batches, rejects unknown and replayed requests,
  and never reverts the coordinator's callback. A late fulfilment after a timeout refund is recorded, not
  propagated.
- Tests: 8, against a mock coordinator. Callback gas is **28,711** [MEASURED], within the configured 100,000 (the
  docs' maximum is 2.5M).

Base Sepolia parameters, from `smartcontractkit/documentation` `src/content/vrf/v2-5/supported-networks.mdx`
[MEASURED]:
- coordinator `0x5C210eF41CD1a72de73bF76eC39637bB0d3d7BEE` (24,129 bytes of code on chain 84532, read via RPC);
- 30-gwei key hash `0x9e1344a1…bf71`;
- minimum confirmations 0, maximum callback gas 2.5M;
- premium 60% (native) / 50% (LINK).

`script/DeployL2.s.sol` dry run against `https://sepolia.base.org`, without broadcasting [MEASURED]: **17,458,228
gas** in total, estimated 0.000192 ETH at 0.011 gwei. It deploys the verifier, adapter, test tokens and pool, then
binds the adapter. Afterwards, the subscription owner must call `addConsumer(subId, adapter)`.

### 13.7 L2 cost per batch and per swap [MEASURED inputs, `results/l2_costs.json`]

Inputs, read when the script ran:
- L2 gas from the Foundry benchmarks;
- the L1 data fee from Base mainnet's GasPriceOracle (`getL1Fee`) on the real calldata of each transaction, plus a
  110-byte envelope allowance;
- the Base gas price (0.006 gwei);
- ETH/USD from Chainlink's feed on Base mainnet: **$1,696.37** (`description()` checked to read "ETH / USD").

The L1 data fee is negligible: about $0.00006 for the 10,084-byte settlement calldata.

| L2 gas price | batch, 1 swap | batch, 8 | batch, 32 | batch, 64 | per swap all-in, 1 / 64 | override |
|---|---|---|---|---|---|---|
| 0.006 gwei (measured) | $0.032 | $0.034 | $0.040 | $0.049 | $0.033 / $0.0019 | $0.0006 |
| 0.01 gwei | $0.053 | $0.057 | $0.067 | $0.081 | $0.055 / $0.0031 | $0.0010 |
| 0.1 gwei | $0.53 | $0.57 | $0.67 | $0.81 | $0.55 / $0.031 | $0.010 |

A batch costs settlement + `closeBatch` + 2 noise commitments + VRF. The VRF line is a **proxy**: callback gas
plus the Base Sepolia documented native overhead (128,500), with a 60% premium. Mainnet VRF pricing was not
measured. "Per swap" adds the swap's own submit and claim costs to its share of the batch.

These figures are INFERRED in their combination, and they move with ETH, the gas price and blob fees.
`closeBatch` was measured against a mock coordinator (197,657 gas); the real `requestRandomWords` cost was not
measured.

### 13.8 Remaining gaps

1. **The prover sees the witness** (13.1). This needs a co-SNARK (MPC proving) or a TEE prover.
2. **Committee liveness.** Two members must commit noise before close and supply partial decryptions. Otherwise
   the batch times out to refunds. A member can withhold, which delays the batch but cannot bias it.
3. **Resharing and member rotation** are not implemented. Key shares are static for the pool's life.
4. **The DKG runs off-chain** with test randomness and no complaint or dispute round. A cheating dealer is
   detected, but the protocol only aborts.
5. **The queue DoS is priced, not prevented** (13.5).
6. **Override senders remain visible** on-chain; relayers are needed.
7. **Mainnet VRF costs and the real coordinator's request gas** were not measured.
8. **Unaudited.** Pinned to nargo 1.0.0 / bb 6.0.0. The paper (`paper/`) describes v1.0.0 and is not updated on
   this branch.
9. **`BatchStatement.pool` is not constrained inside the ZK circuit.** The verifier ignores it, so a proof is
   not bound to a pool address. Replaying a proof against another pool would still require an identical
   committee, key state and VRF word, and binding `pool` is a straightforward v2.1 circuit addition (one more
   public input).
10. **No Poseidon2 domain separation.** The Schnorr challenge, keystream, key-state commitment, noise commitment
    and salt are all 3-input Poseidon2 with the same length-based IV. The Schnorr challenge also omits the signer's
    public key. The red-team audit found no exploit (every cross-use tried requires a discrete log), but v2.1
    should prepend a distinct domain tag to each use and bind the public key into the challenge.
11. **Commit/close race.** Members must commit noise shares before `closeBatch`, which is permissionless once the
    window ends. If a batch is opened in its last block, a caller can close it before the commitments land. The
    batch then lacks a quorum and times out to refunds. This is a liveness issue, not a safety issue; a guaranteed
    commit window after the batch ends would close it.
12. **Joint-Feldman DKG bias.** An adversarial dealer in joint-Feldman can bias the distribution of the joint public
    key (Gennaro, Jarecki, Krawczyk and Rabin, 1999). This is acceptable for an ECDH encryption key, but a
    deployment should use their Pedersen-VSS-based protocol if an unbiased key matters. The implementation also
    has no complaint or disqualification round: a detected cheat aborts the DKG.

**Fixed in v2.0.2 (red-team audit).**
- **B1, VRF griefing.** `closeBatch` used to swallow a failed VRF request, so a caller could pick a gas limit
  (57,000 with the adapter) that closed the batch without randomness and forced it to refund. Closing and the
  request are now atomic: a failed request reverts and leaves the batch open for a retry. `fallbackSettle` still
  refunds after the timeout. Regression test: `test_closeBatchRevertsOnVrfOutOfGas`, which sweeps every gas limit
  from 30k to 400k.
- **DLEQ nonces.** These are now derived RFC 6979-style: HMAC-SHA256 keyed by the member's share, over the DLEQ
  transcript (`mpc/threshold.py`, `dleq_nonce`). Reusing a label across ciphertexts can no longer repeat a nonce
  and leak the share. Test: `test_dleq_nonce_bound_to_key_and_transcript`. Proofs made with the new nonces were
  checked against the circuit's DLEQ assertions. Fixture Schnorr signatures in `zk/gen_fixtures.py` still use
  label-derived nonces over test keys only.

### 13.9 Tests [MEASURED]

At v2.0.0:
- Python simulation: 26.
- mpc: 8.
- Noir: 15.
- Foundry: 55, made up of 24 unit, 6 fuzz × 1,000, 7 invariant × 16,384 calls with 0 reverts, 10 ZK with real
  threshold proofs, and 8 VRF adapter tests.
- **104 in total, all passing.**

At v2.0.2 (README): mpc 9 and Foundry 56 (9 VRF adapter tests), so **106 in total**. The two additions are the tests
named in the v2.0.2 notes above, `test_dleq_nonce_bound_to_key_and_transcript` and
`test_closeBatchRevertsOnVrfOutOfGas`. Re-collected on 2026-12-02 with `pytest --collect-only`: 26 simulation and 9 mpc
tests. The Noir and Foundry counts were not re-run in that session; they are the README's.

Version comparison (v1.0.0 and v2.0.2 side by side, with which figures were not re-measured at v2.0.2):
`results/implementation_metrics.json` (v1.0.0) and `results/implementation_metrics_v2.json` (transcribed from 13.3 and
the README).

## 14. Defense-aware cartel test (v3) and its limits

This section scopes what sections 8 and 9 show. Evidence files: `review/2026-12-02-kill-test/` (historical review)
and `review/2026-12-02-kill-test/v2/` (corrected harness, `RECORD.md`, per-seed CSVs, run metadata, tests).

### 14.1 The historical run

`sim/kill_test.py` trains matched-budget RL controls (beta 4e-8, T_max 3e8, 30 seeds) and gives the AMM a scripted
cartel. Both firms post the same fee. Each firm runs a CUSUM likelihood-ratio test on both pools' revealed effective
fees (one batch late), assuming Gaussian noise, and a crossing triggers K periods of grid Nash by both. The cartel
(fee, tau, K) is tuned on seeds 0 to 9 and evaluated on seeds 10 to 29. Its recorded outputs
(`results/kill_test_sprt.csv`, `results/kill_test_summary.csv`) are kept unchanged. At sigma = 0.13 they give a cartel
Phi of 0.902 and a frozen deviation gain of -0.00715 with a bootstrap interval of [-0.00877, -0.00548], and the script
labels the run "KILLED (monitor sustains collusion)". That label is the script's rule applied to a restricted
deviation family. It is a historical output, not an equilibrium result. The recorded rows reproduce the summary
columns exactly, and a rerun of the sigma = 0.13 cartel reproduces the 20 held-out rows with zero difference.

### 14.2 Corrected diagnostic harness

The first follow-up probe (`review/2026-12-02-kill-test/repro_s013.py`) had three defects, now fixed in
`review/2026-12-02-kill-test/v2/harness.py` and covered by `v2/test_harness.py` (14 checks):

- Its "Bernoulli" deviation used a deterministic hash of the period. The deviation periods fell at gaps of exactly
  5, 8 and 13, so they were not independent draws. The new harness uses a separate SplitMix64 stream.
- It counted H + 1 rewards, and a repetition that started late (because it was in a punishment episode at the end of
  the burn-in) silently received fewer. The new harness counts exactly H rewards from the selected start.
- The one-shot probe scored a repetition that never reached its start as zero. The new harness marks it NO_START,
  excludes it, and reports the count (0 in all runs below).

The original `sim/kill_test.play` draws deviation coin flips from the same stream as market noise, so paired comply
and deviate runs do not share noise paths. That affects variance only. The new harness keeps the two streams apart.
Against the corrected runs, every difference above 3 standard errors (up to 21) is in a Bernoulli cell with rho below 1;
rho = 1, CUSUM-gated and one-shot cells agree within about one standard error.

### 14.3 Corrected measurements (sigma = 0.13, frozen cartel: fee 1.6896, tau 4, K 20)

Discounted gain of firm 0 from deviating, per-decision discount 0.999^4, 6,000 rewards from the start state, paired
with the comply run on the same seeds. The comply value is about 117. Seeds start at 100,000.

| probe | cells | result |
|---|---|---|
| 25 grid deviations (Bernoulli, CUSUM-gated), 4,000 seeds | 25 | all negative, from -1.5 (one tier below, rho 0.1) to -91 |
| one-shot undercut, 20,000 seeds | 5 | -0.045 (z -5.6) for one tier below, to -8.1 for Nash; -0.028 (z -3.5) from the post-punishment state |
| punishment episode, firm 0 plays another fee, 8,000 seeds | 18 | one tier above Nash +0.114 (z +96); half a tier above +0.096; a quarter tier above +0.058; all other grid fees negative (whole-episode deviation; a one-period deviation gives +0.008 at that tier) |
| sub-tier undercut, permanent (rho 1), 20,000 seeds | 4 | 0.05 tier +0.52 (z +41); 0.1 tier +0.93 (z +50); 0.25 tier +1.42 (z +45); 0.5 tier -0.63 (z -13) |
| sub-tier undercut, one-shot, 20,000 seeds | 4 | +0.003 to +0.013 (z +2.1 to +3.6) |

### 14.4 Interpretation

1. Low collusion among tested learners. Converged tabular Q-learners (N = 2, 30 seeds) under receipt-free overrides
   reach Phi 0.103 at sigma = 0.13, against 0.869 in the clean market, at the slower exploration schedule (beta 4e-8). This holds for those learners and that schedule only.
2. Resistance to a restricted deviation family. The scripted profile resists the 25 grid-fee deviations and the grid
   one-shot undercuts, under long-run average profit and under discounted profit.
3. Profitable punishment and finer-action deviations. Playing a little above Nash during punishment is profitable,
   so the punishment is not a best response, and undercuts smaller than a grid tier are profitable because the
   monitor has almost no power against them. The profile is therefore not an established equilibrium. The
   punishment result partly reflects the script, which stops monitoring during punishment.
4. Unresolved. Whether some other cartel strategy (finer monitoring, a credible punishment, history-dependent
   deviation responses) is an equilibrium of this game has not been tested. No rescue was attempted.

### 14.5 Gaps between the simulation and the contract

- Noise. The simulation, and the cartel's likelihood ratio, use Gaussian noise. The contract draws a discrete
  uniform integer in [-14, 14] bps (`zk/fee_lib/src/lib.nr`, `eta_index` and `clamp_fee`). Bounded noise lets a
  monitor treat any fee outside the support as proof of a deviation, with no false alarms. This probably helps a
  cartel, and it was not simulated. The standard deviation is sqrt(70), about 8.4 bps, against 7.8 bps for
  sigma = 0.13 at a 30 bps Nash fee.
- Demand timing. In the simulation, retail demand responds in the same period to the realised noisy fee
  (`sim/amm_agents.py`, `_step`). In the contract, swaps are escrowed during the batch (`submitSwap`) and the fee is
  fixed later at `settleBatch`, so a secret undercut cannot attract same-batch flow.
- Observation lag. The simulation gives decisions fees that are two periods old. In the contract, a batch can settle
  at the start of the next one, and a late settlement can delay the reveal until the 256-block timeout.
- Action granularity. The simulation uses a 15-point grid, about 6 bps per tier at the contract's scaling. The
  contract accepts any integer bps fee, so the sub-tier deviations in 14.3 are available there.

### 14.6 Verifiable disclosure: 0.802 versus 0.466

Section 9.1 reports $\Phi$ = 0.802 for verifiable disclosure in the AMM (20 seeds, $\beta$ = 4e-7, cap 3e7, continuous-fee
benchmark). The kill-test controls (`results/kill_test_sprt.csv`) give 0.466 at sigma = 0.13 (30 seeds, $\beta$ = 4e-8, cap
3e8, grid benchmark), and 0.32 to 0.53 across sigma. Evidence collected so far:

- Rerunning the kill-test RL code (`review/2026-12-02-kill-test/v2/verifiable_gap.py`) at $\beta$ = 4e-7 and cap 3e7 gives
  $\Phi$ = 0.802 on the first 20 seeds under the continuous benchmark (0.794 under the grid benchmark; 0.814 and 0.823 on all
  30 seeds). So the gap is not a code, seed-count or benchmark-convention artifact.
- Sessions converged under both schedules (median 1.65e7 periods at $\beta$ = 4e-7, 1.13e8 at 4e-8, both below their caps).
  The earlier runs were not cut short, so "training horizon" does not describe this gap. Only the exploration decay rate
  differs among converged runs.
- Slower exploration lowers $\Phi$ in other conditions as well: no disclosure 0.147 to 0.109 (section 9.4), verifiable
  0.802 to 0.466; the clean market barely moves (0.886 to 0.869). For receipt-free play at the original schedule, the cap
  was reached without convergence, so a longer run was needed there.

Unresolved: why slower exploration lowers $\Phi$ under verifiable disclosure, whether the same effect accounts for part of
the receipt-free improvement in 9.4, and at which schedule the barrier should be quoted. What is stable across the two
schedules is the ordering: verifiable disclosure stays far above the 0.20 gate and above receipt-free play measured at the
same schedule (0.466 against 0.103 in the kill-test controls).

### 14.7 What remains unknown

Whether the results change under the contract's uniform noise and timing; whether a different cartel is an equilibrium;
whether non-tabular or larger-N learners collude; and the cause of the schedule dependence in 14.6.
