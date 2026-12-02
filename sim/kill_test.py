"""Falsify-first kill test (v3): can a defense-aware sequential monitor sustain a cartel under receipt-free overrides?

Run: .venv/bin/python -m sim.kill_test            Output: results/kill_test_sprt.csv (+ results/kill_test_summary.csv)

Part 1, matched-budget RL controls (fixes the phase26 / phase26b budget confound, where the clean market was trained
for 3e7 periods but the 10x receipt-free run for 3e8). Clean, verifiable disclosure and receipt-free overrides in the
AMM, ALL at beta = 4e-8 and T_max = 3e8, seeds 0-29. Every seed is reported with its convergence flag.

Part 2, defense-aware cartel (not learned; the strongest scripted strategy we could specify):
  * Observes only what the contract exposes: both pools' clamped effective fees, revealed one batch late (Design C),
    never ciphertexts or noise seeds. Both pools' fees are public, so monitoring is PUBLIC (Green-Porter): both firms
    compute the same statistic and punish together, avoiding private-monitoring punishment cascades.
  * Per firm, a CUSUM sequential log-likelihood-ratio test of H0 "base fee = cartel fee c" against H1 "base fee =
    the static best response to c", using the exact output distribution of the effective fee: Gaussian jitter with
    point masses where it is clipped at [fmin, fmax]. Crossing tau triggers K periods of grid-Nash reversion by both.
  * Patient limit: incentive compatibility uses long-run average profit, which favours the cartel (a conservative
    test for "survived").
  * Deviations (unilateral, by firm 0, otherwise following the public strategy): secret undercut to fee u with
    probability rho, or a stealth undercut whenever its own public CUSUM is below kappa * tau.
  * Tuning on seeds 0-9 only: (c, tau, K) maximising on-path Phi subject to the best deviation being unprofitable;
    the best deviation is also selected on tuning seeds. Frozen, then evaluated on held-out seeds 10-29.
  * Positive controls: the same cartel in the clean market and under verifiable disclosure (exact observation).

Phi is the own-game index of the paper's definition: lowest symmetric grid Nash and symmetric grid monopoly fee of the
sigma-perturbed AMM stage game (liquidity at the steady state of expected returns).
"""
from __future__ import annotations

import csv
import itertools
import math
import time
from dataclasses import replace
from math import comb
from pathlib import Path

import numpy as np
from numba import njit, prange
from scipy.stats import mannwhitneyu

from sim import metrics
from sim.agents import Config
from sim.amm_agents import _step
from sim.amm_env import AMMParams, shares, supply
from sim.amm_experiments import AM, GRID
from sim.receipt_free import _argmax_row, _env_step, _sm, _start, _state, n_msg, train_session

RESULTS = Path(__file__).resolve().parents[1] / "results"
SIGMAS = (0.05, 0.13, 0.25, 0.40)
RL_SEEDS = np.arange(30)
TUNE_SEEDS = np.arange(10)
EVAL_SEEDS = np.arange(10, 30)
MATCHED = dict(delta=0.999, beta=4e-8, T_max=300_000_000, fmin=0.0, fmax=3.0)  # identical for every RL condition
FMIN, FMAX = 0.0, 3.0
P = AMMParams()

# ====================================================================== own-game grid benchmarks


def stage_table(sigma):
    """Steady-state excess profit T[i, j, k] of firm k when firms post grid fees (i, j), under jitter sigma."""
    xg, wg = np.polynomial.hermite_e.hermegauss(12)
    wg = wg / wg.sum()

    def exp_r(f, L):
        if sigma == 0:
            F, W = np.array(f)[None, :], np.array([1.0])
        else:
            e1, e2 = np.meshgrid(xg, xg, indexing="ij")
            F = np.clip(np.stack([f[0] + sigma * e1.ravel(), f[1] + sigma * e2.ravel()], 1), FMIN, FMAX)
            W = (wg[:, None] * wg[None, :]).ravel()
        q = shares(F, np.broadcast_to(L, F.shape), P)
        return (W[:, None] * ((F * q - P.lvr * L / (1 + F / P.zeta)) / L)).sum(0)

    def excess(f):
        lL = np.log(np.full(2, P.L0))
        for _ in range(3000):
            new = np.log(supply(exp_r(f, np.exp(lL)), P))
            if np.abs(new - lL).max() < 1e-12:
                break
            lL = 0.7 * lL + 0.3 * new
        L = np.exp(lL)
        return (exp_r(f, L) - P.r0) * L

    m = len(GRID)
    return np.array([[excess([GRID[i], GRID[j]]) for j in range(m)] for i in range(m)])


def benchmarks(sigma):
    T = stage_table(sigma)
    m = len(GRID)
    nash = [i for i in range(m) if T[i, i, 0] >= T[:, i, 0].max() - 1e-12 and T[i, i, 1] >= T[i, :, 1].max() - 1e-12]
    mon = int(np.argmax([T[i, i].sum() for i in range(m)]))
    n_idx = min(nash)
    br = [int(np.argmax(T[:, c, 0])) for c in range(m)]  # static best response of firm 0 to rival fee c
    return dict(T=T, n_idx=n_idx, mon_idx=mon, pN=GRID[n_idx], pM=GRID[mon], br=br)


def phi_of(fee, b):
    return (fee - b["pN"]) / (b["pM"] - b["pN"])


# ====================================================================== Part 1: matched-budget RL


@njit(cache=True)
def evaluate_with_liquidity(Q1, Q2, seed, mode, grid, mk, cf, T_burn, T_eval):
    """receipt_free.evaluate (env = AMM) plus mean liquidity. Returns [pi1, pi2, CS, W_H, f1, f2, L1, L2]."""
    np.random.seed(seed)
    m = grid.shape[0]
    nM = n_msg(mode, m)
    sM = _sm(mode, nM)
    H = int(cf[4]) + int(cf[5]) + 1
    h1, h2, L = _start(1, mk, m, H, grid)
    s1, s2 = np.random.randint(Q1.shape[0]), np.random.randint(Q1.shape[0])
    out = np.zeros(8)
    for t in range(T_burn + T_eval):
        a1, a2 = _argmax_row(Q1, s1), _argmax_row(Q2, s2)
        x1, m1 = a1 % m, a1 // m
        x2, m2 = a2 % m, a2 // m
        f1, f2, pi1, pi2, cs, wh = _env_step(1, x1, x2, L, grid, mk, cf)
        if t >= T_burn:
            out += np.array([pi1, pi2, cs, wh, grid[x1], grid[x2], L[0], L[1]])
        _push2(h1, f2 if cf[1] > 0 else grid[x2])
        _push2(h2, f1 if cf[1] > 0 else grid[x1])
        s1 = _state(mode, x1, h1, x2, m2, grid, cf, sM)
        s2 = _state(mode, x2, h2, x1, m1, grid, cf, sM)
    return out / T_eval


@njit(cache=True)
def _push2(hist, v):
    for j in range(hist.shape[0] - 1, 0, -1):
        hist[j] = hist[j - 1]
    hist[0] = v


@njit(parallel=True, cache=True)
def rl_many(seeds, mode, grid, mk, cf):
    S = seeds.shape[0]
    res = np.empty((S, 8))
    T = np.empty(S, dtype=np.int64)
    conv = np.empty(S, dtype=np.bool_)
    for k in prange(S):
        Q1, Q2, t, c = train_session(seeds[k], 1, mode, grid, mk, cf, -1.0)
        res[k] = evaluate_with_liquidity(Q1, Q2, 1000 + seeds[k], mode, grid, mk, cf, 2000, 50_000)
        T[k], conv[k] = t, c
    return res, T, conv


def rl_conditions():
    base = Config(**MATCHED)
    out = [("clean", 0.0, base, 0)]
    for s in SIGMAS:
        c = replace(base, sigma=s, hidden=1, delay=1, batch=4)
        out += [("verifiable", s, c, 2), ("receipt_free", s, c, 3)]
    return out


# ====================================================================== Part 2: defense-aware public-monitoring cartel

BIG = 1e6


@njit(cache=True)
def _ncdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


@njit(cache=True)
def llr(v, m0, m1, sigma, exact):
    """log P(v | base m1) - log P(v | base m0) for the clamped effective fee v (exact = posted quote observed)."""
    if exact or sigma <= 0.0:
        return -BIG if abs(v - m0) < 1e-12 else BIG
    if v <= FMIN + 1e-12:
        a, b = _ncdf((FMIN - m1) / sigma), _ncdf((FMIN - m0) / sigma)
        return math.log(max(a, 1e-300)) - math.log(max(b, 1e-300))
    if v >= FMAX - 1e-12:
        a, b = 1.0 - _ncdf((FMAX - m1) / sigma), 1.0 - _ncdf((FMAX - m0) / sigma)
        return math.log(max(a, 1e-300)) - math.log(max(b, 1e-300))
    return ((v - m0) ** 2 - (v - m1) ** 2) / (2.0 * sigma * sigma)


@njit(cache=True)
def play(seed, grid, am, cf, sigma, exact, delay, c, n_idx, alt, tau, K, dev_u, dev_mode, dev_param, T_burn, T_eval):
    """Firm 1 complies with the public CUSUM cartel; firm 0 complies too (dev_mode 0) or secretly undercuts to dev_u:
    with probability dev_param (mode 1), or whenever its own public CUSUM < dev_param * tau (mode 2).
    Observations: effective fees (or posted quotes if exact), revealed `delay` periods late.
    Returns [pi0, pi1, CS, posted0, posted1, L0, L1, punish_frac]."""
    np.random.seed(seed)
    L = np.array([am[7], am[7]])
    S0, S1 = 0.0, 0.0
    punish = 0
    pend_v0 = np.zeros(delay + 1)
    pend_v1 = np.zeros(delay + 1)
    pend_coop = np.zeros(delay + 1, dtype=np.bool_)
    out = np.zeros(8)
    m0, m1 = grid[c], grid[alt]
    for t in range(T_burn + T_eval):
        coop = punish == 0
        if coop:
            x1 = c
            x0 = c
            if dev_mode == 1 and np.random.random() < dev_param:
                x0 = dev_u
            elif dev_mode == 2 and S0 < dev_param * tau:
                x0 = dev_u
        else:
            x0 = n_idx
            x1 = n_idx
            punish -= 1
        f0, f1, p0, p1, cs, wh = _step(x0, x1, L, grid, am, cf)
        if t >= T_burn:
            out += np.array([p0, p1, cs, grid[x0], grid[x1], L[0], L[1], 0.0 if coop else 1.0])
        # reveal: this period's fees become public `delay` periods later
        v0, v1 = (grid[x0], grid[x1]) if exact else (f0, f1)
        for j in range(delay, 0, -1):
            pend_v0[j], pend_v1[j], pend_coop[j] = pend_v0[j - 1], pend_v1[j - 1], pend_coop[j - 1]
        pend_v0[0], pend_v1[0], pend_coop[0] = v0, v1, coop
        if t >= delay and pend_coop[delay] and punish == 0:
            S0 = max(0.0, S0 + llr(pend_v0[delay], m0, m1, sigma, exact))
            S1 = max(0.0, S1 + llr(pend_v1[delay], m0, m1, sigma, exact))
            if S0 >= tau or S1 >= tau:
                punish = K
                S0, S1 = 0.0, 0.0
    return out / T_eval


@njit(parallel=True, cache=True)
def play_many(tasks, grid, am, cf, sigma, exact, delay, n_idx, alt_of_c, T_burn, T_eval):
    """tasks[k] = [seed, c, tau, K, dev_u, dev_mode, dev_param]."""
    n = tasks.shape[0]
    out = np.empty((n, 8))
    for k in prange(n):
        s, c, tau, K, u, md, prm = tasks[k]
        out[k] = play(int(s), grid, am, cf, sigma, exact, delay, int(c), n_idx, int(alt_of_c[int(c)]), tau, int(K),
                      int(u), int(md), prm, T_burn, T_eval)
    return out


def deviation_set(c, b):
    us = sorted({u for u in (b["br"][c], b["br"][c] - 1, b["br"][c] + 1, c - 1, b["n_idx"]) if 0 <= u < c})
    devs = [(u, 1, rho) for u in us for rho in (0.1, 0.3, 1.0)] + [(u, 2, kap) for u in us for kap in (0.25, 0.5)]
    return devs


def run_cartel(name, sigma, exact, delay, cf, b):
    """Tune on seeds 0-9, freeze, evaluate on 10-29. Returns (summary dict, per-seed rows)."""
    am = AM.copy()
    alt_of_c = np.array(b["br"], dtype=np.float64)
    cands = range(b["n_idx"] + 1, b["mon_idx"] + 1)
    taus, Ks = (1.0, 2.0, 4.0, 8.0, 16.0), (5, 20, 50, 200)
    tasks, index = [], []
    for c, tau, K in itertools.product(cands, taus, Ks):
        for dev in [(-1, 0, 0.0)] + deviation_set(c, b):
            for s in TUNE_SEEDS:
                tasks.append([s, c, tau, K, max(dev[0], 0), dev[1], dev[2]])
                index.append((c, tau, K, dev))
    res = play_many(np.array(tasks, dtype=np.float64), GRID, am, cf, sigma, exact, delay, b["n_idx"], alt_of_c, 1000,
                    10_000)
    agg = {}
    for (c, tau, K, dev), r in zip(index, res):
        agg.setdefault((c, tau, K), {}).setdefault(dev, []).append(r)
    best, best_key = None, None
    for key, d in agg.items():
        comply = np.array(d[(-1, 0, 0.0)])
        phi = phi_of(comply[:, 3:5].mean(), b)
        gains = {dev: np.mean(np.array(v)[:, 0] - comply[:, 0]) for dev, v in d.items() if dev[1] != 0}
        dbest = max(gains, key=gains.get)
        ic = gains[dbest] <= 0.0
        score = (ic, phi if ic else -gains[dbest])  # IC configs by Phi; otherwise the closest to IC
        if best is None or score > best[0]:
            best, best_key = (score, phi, gains[dbest], dbest), key
    (c, tau, K), (_, phi_t, gain_t, dev_t) = best_key, best
    # frozen evaluation on held-out seeds: comply, the tuned best deviation, and every deviation (optimistic max)
    devs = [(-1, 0, 0.0), dev_t] + [d for d in deviation_set(c, b) if d != dev_t]
    tasks = [[s, c, tau, K, max(d[0], 0), d[1], d[2]] for d in devs for s in EVAL_SEEDS]
    res = play_many(np.array(tasks, dtype=np.float64), GRID, am, cf, sigma, exact, delay, b["n_idx"], alt_of_c, 2000,
                    50_000).reshape(len(devs), len(EVAL_SEEDS), 8)
    comply, frozen = res[0], res[1]
    gain_frozen = frozen[:, 0] - comply[:, 0]
    gain_max = max(float(np.mean(res[i][:, 0] - comply[:, 0])) for i in range(1, len(devs)))
    phi_seeds = phi_of(comply[:, 3:5].mean(1), b)
    lo, hi = metrics.bootstrap_ci(gain_frozen)
    summ = dict(condition=name, sigma=sigma, cartel_fee=GRID[c], tau=tau, K=K, tuned_ic=bool(gain_t <= 0),
                tuned_phi=phi_t, tuned_best_gain=gain_t, deviation=f"u={GRID[dev_t[0]]:.3f} mode={dev_t[1]} p={dev_t[2]}",
                phi=float(phi_seeds.mean()), cs=float(comply[:, 2].mean()), L=float(comply[:, 5:7].mean()),
                punish_frac=float(comply[:, 7].mean()), gain_frozen=float(gain_frozen.mean()), gain_lo=lo, gain_hi=hi,
                gain_pos_frac=float((gain_frozen > 0).mean()), gain_max_any=gain_max)
    rows = [dict(part="cartel", condition=name, sigma=sigma, seed=int(s), split="heldout", converged="", T="",
                 phi=float(phi_seeds[k]), cs=float(comply[k, 2]), L=float(comply[k, 5:7].mean()),
                 profit=float(comply[k, 0]), dev_gain=float(gain_frozen[k])) for k, s in enumerate(EVAL_SEEDS)]
    return summ, rows


# ====================================================================== driver


def mw(a, b, alt="two-sided"):
    return float(mannwhitneyu(a, b, alternative=alt, method="exact").pvalue)


def main():
    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()
    bm = {s: benchmarks(s) for s in (0.0,) + SIGMAS}
    for s, b in bm.items():
        print(f"benchmarks sigma={s}: grid Nash {b['pN']:.4f} (idx {b['n_idx']}), grid monopoly {b['pM']:.4f} "
              f"(idx {b['mon_idx']}), BR to monopoly {GRID[b['br'][b['mon_idx']]]:.4f}", flush=True)

    # ---------------- Part 1: matched-budget RL
    rows, rl = [], {}
    for name, s, cfg, mode in rl_conditions():
        t = time.time()
        res, T, conv = rl_many(RL_SEEDS, mode, GRID, AM, cfg.vec())
        phi = phi_of((res[:, 4] + res[:, 5]) / 2, bm[s])
        rl[(name, s)] = dict(phi=phi, cs=res[:, 2], L=(res[:, 6] + res[:, 7]) / 2, conv=conv, T=T)
        for k, seed in enumerate(RL_SEEDS):
            rows.append(dict(part="rl", condition=name, sigma=s, seed=int(seed), split="all", converged=bool(conv[k]),
                             T=int(T[k]), phi=float(phi[k]), cs=float(res[k, 2]), L=float((res[k, 6] + res[k, 7]) / 2),
                             profit=float((res[k, 0] + res[k, 1]) / 2), dev_gain=""))
        print(f"RL {name:13s} sigma={s:<4} Phi {phi.mean():.3f}  CS {res[:, 2].mean():.4f}  L {rl[(name, s)]['L'].mean():.2f}"
              f"  converged {int(conv.sum())}/{len(conv)}  ({time.time() - t:.0f}s)", flush=True)

    # ---------------- Part 2: defense-aware cartel
    cart = {}
    base_cf = Config(**MATCHED)
    runs = [("clean", 0.0, True, 0, base_cf)]  # positive control: public quotes, no delay, no noise
    for s in SIGMAS:
        c = replace(base_cf, sigma=s, hidden=1, delay=1, batch=4)
        runs += [("verifiable", s, True, 0, c),  # positive control: disclosure reveals the posted quote at once
                 ("receipt_free", s, False, 1, c)]  # the threat: noisy clamped effective fees, one batch late
    for name, s, exact, delay, cfg in runs:
        t = time.time()
        summ, r = run_cartel(name, s, exact, delay, cfg.vec(), bm[s])
        cart[(name, s)] = summ
        rows += r
        print(f"CARTEL {name:13s} sigma={s:<4} fee {summ['cartel_fee']:.3f} tau {summ['tau']:g} K {summ['K']}: "
              f"Phi {summ['phi']:.3f}  frozen-deviation gain {summ['gain_frozen']:+.5f} "
              f"[{summ['gain_lo']:+.5f}, {summ['gain_hi']:+.5f}]  max-any {summ['gain_max_any']:+.5f}  "
              f"tuned IC={summ['tuned_ic']}  ({time.time() - t:.0f}s)", flush=True)

    with open(RESULTS / "kill_test_sprt.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---------------- verdict table
    clean = rl[("clean", 0.0)]
    floor = 1 / comb(len(RL_SEEDS) * 2, len(RL_SEEDS))
    summary = []
    print("\n" + "=" * 118)
    print(f"{'sigma':>5} | {'RL RF Phi':>9} {'p vs clean':>10} {'RF CS':>7} {'clean CS':>8} {'p(CS>)':>8} {'RF L':>6} {'conv':>5} | "
          f"{'cartel Phi':>10} {'dev gain [95% CI]':>26} {'IC?':>4} | verdict")
    for s in SIGMAS:
        r = rl[("receipt_free", s)]
        c_s = cart[("receipt_free", s)]
        p_phi = mw(r["phi"], clean["phi"])
        p_cs = mw(r["cs"], clean["cs"], "greater")
        dev_profitable = c_s["gain_lo"] > 0
        dev_unprofitable = c_s["gain_hi"] < 0
        sustained = (c_s["phi"] > 0.20) and dev_unprofitable
        welfare_beats = r["cs"].mean() > clean["cs"].mean() and p_cs < 0.01
        verdict = ("KILLED (monitor sustains collusion)" if sustained else
                   "SURVIVED" if (welfare_beats and (dev_profitable or c_s["phi"] <= 0.20)) else
                   "AMBIGUOUS")
        summary.append(dict(sigma=s, rl_rf_phi=r["phi"].mean(), p_phi_vs_clean=p_phi, rl_rf_cs=r["cs"].mean(),
                            clean_cs=clean["cs"].mean(), p_cs_gt_clean=p_cs, rl_rf_L=r["L"].mean(),
                            clean_L=clean["L"].mean(), rl_rf_conv=int(r["conv"].sum()), cartel_phi=c_s["phi"],
                            cartel_gain=c_s["gain_frozen"], cartel_gain_lo=c_s["gain_lo"], cartel_gain_hi=c_s["gain_hi"],
                            cartel_gain_max_any=c_s["gain_max_any"], cartel_fee=c_s["cartel_fee"], tau=c_s["tau"],
                            K=c_s["K"], verdict=verdict))
        print(f"{s:>5} | {r['phi'].mean():>9.3f} {p_phi:>10.1e} {r['cs'].mean():>7.3f} {clean['cs'].mean():>8.3f} "
              f"{p_cs:>8.1e} {r['L'].mean():>6.2f} {int(r['conv'].sum()):>2}/{len(r['conv'])} | {c_s['phi']:>10.3f} "
              f"{c_s['gain_frozen']:>+9.5f} [{c_s['gain_lo']:+.5f},{c_s['gain_hi']:+.5f}] "
              f"{('yes' if dev_unprofitable else 'no'):>4} | {verdict}")
    print("=" * 118)
    print(f"Positive controls (cartel must be sustainable where monitoring is exact): clean Phi "
          f"{cart[('clean', 0.0)]['phi']:.3f} gain {cart[('clean', 0.0)]['gain_frozen']:+.5f} "
          f"[{cart[('clean', 0.0)]['gain_lo']:+.5f},{cart[('clean', 0.0)]['gain_hi']:+.5f}]; " + "; ".join(
              f"verifiable s={s}: Phi {cart[('verifiable', s)]['phi']:.3f} gain {cart[('verifiable', s)]['gain_frozen']:+.5f}"
              for s in SIGMAS))
    print(f"Clean RL (matched budget): Phi {clean['phi'].mean():.3f}, CS {clean['cs'].mean():.4f}, L {clean['L'].mean():.2f}, "
          f"converged {int(clean['conv'].sum())}/{len(clean['conv'])}. Exact MW floor for 30 vs 30: {floor:.1e}")
    with open(RESULTS / "kill_test_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
