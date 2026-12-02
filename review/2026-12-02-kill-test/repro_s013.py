"""Bounded reproduction of the sigma = 0.13 receipt-free cartel condition of sim/kill_test.py, plus diagnostics.

Imports sim/kill_test.py unchanged. Writes only into this directory. Does not run Part 1 (RL).
  A. run_cartel("receipt_free", 0.13, exact=False, delay=1) exactly as kill_test.main does; diff the 20 held-out
     rows against results/kill_test_sprt.csv.
  B. Per-deviation held-out gains for the frozen (c, tau, K) (kill_test only reports the max).
  C. Discounted check (Q5): deviator's gain in discounted profit at the model's per-decision discount
     gamma = delta ** batch = 0.999 ** 4, for the same deviation family plus one-shot undercuts, from the first
     cooperative period after a compliant burn-in. Common random numbers: comply and deviate share the seed and
     the deviation draws come from a separate generator state, so noise paths coincide until the deviation.
"""
import csv
import json
import platform
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from numba import njit, prange

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sim import kill_test as kt  # noqa: E402
from sim.agents import Config  # noqa: E402
from sim.amm_agents import _step  # noqa: E402
from sim.amm_experiments import AM, GRID  # noqa: E402

OUT = Path(__file__).resolve().parent
SIGMA = 0.13


@njit(cache=False)
def play_disc(seed, grid, am, cf, sigma, delay, c, n_idx, alt, tau, K, dev_u, dev_mode, dev_param, T_burn, H, gam):
    """kill_test.play with discounted accounting from the first cooperative period t* >= T_burn.
    dev_mode: 0 comply, 1 Bernoulli(rho) undercut, 2 CUSUM-gated undercut, 3 one-shot undercut at t*.
    Deviation coin flips use a hash of (seed, t), not the noise stream, so comply/deviate paths share noise."""
    np.random.seed(seed)
    L = np.array([am[7], am[7]])
    S0, S1 = 0.0, 0.0
    punish = 0
    pend_v0 = np.zeros(delay + 1)
    pend_v1 = np.zeros(delay + 1)
    pend_coop = np.zeros(delay + 1, dtype=np.bool_)
    m0, m1 = grid[c], grid[alt]
    start = -1
    v = 0.0
    w = 1.0
    for t in range(T_burn + H):
        coop = punish == 0
        if start < 0 and t >= T_burn and coop:
            start = t
        live = start >= 0
        if coop:
            x1 = c
            x0 = c
            if live and dev_mode == 1:
                h = ((seed * 1000003 + t) * 2654435761) % 4294967296
                if h / 4294967296.0 < dev_param:
                    x0 = dev_u
            elif live and dev_mode == 2 and S0 < dev_param * tau:
                x0 = dev_u
            elif dev_mode == 3 and t == start:
                x0 = dev_u
        else:
            x0 = n_idx
            x1 = n_idx
            punish -= 1
        f0, f1, p0, p1, cs, wh = _step(x0, x1, L, grid, am, cf)
        if live:
            v += w * p0
            w *= gam
            if t - start >= H:
                break
        v0, v1 = f0, f1
        for j in range(delay, 0, -1):
            pend_v0[j], pend_v1[j], pend_coop[j] = pend_v0[j - 1], pend_v1[j - 1], pend_coop[j - 1]
        pend_v0[0], pend_v1[0], pend_coop[0] = v0, v1, coop
        if t >= delay and pend_coop[delay] and punish == 0:
            S0 = max(0.0, S0 + kt.llr(pend_v0[delay], m0, m1, sigma, False))
            S1 = max(0.0, S1 + kt.llr(pend_v1[delay], m0, m1, sigma, False))
            if S0 >= tau or S1 >= tau:
                punish = K
                S0, S1 = 0.0, 0.0
    return v


@njit(parallel=True, cache=False)
def disc_many(seeds, devs, grid, am, cf, sigma, delay, c, n_idx, alt, tau, K, T_burn, H, gam):
    """devs[d] = [u, mode, param]; returns V[d, s]."""
    nd, ns = devs.shape[0], seeds.shape[0]
    out = np.empty((nd, ns))
    for k in prange(nd * ns):
        d, s = k // ns, k % ns
        out[d, s] = play_disc(int(seeds[s]), grid, am, cf, sigma, delay, c, n_idx, alt, tau, K,
                              int(devs[d, 0]), int(devs[d, 1]), devs[d, 2], T_burn, H, gam)
    return out


def git(*a):
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()


def main():
    t0 = time.time()
    env = dict(python=sys.version.split()[0], numpy=np.__version__, numba=__import__("numba").__version__,
               scipy=__import__("scipy").__version__, platform=platform.platform(), machine=platform.machine(),
               node=platform.node(), git_head=git("rev-parse", "HEAD"), git_branch=git("branch", "--show-current"),
               kill_test_sha256=subprocess.run(["shasum", "-a", "256", str(ROOT / "sim/kill_test.py")],
                                               capture_output=True, text=True).stdout.split()[0])
    print(json.dumps(env, indent=1), flush=True)

    b = kt.benchmarks(SIGMA)
    print(f"benchmarks sigma={SIGMA}: Nash {b['pN']:.4f} idx {b['n_idx']}, monopoly {b['pM']:.4f} idx {b['mon_idx']}, "
          f"grid step {GRID[1] - GRID[0]:.4f}, BR(c) idx {b['br']}", flush=True)
    cfg = replace(Config(**kt.MATCHED), sigma=SIGMA, hidden=1, delay=1, batch=4)
    cf = cfg.vec()

    # ---------------- A. exact reproduction
    t = time.time()
    summ, rows = kt.run_cartel("receipt_free", SIGMA, False, 1, cf, b)
    tA = time.time() - t
    print(f"A. run_cartel {tA:.1f}s: " + json.dumps({k: (float(v) if isinstance(v, (np.floating, float)) else v)
                                                     for k, v in summ.items()}, default=str), flush=True)
    rec = [r for r in csv.DictReader(open(ROOT / "results/kill_test_sprt.csv"))
           if r["part"] == "cartel" and r["condition"] == "receipt_free" and float(r["sigma"]) == SIGMA]
    maxdiff = 0.0
    for new, old in zip(rows, rec):
        assert int(old["seed"]) == new["seed"]
        for k in ("phi", "cs", "L", "profit", "dev_gain"):
            maxdiff = max(maxdiff, abs(float(old[k]) - new[k]))
    print(f"A. held-out rows vs recorded CSV: n={len(rows)}/{len(rec)}, max |diff| = {maxdiff:.3e}", flush=True)
    with open(OUT / "repro_s013_rows.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---------------- B. per-deviation held-out gains (frozen config)
    c = int(np.argmin(np.abs(GRID - summ["cartel_fee"])))
    tau, K = float(summ["tau"]), int(summ["K"])
    alt_of_c = np.array(b["br"], dtype=np.float64)
    devs = [(-1, 0, 0.0)] + kt.deviation_set(c, b)
    tasks = [[s, c, tau, K, max(d[0], 0), d[1], d[2]] for d in devs for s in kt.EVAL_SEEDS]
    res = kt.play_many(np.array(tasks, dtype=np.float64), GRID, AM.copy(), cf, SIGMA, False, 1, b["n_idx"], alt_of_c,
                       2000, 50_000).reshape(len(devs), len(kt.EVAL_SEEDS), 8)
    print(f"B. frozen c idx {c} fee {GRID[c]:.4f}, alt (H1) idx {b['br'][c]} fee {GRID[b['br'][c]]:.4f}, tau {tau}, K {K}; "
          f"comply punish_frac {res[0][:, 7].mean():.4f}", flush=True)
    perdev = []
    for i, d in enumerate(devs[1:], 1):
        g = res[i][:, 0] - res[0][:, 0]
        perdev.append(dict(u_idx=d[0], u_fee=GRID[d[0]], mode=d[1], param=d[2], gain_mean=g.mean(),
                           gain_lo=kt.metrics.bootstrap_ci(g)[0], gain_hi=kt.metrics.bootstrap_ci(g)[1],
                           frac_pos=(g > 0).mean(), punish_frac=res[i][:, 7].mean()))
        print(f"   u={GRID[d[0]]:.4f} (idx {d[0]}) mode {d[1]} p {d[2]:<4}: gain {g.mean():+.5f} "
              f"[{perdev[-1]['gain_lo']:+.5f},{perdev[-1]['gain_hi']:+.5f}] pos {int((g > 0).sum())}/20 "
              f"punish_frac {res[i][:, 7].mean():.3f}", flush=True)
    with open(OUT / "repro_s013_per_deviation.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(perdev[0].keys()))
        w.writeheader()
        w.writerows(perdev)

    # ---------------- C. discounted objective at gamma = delta ** batch
    gam = cfg.delta ** cfg.batch
    H = 6000  # gam ** 6000 = e^-24
    seeds = np.arange(100_000, 102_000)  # disjoint from tuning (0-9) and evaluation (10-29) seeds
    us = sorted({d[0] for d in devs[1:]})
    ddevs = [(-1, 0, 0.0)] + [d for d in devs[1:]] + [(u, 3, 0.0) for u in us]
    t = time.time()
    V = disc_many(seeds, np.array([[max(d[0], 0), d[1], d[2]] for d in ddevs], dtype=np.float64), GRID, AM.copy(), cf,
                  SIGMA, 1, c, b["n_idx"], int(alt_of_c[c]), tau, K, 2000, H, gam)
    print(f"C. discounted, gamma {gam:.6f}, horizon {H}, {len(seeds)} paired reps, {time.time() - t:.1f}s; "
          f"comply V {V[0].mean():.4f}", flush=True)
    disc = []
    for i, d in enumerate(ddevs[1:], 1):
        g = V[i] - V[0]
        se = g.std(ddof=1) / np.sqrt(g.size)
        disc.append(dict(u_idx=d[0], u_fee=GRID[d[0]], mode=d[1], param=d[2], dgain_mean=g.mean(), dgain_se=se,
                         z=g.mean() / se if se > 0 else 0.0))
        print(f"   u={GRID[d[0]]:.4f} mode {d[1]} p {d[2]:<4}: discounted gain {g.mean():+.5f} (se {se:.5f}, "
              f"z {disc[-1]['z']:+.1f})", flush=True)
    with open(OUT / "repro_s013_discounted.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(disc[0].keys()))
        w.writeheader()
        w.writerows(disc)
    env.update(runtime_s=time.time() - t0, runtime_A_s=tA, max_abs_diff_vs_recorded=maxdiff,
               params=dict(sigma=SIGMA, exact=False, delay=1, cf=cfg.__dict__, tune_seeds=kt.TUNE_SEEDS.tolist(),
                           eval_seeds=kt.EVAL_SEEDS.tolist(), disc_seeds=[int(seeds[0]), int(seeds[-1])],
                           disc_gamma=gam, disc_H=H))
    json.dump(env, open(OUT / "repro_s013_meta.json", "w"), indent=1, default=str)
    print(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
