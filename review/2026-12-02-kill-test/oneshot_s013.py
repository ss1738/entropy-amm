"""Follow-up to repro_s013.py part C: one-shot undercut to c-1 (idx 12) under the model discount, high precision.
start=0: first cooperative period after burn-in (as part C). start=1: first period after a punishment phase ends
(both CUSUMs just reset to 0: the deviator's most favourable public state)."""
import sys, time
from pathlib import Path
import numpy as np
from numba import njit, prange
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from sim import kill_test as kt
from sim.amm_agents import _step
from sim.amm_experiments import AM, GRID

@njit
def run(seed, grid, am, cf, sigma, c, n_idx, alt, tau, K, u, dev, after_pun, T_burn, H, gam):
    np.random.seed(seed)
    L = np.array([am[7], am[7]]); S0 = 0.0; S1 = 0.0; punish = 0
    pv0 = np.zeros(2); pv1 = np.zeros(2); pc = np.zeros(2, dtype=np.bool_)
    m0, m1 = grid[c], grid[alt]; start = -1; v = 0.0; w = 1.0; prev_pun = False
    for t in range(T_burn + 200_000):
        coop = punish == 0
        if start < 0 and t >= T_burn and coop and ((not after_pun) or prev_pun):
            start = t
        prev_pun = not coop
        x0 = c; x1 = c
        if coop:
            if dev and t == start:
                x0 = u
        else:
            x0 = n_idx; x1 = n_idx; punish -= 1
        f0, f1, p0, p1, cs, wh = _step(x0, x1, L, grid, am, cf)
        if start >= 0:
            v += w * p0; w *= gam
            if t - start >= H:
                break
        pv0[1], pv1[1], pc[1] = pv0[0], pv1[0], pc[0]; pv0[0], pv1[0], pc[0] = f0, f1, coop
        if t >= 1 and pc[1] and punish == 0:
            S0 = max(0.0, S0 + kt.llr(pv0[1], m0, m1, sigma, False)); S1 = max(0.0, S1 + kt.llr(pv1[1], m0, m1, sigma, False))
            if S0 >= tau or S1 >= tau:
                punish = K; S0 = 0.0; S1 = 0.0
    return v

@njit(parallel=True)
def many(seeds, grid, am, cf, sigma, c, n_idx, alt, tau, K, u, after_pun, T_burn, H, gam):
    g = np.empty(seeds.shape[0])
    for k in prange(seeds.shape[0]):
        a = run(seeds[k], grid, am, cf, sigma, c, n_idx, alt, tau, K, u, True, after_pun, T_burn, H, gam)
        b = run(seeds[k], grid, am, cf, sigma, c, n_idx, alt, tau, K, u, False, after_pun, T_burn, H, gam)
        g[k] = a - b
    return g

from dataclasses import replace
from sim.agents import Config
b = kt.benchmarks(0.13); cf = replace(Config(**kt.MATCHED), sigma=0.13, hidden=1, delay=1, batch=4).vec()
gam = 0.999 ** 4; seeds = np.arange(200_000, 300_000)
for after in (False, True):
    t = time.time()
    g = many(seeds, GRID, AM.copy(), cf, 0.13, 13, b["n_idx"], b["br"][13], 4.0, 20, 12, after, 2000, 6000, gam)
    se = g.std(ddof=1) / np.sqrt(g.size)
    print(f"one-shot u=idx12 ({GRID[12]:.4f}) start={'after-punishment' if after else 'first-coop'}: n={g.size} "
          f"discounted gain {g.mean():+.5f} se {se:.5f} z {g.mean()/se:+.2f}  frac>0 {(g>0).mean():.3f}  ({time.time()-t:.1f}s)")
