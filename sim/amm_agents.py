"""Q-learning fee setters in the two-pool CPMM environment of sim/amm_env.py, with dynamic LP entry/exit.

Liquidity is a slow state: each period L_i <- L_i + eta * (L0 exp(kappa (r_i - r0)) - L_i), where r_i is the
realised per-capital return (retail fees minus LVR net of arbitrage fees). Fee setters do not observe L.
The observation structure (hidden / delay / jitter / batch / filters) is identical to sim/agents.py.
"""
import numpy as np
from numba import njit, prange

from sim.agents import (ALPHA, BAT, BETA, CONV, DELTA, FMAX, FMIN, HID, SIG, TMAX, _argmax_row, _obs_state, _push)

# AMM market vector indices
A_, A0_, MU_, S_, LVR_, ZETA_, R0_, L0_, KAP_, LMIN_, LMAX_, ETA_ = range(12)


@njit(cache=True)
def _step(x1, x2, L, grid, am, cf):
    """One period in place on L. Returns eff fees, excess profits (reward), retail CS, retail W_H."""
    f1, f2 = grid[x1], grid[x2]
    if cf[SIG] > 0:
        f1 = min(max(f1 + cf[SIG] * np.random.standard_normal(), cf[FMIN]), cf[FMAX])
        f2 = min(max(f2 + cf[SIG] * np.random.standard_normal(), cf[FMIN]), cf[FMAX])
    u1 = am[A_] - f1 - am[S_] / L[0]
    u2 = am[A_] - f2 - am[S_] / L[1]
    mu = am[MU_]
    zm = max(u1 / mu, max(u2 / mu, am[A0_] / mu))
    e1, e2, e0 = np.exp(u1 / mu - zm), np.exp(u2 / mu - zm), np.exp(am[A0_] / mu - zm)
    tot = e1 + e2 + e0
    q1, q2 = e1 / tot, e2 / tot
    cs = mu * (zm + np.log(tot))
    wh = q1 * u1 + q2 * u2 + (1 - q1 - q2) * am[A0_]
    arb1 = am[LVR_] * L[0] / (1 + f1 / am[ZETA_])
    arb2 = am[LVR_] * L[1] / (1 + f2 / am[ZETA_])
    rev1, rev2 = f1 * q1, f2 * q2
    pi1 = rev1 - arb1 - am[R0_] * L[0]
    pi2 = rev2 - arb2 - am[R0_] * L[1]
    r1 = (rev1 - arb1) / L[0]
    r2 = (rev2 - arb2) / L[1]
    t1 = min(max(am[L0_] * np.exp(am[KAP_] * (r1 - am[R0_])), am[LMIN_]), am[LMAX_])
    t2 = min(max(am[L0_] * np.exp(am[KAP_] * (r2 - am[R0_])), am[LMIN_]), am[LMAX_])
    L[0] += am[ETA_] * (t1 - L[0])
    L[1] += am[ETA_] * (t2 - L[1])
    return f1, f2, pi1, pi2, cs, wh


@njit(cache=True)
def _init_q(grid, am, cf):
    """Discounted payoff vs a uniform rival at the baseline depth L0 (noise-free)."""
    m = grid.shape[0]
    gam = cf[DELTA] ** cf[BAT]
    Q1 = np.zeros((m * m, m))
    Q2 = np.zeros((m * m, m))
    cf0 = cf.copy()
    cf0[SIG] = 0.0
    for i in range(m):
        v1 = 0.0
        for j in range(m):
            L = np.array([am[L0_], am[L0_]])
            _, _, p1, _, _, _ = _step(i, j, L, grid, am, cf0)
            v1 += p1
        Q1[:, i] = v1 / m / (1 - gam)
        Q2[:, i] = v1 / m / (1 - gam)
    return Q1, Q2


@njit(cache=True)
def train_session(seed, grid, am, cf):
    np.random.seed(seed)
    m = grid.shape[0]
    Q1, Q2 = _init_q(grid, am, cf)
    g1 = np.empty(m * m, dtype=np.int64)
    g2 = np.empty(m * m, dtype=np.int64)
    for s in range(m * m):
        g1[s] = _argmax_row(Q1, s)
        g2[s] = _argmax_row(Q2, s)
    H = int(cf[4]) + int(cf[5]) + 1
    h1 = np.empty(H)
    h2 = np.empty(H)
    for j in range(H):
        h1[j] = grid[np.random.randint(m)]
        h2[j] = grid[np.random.randint(m)]
    L = np.array([am[L0_], am[L0_]])
    s1, s2 = np.random.randint(m * m), np.random.randint(m * m)
    alpha, beta, gam = cf[ALPHA], cf[BETA], cf[DELTA] ** cf[BAT]
    stable, t, Tmax, conv = 0, 0, int(cf[TMAX]), int(cf[CONV])
    while t < Tmax:
        eps = np.exp(-beta * t)
        a1 = np.random.randint(m) if np.random.random() < eps else g1[s1]
        a2 = np.random.randint(m) if np.random.random() < eps else g2[s2]
        f1, f2, pi1, pi2, cs, wh = _step(a1, a2, L, grid, am, cf)
        _push(h1, f2 if cf[HID] > 0 else grid[a2])
        _push(h2, f1 if cf[HID] > 0 else grid[a1])
        n1, n2 = _obs_state(a1, h1, grid, cf), _obs_state(a2, h2, grid, cf)
        Q1[s1, a1] = (1 - alpha) * Q1[s1, a1] + alpha * (pi1 + gam * Q1[n1, g1[n1]])
        Q2[s2, a2] = (1 - alpha) * Q2[s2, a2] + alpha * (pi2 + gam * Q2[n2, g2[n2]])
        changed = False
        b = _argmax_row(Q1, s1)
        if b != g1[s1]:
            g1[s1] = b
            changed = True
        b = _argmax_row(Q2, s2)
        if b != g2[s2]:
            g2[s2] = b
            changed = True
        stable = 0 if changed else stable + 1
        s1, s2 = n1, n2
        t += 1
        if stable >= conv:
            break
    return Q1, Q2, t, stable >= conv


@njit(cache=True)
def evaluate(Q1, Q2, seed, grid, am, cf, T_burn, T_eval):
    """Greedy play. Returns mean [pi1, pi2, CS, W_H, posted f1, posted f2, L1, L2, slippage s/L avg]."""
    np.random.seed(seed)
    m = grid.shape[0]
    H = int(cf[4]) + int(cf[5]) + 1
    h1 = np.empty(H)
    h2 = np.empty(H)
    for j in range(H):
        h1[j] = grid[np.random.randint(m)]
        h2[j] = grid[np.random.randint(m)]
    L = np.array([am[L0_], am[L0_]])
    s1, s2 = np.random.randint(m * m), np.random.randint(m * m)
    out = np.zeros(9)
    for t in range(T_burn + T_eval):
        a1, a2 = _argmax_row(Q1, s1), _argmax_row(Q2, s2)
        f1, f2, pi1, pi2, cs, wh = _step(a1, a2, L, grid, am, cf)
        if t >= T_burn:
            out += np.array([pi1, pi2, cs, wh, grid[a1], grid[a2], L[0], L[1],
                             0.5 * (am[S_] / L[0] + am[S_] / L[1])])
        _push(h1, f2 if cf[HID] > 0 else grid[a2])
        _push(h2, f1 if cf[HID] > 0 else grid[a1])
        s1, s2 = _obs_state(a1, h1, grid, cf), _obs_state(a2, h2, grid, cf)
    return out / T_eval


@njit(parallel=True, cache=True)
def run_many(seeds, grid, am, cf, T_eval):
    S = seeds.shape[0]
    res = np.empty((S, 9))
    T = np.empty(S, dtype=np.int64)
    conv = np.empty(S, dtype=np.bool_)
    for k in prange(S):
        Q1, Q2, t, c = train_session(seeds[k], grid, am, cf)
        res[k] = evaluate(Q1, Q2, 1000 + seeds[k], grid, am, cf, 2000, T_eval)
        T[k], conv[k] = t, c
    return res, T, conv
