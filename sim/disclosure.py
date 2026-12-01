"""Voluntary-disclosure attack on hidden quotes (Phase 2.5 Task 2).

Each LP's action is (fee tier, disclose bit): 2m actions. If LP j discloses in period t, LP i's next state
uses j's exact POSTED fee from period t, bypassing reveal delay and VRF jitter (a commit-reveal committer can
always open its own commitment early: it knows the value and the salt). Otherwise i sees the hidden,
delayed, jittered observation exactly as in Design C.

mode 0: no disclosure possible (Design C as before)
mode 1: both LPs always disclose (forced) -- by construction the same observation structure as public d=0
mode 2: disclosure is a learned action bit, initialised so that "do not disclose" wins ties
"""
import numpy as np
from numba import njit, prange

from sim.agents import (BAT, BETA, ALPHA, CONV, DELTA, HID, TMAX, _argmax_row, _nearest, _obs_state, _push,
                        _realise, init_q)


@njit(cache=True)
def _state(own_fee, hist, disc, disc_val, grid, cf):
    if disc:
        return own_fee * grid.shape[0] + _nearest(grid, disc_val)
    return _obs_state(own_fee, hist, grid, cf)


@njit(cache=True)
def _split(a, m, mode):
    if mode == 2:
        return a % m, a // m
    return a, 1 if mode == 1 else 0


@njit(cache=True)
def train_session(seed, grid, mk, cf, mode):
    np.random.seed(seed)
    m = grid.shape[0]
    q1, q2 = init_q(grid, mk, cf)
    nA = 2 * m if mode == 2 else m
    Q1 = np.zeros((m * m, nA))
    Q2 = np.zeros((m * m, nA))
    for k in range(nA):
        Q1[:, k] = q1[:, k % m]
        Q2[:, k] = q2[:, k % m]
    g1 = np.empty(m * m, dtype=np.int64)
    g2 = np.empty(m * m, dtype=np.int64)
    for s in range(m * m):
        g1[s] = _argmax_row(Q1, s)
        g2[s] = _argmax_row(Q2, s)
    H = int(cf[5]) + int(cf[4]) + 1
    h1 = np.empty(H)
    h2 = np.empty(H)
    for j in range(H):
        h1[j] = grid[np.random.randint(m)]
        h2[j] = grid[np.random.randint(m)]
    s1, s2 = np.random.randint(m * m), np.random.randint(m * m)
    alpha, beta, gam = cf[ALPHA], cf[BETA], cf[DELTA] ** cf[BAT]
    stable, t, Tmax, conv = 0, 0, int(cf[TMAX]), int(cf[CONV])
    while t < Tmax:
        eps = np.exp(-beta * t)
        a1 = np.random.randint(nA) if np.random.random() < eps else g1[s1]
        a2 = np.random.randint(nA) if np.random.random() < eps else g2[s2]
        x1, d1 = _split(a1, m, mode)
        x2, d2 = _split(a2, m, mode)
        f1, f2, pi1, pi2, wh, cs = _realise(x1, x2, grid, mk, cf)
        _push(h1, f2 if cf[HID] > 0 else grid[x2])
        _push(h2, f1 if cf[HID] > 0 else grid[x1])
        n1 = _state(x1, h1, d2, grid[x2], grid, cf)
        n2 = _state(x2, h2, d1, grid[x1], grid, cf)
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
def evaluate(Q1, Q2, seed, grid, mk, cf, mode, T_burn, T_eval):
    """Greedy play. Returns mean [pi1, pi2, W_H, CS, posted f1, posted f2, disclose1, disclose2]."""
    np.random.seed(seed)
    m = grid.shape[0]
    H = int(cf[5]) + int(cf[4]) + 1
    h1 = np.empty(H)
    h2 = np.empty(H)
    for j in range(H):
        h1[j] = grid[np.random.randint(m)]
        h2[j] = grid[np.random.randint(m)]
    s1, s2 = np.random.randint(m * m), np.random.randint(m * m)
    out = np.zeros(8)
    for t in range(T_burn + T_eval):
        x1, d1 = _split(_argmax_row(Q1, s1), m, mode)
        x2, d2 = _split(_argmax_row(Q2, s2), m, mode)
        f1, f2, pi1, pi2, wh, cs = _realise(x1, x2, grid, mk, cf)
        if t >= T_burn:
            out += np.array([pi1, pi2, wh, cs, grid[x1], grid[x2], d1, d2])
        _push(h1, f2 if cf[HID] > 0 else grid[x2])
        _push(h2, f1 if cf[HID] > 0 else grid[x1])
        s1 = _state(x1, h1, d2, grid[x2], grid, cf)
        s2 = _state(x2, h2, d1, grid[x1], grid, cf)
    return out / T_eval


@njit(parallel=True, cache=True)
def run_many(seeds, grid, mk, cf, mode, T_eval):
    S = seeds.shape[0]
    res = np.empty((S, 8))
    T = np.empty(S, dtype=np.int64)
    conv = np.empty(S, dtype=np.bool_)
    for k in prange(S):
        Q1, Q2, t, c = train_session(seeds[k], grid, mk, cf, mode)
        res[k] = evaluate(Q1, Q2, 1000 + seeds[k], grid, mk, cf, mode, 1000, T_eval)
        T[k], conv[k] = t, c
    return res, T, conv
