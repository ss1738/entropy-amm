"""Phase 2.6: receipt-free secret overrides (MACI-style) vs verifiable disclosure, in both environments.

Action a = msg * m + fee, where fee is the EXECUTED (true) fee tier and msg is what the LP publishes.
  mode 0  none        : msg space {0}; rivals see only the Design C channel (hidden, delayed, jittered).
  mode 2  verifiable  : msg in {0 silent, 1 open commitment}; opening reveals the exact executed fee (the
                        committed quote IS the executed quote when overrides are impossible).
  mode 3  binary talk : msg in {0 silent, 1 claim_high}; unverifiable (a secret override can always replace the
                        committed quote), so msg is cheap talk. Rival's state = (own fee, Design C obs, msg).
  mode 4  full talk   : msg in {0 silent} U {claim fee k}; unverifiable. Rival's state = (own fee, obs, msg).
  mode 5  blind talk  : binary message ACTION as in mode 3, but the rival's message is excluded from the state
                        (Phase 2.6b control: state space identical to mode 0, action space identical to mode 3).
nash_fee > 0 selects the Nash-centred Q initialisation (payoff vs a rival at the grid Nash fee) instead of
the default (payoff vs a uniform rival, which favours above-Nash fees).
In modes 3/4 the message carries no verification: a rival can never confirm msg against the executed fee
except through the noisy, delayed Design C channel, which is unchanged.

env 0 = Calvano logit game (sim/agents._realise); env 1 = CPMM with LVR + LP entry/exit (sim/amm_agents._step).
"""
import numpy as np
from numba import njit, prange

from sim import amm_agents
from sim.agents import (ALPHA, BAT, BETA, CONV, DELTA, HID, SIG, TMAX, _argmax_row, _nearest, _obs_state, _push,
                        _realise, init_q)


@njit(cache=True)
def n_msg(mode, m):
    if mode == 2 or mode == 3 or mode == 5:
        return 2
    if mode == 4:
        return m + 1
    return 1


@njit(cache=True)
def _sm(mode, nM):
    """Message codes carried in the state: only the talk modes that let rivals see the message."""
    return nM if (mode == 3 or mode == 4) else 1


@njit(cache=True)
def _env_step(env, x1, x2, L, grid, mk, cf):
    """Uniform return: f1, f2, pi1, pi2, CS, W_H."""
    if env == 1:
        return amm_agents._step(x1, x2, L, grid, mk, cf)
    f1, f2, pi1, pi2, wh, cs = _realise(x1, x2, grid, mk, cf)
    return f1, f2, pi1, pi2, cs, wh


@njit(cache=True)
def _state(mode, own_fee, hist, rival_fee, rival_msg, grid, cf, nM):
    """Rival-message-augmented state. Verifiable opening (mode 2, msg 1) replaces the obs with the exact fee."""
    if mode == 2 and rival_msg == 1:
        base = own_fee * grid.shape[0] + _nearest(grid, grid[rival_fee])
    else:
        base = _obs_state(own_fee, hist, grid, cf)
    code = rival_msg if (mode == 3 or mode == 4) else 0
    return base * nM + code


@njit(cache=True)
def _init(env, mode, grid, mk, cf, nash_fee):
    m = grid.shape[0]
    if env == 1:
        q1, q2 = amm_agents._init_q(grid, mk, cf)
    else:
        q1, q2 = init_q(grid, mk, cf)
    if nash_fee > 0:
        kN = _nearest(grid, nash_fee)
        gam = cf[DELTA] ** cf[BAT]
        cf0 = cf.copy()
        cf0[SIG] = 0.0
        for a in range(m):
            L = np.array([mk[7], mk[7]]) if env == 1 else np.ones(2)
            _, _, p1, _, _, _ = _env_step(env, a, kN, L, grid, mk, cf0)
            q1[:, a] = p1 / (1 - gam)
            q2[:, a] = p1 / (1 - gam)
    nM = n_msg(mode, m)
    sM = _sm(mode, nM)
    nA = m * (nM if mode != 0 else 1)
    Q1 = np.zeros((m * m * sM, nA))
    Q2 = np.zeros_like(Q1)
    for s in range(Q1.shape[0]):
        base = s // sM
        for a in range(nA):
            Q1[s, a] = q1[base, a % m]
            Q2[s, a] = q2[base, a % m]
    return Q1, Q2


@njit(cache=True)
def _start(env, mk, m, H, grid):
    h1 = np.empty(H)
    h2 = np.empty(H)
    for j in range(H):
        h1[j] = grid[np.random.randint(m)]
        h2[j] = grid[np.random.randint(m)]
    L = np.array([mk[7], mk[7]]) if env == 1 else np.ones(2)
    return h1, h2, L


@njit(cache=True)
def train_session(seed, env, mode, grid, mk, cf, nash_fee):
    np.random.seed(seed)
    m = grid.shape[0]
    nM = n_msg(mode, m)
    sM = _sm(mode, nM)
    Q1, Q2 = _init(env, mode, grid, mk, cf, nash_fee)
    nS, nA = Q1.shape
    g1 = np.empty(nS, dtype=np.int64)
    g2 = np.empty(nS, dtype=np.int64)
    for s in range(nS):
        g1[s] = _argmax_row(Q1, s)
        g2[s] = _argmax_row(Q2, s)
    H = int(cf[4]) + int(cf[5]) + 1
    h1, h2, L = _start(env, mk, m, H, grid)
    s1, s2 = np.random.randint(nS), np.random.randint(nS)
    alpha, beta, gam = cf[ALPHA], cf[BETA], cf[DELTA] ** cf[BAT]
    stable, t, Tmax, conv = 0, 0, int(cf[TMAX]), int(cf[CONV])
    while t < Tmax:
        eps = np.exp(-beta * t)
        a1 = np.random.randint(nA) if np.random.random() < eps else g1[s1]
        a2 = np.random.randint(nA) if np.random.random() < eps else g2[s2]
        x1, m1 = a1 % m, a1 // m
        x2, m2 = a2 % m, a2 // m
        f1, f2, pi1, pi2, cs, wh = _env_step(env, x1, x2, L, grid, mk, cf)
        _push(h1, f2 if cf[HID] > 0 else grid[x2])
        _push(h2, f1 if cf[HID] > 0 else grid[x1])
        n1 = _state(mode, x1, h1, x2, m2, grid, cf, sM)
        n2 = _state(mode, x2, h2, x1, m1, grid, cf, sM)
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
def evaluate(Q1, Q2, seed, env, mode, grid, mk, cf, T_burn, T_eval):
    """Greedy play. Returns (means [pi1, pi2, CS, W_H, posted f1, posted f2, msg-nonzero rate], joint counts
    msg x executed fee, pooled over both agents)."""
    np.random.seed(seed)
    m = grid.shape[0]
    nM = n_msg(mode, m)
    sM = _sm(mode, nM)
    H = int(cf[4]) + int(cf[5]) + 1
    h1, h2, L = _start(env, mk, m, H, grid)
    s1, s2 = np.random.randint(Q1.shape[0]), np.random.randint(Q1.shape[0])
    out = np.zeros(7)
    joint = np.zeros((nM, m))
    for t in range(T_burn + T_eval):
        a1, a2 = _argmax_row(Q1, s1), _argmax_row(Q2, s2)
        x1, m1 = a1 % m, a1 // m
        x2, m2 = a2 % m, a2 // m
        f1, f2, pi1, pi2, cs, wh = _env_step(env, x1, x2, L, grid, mk, cf)
        if t >= T_burn:
            out += np.array([pi1, pi2, cs, wh, grid[x1], grid[x2], 0.5 * ((m1 > 0) + (m2 > 0))])
            joint[m1, x1] += 1
            joint[m2, x2] += 1
        _push(h1, f2 if cf[HID] > 0 else grid[x2])
        _push(h2, f1 if cf[HID] > 0 else grid[x1])
        s1 = _state(mode, x1, h1, x2, m2, grid, cf, sM)
        s2 = _state(mode, x2, h2, x1, m1, grid, cf, sM)
    return out / T_eval, joint


@njit(cache=True)
def _myopic_br(env, x2, L, grid, mk, cf):
    cf0 = cf.copy()
    cf0[SIG] = 0.0
    best, bi = -1e18, 0
    for k in range(grid.shape[0]):
        Lc = L.copy()
        _, _, p1, _, _, _ = _env_step(env, k, x2, Lc, grid, mk, cf0)
        if p1 > best:
            best, bi = p1, k
    return bi


@njit(cache=True)
def irf(Q1, Q2, seed, env, mode, grid, mk, cf, T_burn, horizon, reps):
    """SECRET undercut: at k = 0 agent 1 executes its myopic best response but sends the message its greedy
    policy would have sent. Common random numbers across branches. Returns rival fee path diff and
    agent 1's discounted profit gain."""
    m = grid.shape[0]
    nM = n_msg(mode, m)
    sM = _sm(mode, nM)
    H = int(cf[4]) + int(cf[5]) + 1
    gam = cf[DELTA] ** cf[BAT]
    d2 = np.zeros(horizon)
    gain = 0.0
    for r in range(reps):
        np.random.seed(seed * 100003 + r)
        h1, h2, L = _start(env, mk, m, H, grid)
        s1, s2 = np.random.randint(Q1.shape[0]), np.random.randint(Q1.shape[0])
        for t in range(T_burn):
            a1, a2 = _argmax_row(Q1, s1), _argmax_row(Q2, s2)
            x1, m1 = a1 % m, a1 // m
            x2, m2 = a2 % m, a2 // m
            f1, f2, _, _, _, _ = _env_step(env, x1, x2, L, grid, mk, cf)
            _push(h1, f2 if cf[HID] > 0 else grid[x2])
            _push(h2, f1 if cf[HID] > 0 else grid[x1])
            s1 = _state(mode, x1, h1, x2, m2, grid, cf, sM)
            s2 = _state(mode, x2, h2, x1, m1, grid, cf, sM)
        bseed = seed * 7919 + r + 1
        for dev in range(2):
            np.random.seed(bseed)
            b1, b2, Lb = h1.copy(), h2.copy(), L.copy()
            t1, t2 = s1, s2
            v = 0.0
            for k in range(horizon):
                a1, a2 = _argmax_row(Q1, t1), _argmax_row(Q2, t2)
                x1, m1 = a1 % m, a1 // m
                x2, m2 = a2 % m, a2 // m
                if dev == 1 and k == 0:
                    x1 = _myopic_br(env, x2, Lb, grid, mk, cf)
                f1, f2, p1, _, _, _ = _env_step(env, x1, x2, Lb, grid, mk, cf)
                v += gam**k * p1
                d2[k] += (1.0 if dev == 1 else -1.0) * grid[x2]
                _push(b1, f2 if cf[HID] > 0 else grid[x2])
                _push(b2, f1 if cf[HID] > 0 else grid[x1])
                t1 = _state(mode, x1, b1, x2, m2, grid, cf, sM)
                t2 = _state(mode, x2, b2, x1, m1, grid, cf, sM)
            gain += v if dev == 1 else -v
    return d2 / reps, gain / reps


@njit(parallel=True, cache=True)
def run_many(seeds, env, mode, grid, mk, cf, T_eval, irf_reps, horizon, nash_fee):
    S, m = seeds.shape[0], grid.shape[0]
    nM = n_msg(mode, m)
    res = np.empty((S, 7))
    joints = np.empty((S, nM, m))
    irfs = np.empty((S, horizon))
    gains = np.empty(S)
    T = np.empty(S, dtype=np.int64)
    conv = np.empty(S, dtype=np.bool_)
    for k in prange(S):
        Q1, Q2, t, c = train_session(seeds[k], env, mode, grid, mk, cf, nash_fee)
        res[k], joints[k] = evaluate(Q1, Q2, 1000 + seeds[k], env, mode, grid, mk, cf, 2000, T_eval)
        irfs[k], gains[k] = irf(Q1, Q2, seeds[k], env, mode, grid, mk, cf, 2000, horizon, irf_reps)
        T[k], conv[k] = t, c
    return res, joints, irfs, gains, T, conv
