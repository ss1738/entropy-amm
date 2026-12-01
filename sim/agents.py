"""Calvano-style tabular Q-learning for N=2 LPs, compiled with numba, plus a noise-filtering variant.

One session = two independent Q-learners repeatedly posting fees on the grid. Every perturbation design
is a setting of one config vector (see `Config`), so all designs share one code path.

Observation model (the crux, MATH_SPEC section 4.1):
  hidden = 0: agents observe rivals' POSTED fee (on-chain quotes are public). Noise only touches payoffs.
  hidden = 1: agents observe only the rival's REALISED effective fee (requires commit-reveal / hidden quotes).
State of agent i = (own last action, rival observation averaged over `window` periods, `delay` periods old),
rounded to the nearest grid fee. window = 1, delay = 0 is exactly Calvano's memory-one state.
"""
from __future__ import annotations

from dataclasses import astuple, dataclass

import numpy as np
from numba import njit, prange


@dataclass(frozen=True)
class Config:
    sigma: float = 0.0  # Design A/C: std of VRF fee jitter eta (fee units)
    hidden: int = 0  # 1 = state uses realised (noisy) rival fee, 0 = posted rival fee
    tau: float = 0.0  # Design B: routing temperature; 0 means "use the trader logit mu"
    K: int = 0  # Design B: orders sampled per period (0 = expected flow, no sampling noise)
    delay: int = 0  # Design C: extra periods before a rival's fee is revealed
    window: int = 1  # adversarial filter: rolling mean over this many observations
    batch: int = 1  # Design C: blocks per decision; per-decision discount = delta ** batch
    fmin: float = 1.0  # clip bounds for the effective fee
    fmax: float = 3.0
    # learning hyperparameters (Calvano 2020 baseline)
    alpha: float = 0.15
    beta: float = 4e-6
    delta: float = 0.95
    T_max: int = 3_000_000
    conv: int = 100_000
    ema: float = 0.0  # >0: geometric weights ema**j over the `window` (belief-state filter)

    def vec(self) -> np.ndarray:
        return np.array(astuple(self), dtype=np.float64)


# config vector indices
SIG, HID, TAU, KK, DLY, WIN, BAT, FMIN, FMAX, ALPHA, BETA, DELTA, TMAX, CONV, EMA = range(15)
# market vector: a, a0, c, mu
A_, A0_, C_, MU_ = range(4)


@njit(cache=True)
def _shares(f1, f2, mk, temp):
    z1 = (mk[A_] - f1) / temp
    z2 = (mk[A_] - f2) / temp
    z0 = mk[A0_] / temp
    zm = max(z1, max(z2, z0))
    e1, e2, e0 = np.exp(z1 - zm), np.exp(z2 - zm), np.exp(z0 - zm)
    s = e1 + e2 + e0
    return e1 / s, e2 / s, zm + np.log(s)


@njit(cache=True)
def _nearest(grid, x):
    m = grid.shape[0]
    step = (grid[m - 1] - grid[0]) / (m - 1)
    k = int(np.floor((x - grid[0]) / step + 0.5))
    return min(max(k, 0), m - 1)


@njit(cache=True)
def _realise(a1, a2, grid, mk, cf):
    """One period. Returns effective fees, realised profits, human welfare W_H, logit CS."""
    f1, f2 = grid[a1], grid[a2]
    if cf[SIG] > 0:
        f1 = min(max(f1 + cf[SIG] * np.random.standard_normal(), cf[FMIN]), cf[FMAX])
        f2 = min(max(f2 + cf[SIG] * np.random.standard_normal(), cf[FMIN]), cf[FMAX])
    temp = cf[TAU] if cf[TAU] > 0 else mk[MU_]
    q1, q2, lse = _shares(f1, f2, mk, temp)
    K = int(cf[KK])
    if K > 0:
        n1 = np.random.binomial(K, q1)
        rest = 1.0 - q1
        n2 = np.random.binomial(K - n1, min(q2 / rest, 1.0)) if rest > 0 else 0
        q1, q2 = n1 / K, n2 / K
    pi1 = (f1 - mk[C_]) * q1
    pi2 = (f2 - mk[C_]) * q2
    q0 = 1.0 - q1 - q2
    wh = q1 * (mk[A_] - f1) + q2 * (mk[A_] - f2) + q0 * mk[A0_]
    cs = temp * lse
    return f1, f2, pi1, pi2, wh, cs


@njit(cache=True)
def _obs_state(own, hist, grid, cf):
    d, w = int(cf[DLY]), int(cf[WIN])
    acc, wsum, wt = 0.0, 0.0, 1.0
    for j in range(d, d + w):
        acc += wt * hist[j]
        wsum += wt
        if cf[EMA] > 0:
            wt *= cf[EMA]
    return own * grid.shape[0] + _nearest(grid, acc / wsum)


@njit(cache=True)
def _push(hist, v):
    for j in range(hist.shape[0] - 1, 0, -1):
        hist[j] = hist[j - 1]
    hist[0] = v


@njit(cache=True)
def _argmax_row(Q, s):
    best, bi = Q[s, 0], 0
    for k in range(1, Q.shape[1]):
        if Q[s, k] > best:
            best, bi = Q[s, k], k
    return bi


@njit(cache=True)
def init_q(grid, mk, cf):
    """Calvano initialisation: payoff against a uniformly random rival, discounted. Noise-free expected payoff."""
    m = grid.shape[0]
    temp = cf[TAU] if cf[TAU] > 0 else mk[MU_]
    gam = cf[DELTA] ** cf[BAT]
    Q1 = np.zeros((m * m, m))
    Q2 = np.zeros((m * m, m))
    for i in range(m):
        v1 = 0.0
        v2 = 0.0
        for j in range(m):
            q1, q2, _ = _shares(grid[i], grid[j], mk, temp)
            v1 += (grid[i] - mk[C_]) * q1
            r1, r2, _ = _shares(grid[j], grid[i], mk, temp)
            v2 += (grid[i] - mk[C_]) * r2
        Q1[:, i] = v1 / m / (1 - gam)
        Q2[:, i] = v2 / m / (1 - gam)
    return Q1, Q2


@njit(cache=True)
def train_session(seed, grid, mk, cf):
    np.random.seed(seed)
    m = grid.shape[0]
    Q1, Q2 = init_q(grid, mk, cf)
    g1 = np.empty(m * m, dtype=np.int64)
    g2 = np.empty(m * m, dtype=np.int64)
    for s in range(m * m):
        g1[s] = _argmax_row(Q1, s)
        g2[s] = _argmax_row(Q2, s)
    H = int(cf[DLY]) + int(cf[WIN]) + 1
    h1 = np.empty(H)  # agent 1's observations of agent 2
    h2 = np.empty(H)
    for j in range(H):
        h1[j] = grid[np.random.randint(m)]
        h2[j] = grid[np.random.randint(m)]
    a1, a2 = np.random.randint(m), np.random.randint(m)
    s1, s2 = _obs_state(a1, h1, grid, cf), _obs_state(a2, h2, grid, cf)
    alpha, beta, gam = cf[ALPHA], cf[BETA], cf[DELTA] ** cf[BAT]
    stable, t = 0, 0
    Tmax, conv = int(cf[TMAX]), int(cf[CONV])
    while t < Tmax:
        eps = np.exp(-beta * t)
        a1 = np.random.randint(m) if np.random.random() < eps else g1[s1]
        a2 = np.random.randint(m) if np.random.random() < eps else g2[s2]
        f1, f2, pi1, pi2, wh, cs = _realise(a1, a2, grid, mk, cf)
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


@njit(parallel=True, cache=True)
def train_many(seeds, grid, mk, cf):
    S, m = seeds.shape[0], grid.shape[0]
    Q1s = np.empty((S, m * m, m))
    Q2s = np.empty((S, m * m, m))
    T = np.empty(S, dtype=np.int64)
    conv = np.empty(S, dtype=np.bool_)
    for k in prange(S):
        Q1, Q2, t, c = train_session(seeds[k], grid, mk, cf)
        Q1s[k], Q2s[k], T[k], conv[k] = Q1, Q2, t, c
    return Q1s, Q2s, T, conv


# ------------------------------------------------------------------ evaluation of converged greedy policies

@njit(cache=True)
def evaluate(Q1, Q2, seed, grid, mk, cf, T_burn, T_eval, rho):
    """Greedy play (no learning). With prob rho agent 1 plays a uniformly random 'probe' action; the
    probe pairs (a1_t, a2_{t-1}, a2_{t+1}) are recorded for the MI / transfer-entropy estimate.
    Returns mean pi1, pi2, W_H, CS, posted f1, posted f2 and a probe count tensor
    [a2 at probe time - 1, a1 probe, a2 at probe time + 1 + delay]."""
    np.random.seed(seed)
    m = grid.shape[0]
    H = int(cf[DLY]) + int(cf[WIN]) + 1
    h1 = np.empty(H)
    h2 = np.empty(H)
    for j in range(H):
        h1[j] = grid[np.random.randint(m)]
        h2[j] = grid[np.random.randint(m)]
    a1, a2 = np.random.randint(m), np.random.randint(m)
    s1, s2 = _obs_state(a1, h1, grid, cf), _obs_state(a2, h2, grid, cf)
    sums = np.zeros(6)
    counts = np.zeros((m, m, m))
    L = int(cf[DLY]) + 2  # rival reacts to a1_t at t + 1 + delay
    pend = np.full(L, -1, dtype=np.int64)
    prev_a2 = a2
    for t in range(T_burn + T_eval):
        probe = t >= T_burn and np.random.random() < rho
        a1 = np.random.randint(m) if probe else _argmax_row(Q1, s1)
        a2 = _argmax_row(Q2, s2)
        slot = t % L
        if pend[slot] >= 0:
            counts[pend[slot] // m, pend[slot] % m, a2] += 1
            pend[slot] = -1
        if probe:
            pend[(t + L - 1) % L] = prev_a2 * m + a1
        f1, f2, pi1, pi2, wh, cs = _realise(a1, a2, grid, mk, cf)
        if t >= T_burn:
            sums[0] += pi1
            sums[1] += pi2
            sums[2] += wh
            sums[3] += cs
            sums[4] += grid[a1]
            sums[5] += grid[a2]
        _push(h1, f2 if cf[HID] > 0 else grid[a2])
        _push(h2, f1 if cf[HID] > 0 else grid[a1])
        s1, s2 = _obs_state(a1, h1, grid, cf), _obs_state(a2, h2, grid, cf)
        prev_a2 = a2
    return sums / T_eval, counts


@njit(cache=True)
def _static_br(a2, grid, mk, cf):
    temp = cf[TAU] if cf[TAU] > 0 else mk[MU_]
    best, bi = -1.0, 0
    for k in range(grid.shape[0]):
        q1, q2, _ = _shares(grid[k], grid[a2], mk, temp)
        v = (grid[k] - mk[C_]) * q1
        if v > best:
            best, bi = v, k
    return bi


@njit(cache=True)
def irf(Q1, Q2, seed, grid, mk, cf, T_burn, horizon, reps):
    """Forced one-period deviation by agent 1 to its static best response, then greedy play.
    Both branches share the noise stream (common random numbers). Returns mean posted-fee paths
    (dev - no-dev) for agent 2 and agent 1, and agent 1's discounted profit gain from deviating."""
    m = grid.shape[0]
    H = int(cf[DLY]) + int(cf[WIN]) + 1
    gam = cf[DELTA] ** cf[BAT]
    d2 = np.zeros(horizon)
    d1 = np.zeros(horizon)
    gain = 0.0
    for r in range(reps):
        np.random.seed(seed * 100003 + r)
        h1 = np.empty(H)
        h2 = np.empty(H)
        for j in range(H):
            h1[j] = grid[np.random.randint(m)]
            h2[j] = grid[np.random.randint(m)]
        a1, a2 = np.random.randint(m), np.random.randint(m)
        s1, s2 = _obs_state(a1, h1, grid, cf), _obs_state(a2, h2, grid, cf)
        for t in range(T_burn):
            a1, a2 = _argmax_row(Q1, s1), _argmax_row(Q2, s2)
            f1, f2, _, _, _, _ = _realise(a1, a2, grid, mk, cf)
            _push(h1, f2 if cf[HID] > 0 else grid[a2])
            _push(h2, f1 if cf[HID] > 0 else grid[a1])
            s1, s2 = _obs_state(a1, h1, grid, cf), _obs_state(a2, h2, grid, cf)
        branch_seed = seed * 7919 + r + 1
        for dev in range(2):
            np.random.seed(branch_seed)
            b1, b2 = h1.copy(), h2.copy()
            t1, t2 = s1, s2
            v = 0.0
            for k in range(horizon):
                x1 = _argmax_row(Q1, t1)
                x2 = _argmax_row(Q2, t2)
                if dev == 1 and k == 0:
                    x1 = _static_br(x2, grid, mk, cf)
                f1, f2, p1, _, _, _ = _realise(x1, x2, grid, mk, cf)
                v += gam**k * p1
                sgn = 1.0 if dev == 1 else -1.0
                d2[k] += sgn * grid[x2]
                d1[k] += sgn * grid[x1]
                _push(b1, f2 if cf[HID] > 0 else grid[x2])
                _push(b2, f1 if cf[HID] > 0 else grid[x1])
                t1, t2 = _obs_state(x1, b1, grid, cf), _obs_state(x2, b2, grid, cf)
            gain += v if dev == 1 else -v
    return d2 / reps, d1 / reps, gain / reps


# ------------------------------------------------------------------ policy-gradient adversary (tabular softmax actor-critic)

@njit(cache=True)
def _softmax_sample(theta, s):
    m = theta.shape[1]
    mx = theta[s, 0]
    for k in range(1, m):
        mx = max(mx, theta[s, k])
    p = np.empty(m)
    tot = 0.0
    for k in range(m):
        p[k] = np.exp(theta[s, k] - mx)
        tot += p[k]
    u = np.random.random() * tot
    acc = 0.0
    for k in range(m):
        acc += p[k]
        if u <= acc:
            return k, p / tot
    return m - 1, p / tot


@njit(cache=True)
def train_session_ac(seed, grid, mk, cf, lr_actor, T):
    """One-step actor-critic (policy gradient with a learned state-value baseline) for both LPs.
    Critic step size = cf[ALPHA]; fixed horizon T (no convergence test). Returns logits (usable as greedy Q)."""
    np.random.seed(seed)
    m = grid.shape[0]
    th1 = np.zeros((m * m, m))
    th2 = np.zeros((m * m, m))
    V1 = np.zeros(m * m)
    V2 = np.zeros(m * m)
    H = int(cf[DLY]) + int(cf[WIN]) + 1
    h1 = np.empty(H)
    h2 = np.empty(H)
    for j in range(H):
        h1[j] = grid[np.random.randint(m)]
        h2[j] = grid[np.random.randint(m)]
    a1, a2 = np.random.randint(m), np.random.randint(m)
    s1, s2 = _obs_state(a1, h1, grid, cf), _obs_state(a2, h2, grid, cf)
    ac, gam = cf[ALPHA], cf[DELTA] ** cf[BAT]
    for t in range(T):
        a1, p1 = _softmax_sample(th1, s1)
        a2, p2 = _softmax_sample(th2, s2)
        f1, f2, pi1, pi2, wh, cs = _realise(a1, a2, grid, mk, cf)
        _push(h1, f2 if cf[HID] > 0 else grid[a2])
        _push(h2, f1 if cf[HID] > 0 else grid[a1])
        n1, n2 = _obs_state(a1, h1, grid, cf), _obs_state(a2, h2, grid, cf)
        d1 = pi1 + gam * V1[n1] - V1[s1]
        d2 = pi2 + gam * V2[n2] - V2[s2]
        V1[s1] += ac * d1
        V2[s2] += ac * d2
        for k in range(m):
            th1[s1, k] -= lr_actor * d1 * p1[k]
            th2[s2, k] -= lr_actor * d2 * p2[k]
        th1[s1, a1] += lr_actor * d1
        th2[s2, a2] += lr_actor * d2
        s1, s2 = n1, n2
    return th1, th2


@njit(parallel=True, cache=True)
def train_many_ac(seeds, grid, mk, cf, lr_actor, T):
    S, m = seeds.shape[0], grid.shape[0]
    A1 = np.empty((S, m * m, m))
    A2 = np.empty((S, m * m, m))
    for k in prange(S):
        A1[k], A2[k] = train_session_ac(seeds[k], grid, mk, cf, lr_actor, T)
    return A1, A2
