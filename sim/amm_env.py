"""Minimal two-pool constant-product AMM fee competition with LVR and endogenous liquidity (Phase 2.5 Task 3).

Each pool i is a CPMM (x*y = k) for the same pair, with depth L_i (value held per reserve side). A fee setter
for pool i (the strategic "LP", e.g. a v4 hook owner acting for its LPs) posts fee f_i.

Retail: unit mass of traders, each trading notional s. For a CPMM, a trade of notional s against depth L
pays an average execution price s/L worse than mid (first order in s/L). Traders pick a pool or the outside
option by logit:
    u_i = a - f_i - s / L_i,  u_0 = a0,  q_i = softmax(u / mu)
Arbitrage: loss-versus-rebalancing with fees (Milionis, Moallemi, Roughgarden 2022/2023): the LVR rate of a
CPMM is proportional to pool value, and a fee f shrinks the fraction of blocks in which arbitrage trades.
We use the stylised form
    arb_loss_i = lvr * L_i / (1 + f_i / zeta)
LP economics, per period: fee revenue f_i q_i (retail only), minus arb loss, minus the outside option r0 L_i.
    return  r_i = (f_i q_i - arb_loss_i) / L_i
Liquidity supply (entry/exit): passive capital flows toward return:
    L_i* = L0 * exp(kappa (r_i - r0))       r_i < r0  =>  liquidity exits, s/L rises for traders.
Static game payoff = LP excess profit at the liquidity steady state: pi_i = (r_i - r0) L_i.
Net retail welfare = logit surplus mu*log(sum exp(u/mu) + exp(a0/mu)): fee AND slippage both count.

Stylised and uncalibrated: functional forms are first-order CPMM facts; parameter values are not fit to data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar


@dataclass(frozen=True)
class AMMParams:
    a: float = 2.0
    a0: float = 0.0
    mu: float = 0.25
    s: float = 1.0
    lvr: float = 0.02
    zeta: float = 0.5
    r0: float = 0.01
    L0: float = 5.0
    kappa: float = 20.0
    Lmin: float = 0.05
    Lmax: float = 500.0


def shares(f, L, P: AMMParams):
    f, L = np.asarray(f, float), np.asarray(L, float)
    u = (P.a - f - P.s / L) / P.mu
    z = np.concatenate([u, np.full(u.shape[:-1] + (1,), P.a0 / P.mu)], -1)
    zm = z.max(-1, keepdims=True)
    e = np.exp(z - zm)
    return e[..., :-1] / e.sum(-1, keepdims=True)


def returns(f, L, P):
    f, L = np.asarray(f, float), np.asarray(L, float)
    return (f * shares(f, L, P) - P.lvr * L / (1 + f / P.zeta)) / L


def supply(r, P):
    return np.clip(P.L0 * np.exp(P.kappa * (np.asarray(r) - P.r0)), P.Lmin, P.Lmax)


def steady_L(f, P, L_init=None, tol=1e-14, max_iter=100_000):
    """Fixed point L = supply(returns(f, L)). Damped iteration in log L; converges to a stable steady state."""
    f = np.asarray(f, float)
    lL = np.log(np.full(f.shape, P.L0) if L_init is None else np.asarray(L_init, float))
    for _ in range(max_iter):
        new = np.log(supply(returns(f, np.exp(lL), P), P))
        if np.abs(new - lL).max() < tol:
            return np.exp(new)
        lL = 0.7 * lL + 0.3 * new
    raise RuntimeError("steady_L did not converge")


def profit(f, P):
    L = steady_L(f, P)
    return (returns(f, L, P) - P.r0) * L, L


def retail_welfare(f, L, P):
    u = (P.a - np.asarray(f) - P.s / np.asarray(L)) / P.mu
    z = np.append(u, P.a0 / P.mu)
    return P.mu * (z.max() + np.log(np.exp(z - z.max()).sum()))


def _br(fj, P, lo=0.0, hi=2.0):
    r = minimize_scalar(lambda x: -profit(np.array([x, fj]), P)[0][0], bounds=(lo, hi), method="bounded",
                        options=dict(xatol=1e-13))
    return r.x


def nash_br_iteration(P, f0=0.5, tol=1e-7):
    f = np.array([f0, f0 + 0.1])
    for _ in range(500):
        new = np.array([_br(f[1], P), _br(f[0], P)])
        if np.abs(new - f).max() < tol:
            return new
        f = new
    raise RuntimeError("BR iteration did not converge")


def _foc(f, P, h=1e-6):
    g = np.empty(2)
    for i in range(2):
        e = np.zeros(2)
        e[i] = h
        g[i] = (profit(f + e, P)[0][i] - profit(f - e, P)[0][i]) / (2 * h)
    return g


def nash_foc_newton(P, f0=0.6, tol=1e-11):
    """Independent path: Newton on the FOC system with finite-difference derivatives, asymmetric start."""
    f = np.array([f0, f0 - 0.15])
    for _ in range(100):
        g = _foc(f, P)
        if np.abs(g).max() < tol:
            return f
        h = 1e-4
        J = np.column_stack([(_foc(f + h * e, P) - _foc(f - h * e, P)) / (2 * h) for e in np.eye(2)])
        f = f - np.linalg.solve(J, g)
    return f


def monopoly_symmetric(P, lo=0.0, hi=3.0):
    r = minimize_scalar(lambda x: -profit(np.array([x, x]), P)[0].sum(), bounds=(lo, hi), method="bounded",
                        options=dict(xatol=1e-13))
    return r.x


def monopoly_joint_check(P, pM, n=41, width=0.2):
    """Grid check that no asymmetric pair near pM beats the symmetric optimum."""
    base = profit(np.array([pM, pM]), P)[0].sum()
    xs = np.linspace(pM - width, pM + width, n)
    best = max(profit(np.array([x, y]), P)[0].sum() for x in xs for y in xs)
    return base, best
