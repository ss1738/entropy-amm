"""Repeated LP fee competition with logit retail demand (Calvano et al. 2020, AER, relabelled for an AMM).

LP i posts fee f_i (the "price"). Marginal cost c is the per-unit cost of providing liquidity
(LVR / adverse selection). Retail flow splits by multinomial logit with an outside option:

    q_i(f) = exp((a_i - f_i)/mu) / (sum_j exp((a_j - f_j)/mu) + exp(a0/mu))
    pi_i(f) = (f_i - c) q_i(f)
    CS(f)   = mu * log(sum_j exp((a_j - f_j)/mu) + exp(a0/mu))       (retail surplus, up to a constant)

Two independent solution paths are provided for each benchmark so tests can cross-check them:
  * "analytical": symmetric first-order condition reduced to a scalar equation (Nash) or a Lambert-W
    closed form (joint monopoly), solved to machine precision.
  * "numerical": the full N-dimensional asymmetric FOC system solved by a generic root finder from an
    asymmetric start, with no symmetry assumption.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np
from scipy.optimize import brentq
from scipy.special import lambertw


@dataclass(frozen=True)
class MarketParams:
    N: int = 2
    a: float = 2.0  # product quality (same for all LPs)
    a0: float = 0.0  # outside option
    c: float = 1.0  # marginal cost per unit of flow
    mu: float = 0.25  # logit horizontal differentiation (routing temperature)
    m: int = 15  # discrete fee tiers
    xi: float = 0.1  # grid extends xi*(pM - pN) beyond [pN, pM]


# ---------------------------------------------------------------- primitives (vectorised over leading axes)

def shares(f: np.ndarray, P: MarketParams) -> np.ndarray:
    """f shape (..., N) -> q shape (..., N). Stable log-sum-exp form."""
    f = np.asarray(f, dtype=np.float64)
    z = (P.a - f) / P.mu
    z0 = np.full(f.shape[:-1] + (1,), P.a0 / P.mu)
    zz = np.concatenate([z, z0], axis=-1)
    zmax = zz.max(axis=-1, keepdims=True)
    e = np.exp(zz - zmax)
    return e[..., :-1] / e.sum(axis=-1, keepdims=True)


def profits(f: np.ndarray, P: MarketParams) -> np.ndarray:
    f = np.asarray(f, dtype=np.float64)
    return (f - P.c) * shares(f, P)


def consumer_surplus(f: np.ndarray, P: MarketParams) -> np.ndarray:
    f = np.asarray(f, dtype=np.float64)
    z = (P.a - f) / P.mu
    z0 = np.full(f.shape[:-1] + (1,), P.a0 / P.mu)
    zz = np.concatenate([z, z0], axis=-1)
    zmax = zz.max(axis=-1)
    return P.mu * (zmax + np.log(np.exp(zz - zmax[..., None]).sum(axis=-1)))


# ---------------------------------------------------------------- analytical path (symmetric)

def _sym_share(p: float, P: MarketParams) -> float:
    return float(shares(np.full(P.N, p), P)[0])


def nash_analytical(P: MarketParams) -> float:
    """Symmetric Bertrand-Nash fee. Own-price FOC: (p - c) = mu / (1 - q_i(p)). Scalar root, Newton-polished."""
    h = lambda p: p - P.c - P.mu / (1.0 - _sym_share(p, P))
    p = brentq(h, P.c + 1e-12, P.c + 50 * P.mu + 10, xtol=1e-15, rtol=4 * np.finfo(float).eps, maxiter=500)
    for _ in range(3):  # Newton polish with analytic derivative
        q = _sym_share(p, P)
        dq = -q * (1 - q) / P.mu + (P.N - 1) * q * q / P.mu  # d q_i / dp along the symmetric ray
        dh = 1.0 - P.mu * dq / (1.0 - q) ** 2
        p -= h(p) / dh
    return p


def monopoly_analytical(P: MarketParams) -> float:
    """Joint-profit-maximising symmetric fee, closed form:
    p - c = mu (1 + W(N exp((a - c - a0)/mu - 1)))."""
    w = lambertw(P.N * np.exp((P.a - P.c - P.a0) / P.mu - 1.0)).real
    return P.c + P.mu * (1.0 + w)


# ---------------------------------------------------------------- numerical path (asymmetric N-dim FOC systems)

def _jac_shares(f: np.ndarray, P: MarketParams) -> np.ndarray:
    """J[j, i] = d q_j / d f_i = q_j (q_i - [i == j]) / mu."""
    q = shares(f, P)
    return (np.outer(q, q) - np.diag(q)) / P.mu


def nash_foc_residual(f, P):
    f = np.asarray(f, dtype=np.float64)
    q, J = shares(f, P), _jac_shares(f, P)
    return q + (f - P.c) * np.diag(J)


def monopoly_foc_residual(f, P):
    f = np.asarray(f, dtype=np.float64)
    q, J = shares(f, P), _jac_shares(f, P)
    return q + J.T @ (f - P.c)


def _newton_system(F, x0, P, tol=1e-15, max_iter=100):
    """Damped Newton on an N-dim residual with a central-difference Jacobian. No symmetry assumed."""
    x = np.asarray(x0, dtype=np.float64).copy()
    for _ in range(max_iter):
        r = F(x, P)
        if np.abs(r).max() < tol:
            break
        h = 1e-6
        J = np.column_stack([(F(x + h * e, P) - F(x - h * e, P)) / (2 * h) for e in np.eye(len(x))])
        step = np.linalg.solve(J, r)
        t = 1.0
        def worse(t):
            rn = F(x - t * step, P)
            return not np.all(np.isfinite(rn)) or np.abs(rn).max() >= np.abs(r).max()

        while t > 1e-6 and worse(t):
            t *= 0.5
        x = x - t * step
    assert np.abs(F(x, P)).max() < 1e-13, f"Newton failed: residual {np.abs(F(x, P)).max():.2e}"
    return x


def _nash_foc_scaled(f, P):
    # FOC divided by q_i > 0: removes the spurious f -> infinity "root" where every share vanishes.
    return nash_foc_residual(f, P) / shares(f, P)


def _monopoly_foc_scaled(f, P):
    return monopoly_foc_residual(f, P) / shares(f, P)


def nash_numerical(P: MarketParams) -> np.ndarray:
    x0 = P.c + P.mu * (1.0 + 0.3 * np.arange(P.N))  # deliberately asymmetric start
    return _newton_system(_nash_foc_scaled, x0, P)


def monopoly_numerical(P: MarketParams) -> np.ndarray:
    x0 = P.c + P.mu * (2.0 + 0.4 * np.arange(P.N))
    return _newton_system(_monopoly_foc_scaled, x0, P)


# ---------------------------------------------------------------- benchmarks and the discrete game

@dataclass
class Benchmarks:
    p_nash: float
    p_mon: float
    pi_nash: float
    pi_mon: float
    cs_nash: float
    cs_mon: float
    grid: np.ndarray = field(repr=False)


def benchmarks(P: MarketParams) -> Benchmarks:
    pN, pM = nash_analytical(P), monopoly_analytical(P)
    fN, fM = np.full(P.N, pN), np.full(P.N, pM)
    grid = np.linspace(pN - P.xi * (pM - pN), pM + P.xi * (pM - pN), P.m)
    return Benchmarks(pN, pM, float(profits(fN, P)[0]), float(profits(fM, P)[0]),
                      float(consumer_surplus(fN, P)), float(consumer_surplus(fM, P)), grid)


def payoff_table(P: MarketParams, grid: np.ndarray):
    """Profit and CS for every joint action on the fee grid. Shapes (m,)*N + (N,) and (m,)*N."""
    idx = np.array(list(product(range(P.m), repeat=P.N)))
    F = grid[idx]
    shape = (P.m,) * P.N
    return profits(F, P).reshape(shape + (P.N,)), consumer_surplus(F, P).reshape(shape)


def collusion_index(pi_bar, B: Benchmarks):
    """Delta = (pi_bar - pi_Nash) / (pi_Mon - pi_Nash). 0 = competitive, 1 = full cartel."""
    return (np.asarray(pi_bar) - B.pi_nash) / (B.pi_mon - B.pi_nash)
