"""Exact grid benchmarks of the Design A/C stage game under fee jitter sigma (expected payoffs).

E[pi_i(clip(f + eta))] by 64x64 Gauss-Hermite quadrature over (eta_1, eta_2). Pure Nash on the grid by
exhaustive best-response check; symmetric joint monopoly on the grid. Used to separate "posted fees are
high because agents collude" from "posted fees are high because jitter made demand less fee-elastic".
Run: .venv/bin/python -m sim.perturbed_benchmarks
"""
import numpy as np

from sim.market_env import MarketParams, benchmarks, profits

P = MarketParams()
B = benchmarks(P)


def expected_tables(sigma, fmin=1.0, fmax=3.0, n=64):
    g = B.grid
    m = g.size
    if sigma == 0:
        F = np.stack(np.meshgrid(g, g, indexing="ij"), -1)
        return profits(F, P)
    x, w = np.polynomial.hermite_e.hermegauss(n)
    w = w / w.sum()
    out = np.zeros((m, m, 2))
    for e1, w1 in zip(x, w):
        for e2, w2 in zip(x, w):
            f1 = np.clip(g + sigma * e1, fmin, fmax)
            f2 = np.clip(g + sigma * e2, fmin, fmax)
            F = np.stack(np.meshgrid(f1, f2, indexing="ij"), -1)
            out += w1 * w2 * profits(F, P)
    return out


def grid_benchmarks(sigma):
    T = expected_tables(sigma)
    m = B.grid.size
    nash = [(i, j) for i in range(m) for j in range(m)
            if T[i, j, 0] >= T[:, j, 0].max() - 1e-15 and T[i, j, 1] >= T[i, :, 1].max() - 1e-15]
    sym = [T[i, i].sum() for i in range(m)]
    kM = int(np.argmax(sym))
    return dict(sigma=sigma, nash=[(B.grid[i], B.grid[j]) for i, j in nash],
                pi_nash=[T[i, j].mean() for i, j in nash], p_mon=B.grid[kM], pi_mon=T[kM, kM].mean())


if __name__ == "__main__":
    for s in (0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8):
        r = grid_benchmarks(s)
        ns = ", ".join(f"({a:.3f},{b:.3f}) pi={p:.4f}" for (a, b), p in zip(r["nash"], r["pi_nash"]))
        print(f"sigma={s:<5} grid Nash: {ns}   sym monopoly fee {r['p_mon']:.3f} pi={r['pi_mon']:.4f}")
