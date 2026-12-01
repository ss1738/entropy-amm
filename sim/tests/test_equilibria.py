"""GATE 1: analytical and numerical equilibria agree to < 1e-9."""
import numpy as np
import pytest

from sim.market_env import (MarketParams, benchmarks, collusion_index, consumer_surplus, monopoly_analytical,
                            monopoly_foc_residual, monopoly_numerical, nash_analytical, nash_foc_residual,
                            nash_numerical, payoff_table, profits)

TOL = 1e-9
CASES = [MarketParams(N=2), MarketParams(N=3), MarketParams(N=2, mu=0.5), MarketParams(N=3, mu=0.1, c=0.5)]


@pytest.mark.parametrize("P", CASES, ids=lambda P: f"N{P.N}-mu{P.mu}-c{P.c}")
def test_nash_analytical_matches_numerical(P):
    pA, pNum = nash_analytical(P), nash_numerical(P)
    err = np.abs(pNum - pA).max()
    print(f"\nNash N={P.N} mu={P.mu}: analytical {pA:.15f} numerical {pNum} max err {err:.2e}")
    assert err < TOL
    assert np.abs(nash_foc_residual(np.full(P.N, pA), P)).max() < 1e-13


@pytest.mark.parametrize("P", CASES, ids=lambda P: f"N{P.N}-mu{P.mu}-c{P.c}")
def test_monopoly_analytical_matches_numerical(P):
    pA, pNum = monopoly_analytical(P), monopoly_numerical(P)
    err = np.abs(pNum - pA).max()
    print(f"\nMonopoly N={P.N} mu={P.mu}: Lambert-W {pA:.15f} numerical {pNum} max err {err:.2e}")
    assert err < TOL
    assert np.abs(monopoly_foc_residual(np.full(P.N, pA), P)).max() < 1e-13


@pytest.mark.parametrize("P", CASES, ids=lambda P: f"N{P.N}-mu{P.mu}-c{P.c}")
def test_nash_is_best_response(P):
    """No unilateral deviation on a dense grid beats the Nash profit (second-order / global check)."""
    pN = nash_analytical(P)
    base = profits(np.full(P.N, pN), P)[0]
    dev = np.linspace(P.c, P.c + 20 * P.mu + 2, 200_001)
    F = np.tile(np.full(P.N, pN), (dev.size, 1))
    F[:, 0] = dev
    assert profits(F, P)[:, 0].max() <= base + 1e-12


@pytest.mark.parametrize("P", CASES, ids=lambda P: f"N{P.N}-mu{P.mu}-c{P.c}")
def test_monopoly_maximises_joint_profit(P):
    pM = monopoly_analytical(P)
    base = profits(np.full(P.N, pM), P).sum()
    rng = np.random.default_rng(0)
    F = pM + rng.uniform(-1, 1, size=(200_000, P.N))
    assert profits(F, P).sum(axis=1).max() <= base + 1e-12


def test_calvano_2020_published_values():
    """Calvano, Calzolari, Denicolo, Pastorello (2020, AER) baseline: N=2, a=2, a0=0, c=1, mu=0.25.
    Published to 4 dp (cited from the paper, not re-derived): pN 1.4729, pM 1.9249."""
    B = benchmarks(MarketParams())
    print(f"\npN={B.p_nash:.6f} pM={B.p_mon:.6f} piN={B.pi_nash:.6f} piM={B.pi_mon:.6f}")
    assert abs(B.p_nash - 1.4729) < 1e-4
    assert abs(B.p_mon - 1.9249) < 1e-4


def test_benchmark_ordering_and_index():
    for P in CASES:
        B = benchmarks(P)
        assert B.p_nash < B.p_mon and B.pi_nash < B.pi_mon and B.cs_nash > B.cs_mon
        assert abs(collusion_index(B.pi_nash, B)) < 1e-15 and abs(collusion_index(B.pi_mon, B) - 1) < 1e-15
        assert B.grid.size == P.m and B.grid[0] < B.p_nash and B.grid[-1] > B.p_mon


def test_payoff_table_matches_direct():
    P = MarketParams(N=3)
    B = benchmarks(P)
    pi, cs = payoff_table(P, B.grid)
    i, j, k = 3, 11, 7
    f = B.grid[[i, j, k]]
    assert np.allclose(pi[i, j, k], profits(f, P), atol=1e-15)
    assert abs(cs[i, j, k] - consumer_surplus(f, P)) < 1e-14
