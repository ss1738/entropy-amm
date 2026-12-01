"""AMM benchmarks: two independent Nash solvers agree; monopoly beats asymmetric neighbours; LP exit is real.
Tolerance 1e-7 (not 1e-9): the best-response path uses bounded scalar optimisation, whose argmax precision is
~sqrt(machine eps) ~ 1e-8. The Newton path reaches FOC residual ~1e-11."""
import numpy as np

from sim import amm_env as A

P = A.AMMParams()


def test_nash_two_methods_agree():
    f_br, f_nt = A.nash_br_iteration(P), A.nash_foc_newton(P)
    print(f"\nNash BR {f_br} Newton {f_nt} diff {np.abs(f_br - f_nt).max():.2e} FOC {np.abs(A._foc(f_nt, P)).max():.1e}")
    assert np.abs(f_br - f_nt).max() < 1e-7
    assert np.abs(A._foc(f_nt, P)).max() < 1e-9


def test_monopoly_beats_asymmetric():
    pM = A.monopoly_symmetric(P)
    base, best = A.monopoly_joint_check(P, pM)
    assert best <= base + 1e-12


def test_liquidity_exits_when_return_below_r0():
    f = np.array([0.05, 0.05])  # fees too low to cover LVR
    L = A.steady_L(f, P)
    assert (A.returns(f, L, P) < P.r0).all() and (L < P.L0).all()


def test_steady_state_is_fixed_point():
    f = np.array([0.7, 1.1])
    L = A.steady_L(f, P)
    assert np.abs(A.supply(A.returns(f, L, P), P) - L).max() < 1e-10
