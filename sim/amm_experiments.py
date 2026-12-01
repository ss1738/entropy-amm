"""Phase 2.5 Task 3: does Design C survive in the CPMM + LVR + LP entry/exit environment?
Run: .venv/bin/python -m sim.amm_experiments
Pre-declared: 20 seeds; cells clean (public, d0, sigma 0), Design C (hidden, B4 / d1) at sigma 0.05 (absolute)
and 0.13 (same jitter in fee tiers as sigma 0.05 in the Calvano grid); gamma_block 0.95 (Calvano learners)
and 0.999 (slow learners, beta 4e-7, 3e7 periods). Liquidity adjustment eta = 0.05 per period.
"""
from dataclasses import asdict, replace

import numpy as np

from sim import metrics
from sim.agents import Config
from sim.amm_agents import run_many
from sim.amm_env import AMMParams, monopoly_symmetric, nash_foc_newton, profit, retail_welfare
from sim.experiments import RESULTS, write_csv

P = AMMParams()
ETA = 0.05
AM = np.array([P.a, P.a0, P.mu, P.s, P.lvr, P.zeta, P.r0, P.L0, P.kappa, P.Lmin, P.Lmax, ETA])
F_N = float(nash_foc_newton(P)[0])
F_M = float(monopoly_symmetric(P))
GRID = np.linspace(F_N - 0.1 * (F_M - F_N), F_M + 0.1 * (F_M - F_N), 15)
SEEDS = np.arange(20)


def bench():
    out = {}
    for name, f in (("nash", F_N), ("mon", F_M)):
        pi, L = profit(np.array([f, f]), P)
        out[name] = dict(fee=f, pi=float(pi[0]), L=float(L[0]), CS=float(retail_welfare([f, f], L, P)), slip=float(P.s / L[0]))
    return out


def cells():
    out = []
    for g in (0.95, 0.999):
        slow = dict(beta=4e-7, T_max=30_000_000) if g == 0.999 else {}
        base = Config(delta=g, fmin=0.0, fmax=3.0, **slow)
        out.append((f"g{g}_clean", base))
        out.append((f"g{g}_hid_B4_s0", replace(base, hidden=1, delay=1, batch=4)))
        for s in (0.05, 0.13):
            out.append((f"g{g}_hid_d1_s{s}", replace(base, sigma=s, hidden=1, delay=1)))
            out.append((f"g{g}_hid_B4_s{s}", replace(base, sigma=s, hidden=1, delay=1, batch=4)))
    return out


def main():
    b = bench()
    print(f"AMM benchmarks: Nash {b['nash']}  Monopoly {b['mon']}  grid step {GRID[1] - GRID[0]:.4f}", flush=True)
    rows, summ = [], []
    base_cs = {}
    for name, cfg in cells():
        res, T, conv = run_many(SEEDS, GRID, AM, cfg.vec(), 50_000)
        fee = (res[:, 4] + res[:, 5]) / 2
        phi = (fee - F_N) / (F_M - F_N)
        cs, L, slip, pi = res[:, 2], (res[:, 6] + res[:, 7]) / 2, res[:, 8], (res[:, 0] + res[:, 1]) / 2
        for k in range(len(SEEDS)):
            rows.append(dict(config=name, seed=int(SEEDS[k]), phi=phi[k], CS=cs[k], L=L[k], slip=slip[k], lp_excess=pi[k],
                             fee=fee[k], converged=bool(conv[k]), T=int(T[k])))
        g = name.split("_")[0]
        if name.endswith("clean"):
            base_cs[g] = cs
        p = metrics.greater_test(cs, base_cs[g]) if not name.endswith("clean") else float("nan")
        r = dict(config=name, **{f"phi_{k}": v for k, v in metrics.summarise(phi).items()},
                 **{f"CS_{k}": v for k, v in metrics.summarise(cs).items()}, L=L.mean(), slip=slip.mean(),
                 lp_excess=pi.mean(), p_CS_gt_clean=p, conv=conv.mean())
        summ.append(r)
        print(f"{name:20s} Phi {r['phi_mean']:.3f} [{r['phi_ci_lo']:.3f},{r['phi_ci_hi']:.3f}]  net retail CS {r['CS_mean']:.4f} "
              f"[{r['CS_ci_lo']:.4f},{r['CS_ci_hi']:.4f}] p>clean {p:.1e}  L {L.mean():.2f} slip {slip.mean():.4f} "
              f"LP excess {pi.mean():.4f} conv {conv.mean():.2f}", flush=True)
    write_csv(RESULTS / "amm_raw.csv", rows)
    write_csv(RESULTS / "amm_summary.csv", summ)


if __name__ == "__main__":
    main()
