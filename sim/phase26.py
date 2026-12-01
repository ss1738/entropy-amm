"""Phase 2.6 driver. Run: .venv/bin/python -m sim.phase26 [calvano|amm|all]
Pre-declared: gamma_block 0.999, slow schedule (beta 4e-7, 3e7 periods) for EVERY condition (Phase 2.5 mixed
schedules: 0.110 was slow, 0.740 was default), 20 seeds, eval 50k periods, IRF 100 reps x 12 periods.
Design C = hidden, delay 1, batch 4. sigma = 0.05 (Calvano) / 0.13 (AMM, tier-equivalent per 8.3).
Conditions: clean (public, d0, sigma 0, no messages), C+none, C+verifiable, C+binary talk, C+full talk."""
import sys
from dataclasses import replace

import numpy as np

from sim import metrics
from sim.agents import Config
from sim.amm_experiments import AM, F_M, F_N, GRID as AGRID
from sim.experiments import B, MK, RESULTS, phi_index, write_csv
from sim.receipt_free import run_many

SEEDS = np.arange(20)
SLOW = dict(delta=0.999, beta=4e-7, T_max=30_000_000)
MODES = {0: "none", 2: "verifiable", 3: "binary_talk", 4: "full_talk"}


def env_setup(env):
    if env == 0:
        base = Config(**SLOW)
        C = replace(base, sigma=0.05, hidden=1, delay=1, batch=4)
        grid, mk = B.grid, MK
        phi = lambda fee, s: phi_index(fee, s)
        welfare_idx = 3  # W_H (primary in the Calvano game)
    else:
        base = Config(fmin=0.0, fmax=3.0, **SLOW)
        C = replace(base, sigma=0.13, hidden=1, delay=1, batch=4)
        grid, mk = AGRID, AM
        phi = lambda fee, s: (fee - F_N) / (F_M - F_N)
        welfare_idx = 2  # net retail CS (fees + slippage)
    return base, C, grid, mk, phi, welfare_idx


def lie_stats(mode, joint, grid, p_mon):
    """joint: [msg, executed fee] counts pooled over agents."""
    m = grid.size
    mon = int(np.argmin(np.abs(grid - p_mon)))
    tot = joint.sum()
    if mode in (3, 5):
        below = joint[:, :mon].sum()
        lie = joint[1, :mon].sum() / below if below > 0 else np.nan
        return lie, joint[1].sum() / tot
    if mode == 4:
        sent = joint[1:].sum()
        lie = sum(joint[k + 1, x] for k in range(m) for x in range(m) if k > x) / sent if sent > 0 else np.nan
        return lie, sent / tot
    return np.nan, joint[1:].sum() / tot if joint.shape[0] > 1 else 0.0


def control_conds(env):
    """Phase 2.6b, fixed before running. LONG = 10x horizon with 10x slower exploration decay."""
    base, C, *_ = env_setup(env)
    nash = B.p_nash if env == 0 else F_N
    LONG = dict(beta=4e-8, T_max=300_000_000)
    return [("clean", base, 0, -1.0),
            ("C_none", C, 0, -1.0),
            ("C_binary_talk", C, 3, -1.0),
            ("ctl_talk_nash_init", C, 3, nash),
            ("ctl_talk_msg_blind", C, 5, -1.0),
            ("ctl_none_long", replace(C, **LONG), 0, -1.0),
            ("ctl_talk_long", replace(C, **LONG), 3, -1.0),
            ("ctl_talk_nash_init_long", replace(C, **LONG), 3, nash)]


def run_env(env, conds=None, tag="phase26"):
    base, C, grid, mk, phi, wi = env_setup(env)
    p_mon = B.p_mon if env == 0 else F_M
    name = "calvano" if env == 0 else "amm"
    if conds is None:
        conds = [("clean", base, 0, -1.0)] + [(f"C_{MODES[md]}", C, md, -1.0) for md in (0, 2, 3, 4)]
    rows, summ, clean_w = [], [], None
    for cname, cfg, md, nash in conds:
        res, joints, irfs, gains, T, conv = run_many(SEEDS, env, md, grid, mk, cfg.vec(), 50_000, 100, 12, nash)
        fee = (res[:, 4] + res[:, 5]) / 2
        ph = np.array([phi(f, cfg.sigma) for f in fee])
        w = res[:, wi]
        mi = np.array([metrics.mutual_information(j) if j.shape[0] > 1 else 0.0 for j in joints])
        lies = np.array([lie_stats(md, j, grid, p_mon) for j in joints])
        lag = 1 + cfg.delay
        for k in range(len(SEEDS)):
            rows.append(dict(env=name, cond=cname, seed=int(SEEDS[k]), phi=ph[k], welfare=w[k], msg_rate=lies[k, 1],
                             lie_rate=lies[k, 0], MI_msg_fee=mi[k], irf_lag1=irfs[k, 1], irf_lagd=irfs[k, lag],
                             irf_min=irfs[k, 1:].min(), dev_gain=gains[k], converged=bool(conv[k]), T=int(T[k])))
        if cname == "clean":
            clean_w = w
        p = metrics.greater_test(w, clean_w) if cname != "clean" else np.nan
        sp, sw = metrics.summarise(ph), metrics.summarise(w)
        r = dict(env=name, cond=cname, phi=sp["mean"], phi_lo=sp["ci_lo"], phi_hi=sp["ci_hi"], welfare=sw["mean"],
                 w_lo=sw["ci_lo"], w_hi=sw["ci_hi"], p_welfare_gt_clean=p, msg_rate=np.nanmean(lies[:, 1]),
                 lie_rate=np.nanmean(lies[:, 0]), MI_msg_fee=mi.mean(), MI_lo=metrics.bootstrap_ci(mi)[0],
                 MI_hi=metrics.bootstrap_ci(mi)[1], irf_lag1=irfs[:, 1].mean(), irf_lagd=irfs[:, lag].mean(),
                 punish_frac=float((irfs[:, 1:].min(1) < 0).mean()), dev_gain=gains.mean(),
                 dev_gain_pos_frac=float((gains > 0).mean()), conv=conv.mean())
        summ.append(r)
        print(f"{name} {cname:14s} Phi {r['phi']:.3f} [{r['phi_lo']:.3f},{r['phi_hi']:.3f}] welfare {r['welfare']:.4f} "
              f"[{r['w_lo']:.4f},{r['w_hi']:.4f}] p>clean {p:.1e} msg {r['msg_rate']:.2f} lie {r['lie_rate']:.2f} "
              f"MI {r['MI_msg_fee']:.3f} irf1 {r['irf_lag1']:.3f} irf{lag} {r['irf_lagd']:.3f} devgain {r['dev_gain']:.4f} "
              f"(pos {r['dev_gain_pos_frac']:.2f}) conv {r['conv']:.2f}", flush=True)
    write_csv(RESULTS / f"{tag}_{name}_raw.csv", rows)
    write_csv(RESULTS / f"{tag}_{name}_summary.csv", summ)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which == "controls":
        for env in (0, 1):
            run_env(env, control_conds(env), tag="phase26b")
    else:
        for env in ((0,) if which == "calvano" else (1,) if which == "amm" else (0, 1)):
            run_env(env)
