"""Pre-registered sweep (MATH_SPEC section 6). Run: .venv/bin/python -m sim.experiments [phase]

phase = sweep (default) | adversarial
Writes results/<phase>_raw.csv (one row per seed x config), results/<phase>_summary.csv,
results/<phase>_configs.json, and plots.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from sim import metrics
from sim.agents import Config, evaluate, irf, train_many, train_many_ac
from sim.market_env import MarketParams, benchmarks, collusion_index

RESULTS = Path(__file__).resolve().parents[1] / "results"
SEEDS = np.arange(20)
P = MarketParams()
B = benchmarks(P)
MK = np.array([P.a, P.a0, P.c, P.mu])
EVAL_T, MI_T, IRF_REPS, IRF_H = 50_000, 200_000, 200, 15


def _w_h_nash():
    from sim.market_env import shares
    f = np.full(2, B.p_nash)
    return float((shares(f, P) * (P.a - f)).sum())


W_H_NASH = _w_h_nash()


def check_reference():
    return W_H_NASH


def sweep_configs():
    base = Config()
    out = [("baseline", base)]
    for s in (0.02, 0.05, 0.1, 0.2, 0.4):
        out.append((f"A_public_s{s}", replace(base, sigma=s, hidden=0)))
        out.append((f"A_hidden_s{s}", replace(base, sigma=s, hidden=1)))
    for t in (0.05, 0.1, 0.15, 0.5, 1.0):
        out.append((f"B_tau{t}", replace(base, tau=t)))
    for K in (10, 100):
        out.append((f"B_K{K}", replace(base, K=K)))
    for b in (1, 4):
        for s in (0.0, 0.05, 0.1, 0.2, 0.4):
            out.append((f"C_B{b}_s{s}", replace(base, sigma=s, hidden=1, delay=1, batch=b)))
    return out


def _posted_profit(f1, f2):
    """Noise-free profit at the mean posted quotes: did the agents still QUOTE collusively?"""
    from sim.market_env import profits
    return float(profits(np.array([f1, f2]), P).mean())


AC_LR, AC_T = 0.5, 3_000_000  # actor step size and horizon, fixed before running


_PHI_CACHE = {}


def phi_index(posted_fee, sigma):
    """Own-game posted-fee index (MATH_SPEC 7.1): vs lowest grid Nash and grid monopoly of the jittered game."""
    from sim.perturbed_benchmarks import grid_benchmarks
    if sigma not in _PHI_CACHE:
        b = grid_benchmarks(sigma)
        _PHI_CACHE[sigma] = (min(a for a, _ in b["nash"]), b["p_mon"])
    pN, pM = _PHI_CACHE[sigma]
    return (posted_fee - pN) / (pM - pN)


def run_config(name, cfg: Config, learner="q"):
    cf = cfg.vec()
    if learner == "ac":
        Q1s, Q2s = train_many_ac(SEEDS, B.grid, MK, cf, AC_LR, AC_T)
        T, conv = np.full(len(SEEDS), AC_T), np.zeros(len(SEEDS), dtype=bool)
    else:
        Q1s, Q2s, T, conv = train_many(SEEDS, B.grid, MK, cf)
    rows = []
    for k, seed in enumerate(SEEDS):
        avg, _ = evaluate(Q1s[k], Q2s[k], 1000 + seed, B.grid, MK, cf, 1000, EVAL_T, 0.0)
        _, counts = evaluate(Q1s[k], Q2s[k], 2000 + seed, B.grid, MK, cf, 1000, MI_T, 0.1)
        d2, d1, gain = irf(Q1s[k], Q2s[k], int(seed), B.grid, MK, cf, 1000, IRF_H, IRF_REPS)
        pibar = (avg[0] + avg[1]) / 2
        rows.append(dict(config=name, seed=int(seed), T=int(T[k]), converged=bool(conv[k]),
                         delta=float(collusion_index(pibar, B)), pi_bar=float(pibar), W_H=float(avg[2]),
                         CS=float(avg[3]), posted_fee=float((avg[4] + avg[5]) / 2),
                         delta_posted=float(collusion_index(_posted_profit(avg[4], avg[5]), B)), MI_bits=metrics.probe_mi(counts), TE_bits=metrics.transfer_entropy(counts),
                         irf_t1=float(d2[1 + cfg.delay]), irf_min=float(d2[1:].min()), dev_gain=float(gain),
                         n_probe=int(counts.sum()),
                         phi=float(phi_index((avg[4] + avg[5]) / 2, cfg.sigma)) if cfg.tau == 0 else float("nan")))
    return rows


def summarise(raw, baseline_name="baseline"):
    by = {}
    for r in raw:
        by.setdefault(r["config"], []).append(r)
    base_w = np.array([r["W_H"] for r in by[baseline_name]])
    base_cs = np.array([r["CS"] for r in by[baseline_name]])
    out = []
    for name, rs in by.items():
        row = dict(config=name, conv_frac=np.mean([r["converged"] for r in rs]))
        for key in ("phi", "delta", "delta_posted", "posted_fee", "W_H", "CS", "MI_bits", "TE_bits", "irf_t1", "irf_min", "dev_gain"):
            s = metrics.summarise([r[key] for r in rs])
            row.update({f"{key}_{k}": v for k, v in s.items() if k != "n"})
        w = np.array([r["W_H"] for r in rs])
        cs = np.array([r["CS"] for r in rs])
        row["p_WH_gt_base_welch"] = metrics.greater_test(w, base_w) if name != baseline_name else float("nan")
        row["p_WH_gt_base_mw"] = metrics.greater_test_mw(w, base_w) if name != baseline_name else float("nan")
        row["p_CS_gt_base_welch"] = metrics.greater_test(cs, base_cs) if name != baseline_name else float("nan")
        row["punish_frac"] = float(np.mean([r["irf_t1"] < 0 for r in rs]))
        row["human_cost_ratio"] = (W_H_NASH - w.mean()) / (W_H_NASH - base_w.mean())
        row["gate2B"] = bool(row["delta_mean"] <= 0.20 and row["p_WH_gt_base_welch"] < 0.01
                             and w.mean() > base_w.mean())
        out.append(row)
    return out


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)


def plot(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    fams = {"baseline": "k", "A_public": "tab:blue", "A_hidden": "tab:orange", "B_": "tab:green", "C_": "tab:red"}
    for ax, key, label in ((axes[0], "delta", "Delta on realised profit"),
                           (axes[1], "delta_posted", "Delta on posted fees (collusion measure)")):
        for r in summary:
            col = next((c for f, c in fams.items() if r["config"].startswith(f)), "tab:gray")
            ax.errorbar(r[f"{key}_mean"], r["W_H_mean"],
                        xerr=[[r[f"{key}_mean"] - r[f"{key}_ci_lo"]], [r[f"{key}_ci_hi"] - r[f"{key}_mean"]]],
                        yerr=[[r["W_H_mean"] - r["W_H_ci_lo"]], [r["W_H_ci_hi"] - r["W_H_mean"]]],
                        fmt="o", color=col, ms=4)
            ax.annotate(r["config"], (r[f"{key}_mean"], r["W_H_mean"]), fontsize=6)
        ax.axvline(0.2, ls="--", c="grey")
        ax.axhline(W_H_NASH, ls=":", c="grey")
        ax.set_xlabel(label)
    axes[0].set_ylabel("Human welfare W_H (dotted: competitive Nash)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def adversarial_configs():
    """Gate 2C. Targets fixed after the sweep: C_B1_s0.05 (winner: lowest sigma with posted-fee
    Delta <= 0.2 and human cost <= 5%), its sigma ladder, A_hidden_s0.1 (pure-entropy comparator),
    and the sigma=0 baseline (an adversary must collude there for its result to mean anything)."""
    base = Config()
    targets = [("base", base), ("Ahid0.1", replace(base, sigma=0.1, hidden=1))]
    for s in (0.05, 0.1, 0.2, 0.4, 0.8):
        targets.append((f"C1s{s}", replace(base, sigma=s, hidden=1, delay=1)))
    out = []
    for tn, t in targets:
        slow = replace(t, beta=4e-7, T_max=30_000_000)
        out += [(f"{tn}|q", t, "q"), (f"{tn}|slow", slow, "q"),
                (f"{tn}|slow_a0.05", replace(slow, alpha=0.05), "q"),
                (f"{tn}|filterW4", replace(slow, window=4), "q"),
                (f"{tn}|filterW16", replace(slow, window=16), "q"),
                (f"{tn}|ac", t, "ac")]
    return out


def ablation_configs():
    """Phase 2.5 Task 1: visibility x timing x noise x per-block discount (36 cells, 20 seeds each).
    timing: d0 = immediate; d1 = one-period reveal delay; B4 = 4-block batches, reveal one batch late,
    per-decision discount gamma_block**4."""
    out = []
    for g in (0.95, 0.99, 0.999):
        for vis, hid in (("pub", 0), ("hid", 1)):
            for tname, dly, bat in (("d0", 0, 1), ("d1", 1, 1), ("B4", 1, 4)):
                for s in (0.0, 0.05):
                    out.append((f"g{g}_{vis}_{tname}_s{s}",
                                Config(sigma=s, hidden=hid, delay=dly, batch=bat, delta=g), "q"))
    return out


def main(phase="sweep", configs=None):
    RESULTS.mkdir(exist_ok=True)
    check_reference()
    if configs is None:
        configs = {"adversarial": adversarial_configs, "ablation": ablation_configs,
                   "ablation_slow": ablation_slow_configs}.get(
            phase, lambda: [(n, c, "q") for n, c in sweep_configs()])()
    baseline_name = configs[0][0]
    json.dump({n: asdict(c) | {"learner": l} for n, c, l in configs} | {"_seeds": SEEDS.tolist(), "_market": asdict(P),
               "_eval": dict(AC_LR=AC_LR, AC_T=AC_T, EVAL_T=EVAL_T, MI_T=MI_T, IRF_REPS=IRF_REPS, IRF_H=IRF_H)},
              open(RESULTS / f"{phase}_configs.json", "w"), indent=1)
    raw = []
    for name, cfg, learner in configs:
        t = time.time()
        rows = run_config(name, cfg, learner)
        raw += rows
        d = np.array([r["delta"] for r in rows])
        print(f"{name:18s} Delta {d.mean():.3f}  W_H {np.mean([r['W_H'] for r in rows]):.4f}  "
              f"Dpost {np.mean([r['delta_posted'] for r in rows]):.3f}  MI {np.mean([r['MI_bits'] for r in rows]):.3f}  conv {np.mean([r['converged'] for r in rows]):.2f}  "
              f"{time.time() - t:.1f}s", flush=True)
    write_csv(RESULTS / f"{phase}_raw.csv", raw)
    summary = summarise(raw, baseline_name)
    write_csv(RESULTS / f"{phase}_summary.csv", summary)
    plot(summary, RESULTS / f"{phase}_pareto.png")
    return summary




def ablation_slow_configs():
    """Robustness for Task 1: gamma_block = 0.999 cells re-run with 10x slower exploration decay and 10x horizon,
    so 'collusion returns' cannot be an artefact of unconverged learners."""
    out = []
    for vis, hid in (("pub", 0), ("hid", 1)):
        for tname, dly, bat in (("d0", 0, 1), ("d1", 1, 1), ("B4", 1, 4)):
            for s in (0.0, 0.05):
                if vis == "pub" and s == 0.0 and tname != "d0":
                    continue  # identical to the hidden sigma=0 cell by construction
                out.append((f"slow_g0.999_{vis}_{tname}_s{s}",
                            Config(sigma=s, hidden=hid, delay=dly, batch=bat, delta=0.999, beta=4e-7,
                                   T_max=30_000_000), "q"))
    return out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sweep")
