"""Phase 2.5 Task 2: tune a strong noise-filtering adversary on the CLEAN market, then attack Design C.

Protocol (fixed before running):
  1. Tuning: belief-state Q-learners (EMA-weighted filter over the last W revealed rival fees) on the clean
     market (sigma = 0, d = 0, public, gamma_block = 0.95), tuning seeds 100..119 (disjoint from evaluation).
     Grid: W in {2, 4, 8} x ema in {0.3, 0.5, 0.7} x alpha in {0.15, 0.05} x beta in {4e-6, 1e-6}.
     Pick the max mean Phi. Required: Phi >= 0.75 on the tuning seeds.
  2. Re-measure the chosen adversary on evaluation seeds 0..19 in the clean market.
  3. Attack Design C cells (hidden, d1 / B4, sigma 0.05) at gamma_block 0.95 and 0.999 with the SAME adversary.
  4. Disclosure attack (sim/disclosure.py) on the same Design C cells, baseline Calvano learners:
     mode 0 none, mode 1 forced mutual, mode 2 learned bit.
Run: .venv/bin/python -m sim.strong_adversary
"""
import csv
import itertools
import json
from dataclasses import asdict, replace

import numpy as np

from sim import disclosure, metrics
from sim.agents import Config
from sim.experiments import B, MK, RESULTS, W_H_NASH, phi_index, run_config, write_csv

TUNE_SEEDS = np.arange(100, 120)


def tune():
    grid = list(itertools.product((2, 4, 8), (0.3, 0.5, 0.7), (0.15, 0.05), (4e-6, 1e-6)))
    rows = []
    import sim.experiments as E
    saved = E.SEEDS
    E.SEEDS = TUNE_SEEDS
    try:
        for W, lam, a, b in grid:
            cfg = Config(window=W, ema=lam, alpha=a, beta=b, T_max=3_000_000 if b == 4e-6 else 12_000_000)
            rs = run_config(f"W{W}_ema{lam}_a{a}_b{b}", cfg)
            phi = np.array([r["phi"] for r in rs])
            rows.append(dict(W=W, ema=lam, alpha=a, beta=b, phi_mean=phi.mean(), phi_lo=metrics.bootstrap_ci(phi)[0],
                             punish=np.mean([r["irf_t1"] < 0 for r in rs]), conv=np.mean([r["converged"] for r in rs])))
            print(f"tune W={W} ema={lam} alpha={a} beta={b}: Phi {phi.mean():.3f} punish {rows[-1]['punish']:.2f}", flush=True)
    finally:
        E.SEEDS = saved
    write_csv(RESULTS / "strong_tuning.csv", rows)
    best = max(rows, key=lambda r: r["phi_mean"])
    return best


def disclosure_runs(targets):
    out = []
    seeds = np.arange(20)
    for (name, cfg), mode in itertools.product(targets, (0, 1, 2)):
        res, T, conv = disclosure.run_many(seeds, B.grid, MK, cfg.vec(), mode, 50_000)
        phi = np.array([phi_index((r[4] + r[5]) / 2, cfg.sigma) for r in res])
        wh = res[:, 2]
        d = res[:, 6:8].mean(1)
        s = metrics.summarise(phi)
        out.append(dict(target=name, mode=mode, phi_mean=s["mean"], phi_ci_lo=s["ci_lo"], phi_ci_hi=s["ci_hi"],
                        W_H_mean=wh.mean(), disclose_rate=d.mean(), profit=(res[:, 0] + res[:, 1]).mean() / 2,
                        conv=conv.mean()))
        print(f"disclosure {name} mode {mode}: Phi {s['mean']:.3f} [{s['ci_lo']:.3f},{s['ci_hi']:.3f}] "
              f"W_H {wh.mean():.3f} disclose {d.mean():.2f} profit {out[-1]['profit']:.4f} conv {conv.mean():.2f}", flush=True)
    write_csv(RESULTS / "disclosure.csv", out)


def main():
    best = tune()
    print("BEST", best)
    print("REQUIREMENT Phi >= 0.75 on tuning seeds:", "MET" if best["phi_mean"] >= 0.75 else "NOT MET", flush=True)
    adv = dict(window=best["W"], ema=best["ema"], alpha=best["alpha"], beta=best["beta"],
               T_max=3_000_000 if best["beta"] == 4e-6 else 12_000_000)
    targets = [("clean_g0.95", Config(delta=0.95))]
    for g in (0.95, 0.999):
        targets += [(f"C_hid_d1_s0.05_g{g}", Config(sigma=0.05, hidden=1, delay=1, delta=g)),
                    (f"C_hid_B4_s0.05_g{g}", Config(sigma=0.05, hidden=1, delay=1, batch=4, delta=g))]
    raw = []
    for name, t in targets:
        for lname, cfg in (("calvano", t), ("strong", replace(t, **adv))):
            rs = run_config(f"{name}|{lname}", cfg)
            raw += rs
            phi = np.array([r["phi"] for r in rs])
            s = metrics.summarise(phi)
            print(f"{name}|{lname}: Phi {s['mean']:.3f} [{s['ci_lo']:.3f},{s['ci_hi']:.3f}] "
                  f"W_H {np.mean([r['W_H'] for r in rs]):.3f} punish {np.mean([r['irf_t1'] < 0 for r in rs]):.2f} "
                  f"devgain {np.mean([r['dev_gain'] for r in rs]):.3f} conv {np.mean([r['converged'] for r in rs]):.2f}", flush=True)
    write_csv(RESULTS / "strong_attack_raw.csv", raw)
    json.dump(dict(best=best, adversary=adv), open(RESULTS / "strong_adversary.json", "w"), indent=1, default=float)
    disclosure_runs(targets)


if __name__ == "__main__":
    main()
