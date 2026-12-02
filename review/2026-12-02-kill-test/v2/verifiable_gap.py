"""Diagnostic for the verifiable-disclosure discrepancy (Phi 0.802 in results/phase26_amm_raw.csv at beta 4e-7, T_max 3e7,
20 seeds, continuous-fee benchmark, vs 0.466 in results/kill_test_sprt.csv at beta 4e-8, T_max 3e8, 30 seeds, grid benchmark).
Runs the kill-test RL path (sim.kill_test.rl_many, mode 2 'verifiable', AMM, sigma 0.13) at a chosen schedule and reports
Phi under both benchmark definitions. Outputs are never overwritten."""
import argparse, csv, json, sys, time
from dataclasses import replace
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import harness as hz
from sim.amm_experiments import F_N, F_M
ap = argparse.ArgumentParser(); ap.add_argument("--beta", type=float, required=True); ap.add_argument("--T-max", type=int, required=True)
ap.add_argument("--sigma", type=float, default=0.13); ap.add_argument("--mode", type=int, default=2); ap.add_argument("--seeds", type=int, default=30)
ap.add_argument("--tag", required=True); ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "results")); a = ap.parse_args()
kt = hz.kt; out = Path(a.out_dir); meta_p = out / f"{a.tag}_meta.json"
meta = dict(status="started", started=hz.now(), argv=sys.argv, args=vars(a), environment=hz.environment([Path(__file__)]))
hz.write_json(meta_p, meta); t0 = time.time()
cfg = replace(kt.Config(**{**kt.MATCHED, "beta": a.beta, "T_max": a.T_max}), sigma=a.sigma, hidden=1, delay=1, batch=4)
seeds = np.arange(a.seeds); res, T, conv = kt.rl_many(seeds, a.mode, kt.GRID, kt.AM, cfg.vec())
fee = (res[:, 4] + res[:, 5]) / 2; b = kt.benchmarks(a.sigma)
phi_grid = kt.phi_of(fee, b); phi_cont = (fee - F_N) / (F_M - F_N)
rows = [dict(seed=int(s), phi_grid=float(pg), phi_continuous=float(pc), fee=float(f), T=int(t), converged=bool(c), cs=float(r[2]))
        for s, pg, pc, f, t, c, r in zip(seeds, phi_grid, phi_cont, fee, T, conv, res)]
hz.write_csv(out / f"{a.tag}_seeds.csv", rows)
s = dict(n=len(rows), converged=int(conv.sum()), T_median=float(np.median(T)), phi_grid_mean=float(phi_grid.mean()),
         phi_continuous_mean=float(phi_cont.mean()), phi_grid_first20=float(phi_grid[:20].mean()),
         phi_continuous_first20=float(phi_cont[:20].mean()), phi_continuous_sd=float(phi_cont.std()))
meta.update(status="completed", finished=hz.now(), runtime_s=time.time() - t0, summary=s); hz.write_json(meta_p, meta, overwrite=True); print(json.dumps(s, indent=1))
