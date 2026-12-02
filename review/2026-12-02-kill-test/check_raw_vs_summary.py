"""Read-only: recompute every summary column derivable from results/kill_test_sprt.csv and diff against
results/kill_test_summary.csv. Also tabulates RL training length T and convergence per condition."""
import csv, sys
from math import comb
import numpy as np
from scipy.stats import mannwhitneyu
sys.path.insert(0, ".")
from sim.metrics import bootstrap_ci

raw = list(csv.DictReader(open("results/kill_test_sprt.csv")))
summ = list(csv.DictReader(open("results/kill_test_summary.csv")))
def sel(part, cond, s): return [r for r in raw if r["part"] == part and r["condition"] == cond and float(r["sigma"]) == s]
print("rows:", len(raw), {k: sum(1 for r in raw if (r["part"], r["condition"]) == k) for k in sorted({(r["part"], r["condition"]) for r in raw})})
print("\nRL training length / convergence (Q3)")
for cond, s in [("clean", 0.0)] + [(c, s) for s in (0.05, 0.13, 0.25, 0.4) for c in ("verifiable", "receipt_free")]:
    rr = sel("rl", cond, s); T = np.array([int(r["T"]) for r in rr]); cv = np.array([r["converged"] == "True" for r in rr])
    print(f"  {cond:13s} s={s:<4} n={len(rr)} conv={cv.sum()}/{len(cv)} T median {np.median(T):.3e} min {T.min():.3e} max {T.max():.3e} "
          f"Phi {np.mean([float(r['phi']) for r in rr]):.3f}  Phi(conv only) {np.mean([float(r['phi']) for r,c in zip(rr,cv) if c]) if cv.any() else float('nan'):.3f}")
clean = sel("rl", "clean", 0.0)
cphi = np.array([float(r["phi"]) for r in clean]); ccs = np.array([float(r["cs"]) for r in clean]); cL = np.array([float(r["L"]) for r in clean])
print("\nsummary column: recomputed vs recorded (max |diff|)")
worst = 0.0
for srow in summ:
    s = float(srow["sigma"]); rf = sel("rl", "receipt_free", s); ca = sel("cartel", "receipt_free", s)
    phi = np.array([float(r["phi"]) for r in rf]); cs = np.array([float(r["cs"]) for r in rf]); L = np.array([float(r["L"]) for r in rf])
    g = np.array([float(r["dev_gain"]) for r in ca]); cp = np.array([float(r["phi"]) for r in ca])
    lo, hi = bootstrap_ci(g)
    rec = dict(rl_rf_phi=phi.mean(), p_phi_vs_clean=mannwhitneyu(phi, cphi, method="exact").pvalue, rl_rf_cs=cs.mean(),
               clean_cs=ccs.mean(), p_cs_gt_clean=mannwhitneyu(cs, ccs, alternative="greater", method="exact").pvalue,
               rl_rf_L=L.mean(), clean_L=cL.mean(), rl_rf_conv=sum(r["converged"] == "True" for r in rf),
               cartel_phi=cp.mean(), cartel_gain=g.mean(), cartel_gain_lo=lo, cartel_gain_hi=hi)
    for k, v in rec.items():
        d = abs(float(srow[k]) - float(v)); rel = d / max(abs(float(srow[k])), 1e-300); worst = max(worst, rel)
        if rel > 1e-9: print(f"  MISMATCH s={s} {k}: recorded {srow[k]} recomputed {v}")
    print(f"  s={s}: {len(rec)} columns checked, cartel seeds n={len(g)}, gain>0 in {(g>0).sum()}/{len(g)} seeds, verdict={srow['verdict']}")
print(f"  worst relative diff over derivable columns: {worst:.2e}")
print("  NOT derivable from raw rows: cartel_gain_max_any, cartel_fee, tau, K, verdict inputs beyond the above")
print("\npositive-control cartel rows present in raw (summary CSV omits them):")
for cond, s in [("clean", 0.0)] + [("verifiable", s) for s in (0.05, 0.13, 0.25, 0.4)]:
    ca = sel("cartel", cond, s); g = np.array([float(r["dev_gain"]) for r in ca])
    print(f"  {cond:10s} s={s:<4} n={len(ca)} Phi {np.mean([float(r['phi']) for r in ca]):.3f} gain {g.mean():+.5f} CI {bootstrap_ci(g)}")
