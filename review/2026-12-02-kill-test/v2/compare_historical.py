"""Read-only: historical part C (../repro_s013_discounted.csv, 2000 reps, hash 'Bernoulli', H+1 rewards) against the
corrected family / one-shot probes. Differences in units of the combined standard error."""
import csv, sys
from pathlib import Path
H = Path(__file__).resolve().parent
old = list(csv.DictReader(open(H.parent / "repro_s013_discounted.csv")))
new = {r["label"]: r for r in csv.DictReader(open(H / "results/s013_family_summary.csv"))}
one = {r["label"]: r for r in csv.DictReader(open(H / "results/s013_oneshot_firstcoop_summary.csv"))}
GRID = {0.4826:1, 1.1867:8, 1.2872:9, 1.3878:10, 1.5890:12}
print(f"{'cell':18s} {'old gain':>10s} {'old se':>8s} {'new gain':>10s} {'new se':>8s} {'diff/se':>8s}")
for r in old:
    u = GRID[round(float(r["u_fee"]), 4)]; mode = int(float(r["mode"])); p = float(r["param"])
    if mode == 1: key, src = f"u{u}_bern{p}", new
    elif mode == 2: key, src = f"u{u}_gate{p}", new
    else: key, src = f"u{u}_oneshot", one
    n = src[key]; d = float(n["gain_mean"]) - float(r["dgain_mean"]); se = (float(n["gain_se"])**2 + float(r["dgain_se"])**2) ** .5
    print(f"{key:18s} {float(r['dgain_mean']):10.3f} {float(r['dgain_se']):8.3f} {float(n['gain_mean']):10.3f} {float(n['gain_se']):8.3f} {d/se:8.1f}")
