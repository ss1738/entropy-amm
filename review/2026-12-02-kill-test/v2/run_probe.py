"""Parameterized probes against the frozen historical cartel (read from results/kill_test_summary.csv).

  family      the historical 25-deviation family (Bernoulli and CUSUM-gated undercuts), discounted objective
  oneshot     one-shot undercuts to each grid fee below the cartel fee, from the chosen start state
  punishment  firm 0 deviates from the grid-Nash punishment during a punishment episode (whole episode, or
              --pun-len periods), on grid fees and on off-grid fees around Nash
  subtier     undercuts smaller than one grid tier (off-grid fees), one-shot and Bernoulli

Example:
  .venv/bin/python review/2026-12-02-kill-test/v2/run_probe.py subtier --sigma 0.13 --reps 4000 --tag s013_subtier
Outputs (never overwritten) in --out-dir: <tag>_seeds.csv (every repetition), <tag>_summary.csv, <tag>_meta.json
(source hashes, environment, seeds, parameters, argv, start/finish time, status).
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as hz  # noqa: E402

HERE = Path(__file__).resolve().parent


def cells(args, cart):
    """Yield (label, policy, dev_fee_or_idx, param, start_mode, pun_len)."""
    c, b = cart["c"], cart["bench"]
    step = float(hz.GRID[1] - hz.GRID[0])
    start = hz.START_NAMES[args.start]
    if args.probe == "family":
        for u, mode, prm in hz.kt.deviation_set(c, b):
            pol = hz.BERNOULLI if mode == 1 else hz.GATED
            yield f"u{u}_{'bern' if mode == 1 else 'gate'}{prm}", pol, int(u), prm, start, 0
    elif args.probe == "oneshot":
        for u in sorted({d[0] for d in hz.kt.deviation_set(c, b)}):
            yield f"u{u}_oneshot", hz.ONESHOT, int(u), 0.0, start, 0
    elif args.probe == "punishment":
        n = cart["n_idx"]
        for u in range(len(hz.GRID)):
            if u != n:
                yield f"grid{u}", hz.PUNISH, u, 0.0, hz.START_IN_PUNISH, args.pun_len
        for frac in (-0.5, -0.25, 0.25, 0.5):
            fee = float(hz.GRID[n] + frac * step)
            if fee > 0:
                yield f"nash{frac:+.2f}tier", hz.PUNISH, fee, 0.0, hz.START_IN_PUNISH, args.pun_len
    elif args.probe == "subtier":
        for frac in args.fracs:
            fee = float(hz.GRID[c] - frac * step)
            yield f"c-{frac}tier_oneshot", hz.ONESHOT, fee, 0.0, start, 0
            for rho in args.rhos:
                yield f"c-{frac}tier_bern{rho}", hz.BERNOULLI, fee, rho, start, 0
    else:
        raise SystemExit(f"unknown probe {args.probe}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("probe", choices=["family", "oneshot", "punishment", "subtier"])
    ap.add_argument("--sigma", type=float, default=0.13)
    ap.add_argument("--reps", type=int, default=4000)
    ap.add_argument("--seed-base", type=int, default=100_000, help="seeds seed_base..seed_base+reps-1; the historical "
                    "tuning seeds are 0-9 and evaluation seeds 10-29, so keep this above 29")
    ap.add_argument("--H", type=int, default=6000, help="rewards counted from the start period")
    ap.add_argument("--delta", type=float, default=None, help="per-decision discount (default delta**batch of the cfg)")
    ap.add_argument("--T-burn", type=int, default=2000)
    ap.add_argument("--max-wait", type=int, default=200_000, help="periods to wait for the start state before NO_START")
    ap.add_argument("--start", default="first-coop", choices=["first-coop", "after-punishment"])
    ap.add_argument("--pun-len", type=int, default=0, help="punishment probe: deviate for N periods (0 = whole episode)")
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.05, 0.1, 0.25, 0.5], help="subtier: fractions of a tier")
    ap.add_argument("--rhos", type=float, nargs="+", default=[0.01, 0.1, 1.0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", default=str(HERE / "results"))
    args = ap.parse_args(argv)
    if args.seed_base < 30:
        raise SystemExit("seed-base must exceed 29 (tuning/evaluation seeds of the historical run)")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cart = hz.load_cartel(args.sigma)
    gam = args.delta if args.delta is not None else cart["gamma"]
    seeds = np.arange(args.seed_base, args.seed_base + args.reps)
    meta = dict(status="started", started=hz.now(), argv=sys.argv, args=vars(args), seeds=[int(seeds[0]), int(seeds[-1])],
                gamma=gam, cartel=dict(fee_idx=cart["c"], fee=float(hz.GRID[cart["c"]]), tau=cart["tau"], K=cart["K"],
                                       alt_idx=cart["alt"], nash_idx=cart["n_idx"],
                                       historical_verdict=cart["historical_verdict"]),
                cfg=cart["cfg"].__dict__, reward_count_required=args.H,
                environment=hz.environment([Path(__file__)]))
    meta_path = out / f"{args.tag}_meta.json"
    hz.write_json(meta_path, meta)  # refuses to overwrite; marks the run as started
    t0 = time.time()
    all_rows, summaries = [], []
    try:
        for label, pol, dev, prm, start, pl in cells(args, cart):
            t = time.time()
            rows, s = hz.evaluate(cart, seeds, pol, dev, prm, start, H=args.H, gam=gam, T_burn=args.T_burn,
                                  max_wait=args.max_wait, pun_len=pl, label=label)
            all_rows += rows
            summaries.append(s)
            print(f"{label:24s} fee {s['dev_fee']:.4f} valid {s['n_valid']}/{s['reps']} rejected {s['n_rejected']}  "
                  f"gain {s['gain_mean']:+.5f} se {s['gain_se']:.5f} z {s['z']:+.1f} "
                  f"per-dev-period {s['gain_per_deviation_period']:+.5f}  ({time.time() - t:.1f}s)", flush=True)
        hz.write_csv(out / f"{args.tag}_seeds.csv", all_rows)
        hz.write_csv(out / f"{args.tag}_summary.csv", summaries)
        meta.update(status="completed", finished=hz.now(), runtime_s=time.time() - t0, cells=len(summaries),
                    rows=len(all_rows), rows_valid=int(sum(r["valid"] for r in all_rows)),
                    rows_rejected=int(sum(not r["valid"] for r in all_rows)),
                    all_valid_rows_have_exactly_H_rewards=bool(all(r["n_rewards_comply"] == args.H and
                                                                   r["n_rewards_dev"] == args.H
                                                                   for r in all_rows if r["valid"])))
    except BaseException:
        meta.update(status="failed", finished=hz.now(), error=traceback.format_exc())
        hz.write_json(meta_path, meta, overwrite=True)
        raise
    hz.write_json(meta_path, meta, overwrite=True)
    print(f"completed {len(summaries)} cells, {meta['rows_rejected']} rejected rows, {meta['runtime_s']:.1f}s")


if __name__ == "__main__":
    main()
