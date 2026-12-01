"""GATE 2A as a test: the deterministic market (sigma = 0) produces tacit collusion WITH punishment.
Pareto-frontier significance is re-derived from the saved raw CSV, not trusted from the summary."""
import csv
from pathlib import Path

import numpy as np
import pytest

from sim import metrics
from sim.agents import Config, evaluate, irf, train_many
from sim.market_env import MarketParams, benchmarks, collusion_index

P = MarketParams()
B = benchmarks(P)
MK = np.array([P.a, P.a0, P.c, P.mu])
RAW = Path(__file__).resolve().parents[2] / "results" / "sweep_raw.csv"


@pytest.fixture(scope="module")
def baseline():
    cf = Config().vec()
    Q1, Q2, T, conv = train_many(np.arange(10), B.grid, MK, cf)
    out = []
    for k in range(10):
        avg, _ = evaluate(Q1[k], Q2[k], 1000 + k, B.grid, MK, cf, 1000, 20_000, 0.0)
        d2, _, gain = irf(Q1[k], Q2[k], k, B.grid, MK, cf, 1000, 15, 1)
        out.append((collusion_index((avg[0] + avg[1]) / 2, B), d2[1], gain))
    return np.array(out), conv


def test_baseline_collusion_index(baseline):
    res, conv = baseline
    print(f"\nbaseline Delta per seed {np.round(res[:, 0], 3)} mean {res[:, 0].mean():.3f}; converged {conv.sum()}/10")
    assert res[:, 0].mean() >= 0.60


def test_baseline_punishes_defection(baseline):
    res, _ = baseline
    print(f"\nrival fee change at t+1 after forced defection: {np.round(res[:, 1], 3)}; dev gain {np.round(res[:, 2], 3)}")
    assert (res[:, 1] < 0).mean() > 0.5  # rival cuts its fee after a defection in a majority of seeds
    assert (res[:, 2] < 0).mean() > 0.5  # and the defection is unprofitable over the horizon


def _raw():
    if not RAW.exists():
        pytest.skip("run `python -m sim.experiments sweep` first")
    rows = list(csv.DictReader(open(RAW)))
    by = {}
    for r in rows:
        by.setdefault(r["config"], []).append(r)
    return by


def test_pareto_significance_recomputed():
    by = _raw()
    base = np.array([float(r["W_H"]) for r in by["baseline"]])
    passers = []
    for name, rs in by.items():
        w = np.array([float(r["W_H"]) for r in rs])
        dpost = np.mean([float(r["delta_posted"]) for r in rs])
        if name != "baseline" and dpost <= 0.20 and w.mean() > base.mean() and metrics.greater_test(w, base) < 0.01:
            passers.append(name)
        assert len(rs) >= 10, name
    print(f"\nstrict Gate 2B passers (posted-fee Delta <= 0.2, W_H up, Welch p<0.01): {passers}")
    assert passers, "no configuration passes the strict Gate 2B"
