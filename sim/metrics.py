"""Collusion index, welfare, IRF summaries, information measures, and statistics."""
from __future__ import annotations

import numpy as np
from scipy import stats

from sim.market_env import Benchmarks, collusion_index  # noqa: F401  (re-export)


def _entropy(counts: np.ndarray) -> tuple[float, int]:
    n = counts.sum()
    p = counts[counts > 0] / n
    return float(-(p * np.log2(p)).sum()), int((counts > 0).sum())


def mutual_information(joint: np.ndarray) -> float:
    """Plug-in MI in bits with Miller-Madow bias correction. joint: 2-D count table."""
    n = joint.sum()
    if n == 0:
        return float("nan")
    hx, kx = _entropy(joint.sum(1))
    hy, ky = _entropy(joint.sum(0))
    hxy, kxy = _entropy(joint)
    mm = lambda k: (k - 1) / (2 * n * np.log(2))
    return (hx + mm(kx)) + (hy + mm(ky)) - (hxy + mm(kxy))


def transfer_entropy(counts3: np.ndarray) -> float:
    """I(a1_t ; a2_{t+1} | a2_{t-1}) in bits from a [a2_prev, a1, a2_next] count tensor (Miller-Madow per slice)."""
    n = counts3.sum()
    te = 0.0
    for z in range(counts3.shape[0]):
        nz = counts3[z].sum()
        if nz > 0:
            te += nz / n * mutual_information(counts3[z])
    return te


def probe_mi(counts3: np.ndarray) -> float:
    """I(a1_t ; a2_{t+1}) on probe periods, where a1_t is an exogenous uniform probe."""
    return mutual_information(counts3.sum(0))


def bootstrap_ci(x, n_boot: int = 10_000, level: float = 0.95, seed: int = 0):
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, x.size), replace=True).mean(1)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def summarise(x) -> dict:
    x = np.asarray(x, dtype=np.float64)
    q1, q3 = np.quantile(x, [0.25, 0.75])
    lo, hi = bootstrap_ci(x)
    return dict(mean=float(x.mean()), median=float(np.median(x)), iqr=float(q3 - q1), ci_lo=lo, ci_hi=hi, n=int(x.size))


def greater_test(a, b) -> float:
    """One-sided p-value that mean(a) > mean(b): Welch t-test (reported) ; Mann-Whitney is reported alongside."""
    return float(stats.ttest_ind(a, b, equal_var=False, alternative="greater").pvalue)


def greater_test_mw(a, b) -> float:
    return float(stats.mannwhitneyu(a, b, alternative="greater").pvalue)
