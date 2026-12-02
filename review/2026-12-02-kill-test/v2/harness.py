"""Corrected diagnostic harness for the sigma-perturbed AMM cartel (public CUSUM monitor, firm 0 may deviate).

Imports the historical sim/kill_test.py and sim/amm_agents.py unchanged and reuses their step function and
likelihood ratio, so the cartel is the same object as in the historical run. What differs from the historical
runners (sim/kill_test.play and review/.../repro_s013.play_disc) is only the measurement:

  * two independent RNG streams. Market noise comes from numpy's generator (seeded per repetition, two normal
    draws per period whatever the policy). Deviation selection comes from a private SplitMix64 stream, so the
    comply and deviate runs of one repetition see identical market noise (common random numbers) and the
    Bernoulli draws are independent of it.
  * independent Bernoulli(rho) draws, one per cooperative period at or after the start.
  * exactly H rewards are accumulated from the selected start period (rewards at start .. start+H-1).
  * a repetition that never reaches its start within `max_wait` periods is reported as NO_START and excluded
    from gain statistics, never silently scored as zero. Rejections are counted in every summary.

Value of a run: V = sum_{k=0}^{H-1} gamma^k * pi0[start + k], pi0 being firm 0's excess profit per period
(same reward as the RL agents, including the -r0 L term). Gain = V(policy) - V(comply), paired by seed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit, prange

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from sim import kill_test as kt  # noqa: E402  (historical, unchanged)
from sim.amm_agents import _step  # noqa: E402
from sim.amm_experiments import AM, GRID  # noqa: E402

OK, NO_START = 0, 1
COMPLY, BERNOULLI, GATED, ONESHOT, PUNISH = 0, 1, 2, 3, 4
START_FIRST_COOP, START_AFTER_PUNISH, START_IN_PUNISH = 0, 1, 2
START_NAMES = {"first-coop": START_FIRST_COOP, "after-punishment": START_AFTER_PUNISH,
               "in-punishment": START_IN_PUNISH}
POLICY_NAMES = {COMPLY: "comply", BERNOULLI: "bernoulli", GATED: "cusum-gated", ONESHOT: "one-shot",
                PUNISH: "punishment-phase"}

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_SALT = np.uint64(0xD1B54A32D192ED03)
_S30, _S27, _S31, _S11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)
_INV53 = 1.0 / 9007199254740992.0


@njit(cache=False)
def splitmix_next(state):
    state[0] = state[0] + _GOLDEN
    z = state[0]
    z = (z ^ (z >> _S30)) * _M1
    z = (z ^ (z >> _S27)) * _M2
    return z ^ (z >> _S31)


@njit(cache=False)
def uniform_next(state):
    return float(splitmix_next(state) >> _S11) * _INV53


@njit(cache=False)
def simulate(seed, grid, am, cf, sigma, delay, c, n_idx, alt, tau, K, policy, dev_idx, param, start_mode, T_burn, H,
             gam, max_wait, pun_len, trace):
    """One run. Cartel: both firms play grid[c] while cooperating; a public CUSUM on both revealed effective fees
    (lag `delay`) triggers K periods of grid Nash. Firm 0 follows `policy` from the start period on.
    Returns (V, n_rewards, start, status, n_dev, n_pun, undiscounted_sum). `trace` (rows x 5) optionally records
    [firm-1 noise, pi0, deviated, coop, in_window] for the first rows periods."""
    np.random.seed(seed)
    dev_state = np.empty(1, dtype=np.uint64)
    dev_state[0] = np.uint64(seed) ^ _SALT
    L = np.array([am[7], am[7]])
    S0, S1 = 0.0, 0.0
    punish = 0
    pend_v0 = np.zeros(delay + 1)
    pend_v1 = np.zeros(delay + 1)
    pend_coop = np.zeros(delay + 1, dtype=np.bool_)
    m0, m1 = grid[c], grid[alt]
    start, n, V, w, usum, n_dev, n_pun = -1, 0, 0.0, 1.0, 0.0, 0, 0
    prev_pun, in_ep, ep_left = False, False, 0
    ntr = trace.shape[0]
    t = 0
    while True:
        coop = punish == 0
        if start < 0 and t >= T_burn:
            if start_mode == 0 and coop:
                start = t
            elif start_mode == 1 and coop and prev_pun:
                start = t
            elif start_mode == 2 and not coop:
                start = t
                in_ep = True
                ep_left = pun_len if pun_len > 0 else 1000000000
            if start < 0 and t - T_burn >= max_wait:
                return 0.0, 0, -1, 1, 0, 0, 0.0
        deviated = False
        if coop:
            x0, x1 = c, c
            in_ep = False
            if start >= 0:
                if policy == 1:
                    if uniform_next(dev_state) < param:
                        x0 = dev_idx
                        deviated = True
                elif policy == 2:
                    if S0 < param * tau:
                        x0 = dev_idx
                        deviated = True
                elif policy == 3 and t == start:
                    x0 = dev_idx
                    deviated = True
        else:
            x0, x1 = n_idx, n_idx
            punish -= 1
            if policy == 4 and in_ep and ep_left > 0:
                x0 = dev_idx
                deviated = True
                ep_left -= 1
        f0, f1, p0, p1, cs, wh = _step(x0, x1, L, grid, am, cf)
        if start >= 0:
            V += w * p0
            w *= gam
            usum += p0
            n += 1
            if deviated:
                n_dev += 1
            if not coop:
                n_pun += 1
        if t < ntr:
            trace[t, 0] = f1 - grid[x1]
            trace[t, 1] = p0
            trace[t, 2] = 1.0 if deviated else 0.0
            trace[t, 3] = 1.0 if coop else 0.0
            trace[t, 4] = 1.0 if (start >= 0 and n <= H) else 0.0
        for j in range(delay, 0, -1):
            pend_v0[j], pend_v1[j], pend_coop[j] = pend_v0[j - 1], pend_v1[j - 1], pend_coop[j - 1]
        pend_v0[0], pend_v1[0], pend_coop[0] = f0, f1, coop
        if t >= delay and pend_coop[delay] and punish == 0:
            S0 = max(0.0, S0 + kt.llr(pend_v0[delay], m0, m1, sigma, False))
            S1 = max(0.0, S1 + kt.llr(pend_v1[delay], m0, m1, sigma, False))
            if S0 >= tau or S1 >= tau:
                punish = K
                S0, S1 = 0.0, 0.0
        prev_pun = not coop
        if n >= H:
            break
        t += 1
    return V, n, start, 0, n_dev, n_pun, usum


@njit(parallel=True, cache=False)
def run_pairs(seeds, grid, am, cf, sigma, delay, c, n_idx, alt, tau, K, policy, dev_idx, param, start_mode, T_burn, H,
              gam, max_wait, pun_len):
    """Paired comply / policy runs per seed. Columns: Vc, nc, startc, statc, Vd, nd, startd, statd, n_dev, n_pun_d,
    usum_c, usum_d."""
    n = seeds.shape[0]
    out = np.zeros((n, 12))
    for k in prange(n):
        tr = np.zeros((0, 5))
        a = simulate(seeds[k], grid, am, cf, sigma, delay, c, n_idx, alt, tau, K, 0, dev_idx, param, start_mode, T_burn,
                     H, gam, max_wait, pun_len, tr)
        b = simulate(seeds[k], grid, am, cf, sigma, delay, c, n_idx, alt, tau, K, policy, dev_idx, param, start_mode,
                     T_burn, H, gam, max_wait, pun_len, tr)
        out[k, 0], out[k, 1], out[k, 2], out[k, 3] = a[0], a[1], a[2], a[3]
        out[k, 4], out[k, 5], out[k, 6], out[k, 7] = b[0], b[1], b[2], b[3]
        out[k, 8], out[k, 9], out[k, 10], out[k, 11] = b[4], b[5], a[6], b[6]
    return out


# ---------------------------------------------------------------------------------------------- python layer


def load_cartel(sigma, summary_csv=None):
    """Frozen cartel (fee index, tau, K) from the historical summary CSV (read-only) plus benchmarks for sigma."""
    path = summary_csv or ROOT / "results/kill_test_summary.csv"
    row = next(r for r in csv.DictReader(open(path)) if abs(float(r["sigma"]) - sigma) < 1e-12)
    c = int(np.argmin(np.abs(GRID - float(row["cartel_fee"]))))
    b = kt.benchmarks(sigma)
    cf = kt.replace(kt.Config(**kt.MATCHED), sigma=sigma, hidden=1, delay=1, batch=4)
    return dict(sigma=sigma, c=c, tau=float(row["tau"]), K=int(row["K"]), alt=int(b["br"][c]), n_idx=int(b["n_idx"]),
                bench=b, cfg=cf, cf=cf.vec(), gamma=float(cf.delta) ** float(cf.batch), historical_verdict=row["verdict"])


def evaluate(cart, seeds, policy, dev_fee_or_idx, param, start_mode, *, H, gam, T_burn=2000, max_wait=200_000,
             pun_len=0, label=""):
    """Run one probe cell. dev_fee_or_idx: int grid index, or float fee (appended to the grid as an off-grid action).
    Returns (per-seed rows, summary dict). Invalid repetitions are listed with valid=False and counted."""
    grid = GRID.copy()
    if isinstance(dev_fee_or_idx, (float, np.floating)):
        grid = np.append(grid, float(dev_fee_or_idx))
        dev_idx, dev_fee = len(grid) - 1, float(dev_fee_or_idx)
    else:
        dev_idx = int(dev_fee_or_idx)
        dev_fee = float(grid[dev_idx])
    res = run_pairs(np.asarray(seeds, dtype=np.int64), grid, AM.copy(), cart["cf"], cart["sigma"], 1, cart["c"],
                    cart["n_idx"], cart["alt"], cart["tau"], cart["K"], policy, dev_idx, float(param), start_mode,
                    T_burn, H, float(gam), max_wait, pun_len)
    valid = ((res[:, 3] == OK) & (res[:, 7] == OK) & (res[:, 1] == H) & (res[:, 5] == H) & (res[:, 2] == res[:, 6]))
    gain = np.where(valid, res[:, 4] - res[:, 0], np.nan)
    rows = [dict(label=label, policy=POLICY_NAMES[policy], seed=int(s), dev_fee=dev_fee, param=param,
                 start_mode=start_mode, status_comply="OK" if r[3] == OK else "NO_START",
                 status_dev="OK" if r[7] == OK else "NO_START", start_comply=int(r[2]), start_dev=int(r[6]),
                 n_rewards_comply=int(r[1]), n_rewards_dev=int(r[5]), H=H, gamma=gam, V_comply=r[0], V_dev=r[4],
                 gain=g, undiscounted_comply=r[10], undiscounted_dev=r[11], n_deviation_periods=int(r[8]),
                 n_punishment_periods=int(r[9]), valid=bool(v)) for s, r, g, v in zip(seeds, res, gain, valid)]
    g = gain[valid]
    se = g.std(ddof=1) / np.sqrt(g.size) if g.size > 1 else float("nan")
    summ = dict(label=label, policy=POLICY_NAMES[policy], dev_fee=dev_fee, param=param, start_mode=start_mode,
                reps=len(seeds), n_valid=int(valid.sum()), n_rejected=int((~valid).sum()),
                n_no_start=int(((res[:, 3] == NO_START) | (res[:, 7] == NO_START)).sum()),
                gain_mean=float(g.mean()) if g.size else float("nan"), gain_se=float(se),
                z=float(g.mean() / se) if g.size > 1 and se > 0 else float("nan"),
                frac_gain_pos=float((g > 0).mean()) if g.size else float("nan"),
                mean_deviation_periods=float(res[valid, 8].mean()) if g.size else float("nan"))
    nd = summ["mean_deviation_periods"]
    summ["gain_per_deviation_period"] = summ["gain_mean"] / nd if g.size and nd > 0 else float("nan")
    return rows, summ


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment(extra_files=()):
    files = [ROOT / p for p in ("sim/kill_test.py", "sim/agents.py", "sim/amm_agents.py", "sim/amm_env.py",
                                "sim/amm_experiments.py", "results/kill_test_sprt.csv", "results/kill_test_summary.csv")]
    files += [Path(__file__)] + [Path(p) for p in extra_files]
    import subprocess
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()
    return dict(python=sys.version.split()[0], numpy=np.__version__, numba=__import__("numba").__version__,
                scipy=__import__("scipy").__version__, platform=platform.platform(), machine=platform.machine(),
                node=platform.node(), git_head=git("rev-parse", "HEAD"), git_branch=git("branch", "--show-current"),
                sha256={str(p.relative_to(ROOT)): sha256(p) for p in files})


def write_csv(path, rows):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def write_json(path, obj, overwrite=False):
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(obj, indent=1, default=str))


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")
