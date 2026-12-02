"""Focused checks for harness.py.  Run:  .venv/bin/python -m pytest review/2026-12-02-kill-test/v2/test_harness.py -q
Bounded: a few seconds after compilation."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as hz  # noqa: E402

HERE = Path(__file__).resolve().parent
M64 = (1 << 64) - 1


@pytest.fixture(scope="module")
def cart():
    return hz.load_cartel(0.13)


def run(cart, seed, policy=hz.COMPLY, dev=0, param=0.0, start_mode=0, H=50, gam=1.0, T_burn=2000, max_wait=200_000,
        pun_len=0, ntrace=0, tau=None, K=None):
    tr = np.zeros((ntrace, 5))
    r = hz.simulate(seed, hz.GRID, hz.AM.copy(), cart["cf"], cart["sigma"], 1, cart["c"], cart["n_idx"], cart["alt"],
                    cart["tau"] if tau is None else tau, cart["K"] if K is None else K, policy, dev, param, start_mode,
                    T_burn, H, gam, max_wait, pun_len, tr)
    return r, tr


def splitmix_py(state):
    state = (state + 0x9E3779B97F4A7C15) & M64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return state, z ^ (z >> 31)


# ------------------------------------------------------------------------------ RNG streams


def test_splitmix_matches_reference():
    st = np.array([123456789], dtype=np.uint64)
    ref = 123456789
    for _ in range(1000):
        ref, z = splitmix_py(ref)
        assert int(hz.splitmix_next(st)) == z


def test_bernoulli_draws_are_independent_not_a_weyl_sequence():
    """Statistical: rate and lag-1..5 correlations of the deviation stream. Historical hash: gaps take <= 3 values."""
    st = np.array([42], dtype=np.uint64)
    u = np.array([hz.uniform_next(st) for _ in range(200_000)])
    x = (u < 0.1).astype(float)
    assert abs(x.mean() - 0.1) < 4 * np.sqrt(0.09 / x.size)
    for lag in range(1, 6):
        r = np.corrcoef(x[:-lag], x[lag:])[0, 1]
        assert abs(r) < 4 / np.sqrt(x.size)
    new_gaps = set(np.diff(np.flatnonzero(x)).tolist())
    assert len(new_gaps) > 20
    # historical repro_s013.play_disc line: ((seed*1000003 + t) * 2654435761) % 2**32 / 2**32 < rho
    old = [t for t in range(20_000) if ((100_000 * 1000003 + t) * 2654435761) % 4294967296 / 4294967296.0 < 0.1]
    assert len(set(np.diff(old).tolist())) <= 3  # observed {5, 8, 13}: a rotation, not Bernoulli draws


def test_market_noise_is_common_across_comply_and_deviate(cart):
    """Firm 1's noise path must be identical whatever firm 0's deviation draws do (two independent streams)."""
    kw = dict(H=800, T_burn=50, ntrace=900)  # deviations start at period ~50, well inside the trace
    (_, _, s, *_), tc = run(cart, 777, **kw)
    (_, _, s2, *_), td = run(cart, 777, policy=hz.BERNOULLI, dev=9, param=0.5, **kw)
    assert s == s2
    assert td[:, 2].sum() > 20  # the deviating run did deviate, and its path diverged from comply
    assert not np.array_equal(tc[:, 3], td[:, 3])
    # Same normal draws in the same order. The recorded value is the clamped effective fee minus the base fee, so a
    # period where either run's fee hit the floor (noise recorded as -base) is not comparable; require that to be rare.
    floor = lambda x: np.isclose(x, -hz.GRID[cart["n_idx"]], atol=1e-12) | np.isclose(x, -hz.GRID[cart["c"]], atol=1e-12)
    comparable = ~(floor(tc[:, 0]) | floor(td[:, 0]))
    assert comparable.sum() >= 840
    assert np.abs(tc[comparable, 0] - td[comparable, 0]).max() < 1e-12


def test_zero_probability_bernoulli_equals_comply_exactly(cart):
    rc, _ = run(cart, 5, H=300, gam=0.996)
    rd, _ = run(cart, 5, policy=hz.BERNOULLI, dev=9, param=0.0, H=300, gam=0.996)
    assert rc[0] == rd[0] and rd[4] == 0


# ------------------------------------------------------------------------------ exact reward count


@pytest.mark.parametrize("H", [1, 7, 100])
def test_exactly_H_rewards_from_selected_start(cart, H):
    for seed in range(30):
        (V, n, start, status, *_), tr = run(cart, seed, H=H, gam=1.0, ntrace=2000 + H + 200 + 400)
        assert status == hz.OK and n == H
        win = tr[:, 4] == 1.0
        assert win.sum() == H
        assert np.flatnonzero(win)[0] == start and tr[start, 3] == 1.0  # first cooperative period at/after T_burn
        assert abs(tr[win, 1].sum() - V) < 1e-12


def test_start_after_burn_in_still_gets_exactly_H(cart):
    """Seeds whose path is in a punishment episode at T_burn start later; they must still receive H rewards."""
    late = [s for s in range(300) if run(cart, s, H=10)[0][2] > 2000]
    assert late, "expected some repetitions in punishment at T_burn (comply punish fraction is about 0.1)"
    for s in late[:10]:
        r, _ = run(cart, s, H=500, gam=0.996)
        assert r[1] == 500


def test_comply_matches_historical_kill_test_play(cart):
    """At gamma = 1 and start == T_burn the harness comply sum equals kill_test.play's comply average * T_eval."""
    kt = hz.kt
    T_eval = 3000
    checked = 0
    for s in range(40):
        (V, n, start, *_), _ = run(cart, s, H=T_eval, gam=1.0, T_burn=1000)
        if start != 1000:
            continue
        old = kt.play(s, hz.GRID, hz.AM.copy(), cart["cf"], cart["sigma"], False, 1, cart["c"], cart["n_idx"], cart["alt"],
                      cart["tau"], cart["K"], 0, 0, 0.0, 1000, T_eval)
        assert abs(old[0] * T_eval - V) < 1e-9 * max(1.0, abs(V))
        checked += 1
    assert checked >= 10


# ------------------------------------------------------------------------------ start selection and rejection


def test_after_punishment_start_follows_a_punishment_period(cart):
    for seed in range(20):
        (_, n, start, status, *_), tr = run(cart, seed, start_mode=hz.START_AFTER_PUNISH, H=20, ntrace=6000)
        assert status == hz.OK and n == 20
        assert tr[start - 1, 3] == 0.0 and tr[start, 3] == 1.0


def test_in_punishment_start_is_a_punishment_period(cart):
    for seed in range(20):
        (_, n, start, status, *_), tr = run(cart, seed, start_mode=hz.START_IN_PUNISH, H=20, ntrace=6000)
        assert status == hz.OK and n == 20 and tr[start, 3] == 0.0


def test_unreachable_start_is_rejected_and_reported(cart):
    """tau = 1e9 never triggers punishment, so after-punishment and in-punishment starts are unreachable."""
    for mode in (hz.START_AFTER_PUNISH, hz.START_IN_PUNISH):
        r, _ = run(cart, 3, start_mode=mode, max_wait=500, tau=1e9)
        assert r[3] == hz.NO_START and r[1] == 0 and r[2] == -1
    c2 = dict(cart, tau=1e9)
    rows, s = hz.evaluate(c2, np.arange(100_000, 100_020), hz.ONESHOT, 12, 0.0, hz.START_AFTER_PUNISH, H=50, gam=0.996,
                          max_wait=500, label="unreachable")
    assert s["n_valid"] == 0 and s["n_rejected"] == 20 and s["n_no_start"] == 20
    assert np.isnan(s["gain_mean"])  # not scored as zero
    assert all(not r["valid"] and r["status_comply"] == "NO_START" for r in rows)


def test_valid_rows_always_have_H_rewards_and_equal_starts(cart):
    rows, s = hz.evaluate(cart, np.arange(100_000, 100_200), hz.BERNOULLI, 12, 0.1, hz.START_FIRST_COOP, H=400,
                          gam=0.996, label="chk")
    assert s["n_valid"] == 200
    assert all(r["n_rewards_comply"] == 400 == r["n_rewards_dev"] and r["start_comply"] == r["start_dev"] for r in rows)


# ------------------------------------------------------------------------------ why the historical runner differs


@pytest.fixture(scope="module")
def old():
    spec = importlib.util.spec_from_file_location("repro_s013_hist", HERE.parent / "repro_s013.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_historical_play_disc_counts_H_plus_1_rewards_and_truncates_late_starts(cart, old):
    """Historical repro_s013.play_disc: breaks only when t - start >= H after accumulating, so H+1 rewards; its loop
    range is T_burn + H, so a late start gets min(H+1, T_burn + H - start) rewards, with no warning."""
    H, T_burn = 40, 2000
    seen_late = 0
    for seed in range(200):
        (_, _, start, *_), _ = run(cart, seed, H=H, T_burn=T_burn)
        n_old = min(H + 1, T_burn + H - start)
        v_old = old.play_disc(seed, hz.GRID, hz.AM.copy(), cart["cf"], cart["sigma"], 1, cart["c"], cart["n_idx"],
                              cart["alt"], cart["tau"], cart["K"], 0, 0, 0.0, T_burn, H, 1.0)
        (v_new, n_new, *_), _ = run(cart, seed, H=n_old, T_burn=T_burn)
        assert abs(v_old - v_new) < 1e-9 * max(1.0, abs(v_new))
        seen_late += start > T_burn
    assert seen_late > 0
