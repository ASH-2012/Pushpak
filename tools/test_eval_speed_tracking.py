# tools/test_eval_speed_tracking.py
"""Tests for tools/eval_speed_tracking.py (measurement 2).

No ROS needed: the tests call the pure functions and analyze() on synthetic flights.
"""

import importlib.util
import math
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


est = load('eval_speed_tracking')


def surging_flight(lag_s=0.0, duration=60.0, rate=50.0, mean=0.9, amp=0.3, period=4.0):
    """A drone flying east with a speed that surges sinusoidally; returns times and speeds."""
    t = np.arange(0.0, duration, 1.0 / rate)
    v = mean + amp * np.sin(2 * math.pi * t / period) + 0.1 * np.sin(2 * math.pi * t / 7.3)
    return t, v


def test_body_to_world_rotates_by_yaw():
    vx, vy = est.body_to_world(1.0, 0.0, math.pi / 2)
    assert abs(vx) < 1e-9 and abs(vy - 1.0) < 1e-9


def test_yaw_from_quaternion_quarter_turn():
    s = math.sin(math.pi / 4)
    assert abs(est.yaw_from_quaternion(0.0, 0.0, s, s) - math.pi / 2) < 1e-9


def test_wall_to_sim_interpolates_clock():
    pairs = [(100.0, 0.0), (102.0, 1.0), (104.0, 2.0)]  # real-time factor 0.5
    assert np.allclose(est.wall_to_sim([101.0, 103.0], pairs), [0.5, 1.5])


def test_speed_from_positions_straight_line():
    t = np.arange(0.0, 10.0, 0.02)
    _, sp = est.speed_from_positions(t, 0.5 * t, 0.0 * t)
    assert np.allclose(sp, 0.5)


def test_speed_from_positions_drops_repeated_stamps():
    t = np.array([0.0, 0.1, 0.1, 0.2, 0.3])
    x = np.array([0.0, 0.1, 0.1, 0.2, 0.3])
    ts, sp = est.speed_from_positions(t, x, 0 * x)
    assert ts.size == 4 and np.allclose(sp, 1.0)


def test_moving_window_finds_motion():
    grid = np.arange(0.0, 10.0, est.DT)
    speed = np.where((grid > 2.0) & (grid < 7.0), 0.7, 0.0)
    a, b = est.moving_window(grid, speed)
    assert abs(a - 2.0) < 0.02 and abs(b - 7.0) < 0.02
    assert est.moving_window(grid, 0 * grid) is None


def test_dominant_period_four_seconds():
    t = np.arange(0.0, 60.0, est.DT)
    v = 0.7 + 0.3 * np.sin(2 * math.pi * 0.25 * t)
    assert abs(est.dominant_period(v) - 4.0) < 0.2


def test_dominant_period_ignores_lane_turns():
    t = np.arange(0.0, 120.0, est.DT)
    lanes = np.where((t % 12.0) < 1.5, 0.1, 0.7)       # a slow-down at every lane end
    v = lanes + 0.25 * np.sin(2 * math.pi * t / 4.0)
    assert abs(est.dominant_period(v) - 4.0) < 0.3


def test_best_lag_recovers_a_known_delay():
    t = np.arange(0.0, 60.0, est.DT)
    ref = np.sin(2 * math.pi * t / 4.0) + 0.5 * np.sin(2 * math.pi * t / 7.3)
    delayed = np.interp(t - 0.12, t, ref)
    lag, r = est.best_lag(ref, delayed)
    assert abs(lag - 0.12) < 0.011 and r > 0.99


def test_best_lag_reports_negative_shift():
    t = np.arange(0.0, 60.0, est.DT)
    ref = np.sin(2 * math.pi * t / 4.0) + 0.5 * np.sin(2 * math.pi * t / 7.3)
    early = np.interp(t + 0.05, t, ref)
    lag, _ = est.best_lag(ref, early)
    assert abs(lag + 0.05) < 0.011


def test_path_length():
    assert abs(est.path_length(np.array([0.0, 3.0, 3.0]), np.array([0.0, 0.0, 4.0])) - 7.0) < 1e-9


def synthetic_series(est_lag=0.08, rtf=1.0, wall0=1790000000.0, twist_lag=0.05):
    """A surging flight east, with truth, clock, an estimate arriving est_lag late and a command."""
    t, v = surging_flight()
    x = np.concatenate(([0.0], np.cumsum(v[1:] * np.diff(t))))
    # hover 5 s before and after so the moving window has edges
    pre = np.arange(-5.0, 0.0, 0.02)
    post = np.arange(t[-1] + 0.02, t[-1] + 5.0, 0.02)
    truth = [(s, 0.0, 0.0) for s in pre] + [(s, xi, 0.0) for s, xi in zip(t, x)] + \
            [(s, x[-1], 0.0) for s in post]
    sim_all = np.arange(-5.0, t[-1] + 5.0, 0.01)
    clock = [(wall0 + (s + 5.0) / rtf, s) for s in sim_all]
    speed_all = np.interp(sim_all, t, v, left=0.0, right=0.0)
    rows = [(wall0 + (s + est_lag + 5.0) / rtf, sp) for s, sp in zip(sim_all[::2], speed_all[::2])]
    vision = [(w, sp, 0.0) for w, sp in rows]
    filtered = [(w, w, sp, 0.0) for w, sp in rows]  # stamp column unused by the lag on arrival
    cmd = [(wall0 + (s + 5.0) / rtf, 0.7, 0.0) for s in sim_all[::5] if 0.0 <= s <= t[-1]]
    twist = [(s, sp, 0.0) for s, sp in zip(sim_all[::2] + twist_lag, speed_all[::2])]
    return {'clock': clock, 'truth': truth, 'truth_twist': twist, 'vision': vision,
            'filtered': filtered, 'ap_vel': [], 'cmd': cmd, 'radar': vision}


def test_analyze_on_a_synthetic_flight():
    res = est.analyze(synthetic_series(est_lag=0.08))
    assert 55.0 < res['duration_s'] < 62.0
    assert abs(res['cmd_max'] - 0.7) < 1e-9
    assert 1.15 < res['true_peak_1s'] < 1.35
    assert res['true_share_above'] > 0.5
    assert abs(res['surge_period_s'] - 4.0) < 0.3
    assert abs(res['vision']['lag_s'] - 0.08) < 0.011
    assert abs(res['radar']['lag_s'] - 0.08) < 0.011
    assert abs(res['truth_twist']['lag_s'] - 0.05) < 0.011
    assert 'ap_vel' not in res


def test_analyze_lag_holds_at_a_slow_real_time_factor():
    res = est.analyze(synthetic_series(est_lag=0.15, rtf=0.8))
    assert abs(res['vision']['lag_s'] - 0.15) < 0.011


def test_analyze_respects_an_explicit_window():
    res = est.analyze(synthetic_series(), window_sim=(10.0, 30.0))
    assert abs(res['duration_s'] - 20.0) < 1e-9
    assert 15.0 < res['path_m'] < 21.0
