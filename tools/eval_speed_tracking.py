#!/usr/bin/env python3
"""Measurement 2: how fast the scout really flies, against what it is commanded.

Reads one rosbag2 (sqlite3) recorded during a flight and reports, over the window in which
the drone is moving:

- the commanded speed (/mavros/setpoint_velocity/cmd_vel), if it was recorded;
- the true horizontal speed from /sim/ground_truth/odom: peak over 1 s and over 0.2 s,
  median, the share of time above a threshold (default 0.75 m/s) and the dominant
  period of the surging;
- the true path length;
- how late each velocity signal arrives compared with the true speed, stage by stage:
  the twist inside /sim/ground_truth/odom (what the radar emulator samples), /radar/ego_velocity
  (the emulated radar), /odometry/filtered (robot_localization),
  /mavros/vision_speed/speed_twist_cov (what ArduPilot's EKF3 receives as external navigation)
  and /mavros/local_position/velocity_local (ArduPilot's own estimate).

The true speed comes from differentiating the true positions. The lag is the shift that best
lines up a signal's speed curve with the true speed curve (Pearson correlation, searched in
10 ms steps). The surge period is the strongest oscillation between 0.15 and 1 Hz after a 5-s
moving average is removed, so the slower rhythm of the lane turns does not count as surging. Arrival times are bag receive times
mapped to simulation time through /clock, so a lag includes filter, bridge and transport
delay: the quantity ArduPilot's VISO_DELAY_MS parameter is meant to hold.

Runs inside the container (needs rosbag2_py):
    python3 tools/eval_speed_tracking.py bags/m2_baseline
    python3 tools/eval_speed_tracking.py bags/h1_collapse_flight2 --window START END
"""

import argparse
import math

import numpy as np

CLOCK_TOPIC = '/clock'
TRUTH_TOPIC = '/sim/ground_truth/odom'
FILTERED_TOPIC = '/odometry/filtered'
VISION_TOPIC = '/mavros/vision_speed/speed_twist_cov'
AP_VEL_TOPIC = '/mavros/local_position/velocity_local'
CMD_TOPIC = '/mavros/setpoint_velocity/cmd_vel'
RADAR_TOPIC = '/radar/ego_velocity'

DT = 0.01            # analysis grid, s
MOVING_MPS = 0.20    # 1-s true speed above this counts as moving
LAG_MIN_S = -0.20    # a negative best lag means the clocks disagree: reported, not hidden
LAG_MAX_S = 1.00


def yaw_from_quaternion(x, y, z, w):
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def body_to_world(vx, vy, yaw):
    """Rotate a horizontal body-frame velocity into the world frame (as vio_bridge_node does)."""
    c, s = math.cos(yaw), math.sin(yaw)
    return c * vx - s * vy, s * vx + c * vy


def wall_to_sim(t_wall, clock_pairs):
    """Map bag receive times (wall clock, s) to simulation time through recorded /clock pairs."""
    pairs = np.asarray(sorted(clock_pairs), dtype=float)
    return np.interp(np.asarray(t_wall, dtype=float), pairs[:, 0], pairs[:, 1])


def speed_from_positions(t, x, y):
    """Horizontal speed from positions sampled at times t (central differences)."""
    t = np.asarray(t, dtype=float)
    keep = np.concatenate(([True], np.diff(t) > 1e-6))
    t, x, y = t[keep], np.asarray(x, dtype=float)[keep], np.asarray(y, dtype=float)[keep]
    vx = np.gradient(x, t)
    vy = np.gradient(y, t)
    return t, np.hypot(vx, vy)


def resample(t, v, grid):
    order = np.argsort(t)
    return np.interp(grid, np.asarray(t, dtype=float)[order], np.asarray(v, dtype=float)[order])


def moving_average(v, seconds, dt=DT):
    n = max(1, int(round(seconds / dt)))
    if n == 1:
        return np.asarray(v, dtype=float)
    kernel = np.ones(n) / n
    return np.convolve(v, kernel, mode='same')


def moving_window(grid, speed_1s, threshold=MOVING_MPS):
    """First and last grid time where the 1-s true speed exceeds the threshold."""
    idx = np.nonzero(speed_1s > threshold)[0]
    if idx.size == 0:
        return None
    return float(grid[idx[0]]), float(grid[idx[-1]])


def dominant_period(v, dt=DT, fmin=0.15, fmax=1.0, detrend_s=5.0):
    """Period (s) of the strongest oscillation in v between fmin and fmax Hz, after removing
    a detrend_s moving average (the lane-turn rhythm is slower than the surge)."""
    v = np.asarray(v, dtype=float)
    if v.size < 4:
        return None
    if detrend_s:
        v = v - moving_average(v, detrend_s, dt)
    spec = np.abs(np.fft.rfft(v - v.mean()))
    freq = np.fft.rfftfreq(v.size, dt)
    band = (freq >= fmin) & (freq <= fmax)
    if not band.any():
        return None
    f = freq[band][np.argmax(spec[band])]
    return 1.0 / f if f > 0 else None


def best_lag(ref, est, dt=DT, lag_min=LAG_MIN_S, lag_max=LAG_MAX_S):
    """Shift (s) of est behind ref that maximises their correlation; returns (lag, r)."""
    ref = np.asarray(ref, dtype=float)
    est = np.asarray(est, dtype=float)
    best = (None, -2.0)
    for k in range(int(round(lag_min / dt)), int(round(lag_max / dt)) + 1):
        if k >= 0:
            a, b = ref[:ref.size - k], est[k:]
        else:
            a, b = ref[-k:], est[:est.size + k]
        if a.size < 10 or a.std() == 0 or b.std() == 0:
            continue
        r = float(np.corrcoef(a, b)[0, 1])
        if r > best[1]:
            best = (k * dt, r)
    return best


def path_length(x, y):
    return float(np.sum(np.hypot(np.diff(x), np.diff(y))))


def analyze(series, window_sim=None, above=0.75):
    """series: dict with
         'clock'    [(t_wall, t_sim)]
         'truth'    [(t_sim, x, y)]
         'truth_twist' [(t_sim, vx, vy)]                          (optional)
         'radar'    [(t_wall, vx, vy)]                            (optional, body frame)
         'filtered' [(t_wall, t_sim_stamp, vx_world, vy_world)]   (optional)
         'vision'   [(t_wall, vx, vy)]                            (optional)
         'ap_vel'   [(t_wall, vx, vy)]                            (optional)
         'cmd'      [(t_wall, vx, vy)]                            (optional)
       window_sim: (start, end) in simulation time, or None to use the moving window."""
    truth = sorted(series['truth'])
    if len(truth) < 10:
        raise ValueError('too few ground-truth samples')
    tt = np.array([p[0] for p in truth])
    tx = np.array([p[1] for p in truth])
    ty = np.array([p[2] for p in truth])
    ts, sp = speed_from_positions(tt, tx, ty)
    grid = np.arange(ts[0], ts[-1], DT)
    true_speed = resample(ts, sp, grid)
    true_1s = moving_average(true_speed, 1.0)

    if window_sim is None:
        window_sim = moving_window(grid, true_1s)
        if window_sim is None:
            raise ValueError('the drone never moved faster than %.2f m/s' % MOVING_MPS)
    a, b = window_sim
    inw = (grid >= a) & (grid <= b)
    out = {
        'window_sim': (a, b),
        'duration_s': b - a,
        'true_peak_1s': float(true_1s[inw].max()),
        'true_peak_02s': float(moving_average(true_speed, 0.2)[inw].max()),
        'true_median': float(np.median(true_1s[inw])),
        'true_share_above': float(np.mean(true_1s[inw] > above)),
        'above': above,
        'surge_period_s': dominant_period(true_speed[inw]),
    }
    pw = (tt >= a) & (tt <= b)
    out['path_m'] = path_length(tx[pw], ty[pw])

    clock = series.get('clock') or []
    est = {}
    if clock:
        for key in ('radar', 'filtered', 'vision', 'ap_vel', 'cmd'):
            rows = series.get(key) or []
            if len(rows) < 10:
                continue
            t_sim = wall_to_sim([r[0] for r in rows], clock)
            speed = np.hypot([r[-2] for r in rows], [r[-1] for r in rows])
            est[key] = (t_sim, speed)
    if 'cmd' in est:
        t_sim, speed = est.pop('cmd')
        cw = (t_sim >= a) & (t_sim <= b)
        if cw.any():
            out['cmd_max'] = float(speed[cw].max())
            out['cmd_median'] = float(np.median(speed[cw]))
    for key, (t_sim, speed) in est.items():
        s = resample(t_sim, speed, grid)
        lag, r = best_lag(true_speed[inw], s[inw])
        out[key] = {'lag_s': lag, 'r': r, 'peak_1s': float(moving_average(s, 1.0)[inw].max())}
    rows = series.get('truth_twist') or []
    if len(rows) >= 10:
        s = resample([r[0] for r in rows], np.hypot([r[1] for r in rows], [r[2] for r in rows]), grid)
        lag, r = best_lag(true_speed[inw], s[inw])
        out['truth_twist'] = {'lag_s': lag, 'r': r}
    rows = series.get('filtered') or []
    if len(rows) >= 10:
        s = resample([r[1] for r in rows], np.hypot([r[2] for r in rows], [r[3] for r in rows]), grid)
        lag, r = best_lag(true_speed[inw], s[inw])
        out['filtered_stamp'] = {'lag_s': lag, 'r': r}
    return out


def fmt_lag(d):
    if d is None or d.get('lag_s') is None:
        return 'not found'
    return f"{d['lag_s'] * 1000:.0f} ms (r = {d['r']:.3f})"


def print_report(name, res):
    a, b = res['window_sim']
    print(f'== {name}')
    print(f'moving window (sim time): {a:.1f} -> {b:.1f} s ({res["duration_s"]:.1f} s); '
          f'true path {res["path_m"]:.1f} m')
    if 'cmd_max' in res:
        print(f'commanded speed: max {res["cmd_max"]:.2f} m/s, median {res["cmd_median"]:.2f} m/s')
    else:
        print(f'commanded speed: {CMD_TOPIC} not recorded')
    print(f'true speed: peak {res["true_peak_1s"]:.2f} m/s over 1 s, {res["true_peak_02s"]:.2f} m/s '
          f'over 0.2 s; median {res["true_median"]:.2f} m/s; above {res["above"]:.2f} m/s for '
          f'{100 * res["true_share_above"]:.0f} % of the window')
    p = res['surge_period_s']
    print(f'dominant surge period: {p:.1f} s' if p else 'dominant surge period: none found')
    labels = (('truth_twist', f'twist in {TRUTH_TOPIC} (header stamp)'),
              ('radar', f'{RADAR_TOPIC} (arrival)'),
              ('filtered', f'{FILTERED_TOPIC} (arrival)'),
              ('filtered_stamp', f'{FILTERED_TOPIC} (header stamp)'),
              ('vision', f'{VISION_TOPIC} (arrival)'),
              ('ap_vel', f'{AP_VEL_TOPIC} (arrival)'))
    for key, label in labels:
        if key in res:
            extra = f'; its peak 1-s speed {res[key]["peak_1s"]:.2f} m/s' if 'peak_1s' in res[key] else ''
            print(f'lag behind truth, {label}: {fmt_lag(res[key])}{extra}')
        else:
            print(f'lag behind truth, {label}: not recorded')
    print()


def stamp_s(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def read_bag(uri):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=uri, storage_id='sqlite3'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    wanted = (CLOCK_TOPIC, TRUTH_TOPIC, RADAR_TOPIC, FILTERED_TOPIC, VISION_TOPIC, AP_VEL_TOPIC,
              CMD_TOPIC)
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types() if t.name in wanted}
    series = {'clock': [], 'truth': [], 'truth_twist': [], 'radar': [], 'filtered': [],
              'vision': [], 'ap_vel': [], 'cmd': []}
    while reader.has_next():
        topic, data, t_bag = reader.read_next()
        if topic not in types:
            continue
        t_wall = t_bag * 1e-9
        if topic == CLOCK_TOPIC:
            m = deserialize_message(data, types[topic])
            series['clock'].append((t_wall, stamp_s(m.clock)))
        elif topic == TRUTH_TOPIC:
            m = deserialize_message(data, types[topic])
            p = m.pose.pose.position
            t = stamp_s(m.header.stamp)
            series['truth'].append((t, p.x, p.y))
            v = m.twist.twist.linear
            series['truth_twist'].append((t, v.x, v.y))
        elif topic == FILTERED_TOPIC:
            m = deserialize_message(data, types[topic])
            q = m.pose.pose.orientation
            vx, vy = body_to_world(m.twist.twist.linear.x, m.twist.twist.linear.y,
                                   yaw_from_quaternion(q.x, q.y, q.z, q.w))
            series['filtered'].append((t_wall, stamp_s(m.header.stamp), vx, vy))
        elif topic == RADAR_TOPIC:
            m = deserialize_message(data, types[topic])
            v = m.twist.twist.linear
            series['radar'].append((t_wall, v.x, v.y))
        elif topic == VISION_TOPIC:
            m = deserialize_message(data, types[topic])
            v = m.twist.twist.linear
            series['vision'].append((t_wall, v.x, v.y))
        elif topic in (AP_VEL_TOPIC, CMD_TOPIC):
            m = deserialize_message(data, types[topic])
            v = m.twist.linear
            series['ap_vel' if topic == AP_VEL_TOPIC else 'cmd'].append((t_wall, v.x, v.y))
    return series


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('bags', nargs='+')
    ap.add_argument('--window', nargs=2, type=float, metavar=('START', 'END'),
                    help='wall-clock epoch seconds (as in eval_detections.py); default: the moving window')
    ap.add_argument('--above', type=float, default=0.75, help='speed threshold for the share (m/s)')
    args = ap.parse_args()
    for bag in args.bags:
        series = read_bag(bag)
        window = None
        if args.window:
            if not series['clock']:
                raise SystemExit(f'{bag}: --window needs {CLOCK_TOPIC} in the bag')
            window = tuple(float(t) for t in wall_to_sim(args.window, series['clock']))
        print_report(bag, analyze(series, window_sim=window, above=args.above))


if __name__ == '__main__':
    main()
