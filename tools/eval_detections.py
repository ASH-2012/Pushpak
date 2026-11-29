# tools/eval_detections.py
"""Read-only: survivor detections in a bag, per session, matched to the world's victims.

For every session (a stretch of /odometry/filtered with no silence longer than --gap s)
it prints, per true victim, how many /detections/survivor messages matched it and the
first and latest fix (position, confidence, error to truth). A detection farther than
--match-radius from every victim is listed as unmatched (a possible false alarm).

Victim truth comes from the world file: every <model> whose name starts with "victim",
x and y from its <pose>. Positions are compared in the odom frame as recorded, which
assumes the drone starts at the world origin with zero yaw (true for the spawn in
sitl_bringup.launch.py).

With --crops DIR (one bag only) it also reads the perception crops in DIR
(survivor_<stamp_ns>_<n>.jpg), finds the drone's true position at each crop's image stamp
from /sim/ground_truth/odom, assigns the crop to the nearest victim, and says whether that
crop's detection was published (a /detections/survivor message carries the same image stamp).
perception_node saves the crop first and skips publishing when odometry is stale, so
crops minus published = detections dropped for stale odometry. Crops whose stamp falls
outside the bag's ground-truth time are listed by time range: they belong to another
flight, or to a part of this one that was not recorded.

With --track it also prints, per session, where the drone truly flew (/sim/ground_truth/odom):
the track's extent and length, and for each victim the closest approach and the time spent
within 1.0 m of it. This tells a missed victim (flown over, not seen) from an unvisited one.

Runs inside the container (needs rosbag2_py and the drone_interfaces message):
  python3 /workspace/tools/eval_detections.py BAG [BAG ...] [--world SDF] [--gap 5] [--match-radius 2.0]
  python3 /workspace/tools/eval_detections.py BAG --crops CROP_DIR
  python3 /workspace/tools/eval_detections.py BAG [BAG ...] --track
  ... --window START END   only messages recorded between these wall-clock epoch seconds
                           (take them from the [INFO] [epoch] stamps in the launch log)
"""

import argparse
import bisect
import math
import os
import re
import time
import xml.etree.ElementTree as ET

DEFAULT_WORLD = '/workspace/src/drone_description/worlds/swarm.sdf'
DET_TOPIC = '/detections/survivor'
ODOM_TOPIC = '/odometry/filtered'
GT_TOPIC = '/sim/ground_truth/odom'
CROP_RE = re.compile(r'survivor_(\d+)_(\d+)\.jpg$')
GT_MAX_DT_S = 0.5
STAMP_MATCH_S = 1e-3
NEAR_M = 1.0


def victims_from_sdf(path):
    root = ET.parse(path).getroot()
    out = []
    for model in root.iter('model'):
        name = model.get('name', '')
        if not name.startswith('victim'):
            continue
        pose = model.find('pose')
        vals = [float(v) for v in (pose.text.split() if pose is not None and pose.text else [])]
        if len(vals) < 2:
            raise SystemExit(f'{path}: model {name} has no usable <pose>')
        out.append((name, vals[0], vals[1]))
    if not out:
        raise SystemExit(f'{path}: no model named victim*')
    return sorted(out)


def sessions_from_times(ts, gap):
    if not ts:
        return []
    out = []
    start = prev = ts[0]
    for t in ts[1:]:
        if t - prev > gap:
            out.append((start, prev))
            start = t
        prev = t
    out.append((start, prev))
    return out


def match(dets, victims, radius):
    """dets: [(t, x, y, conf)] -> ({victim: [det, ...]}, [unmatched det, ...])."""
    per = {v[0]: [] for v in victims}
    unmatched = []
    for d in dets:
        best = min(victims, key=lambda v: math.hypot(d[1] - v[1], d[2] - v[2]))
        if math.hypot(d[1] - best[1], d[2] - best[2]) <= radius:
            per[best[0]].append(d)
        else:
            unmatched.append(d)
    return per, unmatched


def describe(d, v):
    err = math.hypot(d[1] - v[1], d[2] - v[2])
    return f'({d[1]:+.2f}, {d[2]:+.2f}) conf {d[3] * 100:.0f}% err {err:.2f} m'


def clock(t):
    return time.strftime('%H:%M:%S %Z', time.localtime(t))


def crops_report(crop_dir, gt, det_stamps, victims, radius, window=None):
    """gt: [(sim_t, x, y, rec_t)]; det_stamps: sorted header stamps of published detections.
    With window=(start, end), crops whose pose was recorded outside it are counted, not scored."""
    files = sorted(f for f in os.listdir(crop_dir) if CROP_RE.match(f))
    gt = sorted(gt)
    print(f'=== crops in {crop_dir}: {len(files)} files')
    if not files:
        return
    if not gt:
        print(f'  no {GT_TOPIC} in the bag: cannot place the crops')
        return
    gt_t = [g[0] for g in gt]
    per = {v[0]: {'crops': 0, 'published': 0, 'dist': []} for v in victims}
    far, unplaced, outside_window = [], [], 0
    for f in files:
        t = int(CROP_RE.match(f).group(1)) * 1e-9
        i = bisect.bisect_left(gt_t, t)
        cand = [j for j in (i - 1, i) if 0 <= j < len(gt)]
        j = min(cand, key=lambda k: abs(gt_t[k] - t))
        if abs(gt_t[j] - t) > GT_MAX_DT_S:
            unplaced.append(t)
            continue
        if window is not None and not (window[0] <= gt[j][3] <= window[1]):
            outside_window += 1
            continue
        gx, gy = gt[j][1], gt[j][2]
        k = bisect.bisect_left(det_stamps, t - STAMP_MATCH_S)
        published = k < len(det_stamps) and abs(det_stamps[k] - t) <= STAMP_MATCH_S
        best = min(victims, key=lambda v: math.hypot(gx - v[1], gy - v[2]))
        d = math.hypot(gx - best[1], gy - best[2])
        if d <= radius:
            per[best[0]]['crops'] += 1
            per[best[0]]['published'] += int(published)
            per[best[0]]['dist'].append(d)
        else:
            far.append((f, gx, gy, d, published))
    for name, vx, vy in victims:
        r = per[name]
        if r['crops']:
            print(f'  {name} ({vx:+.2f}, {vy:+.2f}): {r["crops"]} crops, {r["published"]} published, '
                  f'{r["crops"] - r["published"]} dropped | drone {min(r["dist"]):.2f}-{max(r["dist"]):.2f} m from it')
        else:
            print(f'  {name} ({vx:+.2f}, {vy:+.2f}): no crops')
    if far:
        print(f'  crops with no victim within {radius:g} m of the drone: {len(far)}')
        for f, gx, gy, d, pub in far[:10]:
            print(f'    {f}: drone at ({gx:+.2f}, {gy:+.2f}), nearest victim {d:.2f} m, published {pub}')
    if outside_window:
        print(f'  crops outside the window (not scored): {outside_window}')
    if unplaced:
        lo, hi = gt_t[0], gt_t[-1]
        before = [t for t in unplaced if t < lo]
        after = [t for t in unplaced if t > hi]
        inside = [t for t in unplaced if lo <= t <= hi]
        print(f'  crops with no ground-truth pose within {GT_MAX_DT_S} s: {len(unplaced)} '
              f'(bag ground truth covers sim time {lo:.1f}-{hi:.1f} s)')
        for label, ts in (('before it', before), ('after it', after), ('inside it, in a gap', inside)):
            if ts:
                print(f'    {len(ts)} {label}: sim time {min(ts):.1f}-{max(ts):.1f} s')
    print()


def track_report(sessions, gt, victims, near=NEAR_M):
    """gt: [(sim_t, x, y, rec_t)] sorted by rec_t. Per session: extent, length, closest approach."""
    print('--- true track (from ' + GT_TOPIC + ')')
    if not gt:
        print(f'  no {GT_TOPIC} in the bag')
        return
    for k, (a, b) in enumerate(sessions, 1):
        pts = [g for g in gt if a - 1.0 <= g[3] <= b + 1.0]
        if len(pts) < 2:
            print(f'  session {k}: no ground truth')
            continue
        xs = [p[1] for p in pts]
        ys = [p[2] for p in pts]
        length = sum(math.hypot(q[1] - p[1], q[2] - p[2]) for p, q in zip(pts, pts[1:]))
        print(f'  session {k}: x {min(xs):+.2f}..{max(xs):+.2f}, y {min(ys):+.2f}..{max(ys):+.2f}, '
              f'path {length:.1f} m over {pts[-1][0] - pts[0][0]:.1f} s sim')
        for name, vx, vy in victims:
            dists = [math.hypot(p[1] - vx, p[2] - vy) for p in pts]
            near_t = sum(q[0] - p[0] for p, q, d in zip(pts, pts[1:], dists)
                         if d <= near and 0 < q[0] - p[0] < 1.0)
            print(f'    {name}: closest {min(dists):.2f} m, {near_t:.1f} s sim within {near:g} m')
    print()


def report(name, odom_times, dets, recorded, victims, gap, radius):
    print(f'=== {name}')
    if not recorded:
        print(f'  {DET_TOPIC} was NOT recorded in this bag: it cannot show detections or their absence')
    sessions = sessions_from_times(sorted(odom_times), gap)
    if not sessions and dets:
        ts = [d[0] for d in dets]
        sessions = [(min(ts), max(ts))]
    if not sessions:
        print('  no odometry and no detections')
        return []
    for k, (a, b) in enumerate(sessions, 1):
        in_s = [d for d in dets if a - 1.0 <= d[0] <= b + 1.0]
        print(f'session {k}: {clock(a)} -> {clock(b)} ({b - a:.1f} s): {len(in_s)} detections')
        per, unmatched = match(in_s, victims, radius)
        for vname, vx, vy in victims:
            lst = per[vname]
            if not lst:
                print(f'  {vname} ({vx:+.2f}, {vy:+.2f}): not detected')
                continue
            v = (vname, vx, vy)
            print(f'  {vname} ({vx:+.2f}, {vy:+.2f}): {len(lst)} | first {describe(lst[0], v)} | '
                  f'latest {describe(lst[-1], v)}')
        if unmatched:
            print(f'  unmatched (> {radius:g} m from every victim): {len(unmatched)}')
            for d in unmatched[:10]:
                print(f'    {clock(d[0])} ({d[1]:+.2f}, {d[2]:+.2f}) conf {d[3] * 100:.0f}%')
    outside = [d for d in dets if not any(a - 1.0 <= d[0] <= b + 1.0 for a, b in sessions)]
    if outside:
        print(f'  detections outside every session: {len(outside)}')
    print()
    return sessions


def stamp_s(header):
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def read_bag(uri, want_gt=False):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=uri, storage_id='sqlite3'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    recorded = DET_TOPIC in types
    det_type = get_message(types[DET_TOPIC]) if recorded else None
    gt_type = get_message(types[GT_TOPIC]) if (want_gt and GT_TOPIC in types) else None
    odom_times, dets, gt = [], [], []
    while reader.has_next():
        topic, data, t_bag = reader.read_next()
        if topic == ODOM_TOPIC:
            odom_times.append(t_bag * 1e-9)
        elif topic == DET_TOPIC:
            m = deserialize_message(data, det_type)
            dets.append((t_bag * 1e-9, m.world_position.x, m.world_position.y, float(m.confidence),
                         stamp_s(m.header)))
        elif gt_type is not None and topic == GT_TOPIC:
            m = deserialize_message(data, gt_type)
            gt.append((stamp_s(m.header), m.pose.pose.position.x, m.pose.pose.position.y, t_bag * 1e-9))
    return odom_times, dets, recorded, sorted(gt, key=lambda g: g[3])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('bags', nargs='+')
    ap.add_argument('--world', default=DEFAULT_WORLD, help=f'world SDF with victim models (default {DEFAULT_WORLD})')
    ap.add_argument('--gap', type=float, default=5.0)
    ap.add_argument('--match-radius', type=float, default=2.0)
    ap.add_argument('--crops', help='perception crop folder for the (single) bag given')
    ap.add_argument('--track', action='store_true', help='print where the drone truly flew, per session')
    ap.add_argument('--window', nargs=2, type=float, metavar=('START', 'END'),
                    help='only use messages recorded between these wall-clock epoch seconds')
    args = ap.parse_args()
    if args.crops and len(args.bags) != 1:
        raise SystemExit('--crops needs exactly one bag')
    victims = victims_from_sdf(args.world)
    print('victims: ' + ', '.join(f'{n} ({x:+.2f}, {y:+.2f})' for n, x, y in victims))
    print()
    for bag in args.bags:
        odom_times, dets, recorded, gt_all = read_bag(bag, want_gt=bool(args.crops or args.track))
        gt = gt_all
        if args.window:
            a, b = args.window
            print(f'window: {clock(a)} -> {clock(b)} ({b - a:.1f} s)')
            odom_times = [t for t in odom_times if a <= t <= b]
            dets = [d for d in dets if a <= d[0] <= b]
            gt = [g for g in gt_all if a <= g[3] <= b]
        det_stamps = sorted(d[4] for d in dets)
        sessions = report(bag, odom_times, dets, recorded, victims, args.gap, args.match_radius)
        if args.track:
            track_report(sessions, gt, victims)
        if args.crops:
            crops_report(args.crops, gt_all, det_stamps, victims, args.match_radius,
                         window=tuple(args.window) if args.window else None)


if __name__ == '__main__':
    main()
