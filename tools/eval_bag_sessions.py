# tools/eval_bag_sessions.py
"""Read-only audit of rosbag2 sqlite3 bags.

Splits each bag into sessions wherever the split topic (default /odometry/filtered)
goes silent for longer than --gap seconds, then reports for every session:
wall-clock span, real-time factor, and per topic the message count, active span,
per-second rate (median / max) and the topic's own active segments.

Real-time factor = elapsed sim time / elapsed wall time. Sim time comes from /clock
if the bag has it, otherwise from the header stamps of the split topic. Wall time is
the recorder's receive timestamp.

Pure standard library (no ROS needed); runs on the HELIOS host with python3.
The .db3 files are opened with mode=ro&immutable=1, so nothing is written.

usage: python3 -I tools/eval_bag_sessions.py BAG_DIR [BAG_DIR ...] [--gap 5] [--split-topic T]
"""

import argparse
import glob
import os
import sqlite3
import statistics
import struct
import sys
import time
import urllib.parse

CLOCK_TOPIC = '/clock'
RTF_WINDOW_S = 10.0
ONE_DAY_S = 86400.0


def open_ro(path):
    uri = 'file:' + urllib.parse.quote(os.path.abspath(path)) + '?mode=ro&immutable=1'
    return sqlite3.connect(uri, uri=True)


def db_files(bag):
    if os.path.isfile(bag):
        return [bag]
    files = sorted(glob.glob(os.path.join(bag, '*.db3')))
    if not files:
        other = sorted(os.listdir(bag)) if os.path.isdir(bag) else []
        raise SystemExit(f'{bag}: no .db3 files (found: {other or "nothing"}). '
                         'Compressed or mcap bags are not supported by this script.')
    return files


def parse_stamp(head):
    """sec + nanosec of the first builtin_interfaces/Time in a CDR message.

    Bytes 0-3 are the CDR encapsulation header; byte 1 is 0x01 for little-endian.
    For any message that starts with std_msgs/Header (or rosgraph_msgs/Clock) the
    stamp is the first field: int32 sec, uint32 nanosec.
    """
    if head is None or len(head) < 12:
        return None
    fmt = '<iI' if head[1] == 1 else '>iI'
    sec, nsec = struct.unpack(fmt, bytes(head[4:12]))
    return sec + nsec * 1e-9


def load(bag, split_topic):
    topics = {}
    times = {}
    stamps = {}
    for path in db_files(bag):
        con = open_ro(path)
        try:
            local = {}
            for tid, name, typ in con.execute('SELECT id, name, type FROM topics'):
                local[tid] = name
                topics[name] = typ
                times.setdefault(name, [])
            for tid, ts in con.execute('SELECT topic_id, timestamp FROM messages'):
                times[local[tid]].append(ts * 1e-9)
            for tid, name in local.items():
                if name in (CLOCK_TOPIC, split_topic):
                    rows = con.execute('SELECT timestamp, substr(data, 1, 12) FROM messages '
                                       'WHERE topic_id = ?', (tid,))
                    lst = stamps.setdefault(name, [])
                    for ts, head in rows:
                        s = parse_stamp(head)
                        if s is not None:
                            lst.append((ts * 1e-9, s))
        finally:
            con.close()
    for name in times:
        times[name].sort()
    for name in stamps:
        stamps[name].sort()
    return topics, times, stamps


def segments(ts, gap):
    """[(start, end, count)] runs of timestamps with no silence longer than gap."""
    out = []
    if not ts:
        return out
    start = prev = ts[0]
    n = 1
    for t in ts[1:]:
        if t - prev > gap:
            out.append((start, prev, n))
            start, n = t, 0
        prev = t
        n += 1
    out.append((start, prev, n))
    return out


def per_second(ts):
    if len(ts) < 2:
        return (float(len(ts)), float(len(ts)))
    t0 = ts[0]
    bins = [0] * (int(ts[-1] - t0) + 1)
    for t in ts:
        bins[int(t - t0)] += 1
    if len(bins) > 2:
        bins = bins[1:-1]  # drop the partial first and last second
    return (float(statistics.median(bins)), float(max(bins)))


def rtf(pairs):
    """Real-time factor from (wall, sim) pairs. Returns (overall, median_window, min_window, note)."""
    if len(pairs) < 2:
        return None, None, None, 'too few stamped messages'
    wall_like = sum(1 for w, s in pairs if abs(w - s) < ONE_DAY_S) > len(pairs) / 2
    if wall_like:
        return None, None, None, 'stamps are wall-clock time, so the real-time factor cannot be read from them'
    if pairs[-1][1] == pairs[0][1]:
        return None, None, None, 'stamps do not advance (unstamped messages?)'
    back = sum(1 for (w1, s1), (w2, s2) in zip(pairs, pairs[1:]) if s2 < s1)
    dw = pairs[-1][0] - pairs[0][0]
    ds = pairs[-1][1] - pairs[0][1]
    overall = ds / dw if dw > 0 else None
    windows = []
    i = 0
    for j in range(len(pairs)):
        while pairs[j][0] - pairs[i][0] > RTF_WINDOW_S:
            i += 1
        if pairs[j][0] - pairs[i][0] >= RTF_WINDOW_S * 0.9 and j > i:
            w = pairs[j][0] - pairs[i][0]
            windows.append((pairs[j][1] - pairs[i][1]) / w)
    # windows overlap; thin them to one per window length
    step = max(1, len(windows) // max(1, int(dw / RTF_WINDOW_S)))
    windows = windows[::step]
    note = f'{back} backward sim-time jumps' if back else ''
    if not windows:
        return overall, None, None, (note + '; ' if note else '') + 'session shorter than one window'
    return overall, statistics.median(windows), min(windows), note


def clock(t):
    return time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t))


def fmt(x, nd=2):
    return '-' if x is None else f'{x:.{nd}f}'


def report(bag, gap, split_topic):
    topics, times, stamps = load(bag, split_topic)
    total = sum(len(v) for v in times.values())
    print(f'=== {bag}  ({len(db_files(bag))} db3 file(s), {len(topics)} topics, {total} messages)')
    empty = sorted(n for n in times if not times[n])
    if empty:
        print('  recorded but with no messages: ' + ', '.join(f'{n} ({topics[n]})' for n in empty))
    if not times.get(split_topic):
        print(f'  no messages on {split_topic}: the whole bag is treated as one session')
        all_ts = sorted(t for v in times.values() for t in v)
        sessions = [(all_ts[0], all_ts[-1], len(all_ts))] if all_ts else []
    else:
        sessions = segments(times[split_topic], gap)
    rtf_source = CLOCK_TOPIC if stamps.get(CLOCK_TOPIC) else split_topic
    width = max([len(n) for n in times] + [5])
    prev_end = None
    covered = {name: 0 for name in times}
    for k, (a, b, _) in enumerate(sessions, 1):
        if prev_end is not None:
            print(f'--- gap {a - prev_end:.1f} s')
        prev_end = b
        lo, hi = a - 1.0, b + 1.0
        pairs = [p for p in stamps.get(rtf_source, []) if lo <= p[0] <= hi]
        overall, med, low, note = rtf(pairs)
        line = (f'session {k}: {clock(a)} -> {clock(b)}  ({b - a:.1f} s wall)  '
                f'RTF {fmt(overall)} from {rtf_source}')
        if med is not None:
            line += f' | {RTF_WINDOW_S:.0f}-s windows: median {fmt(med)}, min {fmt(low)}'
        if note:
            line += f' | {note}'
        print(line)
        print(f'  {"topic".ljust(width)}  {"count":>7}  {"span_s":>7}  {"med/s":>6}  {"max/s":>6}  segments (gap > {gap:g} s)')
        for name in sorted(times):
            ts = [t for t in times[name] if lo <= t <= hi]
            covered[name] += len(ts)
            if not ts:
                continue
            med_r, max_r = per_second(ts)
            segs = segments(ts, gap)
            seg_txt = f'{len(segs)} [' + ', '.join(f'{e - s:.1f}' for s, e, _ in segs[:6])
            seg_txt += ', ...]' if len(segs) > 6 else ']'
            print(f'  {name.ljust(width)}  {len(ts):>7}  {ts[-1] - ts[0]:>7.1f}  {med_r:>6.0f}  {max_r:>6.0f}  {seg_txt}')
    outside = {n: len(times[n]) - covered[n] for n in times if len(times[n]) > covered[n]}
    if outside:
        print('  messages outside every session: ' + ', '.join(f'{n} {c}' for n, c in sorted(outside.items())))
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('bags', nargs='+', help='bag directories (or single .db3 files)')
    ap.add_argument('--gap', type=float, default=5.0, help='silence (s) that ends a session (default 5)')
    ap.add_argument('--split-topic', default='/odometry/filtered', help='topic used to find sessions')
    args = ap.parse_args()
    for bag in args.bags:
        report(bag, args.gap, args.split_topic)


if __name__ == '__main__':
    sys.exit(main())
