# tools/test_eval_tools.py
"""Tests for tools/eval_bag_sessions.py and tools/eval_detections.py.

No ROS needed: the bags here are small sqlite3 files built in the rosbag2 schema, and the
detection tests call the evaluators' pure functions directly.
"""

import importlib.util
import os
import sqlite3
import struct
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent
SWARM = REPO / 'src' / 'drone_description' / 'worlds' / 'swarm.sdf'
W0 = 1790000000.0  # a wall-clock epoch in Sep 2026


def load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ebs = load('eval_bag_sessions')
ed = load('eval_detections')


def cdr_stamp(t, little=True):
    sec = int(t)
    nsec = int(round((t - sec) * 1e9)) % 1_000_000_000
    head = b'\x00\x01\x00\x00' if little else b'\x00\x00\x00\x00'
    return head + struct.pack('<iI' if little else '>iI', sec, nsec) + b'\x00' * 8


def make_bag(path, sessions, extra_topics=()):
    """sessions: [(wall_start, duration_s, odom_hz, rtf, n_detections)]."""
    path.mkdir()
    con = sqlite3.connect(path / f'{path.name}_0.db3')
    con.execute('CREATE TABLE topics(id INTEGER PRIMARY KEY, name TEXT NOT NULL, type TEXT NOT NULL, '
                'serialization_format TEXT NOT NULL, offered_qos_profiles TEXT NOT NULL)')
    con.execute('CREATE TABLE messages(id INTEGER PRIMARY KEY, topic_id INTEGER NOT NULL, '
                'timestamp INTEGER NOT NULL, data BLOB NOT NULL)')
    names = [('/odometry/filtered', 'nav_msgs/msg/Odometry'),
             ('/detections/survivor', 'drone_interfaces/msg/SurvivorDetection')] + list(extra_topics)
    for i, (name, typ) in enumerate(names, 1):
        con.execute('INSERT INTO topics VALUES (?, ?, ?, ?, ?)', (i, name, typ, 'cdr', ''))
    rows = []
    for w0, dur, hz, rtf, n_det in sessions:
        k = 0
        while k / hz < dur:
            rows.append((1, int((w0 + k / hz) * 1e9), cdr_stamp((k / hz) * rtf)))
            k += 1
        for j in range(n_det):
            rows.append((2, int((w0 + 1 + j) * 1e9), cdr_stamp(0.0)))
    con.executemany('INSERT INTO messages(topic_id, timestamp, data) VALUES (?, ?, ?)', rows)
    con.commit()
    con.close()
    return path


# ---------------------------------------------------------------- eval_bag_sessions

def test_parse_stamp_both_byte_orders():
    assert abs(ebs.parse_stamp(cdr_stamp(12.5)) - 12.5) < 1e-9
    assert abs(ebs.parse_stamp(cdr_stamp(12.5, little=False)) - 12.5) < 1e-9
    assert ebs.parse_stamp(b'\x00\x01') is None


def test_sessions_gaps_counts_and_rtf(tmp_path, capsys):
    bag = make_bag(tmp_path / 'r1_like', [(W0, 60, 50, 1.0, 30), (W0 + 60 + 600, 60, 37, 0.75, 40)])
    ebs.report(str(bag), 5.0, '/odometry/filtered')
    out = capsys.readouterr().out
    assert 'session 2' in out and 'session 3' not in out
    assert '--- gap 600.' in out
    second = out.split('session 2')[1]
    assert 'RTF 0.75 from /odometry/filtered' in second
    assert '/detections/survivor' in second and '     40 ' in second


def test_empty_topic_is_listed(tmp_path, capsys):
    bag = make_bag(tmp_path / 'bare', [(W0, 20, 50, 1.0, 0)])
    ebs.report(str(bag), 5.0, '/odometry/filtered')
    out = capsys.readouterr().out
    assert 'recorded but with no messages: /detections/survivor' in out


def test_bag_files_stay_untouched(tmp_path):
    bag = make_bag(tmp_path / 'ro', [(W0, 10, 50, 1.0, 1)])
    db = next(bag.glob('*.db3'))
    before = (db.stat().st_mtime_ns, db.read_bytes())
    os.chmod(db, 0o444)
    ebs.load(str(bag), '/odometry/filtered')
    assert (db.stat().st_mtime_ns, db.read_bytes()) == before


def test_rtf_rejects_wall_clock_stamps():
    pairs = [(W0 + i, W0 + i) for i in range(100)]
    overall, med, low, note = ebs.rtf(pairs)
    assert overall is None and 'wall-clock' in note


# ---------------------------------------------------------------- eval_detections

def test_victims_from_swarm_world():
    assert ed.victims_from_sdf(str(SWARM)) == [
        ('victim_01', 0.35, 0.15), ('victim_02', -1.5, 1.8), ('victim_03', 2.2, -1.6)]


def test_match_separates_false_alarms():
    victims = ed.victims_from_sdf(str(SWARM))
    dets = [(W0, 0.4, 0.2, 0.8, 1.0), (W0 + 1, 3.8, 3.3, 0.45, 2.0)]
    per, unmatched = ed.match(dets, victims, 2.0)
    assert len(per['victim_01']) == 1 and len(unmatched) == 1


def synthetic_ground_truth():
    """(sim_t, x, y, wall_t): sweep from victim_01 to victim_03 in 100 s, then hover far away."""
    gt = [(10.0 + i * 0.1, 0.35 + 1.85 * i / 1000, 0.15 - 1.75 * i / 1000, W0 + i * 0.1) for i in range(1000)]
    gt += [(110.0 + i * 0.1, 4.5, 3.2, W0 + 100 + i * 0.1) for i in range(1000)]
    return gt


def write_crops(folder, sim_times):
    folder.mkdir()
    for n, t in enumerate(sim_times, 1):
        (folder / f'survivor_{int(round(t * 1e9))}_{n}.jpg').write_bytes(b'')
    (folder / 'notes.txt').write_bytes(b'')


def test_crops_placed_published_dropped_and_before(tmp_path, capsys):
    victims = ed.victims_from_sdf(str(SWARM))
    crops = tmp_path / 'crops'
    write_crops(crops, [10.5, 11.0, 109.0, 2.0, 3.0])  # two at victim_01, one at victim_03, two before
    ed.crops_report(str(crops), synthetic_ground_truth(), [10.5, 109.0], victims, 2.0)
    out = capsys.readouterr().out
    assert 'victim_01 (+0.35, +0.15): 2 crops, 1 published, 1 dropped' in out
    assert 'victim_03 (+2.20, -1.60): 1 crops, 1 published, 0 dropped' in out
    assert '2 before it' in out


def test_crops_outside_window_are_not_scored(tmp_path, capsys):
    victims = ed.victims_from_sdf(str(SWARM))
    crops = tmp_path / 'crops'
    write_crops(crops, [10.5, 150.0, 160.0])  # one in the search, two in the hover
    ed.crops_report(str(crops), synthetic_ground_truth(), [10.5, 150.0, 160.0], victims, 2.0,
                    window=(W0, W0 + 100))
    out = capsys.readouterr().out
    assert 'crops outside the window (not scored): 2' in out
    assert 'no victim within' not in out


def test_track_closest_approach(capsys):
    victims = ed.victims_from_sdf(str(SWARM))
    gt = sorted(synthetic_ground_truth(), key=lambda g: g[3])
    ed.track_report([(W0, W0 + 100)], [g for g in gt if g[3] <= W0 + 100], victims)
    out = capsys.readouterr().out
    assert 'victim_01: closest 0.00 m' in out
    assert 'victim_03: closest 0.0' in out
    assert 'victim_02: closest 2.4' in out and '0.0 s sim within 1 m' in out
