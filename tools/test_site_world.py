# tools/test_site_world.py
"""Tests for tools/build_site_world.py: the committed site world, its rules and its geometry."""

import copy
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import build_site_world as b  # noqa: E402


def truth():
    with open(b.TRUTH) as f:
        return json.load(f)


def failures(t, rule):
    return [e for e in b.check(t) if e.startswith(rule + ' ')]


def test_committed_truth_passes_every_rule():
    assert b.check(truth()) == []


def test_committed_sdf_is_exactly_what_the_truth_builds():
    with open(b.OUT) as f:
        assert f.read() == b.build_sdf(truth())


def test_sdf_header_matches_check_world():
    import check_world
    world = ET.parse(b.OUT).getroot().find('world')
    assert world.get('name') == 'empty'
    plugins = {(p.get('filename'), p.get('name')) for p in world.findall('plugin')}
    assert plugins == check_world.REQUIRED_PLUGINS
    names = [m.get('name') for m in world.findall('model')]
    assert names[:2] == ['ground_plane', 'sensor_primer']
    assert len(names) == len(b.all_names(truth())) + 2


def test_eval_tools_read_the_eight_victims():
    import eval_detections
    got = eval_detections.victims_from_sdf(b.OUT)
    want = [(v['name'], v['x'], v['y']) for v in truth()['victims']]
    assert sorted(got) == sorted(want)


def test_tall_box_in_the_low_zone_fails_s2():
    t = truth()
    t['debris'][2]['size'][2] = 0.5
    assert failures(t, 'S2')


def test_pad_clearance_fails_s4():
    t = truth()
    t['debris'][2]['x'], t['debris'][2]['y'] = 0.5, 0.3
    assert failures(t, 'S4')


def test_victims_too_close_fail_s5():
    t = truth()
    t['victims'][3]['x'], t['victims'][3]['y'] = t['victims'][0]['x'] + 1.0, t['victims'][0]['y']
    assert failures(t, 'S5')


def test_low_victim_outside_the_search_box_fails_s5():
    t = truth()
    t['victims'][0]['x'] = t['search_box_b']['x_max'] - 0.2
    assert failures(t, 'S5')


def test_debris_next_to_a_victim_fails_s6_but_its_cover_is_allowed():
    t = truth()
    assert failures(t, 'S6') == []
    v = t['victims'][0]
    t['debris'][3]['x'], t['debris'][3]['y'] = v['x'] + 0.6, v['y']
    assert failures(t, 'S6')


def test_cover_too_far_fails_s6():
    t = truth()
    cover = next(d for d in t['debris'] if d['covers'] == 'victim_02')
    cover['x'] += 2.0
    assert failures(t, 'S6')


def test_decoy_near_a_victim_fails_s7():
    t = truth()
    v = t['victims'][1]
    t['decoys'][0]['x'], t['decoys'][0]['y'] = v['x'] + 1.5, v['y'] + 1.5
    assert failures(t, 'S7')


def test_missing_hazard_type_fails_s8():
    t = truth()
    t['hazards'] = [h for h in t['hazards'] if h['type'] != 'gas_leak']
    assert failures(t, 'S8')


def test_anchor_in_the_low_zone_fails_s10():
    t = truth()
    t['uwb_anchors'][0]['x'], t['uwb_anchors'][0]['y'] = 6.0, 0.0
    assert failures(t, 'S10')


def test_unknown_material_fails_s11():
    t = truth()
    t['rubble'][0]['material'] = 'glass'
    assert failures(t, 'S11')


def test_check_sdf_reports_a_missing_model():
    t = truth()
    sdf = b.build_sdf(t)
    t2 = copy.deepcopy(t)
    t2['debris'].append(dict(t2['debris'][-1], name='debris_extra'))
    assert any(e.startswith('S12') for e in b.check_sdf(sdf, t2))


def test_rect_corners_and_point_in_poly():
    pts = b.rect_corners(1.0, 2.0, 2.0, 1.0, math.pi / 2)
    xs, ys = sorted(p[0] for p in pts), sorted(p[1] for p in pts)
    assert math.isclose(xs[0], 0.5) and math.isclose(xs[-1], 1.5)
    assert math.isclose(ys[0], 1.0) and math.isclose(ys[-1], 3.0)
    assert b.point_in_poly(1.0, 2.9, pts) and not b.point_in_poly(1.6, 2.0, pts)


def test_point_poly_dist_and_convex_intersect():
    sq = b.rect_corners(0.0, 0.0, 2.0, 2.0, 0.0)
    assert b.point_poly_dist(0.5, 0.5, sq) == 0.0
    assert math.isclose(b.point_poly_dist(3.0, 0.0, sq), 2.0)
    far = b.rect_corners(5.0, 0.0, 1.0, 1.0, 0.0)
    near = b.rect_corners(1.4, 0.0, 1.0, 1.0, math.pi / 4)
    assert not b.convex_intersect(sq, far)
    assert b.convex_intersect(sq, near)


def test_wire_pose_points_from_start_to_end():
    cx, cy, length, yaw = b.wire_pose({'from': [0.0, 0.0], 'to': [-3.0, 4.0]})
    assert (cx, cy, length) == (-1.5, 2.0, 5.0)
    assert math.isclose(yaw, math.atan2(4.0, -3.0))


def _brain_params(path):
    """{key: value text} under pushpak_brain: ros__parameters in a params YAML."""
    out, inside = {}, False
    with open(path) as f:
        for line in f:
            if re.match(r'^\S', line):
                inside = line.startswith('pushpak_brain:')
                continue
            m = re.match(r'^\s{4}(\w+):\s*(\S+)', line)
            if inside and m:
                out[m.group(1)] = m.group(2)
    return out


def test_site_params_overlay_matches_the_search_box_and_only_overrides_known_keys():
    config = os.path.join(b.ROOT, 'src', 'drone_bringup', 'config')
    overlay = _brain_params(os.path.join(config, 'pushpak_params_site.yaml'))
    base = _brain_params(os.path.join(config, 'pushpak_params.yaml'))
    assert overlay and set(overlay) <= set(base)
    sb = truth()['search_box_b']
    for axis in ('x', 'y'):
        for end in ('min', 'max'):
            assert float(overlay[f'explore_{axis}_{end}_m']) == sb[f'{axis}_{end}']
