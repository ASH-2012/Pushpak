# tools/build_site_world.py
"""Build the large earthquake site (site.sdf) from its truth file (site_truth.json), then check it.

site_truth.json is the only place the layout is written: victims, decoys, hazards, structures,
rubble, debris, UWB anchors and pads, in metres in the world frame. Drone B spawns at the origin on
the command-post pad with yaw 0, so the world frame is Drone B's odom frame. This tool writes the
SDF from the JSON with fixed templates, so the two cannot disagree, and checks rules S1 to S12.

The header (physics, the six system plugins, the sun, ground_plane, sensor_primer) is copied element
by element from collapse.sdf, which tools/check_world.py checks against swarm.sdf (rules R1, R2).

S1  names unique, letters/digits/underscore only; at most 120 models including the header models.
S2  low zone: no footprint that touches it is taller than low_zone.max_height_m. Drone B has no
    obstacle avoidance yet and holds height from a downward rangefinder.
S3  the search box and both pads lie inside the low zone.
S4  pads: no footprint within clear_radius_m of a pad centre.
S5  victims: exactly victim_01..victim_08, at least 2.0 m apart, textures from the allowed set;
    every victim in zone "low" lies inside the search box shrunk by 0.5 m.
S6  no structure, rubble, debris, decoy, obstacle or hazard footprint within 1.0 m of a victim
    centre, except the debris piece named as that victim's cover, which must be within 1.0 m.
S7  decoys at least 2.0 m from every victim.
S8  hazard types fire, smoke, water, downed_wire and gas_leak each present; every polygon has at
    least 3 points and an area above 0.1 m^2.
S9  structures: building set, damaged true or false, height above 0; at least one damaged.
S10 at least 3 UWB anchors, at least 2 surveyed, none inside the low zone.
S11 materials from the fixed palette only; emissive only on fire, specular only on water.
S12 the written SDF parses, keeps <world name="empty">, and its model names are exactly the JSON
    names plus ground_plane and sensor_primer.

Usage (any machine with Python 3.10+; no ROS needed):
  python3 tools/build_site_world.py            # check, then write worlds/site.sdf
  python3 tools/build_site_world.py --check    # check only; exit 1 on any failure
"""

import argparse
import copy
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORLDS = os.path.join(ROOT, 'src', 'drone_description', 'worlds')
TRUTH = os.path.join(WORLDS, 'site_truth.json')
OUT = os.path.join(WORLDS, 'site.sdf')
HEADER_SOURCE = os.path.join(WORLDS, 'collapse.sdf')
HEADER_MODELS = ('ground_plane', 'sensor_primer')
TEXTURE_DIR = '/workspace/src/drone_description/materials/'
ALLOWED_TEXTURES = {'victim_01.png', 'victim_02.png', 'victim_03.png'}
DECAL_SIZE = (2.2, 1.6)
MAX_MODELS = 120
HAZARD_TYPES = {'fire', 'smoke', 'water', 'downed_wire', 'gas_leak'}

# name: (ambient, diffuse, extra tag, extra value)
PALETTE = {
    'concrete': ('0.45 0.43 0.40 1', '0.55 0.52 0.48 1', None, None),
    'rubble': ('0.32 0.30 0.28 1', '0.40 0.38 0.35 1', None, None),
    'slab': ('0.42 0.42 0.42 1', '0.50 0.50 0.50 1', None, None),
    'brick': ('0.45 0.25 0.18 1', '0.55 0.32 0.24 1', None, None),
    'shadow': ('0.05 0.05 0.05 1', '0.06 0.06 0.06 1', None, None),
    'metal_yellow': ('0.60 0.48 0.08 1', '0.75 0.60 0.10 1', None, None),
    'gas_red': ('0.55 0.05 0.04 1', '0.70 0.08 0.05 1', None, None),
    'pole': ('0.30 0.30 0.30 1', '0.40 0.40 0.40 1', None, None),
    'wire': ('0.05 0.05 0.05 1', '0.05 0.05 0.05 1', None, None),
    'anchor': ('0.9 0.8 0.1 1', '0.95 0.85 0.1 1', None, None),
    'fire': ('1.0 0.35 0.0 1', '1.0 0.4 0.0 1', 'emissive', '1 0.35 0 1'),
    'water': ('0.05 0.15 0.3 1', '0.1 0.3 0.6 1', 'specular', '0.6 0.6 0.6 1'),
}
EXTRA_ALLOWED = {'fire': 'emissive', 'water': 'specular'}


def num(v):
    """Short, stable text for a float (no exponent, trailing zeros removed)."""
    s = f'{float(v):.4f}'.rstrip('0').rstrip('.')
    return '0' if s in ('-0', '') else s


# ---------------------------------------------------------------- geometry (2D, metres)

def rect_corners(cx, cy, length, width, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(cx + c * dx - s * dy, cy + s * dx + c * dy)
            for dx, dy in ((-length / 2, -width / 2), (length / 2, -width / 2),
                           (length / 2, width / 2), (-length / 2, width / 2))]


def zone_poly(z):
    return [(z['x_min'], z['y_min']), (z['x_max'], z['y_min']), (z['x_max'], z['y_max']), (z['x_min'], z['y_max'])]


def point_in_poly(x, y, poly):
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def seg_point_dist(ax, ay, bx, by, px, py):
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def point_poly_dist(px, py, poly):
    """0 inside the polygon, else the distance to its nearest edge."""
    if point_in_poly(px, py, poly):
        return 0.0
    n = len(poly)
    return min(seg_point_dist(*poly[i], *poly[(i + 1) % n], px, py) for i in range(n))


def convex_intersect(p, q):
    """Separating-axis test for two convex polygons (touching counts as intersecting)."""
    for poly in (p, q):
        n = len(poly)
        for i in range(n):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % n]
            ax, ay = y1 - y2, x2 - x1
            pa = [ax * x + ay * y for x, y in p]
            qa = [ax * x + ay * y for x, y in q]
            if max(pa) < min(qa) - 1e-9 or max(qa) < min(pa) - 1e-9:
                return False
    return True


def poly_area(poly):
    n = len(poly)
    return abs(sum(poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1] for i in range(n))) / 2


def wire_pose(m):
    (x1, y1), (x2, y2) = m['from'], m['to']
    return (x1 + x2) / 2, (y1 + y2) / 2, math.hypot(x2 - x1, y2 - y1), math.atan2(y2 - y1, x2 - x1)


def footprint(m):
    """(polygon, height of the top above ground) for a model spec."""
    shape = m['shape']
    if shape == 'box':
        l, w, h = m['size']
        z = m.get('z', h / 2)
        return rect_corners(m['x'], m['y'], l, w, m['yaw']), z + h / 2
    if shape == 'cylinder':
        r = m['radius']
        pts = [(m['x'] + r * math.cos(k * math.pi / 4), m['y'] + r * math.sin(k * math.pi / 4)) for k in range(8)]
        return pts, m['length']
    if shape == 'wire':
        cx, cy, length, yaw = wire_pose(m)
        return rect_corners(cx, cy, length, 2 * m['radius'], yaw), 2 * m['radius']
    raise ValueError(f'unknown shape {shape!r}')


# ---------------------------------------------------------------- model list from the truth file

def solid_models(t):
    """Every model with a footprint (not the flat victim decals): (name, spec, group)."""
    out = []
    for d in t['decoys']:
        out.append((d['name'], d, 'decoy'))
    for h in t['hazards']:
        if h.get('model'):
            out.append((h['name'], h['model'], 'hazard'))
    for o in t['obstacles']:
        out.append((o['name'], o, 'obstacle'))
    for s in t['structures']:
        out.append((s['name'], s, 'structure'))
    for r in t['rubble']:
        out.append((r['name'], r, 'rubble'))
    for d in t['debris']:
        out.append((d['name'], d, 'debris'))
    for a in t['uwb_anchors']:
        out.append((a['name'], {'shape': 'cylinder', 'x': a['x'], 'y': a['y'], 'radius': 0.05,
                                'length': 1.0, 'material': 'anchor'}, 'anchor'))
    return out


def all_names(t):
    return [v['name'] for v in t['victims']] + [n for n, _, _ in solid_models(t)]


# ---------------------------------------------------------------- checks

def check(t):
    errors = []
    names = all_names(t)
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        errors.append(f'S1 duplicate names: {dup}')
    bad = [n for n in names if not re.fullmatch(r'[A-Za-z0-9_]+', n)]
    if bad:
        errors.append(f'S1 bad names: {bad}')
    if len(names) + len(HEADER_MODELS) > MAX_MODELS:
        errors.append(f'S1 {len(names) + len(HEADER_MODELS)} models, limit {MAX_MODELS}')

    low = t['low_zone']
    low_poly = zone_poly(low)
    solids = solid_models(t)
    for name, spec, _ in solids:
        poly, top = footprint(spec)
        if top > low['max_height_m'] + 1e-9 and convex_intersect(poly, low_poly):
            errors.append(f'S2 {name} is {top:.2f} m tall and touches the low zone')

    sb = t['search_box_b']
    for x, y in zone_poly(sb):
        if not point_in_poly(x, y, low_poly) and point_poly_dist(x, y, low_poly) > 1e-9:
            errors.append('S3 search_box_b is not inside the low zone')
            break
    for p in t['pads']:
        if point_poly_dist(p['x'], p['y'], low_poly) > 1e-9:
            errors.append(f'S3 {p["name"]} is not inside the low zone')
        for name, spec, _ in solids:
            poly, _ = footprint(spec)
            d = point_poly_dist(p['x'], p['y'], poly)
            if d < p['clear_radius_m']:
                errors.append(f'S4 {name} is {d:.2f} m from {p["name"]} (clear radius {p["clear_radius_m"]} m)')

    victims = t['victims']
    expected = [f'victim_{i:02d}' for i in range(1, 9)]
    if sorted(v['name'] for v in victims) != expected:
        errors.append(f'S5 victims must be exactly {expected}')
    for i, a in enumerate(victims):
        if a['texture'] not in ALLOWED_TEXTURES:
            errors.append(f'S5 {a["name"]} texture {a["texture"]} not allowed')
        for b in victims[i + 1:]:
            d = math.hypot(a['x'] - b['x'], a['y'] - b['y'])
            if d < 2.0:
                errors.append(f'S5 {a["name"]} and {b["name"]} are {d:.2f} m apart (min 2.0)')
        if a['zone'] == 'low' and not (sb['x_min'] + 0.5 <= a['x'] <= sb['x_max'] - 0.5
                                       and sb['y_min'] + 0.5 <= a['y'] <= sb['y_max'] - 0.5):
            errors.append(f'S5 {a["name"]} is in zone low but not inside the search box shrunk by 0.5 m')

    for v in victims:
        cover = v.get('cover')
        if cover and cover not in {d['name'] for d in t['debris']}:
            errors.append(f'S6 {v["name"]} cover {cover} is not a debris piece')
        for name, spec, group in solids:
            if group == 'anchor':
                continue
            poly, _ = footprint(spec)
            d = point_poly_dist(v['x'], v['y'], poly)
            if name == cover:
                if d > 1.0:
                    errors.append(f'S6 cover {name} is {d:.2f} m from {v["name"]} (must be within 1.0 m)')
            elif d < 1.0:
                errors.append(f'S6 {name} is {d:.2f} m from {v["name"]} (min 1.0)')
        for d in t['decoys']:
            dist = math.hypot(d['x'] - v['x'], d['y'] - v['y'])
            if dist < 2.0:
                errors.append(f'S7 {d["name"]} is {dist:.2f} m from {v["name"]} (min 2.0)')

    types = {h['type'] for h in t['hazards']}
    if not HAZARD_TYPES <= types:
        errors.append(f'S8 missing hazard types {sorted(HAZARD_TYPES - types)}')
    for h in t['hazards']:
        poly = [tuple(p) for p in h['polygon']]
        if len(poly) < 3 or poly_area(poly) < 0.1:
            errors.append(f'S8 {h["name"]} polygon needs >= 3 points and area > 0.1 m^2')

    for s in t['structures']:
        if not s.get('building') or s.get('damaged') not in (True, False) or s['size'][2] <= 0:
            errors.append(f'S9 {s["name"]} needs building, damaged true/false and a height')
    if not any(s.get('damaged') for s in t['structures']):
        errors.append('S9 no damaged structure')

    anchors = t['uwb_anchors']
    if len(anchors) < 3 or sum(1 for a in anchors if a.get('surveyed')) < 2:
        errors.append('S10 need at least 3 anchors, at least 2 surveyed')
    for a in anchors:
        if point_in_poly(a['x'], a['y'], low_poly):
            errors.append(f'S10 {a["name"]} is inside the low zone')

    for name, spec, _ in solids:
        if spec['material'] not in PALETTE:
            errors.append(f'S11 {name} material {spec["material"]} not in the palette')
    return errors


# ---------------------------------------------------------------- SDF

def sub(parent, tag, text=None, **attrib):
    e = ET.SubElement(parent, tag, attrib)
    if text is not None:
        e.text = text
    return e


def material(parent, key):
    ambient, diffuse, extra, value = PALETTE[key]
    m = sub(parent, 'material')
    sub(m, 'ambient', ambient)
    sub(m, 'diffuse', diffuse)
    if extra:
        sub(m, extra, value)


def geometry(parent, spec):
    g = sub(parent, 'geometry')
    shape = spec['shape']
    if shape == 'box':
        sub(sub(g, 'box'), 'size', ' '.join(num(v) for v in spec['size']))
    elif shape in ('cylinder', 'wire'):
        c = sub(g, 'cylinder')
        sub(c, 'radius', num(spec['radius']))
        length = spec['length'] if shape == 'cylinder' else wire_pose(spec)[2]
        sub(c, 'length', num(length))


def pose_of(spec):
    shape = spec['shape']
    if shape == 'box':
        z = spec.get('z', spec['size'][2] / 2)
        return (spec['x'], spec['y'], z, 0, 0, spec['yaw'])
    if shape == 'cylinder':
        return (spec['x'], spec['y'], spec['length'] / 2, 0, 0, 0)
    cx, cy, _, yaw = wire_pose(spec)
    return (cx, cy, spec['radius'], 0, math.pi / 2, yaw)


def solid_model(world, name, spec):
    m = sub(world, 'model', name=name)
    sub(m, 'static', 'true')
    sub(m, 'pose', ' '.join(num(v) for v in pose_of(spec)))
    link = sub(m, 'link', name='link')
    geometry(sub(link, 'collision', name='collision'), spec)
    vis = sub(link, 'visual', name='visual')
    geometry(vis, spec)
    material(vis, spec['material'])


def decal_model(world, v):
    m = sub(world, 'model', name=v['name'])
    sub(m, 'static', 'true')
    sub(m, 'pose', ' '.join(num(x) for x in (v['x'], v['y'], 0.002, 0, 0, v['yaw'])))
    vis = sub(sub(m, 'link', name='link'), 'visual', name='visual')
    plane = sub(sub(vis, 'geometry'), 'plane')
    sub(plane, 'normal', '0 0 1')
    sub(plane, 'size', f'{num(DECAL_SIZE[0])} {num(DECAL_SIZE[1])}')
    mat = sub(vis, 'material')
    sub(mat, 'ambient', '1 1 1 1')
    sub(mat, 'diffuse', '1 1 1 1')
    metal = sub(sub(mat, 'pbr'), 'metal')
    sub(metal, 'albedo_map', TEXTURE_DIR + v['texture'])
    sub(metal, 'metalness', '0.0')
    sub(metal, 'roughness', '0.9')


def header_elements(path=HEADER_SOURCE):
    world = ET.parse(path).getroot().find('world')
    keep = []
    for e in world:
        if e.tag == 'model' and e.get('name') not in HEADER_MODELS:
            continue
        keep.append(copy.deepcopy(e))
    got = [e.get('name') for e in keep if e.tag == 'model']
    if got != list(HEADER_MODELS):
        raise SystemExit(f'{path}: expected header models {HEADER_MODELS}, found {got}')
    return keep


def build_sdf(t, header_path=HEADER_SOURCE):
    root = ET.Element('sdf', version='1.6')
    world = sub(root, 'world', name='empty')
    for e in header_elements(header_path):
        e.tail = None
        world.append(e)
    for v in t['victims']:
        decal_model(world, v)
    for name, spec, _ in solid_models(t):
        solid_model(world, name, spec)
    ET.indent(root, space='  ')
    return '<?xml version="1.0" ?>\n' + ET.tostring(root, encoding='unicode') + '\n'


def check_sdf(text, t):
    errors = []
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        return [f'S12 SDF does not parse: {exc}']
    world = root.find('world')
    if world is None or world.get('name') != 'empty':
        errors.append('S12 <world name="empty"> missing')
        return errors
    got = sorted(m.get('name') for m in world.findall('model'))
    want = sorted(all_names(t) + list(HEADER_MODELS))
    if got != want:
        errors.append(f'S12 SDF models differ from the JSON: extra {sorted(set(got) - set(want))}, '
                      f'missing {sorted(set(want) - set(got))}')
    for m in world.findall('model'):
        for mat in m.iter('material'):
            for tag in ('emissive', 'specular'):
                if mat.find(tag) is not None and m.get('name') != 'ground_plane':
                    owner = next((s for n, s, _ in solid_models(t) if n == m.get('name')), None)
                    if owner is None or EXTRA_ALLOWED.get(owner['material']) != tag:
                        errors.append(f'S11 {tag} on {m.get("name")}')
    return errors


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--truth', default=TRUTH)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--check', action='store_true', help='check the JSON and the existing SDF; write nothing')
    args = ap.parse_args(argv)

    with open(args.truth) as f:
        t = json.load(f)
    errors = check(t)
    sdf = build_sdf(t)
    errors += check_sdf(sdf, t)
    if args.check and os.path.exists(args.out):
        with open(args.out) as f:
            if f.read() != sdf:
                errors.append(f'{args.out} is not what site_truth.json builds: run without --check')
    for e in errors:
        print('FAIL', e)
    if errors:
        print(f'{len(errors)} failure(s)')
        return 1
    n = len(all_names(t)) + len(HEADER_MODELS)
    print(f'all checks pass: {len(t["victims"])} victims, {len(t["decoys"])} decoys, {len(t["hazards"])} hazards, '
          f'{len(t["structures"])} structures, {n} models')
    if not args.check:
        with open(args.out, 'w') as f:
            f.write(sdf)
        print(f'wrote {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
