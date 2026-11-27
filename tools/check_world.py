# tools/check_world.py
"""Check an earthquake world (SDF) and its truth file (JSON) against rules R1 to R13.

R1  <sdf version="1.6">, <world name="empty"> (the clock bridge listens on /world/empty/clock).
R2  physics (1 ms step), the six system plugins, the sun, ground_plane and sensor_primer copied from swarm.sdf.
R3  primitive geometry only (box, cylinder, sphere, plane); no mesh, include, particle emitter,
    extra light or extra plugin; only the four textures swarm.sdf uses.
R4  every model static, one link, pose on the model only; collision geometry = visual geometry
    (the victim decals are visual only).
R5  at most 70 models.
R6  flight square x, y in [-3.5, 3.5]: nothing in it higher than 0.30 m (the scout has no
    obstacle avoidance yet and holds height from a downward rangefinder).
R7  three victims victim_01..03 (2.2 x 1.6 m decals at z 0.002), inside [-2.5, 2.5], >= 2.0 m apart.
R8  hazards fire_01, water_01, wire_01 and wire_pole_01 present.
R9  4 to 8 low debris pieces inside the flight square.
R10 nothing within 1.0 m of the entrance (-6, 0); anchors uwb_a1..a3 at their surveyed positions.
R11 no transparency; specular only on ground_plane and water_01, emissive only on fire_01.
R12 SDF and JSON agree: victims, hazards, anchors; every model above 0.30 m is a JSON obstacle,
    and every JSON obstacle exists in the SDF.
R13 spawn pad: no model except ground_plane and the decals within 1.0 m of the origin, where
    the scout spawns.
"""

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET


REQUIRED_PLUGINS = {
    ("gz-sim-physics-system", "gz::sim::systems::Physics"),
    ("gz-sim-user-commands-system", "gz::sim::systems::UserCommands"),
    ("gz-sim-scene-broadcaster-system", "gz::sim::systems::SceneBroadcaster"),
    ("gz-sim-contact-system", "gz::sim::systems::Contact"),
    ("gz-sim-imu-system", "gz::sim::systems::Imu"),
    ("gz-sim-sensors-system", "gz::sim::systems::Sensors"),
}

ALLOWED_TEXTURES = {
    "/workspace/src/drone_description/materials/ground_texture.png",
    "/workspace/src/drone_description/materials/victim_01.png",
    "/workspace/src/drone_description/materials/victim_02.png",
    "/workspace/src/drone_description/materials/victim_03.png",
}

ALLOWED_PRIMITIVES = {"box", "cylinder", "sphere", "plane"}
DECAL_MODELS = {"victim_01", "victim_02", "victim_03"}
REQUIRED_ANCHORS = {
    "uwb_a1": (-5.0, -1.5),
    "uwb_a2": (-5.0, 1.5),
    "uwb_a3": (-4.2, 3.0),
}


def parse_pose(elem: ET.Element | None) -> tuple[float, float, float, float, float, float]:
    if elem is None or not elem.text:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    vals = [float(v) for v in elem.text.strip().split()]
    if len(vals) != 6:
        raise ValueError(f"Expected 6 pose values, got {len(vals)}")
    return (vals[0], vals[1], vals[2], vals[3], vals[4], vals[5])


def rotate_point(
    x: float, y: float, z: float, roll: float, pitch: float, yaw: float
) -> tuple[float, float, float]:
    # R = Rz(yaw) * Ry(pitch) * Rx(roll)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    # Rx(roll)
    y1 = cr * y - sr * z
    z1 = sr * y + cr * z
    x1 = x

    # Ry(pitch)
    x2 = cp * x1 + sp * z1
    z2 = -sp * x1 + cp * z1
    y2 = y1

    # Rz(yaw)
    x3 = cy * x2 - sy * y2
    y3 = sy * x2 + cy * y2
    z3 = z2
    return (x3, y3, z3)


def geom_dims(geom_elem: ET.Element) -> tuple[str, tuple[float, float, float]] | None:
    for child in geom_elem:
        tag = child.tag
        if tag == "box":
            size_elem = child.find("size")
            if size_elem is not None and size_elem.text:
                sx, sy, sz = (float(v) for v in size_elem.text.strip().split())
                return ("box", (sx, sy, sz))
        elif tag == "cylinder":
            r = float(child.findtext("radius", "0"))
            length = float(child.findtext("length", "0"))
            return ("cylinder", (2.0 * r, 2.0 * r, length))
        elif tag == "sphere":
            r = float(child.findtext("radius", "0"))
            return ("sphere", (2.0 * r, 2.0 * r, 2.0 * r))
        elif tag == "plane":
            size_elem = child.find("size")
            if size_elem is not None and size_elem.text:
                sx, sy = (float(v) for v in size_elem.text.strip().split())
                return ("plane", (sx, sy, 0.0))
        else:
            return (tag, (0.0, 0.0, 0.0))
    return None


def model_bounds(
    pose: tuple[float, float, float, float, float, float],
    dims: tuple[float, float, float],
) -> tuple[float, float, float, float, float, float]:
    px, py, pz, roll, pitch, yaw = pose
    hx, hy, hz = dims[0] / 2.0, dims[1] / 2.0, dims[2] / 2.0
    xs, ys, zs = [], [], []
    for sx in (-hx, hx):
        for sy in (-hy, hy):
            for sz in (-hz, hz):
                rx, ry, rz = rotate_point(sx, sy, sz, roll, pitch, yaw)
                xs.append(px + rx)
                ys.append(py + ry)
                zs.append(pz + rz)
    return (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))


def point_in_polygon(x: float, y: float, poly: list[list[float]]) -> bool:
    inside = False
    n = len(poly)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        # Check on-edge tolerance
        if min(xi, xj) - 1e-6 <= x <= max(xi, xj) + 1e-6 and min(yi, yj) - 1e-6 <= y <= max(yi, yj) + 1e-6:
            cross = abs((x - xi) * (yj - yi) - (y - yi) * (xj - xi))
            if cross <= 1e-6:
                return True
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def check_world(sdf_path: str, json_path: str) -> tuple[list[str], dict[str, int]]:
    errors: list[str] = []

    tree = ET.parse(sdf_path)
    root = tree.getroot()
    with open(json_path, "r", encoding="utf-8") as f:
        truth = json.load(f)

    # R1: sdf version 1.6, world name empty
    if root.tag != "sdf" or root.attrib.get("version") != "1.6":
        errors.append(f"R1 sdf version={root.attrib.get('version')}")
    world = root.find("world")
    if world is None or world.attrib.get("name") != "empty":
        wname = world.attrib.get("name") if world is not None else "missing"
        errors.append(f"R1 world name={wname}")
        return errors, {"models": 0, "victims": 0, "hazards": 0, "obstacles": 0}

    # R2: physics (1ms), 6 plugins, sun, ground_plane, sensor_primer
    physics = world.find("physics")
    if physics is None:
        errors.append("R2 world missing physics")
    else:
        step = float(physics.findtext("max_step_size", "0"))
        if abs(step - 0.001) > 1e-9:
            errors.append(f"R2 physics max_step_size={step}")

    plugins = world.findall("plugin")
    plugin_set = {(p.attrib.get("filename"), p.attrib.get("name")) for p in plugins}
    if len(plugins) != 6 or plugin_set != REQUIRED_PLUGINS:
        errors.append(f"R2 plugins count={len(plugins)}")

    lights = world.findall("light")
    if len(lights) != 1 or lights[0].attrib.get("name") != "sun":
        errors.append(f"R2/R3 lights count={len(lights)}")

    models = world.findall("model")
    model_map: dict[str, ET.Element] = {}
    primer_count = 0
    for m in models:
        name = m.attrib.get("name", "")
        if name == "sensor_primer":
            primer_count += 1
        model_map[name] = m

    if "ground_plane" not in model_map:
        errors.append("R2 ground_plane missing")
    if primer_count != 1:
        errors.append(f"R2 sensor_primer count={primer_count}")

    # R3: No mesh, include, particle_emitter; only allowed primitives and textures
    for forbidden in ("mesh", "include", "particle_emitter"):
        for elem in world.iter(forbidden):
            errors.append(f"R3 world forbidden_tag={elem.tag}")

    for albedo in world.iter("albedo_map"):
        tex = (albedo.text or "").strip()
        if tex not in ALLOWED_TEXTURES:
            errors.append(f"R3 texture unexpected={tex}")

    # R5: At most 70 models
    if len(models) > 70:
        errors.append(f"R5 world model_count={len(models)}")

    # Per-model checks (R3, R4, R6, R10, R11)
    bounds_map: dict[str, tuple[float, float, float, float, float, float]] = {}
    pose_map: dict[str, tuple[float, float, float, float, float, float]] = {}
    taller_models: set[str] = set()
    low_inside_debris = 0

    for m in models:
        name = m.attrib.get("name", "<unnamed>")
        pose = parse_pose(m.find("pose"))
        pose_map[name] = pose

        # R4: static=true, exactly one link, no pose inside link/visual/collision
        if (m.findtext("static") or "").strip().lower() != "true":
            errors.append(f"R4 {name} static!=true")

        links = m.findall("link")
        if len(links) != 1:
            errors.append(f"R4 {name} link_count={len(links)}")
            continue
        link = links[0]

        for sub_tag in ("link", "visual", "collision"):
            for sub in m.findall(f".//{sub_tag}"):
                if sub.find("pose") is not None:
                    errors.append(f"R4 {name} nested_pose_in={sub_tag}")

        if name == "sensor_primer":
            continue

        visuals = link.findall("visual")
        collisions = link.findall("collision")
        v_geom = visuals[0].find("geometry") if visuals else None
        c_geom = collisions[0].find("geometry") if collisions else None

        v_info = geom_dims(v_geom) if v_geom is not None else None
        c_info = geom_dims(c_geom) if c_geom is not None else None

        if v_info is not None and v_info[0] not in ALLOWED_PRIMITIVES:
            errors.append(f"R3 {name} primitive={v_info[0]}")
        if c_info is not None and c_info[0] not in ALLOWED_PRIMITIVES:
            errors.append(f"R3 {name} primitive={c_info[0]}")

        if name not in DECAL_MODELS:
            if c_info is None or v_info is None or c_info != v_info:
                errors.append(f"R4 {name} collision_visual_mismatch")

        # R11: No transparency; only ambient/diffuse (+ emissive on fire_01, specular on water_01/ground_plane)
        for mat in link.findall(".//material"):
            for color_tag in ("ambient", "diffuse", "specular", "emissive"):
                ce = mat.find(color_tag)
                if ce is not None and ce.text:
                    rgba = [float(v) for v in ce.text.strip().split()]
                    if len(rgba) == 4 and rgba[3] < 0.999:
                        errors.append(f"R11 {name} alpha={rgba[3]}")
            if name not in ("ground_plane", "water_01") and mat.find("specular") is not None:
                errors.append(f"R11 {name} unexpected_specular")
            if name != "fire_01" and mat.find("emissive") is not None:
                errors.append(f"R11 {name} unexpected_emissive")

        if name == "ground_plane" or v_info is None:
            continue

        b = model_bounds(pose, v_info[1])
        bounds_map[name] = b
        min_x, max_x, min_y, max_y, _min_z, max_z = b

        # R6: Flight square [-3.5, 3.5] max height 0.30 m
        overlaps_square = (max_x >= -3.5 and min_x <= 3.5) and (max_y >= -3.5 and min_y <= 3.5)
        if overlaps_square and max_z > 0.30 + 1e-6:
            errors.append(f"R6 {name} max_z={max_z:.3f}")

        if max_z > 0.30 + 1e-6:
            taller_models.add(name)
        elif overlaps_square and name not in DECAL_MODELS and name not in ("fire_01", "water_01", "wire_01"):
            low_inside_debris += 1

        # R13: spawn pad, no model within 1.0 m of the origin (decals excluded)
        if name not in DECAL_MODELS:
            sx = max(min_x, min(0.0, max_x))
            sy = max(min_y, min(0.0, max_y))
            d_spawn = math.hypot(sx, sy)
            if d_spawn < 1.0 - 1e-6:
                errors.append(f"R13 {name} dist_to_spawn={d_spawn:.3f}")

        # R10: No model within 1.0 m of entrance (-6.0, 0.0)
        cx = max(min_x, min(-6.0, max_x))
        cy = max(min_y, min(0.0, max_y))
        dist_ent = math.hypot(cx - (-6.0), cy - 0.0)
        if dist_ent < 1.0 - 1e-6:
            errors.append(f"R10 {name} dist_to_entrance={dist_ent:.3f}")

    # R7: Victims
    victims_present = [v for v in sorted(DECAL_MODELS) if v in model_map]
    if len(victims_present) != 3:
        errors.append(f"R7 victims count={len(victims_present)}")
    else:
        for v in victims_present:
            vx, vy, vz, _, _, _ = pose_map[v]
            if not (-2.5 <= vx <= 2.5 and -2.5 <= vy <= 2.5):
                errors.append(f"R7 {v} out_of_bounds=({vx:.2f},{vy:.2f})")
            if abs(vz - 0.002) > 1e-4:
                errors.append(f"R7 {v} z={vz:.4f}")
        for i in range(len(victims_present)):
            for j in range(i + 1, len(victims_present)):
                v1, v2 = victims_present[i], victims_present[j]
                d = math.hypot(pose_map[v1][0] - pose_map[v2][0], pose_map[v1][1] - pose_map[v2][1])
                if d < 2.0 - 1e-6:
                    errors.append(f"R7 {v1}_{v2} dist={d:.3f}")

    # R8: Required hazards
    for h_name in ("fire_01", "water_01", "wire_01", "wire_pole_01"):
        if h_name not in model_map:
            errors.append(f"R8 {h_name} missing")

    # R9: Low debris inside flight square (4 to 8)
    if not (4 <= low_inside_debris <= 8):
        errors.append(f"R9 low_inside_debris count={low_inside_debris}")

    # R10: UWB anchors
    for a_name, (ax, ay) in REQUIRED_ANCHORS.items():
        if a_name not in model_map:
            errors.append(f"R10 {a_name} missing")
        else:
            px, py, _, _, _, _ = pose_map[a_name]
            if math.hypot(px - ax, py - ay) > 0.01:
                errors.append(f"R10 {a_name} pos=({px:.2f},{py:.2f})")

    # R12: SDF and JSON agreement
    json_victims = {v["name"]: v for v in truth.get("victims", [])}
    if set(json_victims.keys()) != DECAL_MODELS:
        errors.append(f"R12 victims_json_keys={sorted(json_victims.keys())}")
    for v_name, v_data in json_victims.items():
        if v_name not in pose_map:
            errors.append(f"R12 {v_name} missing_in_sdf")
        else:
            px, py = pose_map[v_name][0], pose_map[v_name][1]
            d = math.hypot(px - v_data["x"], py - v_data["y"])
            if d > 0.01:
                errors.append(f"R12 {v_name} pos_diff={d:.3f}")

    for h_data in truth.get("hazards", []):
        h_name = h_data["name"]
        if h_name not in pose_map:
            errors.append(f"R12 {h_name} missing_in_sdf")
        else:
            px, py = pose_map[h_name][0], pose_map[h_name][1]
            if not point_in_polygon(px, py, h_data["polygon"]):
                errors.append(f"R12 {h_name} pose_outside_polygon=({px:.2f},{py:.2f})")

    for a_data in truth.get("uwb_anchors", []):
        a_name = a_data["name"]
        if a_name not in pose_map:
            errors.append(f"R12 {a_name} missing_in_sdf")
        else:
            px, py = pose_map[a_name][0], pose_map[a_name][1]
            d = math.hypot(px - a_data["x"], py - a_data["y"])
            if d > 0.01:
                errors.append(f"R12 {a_name} pos_diff={d:.3f}")

    json_obstacles = {o["name"] for o in truth.get("obstacles", [])}
    missing_obs = taller_models - json_obstacles
    for o_name in sorted(missing_obs):
        errors.append(f"R12 {o_name} missing_in_json_obstacles")
    for o_name in sorted(json_obstacles - set(model_map)):
        errors.append(f"R12 {o_name} json_obstacle_missing_in_sdf")

    summary = {
        "models": len(models),
        "victims": len(json_victims),
        "hazards": len(truth.get("hazards", [])),
        "obstacles": len(json_obstacles),
    }
    return errors, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Check collapse.sdf and collapse_truth.json.")
    parser.add_argument("sdf", help="Path to collapse.sdf")
    parser.add_argument("truth_json", help="Path to collapse_truth.json")
    args = parser.parse_args()

    errors, summary = check_world(args.sdf, args.truth_json)
    if errors:
        for err in errors:
            print(err)
        return 1

    print(
        f"OK models={summary['models']} victims={summary['victims']} "
        f"hazards={summary['hazards']} obstacles={summary['obstacles']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())