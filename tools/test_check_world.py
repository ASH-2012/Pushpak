# tools/test_check_world.py
"""Pytest suite for tools/check_world.py."""

import json
import math
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKER = REPO_ROOT / "tools" / "check_world.py"
REAL_SDF = REPO_ROOT / "src" / "drone_description" / "worlds" / "collapse.sdf"
REAL_JSON = REPO_ROOT / "src" / "drone_description" / "worlds" / "collapse_truth.json"


def run_checker(sdf: Path, truth: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(CHECKER), str(sdf), str(truth)],
        capture_output=True,
        text=True,
        check=False,
    )


def copy_inputs(tmp_path: Path) -> tuple[Path, Path]:
    sdf_copy = tmp_path / "collapse.sdf"
    json_copy = tmp_path / "collapse_truth.json"
    # copyfile copies content only, so the copies are writable even if the originals are read-only
    shutil.copyfile(REAL_SDF, sdf_copy)
    shutil.copyfile(REAL_JSON, json_copy)
    return sdf_copy, json_copy


def test_real_world_passes():
    res = run_checker(REAL_SDF, REAL_JSON)
    assert res.returncode == 0, f"Expected pass, got:\n{res.stdout}\n{res.stderr}"
    assert res.stdout.startswith("OK ")


def test_world_name_changed_fails_r1(tmp_path: Path):
    sdf, truth = copy_inputs(tmp_path)
    tree = ET.parse(sdf)
    tree.getroot().find("world").attrib["name"] = "collapse"
    tree.write(sdf)

    res = run_checker(sdf, truth)
    assert res.returncode == 1
    assert "R1" in res.stdout


def test_sensor_primer_removed_fails_r2(tmp_path: Path):
    sdf, truth = copy_inputs(tmp_path)
    tree = ET.parse(sdf)
    world = tree.getroot().find("world")
    for m in list(world.findall("model")):
        if m.attrib.get("name") == "sensor_primer":
            world.remove(m)
    tree.write(sdf)

    res = run_checker(sdf, truth)
    assert res.returncode == 1
    assert "R2" in res.stdout


def test_mesh_added_fails_r3(tmp_path: Path):
    sdf, truth = copy_inputs(tmp_path)
    tree = ET.parse(sdf)
    world = tree.getroot().find("world")
    mesh_model = ET.fromstring(
        """
        <model name="bad_mesh">
          <static>true</static>
          <pose>6 6 0.1 0 0 0</pose>
          <link name="link">
            <collision name="collision">
              <geometry><mesh><uri>model://foo/bar.dae</uri></mesh></geometry>
            </collision>
            <visual name="visual">
              <geometry><mesh><uri>model://foo/bar.dae</uri></mesh></geometry>
            </visual>
          </link>
        </model>
        """
    )
    world.append(mesh_model)
    tree.write(sdf)

    res = run_checker(sdf, truth)
    assert res.returncode == 1
    assert "R3" in res.stdout


def test_tall_box_inside_flight_square_fails_r6(tmp_path: Path):
    sdf, truth = copy_inputs(tmp_path)
    tree = ET.parse(sdf)
    world = tree.getroot().find("world")
    tall_box = ET.fromstring(
        """
        <model name="tall_box_inside">
          <static>true</static>
          <pose>0.0 0.0 0.25 0 0 0</pose>
          <link name="link">
            <collision name="collision"><geometry><box><size>0.4 0.4 0.5</size></box></geometry></collision>
            <visual name="visual"><geometry><box><size>0.4 0.4 0.5</size></box></geometry></visual>
          </link>
        </model>
        """
    )
    world.append(tall_box)
    tree.write(sdf)

    res = run_checker(sdf, truth)
    assert res.returncode == 1
    assert "R6" in res.stdout


def test_rotated_box_inside_flight_square_fails_r6(tmp_path: Path):
    sdf, truth = copy_inputs(tmp_path)
    tree = ET.parse(sdf)
    world = tree.getroot().find("world")
    rot_box = ET.fromstring(
        f"""
        <model name="rotated_box_inside">
          <static>true</static>
          <pose>0.0 0.0 0.5 {math.pi / 2:.6f} 0 0</pose>
          <link name="link">
            <collision name="collision"><geometry><box><size>0.2 1.0 0.2</size></box></geometry></collision>
            <visual name="visual"><geometry><box><size>0.2 1.0 0.2</size></box></geometry></visual>
          </link>
        </model>
        """
    )
    world.append(rot_box)
    tree.write(sdf)

    res = run_checker(sdf, truth)
    assert res.returncode == 1
    assert "R6" in res.stdout


def test_victim_moved_in_sdf_only_fails_r12(tmp_path: Path):
    sdf, truth = copy_inputs(tmp_path)
    tree = ET.parse(sdf)
    world = tree.getroot().find("world")
    for m in world.findall("model"):
        if m.attrib.get("name") == "victim_01":
            m.find("pose").text = "2.0 1.5 0.002 0 0 0.4"
    tree.write(sdf)

    res = run_checker(sdf, truth)
    assert res.returncode == 1
    assert "R12" in res.stdout


def test_hazard_missing_from_sdf_fails_r12(tmp_path: Path):
    sdf, truth = copy_inputs(tmp_path)
    tree = ET.parse(sdf)
    world = tree.getroot().find("world")
    for m in list(world.findall("model")):
        if m.attrib.get("name") == "fire_01":
            world.remove(m)
    tree.write(sdf)

    res = run_checker(sdf, truth)
    assert res.returncode == 1
    assert "R12" in res.stdout

def test_box_on_spawn_pad_fails_r13(tmp_path: Path):
    sdf, truth = copy_inputs(tmp_path)
    tree = ET.parse(sdf)
    world = tree.getroot().find("world")
    pad_box = ET.fromstring(
        """
        <model name="box_on_pad">
          <static>true</static>
          <pose>0.4 0.0 0.05 0 0 0</pose>
          <link name="link">
            <collision name="collision"><geometry><box><size>0.3 0.3 0.1</size></box></geometry></collision>
            <visual name="visual"><geometry><box><size>0.3 0.3 0.1</size></box></geometry></visual>
          </link>
        </model>
        """
    )
    world.append(pad_box)
    tree.write(sdf)

    res = run_checker(sdf, truth)
    assert res.returncode == 1
    assert "R13" in res.stdout


def test_json_obstacle_not_in_sdf_fails_r12(tmp_path: Path):
    sdf, truth = copy_inputs(tmp_path)
    data = json.loads(truth.read_text(encoding="utf-8"))
    data["obstacles"].append({"name": "ghost_wall", "polygon": [[8, 8], [9, 8], [9, 9]]})
    truth.write_text(json.dumps(data), encoding="utf-8")

    res = run_checker(sdf, truth)
    assert res.returncode == 1
    assert "R12" in res.stdout
