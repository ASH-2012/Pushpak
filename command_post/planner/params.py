# command_post/planner/params.py
"""Default parameters and YAML loader for the command-post planner."""

from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, float | int] = {
    "grid_resolution_m": 0.25,
    "obstacle_clearance_m": 0.25,
    "collapse_zone_factor": 1.5,
    "collapse_zone_cost": 8.0,
    "density_radius_m": 10.0,
    "density_threshold": 0.8,
    "density_min_structures": 3,
    "density_cost": 4.0,
    "route_warn_m": 1.0,
    "score_hazard_inside": 60,
    "score_hazard_1m": 50,
    "score_hazard_2m": 40,
    "score_hazard_5m": 20,
    "score_collapse_zone": 30,
    "score_high_risk_area": 10,
    "score_partly_covered": 15,
    "score_body_heat": 10,
    "score_waiting_per_min": 1,
    "score_waiting_max": 20,
    "score_unconfirmed": -10,
    "unconfirmed_confidence": 0.6,
    "unconfirmed_sightings": 3,
    "level_critical": 60,
    "level_high": 30,
    "walk_speed_mps": 1.0,
    "carry_speed_mps": 0.5,
    "rescue_time_s": 300,
    "weight_per_score_point": 0.1,
    "solver_time_limit_s": 5.0,
}


def default_path() -> str:
    """Return the absolute path to the repository parameter YAML file."""
    repo_root = Path(__file__).resolve().parents[2]
    return str(repo_root / "src" / "drone_bringup" / "config" / "pushpak_params.yaml")


def load(path: str | None = None) -> dict[str, float | int]:
    """Load planner parameters from YAML, falling back to defaults."""
    result: dict[str, float | int] = dict(DEFAULTS)
    if path is None:
        return result

    with open(path, "r", encoding="utf-8") as fh:
        data: Any = yaml.load(fh, Loader=yaml.FullLoader)

    if not isinstance(data, dict):
        return result
    section = data.get("command_post_planner")
    if not isinstance(section, dict):
        return result
    overrides = section.get("ros__parameters")
    if overrides is None:
        return result
    if not isinstance(overrides, dict):
        raise ValueError("command_post_planner.ros__parameters must be a mapping")

    for key, value in overrides.items():
        if key not in DEFAULTS:
            raise ValueError(f"unknown parameter: {key}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"parameter {key} must be int or float")
        result[key] = value
    return result
