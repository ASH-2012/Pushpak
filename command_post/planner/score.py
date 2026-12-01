# command_post/planner/score.py
"""Survivor criticality scoring with explicit human-readable reasons."""

import math
from typing import Any

from command_post.planner.geometry import (
    Poly,
    collapse_zone,
    point_in_poly,
    point_poly_dist,
)
from command_post.planner.risk import RiskMap


def criticality(
    survivor: dict[str, Any],
    snapshot: dict[str, Any],
    rm: RiskMap,
    params: dict[str, float | int],
) -> dict[str, Any]:
    """Compute a clamped 0-100 criticality score, level, and ordered reason list."""
    sx = float(survivor["x"])
    sy = float(survivor["y"])
    total = 0
    reasons: list[str] = []

    hazards = snapshot["hazards"]
    if hazards:
        nearest_d = math.inf
        nearest_h: dict[str, Any] | None = None
        for h in hazards:
            poly: Poly = [(float(p[0]), float(p[1])) for p in h["polygon"]]
            dist = point_poly_dist(sx, sy, poly)
            if nearest_h is None or (dist, str(h["id"])) < (nearest_d, str(nearest_h["id"])):
                nearest_d = dist
                nearest_h = h

        if nearest_h is not None:
            htype = str(nearest_h["type"])
            hid = str(nearest_h["id"])
            if nearest_d == 0.0:
                total += int(params["score_hazard_inside"])
                reasons.append(f"inside the {htype} zone {hid}")
            elif nearest_d <= 1.0:
                total += int(params["score_hazard_1m"])
                reasons.append(f"{nearest_d:.1f} m from the {htype} zone {hid}")
            elif nearest_d <= 2.0:
                total += int(params["score_hazard_2m"])
                reasons.append(f"{nearest_d:.1f} m from the {htype} zone {hid}")
            elif nearest_d <= 5.0:
                total += int(params["score_hazard_5m"])
                reasons.append(f"{nearest_d:.1f} m from the {htype} zone {hid}")

    cz_factor = float(params["collapse_zone_factor"])
    cz_ids = sorted(
        str(s["id"])
        for s in snapshot["structures"]
        if bool(s["damaged"])
        and float(s["base_z"]) == 0.0
        and point_in_poly(sx, sy, collapse_zone(s, cz_factor))
    )
    if cz_ids:
        total += int(params["score_collapse_zone"])
        reasons.append(f"inside the collapse zone of {', '.join(cz_ids)}")

    damaged_cnt, near_cnt = rm.density_at(sx, sy)
    if (
        near_cnt >= int(params["density_min_structures"])
        and (damaged_cnt / near_cnt) >= float(params["density_threshold"])
    ):
        total += int(params["score_high_risk_area"])
        radius_g = f"{float(params['density_radius_m']):g}"
        reasons.append(
            f"in a high-risk area: {damaged_cnt} of {near_cnt} structures within {radius_g} m damaged"
        )

    if bool(survivor["partly_covered"]):
        total += int(params["score_partly_covered"])
        reasons.append("partly covered")

    body_heat = survivor["body_heat"]
    if body_heat is True:
        total += int(params["score_body_heat"])
        reasons.append("body heat seen")
    elif body_heat is False:
        reasons.append("no body heat seen")

    wait_min = math.floor((float(snapshot["time_s"]) - float(survivor["first_seen_s"])) / 60.0)
    if wait_min >= 1:
        wait_pts = min(
            int(params["score_waiting_max"]),
            int(wait_min * params["score_waiting_per_min"]),
        )
        total += wait_pts
        reasons.append(f"first seen {wait_min} min ago")

    confidence = float(survivor["confidence"])
    sightings = int(survivor["sightings"])
    if (
        confidence < float(params["unconfirmed_confidence"])
        or sightings < int(params["unconfirmed_sightings"])
    ):
        total += int(params["score_unconfirmed"])
        reasons.append(
            f"unconfirmed: confidence {confidence:.2f}, {sightings} sightings"
        )

    score = int(min(100, max(0, total)))
    if score >= int(params["level_critical"]):
        level = "critical"
    elif score >= int(params["level_high"]):
        level = "high"
    else:
        level = "standard"

    return {
        "id": str(survivor["id"]),
        "score": score,
        "level": level,
        "reasons": reasons,
    }
