# command_post/planner/tests/test_score.py
"""Unit tests for survivor criticality scores, levels, and written reasons."""

from typing import Any

from command_post.planner.risk import RiskMap
from command_post.planner.score import criticality


def test_fixture_scores_and_reasons(
    snapshot: dict[str, Any], params: dict[str, float | int], rm: RiskMap
) -> None:
    """Verify exact scores, levels, and reasons for all eight fixture survivors."""
    expected_scores: dict[str, tuple[int, str]] = {
        "s1": (43, "high"),
        "s2": (66, "critical"),
        "s3": (50, "high"),
        "s4": (42, "high"),
        "s5": (55, "high"),
        "s6": (72, "critical"),
        "s7": (53, "high"),
        "s8": (51, "high"),
    }
    expected_reasons: dict[str, list[str]] = {
        "s6": [
            "2.2 m from the downed_wire zone wire_01",
            "inside the collapse zone of s1_wall_fragment",
            "in a high-risk area: 3 of 3 structures within 10 m damaged",
            "partly covered",
            "first seen 7 min ago",
            "unconfirmed: confidence 0.58, 3 sightings",
        ],
        "s2": [
            "1.6 m from the downed_wire zone wire_01",
            "partly covered",
            "first seen 11 min ago",
        ],
        "s5": [
            "4.0 m from the water zone water_01",
            "inside the collapse zone of n1_wall_north, n1_wall_west",
            "in a high-risk area: 5 of 5 structures within 10 m damaged",
            "first seen 5 min ago",
            "unconfirmed: confidence 0.55, 2 sightings",
        ],
        "s7": [
            "2.5 m from the gas_leak zone gas_01",
            "inside the collapse zone of e1_wall_west",
            "first seen 3 min ago",
        ],
        "s8": [
            "0.7 m from the gas_leak zone gas_01",
            "first seen 1 min ago",
        ],
        "s3": [
            "1.7 m from the water zone water_01",
            "first seen 10 min ago",
        ],
        "s1": [
            "2.2 m from the water zone water_01",
            "in a high-risk area: 6 of 6 structures within 10 m damaged",
            "first seen 13 min ago",
        ],
        "s4": [
            "3.5 m from the water zone water_01",
            "in a high-risk area: 7 of 7 structures within 10 m damaged",
            "first seen 12 min ago",
        ],
    }

    for surv in snapshot["survivors"]:
        res = criticality(surv, snapshot, rm, params)
        sid = surv["id"]
        exp_score, exp_level = expected_scores[sid]
        assert res["score"] == exp_score
        assert res["level"] == exp_level
        assert res["reasons"] == expected_reasons[sid]


def test_body_heat_true_on_s3(
    snapshot: dict[str, Any], params: dict[str, float | int], rm: RiskMap
) -> None:
    """Verify body_heat True adds points and inserts the reason in rule order."""
    s3_copy = dict(next(s for s in snapshot["survivors"] if s["id"] == "s3"))
    s3_copy["body_heat"] = True
    res = criticality(s3_copy, snapshot, rm, params)
    assert res["score"] == 60
    assert res["level"] == "critical"
    assert res["reasons"] == [
        "1.7 m from the water zone water_01",
        "body heat seen",
        "first seen 10 min ago",
    ]


def test_survivor_inside_fire(
    snapshot: dict[str, Any], params: dict[str, float | int], rm: RiskMap
) -> None:
    """Verify a survivor inside fire_01 gets the inside-hazard reason and points."""
    surv = {
        "id": "s_fire",
        "x": 15.5,
        "y": 7.5,
        "error_m": 0.5,
        "confidence": 0.95,
        "first_seen_s": snapshot["time_s"],
        "sightings": 5,
        "partly_covered": False,
        "body_heat": None,
    }
    res = criticality(surv, snapshot, rm, params)
    assert "inside the fire zone fire_01" in res["reasons"]
    no_hazard_snap = dict(snapshot, hazards=[])
    base = criticality(surv, no_hazard_snap, rm, params)
    assert res["score"] - base["score"] == params["score_hazard_inside"]
