# command_post/planner/tests/test_route.py
"""Unit tests for A* pathfinding and suggested walking routes."""

from typing import Any

from command_post.planner.risk import RiskMap
from command_post.planner.route import astar, suggest_route


def test_all_fixture_survivors_reachable(
    snapshot: dict[str, Any], params: dict[str, float | int], rm: RiskMap
) -> None:
    """Verify every fixture survivor has a passable A* path and reachable suggested route."""
    entrance = (float(snapshot["entrance"]["x"]), float(snapshot["entrance"]["y"]))
    start_cell = rm.cell_of(*entrance)
    for surv in snapshot["survivors"]:
        goal = (float(surv["x"]), float(surv["y"]))
        route = suggest_route(rm, entrance, goal, snapshot["hazards"], params)
        assert route["reachable"] is True

        path = astar(rm, start_cell, rm.cell_of(*goal))
        assert path is not None
        assert all(rm.passable(*cell) for cell in path)


def test_route_s7_crosses_collapse_zone(
    snapshot: dict[str, Any], params: dict[str, float | int], rm: RiskMap
) -> None:
    """Verify the suggested route to s7 flags collapse_zone:e1_wall_west."""
    entrance = (float(snapshot["entrance"]["x"]), float(snapshot["entrance"]["y"]))
    s7 = next(s for s in snapshot["survivors"] if s["id"] == "s7")
    route = suggest_route(
        rm, entrance, (float(s7["x"]), float(s7["y"])), snapshot["hazards"], params
    )
    assert route["reachable"] is True
    assert "collapse_zone:e1_wall_west" in route["crosses"]


def test_goal_inside_fire_unreachable(
    snapshot: dict[str, Any], params: dict[str, float | int], rm: RiskMap
) -> None:
    """Verify a goal inside the fire polygon is rejected with the exact hazard reason."""
    entrance = (float(snapshot["entrance"]["x"]), float(snapshot["entrance"]["y"]))
    route = suggest_route(rm, entrance, (15.5, 7.5), snapshot["hazards"], params)
    assert route == {"reachable": False, "reason": "inside the fire zone fire_01"}


def test_route_determinism(
    snapshot: dict[str, Any], params: dict[str, float | int], rm: RiskMap
) -> None:
    """Verify repeated route calls produce identical dictionaries."""
    entrance = (float(snapshot["entrance"]["x"]), float(snapshot["entrance"]["y"]))
    s1 = next(s for s in snapshot["survivors"] if s["id"] == "s1")
    goal = (float(s1["x"]), float(s1["y"]))
    first = suggest_route(rm, entrance, goal, snapshot["hazards"], params)
    second = suggest_route(rm, entrance, goal, snapshot["hazards"], params)
    assert first == second
