# command_post/planner/tests/test_schedule.py
"""Unit tests for CP-SAT rescue scheduling against brute-force optima."""

from typing import Any

from command_post.planner.plan import build_plan
from command_post.planner.schedule import brute_force, solve


def test_single_team_smith_order(params: dict[str, float | int]) -> None:
    """Verify single-team objective and job ordering match Smith's rule."""
    jobs = [
        {"id": "a", "duration_s": 100, "weight": 10},
        {"id": "b", "duration_s": 50, "weight": 40},
        {"id": "c", "duration_s": 200, "weight": 15},
    ]
    res = solve(jobs, ["team_1"], params)
    assert res["objective"] == 8750
    assert res["objective"] == brute_force(jobs, ["team_1"])
    order = [j["id"] for j in res["teams"][0]["jobs"]]
    assert order == ["b", "a", "c"]


def test_two_teams_six_jobs(params: dict[str, float | int]) -> None:
    """Verify two-team six-job schedule matches brute-force with no overlaps."""
    durations = [300, 120, 450, 200, 90, 360]
    weights = [12, 30, 15, 22, 40, 11]
    jobs = [
        {"id": f"j{i}", "duration_s": d, "weight": w}
        for i, (d, w) in enumerate(zip(durations, weights), start=1)
    ]
    team_ids = ["team_1", "team_2"]
    res = solve(jobs, team_ids, params)
    assert res["objective"] == brute_force(jobs, team_ids)

    seen: list[str] = []
    for team_entry in res["teams"]:
        prev_end = 0
        for job in team_entry["jobs"]:
            assert job["start_s"] >= prev_end
            prev_end = job["end_s"]
            seen.append(job["id"])
    assert sorted(seen) == sorted(j["id"] for j in jobs)


def test_fixture_plan_matches_brute_force(
    snapshot: dict[str, Any], params: dict[str, float | int]
) -> None:
    """Verify the fixture plan solver objective matches brute-force on the same jobs."""
    plan = build_plan(snapshot, params)
    jobs = [
        {
            "id": j["id"],
            "duration_s": j["end_s"] - j["start_s"],
            "weight": j["weight"],
        }
        for team_entry in plan["assignments"]
        for j in team_entry["jobs"]
    ]
    team_ids = [t["id"] for t in snapshot["teams"]]
    assert plan["solver"]["objective"] == brute_force(jobs, team_ids)
    assert plan["solver"]["status"] == "OPTIMAL"
