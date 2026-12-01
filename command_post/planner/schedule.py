# command_post/planner/schedule.py
"""Rescue-team job scheduling using OR-Tools CP-SAT and an exact brute-force reference."""

import itertools
import math
from typing import Any

from ortools.sat.python import cp_model


def job_for(
    survivor_id: str,
    route: dict[str, Any],
    score: int,
    params: dict[str, float | int],
) -> dict[str, Any]:
    """Build a scheduling job dict from a reachable route and criticality score."""
    length_m = float(route["length_m"])
    walk_s = length_m / float(params["walk_speed_mps"])
    carry_s = length_m / float(params["carry_speed_mps"])
    rescue_s = float(params["rescue_time_s"])
    duration_s = math.ceil(walk_s + rescue_s + carry_s)
    weight = round(10 * (1 + float(params["weight_per_score_point"]) * score))
    return {"id": survivor_id, "duration_s": int(duration_s), "weight": int(weight)}


def solve(
    jobs: list[dict[str, Any]],
    team_ids: list[str],
    params: dict[str, float | int],
) -> dict[str, Any]:
    """Assign and sequence jobs across teams to minimise weighted completion time."""
    if not jobs:
        return {
            "status": "OPTIMAL",
            "objective": 0,
            "teams": [{"team": tid, "jobs": []} for tid in team_ids],
        }
    if not team_ids:
        raise ValueError("at least one rescue team is required")

    model = cp_model.CpModel()
    horizon = sum(int(j["duration_s"]) for j in jobs)
    n_jobs = len(jobs)
    n_teams = len(team_ids)

    presence: dict[tuple[int, int], Any] = {}
    starts: dict[tuple[int, int], Any] = {}
    ends: list[Any] = []
    team_intervals: list[list[Any]] = [[] for _ in range(n_teams)]

    for i, job in enumerate(jobs):
        dur = int(job["duration_s"])
        end_var = model.NewIntVar(0, horizon, f"end_{i}")
        ends.append(end_var)
        for k in range(n_teams):
            x_var = model.NewBoolVar(f"x_{i}_{k}")
            s_var = model.NewIntVar(0, horizon, f"s_{i}_{k}")
            iv = model.NewOptionalFixedSizeIntervalVar(
                s_var, dur, x_var, f"iv_{i}_{k}"
            )
            presence[(i, k)] = x_var
            starts[(i, k)] = s_var
            team_intervals[k].append(iv)
            model.Add(end_var == s_var + dur).OnlyEnforceIf(x_var)
        model.Add(sum(presence[(i, k)] for k in range(n_teams)) == 1)

    for k in range(n_teams):
        model.AddNoOverlap(team_intervals[k])

    # Dominance: for any fixed assignment, ordering each team's jobs by duration / weight
    # (Smith's rule) is optimal, so only that order is searched. Teams are interchangeable,
    # so the first job in that order goes to the first team. Both cut the search without
    # losing an optimum, which lets the solver prove optimality instead of timing out.
    smith = sorted(range(n_jobs), key=lambda i: (int(jobs[i]["duration_s"]) / int(jobs[i]["weight"]),
                                                 str(jobs[i]["id"])))
    for k in range(n_teams):
        for a, i in enumerate(smith):
            for j in smith[a + 1:]:
                model.Add(starts[(j, k)] >= starts[(i, k)] + int(jobs[i]["duration_s"])).OnlyEnforceIf(
                    [presence[(i, k)], presence[(j, k)]])
    model.Add(presence[(smith[0], 0)] == 1)

    model.Minimize(sum(int(jobs[i]["weight"]) * ends[i] for i in range(n_jobs)))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(params["solver_time_limit_s"])
    solver.parameters.num_workers = 1
    solver.parameters.random_seed = 0

    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"solver failed with status {solver.StatusName(status)}")

    status_label = "OPTIMAL" if status == cp_model.OPTIMAL else "FEASIBLE"
    teams_out: list[dict[str, Any]] = []
    for k, tid in enumerate(team_ids):
        assigned: list[dict[str, Any]] = []
        for i, job in enumerate(jobs):
            if solver.Value(presence[(i, k)]) == 1:
                assigned.append(
                    {
                        "id": str(job["id"]),
                        "start_s": int(solver.Value(starts[(i, k)])),
                        "end_s": int(solver.Value(ends[i])),
                    }
                )
        assigned.sort(key=lambda item: (item["start_s"], item["id"]))
        teams_out.append({"team": tid, "jobs": assigned})

    return {
        "status": status_label,
        "objective": int(round(solver.ObjectiveValue())),
        "teams": teams_out,
    }


def brute_force(jobs: list[dict[str, Any]], team_ids: list[str]) -> int:
    """Return the exact minimum weighted completion time by enumerating all team assignments."""
    if not jobs:
        return 0
    n_teams = len(team_ids)
    best: int | None = None

    for assignment in itertools.product(range(n_teams), repeat=len(jobs)):
        buckets: list[list[dict[str, Any]]] = [[] for _ in range(n_teams)]
        for job, team_idx in zip(jobs, assignment):
            buckets[team_idx].append(job)

        obj = 0
        for bucket in buckets:
            bucket.sort(key=lambda j: (j["duration_s"] / j["weight"], j["id"]))
            elapsed = 0
            for job in bucket:
                elapsed += int(job["duration_s"])
                obj += int(job["weight"]) * elapsed

        if best is None or obj < best:
            best = obj

    return int(best if best is not None else 0)
