# command_post/planner/plan.py
"""End-to-end rescue plan assembly, commander review workflow, and release gating."""

import copy
import hashlib
import json
import math
from typing import Any

from command_post.planner.risk import RiskMap
from command_post.planner.route import suggest_route
from command_post.planner.schedule import job_for, solve
from command_post.planner.score import criticality

SNAPSHOT_SCHEMA = "pushpak.site_snapshot.v1"
PLAN_SCHEMA = "pushpak.rescue_plan.v1"


def build_plan(
    snapshot: dict[str, Any], params: dict[str, float | int]
) -> dict[str, Any]:
    """Build a proposed rescue plan from a site snapshot and parameter mapping."""
    if snapshot.get("schema") != SNAPSHOT_SCHEMA:
        raise ValueError(f"unsupported snapshot schema: {snapshot.get('schema')!r}")

    rm = RiskMap(snapshot, params)
    entrance = (float(snapshot["entrance"]["x"]), float(snapshot["entrance"]["y"]))
    hazards = snapshot["hazards"]
    walk_speed = float(params["walk_speed_mps"])

    survivor_entries: list[dict[str, Any]] = []
    jobs: list[dict[str, Any]] = []
    unreachable: list[dict[str, str]] = []
    length_by_id: dict[str, float] = {}
    weight_by_id: dict[str, int] = {}

    for surv in snapshot["survivors"]:
        sid = str(surv["id"])
        goal = (float(surv["x"]), float(surv["y"]))
        route = suggest_route(rm, entrance, goal, hazards, params)
        crit = criticality(surv, snapshot, rm, params)
        survivor_entries.append(
            {
                "id": crit["id"],
                "score": crit["score"],
                "level": crit["level"],
                "reasons": crit["reasons"],
                "route": route,
            }
        )
        if route["reachable"]:
            job = job_for(sid, route, crit["score"], params)
            jobs.append(job)
            length_by_id[sid] = float(route["length_m"])
            weight_by_id[sid] = int(job["weight"])
        else:
            unreachable.append({"id": sid, "reason": str(route["reason"])})

    team_ids = [str(t["id"]) for t in snapshot["teams"]]
    sched = solve(jobs, team_ids, params)

    assignments: list[dict[str, Any]] = []
    for team_entry in sched["teams"]:
        ext_jobs: list[dict[str, Any]] = []
        for job in team_entry["jobs"]:
            sid = str(job["id"])
            arrive_s = int(job["start_s"]) + math.ceil(length_by_id[sid] / walk_speed)
            ext_jobs.append(
                {
                    "id": sid,
                    "start_s": int(job["start_s"]),
                    "end_s": int(job["end_s"]),
                    "arrive_s": int(arrive_s),
                    "weight": weight_by_id[sid],
                }
            )
        assignments.append({"team": team_entry["team"], "jobs": ext_jobs})

    survivor_entries.sort(key=lambda item: (-item["score"], item["id"]))
    unreachable.sort(key=lambda item: item["id"])

    digest_input = json.dumps(snapshot, sort_keys=True) + json.dumps(
        params, sort_keys=True
    )
    plan_id = hashlib.sha1(digest_input.encode("utf-8")).hexdigest()[:12]

    return {
        "schema": PLAN_SCHEMA,
        "plan_id": plan_id,
        "status": "proposed",
        "snapshot_time_s": snapshot["time_s"],
        "survivors": survivor_entries,
        "assignments": assignments,
        "unreachable": unreachable,
        "solver": {
            "status": sched["status"],
            "objective": sched["objective"],
        },
        "history": [
            {
                "status": "proposed",
                "by": "planner",
                "time_s": snapshot["time_s"],
                "note": "",
            }
        ],
    }


def review(
    plan: dict[str, Any],
    decision: str,
    by: str,
    time_s: float,
    note: str = "",
    order: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Apply a commander review decision and return a new updated plan dict."""
    if not isinstance(by, str) or not by.strip():
        raise ValueError("reviewer name must be a non-empty string")
    if decision not in ("approve", "reject", "edit"):
        raise ValueError(f"invalid decision: {decision!r}")

    current_status = plan.get("status")
    if current_status in ("approved", "rejected"):
        raise ValueError(f"plan already {current_status}")

    updated = copy.deepcopy(plan)

    if decision == "approve":
        updated["status"] = "approved"
    elif decision == "reject":
        updated["status"] = "rejected"
    else:
        if order is None or not isinstance(order, dict):
            raise ValueError("edit decision requires an order mapping")

        known_teams = [str(entry["team"]) for entry in updated["assignments"]]
        known_team_set = set(known_teams)
        order_team_set = set(order.keys())

        unknown_teams = sorted(order_team_set - known_team_set)
        if unknown_teams:
            raise ValueError(f"unknown team ids in order: {', '.join(unknown_teams)}")
        missing_teams = sorted(known_team_set - order_team_set)
        if missing_teams:
            raise ValueError(f"missing team ids in order: {', '.join(missing_teams)}")

        job_meta: dict[str, tuple[int, int, int]] = {}
        for entry in updated["assignments"]:
            for job in entry["jobs"]:
                sid = str(job["id"])
                duration = int(job["end_s"]) - int(job["start_s"])
                arrive_offset = int(job["arrive_s"]) - int(job["start_s"])
                weight = int(job["weight"])
                job_meta[sid] = (duration, arrive_offset, weight)

        seen_survivors: set[str] = set()
        for tid in known_teams:
            for sid in order[tid]:
                if sid not in job_meta:
                    raise ValueError(f"unknown assigned survivor in order: {sid}")
                if sid in seen_survivors:
                    raise ValueError(f"duplicate survivor in order: {sid}")
                seen_survivors.add(sid)

        missing_survivors = sorted(set(job_meta.keys()) - seen_survivors)
        if missing_survivors:
            raise ValueError(
                f"missing assigned survivors in order: {', '.join(missing_survivors)}"
            )

        new_assignments: list[dict[str, Any]] = []
        objective = 0
        for tid in known_teams:
            cursor = 0
            team_jobs: list[dict[str, Any]] = []
            for sid in order[tid]:
                duration, arrive_offset, weight = job_meta[sid]
                start_s = cursor
                end_s = cursor + duration
                arrive_s = start_s + arrive_offset
                team_jobs.append(
                    {
                        "id": sid,
                        "start_s": start_s,
                        "end_s": end_s,
                        "arrive_s": arrive_s,
                        "weight": weight,
                    }
                )
                objective += weight * end_s
                cursor = end_s
            new_assignments.append({"team": tid, "jobs": team_jobs})

        updated["assignments"] = new_assignments
        updated["solver"] = {"status": "EDITED", "objective": int(objective)}
        updated["status"] = "proposed"

    updated["history"].append(
        {
            "status": updated["status"],
            "by": by,
            "time_s": time_s,
            "note": note,
        }
    )
    return updated


def release(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Release per-team rescue instructions only after commander approval."""
    if plan.get("status") != "approved":
        raise PermissionError("plan is not approved by a commander")

    waypoints_by_id: dict[str, list[list[float]]] = {
        str(s["id"]): copy.deepcopy(s["route"]["waypoints"])
        for s in plan["survivors"]
        if s["route"].get("reachable")
    }

    instructions: list[dict[str, Any]] = []
    for team_entry in plan["assignments"]:
        surv_list = [
            {
                "id": str(job["id"]),
                "arrive_s": int(job["arrive_s"]),
                "waypoints": copy.deepcopy(waypoints_by_id[str(job["id"])]),
            }
            for job in team_entry["jobs"]
        ]
        instructions.append({"team": str(team_entry["team"]), "survivors": surv_list})
    return instructions
