# command_post/planner/cli.py
"""Command-line interface for generating and reviewing command-post rescue plans."""

import argparse
import json
import os
import sys
from typing import Any

from command_post.planner import params as planner_params
from command_post.planner.plan import build_plan, review


def _build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser with plan and review subcommands."""
    parser = argparse.ArgumentParser(prog="command_post.planner.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Build a proposed rescue plan from a snapshot.")
    p_plan.add_argument("snapshot", help="Path to site snapshot JSON.")
    p_plan.add_argument("--params", dest="params_path", default=None, help="Path to parameters YAML.")
    p_plan.add_argument("--out", dest="out_path", default=None, help="Path to write plan JSON.")

    p_rev = sub.add_parser("review", help="Approve or reject a rescue plan.")
    p_rev.add_argument("plan_path", help="Path to plan JSON.")
    p_rev.add_argument("--decision", required=True, choices=["approve", "reject"])
    p_rev.add_argument("--by", required=True)
    p_rev.add_argument("--time-s", dest="time_s", required=True, type=float)
    p_rev.add_argument("--note", default="")
    p_rev.add_argument("--out", dest="out_path", required=True)

    return parser


def _print_plan(plan: dict[str, Any]) -> None:
    """Print the proposed rescue plan summary to stdout."""
    print(
        f"PROPOSED rescue plan {plan['plan_id']} "
        f"(snapshot t={float(plan['snapshot_time_s']):g} s). "
        "Suggestions only: a commander must approve."
    )
    print()
    for rank, surv in enumerate(plan["survivors"], start=1):
        print(f"{rank}. {surv['id']}  score {surv['score']} ({surv['level']})")
        for reason in surv["reasons"]:
            print(f"      - {reason}")
        route = surv["route"]
        if route["reachable"]:
            crosses_str = (
                ", ".join(route["crosses"]) if route["crosses"] else "nothing flagged"
            )
            near_str = (
                ", ".join(route["near_hazards"]) if route["near_hazards"] else "none"
            )
            print(
                f"      route {route['length_m']:.1f} m; "
                f"crosses: {crosses_str}; near: {near_str}"
            )
        else:
            print(f"      UNREACHABLE: {route['reason']}")
    print()
    for team_entry in plan["assignments"]:
        if team_entry["jobs"]:
            seq = " -> ".join(
                f"{j['id']} (arrive {j['arrive_s']} s)" for j in team_entry["jobs"]
            )
            print(f"{team_entry['team']}: {seq}")
        else:
            print(f"{team_entry['team']}: no assignment")


def _write_json(path: str, payload: dict[str, Any]) -> None:
    """Write a JSON dictionary deterministically with sort_keys=True."""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, indent=1, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    """Run the planner CLI and return a process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "plan":
            if args.params_path is not None:
                cfg = planner_params.load(args.params_path)
            else:
                default_cfg = planner_params.default_path()
                cfg = planner_params.load(
                    default_cfg if os.path.isfile(default_cfg) else None
                )
            with open(args.snapshot, "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
            plan = build_plan(snapshot, cfg)
            _print_plan(plan)
            if args.out_path is not None:
                _write_json(args.out_path, plan)
            return 0

        if args.command == "review":
            with open(args.plan_path, "r", encoding="utf-8") as fh:
                plan = json.load(fh)
            updated = review(
                plan,
                decision=args.decision,
                by=args.by,
                time_s=args.time_s,
                note=args.note,
            )
            _write_json(args.out_path, updated)
            print(f"{updated['plan_id']}: {updated['status']} by {args.by}")
            return 0
    except (ValueError, PermissionError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    return 2


if __name__ == "__main__":
    sys.exit(main())
