# command_post/planner/tests/test_plan.py
"""Unit tests for parameter loading, plan building, commander review, release, and CLI."""

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from command_post.planner import params as planner_params
from command_post.planner.cli import main as cli_main
from command_post.planner.plan import build_plan, release, review
from command_post.planner.tests.conftest import FIXTURE_PATH


def test_params_load_valid_and_unknown(tmp_path: Path) -> None:
    """Verify YAML parameter overrides and rejection of unknown keys."""
    valid_yaml = tmp_path / "valid.yaml"
    valid_yaml.write_text(
        "pushpak_brain:\n"
        "  ros__parameters:\n"
        "    kp: 0.8\n"
        "command_post_planner:\n"
        "  ros__parameters:\n"
        "    rescue_time_s: 120\n",
        encoding="utf-8",
    )
    loaded = planner_params.load(str(valid_yaml))
    assert loaded["rescue_time_s"] == 120
    for key, val in planner_params.DEFAULTS.items():
        if key != "rescue_time_s":
            assert loaded[key] == val

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        "command_post_planner:\n"
        "  ros__parameters:\n"
        "    nonsense: 1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="nonsense"):
        planner_params.load(str(bad_yaml))


def test_build_plan_fixture_structure_and_determinism(
    snapshot: dict[str, Any], params: dict[str, float | int]
) -> None:
    """Verify fixture plan ranking, assignments, history, plan_id, and determinism."""
    plan_a = build_plan(snapshot, params)
    plan_b = build_plan(snapshot, params)

    assert plan_a["status"] == "proposed"
    assert [s["id"] for s in plan_a["survivors"]] == [
        "s6",
        "s2",
        "s5",
        "s7",
        "s8",
        "s3",
        "s1",
        "s4",
    ]
    assert len(plan_a["assignments"]) == 2
    assert sum(len(t["jobs"]) for t in plan_a["assignments"]) == 8
    assert plan_a["unreachable"] == []
    assert len(plan_a["history"]) == 1
    assert plan_a["history"][0]["by"] == "planner"

    assert len(plan_a["plan_id"]) == 12
    assert all(ch in "0123456789abcdef" for ch in plan_a["plan_id"])
    assert json.dumps(plan_a, sort_keys=True) == json.dumps(plan_b, sort_keys=True)


def test_release_and_review_workflow(
    snapshot: dict[str, Any], params: dict[str, float | int]
) -> None:
    """Verify release gating, approval, rejection, immutability, and error handling."""
    plan = build_plan(snapshot, params)
    plan_orig = copy.deepcopy(plan)

    with pytest.raises(PermissionError):
        release(plan)

    approved = review(plan, "approve", by="Commander A", time_s=1000.0)
    assert approved["status"] == "approved"
    assert len(approved["history"]) == 2
    assert plan == plan_orig

    released = release(approved)
    assert len(released) == 2
    for rel_team, ass_team in zip(released, approved["assignments"]):
        assert rel_team["team"] == ass_team["team"]
        assert [s["id"] for s in rel_team["survivors"]] == [
            j["id"] for j in ass_team["jobs"]
        ]

    with pytest.raises(ValueError):
        review(approved, "reject", by="Commander B", time_s=1005.0)

    rejected = review(plan, "reject", by="Commander A", time_s=1000.0)
    assert rejected["status"] == "rejected"
    with pytest.raises(ValueError):
        review(rejected, "approve", by="Commander B", time_s=1005.0)


def test_review_edit_and_validation(
    snapshot: dict[str, Any], params: dict[str, float | int]
) -> None:
    """Verify commander edit resequencing and validation errors."""
    plan = build_plan(snapshot, params)
    team_1 = plan["assignments"][0]["team"]
    team_2 = plan["assignments"][1]["team"]
    ranked_ids = [s["id"] for s in plan["survivors"]]

    edited = review(
        plan,
        "edit",
        by="Commander A",
        time_s=950.0,
        order={team_1: ranked_ids, team_2: []},
    )
    assert edited["status"] == "proposed"
    assert edited["solver"]["status"] == "EDITED"
    assert edited["assignments"][1]["jobs"] == []

    cursor = 0
    for job, expected_id in zip(edited["assignments"][0]["jobs"], ranked_ids):
        assert job["id"] == expected_id
        assert job["start_s"] == cursor
        cursor = job["end_s"]

    with pytest.raises(ValueError):
        review(plan, "approve", by="", time_s=960.0)

    with pytest.raises(ValueError):
        review(
            plan,
            "edit",
            by="Commander A",
            time_s=960.0,
            order={team_1: ranked_ids[:-1], team_2: []},
        )


def test_cli_plan_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify the CLI plan subcommand writes valid JSON and prints the proposed header."""
    out_file = tmp_path / "plan.json"
    code = cli_main(["plan", str(FIXTURE_PATH), "--out", str(out_file)])
    assert code == 0

    captured = capsys.readouterr()
    first_line = captured.out.splitlines()[0]
    assert first_line.startswith("PROPOSED rescue plan")

    parsed = json.loads(out_file.read_text(encoding="utf-8"))
    assert parsed["schema"] == "pushpak.rescue_plan.v1"
