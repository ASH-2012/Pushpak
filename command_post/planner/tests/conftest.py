# command_post/planner/tests/conftest.py
"""Shared pytest fixtures for the command-post planner test suite."""

import json
from pathlib import Path
from typing import Any

import pytest

from command_post.planner import params as planner_params
from command_post.planner.risk import RiskMap

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "site_snapshot.json"


@pytest.fixture(scope="session")
def snapshot() -> dict[str, Any]:
    """Load the site snapshot test fixture."""
    with open(FIXTURE_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(scope="session")
def params() -> dict[str, float | int]:
    """Return a copy of the default planner parameters."""
    return dict(planner_params.DEFAULTS)


@pytest.fixture(scope="session")
def rm(snapshot: dict[str, Any], params: dict[str, float | int]) -> RiskMap:
    """Build the fixture RiskMap once per test session."""
    return RiskMap(snapshot, params)
