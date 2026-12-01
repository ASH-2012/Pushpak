# command_post/planner/tests/test_risk.py
"""Unit tests for RiskMap grid dimensions, occupancy, collapse zones, and density."""

from command_post.planner.risk import RiskMap


def test_grid_dimensions(rm: RiskMap) -> None:
    """Verify the fixture grid size is 112 by 88 cells."""
    assert rm.nx == 112
    assert rm.ny == 88


def test_passability_and_hazards(rm: RiskMap) -> None:
    """Verify entrance passability, fire no-go cell, and wall obstacle blocking."""
    assert rm.passable(*rm.cell_of(2.0, 0.0))

    fire_cell = rm.cell_of(15.5, 7.5)
    assert not rm.passable(*fire_cell)
    assert "fire_01" in rm.hazard_ids(*fire_cell)

    wall_cell = rm.cell_of(7.0, 9.875)
    assert not rm.passable(*wall_cell)


def test_collapse_ids(rm: RiskMap) -> None:
    """Verify collapse-zone membership at known fixture points."""
    assert rm.collapse_ids(*rm.cell_of(12.8, -0.8)) == ["e1_wall_west"]
    assert rm.collapse_ids(*rm.cell_of(7.0, -6.6)) == ["s1_wall_fragment"]
    assert rm.collapse_ids(*rm.cell_of(5.5, 2.5)) == []


def test_density_at(rm: RiskMap) -> None:
    """Verify structure damage-density counts at known fixture points."""
    assert rm.density_at(5.5, 2.5) == (6, 6)
    assert rm.density_at(7.5, -2.6) == (5, 7)
