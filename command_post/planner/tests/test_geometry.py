# command_post/planner/tests/test_geometry.py
"""Unit tests for 2D geometry primitives and collapse-zone rectangles."""

import math

import pytest

from command_post.planner.geometry import collapse_zone, point_poly_dist, rect_corners


def test_rect_corners_rotated() -> None:
    """Verify oriented rectangle corners for a 90-degree rotation."""
    corners = rect_corners(1.0, 2.0, 2.0, 1.0, math.pi / 2.0)
    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]
    assert min(xs) == pytest.approx(0.5)
    assert max(xs) == pytest.approx(1.5)
    assert min(ys) == pytest.approx(1.0)
    assert max(ys) == pytest.approx(3.0)


def test_point_poly_dist() -> None:
    """Verify distance is 0 inside a square and exact outside."""
    square = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
    assert point_poly_dist(0.0, 0.0, square) == pytest.approx(0.0)
    assert point_poly_dist(3.0, 0.0, square) == pytest.approx(2.0)


def test_collapse_zone_orientations() -> None:
    """Verify sideways collapse-zone extent for horizontal and vertical walls."""
    s_horiz = {"x": 0, "y": 0, "yaw": 0, "length": 4, "width": 0.2, "height": 2}
    cz_h = collapse_zone(s_horiz, 1.5)
    assert min(p[0] for p in cz_h) == pytest.approx(-2.0)
    assert max(p[0] for p in cz_h) == pytest.approx(2.0)
    assert min(p[1] for p in cz_h) == pytest.approx(-3.1)
    assert max(p[1] for p in cz_h) == pytest.approx(3.1)

    s_vert = {"x": 0, "y": 0, "yaw": 0, "length": 0.2, "width": 4, "height": 2}
    cz_v = collapse_zone(s_vert, 1.5)
    assert min(p[0] for p in cz_v) == pytest.approx(-3.1)
    assert max(p[0] for p in cz_v) == pytest.approx(3.1)
    assert min(p[1] for p in cz_v) == pytest.approx(-2.0)
    assert max(p[1] for p in cz_v) == pytest.approx(2.0)
