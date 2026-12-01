# command_post/planner/geometry.py
"""Two-dimensional geometry helpers for footprints, polygons, and collapse zones."""

import math
from typing import Any

Point = tuple[float, float]
Poly = list[Point]


def rect_corners(
    cx: float, cy: float, length: float, width: float, yaw: float
) -> Poly:
    """Return the four world-frame corners of an oriented rectangle."""
    hl = length / 2.0
    hw = width / 2.0
    cos_y = math.cos(yaw)
    sin_y = math.sin(yaw)
    local = ((-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw))
    return [
        (cx + lx * cos_y - ly * sin_y, cy + lx * sin_y + ly * cos_y)
        for lx, ly in local
    ]


def point_in_poly(x: float, y: float, poly: Poly) -> bool:
    """Return True if point (x, y) is inside polygon poly using even-odd ray casting."""
    n = len(poly)
    if n < 3:
        return False
    inside = False
    x1, y1 = poly[-1]
    for x2, y2 in poly:
        if (y1 > y) != (y2 > y):
            x_intersect = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_intersect:
                inside = not inside
        x1, y1 = x2, y2
    return inside


def seg_point_dist(
    ax: float, ay: float, bx: float, by: float, px: float, py: float
) -> float:
    """Return the Euclidean distance from point (px, py) to segment (ax, ay)-(bx, by)."""
    dx = bx - ax
    dy = by - ay
    len_sq = dx * dx + dy * dy
    if len_sq == 0.0:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / len_sq
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def point_poly_dist(x: float, y: float, poly: Poly) -> float:
    """Return 0.0 if (x, y) is inside poly, otherwise distance to the nearest edge."""
    if point_in_poly(x, y, poly):
        return 0.0
    best = math.inf
    x1, y1 = poly[-1]
    for x2, y2 in poly:
        dist = seg_point_dist(x1, y1, x2, y2, x, y)
        if dist < best:
            best = dist
        x1, y1 = x2, y2
    return best


def collapse_zone(s: dict[str, Any], factor: float) -> Poly:
    """Return the sideways collapse-zone rectangle for a structure dictionary."""
    length = float(s["length"])
    width = float(s["width"])
    height = float(s["height"])
    yaw = float(s["yaw"])
    if length >= width:
        long_side = length
        thin_side = width
        zone_yaw = yaw
    else:
        long_side = width
        thin_side = length
        zone_yaw = yaw + math.pi / 2.0
    zone_width = thin_side + 2.0 * factor * height
    return rect_corners(
        float(s["x"]), float(s["y"]), long_side, zone_width, zone_yaw
    )
