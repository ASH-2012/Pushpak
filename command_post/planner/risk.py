# command_post/planner/risk.py
"""Grid-based site risk map combining hazards, obstacles, collapse zones, and damage density."""

import math
from typing import Any

from command_post.planner.geometry import (
    Point,
    Poly,
    collapse_zone,
    point_in_poly,
    point_poly_dist,
    rect_corners,
)


def _poly_bbox(poly: Poly, pad: float = 0.0) -> tuple[float, float, float, float]:
    """Return an axis-aligned bounding box around poly expanded by pad."""
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return (min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad)


def _to_poly(raw: list[list[float]]) -> Poly:
    """Convert a list of [x, y] pairs into a Poly of float tuples."""
    return [(float(p[0]), float(p[1])) for p in raw]


class RiskMap:
    """Precomputed occupancy, hazard, collapse-zone, density, and traversal-cost grid."""

    def __init__(self, snapshot: dict[str, Any], params: dict[str, float | int]) -> None:
        """Build the site risk grid from a snapshot and planner parameters."""
        bounds = snapshot["bounds"]
        self.x_min = float(bounds["x_min"])
        self.x_max = float(bounds["x_max"])
        self.y_min = float(bounds["y_min"])
        self.y_max = float(bounds["y_max"])
        self.res = float(params["grid_resolution_m"])
        self.nx = round((self.x_max - self.x_min) / self.res)
        self.ny = round((self.y_max - self.y_min) / self.res)

        clearance = float(params["obstacle_clearance_m"])
        cz_factor = float(params["collapse_zone_factor"])
        cz_cost = float(params["collapse_zone_cost"])
        self._density_radius = float(params["density_radius_m"])
        self._density_threshold = float(params["density_threshold"])
        self._density_min = int(params["density_min_structures"])
        density_cost = float(params["density_cost"])

        hazard_entries: list[tuple[str, Poly, tuple[float, float, float, float]]] = []
        for h in snapshot["hazards"]:
            poly = _to_poly(h["polygon"])
            hazard_entries.append((str(h["id"]), poly, _poly_bbox(poly)))

        obstacle_entries: list[tuple[Poly, tuple[float, float, float, float]]] = []
        collapse_entries: list[tuple[str, Poly, tuple[float, float, float, float]]] = []
        self._structures: list[tuple[float, float, bool]] = []

        for s in snapshot["structures"]:
            sx = float(s["x"])
            sy = float(s["y"])
            damaged = bool(s["damaged"])
            base_z = float(s["base_z"])
            self._structures.append((sx, sy, damaged))
            if base_z == 0.0:
                foot = rect_corners(
                    sx, sy, float(s["length"]), float(s["width"]), float(s["yaw"])
                )
                obstacle_entries.append((foot, _poly_bbox(foot, clearance)))
                if damaged:
                    cz = collapse_zone(s, cz_factor)
                    collapse_entries.append((str(s["id"]), cz, _poly_bbox(cz)))

        for obs in snapshot["obstacles"]:
            poly = _to_poly(obs["polygon"])
            obstacle_entries.append((poly, _poly_bbox(poly, clearance)))

        total = self.nx * self.ny
        self._passable: list[bool] = [True] * total
        self._cost: list[float] = [1.0] * total
        self._collapse_ids: list[list[str]] = [[] for _ in range(total)]
        self._high_risk: list[bool] = [False] * total
        self._hazard_ids: list[list[str]] = [[] for _ in range(total)]

        for i in range(self.nx):
            cx = self.x_min + (i + 0.5) * self.res
            base_idx = i * self.ny
            for j in range(self.ny):
                cy = self.y_min + (j + 0.5) * self.res
                idx = base_idx + j

                h_ids: list[str] = []
                for hid, poly, (bx0, bx1, by0, by1) in hazard_entries:
                    if bx0 <= cx <= bx1 and by0 <= cy <= by1 and point_in_poly(cx, cy, poly):
                        h_ids.append(hid)
                h_ids.sort()

                blocked = False
                for poly, (bx0, bx1, by0, by1) in obstacle_entries:
                    if bx0 <= cx <= bx1 and by0 <= cy <= by1:
                        if point_poly_dist(cx, cy, poly) <= clearance:
                            blocked = True
                            break

                c_ids: list[str] = []
                for cid, poly, (bx0, bx1, by0, by1) in collapse_entries:
                    if bx0 <= cx <= bx1 and by0 <= cy <= by1 and point_in_poly(cx, cy, poly):
                        c_ids.append(cid)
                c_ids.sort()

                damaged_cnt, near_cnt = self.density_at(cx, cy)
                high_risk = (
                    near_cnt >= self._density_min
                    and (damaged_cnt / near_cnt) >= self._density_threshold
                )

                cell_cost = (
                    1.0
                    + (cz_cost if c_ids else 0.0)
                    + (density_cost if high_risk else 0.0)
                )

                self._hazard_ids[idx] = h_ids
                self._collapse_ids[idx] = c_ids
                self._high_risk[idx] = high_risk
                self._cost[idx] = cell_cost
                self._passable[idx] = (not h_ids) and (not blocked)

    def _idx(self, i: int, j: int) -> int:
        """Convert grid coordinates (i, j) to a flat array index."""
        return i * self.ny + j

    def cell_of(self, x: float, y: float) -> tuple[int, int]:
        """Return the grid cell (i, j) containing world point (x, y), clipped to bounds."""
        i = math.floor((x - self.x_min) / self.res)
        j = math.floor((y - self.y_min) / self.res)
        if i < 0:
            i = 0
        elif i >= self.nx:
            i = self.nx - 1
        if j < 0:
            j = 0
        elif j >= self.ny:
            j = self.ny - 1
        return (i, j)

    def centre(self, i: int, j: int) -> Point:
        """Return the world-frame centre of grid cell (i, j)."""
        return (
            self.x_min + (i + 0.5) * self.res,
            self.y_min + (j + 0.5) * self.res,
        )

    def passable(self, i: int, j: int) -> bool:
        """Return True if cell (i, j) is neither a hazard zone nor blocked."""
        return self._passable[self._idx(i, j)]

    def cost(self, i: int, j: int) -> float:
        """Return the traversal cost multiplier for cell (i, j)."""
        return self._cost[self._idx(i, j)]

    def collapse_ids(self, i: int, j: int) -> list[str]:
        """Return sorted structure ids whose collapse zones cover cell (i, j)."""
        return list(self._collapse_ids[self._idx(i, j)])

    def high_risk(self, i: int, j: int) -> bool:
        """Return True if cell (i, j) lies in a high-risk damage-density area."""
        return self._high_risk[self._idx(i, j)]

    def hazard_ids(self, i: int, j: int) -> list[str]:
        """Return sorted hazard ids covering cell (i, j)."""
        return list(self._hazard_ids[self._idx(i, j)])

    def density_at(self, x: float, y: float) -> tuple[int, int]:
        """Return (damaged_count, near_count) for structures within density_radius_m of (x, y)."""
        r = self._density_radius
        damaged_cnt = 0
        near_cnt = 0
        for sx, sy, damaged in self._structures:
            dx = x - sx
            if dx > r or dx < -r:
                continue
            dy = y - sy
            if dy > r or dy < -r:
                continue
            if math.hypot(dx, dy) <= r:
                near_cnt += 1
                if damaged:
                    damaged_cnt += 1
        return (damaged_cnt, near_cnt)
