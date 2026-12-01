# command_post/planner/route.py
"""A* grid pathfinding and suggested walking route generation."""

from collections import deque
import heapq
import math
from typing import Any

from command_post.planner.geometry import Point, Poly, point_poly_dist
from command_post.planner.risk import RiskMap

_SQRT2 = math.sqrt(2.0)
_NEIGHBOURS: tuple[tuple[int, int], ...] = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


def astar(
    rm: RiskMap, start_cell: tuple[int, int], goal_cell: tuple[int, int]
) -> list[tuple[int, int]] | None:
    """Find a minimum-cost 8-connected path between passable grid cells, or None."""
    if not rm.passable(*start_cell) or not rm.passable(*goal_cell):
        return None
    if start_cell == goal_cell:
        return [start_cell]

    gx, gy = rm.centre(*goal_cell)
    sx, sy = rm.centre(*start_cell)
    res = rm.res
    diag = res * _SQRT2

    g_score: dict[tuple[int, int], float] = {start_cell: 0.0}
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    counter = 0
    open_heap: list[tuple[float, float, int, tuple[int, int]]] = [
        (math.hypot(sx - gx, sy - gy), 0.0, counter, start_cell)
    ]
    counter += 1

    while open_heap:
        _, g, _, cell = heapq.heappop(open_heap)
        if cell == goal_cell:
            path: list[tuple[int, int]] = [cell]
            while cell in came_from:
                cell = came_from[cell]
                path.append(cell)
            path.reverse()
            return path
        if g > g_score.get(cell, math.inf):
            continue

        ci, cj = cell
        c_cost = rm.cost(ci, cj)
        for di, dj in _NEIGHBOURS:
            ni = ci + di
            nj = cj + dj
            if not (0 <= ni < rm.nx and 0 <= nj < rm.ny):
                continue
            if not rm.passable(ni, nj):
                continue
            if di != 0 and dj != 0:
                if not (rm.passable(ci + di, cj) and rm.passable(ci, cj + dj)):
                    continue
                step_len = diag
            else:
                step_len = res

            nb = (ni, nj)
            step_cost = step_len * (c_cost + rm.cost(ni, nj)) / 2.0
            tentative_g = g + step_cost
            if tentative_g < g_score.get(nb, math.inf):
                g_score[nb] = tentative_g
                came_from[nb] = cell
                nx_c, ny_c = rm.centre(ni, nj)
                f = tentative_g + math.hypot(nx_c - gx, ny_c - gy)
                heapq.heappush(open_heap, (f, tentative_g, counter, nb))
                counter += 1

    return None


def _nearest_passable(
    rm: RiskMap, origin_cell: tuple[int, int], origin_pt: Point, max_dist_m: float = 1.0
) -> tuple[int, int] | None:
    """Find the nearest passable cell by 8-neighbour BFS within max_dist_m of origin_pt."""
    queue: deque[tuple[int, int]] = deque([origin_cell])
    visited: set[tuple[int, int]] = {origin_cell}
    expand_limit = max_dist_m + rm.res

    while queue:
        ci, cj = queue.popleft()
        if rm.passable(ci, cj):
            cx, cy = rm.centre(ci, cj)
            if math.hypot(cx - origin_pt[0], cy - origin_pt[1]) <= max_dist_m:
                return (ci, cj)
        for di, dj in _NEIGHBOURS:
            ni = ci + di
            nj = cj + dj
            nb = (ni, nj)
            if not (0 <= ni < rm.nx and 0 <= nj < rm.ny) or nb in visited:
                continue
            ncx, ncy = rm.centre(ni, nj)
            if math.hypot(ncx - origin_pt[0], ncy - origin_pt[1]) <= expand_limit:
                visited.add(nb)
                queue.append(nb)

    return None


def suggest_route(
    rm: RiskMap,
    start: Point,
    goal: Point,
    hazards: list[dict[str, Any]],
    params: dict[str, float | int],
) -> dict[str, Any]:
    """Compute a suggested walking route and hazard annotations between start and goal."""
    s_cell = rm.cell_of(start[0], start[1])
    g_cell = rm.cell_of(goal[0], goal[1])

    goal_hazards = sorted(rm.hazard_ids(*g_cell))
    if goal_hazards:
        hid = goal_hazards[0]
        htype = next((str(h["type"]) for h in hazards if h["id"] == hid), "hazard")
        return {"reachable": False, "reason": f"inside the {htype} zone {hid}"}

    if not rm.passable(*s_cell) and not rm.hazard_ids(*s_cell):
        found = _nearest_passable(rm, s_cell, start)
        if found is None:
            return {"reachable": False, "reason": "no free ground within 1.0 m"}
        s_cell = found

    if not rm.passable(*g_cell):
        found = _nearest_passable(rm, g_cell, goal)
        if found is None:
            return {"reachable": False, "reason": "no free ground within 1.0 m"}
        g_cell = found

    path = astar(rm, s_cell, g_cell)
    if path is None:
        return {"reachable": False, "reason": "no passable path"}

    res = rm.res
    diag = res * _SQRT2
    length_m = 0.0
    total_cost = 0.0
    for k in range(len(path) - 1):
        a = path[k]
        b = path[k + 1]
        step_len = diag if (a[0] != b[0] and a[1] != b[1]) else res
        length_m += step_len
        total_cost += step_len * (rm.cost(*a) + rm.cost(*b)) / 2.0

    raw_waypoints: list[Point] = [start]
    for k in range(1, len(path) - 1):
        d_prev = (path[k][0] - path[k - 1][0], path[k][1] - path[k - 1][1])
        d_next = (path[k + 1][0] - path[k][0], path[k + 1][1] - path[k][1])
        if d_prev != d_next:
            raw_waypoints.append(rm.centre(*path[k]))
    raw_waypoints.append(goal)
    waypoints = [[round(x, 2), round(y, 2)] for x, y in raw_waypoints]

    collapse_seen: set[str] = set()
    any_high_risk = False
    path_centres: list[Point] = []
    path_hazard_ids: set[str] = set()
    for cell in path:
        path_centres.append(rm.centre(*cell))
        for cid in rm.collapse_ids(*cell):
            collapse_seen.add(f"collapse_zone:{cid}")
        if rm.high_risk(*cell):
            any_high_risk = True
        for hid in rm.hazard_ids(*cell):
            path_hazard_ids.add(hid)

    crosses = sorted(collapse_seen)
    if any_high_risk:
        crosses.append("high_risk_area")

    warn_m = float(params["route_warn_m"])
    near_hazards: list[str] = []
    for h in hazards:
        hid = str(h["id"])
        if hid in path_hazard_ids:
            continue
        poly: Poly = [(float(p[0]), float(p[1])) for p in h["polygon"]]
        if any(point_poly_dist(cx, cy, poly) <= warn_m for cx, cy in path_centres):
            near_hazards.append(hid)
    near_hazards.sort()

    return {
        "reachable": True,
        "length_m": round(length_m, 2),
        "cost": round(total_cost, 2),
        "waypoints": waypoints,
        "crosses": crosses,
        "near_hazards": near_hazards,
    }
