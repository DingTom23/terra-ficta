"""Roads.

A road is not a straight line between two towns: it is the cheapest way over
the ground, which means it follows valleys and refuses slopes.  So the network
is built in two steps -- a minimum spanning tree decides *which* towns are
connected, and an A* search over a terrain cost field decides *where* each road
actually goes.

Two towns on separate islands are not connected by a road, no matter how badly
the spanning tree wants them to be.  So the passable ground is split into
components first and each component gets its own tree.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

SQRT2 = math.sqrt(2.0)
WATER = 1e5


@dataclass
class Connection:
    a: int
    b: int
    path: list[tuple[int, int]]


def cost_field(height, land, factor=3):
    """Terrain cost at reduced resolution: flat valley floor is cheap."""
    hh, ww = height.shape
    H, W = max(1, hh // factor), max(1, ww // factor)
    h = height[: H * factor, : W * factor].reshape(H, factor, W, factor).mean(axis=(1, 3))
    l = land[: H * factor, : W * factor].reshape(H, factor, W, factor).mean(axis=(1, 3)) > 0.35
    gy, gx = np.gradient(h.astype(np.float64))
    slope = np.hypot(gx, gy)

    c = 1.0 + np.clip(np.maximum(h, 0) / 450.0, 0, 8) ** 1.4 + np.clip(slope / 35.0, 0, 5)
    return np.where(l, c, WATER), factor


def components(cost):
    """Label the connected passable regions of the cost grid."""
    H, W = cost.shape
    lab = np.zeros((H, W), dtype=np.int32)
    remaining = cost < WATER
    cur = 0
    while remaining.any():
        ys, xs = np.nonzero(remaining)
        y0, x0 = int(ys[0]), int(xs[0])
        cur += 1
        frontier = np.zeros((H, W), dtype=bool)
        frontier[y0, x0] = True
        lab[y0, x0] = cur
        remaining[y0, x0] = False
        while frontier.any():
            grow = np.zeros((H, W), dtype=bool)
            grow[1:, :] |= frontier[:-1, :]
            grow[:-1, :] |= frontier[1:, :]
            grow[:, 1:] |= frontier[:, :-1]
            grow[:, :-1] |= frontier[:, 1:]
            grow &= remaining
            lab[grow] = cur
            remaining &= ~grow
            frontier = grow
    return lab


def _astar(cost, start, goal, *, allow_corner_cut=True):
    H, W = cost.shape
    if not (0 <= start[0] < W and 0 <= start[1] < H and 0 <= goal[0] < W and 0 <= goal[1] < H):
        return None
    sx, sy = start
    gx, gy = goal
    if cost[sy, sx] >= WATER or cost[gy, gx] >= WATER:
        return None

    def h(x, y):
        dx, dy = abs(x - gx), abs(y - gy)
        return max(dx, dy) + (SQRT2 - 1.0) * min(dx, dy)

    open_heap = [(h(sx, sy), 0.0, sx, sy)]
    best = {(sx, sy): 0.0}
    came = {}
    while open_heap:
        _, g, x, y = heapq.heappop(open_heap)
        if g > best[(x, y)]:
            continue
        if (x, y) == (gx, gy):
            path = [(x, y)]
            while (x, y) in came:
                x, y = came[(x, y)]
                path.append((x, y))
            return path[::-1]
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < W and 0 <= ny < H):
                continue
            if cost[ny, nx] >= WATER:
                continue
            if (not allow_corner_cut and dx and dy
                    and (cost[y, nx] >= WATER or cost[ny, x] >= WATER)):
                continue
            step = SQRT2 if dx and dy else 1.0
            ng = g + step * cost[ny, nx]
            if ng >= best.get((nx, ny), math.inf):
                continue
            best[(nx, ny)] = ng
            came[(nx, ny)] = (x, y)
            heapq.heappush(open_heap, (ng + h(nx, ny), ng, nx, ny))
    return None


def _mst(points):
    """Prim's algorithm on Euclidean distance; returns index pairs."""
    n = len(points)
    if n < 2:
        return []
    in_tree = [False] * n
    best = [float("inf")] * n
    parent = [-1] * n
    best[0] = 0.0
    edges = []
    for _ in range(n):
        u, bu = -1, float("inf")
        for i in range(n):
            if not in_tree[i] and best[i] < bu:
                u, bu = i, best[i]
        if u < 0:
            break
        in_tree[u] = True
        if parent[u] >= 0:
            edges.append((parent[u], u))
        for v in range(n):
            if in_tree[v]:
                continue
            d = math.dist(points[u], points[v])
            if d < best[v]:
                best[v], parent[v] = d, u
    return edges


def _nearest_passable(cost, x, y, radius=8):
    """A coastal town can land in a mostly-water cell once downsampled."""
    H, W = cost.shape
    x = min(max(x, 0), W - 1)
    y = min(max(y, 0), H - 1)
    if cost[y, x] < WATER:
        return (x, y)
    best, bestd = None, 1e18
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            nx, ny = x + dx, y + dy
            if 0 <= nx < W and 0 <= ny < H and cost[ny, nx] < WATER:
                d = dx * dx + dy * dy
                if d < bestd:
                    best, bestd = (nx, ny), d
    return best


def connections(towns, height, land, factor=3):
    """Return a road path and its two indices into `towns` for each connection."""
    if len(towns) < 2:
        return []
    cost, f = cost_field(height, land, factor)
    lab = components(cost)

    pts = []
    for i, (x, y) in enumerate(towns):
        p = _nearest_passable(cost, int(x // f), int(y // f))
        if p is not None:
            pts.append((i, p))
    if len(pts) < 2:
        return []

    groups = {}
    for i, (_town, (x, y)) in enumerate(pts):
        groups.setdefault(int(lab[y, x]), []).append(i)

    paths = []
    for ids in groups.values():
        if len(ids) < 2:
            continue
        sub = [pts[i][1] for i in ids]
        for a, b in _mst(sub):
            p = _astar(cost, sub[a], sub[b])
            if p and len(p) > 1:
                paths.append(Connection(pts[ids[a]][0], pts[ids[b]][0],
                                        [(x * f, y * f) for x, y in p]))
    return paths


def build_roads(towns, height, land, factor=3):
    """Connect towns by a least-cost network. `towns` are (x, y) in cells."""
    return [edge.path for edge in connections(towns, height, land, factor)]


def land_path(points, height, land, factor):
    """Check a coarse path and refine it on the original land grid if needed."""
    path = [points[0]]
    for (x, y), (ex, ey) in zip(points, points[1:]):
        dx, dy = ex - x, ey - y
        steps = 2 * max(abs(dx), abs(dy))
        path.extend((x + dx * i / steps, y + dy * i / steps) for i in range(1, steps + 1))
    cells = [(round(x), round(y)) for x, y in path]
    if (all(land[y, x] for x, y in cells)
            and all(land[y, ex] and land[ey, x] for (x, y), (ex, ey) in zip(cells, cells[1:]))):
        return path

    xs, ys = zip(*points)
    hh, ww = height.shape
    pad = 8 * factor
    x0, x1 = max(0, min(xs) - pad), min(ww, max(xs) + pad + 1)
    y0, y1 = max(0, min(ys) - pad), min(hh, max(ys) + pad + 1)
    fine, _ = cost_field(height[y0:y1, x0:x1], land[y0:y1, x0:x1], factor=1)
    sx, sy = points[0]
    ex, ey = points[-1]
    leg = _astar(fine, (sx - x0, sy - y0), (ex - x0, ey - y0), allow_corner_cut=False)
    return [(x + x0, y + y0) for x, y in leg] if leg else []


def smooth(path, window=5):
    """Take the staircase out of a grid path."""
    if len(path) < window:
        return path
    a = np.array(path, dtype=np.float64)
    k = np.ones(window) / window
    x = np.convolve(a[:, 0], k, mode="same")
    y = np.convolve(a[:, 1], k, mode="same")
    x[:window] = a[:window, 0]
    y[:window] = a[:window, 1]
    x[-window:] = a[-window:, 0]
    y[-window:] = a[-window:, 1]
    return list(zip(x.tolist(), y.tolist()))
