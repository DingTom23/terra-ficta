"""Drawn reaches of the drainage network, split at sources and junctions."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DRAW_MIN_CELLS = 400


@dataclass(frozen=True)
class Reach:
    id: str
    start: tuple[int, int]
    end: tuple[int, int]
    path: tuple[tuple[float, float], ...]
    catchment_cells: float
    upstream: tuple[str, ...]
    downstream: str | None
    outlet: str | None


@dataclass
class Network:
    reaches: tuple[Reach, ...]
    by_cell: dict[tuple[int, int], str] = field(repr=False)


def _path(points, mouth):
    """Cut corners inside their own cells and keep junctions at the same point."""
    out = [points[0]]
    for prev, here, nxt in zip(points, points[1:], points[2:]):
        for x, y in (prev, nxt):
            out.append((0.75 * here[0] + 0.25 * x, 0.75 * here[1] + 0.25 * y))
    x, y = points[-1]
    if mouth:
        px, py = points[-2]
        x, y = (x + px) * 0.5, (y + py) * 0.5
    out.append((x, y))
    return tuple(out)


def build(world, min_cells=DRAW_MIN_CELLS):
    """Extract each drawable D8 edge once, in deterministic upstream reaches."""
    hh, ww = world.height.shape
    land = world.land.ravel()
    acc = world.accumulation.ravel()
    rec = world.drainage["receivers"].ravel()
    active = land & (acc > min_cells) & (rec >= 0)
    cells = np.flatnonzero(active)
    if not cells.size:
        return Network((), {})

    incoming = np.bincount(rec[cells], minlength=hh * ww)
    junctions = cells[incoming[cells] != 1]
    prefix = f"r{world.spec.seed}.{ww}x{hh}"

    def xy(cell):
        y, x = divmod(int(cell), ww)
        return x, y

    ids = {int(cell): f"{prefix}.{xy(cell)[0]}.{xy(cell)[1]}" for cell in junctions}
    paths = {}
    entering = {}
    for start in ids:
        path = [start]
        nxt = int(rec[start])
        while active[nxt] and incoming[nxt] == 1:
            path.append(nxt)
            nxt = int(rec[nxt])
        path.append(nxt)
        paths[start] = path
        entering.setdefault(nxt, []).append(ids[start])

    reaches, by_cell = [], {}
    for start, path in paths.items():
        end = path[-1]
        points = [xy(cell) for cell in path]
        downstream = ids.get(end)
        outlet = None
        if downstream is None:
            x, y = points[-1]
            if not land[end]:
                outlet = "sea"
            elif x in (0, ww - 1) or y in (0, hh - 1):
                outlet = "frame"
            else:
                outlet = "end"
        reach = Reach(ids[start], points[0], points[-1], _path(points, outlet == "sea"),
                      float(acc[path[-2]]), tuple(entering.get(start, ())), downstream, outlet)
        reaches.append(reach)
        for point in points[:-1]:
            by_cell[point] = reach.id
        if land[end] and not active[end]:
            by_cell.setdefault(points[-1], reach.id)
    return Network(tuple(reaches), by_cell)
