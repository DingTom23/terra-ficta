"""Simulated trade between settlements along the atlas's land roads."""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from . import roads, sites
from .features import cell_km


# Colour and line weight convey the same three classes on the plate.
BANDS = (
    (0.00, (0.59, 0.42, 0.23), 1.15, "Light exchange"),
    (0.20, (0.62, 0.28, 0.15), 2.05, "Regular trade"),
    (0.55, (0.39, 0.12, 0.16), 3.35, "Main corridor"),
)


@dataclass
class Segment:
    a: int
    b: int
    path: list[tuple[float, float]]
    cost: float


def _flows(segments, hubs):
    """Add the demand between connected hub pairs to their cheapest route."""
    graph = {}
    for i, edge in enumerate(segments):
        graph.setdefault(edge.a, []).append((edge.b, i))
        graph.setdefault(edge.b, []).append((edge.a, i))
    flow = [0.0] * len(segments)
    for src, weight in sorted(hubs.items()):
        distances, previous = {src: 0.0}, {}
        queue = [(0.0, src)]
        while queue:
            cost, node = heapq.heappop(queue)
            if cost > distances[node]:
                continue
            for neighbour, index in graph.get(node, ()):
                next_cost = cost + segments[index].cost
                if next_cost < distances.get(neighbour, float("inf")):
                    distances[neighbour] = next_cost
                    previous[neighbour] = node, index
                    heapq.heappush(queue, (next_cost, neighbour))
        for dst, other_weight in sorted(hubs.items()):
            if dst <= src or dst not in distances:
                continue
            demand = weight * other_weight / max(25.0, distances[dst]) ** 1.2
            node = dst
            while node != src:
                node, index = previous[node]
                flow[index] += demand
    return flow


def plan(world, towns, factor=3):
    """Return validated road segments, relative flows, and the trading hubs."""
    fields = sites.fields(world)
    points = [(int(town.x), int(town.y)) for town in towns]
    hubs = {}
    for i, town in enumerate(towns):
        tags = sites.tags_at(fields, *points[i])
        port = "harbour" in tags or "river_mouth" in tags
        weight = (4.0 if town.capital else 3.0 if town.rank == 0 else 2.0 if town.rank == 1 else 0.0)
        if port and town.rank < 3:
            weight += 1.4
        if weight:
            hubs[i] = weight
    if len(hubs) < 2:
        return [], [], hubs

    land = world.land
    km_per_cell = cell_km(world)
    acc = world.accumulation
    threshold = max(400, float(np.percentile(acc[land], 99.6)))
    segments = []
    for edge in roads.connections(points, world.height, land, factor):
        path = roads.land_path([points[edge.a], *edge.path, points[edge.b]], world.height, land, factor)
        if len(path) < 2:
            continue
        x, y = np.rint(path).astype(int).T
        offsets = np.diff(path, axis=0) * km_per_cell
        distance = float(np.linalg.norm(offsets, axis=1).sum())
        climb = float(np.abs(np.diff(world.height[y, x])).sum())
        river = acc[y, x] >= threshold
        crossings = int(np.count_nonzero(river[1:] & ~river[:-1]))
        segments.append(Segment(edge.a, edge.b, path, distance + climb / 200.0 + 8.0 * crossings))
    flows = _flows(segments, hubs)
    maximum = max(flows, default=0.0)
    return segments, [flow / maximum if maximum else 0.0 for flow in flows], hubs
