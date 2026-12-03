"""The drawn river reaches retain the topology of the drainage cells."""

import numpy as np

from atlas.config import WorldSpec
from atlas.world import World


def test_river_reaches_share_a_junction_and_end_at_the_shore():
    height = np.full((4, 5), 4.0)
    height[3] = -1
    accum = np.zeros(height.size)
    rec = np.full(height.size, -1, dtype=int)
    for x, y, rx, ry, area in ((1, 0, 2, 1, 450), (3, 0, 2, 1, 500),
                                (2, 1, 2, 2, 970), (2, 2, 2, 3, 1100)):
        i = y * 5 + x
        rec[i], accum[i] = ry * 5 + rx, area
    world = World(WorldSpec(seed=8, width=5, height=4), height, {},
                  {"receivers": rec, "accumulation": accum.reshape(height.shape)})
    network = world.river_network()
    left, right, trunk = network.reaches
    assert left.downstream == right.downstream == trunk.id
    assert trunk.upstream == (left.id, right.id)
    assert left.path[-1] == right.path[-1] == trunk.path[0] == (2, 1)
    assert trunk.path[-1] == (2, 2.5) and trunk.outlet == "sea"
    assert trunk.catchment_cells == 1100
    assert network.by_cell[(2, 1)] == trunk.id
    assert world.river_network() is network
