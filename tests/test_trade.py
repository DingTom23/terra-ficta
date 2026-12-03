"""A route carries shared traffic, and a disconnected port is not a shortcut."""

from atlas.trade import Segment, _flows


def test_trade_takes_the_cheaper_route_and_leaves_an_island_disconnected():
    segments = [Segment(0, 1, [], 20), Segment(1, 2, [], 20),
                Segment(0, 2, [], 100), Segment(3, 4, [], 10)]
    flows = _flows(segments, {0: 2, 1: 1, 2: 2, 3: 4})
    assert flows[0] == flows[1] > 0
    assert flows[2:] == [0, 0]
