from types import SimpleNamespace

import numpy as np

from avmap.roadedge import right_edge
from avtrain.closedloop import DriveMonitor


def line(y, width, z=0.0, n=30):
    x = np.arange(n) * 2.0
    return np.column_stack([x, np.full(n, y), np.full(n, z), np.full(n, width)])


def road(nodes):
    return SimpleNamespace(nodes=nodes, drivability=1.0)


# The route heads +x, so its right-hand side is -y.
def test_adjacent_lanes_on_the_right_chain():
    edge = right_edge(line(0, 4), [road(line(0, 4)), road(line(-4, 4)), road(line(-8, 4))])
    assert np.allclose(edge, 10.0, atol=0.1)


def test_left_overpass_and_separated_roads_do_not_count():
    roads = [road(line(4, 4)), road(line(-4, 4, z=6.0)), road(line(-9, 4))]
    assert np.allclose(right_edge(line(0, 4), roads), 2.0)


def test_crossing_road_does_not_count():
    y = np.linspace(-30, 30, 31)
    cross = np.column_stack([np.full(31, 30.0), y, np.zeros(31), np.full(31, 8.0)])
    assert np.allclose(right_edge(line(0, 4), [road(cross)]), 2.0)


def test_short_spike_is_dropped():
    stub = line(-4, 4, n=3)
    stub[:, 0] += 28
    assert np.allclose(right_edge(line(0, 4), [road(stub)]), 2.0)


def drive(lateral, lane_target, half_width):
    m = DriveMonitor(500.0, 0.0, 8.0)
    out = None
    for i in range(12):
        out = out or m.update(i * 0.1, i * 0.8, lateral, lane_target, half_width, 0.0, 8.0)
    return out


def test_monitor_right_lane_of_wide_road_is_on_route():
    assert drive(5.5, 0.9, 9.0) is None


def test_monitor_still_stops_real_failures():
    assert drive(5.5, 0.9, 1.9) == "left_road"
    assert drive(-1.0, 3.75, 7.5) == "off_route"
    assert drive(8.1, 3.75, 7.5) == "off_route"
