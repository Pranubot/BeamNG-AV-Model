import math

import numpy as np
import pytest

from avmap.level import points_in_polygon
from avmap.roadgraph import Route
from avmap.route import PlannedRoute, RouteTracker


def square_ring(side=100.0, spacing=2.0) -> PlannedRoute:
    # Counter-clockwise square, closed (last point does not repeat the first).
    corners = np.array([[0, 0], [side, 0], [side, side], [0, side], [0, 0]], dtype=float)
    pts = []
    for a, b in zip(corners[:-1], corners[1:]):
        n = int(side / spacing)
        for k in range(n):
            pts.append(a + (b - a) * k / n)
    pts = np.array(pts)
    pts = np.column_stack([pts, np.full(len(pts), 10.0), np.full(len(pts), 8.0)])
    return PlannedRoute("square", "test", True, spacing, pts)


def quat_rotate(q, v):
    x, y, z, w = q
    u = np.array([x, y, z])
    v = np.asarray(v, dtype=float)
    return 2 * np.dot(u, v) * u + (w * w - np.dot(u, u)) * v + 2 * w * np.cross(u, v)


@pytest.mark.parametrize("start", [0, 60, 120])
def test_spawn_faces_along_route_and_sits_right_of_center(start):
    r = square_ring()
    pos, q = r.spawn_pose(start, lane_offset=2.0)
    yaw = r.heading(start)
    fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    # BeamNG vehicle forward is -Y in vehicle space.
    np.testing.assert_allclose(quat_rotate(q, [0, -1, 0]), fwd, atol=1e-9)
    offset = np.array(pos[:2]) - r.points[start, :2]
    assert fwd[0] * offset[1] - fwd[1] * offset[0] < 0  # right of travel direction
    assert np.linalg.norm(offset) == pytest.approx(2.0)


def test_tracker_counts_laps_and_survives_wraparound():
    r = square_ring()
    t = RouteTracker(r, start_index=190)  # start near the end of the point list
    for lap_pt in list(range(191, 200)) + list(range(0, 200)) + list(range(0, 50)):
        t.update(r.points[lap_pt, :2] + [0.3, -0.2])
    assert t.travelled == pytest.approx((9 + 200 + 50) * r.spacing)
    assert t.laps == pytest.approx((9 + 200 + 50) / 200)
    assert t.lateral < 0.5


def test_tracker_does_not_jump_to_nearby_part_of_route():
    # A U-shaped route whose two legs pass 6 m apart: progress must not teleport.
    leg1 = np.column_stack([np.arange(0, 100, 2.0), np.zeros(50)])
    leg2 = np.column_stack([np.arange(100, 0, -2.0), np.full(50, 6.0)])
    pts = np.vstack([leg1, leg2])
    r = PlannedRoute("u", "test", False, 2.0, np.column_stack([pts, np.zeros(100), np.full(100, 8.0)]))
    t = RouteTracker(r, 0, window_m=10.0)
    for x in np.arange(0, 60, 2.0):
        t.update([x, 3.5])  # drifting toward the other leg
    assert t.index < 50
    assert t.travelled == pytest.approx(58.0)


def test_resampled_drops_junction_backsteps():
    pts = np.array([[0, 0, 0, 8], [2, 0, 0, 8], [4, 0, 0, 8], [3.5, 0, 0, 8], [6, 0, 0, 8], [8, 0, 0, 8]], float)
    out = Route([0] * len(pts), pts, ["r"] * len(pts)).resampled(1.0)
    assert np.all(np.diff(out[:, 0]) > 0)
    assert out[-1, 0] == pytest.approx(7.0)


def test_points_in_polygon():
    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    inside = points_in_polygon(np.array([[5, 5], [11, 5], [-1, -1], [9.9, 0.1]]), square)
    assert inside.tolist() == [True, False, False, True]
