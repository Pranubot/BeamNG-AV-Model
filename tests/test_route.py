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


def conjugate(q):
    x, y, z, w = q
    return (-x, -y, -z, w)


@pytest.mark.parametrize("start", [0, 25, 60, 120, 160])  # headings 0, 90, 180 and -90 deg on the square
def test_spawn_faces_along_route_and_sits_right_of_center(start):
    r = square_ring()
    pos, q = r.spawn_pose(start, lane_offset=2.0)
    yaw = r.heading(start)
    fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    # BeamNG convention, measured on 6103 frames of pilot2 (state.rotation vs
    # state.dir, 0.00 deg error): vehicle forward = q^-1 applied to (0, -1, 0).
    # Using q itself spawned cars mirrored (yaw 180 - intended); the mapping
    # ring hid it because its start heads due north.
    np.testing.assert_allclose(quat_rotate(conjugate(q), [0, -1, 0]), fwd, atol=1e-9)
    offset = np.array(pos[:2]) - r.points[start, :2]
    assert fwd[0] * offset[1] - fwd[1] * offset[0] < 0  # right of travel direction
    assert np.linalg.norm(offset) == pytest.approx(2.0)


def right_of_travel(route: PlannedRoute, pts: np.ndarray, start: int) -> np.ndarray:
    # Signed side of each lane point relative to the route direction (<0 = right).
    out = []
    for k, p in enumerate(pts):
        i = (start + k * 2) % len(route.points)  # stride 2 in the call below
        yaw = route.heading(i, lookahead=2.0)
        d = p[:2] - route.points[i, :2]
        out.append(math.cos(yaw) * d[1] - math.sin(yaw) * d[0])
    return np.array(out)


def test_lane_line_sits_right_of_center_by_quarter_width():
    r = square_ring()  # width 8 -> lane center 2 m right
    pts = r.lane_line(start_index=10, length_m=40.0, stride=2)
    side = right_of_travel(r, pts, 10)
    assert np.all(side < 0)
    np.testing.assert_allclose(np.abs(side), 2.0, atol=1e-6)  # straight edge, away from corners
    np.testing.assert_allclose(pts[:, 3], 2.0)  # corridor half-width = quarter width
    np.testing.assert_allclose(pts[:, 2], 10.0)  # z kept


def test_lane_line_wraps_a_closed_ring_and_covers_requested_length():
    r = square_ring()  # 400 m ring, 2 m spacing
    pts = r.lane_line(start_index=190, length_m=100.0, stride=2)
    assert len(pts) == 100 // 4 + 1  # every 2nd point (4 m) over 100 m, inclusive
    seg = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    assert np.all(seg > 1.0) and np.all(seg < 6.0)  # continuous across the index wrap


def test_lane_line_stops_at_end_of_open_route():
    r = square_ring()
    open_r = PlannedRoute("open", "test", False, r.spacing, r.points[:50])
    pts = open_r.lane_line(start_index=40, length_m=100.0, stride=1)
    assert len(pts) == 10  # only indices 40..49 exist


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
