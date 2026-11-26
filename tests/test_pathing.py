import math

import numpy as np

from avtrain.pathing import CURVATURE_PER_STEER, PATH_DISTANCES, future_path, pursuit_steer


def circle(radius: float, left: bool, n: int = 400, step: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    # Points along a circle starting at the origin heading +x; yaw per point.
    sgn = 1.0 if left else -1.0
    th = np.arange(n) * step / radius
    xy = np.column_stack([radius * np.sin(th), sgn * radius * (1 - np.cos(th))])
    return xy, sgn * th


def test_future_path_on_a_straight_line_is_straight_ahead():
    xy = np.column_stack([np.arange(0, 100, 0.8), np.zeros(125)])
    p = future_path(xy, np.zeros(125), 10, PATH_DISTANCES)
    assert p.shape == (len(PATH_DISTANCES), 2)
    assert np.allclose(p[:, 0], PATH_DISTANCES, atol=1e-6) and np.allclose(p[:, 1], 0)


def test_future_path_is_in_the_vehicle_frame():
    # Heading north (+y world): the path ahead is still +x (forward) in the vehicle frame.
    xy = np.column_stack([np.full(125, 5.0), np.arange(0, 100, 0.8)])
    p = future_path(xy, np.full(125, math.pi / 2), 0, (2.0, 10.0))
    assert np.allclose(p, [[2.0, 0.0], [10.0, 0.0]], atol=1e-6)


def test_future_path_follows_a_left_curve_and_needs_enough_future():
    xy, yaw = circle(20.0, left=True)
    p = future_path(xy, yaw, 0, (10.0, 20.0))
    assert p[0, 1] > 0 and p[1, 1] > p[0, 1]          # left is +y
    assert abs(np.hypot(*p[0]) - 2 * 20 * math.sin(10 / 40)) < 0.05  # chord length for 10 m of arc
    assert future_path(xy[:30], yaw[:30], 0, (10.0, 20.0)) is None  # only ~15 m recorded


def test_pursuit_steer_is_zero_on_a_straight_path():
    path = np.column_stack([np.asarray(PATH_DISTANCES), np.zeros(len(PATH_DISTANCES))])
    assert abs(pursuit_steer(path, lookahead=8.0)) < 1e-9


def test_pursuit_steer_recovers_the_curvature_of_a_circle():
    for left in (True, False):
        xy, yaw = circle(25.0, left=left)
        path = future_path(xy, yaw, 0, PATH_DISTANCES)
        steer = pursuit_steer(path, lookahead=8.0)
        expected = (1 / 25.0 if left else -1 / 25.0) / CURVATURE_PER_STEER
        assert abs(steer - expected) < 0.01
        assert (steer < 0) == left  # positive steering turns right


def test_pursuit_steer_clips_to_full_lock():
    xy, yaw = circle(3.0, left=False, step=0.1)
    assert pursuit_steer(future_path(xy, yaw, 0, (1.0, 2.0, 3.0)), lookahead=2.0) == 1.0
