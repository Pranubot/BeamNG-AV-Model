"""Path targets and a pure-pursuit path follower.

The policy predicts where the expert's car went over the next PATH_DISTANCES
metres (vehicle frame: x forward, y left) instead of the instantaneous steering
value: per-frame steering regression flattened turns (v6 peaked at ~0.4 where the
AI steered ~0.9), while a path keeps the turn's shape even when its timing is a
little off. A pure-pursuit follower turns a path into steering.
"""

from __future__ import annotations

import math

import numpy as np

PATH_DISTANCES = tuple(float(d) for d in range(2, 21, 2))  # m along the future trajectory
# Measured on cov1 telemetry (speed > 4 m/s, valid frames): curvature (1/m, CCW+)
# = -0.209 x normalized steering, corr -0.996; full lock ~4.8 m radius.
CURVATURE_PER_STEER = -0.209


def future_path(xy: np.ndarray, yaw: np.ndarray, i: int, distances=PATH_DISTANCES) -> np.ndarray | None:
    # Points at the given arc lengths along the trajectory xy[i:], in the frame
    # of the car at i. None if the recorded trajectory is shorter than needed.
    seg = xy[i:]
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(seg, axis=0).T))])
    if s[-1] < distances[-1]:
        return None
    world = np.column_stack([np.interp(distances, s, seg[:, 0]), np.interp(distances, s, seg[:, 1])]) - xy[i]
    c, sn = math.cos(yaw[i]), math.sin(yaw[i])
    return np.column_stack([c * world[:, 0] + sn * world[:, 1], -sn * world[:, 0] + c * world[:, 1]])


def point_at(path: np.ndarray, dist: float) -> np.ndarray:
    # Point `dist` metres along the polyline origin -> path points.
    pts = np.vstack([[0.0, 0.0], path])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    d = min(dist, s[-1])
    return np.array([np.interp(d, s, pts[:, 0]), np.interp(d, s, pts[:, 1])])


def pursuit_steer(path: np.ndarray, lookahead: float, curvature_per_steer: float = CURVATURE_PER_STEER) -> float:
    # Pure pursuit: the arc from the car through the look-ahead point has
    # curvature 2 y / d^2; steering is that curvature over the vehicle's gain.
    x, y = point_at(path, lookahead)
    d2 = x * x + y * y
    if d2 < 1e-6:
        return 0.0
    return float(np.clip(2.0 * y / d2 / curvature_per_steer, -1.0, 1.0))
