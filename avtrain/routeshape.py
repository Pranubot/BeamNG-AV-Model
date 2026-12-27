"""The shape of the planned route around the car, like the line on a navigation screen.

For a few distances ahead (and just behind), how much the route's direction differs
from its direction at the car. The camera loses sight of a sharp corner before the car
has to steer, and "right in 8 m" does not say how sharp the corner is; this does.
It comes from the planned route and the car's progress along it only, so it holds nothing
about where in the lane the car is: that is still the camera's job.
turned() adds the other thing a navigation unit knows, from its compass: how far the car
points off the route's direction. On unseen streets the camera alone does not tell the
model how far through a turn it already is.
Training (tools.build_route_shapes) and driving (tools.drive) both use RouteShape.
"""

from __future__ import annotations

import numpy as np

SHAPE_AT_M = tuple(float(a) for a in range(-6, 31, 3))  # metres ahead of the car along the route
SMOOTH_POINTS = 3  # route points averaged for the direction (planned routes have a point every 2 m)


class RouteShape:
    def __init__(self, points: np.ndarray, spacing: float):
        xy = np.asarray(points, dtype=np.float64)[:, :2]
        d = np.gradient(xy, axis=0)
        heading = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        pad = SMOOTH_POINTS // 2
        self.heading = np.convolve(np.pad(heading, pad, mode="edge"), np.ones(SMOOTH_POINTS) / SMOOTH_POINTS, "valid")
        # the same distance scale as avmap.route.RouteTracker: point number x spacing
        self.at_m = np.arange(len(xy)) * float(spacing)

    def at(self, progress_m) -> np.ndarray:
        # len(progress) x len(SHAPE_AT_M) direction changes in radians, + = left. Past either end the route goes straight on.
        s = np.atleast_1d(np.asarray(progress_m, dtype=np.float64))
        ahead = np.interp(s[:, None] + np.asarray(SHAPE_AT_M), self.at_m, self.heading)
        return (ahead - np.interp(s, self.at_m, self.heading)[:, None]).astype(np.float32)

    def turned(self, progress_m, yaw) -> np.ndarray:
        # Per progress: the car's direction (world yaw, radians) minus the route's there, + = left, in [-pi, pi).
        d = np.atleast_1d(np.asarray(yaw, dtype=np.float64)) - np.interp(np.atleast_1d(progress_m), self.at_m, self.heading)
        return ((d + np.pi) % (2 * np.pi) - np.pi).astype(np.float32)
