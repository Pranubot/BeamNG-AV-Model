"""Rig camera geometry for recorded sessions: pose from ego state, projection, depth decoding.

Conventions (as recorded by tools.record_ring):
* Ego state gives world-space ``pos``, forward ``dir`` and ``up``.
* Sensor mounts are in BeamNG vehicle space: +X left, -Y forward, +Z up.
* Camera frame used here: x right, y down, z forward (OpenCV), pinhole intrinsics.
* Depth buffers are linear planar (z) depth normalized by the far plane:
  meters = value * far. Verified against LiDAR on 0.40.6 (tools.check_session).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SKY_THRESHOLD = 0.999  # normalized depth at/above this is the far plane (sky)


@dataclass(frozen=True)
class CameraPose:
    center: np.ndarray  # world position
    right: np.ndarray  # world unit vectors of the camera axes
    down: np.ndarray
    forward: np.ndarray


def vehicle_axes(fwd, up) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Orthonormal (forward, left, up) world axes of the vehicle.
    f = np.asarray(fwd, dtype=float)
    f = f / np.linalg.norm(f)
    u = np.asarray(up, dtype=float)
    u = u - f * f.dot(u)
    u = u / np.linalg.norm(u)
    return f, np.cross(u, f), u


def to_vehicle_frame(world_point, ego_pos, ego_dir, ego_up) -> np.ndarray:
    # World point -> BeamNG vehicle-space offset (+X left, -Y forward, +Z up)
    # from the ego state position; the inverse of camera_pose's mount placement.
    f, left, u = vehicle_axes(ego_dir, ego_up)
    d = np.asarray(world_point, dtype=float) - np.asarray(ego_pos, dtype=float)
    return np.array([d @ left, -(d @ f), d @ u])


def camera_pose(ego_pos, ego_dir, ego_up, mount_pos, mount_dir=(0.0, -1.0, 0.0)) -> CameraPose:
    # World pose of a camera mounted at `mount_pos` looking along `mount_dir`
    # (both vehicle space). Mount up is taken as vehicle +Z.
    f, left, u = vehicle_axes(ego_dir, ego_up)

    def to_world(v) -> np.ndarray:
        x, y, z = v
        return x * left - y * f + z * u

    center = np.asarray(ego_pos, dtype=float) + to_world(mount_pos)
    cam_f, cam_left, cam_up = vehicle_axes(to_world(mount_dir), u)
    return CameraPose(center, -cam_left, -cam_up, cam_f)


def project(points: np.ndarray, pose: CameraPose, fx: float, fy: float, cx: float, cy: float):
    # World points (Nx3) -> pixel coords (Nx2) and planar depth (N,).
    d = np.asarray(points, dtype=float) - pose.center
    z = d @ pose.forward
    with np.errstate(divide="ignore", invalid="ignore"):
        u = fx * (d @ pose.right) / z + cx
        v = fy * (d @ pose.down) / z + cy
    return np.column_stack([u, v]), z


def depth_to_meters(normalized: np.ndarray, far: float) -> np.ndarray:
    # Normalized depth buffer -> planar depth in meters; sky becomes NaN.
    out = normalized.astype(np.float32) * np.float32(far)
    out[normalized >= SKY_THRESHOLD] = np.nan
    return out
