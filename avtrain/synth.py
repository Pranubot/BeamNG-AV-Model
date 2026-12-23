"""Synthetic recovery views: re-render a cached frame as if the car stood shifted
sideways and/or yawed, using the frame's depth, and move its path label to match.

The path models under-correct off-centre (README, p1/p2 diagnosis): real swerves
are ~5% of frames and mild. Depth-based view synthesis (as in NVIDIA's DAVE-2)
makes off-centre states with exact labels on the fly, without simulator time.
Costs: edges smear (the cache depth is 1/4 resolution) and the strip the new view
sees past the old one is filled by stretching the nearest pixel along the row.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

from .pathing import PATH_DISTANCES

FOV_Y_DEG = 60.0          # configs/training_rig.yaml, cam_center (level, facing forward)
# Camera in the vehicle frame (x forward, y left), m: configured mount (1.0 forward) plus the
# measured offset from the ego state pos (0.33 left, 0.23 back; README extrinsics). Only matters
# for yaw (the camera swings with the car); each episode's meta.json has the exact value.
CAMERA_XY = (0.77, 0.33)
FAR_M = 1e4               # pixels without depth (sky) count as infinitely far
# ponytail: fixed merge distance; calibrate on how far the AI takes to settle after real swerves
MERGE_M = 12.0            # the label path rejoins the expert's line over this many metres


def shifted_view(rgb: np.ndarray, inv_depth: np.ndarray, shift_m: float, yaw_rad: float,
                 fov_y_deg: float = FOV_Y_DEG, camera_xy: tuple[float, float] = CAMERA_XY
                 ) -> tuple[np.ndarray, np.ndarray]:
    """The frame seen from a car moved shift_m to the left (negative: right) and yawed
    yaw_rad to the left (CCW). Returns the image and which pixels were seen directly
    (the rest are hole-filled)."""
    h, w = rgb.shape[:2]
    f = (h / 2) / math.tan(math.radians(fov_y_deg) / 2)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    inv = np.asarray(Image.fromarray(np.asarray(inv_depth, np.float32), mode="F").resize((w, h), Image.BILINEAR))
    z = 1.0 / np.maximum(inv, 1.0 / FAR_M)
    v, u = np.mgrid[0:h, 0:w]

    # Source pixel -> point in the vehicle frame -> the moved camera's frame
    x, y, up = z, -(u - cx) / f * z, -(v - cy) / f * z
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    cam_x, cam_y = camera_xy
    new_cam = (c * cam_x - s * cam_y, shift_m + s * cam_x + c * cam_y)
    wx, wy = cam_x + x - new_cam[0], cam_y + y - new_cam[1]
    x2, y2 = c * wx + s * wy, -s * wx + c * wy

    with np.errstate(divide="ignore", invalid="ignore"):
        u2 = np.rint(cx - f * y2 / x2)
        v2 = np.rint(cy - f * up / x2)
    ok = (x2 > 0.1) & (u2 >= 0) & (u2 < w) & (v2 >= 0) & (v2 < h)
    dst = (v2[ok] * w + u2[ok]).astype(np.int64)
    src = (v[ok] * w + u[ok]).ravel()
    # z-buffer: per target pixel keep the nearest source point
    order = np.lexsort((x2[ok], dst))
    first = np.unique(dst[order], return_index=True)[1]
    dst, src = dst[order][first], src[order][first]

    flat_rgb = rgb.reshape(-1, rgb.shape[2])
    out = np.zeros_like(flat_rgb)
    seen = np.zeros(h * w, bool)
    out[dst], seen[dst] = flat_rgb[src], True
    out, seen = out.reshape(rgb.shape), seen.reshape(h, w)
    return _fill_rows(out, seen, rgb), seen


def _fill_rows(img: np.ndarray, seen: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    # Each hole takes the nearest seen pixel to its left (cracks, revealed strips on
    # the right), or to its right before the row's first seen pixel. A row with
    # nothing seen keeps the original row.
    h, w = seen.shape
    cols = np.arange(w)
    left = np.maximum.accumulate(np.where(seen, cols, -1), axis=1)
    right = np.minimum.accumulate(np.where(seen, cols, w)[:, ::-1], axis=1)[:, ::-1]
    src = np.where(left >= 0, left, right)
    rows = np.arange(h)[:, None]
    out = img[rows, np.clip(src, 0, w - 1)]
    empty = ~seen.any(axis=1)
    out[empty] = fallback[empty]
    return out


def shifted_path(path: np.ndarray, shift_m: float, yaw_rad: float, merge_m: float = MERGE_M,
                 distances=PATH_DISTANCES) -> np.ndarray:
    """The label for the moved car (vehicle frame, x forward, y left): start from where
    the car is and rejoin the expert's path smoothly over merge_m metres."""
    t = np.clip(np.asarray(distances, float) / merge_m, 0.0, 1.0)
    blend = t * t * (3 - 2 * t)  # smoothstep: 0 at the car, 1 once merged
    q = np.array(path, float)
    q[:, 1] += shift_m * (1 - blend) - shift_m  # relative to the moved car's origin
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.column_stack([c * q[:, 0] + s * q[:, 1], -s * q[:, 0] + c * q[:, 1]]).astype(np.float32)
