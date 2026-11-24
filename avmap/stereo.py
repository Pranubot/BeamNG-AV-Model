"""Stereo-pair checks against rendered depth.

The 0.40.6 lap recorded with streaming cameras had its right camera ~35-65 ms
ahead of the left: at speed the right image is taken from further along the
road, which adds forward-motion flow to the disparity. For a left pixel at
column offset u = x - cx and depth Z, a right camera displaced dz forward sees
it at x_r shifted by u * dz / Z, so

    measured_disparity - bf / Z  ~=  -u * dz / Z

dz / speed is the time offset between the two images.
"""

from __future__ import annotations

import cv2
import numpy as np


def disparity_errors(left: np.ndarray, right: np.ndarray, depth_m: np.ndarray, bf: float, cx: float,
                     n_features: int = 4000, ratio: float = 0.6):
    # -> (measured - predicted disparity, u = x - cx, Z) for distinctive matches
    # (SIFT + ratio test), skipping sky/very near pixels and gross mismatches.
    sift = cv2.SIFT_create(n_features)
    kl, dl = sift.detectAndCompute(left, None)
    kr, dr = sift.detectAndCompute(right, None)
    err, u, z = [], [], []
    if dl is None or dr is None:
        return np.array(err), np.array(u), np.array(z)
    for pair in cv2.BFMatcher().knnMatch(dl, dr, k=2):
        if len(pair) < 2 or pair[0].distance > ratio * pair[1].distance:
            continue
        (xl, yl), (xr, _) = kl[pair[0].queryIdx].pt, kr[pair[0].trainIdx].pt
        depth = float(depth_m[int(yl), int(xl)])
        if not (np.isfinite(depth) and 2.0 < depth < 190.0):
            continue
        e = (xl - xr) - bf / depth
        if abs(e) < 0.25 * bf / depth + 10.0:
            err.append(e)
            u.append(xl - cx)
            z.append(depth)
    return np.array(err), np.array(u), np.array(z)


def forward_offset(err: np.ndarray, u: np.ndarray, z: np.ndarray) -> float:
    # Least-squares dz (m, right camera ahead of left) in err = -u * dz / Z.
    g = -u / z
    denom = float(g @ g)
    return float(g @ err / denom) if denom > 0 else float("nan")
