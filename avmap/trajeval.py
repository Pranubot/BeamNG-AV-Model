"""Trajectory evaluation: TUM I/O, timestamp association, Umeyama alignment, drift.

Conventions match evo (TUM files ``t tx ty tz qx qy qz qw``), so results can be
cross-checked with ``evo_ape tum groundtruth.tum CameraTrajectory.txt -a``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_tum(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # -> timestamps (N,), positions (N, 3), quaternions xyzw (N, 4)
    rows = [line.split() for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    data = np.array(rows, dtype=float).reshape(-1, 8)
    return data[:, 0], data[:, 1:4], data[:, 4:8]


def associate(t_est: np.ndarray, t_gt: np.ndarray, tol: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    # Index pairs (est, gt) whose timestamps agree within tol; first match per est.
    order = np.argsort(t_gt)
    pos = np.clip(np.searchsorted(t_gt[order], t_est), 1, len(t_gt) - 1)
    left, right = order[pos - 1], order[pos]
    nearest = np.where(np.abs(t_gt[left] - t_est) <= np.abs(t_gt[right] - t_est), left, right)
    ok = np.abs(t_gt[nearest] - t_est) <= tol
    return np.nonzero(ok)[0], nearest[ok]


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = False) -> tuple[float, np.ndarray, np.ndarray]:
    # Least-squares s, R, t minimising |dst - (s R src + t)|^2 (Umeyama 1991).
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    u, d, vt = np.linalg.svd(cov)
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1
    rot = u @ sign @ vt
    scale = float(np.trace(np.diag(d) @ sign) / xs.var(0).sum()) if with_scale else 1.0
    return scale, rot, mu_d - scale * rot @ mu_s


def relative_drift(est: np.ndarray, gt: np.ndarray, seg_m: float = 100.0) -> float:
    # Median translational drift over segments of seg_m metres of GT path, in %
    # of segment length (KITTI-style, position only). Inputs already aligned.
    dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(gt, axis=0), axis=1))])
    errs = []
    for i in range(len(gt)):
        j = int(np.searchsorted(dist, dist[i] + seg_m))
        if j >= len(gt):
            break
        err = (est[j] - est[i]) - (gt[j] - gt[i])
        errs.append(np.linalg.norm(err) / (dist[j] - dist[i]))
    return float(100 * np.median(errs)) if errs else float("nan")
