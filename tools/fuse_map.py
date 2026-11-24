"""Fuse a dense coloured map from an ORB-SLAM3 run's estimated poses.

    python -m tools.fuse_map data/slam/<export> --modes stereo rgbd
    python -m tools.fuse_map data/slam/pilot3_* --modes rgbd

ORB-SLAM3's examples save poses, not the map, so the map is rebuilt here: every
--step-th frame's depth (rgbd/ of the export: the depth camera's colour and
depth images) is back-projected with the pose ORB-SLAM3 *estimated* for it,
after the same SE(3) alignment to the world frame as tools.eval_slam. Sharp
walls mean good poses; pose error shows as doubled or smeared geometry.
Everything comes from the export (intrinsics and depth factor from
settings_rgbd.yaml), so mapping-ring and stage-1 exports work the same way.

Writes <export>/results/<mode>/fused.ply (binary PLY, CloudCompare / MeshLab).
tools.build_map_viewer merges these into the web viewer.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from avmap.trajeval import associate, load_tum, umeyama

log = logging.getLogger("fuse_map")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("exports", nargs="+", help="export dirs (tools.export_slam / export_episode_slam)")
    p.add_argument("--modes", nargs="+", default=["stereo", "rgbd"])
    p.add_argument("--step", type=int, default=5, help="use every Nth frame")
    p.add_argument("--max-depth", type=float, default=35.0, help="metres; farther pixels are noisy")
    p.add_argument("--voxel", type=float, default=0.25, help="voxel size (m) for averaging")
    return p.parse_args()


def voxelize(points: np.ndarray, colors: np.ndarray, voxel: float) -> tuple[np.ndarray, np.ndarray]:
    # Mean position and colour per occupied voxel.
    keys = np.floor(points / voxel).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    out_p = np.stack([np.bincount(inverse, points[:, k]) for k in range(3)], 1) / counts[:, None]
    out_c = np.stack([np.bincount(inverse, colors[:, k].astype(np.float64)) for k in range(3)], 1) / counts[:, None]
    return out_p, out_c.round().astype(np.uint8)


def read_settings(path: Path) -> dict:
    # The few scalar values fusion needs from an ORB-SLAM3 settings file.
    text = path.read_text(encoding="utf-8")
    keys = {"fx": "Camera1.fx", "fy": "Camera1.fy", "cx": "Camera1.cx", "cy": "Camera1.cy",
            "width": "Camera.width", "depth_factor": "RGBD.DepthMapFactor"}
    out = {}
    for name, key in keys.items():
        m = re.search(rf"^{re.escape(key)}:\s*([-0-9.eE+]+)", text, re.MULTILINE)
        if not m:
            raise ValueError(f"{path}: no {key}")
        out[name] = float(m.group(1))
    return out


def aligned_poses(export: Path, mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Estimated camera-to-world poses mapped into the BeamNG world frame.
    t_gt, p_gt, _ = load_tum(export / "groundtruth.tum")
    t_est, p_est, q_est = load_tum(export / "results" / mode / "CameraTrajectory.txt")
    i_est, i_gt = associate(t_est, t_gt)
    _, rot, trans = umeyama(p_est[i_est], p_gt[i_gt])
    return t_est, p_est @ rot.T + trans, rot @ Rotation.from_quat(q_est).as_matrix()


def backproject(depth_m: np.ndarray, rgb: np.ndarray, k: dict, stride: int, max_depth: float):
    v, u = np.mgrid[0:depth_m.shape[0]:stride, 0:depth_m.shape[1]:stride]
    z = depth_m[v, u]
    ok = (z > 1.0) & (z < max_depth)
    u, v, z = u[ok], v[ok], z[ok]
    cam = np.stack([(u - k["cx"]) / k["fx"] * z, (v - k["cy"]) / k["fy"] * z, z], 1)
    return cam, rgb[v, u, :3]


def fuse_export(export: Path, mode: str, step: int = 5, max_depth: float = 35.0, voxel: float = 0.25):
    # Dense coloured cloud (world frame) from one SLAM run of one export.
    k = read_settings(export / "settings_rgbd.yaml")
    stride = max(int(round(k["width"] / 213)), 2)  # ~same sample density for 1280- and 640-wide images
    t_est, centers, rots = aligned_poses(export, mode)
    rows = [line.split() for line in (export / "rgbd" / "associations.txt").read_text().splitlines() if line]
    t_frames = np.array([float(r[0]) for r in rows])
    i_est, i_fr = associate(t_est, t_frames)
    pts, cols = [], []
    for a, b in list(zip(i_est, i_fr))[::step]:
        depth = np.asarray(Image.open(export / "rgbd" / rows[b][3]), dtype=np.float64) / k["depth_factor"]
        rgb = np.asarray(Image.open(export / "rgbd" / rows[b][1]).convert("RGB"))
        cam, c = backproject(depth, rgb, k, stride, max_depth)
        pts.append(cam @ rots[a].T + centers[a])
        cols.append(c)
    return voxelize(np.concatenate(pts), np.concatenate(cols), voxel)


def write_ply(path: Path, p: np.ndarray, c: np.ndarray) -> None:
    rec = np.empty(len(p), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                  ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    rec["x"], rec["y"], rec["z"] = p[:, 0], p[:, 1], p[:, 2]
    rec["red"], rec["green"], rec["blue"] = c[:, 0], c[:, 1], c[:, 2]
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(p)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with path.open("wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(rec.tobytes())


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for export in map(Path, args.exports):
        for mode in args.modes:
            if not (export / "results" / mode / "CameraTrajectory.txt").exists():
                log.info("%s: no %s run, skipping", export.name, mode)
                continue
            p, c = fuse_export(export, mode, args.step, args.max_depth, args.voxel)
            write_ply(export / "results" / mode / "fused.ply", p, c)
            log.info("%s/%s: %d voxels -> fused.ply", export.name, mode, len(p))
    return 0


if __name__ == "__main__":
    sys.exit(main())
