"""Fuse a dense coloured map from an ORB-SLAM3 run's estimated poses.

    python -m tools.fuse_map data/slam/<session> --modes stereo rgbd
    python -m tools.fuse_map data/slam/<session> --viewer-dir <dir>   # also write viewer binaries

ORB-SLAM3's examples save poses, not the map, so the map is rebuilt here: every
--step-th frame's depth (left camera, from the session) is back-projected with
the pose ORB-SLAM3 *estimated* for it, after the same SE(3) alignment to the
world frame as tools.eval_slam. Sharp walls mean good poses; pose error shows as
doubled or smeared geometry. A LiDAR cloud from the ground-truth scans is
written alongside as the reference.

Outputs in <export>/results/<mode>/fused.ply and <export>/results/lidar_reference.ply
(binary PLY, open in CloudCompare / MeshLab). --viewer-dir writes compact
<name>.bin files (uint16 xyz quantized to a shared box + uint8 rgb) and
manifest.json for the web viewer.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from avmap.trajeval import associate, load_tum, umeyama

log = logging.getLogger("fuse_map")
LEFT = "cam_stereo_left"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("export", help="export dir from tools.export_slam (with results/<mode>/)")
    p.add_argument("--modes", nargs="+", default=["stereo", "rgbd"])
    p.add_argument("--step", type=int, default=5, help="use every Nth frame")
    p.add_argument("--pixel-stride", type=int, default=6, help="sample every Nth pixel")
    p.add_argument("--max-depth", type=float, default=35.0, help="metres; farther pixels are noisy")
    p.add_argument("--voxel", type=float, default=0.25, help="voxel size (m) for averaging")
    p.add_argument("--lidar-step", type=int, default=10, help="use every Nth LiDAR scan for the reference")
    p.add_argument("--viewer-dir", default=None)
    p.add_argument("--viewer-voxel", type=float, default=0.5, help="coarser voxel (m) for the web viewer files")
    return p.parse_args()


def voxelize(points: np.ndarray, colors: np.ndarray, voxel: float) -> tuple[np.ndarray, np.ndarray]:
    # Mean position and colour per occupied voxel.
    keys = np.floor(points / voxel).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    out_p = np.stack([np.bincount(inverse, points[:, k]) for k in range(3)], 1) / counts[:, None]
    out_c = np.stack([np.bincount(inverse, colors[:, k].astype(np.float64)) for k in range(3)], 1) / counts[:, None]
    return out_p, out_c.round().astype(np.uint8)


def aligned_poses(export: Path, mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Estimated camera-to-world poses mapped into the BeamNG world frame.
    t_gt, p_gt, _ = load_tum(export / "groundtruth.tum")
    t_est, p_est, q_est = load_tum(export / "results" / mode / "CameraTrajectory.txt")
    i_est, i_gt = associate(t_est, t_gt)
    _, rot, trans = umeyama(p_est[i_est], p_gt[i_gt])
    centers = p_est @ rot.T + trans
    rots = rot @ Rotation.from_quat(q_est).as_matrix()  # (3,3) @ (N,3,3)
    return t_est, centers, rots


def backproject(depth_m: np.ndarray, rgb: np.ndarray, k: dict, stride: int, max_depth: float):
    v, u = np.mgrid[0:depth_m.shape[0]:stride, 0:depth_m.shape[1]:stride]
    z = depth_m[v, u]
    ok = np.isfinite(z) & (z > 1.0) & (z < max_depth)
    u, v, z = u[ok], v[ok], z[ok]
    cam = np.stack([(u - k["cx"]) / k["fx"] * z, (v - k["cy"]) / k["fy"] * z, z], 1)
    return cam, rgb[v, u, :3]


def fuse_mode(export: Path, session: Path, mode: str, args, intr: dict, far: float):
    t_est, centers, rots = aligned_poses(export, mode)
    frames = [json.loads(line) for line in (session / "frames.jsonl").open(encoding="utf-8")]
    t_frames = np.array([f["sim_time"] for f in frames])
    i_est, i_fr = associate(t_est, t_frames)
    pts, cols = [], []
    for a, b in list(zip(i_est, i_fr))[:: args.step]:
        stem = f"{frames[b]['frame']:06d}"
        depth = np.load(session / "depth" / LEFT / f"{stem}.npz")["depth"].astype(np.float64) * far
        depth[depth >= 0.999 * far] = np.nan
        rgb = np.asarray(Image.open(session / "images" / LEFT / f"{stem}.png").convert("RGB"))
        cam, c = backproject(depth, rgb, intr, args.pixel_stride, args.max_depth)
        pts.append(cam @ rots[a].T + centers[a])
        cols.append(c)
    p, c = voxelize(np.concatenate(pts), np.concatenate(cols), args.voxel)
    log.info("  %s: %d frames -> %d voxels", mode, len(pts), len(p))
    return p, c


def lidar_reference(session: Path, args) -> tuple[np.ndarray, np.ndarray]:
    files = sorted((session / "lidar").glob("*.npz"))[:: args.lidar_step]
    p = np.concatenate([np.load(f)["points"].astype(np.float64) for f in files])
    p, _ = voxelize(p, np.zeros((len(p), 3), np.uint8), args.voxel)
    z = (p[:, 2] - np.percentile(p[:, 2], 2)) / max(np.ptp(np.percentile(p[:, 2], [2, 98])), 1e-6)
    z = np.clip(z, 0, 1)[:, None]  # height ramp: deep teal (low) -> pale amber (high)
    c = ((1 - z) * np.array([30, 110, 130]) + z * np.array([240, 200, 120])).astype(np.uint8)
    log.info("  lidar: %d scans -> %d voxels", len(files), len(p))
    return p, c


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


def write_viewer(out: Path, clouds: dict, trajectories: dict, voxel: float) -> None:
    out.mkdir(parents=True, exist_ok=True)
    clouds = {name: voxelize(p, c, voxel) for name, (p, c) in clouds.items()}
    allp = np.concatenate([p for p, _ in clouds.values()])
    lo, hi = allp.min(0), allp.max(0)
    scale = (hi - lo) / 65535.0
    manifest = {"box_min": lo.round(4).tolist(), "box_scale": scale.tolist(), "clouds": {}, "trajectories": {}}
    for name, (p, c) in clouds.items():
        q = np.clip(np.round((p - lo) / scale), 0, 65535).astype("<u2")
        (out / f"{name}.bin").write_bytes(q.tobytes() + c.astype(np.uint8).tobytes())
        manifest["clouds"][name] = {"file": f"{name}.bin", "points": int(len(p))}
    for name, xyz in trajectories.items():
        manifest["trajectories"][name] = np.round(xyz[::2], 2).tolist()
    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    export = Path(args.export)
    manifest = json.loads((export / "manifest.json").read_text(encoding="utf-8"))
    session = Path(__file__).resolve().parent.parent / "data" / "sessions" / manifest["session"]
    calib = json.loads((session / "calib.json").read_text(encoding="utf-8"))["cameras"][LEFT]
    intr, far = calib["intrinsics"], float(calib["near_far_planes"][1])

    clouds, trajs = {}, {"ground_truth": load_tum(export / "groundtruth.tum")[1]}
    for mode in args.modes:
        p, c = fuse_mode(export, session, mode, args, intr, far)
        write_ply(export / "results" / mode / "fused.ply", p, c)
        clouds[mode] = (p, c)
        trajs[mode] = aligned_poses(export, mode)[1]
    p, c = lidar_reference(session, args)
    write_ply(export / "results" / "lidar_reference.ply", p, c)
    clouds["lidar"] = (p, c)
    if args.viewer_dir:
        write_viewer(Path(args.viewer_dir), clouds, trajs, args.viewer_voxel)
        log.info("viewer data -> %s", args.viewer_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
