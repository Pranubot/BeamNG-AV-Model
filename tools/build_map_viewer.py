"""Build the data files for the web map viewer from SLAM-fused layers.

    python -m tools.build_map_viewer --out <dir> \
        --layer "ring=Ring, stereo SLAM=data/slam/belasco_city_perimeter_20261123_175210:stereo" \
        --layer "streets=City streets, RGB-D SLAM=data/slam/pilot3_*:rgbd" \
        --lidar data/sessions/belasco_city_perimeter_20261123_175210

Each --layer is id=label=glob:mode. Every export matching the glob contributes
its fused map (tools.fuse_map, computed here if missing), its ground-truth and
SLAM-estimated paths, and its eval.json metrics. Clouds are voxelized again at
--voxel for the browser and written as base64 text (artifacts serve no raw
binary): uint16 xyz quantized to one shared box, then uint8 rgb.
"""

from __future__ import annotations

import argparse
import base64
import glob
import json
import logging
import sys
from pathlib import Path

import numpy as np

from avmap.trajeval import load_tum
from tools.fuse_map import aligned_poses, fuse_export, voxelize

log = logging.getLogger("build_map_viewer")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layer", action="append", required=True, help="id=label=glob:mode")
    p.add_argument("--lidar", default=None, help="session dir whose LiDAR scans form a reference layer")
    p.add_argument("--lidar-step", type=int, default=10)
    p.add_argument("--voxel", type=float, default=0.5, help="viewer voxel size (m)")
    p.add_argument("--out", required=True)
    return p.parse_args()


MAX_PART_POINTS = 1_000_000  # 9 bytes/point -> 12 MB of base64, under the 16 MB artifact file cap


def encode_parts(q: np.ndarray, c: np.ndarray, max_points: int) -> list[tuple[str, int]]:
    # Base64 parts of at most max_points: uint16 xyz for the part, then its uint8 rgb.
    out = []
    for s in range(0, len(q), max_points):
        qp, cp = q[s:s + max_points], c[s:s + max_points]
        out.append((base64.b64encode(qp.astype("<u2").tobytes() + cp.astype(np.uint8).tobytes()).decode("ascii"),
                    int(len(qp))))
    return out


def parse_layer(spec: str) -> tuple[str, str, list[Path], str]:
    lid, label, rest = spec.split("=", 2)
    pattern, mode = rest.rsplit(":", 1)
    exports = sorted(Path(p) for p in glob.glob(pattern) if (Path(p) / "manifest.json").exists())
    if not exports:
        raise SystemExit(f"layer {lid}: no exports match {pattern}")
    return lid, label, exports, mode


def lidar_cloud(session: Path, step: int, voxel: float) -> tuple[np.ndarray, np.ndarray]:
    files = sorted((session / "lidar").glob("*.npz"))[::step]
    p = np.concatenate([np.load(f)["points"].astype(np.float64) for f in files])
    p, _ = voxelize(p, np.zeros((len(p), 3), np.uint8), voxel)
    lo, hi = np.percentile(p[:, 2], [2, 98])
    z = np.clip((p[:, 2] - lo) / max(hi - lo, 1e-6), 0, 1)[:, None]  # deep teal (low) -> pale amber (high)
    return p, ((1 - z) * np.array([30, 110, 130]) + z * np.array([240, 200, 120])).astype(np.uint8)


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clouds, layers = {}, []
    for spec in args.layer:
        lid, label, exports, mode = parse_layer(spec)
        pts, cols, runs = [], [], []
        for ex in exports:
            p, c = fuse_export(ex, mode)
            pts.append(p)
            cols.append(c)
            ev = json.loads((ex / "results" / mode / "eval.json").read_text(encoding="utf-8"))
            runs.append({
                "name": ex.name, "metrics": {"ate_m": ev["ate_m"]["rmse"], "scale": ev["sim3_scale"],
                                             "drift_pct": ev["drift_pct_per_100m"],
                                             "length_m": ev["path_length_m"]["gt"],
                                             "coverage": ev["coverage"]["fraction"]},
                "gt_path": np.round(load_tum(ex / "groundtruth.tum")[1][::2], 2).tolist(),
                "slam_path": np.round(aligned_poses(ex, mode)[1][::2], 2).tolist(),
            })
            log.info("  %s %s: %d voxels, ATE %.2f m", lid, ex.name, len(p), ev["ate_m"]["rmse"])
        clouds[lid] = voxelize(np.concatenate(pts), np.concatenate(cols), args.voxel)
        layers.append({"id": lid, "label": label, "mode": mode, "runs": runs})
    if args.lidar:
        clouds["lidar"] = lidar_cloud(Path(args.lidar), args.lidar_step, args.voxel)

    allp = np.concatenate([p for p, _ in clouds.values()])
    lo, hi = allp.min(0), allp.max(0)
    scale = (hi - lo) / 65535.0
    manifest = {"box_min": lo.round(4).tolist(), "box_scale": scale.tolist(), "clouds": {}, "layers": layers}
    for old in out.glob("*.b64.txt"):
        old.unlink()  # earlier builds' parts; a layer may now have fewer
    for name, (p, c) in clouds.items():
        q = np.clip(np.round((p - lo) / scale), 0, 65535).astype("<u2")
        parts = []
        for k, (blob, n) in enumerate(encode_parts(q, c.astype(np.uint8), MAX_PART_POINTS)):
            fname = f"{name}-{k}.b64.txt"
            (out / fname).write_text(blob)
            parts.append({"file": fname, "points": n})
        manifest["clouds"][name] = {"parts": parts, "points": int(len(p))}
        log.info("%s: %d points in %d part(s)", name, len(p), len(parts))
    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    log.info("-> %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
