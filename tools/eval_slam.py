"""Evaluate an ORB-SLAM3 run against the simulator ground truth.

    python -m tools.eval_slam --mode stereo                # newest export
    python -m tools.eval_slam data/slam/<session> --mode rgbd

Reads <export>/groundtruth.tum and <export>/results/<mode>/CameraTrajectory.txt,
aligns them (SE(3); stereo and RGB-D are metric, the Sim(3) scale is reported to
show scale error), and writes results/<mode>/eval.json and eval.png:

  * coverage: fraction of frames ORB-SLAM3 returned a pose for
  * ATE: absolute position error after alignment (RMSE / median / max)
  * drift: median translational error over 100 m segments, % of distance
  * elevation: GT vs estimated height range and max height error
  * loop closure / map merges, counted from the ORB-SLAM3 log
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from avmap import config as cfg
from avmap.trajeval import associate, load_tum, relative_drift, umeyama

log = logging.getLogger("eval_slam")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("export", nargs="?", default=None, help="export dir (default: newest in data/slam)")
    p.add_argument("--mode", default="stereo", help="results/<mode> to evaluate")
    return p.parse_args()


def latest_export() -> Path:
    root = cfg.REPO_ROOT / "data" / "slam"
    done = sorted((d for d in root.iterdir() if (d / "manifest.json").exists()),
                  key=lambda d: d.stat().st_mtime) if root.exists() else []
    if not done:
        raise SystemExit(f"no exports under {root}")
    return done[-1]


def log_events(log_path: Path) -> dict[str, int]:
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    return {"loops_detected": len(re.findall(r"loop detected", text, re.IGNORECASE)),
            "map_merges": len(re.findall(r"merge detected", text, re.IGNORECASE)),
            "maps_created": len(re.findall(r"Creation of new map", text, re.IGNORECASE))}


def plot(path: Path, gt: np.ndarray, est: np.ndarray, err: np.ndarray, title: str) -> None:
    dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(gt, axis=0), axis=1))])
    fig = plt.figure(figsize=(14, 10), dpi=100)
    ax = fig.add_subplot(1, 2, 1)
    ax.plot(gt[:, 0], gt[:, 1], "k-", lw=1.5, label="ground truth")
    ax.plot(est[:, 0], est[:, 1], "r-", lw=1.0, label="ORB-SLAM3 (aligned)")
    ax.plot(*gt[0, :2], "go", ms=8, label="start")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title(title)
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(dist, gt[:, 2], "k-", label="ground truth")
    ax2.plot(dist, est[:, 2], "r-", label="estimate")
    ax2.set_ylabel("z (m)")
    ax2.legend()
    ax2.grid(alpha=0.3)
    ax3 = fig.add_subplot(2, 2, 4)
    ax3.plot(dist, err, "b-")
    ax3.set_xlabel("distance along trajectory (m)")
    ax3.set_ylabel("position error (m)")
    ax3.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    export = Path(args.export) if args.export else latest_export()
    results = export / "results" / args.mode
    traj = results / "CameraTrajectory.txt"
    if not traj.exists():
        raise SystemExit(f"{traj} missing; run tools.run_orbslam --mode {args.mode}")

    t_gt, p_gt, _ = load_tum(export / "groundtruth.tum")
    t_est, p_est, _ = load_tum(traj)
    i_est, i_gt = associate(t_est, t_gt)
    if len(i_est) < 10:
        raise SystemExit(f"only {len(i_est)} poses matched ground-truth timestamps")
    est, gt = p_est[i_est], p_gt[i_gt]

    s_sim, _, _ = umeyama(est, gt, with_scale=True)
    _, rot, trans = umeyama(est, gt, with_scale=False)
    aligned = est @ rot.T + trans
    err = np.linalg.norm(aligned - gt, axis=1)
    gt_len = float(np.linalg.norm(np.diff(gt, axis=0), axis=1).sum())

    report = {
        "export": export.name,
        "mode": args.mode,
        "coverage": {"gt_frames": int(len(t_gt)), "estimated": int(len(t_est)), "matched": int(len(i_est)),
                     "fraction": round(len(i_est) / len(t_gt), 4)},
        "path_length_m": {"gt": round(gt_len, 1),
                          "estimate": round(float(np.linalg.norm(np.diff(aligned, axis=0), axis=1).sum()), 1)},
        "sim3_scale": round(s_sim, 5),
        "ate_m": {"rmse": round(float(np.sqrt(np.mean(err ** 2))), 3), "median": round(float(np.median(err)), 3),
                  "max": round(float(err.max()), 3)},
        "ate_pct_of_length": round(100 * float(np.sqrt(np.mean(err ** 2))) / gt_len, 3),
        "drift_pct_per_100m": round(relative_drift(aligned, gt, 100.0), 3),
        "elevation_m": {"gt_range": round(float(np.ptp(gt[:, 2])), 2),
                        "estimate_range": round(float(np.ptp(aligned[:, 2])), 2),
                        "max_abs_error": round(float(np.abs(aligned[:, 2] - gt[:, 2]).max()), 3)},
        "orbslam_log": log_events(results / "orbslam.log"),
    }
    (results / "eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot(results / "eval.png", gt, aligned, err,
         f"{args.mode}: ATE RMSE {report['ate_m']['rmse']} m over {gt_len:.0f} m")
    log.info(json.dumps(report, indent=2))
    log.info("-> %s, %s", results / "eval.json", results / "eval.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
