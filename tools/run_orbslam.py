"""Run ORB-SLAM3 (Docker image avmap/orbslam3) on an export from tools.export_slam.

    docker build -t avmap/orbslam3 slam/orbslam3          # once, ~20-40 min
    python -m tools.run_orbslam --mode stereo              # newest export
    python -m tools.run_orbslam data/slam/<session> --mode rgbd

Results go to <export>/results/<mode>/: CameraTrajectory.txt (TUM, every
tracked frame), KeyFrameTrajectory.txt (TUM, keyframes; rgbd only) and orbslam.log.
The examples never run faster than the recorded 10 Hz, and slower when tracking
can't keep up: at 1280x720 with 3000 features under Docker Desktop the full ring
(2925 frames) takes well over the ~5 min of driving.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from avmap import config as cfg

log = logging.getLogger("run_orbslam")

IMAGE = "avmap/orbslam3"
ROOT = "/opt/ORB_SLAM3"
VOCAB = f"{ROOT}/Vocabulary/ORBvoc.txt"
COMMANDS = {
    "stereo": [f"{ROOT}/Examples/Stereo/stereo_kitti", VOCAB, "/data/settings_stereo.yaml", "/data/stereo"],
    "rgbd": [f"{ROOT}/Examples/RGB-D/rgbd_tum", VOCAB, "/data/settings_rgbd.yaml", "/data/rgbd",
             "/data/rgbd/associations.txt"],
}
# stereo_kitti saves only the per-frame trajectory; rgbd_tum also saves keyframes.
OUTPUTS = {"stereo": ("CameraTrajectory.txt",), "rgbd": ("CameraTrajectory.txt", "KeyFrameTrajectory.txt")}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("export", nargs="?", default=None, help="export dir (default: newest in data/slam)")
    p.add_argument("--mode", choices=sorted(COMMANDS), default="stereo")
    p.add_argument("--image", default=IMAGE)
    return p.parse_args()


def latest_export() -> Path:
    root = cfg.REPO_ROOT / "data" / "slam"
    done = sorted((d for d in root.iterdir() if (d / "manifest.json").exists()),
                  key=lambda d: d.stat().st_mtime) if root.exists() else []
    if not done:
        raise SystemExit(f"no exports under {root}; run tools.export_slam first")
    return done[-1]


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    export = (Path(args.export) if args.export else latest_export()).resolve()
    if not (export / "manifest.json").exists():
        raise SystemExit(f"{export} is not an export (no manifest.json)")
    if shutil.which("docker") is None:
        raise SystemExit("docker not found on PATH")
    probe = subprocess.run(["docker", "image", "inspect", args.image], capture_output=True)
    if probe.returncode != 0:
        raise SystemExit(f"image {args.image} not found (is Docker running?); build it with:\n"
                         f"  docker build -t {args.image} slam/orbslam3")

    results = export / "results" / args.mode
    if results.exists():
        stamp = datetime.fromtimestamp(results.stat().st_mtime).strftime("%Y%m%d_%H%M%S")
        results.rename(results.with_name(f"{args.mode}_{stamp}"))  # keep earlier runs
    results.mkdir(parents=True)

    # stdbuf: line-buffer the example's stdout so orbslam.log shows progress
    # (loss of tracking, new maps, loop closures) while it runs, not in 4 KB chunks.
    cmd = ["docker", "run", "--rm", "-v", f"{export}:/data", "-w", f"/data/results/{args.mode}",
           args.image, "stdbuf", "-oL", "-eL", *COMMANDS[args.mode]]
    log.info("running ORB-SLAM3 %s on %s", args.mode, export.name)
    with (results / "orbslam.log").open("w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
    missing = [o for o in OUTPUTS[args.mode] if not (results / o).exists()]
    tail = (results / "orbslam.log").read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
    log.info("\n".join(tail))
    if proc.returncode != 0 or missing:
        log.error("ORB-SLAM3 failed (exit %d, missing %s); full log: %s", proc.returncode, missing,
                  results / "orbslam.log")
        return 1
    log.info("trajectories -> %s", results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
