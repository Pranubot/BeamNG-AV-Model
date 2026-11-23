"""Export a recorded session for ORB-SLAM3 (stereo + RGB-D) with ground truth for evo.

    python -m tools.export_slam                                  # newest session
    python -m tools.export_slam data/sessions/<name> --max-frames 300

Writes data/slam/<session>/:

    stereo/image_0/, image_1/, times.txt   KITTI layout   -> ORB-SLAM3 stereo_kitti
    rgbd/rgb/, depth/, associations.txt    TUM layout     -> ORB-SLAM3 rgbd_tum
    settings_stereo.yaml, settings_rgbd.yaml               ORB-SLAM3 v1.0 settings
    groundtruth.tum                         left camera, world frame, OpenCV axes
    manifest.json                           provenance (session, extrinsics, baseline)

Images are hard links to the session files where possible (no extra disk use).
Depth becomes 16-bit PNG millimetres; sky and >65.5 m are 0 (invalid).
Ground truth uses the session's measured extrinsics.json and refuses to run
without one: the configured mounts are ~1.2 m off the ego state pos.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from avmap import config as cfg
from avmap.slam import (DEPTH_MAX_M, DEPTH_SCALE, camera_trajectory, depth_png_array, orbslam_settings,
                        stereo_baseline, tum_line)

log = logging.getLogger("export_slam")

LEFT, RIGHT = "cam_stereo_left", "cam_stereo_right"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", nargs="?", default=None, help="session dir (default: newest in data/sessions)")
    p.add_argument("--out", default=None, help="output dir (default: data/slam/<session>)")
    p.add_argument("--max-frames", type=int, default=None, help="export only the first N frames")
    p.add_argument("--workers", type=int, default=8, help="threads converting depth")
    p.add_argument("--force", action="store_true", help="replace an existing export")
    return p.parse_args()


def latest_session() -> Path:
    root = cfg.REPO_ROOT / "data" / "sessions"
    done = sorted((d for d in root.iterdir() if (d / "metadata.json").exists()), key=lambda d: d.stat().st_mtime)
    if not done:
        raise SystemExit(f"no finished sessions under {root}")
    return done[-1]


def link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def convert_depth(src: Path, dst: Path, far: float) -> None:
    Image.fromarray(depth_png_array(np.load(src)["depth"], far)).save(dst)


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    session = Path(args.session) if args.session else latest_session()
    out = Path(args.out) if args.out else cfg.REPO_ROOT / "data" / "slam" / session.name
    ext_path = session / "extrinsics.json"
    if not ext_path.exists():
        raise SystemExit(f"{ext_path} missing: record with tools.record_ring (measures extrinsics) "
                         "or copy one from a session with the same rig")
    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} exists (use --force to replace)")
        shutil.rmtree(out)

    meta = json.loads((session / "metadata.json").read_text(encoding="utf-8"))
    calib = json.loads((session / "calib.json").read_text(encoding="utf-8"))["cameras"]
    ext = json.loads(ext_path.read_text(encoding="utf-8"))
    offsets = {k: v["offset_vehicle"] for k, v in ext["sensors"].items()}
    with (session / "frames.jsonl").open(encoding="utf-8") as fh:
        frames = [json.loads(line) for line in fh if line.strip()]
    frames = frames[: args.max_frames] if args.max_frames else frames
    if any(f.get("missing") for f in frames):
        raise SystemExit("session has frames with missing data; run tools.check_session first")

    left, right = calib[LEFT], calib[RIGHT]
    if left["intrinsics"] != right["intrinsics"] or left["mount"]["dir"] != right["mount"]["dir"]:
        raise SystemExit("stereo pair is not rectified (different intrinsics or directions)")
    baseline = stereo_baseline(offsets[LEFT], offsets[RIGHT])
    far = float(left["near_far_planes"][1])
    fps = 1.0 / meta["dt"]

    stereo, rgbd = out / "stereo", out / "rgbd"
    for d in (stereo / "image_0", stereo / "image_1", rgbd / "rgb", rgbd / "depth"):
        d.mkdir(parents=True)

    t, centers, rots = camera_trajectory(frames, offsets[LEFT], left["mount"]["dir"])
    log.info("exporting %d frames of %s -> %s", len(frames), session.name, out)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = []
        for f in frames:
            stem = f"{f['frame']:06d}"
            link_or_copy(session / "images" / LEFT / f"{stem}.png", stereo / "image_0" / f"{stem}.png")
            link_or_copy(session / "images" / RIGHT / f"{stem}.png", stereo / "image_1" / f"{stem}.png")
            link_or_copy(session / "images" / LEFT / f"{stem}.png", rgbd / "rgb" / f"{stem}.png")
            jobs.append(pool.submit(convert_depth, session / "depth" / LEFT / f"{stem}.npz",
                                    rgbd / "depth" / f"{stem}.png", far))
        for k, job in enumerate(jobs, 1):
            job.result()
            if k % 500 == 0:
                log.info("  depth %d/%d", k, len(jobs))

    stems = [f"{f['frame']:06d}" for f in frames]
    (stereo / "times.txt").write_text("".join(f"{x:.6f}\n" for x in t), encoding="utf-8")
    (rgbd / "associations.txt").write_text(
        "".join(f"{x:.6f} rgb/{s}.png {x:.6f} depth/{s}.png\n" for x, s in zip(t, stems)), encoding="utf-8")
    (out / "groundtruth.tum").write_text(
        "# timestamp tx ty tz qx qy qz qw  (cam_stereo_left, camera-to-world, OpenCV axes, BeamNG world)\n"
        + "".join(tum_line(*row) + "\n" for row in zip(t, centers, rots)), encoding="utf-8")
    for mode in ("stereo", "rgbd"):
        (out / f"settings_{mode}.yaml").write_text(
            orbslam_settings(left["intrinsics"], fps, baseline, mode), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({
        "session": session.name,
        "frames": len(frames),
        "extrinsics": {"source": str(ext_path), "note": ext.get("source"), "offsets_vehicle": offsets},
        "stereo_baseline_m": round(baseline, 6),
        "fps": fps,
        "depth": {"format": "uint16 PNG", "scale_per_m": DEPTH_SCALE, "max_m": DEPTH_MAX_M,
                  "invalid": 0, "kind": "planar z-depth of cam_stereo_left"},
        "groundtruth": "cam_stereo_left camera-to-world in BeamNG world frame, OpenCV camera axes",
    }, indent=2), encoding="utf-8")
    log.info("done: baseline %.4f m, %.1f fps, trajectory %.0f m", baseline, fps,
             float(np.linalg.norm(np.diff(centers, axis=0), axis=1).sum()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
