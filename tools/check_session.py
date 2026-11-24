"""Sanity-check a recorded session: completeness, timing, storage, depth vs LiDAR.

    python -m tools.check_session                                   # latest session
    python -m tools.check_session data/sessions/<name> --depth-frames 20

Checks:
  * every frame has every camera image / depth file / LiDAR scan, no `missing`
  * sim-time spacing equals the capture period (deterministic stepping)
  * pose-derived speed agrees with reported speed (pose and timer in step)
  * bytes per frame, realtime factor, projected size and wall time of a full run
  * depth calibration: LiDAR points projected into each depth camera; fits the
    meters-per-unit scale (expected: far plane) and reports the residual.
    The residual grows with speed because a 360 deg LiDAR sweep is smeared
    over its scan period, so read it alongside the speed column.

Exit status is 1 if any hard check fails (missing data, irregular timing).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

from avmap import config as cfg
from avmap.camera import SKY_THRESHOLD, camera_pose, project
from avmap.slam import stereo_baseline
from avmap.stereo import disparity_errors, forward_offset

log = logging.getLogger("check_session")

MIN_DEPTH_M, MAX_DEPTH_M = 2.0, 60.0  # compare only where both sensors are reliable


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", nargs="?", default=None, help="session dir (default: newest in data/sessions)")
    p.add_argument("--depth-frames", type=int, default=10, help="frames sampled for the depth check")
    p.add_argument("--sync-frames", type=int, default=6, help="moving frames sampled for the stereo sync check")
    p.add_argument("--extrinsics", default=None,
                   help="extrinsics.json to use (default: the session's own; sessions recorded before "
                        "it existed can borrow one from a later session with the same rig)")
    return p.parse_args()


def load_mounts(session: Path, calib: dict, override: str | None) -> tuple[dict[str, list[float]], str]:
    # Camera position offsets from the ego state pos: measured if available, else configured.
    path = Path(override) if override else session / "extrinsics.json"
    if path.exists():
        sensors = json.loads(path.read_text(encoding="utf-8"))["sensors"]
        return {k: v["offset_vehicle"] for k, v in sensors.items()}, f"measured ({path})"
    return {k: v["mount"]["pos"] for k, v in calib["cameras"].items()}, \
        "CONFIGURED mount (not measured; known to be ~1.2 m off the ego state pos)"


def latest_session() -> Path:
    root = cfg.REPO_ROOT / "data" / "sessions"
    sessions = sorted((d for d in root.iterdir() if (d / "metadata.json").exists()),
                      key=lambda d: d.stat().st_mtime) if root.exists() else []
    if not sessions:
        raise SystemExit(f"no finished sessions under {root}")
    return sessions[-1]


def dir_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def check_files(session: Path, frames: list[dict], calib: dict) -> list[str]:
    errors = []
    expected = {f"images/{c}": ".png" for c in calib["cameras"]}
    expected |= {str(d.relative_to(session)).replace("\\", "/"): ".npz"
                 for d in (session / "depth").glob("*") if d.is_dir()}
    if (session / "lidar").exists():
        expected["lidar"] = ".npz"
    for rel, ext in expected.items():
        have = {p.stem for p in (session / rel).glob(f"*{ext}")}
        lost = [f["frame"] for f in frames if f"{f['frame']:06d}" not in have]
        status = "ok" if not lost else f"MISSING {len(lost)} (first {lost[:5]})"
        log.info("  %-28s %5d files  %s", rel, len(have), status)
        if lost:
            errors.append(f"{rel}: {len(lost)} frames missing")
    flagged = [f["frame"] for f in frames if f.get("missing")]
    if flagged:
        errors.append(f"{len(flagged)} frames flagged missing data (first {flagged[:5]})")
    return errors


def check_timing(frames: list[dict], period: float) -> list[str]:
    t = np.array([f["sim_time"] for f in frames])
    dt = np.diff(t)
    log.info("  sim time %.2f -> %.2f s, dt min/mean/max %.4f / %.4f / %.4f (expected %.4f)",
             t[0], t[-1], dt.min(), dt.mean(), dt.max(), period)
    errors = []
    if np.any(np.abs(dt - period) > 0.25 * period):
        errors.append(f"irregular frame spacing: {int(np.sum(np.abs(dt - period) > 0.25 * period))} gaps")
    pos = np.array([f["ego"]["pos"] for f in frames])
    speed = np.array([f["speed"] for f in frames])
    derived = np.linalg.norm(np.diff(pos, axis=0), axis=1) / dt
    err = np.abs(derived - (speed[1:] + speed[:-1]) / 2)
    log.info("  pose-derived vs reported speed: mean |err| %.3f m/s, max %.3f m/s", err.mean(), err.max())
    if err.mean() > 0.2:
        errors.append(f"pose and speed disagree (mean {err.mean():.2f} m/s): pose/timer out of step?")
    return errors


def report_throughput(session: Path, meta: dict, frames: list[dict]) -> None:
    n = len(frames)
    size = dir_bytes(session)
    wall = meta.get("wall_seconds") or frames[-1]["wall_time"]
    sim = n * meta["dt"]
    log.info("  %d frames, %.2f GB (%.1f MB/frame), %.0f s wall for %.0f s sim -> %.2fx realtime",
             n, size / 1e9, size / n / 1e6, wall, sim, sim / wall)
    goal = meta["route"]["length_m"] + meta["route"].get("overlap_m", 0.0)
    speed = meta["ai"]["speed_limit_kph"] / 3.6
    full = goal / speed / meta["dt"]
    log.info("  full run (%.0f m at <=%.0f km/h): >= %.0f frames, ~%.0f GB, ~%.0f min wall",
             goal, speed * 3.6, full, full * size / n / 1e9, full * wall / n / 60)


def depth_residuals(session: Path, frame: dict, cam: str, cal: dict,
                    mount_pos: list[float]) -> tuple[np.ndarray, np.ndarray] | None:
    # (lidar planar depth, normalized depth buffer value) at the projected LiDAR points.
    stem = f"{frame['frame']:06d}"
    depth_file, lidar_file = session / "depth" / cam / f"{stem}.npz", session / "lidar" / f"{stem}.npz"
    if not depth_file.exists() or not lidar_file.exists():
        return None
    K = cal["intrinsics"]
    pose = camera_pose(frame["ego"]["pos"], frame["ego"]["dir"], frame["ego"]["up"],
                       mount_pos, cal["mount"]["dir"])
    uv, z = project(np.load(lidar_file)["points"], pose, K["fx"], K["fy"], K["cx"], K["cy"])
    u, v = np.floor(uv[:, 0]), np.floor(uv[:, 1])
    ok = (z > MIN_DEPTH_M) & (z < MAX_DEPTH_M) & (u >= 0) & (u < K["width"]) & (v >= 0) & (v < K["height"])
    buf = np.load(depth_file)["depth"][v[ok].astype(int), u[ok].astype(int)]
    sky = buf >= SKY_THRESHOLD
    return z[ok][~sky], buf[~sky]


def check_depth(session: Path, frames: list[dict], calib: dict, n_frames: int, extrinsics: str | None) -> None:
    cams = [d.name for d in (session / "depth").glob("*") if d.is_dir()] if (session / "depth").exists() else []
    if not cams or not (session / "lidar").exists():
        log.info("  skipped (needs depth and lidar)")
        return
    mounts, source = load_mounts(session, calib, extrinsics)
    log.info("  camera positions: %s", source)
    picks = np.linspace(0, len(frames) - 1, min(n_frames, len(frames))).astype(int)
    for cam in cams:
        cal = calib["cameras"][cam]
        far = cal["near_far_planes"][1]
        log.info("  %s (far plane %.0f m)", cam, far)
        log.info("    %5s %7s %6s %9s %10s %9s", "frame", "speed", "points", "scale", "bias", "rel err")
        scales = []
        for k in picks:
            res = depth_residuals(session, frames[k], cam, cal, mounts[cam])
            if res is None or len(res[0]) < 100:
                continue
            z, buf = res
            scale = float(np.median(z / buf))
            meters = buf * far
            scales.append(scale)
            log.info("    %5d %5.1f m/s %6d %9.1f %+8.2f m %8.1f%%", frames[k]["frame"], frames[k]["speed"],
                     len(z), scale, np.median(meters - z), 100 * np.median(np.abs(meters - z) / z))
        if scales:
            s = float(np.median(scales))
            verdict = "matches far plane" if abs(s / far - 1) < 0.05 else "DOES NOT match far plane"
            log.info("    median scale %.1f m/unit -> %s (meters = value * far)", s, verdict)


STEREO_PAIR = ("cam_stereo_left", "cam_stereo_right")
SYNC_MIN_SPEED = 3.0  # m/s; below this the timing signal is too weak to measure
SYNC_MAX_MS = 10.0  # well under one 16.7 ms physics step at 60 Hz


def check_stereo_sync(session: Path, frames: list[dict], calib: dict, n_frames: int,
                      extrinsics: str | None) -> list[str]:
    # Time offset between the stereo images from forward-motion flow in the
    # disparity error (avmap.stereo). The streaming recorder had the right
    # camera ~35-65 ms ahead; adhoc capture should be ~0.
    left_name, right_name = STEREO_PAIR
    if not all(c in calib["cameras"] for c in STEREO_PAIR) or not (session / "depth" / left_name).exists():
        log.info("  skipped (needs %s + %s and left depth)", *STEREO_PAIR)
        return []
    cal = calib["cameras"][left_name]
    mounts, _ = load_mounts(session, calib, extrinsics)
    bf = stereo_baseline(mounts[left_name], mounts[right_name]) * cal["intrinsics"]["fx"]
    far = cal["near_far_planes"][1]
    moving = [f for f in frames if f["speed"] >= SYNC_MIN_SPEED]
    if not moving:
        log.info("  skipped (no frames above %.0f m/s)", SYNC_MIN_SPEED)
        return []
    picks = [moving[i] for i in np.linspace(0, len(moving) - 1, min(n_frames, len(moving))).astype(int)]
    offsets_ms = []
    for f in picks:
        stem = f"{f['frame']:06d}"
        left = cv2.imread(str(session / "images" / left_name / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        right = cv2.imread(str(session / "images" / right_name / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        depth = np.load(session / "depth" / left_name / f"{stem}.npz")["depth"] * far
        err, u, z = disparity_errors(left, right, depth, bf, cal["intrinsics"]["cx"])
        if len(err) < 50:
            continue
        dz = forward_offset(err, u, z)
        offsets_ms.append(1000 * dz / f["speed"])
        log.info("    frame %5d  %4.1f m/s  %4d matches  right camera %+6.3f m ahead = %+6.1f ms",
                 f["frame"], f["speed"], len(err), dz, offsets_ms[-1])
    if not offsets_ms:
        return ["stereo sync: too few matches to measure"]
    med = float(np.median(offsets_ms))
    log.info("    median stereo time offset %+.1f ms (limit %.0f)", med, SYNC_MAX_MS)
    return [f"stereo pair not synchronized: right camera {med:+.1f} ms from left"] if abs(med) > SYNC_MAX_MS else []


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    session = Path(args.session) if args.session else latest_session()
    meta = json.loads((session / "metadata.json").read_text(encoding="utf-8"))
    calib = json.loads((session / "calib.json").read_text(encoding="utf-8"))
    with (session / "frames.jsonl").open(encoding="utf-8") as fh:
        frames = [json.loads(line) for line in fh if line.strip()]
    if len(frames) < 2:
        raise SystemExit(f"{session}: only {len(frames)} frames recorded")

    log.info("%s: %s after %d frames, %.0f m", session.name, meta.get("termination"), len(frames),
             meta.get("travelled_m", 0.0))
    errors: list[str] = []
    log.info("files:")
    errors += check_files(session, frames, calib)
    log.info("timing:")
    errors += check_timing(frames, meta["dt"])
    log.info("throughput:")
    report_throughput(session, meta, frames)
    log.info("depth vs lidar:")
    check_depth(session, frames, calib, args.depth_frames, args.extrinsics)
    log.info("stereo sync:")
    errors += check_stereo_sync(session, frames, calib, args.sync_frames, args.extrinsics)

    if errors:
        log.info("\nFAILED:\n  " + "\n  ".join(errors))
        return 1
    log.info("\nall hard checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
