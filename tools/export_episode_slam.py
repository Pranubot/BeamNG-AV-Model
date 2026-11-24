"""Export stage-1 episodes for ORB-SLAM3 RGB-D (and evaluation / map fusion).

    python -m tools.export_episode_slam data/stage1/pilot3                # every episode in a run
    python -m tools.export_episode_slam data/stage1/pilot3/episodes/<id>  # one episode

Writes data/slam/<episode_id>/ in the layout tools.run_orbslam / eval_slam /
fuse_map use: rgbd/rgb, rgbd/depth (copied from the shards, no re-encoding),
rgbd/associations.txt, settings_rgbd.yaml (centre-camera intrinsics, depth
factor 500 units/m), groundtruth.tum (camera pose from the ego state and the
episode's measured extrinsics, OpenCV axes) and manifest.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import tarfile
from pathlib import Path

import pandas as pd

from avmap import config as cfg
from avmap.slam import camera_trajectory, orbslam_settings, tum_line

log = logging.getLogger("export_episode_slam")

RGBD_FEATURES = 1500  # 640x480 (~0.3 MP); ORB-SLAM3's TUM RGB-D settings use 1000 at 640x480
VIRTUAL_BASELINE_M = 0.54  # RGB-D "close point" threshold = ThDepth x b (~22 m), as for the ring


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("path", help="a run dir (data/stage1/<run>) or one episode dir")
    p.add_argument("--force", action="store_true", help="replace existing exports")
    return p.parse_args()


def episode_dirs(path: Path) -> list[Path]:
    if (path / "meta.json").exists():
        return [path]
    eps = sorted(d for d in (path / "episodes").iterdir() if (d / "meta.json").exists())
    if not eps:
        raise SystemExit(f"no episodes under {path}")
    return eps


def export_episode(ep: Path, out: Path) -> dict:
    meta = json.loads((ep / "meta.json").read_text(encoding="utf-8"))
    tel = pd.read_parquet(ep / "telemetry.parquet")
    tel = tel[tel["missing"].map(len) == 0]
    cam = meta["camera"]
    offset = meta["extrinsics_measured"][cam["name"]]["offset_vehicle"]
    mount_dir = meta["config"]["rig"]["cameras"][0]["dir"]
    eid = meta["episode_id"]
    rgb_dir, depth_dir = out / "rgbd" / "rgb", out / "rgbd" / "depth"
    rgb_dir.mkdir(parents=True)
    depth_dir.mkdir(parents=True)

    wanted = {f"{eid}/{f:06d}" for f in tel["frame"]}
    for shard in sorted((ep / "shards").glob("*.tar")):
        with tarfile.open(shard) as tf:
            for m in tf.getmembers():
                key, ext = m.name.split(".", 1)
                if key not in wanted or ext not in ("png", "depth.png"):
                    continue
                stem = key.rsplit("/", 1)[1]
                target = (rgb_dir if ext == "png" else depth_dir) / f"{stem}.png"
                target.write_bytes(tf.extractfile(m).read())

    stems = [f"{f:06d}" for f in tel["frame"]]
    t = tel["sim_time"].to_numpy()
    (out / "rgbd" / "associations.txt").write_text(
        "".join(f"{x:.6f} rgb/{s}.png {x:.6f} depth/{s}.png\n" for x, s in zip(t, stems)), encoding="utf-8")
    frames = [{"sim_time": float(r.sim_time),
               "ego": {"pos": [r.pos_x, r.pos_y, r.pos_z], "dir": [r.dir_x, r.dir_y, r.dir_z],
                       "up": [r.up_x, r.up_y, r.up_z]}} for r in tel.itertuples()]
    ts, centers, rots = camera_trajectory(frames, offset, mount_dir)
    (out / "groundtruth.tum").write_text(
        f"# timestamp tx ty tz qx qy qz qw  ({cam['name']}, camera-to-world, OpenCV axes, BeamNG world)\n"
        + "".join(tum_line(*row) + "\n" for row in zip(ts, centers, rots)), encoding="utf-8")
    units = meta["depth"]["units_per_m"]
    (out / "settings_rgbd.yaml").write_text(
        orbslam_settings(cam["intrinsics"], meta["sim"]["hz"], VIRTUAL_BASELINE_M, "rgbd",
                         depth_factor=units, n_features=RGBD_FEATURES), encoding="utf-8")
    manifest = {"session": eid, "kind": "stage1_episode", "route_id": meta["route_id"], "split": meta["split"],
                "frames": len(tel), "fps": meta["sim"]["hz"], "intrinsics": cam["intrinsics"],
                "extrinsics": {"source": "episode meta.json extrinsics_measured", "offset_vehicle": offset},
                "depth": {"format": "uint16 PNG", "scale_per_m": units, "invalid": 0,
                          "kind": f"planar z-depth of {cam['name']}"},
                "groundtruth": f"{cam['name']} camera-to-world in BeamNG world frame, OpenCV camera axes"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for ep in episode_dirs(Path(args.path)):
        out = cfg.REPO_ROOT / "data" / "slam" / ep.name
        if out.exists():
            if not args.force:
                log.info("%s exists, skipping (use --force)", out)
                continue
            shutil.rmtree(out)
        m = export_episode(ep, out)
        log.info("%s [%s]: %d frames -> %s", ep.name, m["split"], m["frames"], out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
