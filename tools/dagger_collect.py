"""DAgger collection: the policy drives, every frame gets the expert's label.

    python -m tools.dagger_collect --model p3s_v3a --routes train --run-name dag1a \\
        --expert-runs data/stage1/cov1 data/stage1/cov2_s25

Same scenario, camera and episode format as tools.collect, but the trained policy
steers and avtrain.dagger labels each frame from the AI's recorded passes of the
route. When the policy fails (off the expert's line, collision, stall) the episode
ends and a new one starts SKIP_M further on, so the whole route is covered.
Use train routes only. Then build a cache from the old and new runs together:
tools.build_path_targets uses the labels stored here.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
from beamngpy import BeamNGpy

from beamng_harness.config import load_config

from avmap import config as cfg
from avmap.episode import ShardSink, depth_png_bytes, rgb_png_bytes, sample_json, signed_offset
from avmap.route import RouteTracker
from avmap.routeplan import CommandSchedule, Maneuver, with_windows
from avmap.sim import capture_adhoc
from avtrain.closedloop import COLLISION_DAMAGE, controls_from_output
from avtrain.dagger import MAX_OFFSET_M, RECOVERY_OFFSET_M, load_expert_line
from avtrain.policy import Policy
from avtrain.routeshape import RouteShape
from tools.collect import ARRIVAL_M, MIN_DRIVE_M, Episode, resolve_routes
from tools.drive import checkpoint_path

log = logging.getLogger("dagger")
SKIP_M = 20.0          # restart this far past a failure
FAIL_HOLD_S = 1.0      # off the line this long ends the episode
STALL_S = 8.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="training run name or a .pt path")
    p.add_argument("--routes", nargs="+", required=True, help="train route ids, or 'train'")
    p.add_argument("--expert-runs", nargs="+", required=True, help="tools.collect runs with the AI's passes")
    p.add_argument("--run-name", required=True)
    p.add_argument("--route-set", default="stage1_cov")
    p.add_argument("--config", default=str(cfg.REPO_ROOT / "configs" / "training_rig.yaml"))
    p.add_argument("--start-m", nargs="*", default=["train_09=50"], metavar="ROUTE=M")
    p.add_argument("--max-segments", type=int, default=10, help="episodes per route at most")
    p.add_argument("--max-frames", type=int, default=None, help="cap per episode (pilot runs)")
    p.add_argument("--lane-fraction", type=float, default=0.25)
    p.add_argument("--settle", type=float, default=3.0)
    p.add_argument("--writers", type=int, default=4)
    p.add_argument("--data-root", type=Path, default=None,
                   help="write the run here instead of data/stage1, e.g. on a bigger drive")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.speed_kph, a.aggression, a.perturb = None, None, False  # read by tools.collect.Episode
    return a


class PolicyEpisode(Episode):
    """A collect episode with the policy at the wheel."""

    def __init__(self, bng, hcfg, args, route_id, episode_id, out, policy: Policy, expert, start_m: float):
        super().__init__(bng, hcfg, argparse.Namespace(**{**vars(args), "start_m": start_m}), route_id,
                         episode_id, out)
        self.policy, self.expert = policy, expert
        self.schedule_maneuvers = with_windows([Maneuver(**m) for m in self.route.raw["maneuvers"]],
                                               *policy.command_windows, self.route.length)

    def engage(self) -> None:
        self.ego.set_shift_mode("arcade")
        self.ai = {"driver": "policy"}

    def run(self) -> str:
        a, r, c = self.args, self.route, self.cam_cfg
        w, h = c.resolution
        far = float(c.near_far_planes[1])
        sink = ShardSink(self.out / "shards", self.episode_id, workers=a.writers)
        tracker = RouteTracker(r, self.start_index)
        tracker.travelled = self.start_index * r.spacing
        schedule = CommandSchedule(self.schedule_maneuvers)
        shape = RouteShape(r.points, r.spacing)
        self.policy.reset()
        self.progress = tracker.travelled
        frame, t0, last_damage, off_since, slow_since = 0, time.monotonic(), None, None, None
        termination = "unknown"
        try:
            while termination == "unknown":
                self.ego.sensors.poll()
                st, el = self.ego.sensors["state"], self.ego.sensors["electrics"]
                damage = float(self.ego.sensors["damage"].get("damage", 0.0) or 0.0)
                sim_time = self.step / self.hcfg.capture.steps_per_second
                t = frame * self.dt
                speed = float(np.linalg.norm(st["vel"]))
                tracker.update(st["pos"])
                self.progress = max(self.progress, tracker.travelled)
                heading = r.heading(tracker.index, 4.0)
                lateral = signed_offset(st["pos"], r.points[tracker.index], heading)
                lane_target = a.lane_fraction * r.points[tracker.index, 3]
                command, to_junction, cmd_progress = schedule.update(tracker.travelled)
                yaw = math.atan2(st["dir"][1], st["dir"][0])
                cap = capture_adhoc({c.name: self.cam}, {c.name: (w, h)}, {c.name: c.render_depth})[c.name]
                missing = [k for k in ("colour", "depth") if cap.get(k) is None]
                if "colour" in missing:
                    raise RuntimeError("camera returned no colour frame")
                rgb = np.frombuffer(cap["colour"], np.uint8).reshape(h, w, -1)[:, :, :3]
                act = self.policy.act(rgb, speed, command, self.dt, to_junction, shape.at(cmd_progress),
                                      shape.turned(cmd_progress, yaw))
                ctl = controls_from_output(act["steer"], act["accel"], speed)

                lab = self.expert.label(st["pos"], yaw, tracker.index, speed)
                hit = last_damage is not None and damage - last_damage >= COLLISION_DAMAGE
                last_damage = damage
                reasons = (["sensor_missing"] if missing else []) + (["collision"] if hit else [])
                if lab.path is None:
                    reasons.append("off_route")
                row = self.row(frame, sim_time, time.monotonic() - t0, st, el, damage, speed, tracker, lateral,
                               lane_target, heading, yaw, command, to_junction, reasons, missing, cmd_progress)
                off = abs(lab.offset_m) if math.isfinite(lab.offset_m) else math.inf
                row.update(controller_source="policy", phase="recovery" if off > RECOVERY_OFFSET_M else "clean",
                           steering_input=ctl["steering"], throttle_input=ctl["throttle"], brake_input=ctl["brake"],
                           expert_offset_m=lab.offset_m, expert_heading_err=lab.heading_err,
                           expert_path=None if reasons else [float(v) for v in lab.path.ravel()],
                           expert_speed=lab.speed)
                self.rows.append(row)
                if not missing:
                    meta = sample_json(episode_id=self.episode_id, frame=frame, sim_time=round(sim_time, 4),
                                       command=command)
                    sink.submit(f"{self.episode_id}/{frame:06d}",
                                lambda col=cap["colour"], dep=cap["depth"], m=meta: {
                                    "png": rgb_png_bytes(col, w, h),
                                    "depth.png": depth_png_bytes(np.frombuffer(dep, np.float32).reshape(h, w), far),
                                    "json": m})
                frame += 1

                off_since = (t if off_since is None else off_since) if off > MAX_OFFSET_M else None
                slow_since = (t if slow_since is None else slow_since) if speed < 0.3 else None
                if tracker.travelled >= r.length - ARRIVAL_M:
                    termination = "arrived"
                elif hit:
                    termination = "collision"
                elif off_since is not None and t - off_since >= FAIL_HOLD_S:
                    termination = "off_line"
                elif slow_since is not None and t - slow_since >= STALL_S:
                    termination = "stalled"
                elif a.max_frames and frame >= a.max_frames:
                    termination = "max_frames"
                self.ego.control(**ctl)
                self.bng.control.step(self.spf, wait=True)
                self.step += self.spf
        finally:
            self.shards = sink.close()
            self.wall = time.monotonic() - t0
            self.cam.remove()
        return termination


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("beamngpy").setLevel(logging.WARNING)
    hcfg = load_config(args.config)
    routes = resolve_routes(args.routes, args.route_set)
    held_out = [x for x in routes if not x.startswith("train_")]
    if held_out:
        raise SystemExit(f"DAgger trains on what it drives; val/test routes are not allowed: {held_out}")
    starts = {k: float(v) for k, v in (s.split("=") for s in args.start_m)}
    experts = {x: load_expert_line(x, [Path(p) for p in args.expert_runs]) for x in routes}  # fail before the sim
    root = (args.data_root or cfg.REPO_ROOT / hcfg.capture.output_dir) / args.run_name
    if root.exists():
        raise SystemExit(f"{root} already exists")
    (root / "episodes").mkdir(parents=True)
    ckpt = checkpoint_path(args.model)
    policy = Policy(ckpt, device=args.device)
    extra = {"run": args.run_name, "created": datetime.now().isoformat(), "config": asdict(hcfg),
             "dagger": {"model": str(ckpt), "epoch": policy.epoch, "expert_runs": args.expert_runs}}
    b = hcfg.beamng
    bng = BeamNGpy(b.host, b.port, home=b.home or cfg.BNG_HOME, user=b.user)
    bng.open(launch=b.launch)
    summary, errors = [], 0
    try:
        for route_id in routes:
            start = starts.get(route_id, 0.0)
            for seg in range(args.max_segments):
                eid = f"{args.run_name}_{route_id}_r{seg}"
                out = root / "episodes" / eid
                out.mkdir(parents=True)
                ep = PolicyEpisode(bng, hcfg, args, route_id, eid, out, policy, experts[route_id], start)
                try:
                    ep.setup()
                    termination = ep.run()
                except KeyboardInterrupt:
                    raise
                except Exception as exc:
                    log.exception("episode %s failed", eid)
                    termination, errors = f"error: {exc}", errors + 1
                    if errors >= 5:
                        raise RuntimeError("5 episodes failed with errors; stopping") from exc
                progress = getattr(ep, "progress", start)
                if len(ep.rows) >= 3 and not termination.startswith("error"):
                    meta = ep.write(termination, extra)
                    summary.append({k: meta[k] for k in ("episode_id", "route_id", "split", "termination", "frames",
                                                        "label_valid_frames", "wall_seconds")})
                    rec = sum(x["phase"] == "recovery" and x["label_valid"] for x in ep.rows)
                    log.info("%s %.0f-%.0f m -> %s: %d frames, %d labelled, %d recovery, %.0f s", eid, start, progress,
                             termination, meta["frames"], meta["label_valid_frames"], rec, ep.wall)
                start = progress + SKIP_M
                if termination in ("arrived", "max_frames") or start > ep.route.length - MIN_DRIVE_M:
                    break
    finally:
        (root / "run.json").write_text(json.dumps({**extra, "episodes": summary}, indent=2, default=str),
                                       encoding="utf-8")
        if bng.process is None:
            bng.disconnect()
        else:
            bng.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
