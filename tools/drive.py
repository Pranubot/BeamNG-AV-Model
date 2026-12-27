"""Closed-loop test: a trained policy drives planned routes in BeamNG (no AI driver).

    python -m tools.drive --model depth05 --routes test --run-name depth05_test
    python -m tools.drive --model v3 --routes test_01 --save-frames 5     # also keep every 5th frame

Each route: spawn in the right lane at the route start, settle, then every
frame (10 Hz, paused rendering like tools.collect) the policy gets the centre
camera, the car's speed and the route's navigation command, and its steering
and throttle/brake go straight to the car. A drive ends on arrival, leaving
the road or the route, a collision, a stall or the time limit
(avmap closed-loop rules: avtrain.closedloop.DriveMonitor).

Output: outputs/drive/<run>/<route_id>.jsonl (per frame), summary.json, and
optionally frames/<route_id>/<frame>.jpg.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from beamngpy import BeamNGpy, Scenario, Vehicle
from beamngpy.sensors import Camera, Damage, Electrics, Timer
from PIL import Image

from beamng_harness.config import load_config

from avmap import config as cfg
from avmap.driveview import DriveView
from avmap.episode import signed_offset
from avmap.level import LevelArchive
from avmap.livemap import LiveMap, clear_route_in_sim, draw_route_in_sim
from avmap.route import PlannedRoute, RouteTracker
from avmap.routeplan import CommandSchedule, Maneuver, with_windows
from avmap.sim import capture_adhoc, measure_sensor_offsets
from avtrain.closedloop import AfterFailure, DriveMonitor, SpeedController, controls_from_output
from avtrain.policy import LOOKAHEAD_M, Policy, TeamPolicy
from avtrain.routeshape import RouteShape
from tools.collect import resolve_routes

log = logging.getLogger("drive")
RUN_ROOT = cfg.OUTPUT_DIR / "drive"
TRAIN_ROOT = cfg.OUTPUT_DIR / "train"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="training run name (outputs/train/<run>/best.pt) or a .pt path")
    p.add_argument("--with-models", nargs="+", default=[], metavar="MODEL",
                   help="more path models that drive together with --model: the car follows the average plan")
    p.add_argument("--routes", nargs="+", required=True, help="route ids, split names or 'all'")
    p.add_argument("--route-set", default="stage1_cov")
    p.add_argument("--run-name", default=None, help="default: <model>_<timestamp>")
    p.add_argument("--config", default=str(cfg.REPO_ROOT / "configs" / "training_rig.yaml"))
    p.add_argument("--lane-fraction", type=float, default=0.25, help="lane target used for the error metrics")
    p.add_argument("--settle", type=float, default=3.0)
    p.add_argument("--start-m", nargs="*", default=["train_09=50"], metavar="ROUTE=M",
                   help="spawn further along these routes (train_09 starts in a dip the car cannot leave)")
    p.add_argument("--save-frames", type=int, default=0, help="keep every Nth camera frame as JPEG (0 = none)")
    p.add_argument("--speed-control", action="store_true",
                   help="steering-only test: a PI controller holds the AI's typical speed per command; the "
                        "policy's accel output is logged but not used")
    p.add_argument("--no-launch-assist", action="store_true",
                   help="no minimum throttle from rest (avtrain.closedloop.controls_from_output)")
    p.add_argument("--no-map", action="store_true", help="no live minimap window")
    p.add_argument("--view", action="store_true",
                   help="window with the camera view, the planned path and nearby solid surfaces (path models)")
    p.add_argument("--route-line", action="store_true",
                   help="also draw the route on the road in the sim (demo only: the policy's camera sees it)")
    p.add_argument("--rules", choices=("lane", "ai"), default="lane",
                   help="lane: at most 4 m from the lane line; ai: judged against the game AI's own line "
                        "(tools.add_ai_line), a cut corner is measured but does not end the drive")
    p.add_argument("--lookahead", type=float, default=LOOKAHEAD_M, metavar="M",
                   help="path models: steer toward the point this far along the planned path (up to 20 m)")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def checkpoint_path(model: str) -> Path:
    p = Path(model)
    return p if p.suffix == ".pt" else TRAIN_ROOT / model / "best.pt"


class PolicyDrive:
    """One route driven by the policy in a fresh scenario."""

    def __init__(self, bng: BeamNGpy, hcfg, args, policy: Policy, route_id: str, start_m: float, out: Path,
                 tiles=None):
        self.bng, self.hcfg, self.args, self.policy, self.tiles = bng, hcfg, args, policy, tiles
        self.route = PlannedRoute.load(f"{args.route_set}/{route_id}")
        self.route_id, self.out = route_id, out
        self.start_m = start_m
        self.start_index = int(round(start_m / self.route.spacing))
        # the command windows the policy was trained with (avtrain.policy.Policy.command_windows)
        self.maneuvers = with_windows([Maneuver(**m) for m in self.route.raw["maneuvers"]], *policy.command_windows,
                                      self.route.length)
        self.cam_cfg = hcfg.rig.cameras[0]

    def setup(self) -> None:
        hc, r, c = self.hcfg, self.route, self.cam_cfg
        scenario = Scenario(hc.scenario.level, f"{hc.scenario.name}_drive_{self.route_id}")
        self.ego = Vehicle("ego", model=hc.scenario.vehicle_model, license=cfg.PLATE or "POLICY")
        for name, sensor in (("timer", Timer()), ("electrics", Electrics()), ("damage", Damage())):
            self.ego.sensors.attach(name, sensor)
        lane_offset = self.args.lane_fraction * r.points[self.start_index, 3]
        pos, rot = r.spawn_pose(self.start_index, lane_offset)
        scenario.add_vehicle(self.ego, pos=pos, rot_quat=rot)
        scenario.make(self.bng)
        self.bng.settings.set_deterministic(hc.capture.steps_per_second)
        self.bng.scenario.load(scenario)
        self.bng.scenario.start()
        self.bng.control.pause()
        self.cam = Camera(
            c.name, self.bng, self.ego, requested_update_time=-1.0,
            pos=tuple(c.pos), dir=tuple(c.dir), up=tuple(c.up), resolution=tuple(c.resolution),
            field_of_view_y=c.fov_y_deg, near_far_planes=tuple(c.near_far_planes),
            is_using_shared_memory=False, is_render_colours=True, is_render_depth=False,
            is_render_annotations=False, is_render_instance=False, integer_depth=False,
        )
        self.ego.set_shift_mode("arcade")  # throttle/brake only; the policy has no gear output
        self.route_lines = draw_route_in_sim(self.bng, r) if self.args.route_line else []
        self.bng.control.step(int(round(self.args.settle * hc.capture.steps_per_second)), wait=True)

    def camera_on_road(self) -> tuple[float, float]:
        # (metres ahead of the vehicle position, metres above the road) of the camera, measured in the sim
        self.ego.sensors.poll()
        st = self.ego.sensors["state"]
        off = measure_sensor_offsets({"cam": self.cam}, st)["cam"]  # +X left, -Y forward, +Z up
        road_z = float(self.route.points[self.start_index, 2])
        return -off[1], off[2] + float(st["pos"][2]) - road_z

    def run(self) -> tuple[str, dict]:
        r, c, hc = self.route, self.cam_cfg, self.hcfg
        w, h = c.resolution
        spf, dt = hc.steps_per_frame, 1.0 / hc.capture.hz
        speed_mps = self.route.raw.get("speed_kph", 30.0) / 3.6
        tracker = RouteTracker(r, self.start_index)
        tracker.travelled = self.start_index * r.spacing
        schedule = CommandSchedule(self.maneuvers)
        shape = RouteShape(r.points, r.spacing)
        monitor = DriveMonitor(r.length, self.start_m, speed_mps, rules=self.args.rules)
        ai_line = r.raw.get("ai_lateral_m")
        if self.args.rules == "ai" and ai_line is None:
            raise SystemExit(f"{self.route_id} has no AI line; add it with tools.add_ai_line")
        speed_ctl = SpeedController(speed_mps) if self.args.speed_control else None
        frames_dir = self.out / "frames" / self.route_id
        self.policy.reset()
        path_model = self.policy.head == "path"
        termination, frame, t_wall0, launch_frames = None, 0, time.monotonic(), 0
        after, verdict, driven = None, None, 0
        live = None if self.tiles is None else LiveMap(r, self.tiles, f"{self.route_id} ({r.raw['split']})",
                                                       self.maneuvers)
        view = DriveView(self.route_id, c.fov_y_deg, *self.camera_on_road()) if self.args.view else None
        with (self.out / f"{self.route_id}.jsonl").open("w", encoding="utf-8") as fh:
            try:
                while termination is None:
                    self.ego.sensors.poll()
                    st = self.ego.sensors["state"]
                    damage = float(self.ego.sensors["damage"].get("damage", 0.0) or 0.0)
                    speed = float(np.linalg.norm(st["vel"]))
                    tracker.update(st["pos"])
                    command, to_junction, progress = schedule.update(tracker.travelled)
                    heading = r.heading(tracker.index, 4.0)
                    lateral = signed_offset(st["pos"], r.points[tracker.index], heading)
                    lane_target = self.args.lane_fraction * r.points[tracker.index, 3]
                    raw = capture_adhoc({c.name: self.cam}, {c.name: (w, h)}, {c.name: False})[c.name]["colour"]
                    if raw is None:
                        raise RuntimeError("camera returned no colour frame")
                    arr = np.frombuffer(raw, np.uint8)
                    rgb = arr.reshape(h, w, -1)[:, :, :3]
                    decision = self.policy.act(rgb, speed, command, dt, to_junction, shape.at(progress),
                                               shape.turned(progress, np.arctan2(st["dir"][1], st["dir"][0])))
                    steer, accel = decision["steer"], decision["accel"]
                    applied = speed_ctl.accel(command, speed, dt) if speed_ctl else accel
                    assist = not (self.args.no_launch_assist or speed_ctl or path_model)
                    ctl = controls_from_output(steer, applied, speed, launch_assist=assist)
                    launch = bool(ctl.pop("launch", False))
                    launch_frames += launch
                    self.ego.control(**ctl)
                    t = frame * dt
                    if after is not None:  # already failed: only watch for a crash, record nothing
                        if after.update(t, damage):
                            termination = verdict
                        self.bng.control.step(spf, wait=True)
                        frame += 1
                        continue
                    verdict = monitor.update(t, progress, lateral, lane_target, float(r.right_edge[tracker.index]),
                                             damage, speed, ai_line[tracker.index] if ai_line else None)
                    driven = frame + 1
                    if verdict in AfterFailure.WATCHED:
                        after = AfterFailure(damage, t)
                    else:
                        termination = verdict
                    fh.write(json.dumps({"frame": frame, "t": round(t, 2), "pos": [round(v, 3) for v in st["pos"]],
                                         "speed": round(speed, 3), "progress_m": round(progress, 2),
                                         "lateral_m": round(lateral, 3), "lane_target_m": round(lane_target, 3),
                                         "command": command, "steer": round(steer, 4), "accel": round(accel, 4),
                                         "accel_applied": round(applied, 4),
                                         **{k: round(v, 4) for k, v in ctl.items()}, "launch": launch,
                                         "damage": round(damage, 2),
                                         **{k: v for k, v in decision.items() if k not in ("steer", "accel")}})
                               + "\n")
                    if self.args.save_frames and frame % self.args.save_frames == 0:
                        frames_dir.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(np.ascontiguousarray(rgb)).save(frames_dir / f"{frame:06d}.jpg", quality=85)
                    if live is not None:
                        live.update(st["pos"], st["dir"], command=command, speed=speed, progress=progress,
                                    extra=f"steer {steer:+.2f}  lane err {abs(lateral - lane_target):.2f} m")
                    if view is not None:
                        view.update(rgb, command=command, speed=speed, steer=steer, to_junction=to_junction,
                                    target_speed=decision.get("target_speed"), **self.policy.last)
                    if frame % 100 == 0:
                        log.info("  %s frame %5d  %5.0f/%.0f m  %4.1f km/h  %-11s lane err %.2f m",
                                 self.route_id, frame, progress, r.length, speed * 3.6, command,
                                 abs(lateral - lane_target))
                    self.bng.control.step(spf, wait=True)
                    frame += 1
            except KeyboardInterrupt:
                termination = "user_interrupt"
            finally:
                self.cam.remove()
                clear_route_in_sim(self.bng, self.route_lines)
                if live is not None:
                    live.close()
                if view is not None:
                    view.close()
        summary = {"route_id": self.route_id, "split": r.raw["split"], "termination": termination,
                   "frames": driven, "crashed_after": bool(after and after.crashed),
                   "wall_seconds": round(time.monotonic() - t_wall0, 1),
                   "start_m": self.start_m, "launch_assist_frames": launch_frames,
                   "speed_control": bool(speed_ctl), "lookahead_m": self.policy.lookahead_m, **monitor.summary()}
        return termination, summary


def aggregate(results: list[dict]) -> dict:
    if not results:
        return {}
    dist = sum(r.get("distance_m", 0) for r in results)
    deps = sum(r.get("lane_departures", 0) for r in results)
    return {"routes": len(results), "arrived": sum(r["termination"] == "arrived" for r in results),
            "mean_completion": round(float(np.mean([r.get("completion", 0) for r in results])), 4),
            "distance_km": round(dist / 1000, 2),
            "km_per_failure": round(dist / 1000 / max(sum(r["termination"] != "arrived" for r in results), 1), 2),
            "crashes": sum(r["termination"] == "collision" or bool(r.get("crashed_after")) for r in results),
            "lane_departures_per_km": round(deps / max(dist / 1000, 1e-3), 2),
            "terminations": {t: sum(r["termination"] == t for r in results) for t in {r["termination"] for r in results}}}


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    hcfg = load_config(args.config)
    ckpt = checkpoint_path(args.model)
    team = [checkpoint_path(m) for m in args.with_models]
    for c in (ckpt, *team):
        if not c.exists():
            raise SystemExit(f"no checkpoint {c}")
    starts = {k: float(v) for k, v in (s.split("=") for s in args.start_m)}
    routes = resolve_routes(args.routes, args.route_set)
    run = args.run_name or f"{Path(args.model).stem if ckpt == Path(args.model) else args.model}_" \
                           f"{datetime.now():%Y%m%d_%H%M%S}"
    out = RUN_ROOT / run
    if (out / "summary.json").exists():
        raise SystemExit(f"{out} already exists")
    out.mkdir(parents=True, exist_ok=True)
    policy = TeamPolicy([ckpt, *team], device=args.device, lookahead_m=args.lookahead) if team \
        else Policy(ckpt, device=args.device, lookahead_m=args.lookahead)
    tiles = None if args.no_map else LevelArchive(hcfg.scenario.level, hcfg.beamng.home or cfg.BNG_HOME).minimap()
    log.info("model %s (epoch %s), %d routes -> %s", ckpt, policy.epoch, len(routes), out)
    b = hcfg.beamng
    bng = BeamNGpy(b.host, b.port, home=b.home or cfg.BNG_HOME, user=b.user)
    bng.open(launch=b.launch)
    results: list[dict] = []
    try:
        for route_id in routes:
            log.info("route %s", route_id)
            drive = PolicyDrive(bng, hcfg, args, policy, route_id, starts.get(route_id, 0.0), out, tiles)
            try:
                drive.setup()
                termination, summary = drive.run()
            except KeyboardInterrupt:
                raise
            except Exception as exc:  # record and continue with the next route
                log.exception("route %s failed", route_id)
                termination, summary = f"error: {exc}", {"route_id": route_id, "termination": f"error: {exc}"}
            results.append(summary)
            log.info("  -> %s: %.0f%% of the route, %s lane departures", termination,
                     100 * summary.get("completion", 0), summary.get("lane_departures", "?"))
            if termination == "user_interrupt":
                break
    finally:
        report = {"model": str(ckpt), "with_models": [str(c) for c in team], "epoch": policy.epoch, "route_set": args.route_set,
                  "created": datetime.now().isoformat(), "aggregate": aggregate(results), "routes": results}
        (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        log.info("summary: %s", report["aggregate"])
        if bng.process is None:
            bng.disconnect()
        else:
            bng.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
