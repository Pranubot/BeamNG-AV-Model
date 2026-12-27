"""Collect stage-1 training episodes: BeamNG's AI drives planned routes, clean (no perturbation).

    python -m tools.collect --routes train_01                      # one route
    python -m tools.collect --routes train val test --max-frames 600 --run-name pilot
    python -m tools.collect --routes all

--routes takes route ids (routes/stage1/<id>.json) or split names. Each route is
one episode in a fresh scenario: spawn on the route start in the right lane, the
AI follows the lane-offset path (avmap.sim), and every frame is rendered on
request at the paused simulation state (synchronized).

Output: data/stage1/<run>/episodes/<episode_id>/
    shards/<episode_id>-NNNN.tar   WebDataset samples <episode_id>/<frame>.{png,depth.png,json}
    telemetry.parquet              one row per frame (pose, controls, command, validity, ...)
    meta.json                      run metadata: versions, rig, measured extrinsics, encodings,
                                   AI settings, command rules, keep codes, termination
Filter label_valid (or keep == 0) at load time; nothing is deleted at collection.
An episode ends on arrival, --max-frames, a stall, leaving the route, or Ctrl+C.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
import zlib
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from beamngpy import BeamNGpy, Scenario, Vehicle
from beamngpy.sensors import Camera, Damage, Electrics, Timer

from beamng_harness.config import load_config
from beamng_harness.rig import SensorRig

from avmap import config as cfg
from avmap.episode import (DEPTH_UNITS_PER_M, KEEP_CODES, KEEP_PRIORITY, ExclusionState, ShardSink,
                           depth_png_bytes, derive_motion, primary_keep, rgb_png_bytes, sample_json, signed_offset)
from avmap.perturb import (JUNCTION_BEFORE_M, LUA_INSTALL, Decision, PerturbationScheduler, lua_clear, lua_set,
                           relabel_failed_recoveries, stretch_is_clear)
from avmap.route import PlannedRoute, RouteTracker
from avmap.routeplan import CommandSchedule, Maneuver
from avmap.sim import ELECTRICS_KEYS, capture_adhoc, measure_sensor_offsets, start_path_driver, summarize_offsets

log = logging.getLogger("collect")

ROUTE_DIR = "stage1"
ARRIVAL_M = 15.0  # episode is complete within this distance of the route end
SCHEMA_VERSION = 1
MIN_DRIVE_M = 100.0  # --start-m must leave at least this much route to drive


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--routes", nargs="+", required=True, help="route ids, split names (train/val/test) or 'all'")
    p.add_argument("--config", default=str(cfg.REPO_ROOT / "configs" / "training_rig.yaml"))
    p.add_argument("--run-name", default=None, help="default: <timestamp>")
    p.add_argument("--repeats", type=int, default=1, help="episodes per route")
    p.add_argument("--speed-kph", type=float, default=None, help="default: the route's speed_kph")
    p.add_argument("--aggression", type=float, default=0.3)
    p.add_argument("--lane-fraction", type=float, default=0.25)
    p.add_argument("--edge-room", type=float, default=None, metavar="M",
                   help="with a larger --lane-fraction: move over only where this much room to the edge is left")
    p.add_argument("--settle", type=float, default=3.0, help="sim seconds to settle before the AI starts")
    p.add_argument("--start-m", type=float, default=0.0,
                   help="spawn this far along the route (train_09: its first point is in a dip the planned "
                        "line sits 1.5 m above, and the AI never pulls away from there)")
    p.add_argument("--max-frames", type=int, default=None, help="cap per episode (pilot runs)")
    p.add_argument("--stall-seconds", type=float, default=20.0, help="abort if stopped this long")
    p.add_argument("--off-route", type=float, default=12.0, help="abort if this far from the route...")
    p.add_argument("--off-route-seconds", type=float, default=3.0, help="...for this long")
    p.add_argument("--extrinsics-every", type=int, default=100)
    p.add_argument("--writers", type=int, default=6)
    p.add_argument("--route-set", default=ROUTE_DIR, help="routes/<set> (stage1 = validated set, stage1_cov = coverage)")
    p.add_argument("--perturb", action="store_true",
                   help="add disengage-perturb-recover events (steering override while the AI stays engaged)")
    p.add_argument("--perturb-every-m", type=float, default=80.0, help="mean spacing between perturbations")
    p.add_argument("--perturb-steer", type=float, nargs=2, default=(0.03, 0.10), metavar=("MIN", "MAX"),
                   help="override magnitude range (normalized steering, random sign)")
    p.add_argument("--perturb-duration", type=float, nargs=2, default=(0.3, 0.6), metavar=("MIN", "MAX"),
                   help="override duration range (s)")
    p.add_argument("--perturb-before-junction", type=float, default=JUNCTION_BEFORE_M, metavar="M",
                   help="start no override closer than this before a junction (smaller = recoveries into turns)")
    p.add_argument("--daylight-spread", type=float, default=0.0,
                   help="random fixed sun position per episode, up to this fraction of a day from midday "
                        "(0 = the level's own light; 0.25 = 6 h; reproducible per episode id)")
    p.add_argument("--perturb-seed", type=int, default=0, help="combined with the episode id for each schedule")
    p.add_argument("--perturb-max-lane-err", type=float, default=1.2,
                   help="centre side: end an override early once the car is this far (m) from its lane target")
    p.add_argument("--perturb-min-edge-gap", type=float, default=1.8,
                   help="kerb side: end an override once the car's centre is this close (m) to the road edge")
    p.add_argument("--perturb-centre-only-gap", type=float, default=None, metavar="M",
                   help="with less kerb room than an override needs, but at least this much (m), still start one, "
                        "toward the centre (default: skip it)")
    p.add_argument("--data-root", type=Path, default=None,
                   help="write the run here instead of data/stage1, e.g. on a bigger drive")
    p.add_argument("--abort-damage", type=float, default=1000.0,
                   help="end the episode when damage rises by this much in one frame (a collision)")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args()


def resolve_routes(names: list[str], route_set: str = ROUTE_DIR) -> list[str]:
    manifest = json.loads((cfg.ROUTES_DIR / route_set / "manifest.json").read_text(encoding="utf-8"))
    ids = [r["route_id"] for r in manifest["routes"]]
    # a route with a "skip" reason runs only when asked for by its own id
    active = [r for r in manifest["routes"] if not r.get("skip")]
    out: list[str] = []
    for n in names:
        if n == "all":
            out += [r["route_id"] for r in active]
        elif n in ("train", "val", "test"):
            out += [r["route_id"] for r in active if r["split"] == n]
        elif n in ids:
            out.append(n)
        else:
            raise SystemExit(f"unknown route or split {n!r}; known: {ids}")
    return list(dict.fromkeys(out))


def daylight_time(episode_id: str, spread: float) -> float:
    # BeamNG time of day (0 = midday, 0.5 = midnight), uniform within +-spread of midday.
    rng = np.random.default_rng([7, int(zlib.crc32(episode_id.encode()))])
    return round(float(rng.uniform(-spread, spread)) % 1.0, 4)


def vec(v) -> list[float]:
    return [float(x) for x in v]


class Episode:
    """One route driven once: scenario, sensors, the frame loop and its outputs."""

    def __init__(self, bng: BeamNGpy, hcfg, args, route_id: str, episode_id: str, out: Path):
        self.bng, self.hcfg, self.args = bng, hcfg, args
        self.route_set = getattr(args, "route_set", ROUTE_DIR)
        self.route = PlannedRoute.load(f"{self.route_set}/{route_id}")
        self.route.edge_room = getattr(args, "edge_room", None)
        self.level = self.route.level or hcfg.scenario.level  # extra areas lie on other maps
        self.route_id, self.episode_id, self.out = route_id, episode_id, out
        self.maneuvers = [Maneuver(**m) for m in self.route.raw["maneuvers"]]
        self.speed_kph = args.speed_kph or self.route.raw.get("speed_kph", 30.0)
        self.start_m = float(getattr(args, "start_m", 0.0) or 0.0)
        self.start_index = int(round(self.start_m / self.route.spacing))
        if not 0 <= self.start_m <= self.route.length - MIN_DRIVE_M:
            raise SystemExit(f"--start-m {self.start_m} must be in [0, {self.route.length - MIN_DRIVE_M:.0f}] "
                             f"for {route_id} ({self.route.length:.0f} m)")
        self.cam_cfg = hcfg.rig.cameras[0]
        self.spf = hcfg.steps_per_frame
        self.dt = 1.0 / hcfg.capture.hz
        self.rows: list[dict] = []
        self.offsets: list[dict] = []
        self.time_of_day: float | None = None  # None: the level's own light
        self.scheduler: PerturbationScheduler | None = None
        if getattr(args, "perturb", False):
            seed = [int(args.perturb_seed), int(zlib.crc32(episode_id.encode()))]  # reproducible per episode
            self.scheduler = PerturbationScheduler(
                np.random.default_rng(seed), every_m=args.perturb_every_m, steer_range=tuple(args.perturb_steer),
                duration_range=tuple(args.perturb_duration), hz=hcfg.capture.hz,
                max_lane_err_m=args.perturb_max_lane_err, min_edge_gap_m=args.perturb_min_edge_gap,
                centre_only_gap_m=args.perturb_centre_only_gap)
            self.perturb_seed = seed

    def setup(self) -> None:
        hc, r = self.hcfg, self.route
        scenario = Scenario(self.level, f"{hc.scenario.name}_{self.route_id}")
        self.ego = Vehicle("ego", model=hc.scenario.vehicle_model, license=cfg.PLATE or "PRANU")
        for name, sensor in (("timer", Timer()), ("electrics", Electrics()), ("damage", Damage())):
            self.ego.sensors.attach(name, sensor)
        self.lane_offset = float(r.lane_offsets(self.args.lane_fraction)[self.start_index])
        self.spawn = r.spawn_pose(self.start_index, self.lane_offset)
        scenario.add_vehicle(self.ego, pos=self.spawn[0], rot_quat=self.spawn[1])
        scenario.make(self.bng)
        self.bng.settings.set_deterministic(hc.capture.steps_per_second)
        self.bng.scenario.load(scenario)
        self.bng.scenario.start()
        self.bng.control.pause()
        spread = float(getattr(self.args, "daylight_spread", 0.0) or 0.0)
        if spread > 0:
            self.time_of_day = daylight_time(self.episode_id, spread)
            self.bng.env.set_tod(tod=self.time_of_day, play=False)
        c = self.cam_cfg
        self.cam = Camera(
            c.name, self.bng, self.ego, requested_update_time=-1.0,
            pos=tuple(c.pos), dir=tuple(c.dir), up=tuple(c.up), resolution=tuple(c.resolution),
            field_of_view_y=c.fov_y_deg, near_far_planes=tuple(c.near_far_planes),
            is_using_shared_memory=False, is_render_colours=True, is_render_depth=c.render_depth,
            is_render_annotations=False, is_render_instance=False, integer_depth=False,
        )
        self.bng.control.step(int(round(self.args.settle * hc.capture.steps_per_second)), wait=True)
        self.step = int(round(self.args.settle * hc.capture.steps_per_second))
        self.engage()

    def engage(self) -> None:
        # Hand the car to its driver (tools.dagger_collect puts a policy here instead).
        hc, r = self.hcfg, self.route
        self.ai = start_path_driver(self.bng, self.ego, r, self.start_index, r.length - self.start_m,
                                    hc.capture.steps_per_second,
                                    self.speed_kph, self.args.aggression, self.args.lane_fraction)
        # start_path_driver steps the sim (map wait + engagement); count those steps from the timer
        self.ego.sensors.poll("timer")
        self.step = int(round(float(self.ego.sensors["timer"]["time"]) * hc.capture.steps_per_second))
        if self.scheduler is not None:
            self.ego.queue_lua_command(LUA_INSTALL)  # steering-override hook (avmap.perturb)

    def run(self) -> str:
        a, r, c = self.args, self.route, self.cam_cfg
        w, h = c.resolution
        far = float(c.near_far_planes[1])
        sink = ShardSink(self.out / "shards", self.episode_id, workers=a.writers)
        tracker = RouteTracker(r, self.start_index)
        tracker.travelled = self.start_index * r.spacing  # progress stays route-relative (maneuvers, arrival)
        lane_offsets = r.lane_offsets(a.lane_fraction)
        excl = ExclusionState()
        schedule = CommandSchedule(self.maneuvers)
        stalled_since = off_since = None
        termination, frame, t_wall0 = "unknown", 0, time.monotonic()
        last_damage = 0.0
        # Rows are also appended here as they are made, so a hard stop (closed window,
        # killed process, crashed simulator) still leaves the telemetry on disk.
        jsonl = (self.out / "telemetry.jsonl").open("w", encoding="utf-8")
        try:
            while True:
                self.bng.control.step(self.spf, wait=True)
                self.step += self.spf
                self.ego.sensors.poll()
                st, el = self.ego.sensors["state"], self.ego.sensors["electrics"]
                damage = float(self.ego.sensors["damage"].get("damage", 0.0) or 0.0)
                sim_time = self.step / self.hcfg.capture.steps_per_second
                tracker.update(st["pos"])
                captured = capture_adhoc({c.name: self.cam}, {c.name: (w, h)}, {c.name: c.render_depth})[c.name]
                missing = [k for k in ("colour", "depth") if captured.get(k) is None]
                heading = r.heading(tracker.index, 4.0)
                lateral = signed_offset(st["pos"], r.points[tracker.index], heading)
                lane_target = float(lane_offsets[tracker.index])
                speed = float(np.linalg.norm(st["vel"]))
                command, to_junction, cmd_progress = schedule.update(tracker.travelled)
                decision = Decision("clean", None, None)
                if self.scheduler is not None:
                    edge_gap = r.points[tracker.index, 3] / 2 - lateral  # car centre to the kerb-side road edge
                    decision = self.scheduler.update(frame, sim_time, cmd_progress, speed, lateral - lane_target,
                                                     stretch_is_clear(self.maneuvers, cmd_progress, self.start_m,
                                                                      a.perturb_before_junction),
                                                     edge_gap)
                reasons = excl.update(speed, lateral, r.points[tracker.index, 3] / 2, lane_target, damage,
                                      bool(missing), sim_time, perturbed=decision.phase != "clean")
                reasons += {"perturbation": ["perturbation"], "handover": ["settling"]}.get(decision.phase, [])
                yaw = math.atan2(st["dir"][1], st["dir"][0])
                self.rows.append(self.row(frame, sim_time, time.monotonic() - t_wall0, st, el, damage, speed,
                                          tracker, lateral, lane_target, heading, yaw, command, to_junction,
                                          reasons, missing, cmd_progress, decision))
                jsonl.write(json.dumps(self.rows[-1], default=str) + "\n")
                jsonl.flush()
                if decision.send is not None:  # applied before the next physics step
                    self.ego.queue_lua_command(lua_clear() if decision.send == "clear" else lua_set(decision.send))
                key = f"{self.episode_id}/{frame:06d}"
                # Labels live in telemetry.parquet only: recovery outcomes can relabel frames after the fact.
                meta = sample_json(episode_id=self.episode_id, frame=frame, sim_time=round(sim_time, 4),
                                   command=command)
                if not missing:
                    sink.submit(key, lambda col=captured["colour"], dep=captured["depth"], m=meta: {
                        "png": rgb_png_bytes(col, w, h), "depth.png": depth_png_bytes(
                            np.frombuffer(dep, np.float32).reshape(h, w), far), "json": m})
                if a.extrinsics_every and frame % a.extrinsics_every == 0:
                    self.offsets.append(measure_sensor_offsets({c.name: self.cam}, st))
                frame += 1
                if frame % 100 == 0:
                    wall = time.monotonic() - t_wall0
                    log.info("  %s frame %5d  %5.0f/%.0f m  %4.1f km/h  %-11s  %.2fx realtime",
                             self.route_id, frame, tracker.travelled, r.length, speed * 3.6, command,
                             frame * self.dt / wall)
                if tracker.travelled >= r.length - ARRIVAL_M:
                    termination = "arrived"
                    break
                if damage - last_damage >= a.abort_damage:
                    termination = "collision"  # waiting for the stall rule would mean 20 s against the obstacle
                    break
                last_damage = damage
                if a.max_frames and frame >= a.max_frames:
                    termination = "max_frames"
                    break
                if speed < 0.3 and frame * self.dt > 10:
                    stalled_since = stalled_since if stalled_since is not None else sim_time
                    if sim_time - stalled_since > a.stall_seconds:
                        termination = "stalled"
                        break
                else:
                    stalled_since = None
                if abs(lateral) > a.off_route:
                    off_since = off_since if off_since is not None else sim_time
                    if sim_time - off_since > a.off_route_seconds:
                        termination = "off_route"
                        break
                else:
                    off_since = None
        except KeyboardInterrupt:
            termination = "user_interrupt"
        finally:
            jsonl.close()
            self.shards = sink.close()
            self.wall = time.monotonic() - t_wall0
            if self.scheduler is not None:
                self.scheduler.finish()
                self.ego.queue_lua_command(lua_clear())
            self.cam.remove()
        return termination

    def row(self, frame, sim_time, wall, st, el, damage, speed, tracker, lateral, lane_target, heading, yaw,
            command, to_junction, reasons, missing, cmd_progress, decision: Decision | None = None) -> dict:
        decision = decision or Decision("clean", None, None)
        pert = self.scheduler.perturbations[decision.pid] if decision.pid is not None else None
        pos, d, up, vel, q = vec(st["pos"]), vec(st["dir"]), vec(st["up"]), vec(st["vel"]), vec(st["rotation"])
        herr = (yaw - heading + math.pi) % (2 * math.pi) - math.pi
        out = {
            "episode_id": self.episode_id, "route_id": self.route_id, "split": self.route.raw["split"],
            "frame": frame, "sim_step": self.step, "sim_time": sim_time, "wall_time": round(wall, 4),
            "timer_time": float(self.ego.sensors["timer"]["time"]),
            **{f"pos_{k}": v for k, v in zip("xyz", pos)}, **{f"dir_{k}": v for k, v in zip("xyz", d)},
            **{f"up_{k}": v for k, v in zip("xyz", up)}, **{f"vel_{k}": v for k, v in zip("xyz", vel)},
            **{f"quat_{k}": v for k, v in zip("xyzw", q)},
            "speed": speed, "damage": damage,
            **{k: (float(el[k]) if isinstance(el.get(k), (int, float)) else el.get(k)) for k in ELECTRICS_KEYS},
            "controller_source": "perturbation" if decision.phase == "perturbation" else "ai",
            "phase": decision.phase, "perturbation_id": decision.pid,
            "perturb_steer_cmd": pert.steer if pert is not None and decision.phase == "perturbation" else None,
            # from the vehicle-Lua hook: AI's own request and the override actually applied (0 = none)
            "ai_steering_request": el.get("avmap_ai_steering"),
            "perturb_steering_applied": el.get("avmap_perturb_steering"),
            "route_index": tracker.index, "progress_m": round(tracker.travelled, 2),
            "lateral_m": round(lateral, 3), "lane_target_m": round(lane_target, 3),
            "heading_error_rad": round(herr, 4), "command": command,
            "command_progress_m": round(cmd_progress, 2),
            "dist_to_junction_m": None if to_junction is None else round(to_junction, 2),
            "requested_speed_mps": self.speed_kph / 3.6,
            "exclusion_reasons": reasons, "label_valid": not reasons, "keep": primary_keep(reasons),
            "missing": missing,
        }
        return out

    def write(self, termination: str, extra_meta: dict) -> dict:
        perts = self.scheduler.perturbations if self.scheduler is not None else []
        df = pd.DataFrame(relabel_failed_recoveries(self.rows, perts))
        if len(df) >= 3:
            yaw_rate, a_long, a_lat = derive_motion(df["sim_time"].to_numpy(),
                                                    df[["dir_x", "dir_y", "dir_z"]].to_numpy(),
                                                    df[["vel_x", "vel_y", "vel_z"]].to_numpy())
            df["yaw_rate"], df["accel_long"], df["accel_lat"] = yaw_rate, a_long, a_lat
        df.to_parquet(self.out / "telemetry.parquet", index=False)
        c = self.cam_cfg
        valid = int(df["label_valid"].sum()) if len(df) else 0
        meta = {
            "schema_version": SCHEMA_VERSION, "episode_id": self.episode_id, "route_id": self.route_id,
            "split": self.route.raw["split"], "route_manifest_version": self.route.raw.get("manifest_version"),
            "route_seed": self.route.raw.get("seed"), "route_length_m": self.route.length,
            "termination": termination, "frames": len(df), "label_valid_frames": valid,
            "wall_seconds": round(self.wall, 1),
            "shards": [{"file": p.name, "bytes": p.stat().st_size} for p in self.shards],
            # getattr: setup() may have failed before these existed; the episode is still recorded
            "spawn": {"pos": getattr(self, "spawn", (None, None))[0], "rot_quat": getattr(self, "spawn", (None, None))[1],
                      "lane_offset_m": round(getattr(self, "lane_offset", float("nan")), 3),
                      "start_m": self.start_m},
            "ai": {**getattr(self, "ai", {}), "speed_limit_kph": self.speed_kph, "aggression": self.args.aggression},
            "camera": {"name": c.name, "resolution": list(c.resolution), "fov_y_deg": c.fov_y_deg,
                       "near_far_planes": list(c.near_far_planes), "mount_configured": list(c.pos),
                       "intrinsics": SensorRig(self.hcfg, None).calibration()["cameras"][c.name]["intrinsics"],
                       "capture": "ad-hoc render at the paused sim state"},
            "extrinsics_measured": summarize_offsets(self.offsets),
            "depth": {"file": "<key>.depth.png", "format": "uint16 PNG", "units_per_m": DEPTH_UNITS_PER_M,
                      "invalid": 0, "kind": "planar z-depth (metres = value / units_per_m)",
                      "source": "simulator depth buffer, normalized by far plane, verified vs LiDAR"},
            "commands": {"values": ["follow_lane", "left", "right", "straight"],
                         "rule": "from the planned route at graph branch points; active approach_m before to "
                                 "exit_m after the junction", "maneuvers": self.route.raw["maneuvers"]},
            "keep_codes": KEEP_CODES, "keep_priority": list(KEEP_PRIORITY),
            "route_set": self.route_set, "time_of_day": self.time_of_day,
            "perturbation": None if self.scheduler is None else {
                "method": "steering override via a vehicle-Lua input.event hook while the AI stays engaged "
                          "(avmap.perturb); phases clean -> perturbation (keep 1) -> handover (settling, keep 2) "
                          "-> recovery (valid unless recovery_failed) -> clean",
                "seed": self.perturb_seed, "every_m": self.args.perturb_every_m,
                "centre_only_gap_m": self.args.perturb_centre_only_gap,
                "steer_range": list(self.args.perturb_steer), "duration_range_s": list(self.args.perturb_duration),
                "recover_tol_m": self.scheduler.recover_tol_m, "recover_hold_s": self.scheduler.recover_hold_s,
                "recover_timeout_s": self.scheduler.recover_timeout_s,
                "max_lane_err_m": self.scheduler.max_lane_err_m, "min_edge_gap_m": self.scheduler.min_edge_gap_m,
                "kerb_scale": self.scheduler.kerb_scale, "settle_tol_m": self.scheduler.settle_tol_m,
                "cut_short": sum(p.cut_short for p in perts),
                "events": [p.to_dict() for p in perts],
                "outcomes": {k: sum(p.outcome == k for p in perts) for k in ("recovered", "timeout", "episode_end")},
            },
            "conventions": {
                "world": "BeamNG right-handed, Z up, metres", "quaternion": "x, y, z, w (BeamNG state.rotation); BeamNG convention: forward = "
                              "q^-1 * (0,-1,0), i.e. q is the inverse of the usual body-to-world rotation "
                              "(use the conjugate with scipy/numpy-quaternion); dir_* / up_* are given directly",
                "sim_time": "sim_step / steps_per_second (exact); timer_time is the raw Timer reading",
                "lateral_m": "signed offset from the route centreline, positive right of travel",
                "accel": "vehicle frame from central differences; lateral positive left, gravity not removed",
                "controls": "electrics: *_input = AI request, plain = applied; steering normalized -1..1",
                "label_timing": "row t pairs the image at t with the controls the AI applied at t",
            },
            "sim": {"steps_per_second": self.hcfg.capture.steps_per_second, "hz": self.hcfg.capture.hz,
                    "vehicle": self.hcfg.scenario.vehicle_model, "level": self.level},
            **extra_meta,
        }
        (self.out / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        return meta


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    hcfg = load_config(args.config)
    if len(hcfg.rig.cameras) != 1:
        raise SystemExit("the stage-1 collector expects exactly one camera in the rig")
    routes = resolve_routes(args.routes, args.route_set)
    run = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    root = (args.data_root or cfg.REPO_ROOT / hcfg.capture.output_dir) / run
    if root.exists():
        raise SystemExit(f"{root} already exists")
    (root / "episodes").mkdir(parents=True)
    extra = {"run": run, "created": datetime.now().isoformat(), "config": asdict(hcfg),
             "beamngpy": __import__("beamngpy").__version__, "beamng_home": hcfg.beamng.home or cfg.BNG_HOME}

    b = hcfg.beamng
    bng = BeamNGpy(b.host, b.port, home=b.home or cfg.BNG_HOME, user=b.user)
    bng.open(launch=b.launch)
    summary = []
    try:
        for route_id in routes:
            for rep in range(args.repeats):
                episode_id = f"{run}_{route_id}_r{rep}"
                out = root / "episodes" / episode_id
                out.mkdir(parents=True)
                log.info("episode %s", episode_id)
                ep = Episode(bng, hcfg, args, route_id, episode_id, out)
                try:
                    ep.setup()
                    termination = ep.run()
                except KeyboardInterrupt:
                    raise
                except Exception as exc:  # record the failure, keep going with the next route
                    log.exception("episode %s failed", episode_id)
                    termination = f"error: {exc}"
                    ep.shards, ep.wall = getattr(ep, "shards", []), getattr(ep, "wall", 0.0)
                meta = ep.write(termination, extra)
                summary.append({k: meta[k] for k in ("episode_id", "route_id", "split", "termination", "frames",
                                                    "label_valid_frames", "wall_seconds")})
                log.info("  -> %s: %d frames (%d valid), %.0f s wall", termination, meta["frames"],
                         meta["label_valid_frames"], meta["wall_seconds"])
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
