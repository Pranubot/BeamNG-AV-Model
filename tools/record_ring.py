"""Drive a planned ring with BeamNG's AI and record a synchronized mapping session.

The ego vehicle spawns on the route and BeamNG's AI drives one lap plus
--overlap meters (so SLAM sees the start again and can close the loop).
By default (--driver path) the AI follows the planned route shifted into the
right-hand lane as a driveUsingPath script: no navgraph snapping, no route
choices, its own speed planning under --speed-kph. --driver waypoints is the
older mode (checkpoints every --wp-spacing m, routed node-to-node by the AI);
it turned around at the first junction on the 0.40.6 full-lap attempt.
Physics is deterministic and paused; every frame advances exactly
steps_per_second / hz steps before all sensors are polled, so each frame's
images, LiDAR and pose share one simulation time.

Output follows the beamng-sensor-harness session layout (RecordedSession,
replay and export-colmap work on it), plus:

    depth/<cam>/<frame>.npz     raw float32 depth buffer ("depth" key), see
                                metadata["depth"] for its encoding
    route.json                  the planned route that was driven

    python -m tools.record_ring --route belasco_city_perimeter
    python -m tools.record_ring --route belasco_city_perimeter --cameras cam_stereo_left cam_stereo_right --no-lidar
    python -m tools.record_ring --route belasco_city_perimeter --max-frames 100     # quick pilot

The run stops itself when the lap is complete, and aborts (keeping what was
recorded) if the car stalls or leaves the route. Ctrl+C also stops cleanly.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
from beamngpy import BeamNGpy, Scenario, Vehicle
from beamngpy.sensors import Camera, Electrics, Lidar, Timer
from PIL import Image

from beamng_harness.config import load_config
from beamng_harness.rig import SensorRig

from avmap import config as cfg
from avmap.camera import to_vehicle_frame
from avmap.route import PlannedRoute, RouteTracker

log = logging.getLogger("record_ring")

ELECTRICS_KEYS = ("steering", "steering_input", "throttle", "throttle_input", "brake", "brake_input",
                  "wheelspeed", "gear", "rpm")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--route", default="belasco_city_perimeter", help="routes/<name>.json")
    p.add_argument("--config", default=str(cfg.REPO_ROOT / "configs" / "mapping_rig.yaml"))
    p.add_argument("--session-name", default=None, help="default: <route>_<timestamp>")
    p.add_argument("--speed-kph", type=float, default=30.0, help="AI speed limit")
    p.add_argument("--aggression", type=float, default=0.3)
    p.add_argument("--overlap", type=float, default=150.0, help="meters driven past the start to revisit it")
    p.add_argument("--driver", choices=("path", "waypoints"), default="path",
                   help="path: AI follows the planned lane line (driveUsingPath script); "
                        "waypoints: AI routes between checkpoints snapped to the navgraph")
    p.add_argument("--wp-spacing", type=float, default=20.0, help="meters between AI waypoints (--driver waypoints)")
    p.add_argument("--start-index", type=int, default=0, help="route point to spawn at")
    p.add_argument("--lane-fraction", type=float, default=0.25,
                   help="lane line offset right of center, as a fraction of road width")
    p.add_argument("--lane-offset", type=float, default=None,
                   help="spawn this far right of the centerline (default: lane-fraction * width)")
    p.add_argument("--settle", type=float, default=3.0, help="sim seconds to settle before the AI starts")
    p.add_argument("--cameras", nargs="+", default=None, help="subset of rig cameras to attach")
    p.add_argument("--no-lidar", action="store_true")
    p.add_argument("--max-frames", type=int, default=None, help="stop after N frames (pilot runs)")
    p.add_argument("--stall-seconds", type=float, default=20.0, help="abort if stopped this long")
    p.add_argument("--off-route", type=float, default=12.0, help="abort if this far from the route...")
    p.add_argument("--off-route-seconds", type=float, default=3.0, help="...for this long")
    p.add_argument("--writers", type=int, default=6, help="background threads writing files")
    p.add_argument("--camera-capture", choices=("adhoc", "stream"), default="adhoc",
                   help="adhoc: render all cameras on request at the same paused state (synchronized); "
                        "stream: poll scheduled renders (cameras ~35-65 ms apart at speed on 0.40.6)")
    p.add_argument("--extrinsics-every", type=int, default=50,
                   help="measure sensor world positions every N frames (and at frame 0)")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args()


class Writer:
    # Background file writes, bounded so a slow disk applies back-pressure.

    def __init__(self, workers: int, max_pending: int = 64):
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.pending: list[Future] = []
        self.max_pending = max_pending

    def submit(self, fn, *args) -> None:
        self.pending.append(self.pool.submit(fn, *args))
        if len(self.pending) > self.max_pending:
            done = [f for f in self.pending if f.done()]
            if not done:
                self.pending[0].result()
            for f in [f for f in self.pending if f.done()]:
                f.result()  # re-raise write errors
            self.pending = [f for f in self.pending if not f.done()]

    def close(self) -> None:
        for f in self.pending:
            f.result()
        self.pool.shutdown()


def snapshot_camera(cam) -> dict[str, bytes | None]:
    # With shared memory, poll_raw() returns memoryviews into buffers the
    # simulator re-renders on the next step. Copy them here, on the stepping
    # thread, so background writers cannot encode a later frame's pixels.
    # Streams the camera does not render come back as numbers, not buffers.
    raw = cam.poll_raw()
    return {k: bytes(v) if isinstance(v, (bytes, bytearray, memoryview)) else None
            for k, v in ((k, raw.get(k)) for k in ("colour", "depth", "annotation"))}


PATH_LEAD_M = 6.0  # first lane-line node this far ahead of the car, so none lies behind it
PATH_TAIL_M = 40.0  # line continues past the goal so the car is still moving when the run ends


def xyz(v) -> dict[str, float]:
    return {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}


def build_path_script(route: PlannedRoute, start_index: int, length_m: float, car_pos, car_dir, car_up,
                      lane_fraction: float = 0.25, stride: int = 2) -> list[dict]:
    # Script for ai.driveUsingPath: the car's current pose, then the lane line.
    # BeamNG teleports the car to node 1 (dir/up given), so using the measured
    # pose keeps that teleport small and on the real road surface; the planned
    # route's z (from DecalRoad nodes, like BeamNG's own navgraph) is used as is.
    lead = int(round(PATH_LEAD_M / route.spacing))
    line = route.lane_line(start_index + lead, length_m - PATH_LEAD_M, stride, lane_fraction)
    first = {**xyz(car_pos), "dir": xyz(car_dir), "up": xyz(car_up), "r": float(line[0, 3])}
    return [first] + [{**xyz(p[:3]), "r": float(p[3])} for p in line]


AI_MAP_WAIT_S = 1.0  # let the real navgraph requested by set_mode arrive before the script replaces it
AI_ENGAGE_TIMEOUT_S = 3.0


def ai_is_driving(electrics: dict, idle_steering: float, tol: float = 0.05) -> bool:
    # The AI is in control once it applies throttle/brake or moves the wheel.
    return (electrics.get("throttle_input", 0.0) > tol or electrics.get("brake_input", 0.0) > tol
            or abs(electrics.get("steering_input", 0.0) - idle_steering) > tol)


def start_path_driver(bng: BeamNGpy, ego: Vehicle, route: PlannedRoute, args: argparse.Namespace,
                      goal: float, steps_per_second: int) -> dict:
    # Free BeamNGWaypoints are snapped to the nearest navgraph node and routed
    # node-to-node (lua/ge/map.lua), which near junctions can pick a cross street
    # and make the AI turn around. A script path has no snapping and no route
    # choices; the AI keeps its own speed planning under the route speed limit.
    #
    # Two ai.lua quirks (0.40.6) shape the sequence:
    # * the script branch of driveUsingPath sets mode 'manual' without setMode(),
    #   so a disabled AI never gets its update function and never drives;
    #   set_mode('manual') first.
    # * setMode requests the level navgraph asynchronously; if it lands after the
    #   script's custom map is installed, updateGFX drops the route. Step until it
    #   has arrived, then send the script (nothing re-requests the map after).
    ego.ai.set_mode("manual")
    bng.control.step(int(round(AI_MAP_WAIT_S * steps_per_second)), wait=True)
    ego.sensors.poll("state", "electrics")
    idle_steering = float(ego.sensors["electrics"].get("steering_input", 0.0))
    st = ego.sensors["state"]
    script = build_path_script(route, args.start_index, goal + PATH_TAIL_M, st["pos"], st["dir"], st["up"],
                               args.lane_fraction)
    # beamngpy's drive_using_waypoints does not forward `script`; the tech
    # protocol's DriveUsingPath handler does (lua/vehicle/extensions/tech/techCore.lua).
    ego.ai._send(dict(
        type="DriveUsingPath", script=script, noOfLaps=1,
        routeSpeed=args.speed_kph / 3.6, routeSpeedMode="limit",
        aggression=args.aggression, driveInLane=False, avoidCars=False,
    )).ack("DriveUsingPath")
    log.info("path driver: %d nodes over %.0f m, lane offset %.0f%% of road width",
             len(script), goal + PATH_TAIL_M, 100 * args.lane_fraction)

    chunk = max(steps_per_second // 10, 1)
    for k in range(int(AI_ENGAGE_TIMEOUT_S * steps_per_second / chunk)):
        bng.control.step(chunk, wait=True)
        ego.sensors.poll("electrics")
        if ai_is_driving(ego.sensors["electrics"], idle_steering):
            log.info("AI engaged after %.1f s", (k + 1) * chunk / steps_per_second)
            break
    else:
        raise RuntimeError(f"AI did not take control within {AI_ENGAGE_TIMEOUT_S:.0f} s of the path "
                           "script (no throttle/brake/steering); not recording a coasting car")
    return {"path_nodes": len(script), "path_length_m": goal + PATH_TAIL_M,
            "lane_fraction": args.lane_fraction, "drive_in_lane": False}


def measure_sensor_offsets(sensors: dict, state: dict) -> dict[str, list[float]]:
    # Sensor world positions as reported by the simulator, expressed as
    # vehicle-space offsets from the ego state position. The configured mounts
    # are not relative to state["pos"] (0.40.6 pilot: ~1.2 m apart), so these
    # measured offsets are the extrinsics to use with the recorded ego pose.
    return {name: [round(float(x), 4) for x in to_vehicle_frame(s.get_position(), state["pos"],
                                                                  state["dir"], state["up"])]
            for name, s in sensors.items()}


def summarize_offsets(samples: list[dict[str, list[float]]]) -> dict:
    # Median vehicle-space offset per sensor plus its spread over the run
    # (a rigid mount should vary by millimetres).
    out = {}
    for name in samples[0] if samples else []:
        arr = np.array([s[name] for s in samples if name in s])
        out[name] = {"offset_vehicle": np.median(arr, axis=0).round(4).tolist(),
                     "max_deviation_m": float(np.abs(arr - np.median(arr, axis=0)).max().round(4)),
                     "samples": int(len(arr))}
    return out


def capture_adhoc(cams: dict, sizes: dict[str, tuple[int, int]], wants_depth: dict[str, bool],
                  timeout: float = 10.0, poll_interval: float = 0.002) -> dict[str, dict[str, bytes | None]]:
    # Render every camera at the current (paused) simulation state.
    # Streaming cameras render on the GPU request manager's own staggered
    # schedule during the physics steps, so polling returned images from
    # different moments (0.40.6 lap: right camera ~35-65 ms ahead of the left).
    # Ad-hoc requests sent while paused all render the same frozen state.
    # beamngpy's collect_ad_hoc_poll_request decodes depth to 8-bit, so the raw
    # buffers are collected directly and their sizes checked.
    ids = {name: cam.send_ad_hoc_poll_request() for name, cam in cams.items()}
    deadline = time.monotonic() + timeout
    pending = set(ids)
    while pending:
        pending = {n for n in pending if not cams[n].is_ad_hoc_poll_request_ready(ids[n])}
        if pending and time.monotonic() > deadline:
            raise TimeoutError(f"ad-hoc camera renders not ready after {timeout:.0f} s: {sorted(pending)}")
        if pending and poll_interval:
            time.sleep(poll_interval)
    out = {}
    for name, cam in cams.items():
        raw = cam.send_recv_ge("CollectAdHocPollRequestCamera", requestId=ids[name])["data"] or {}
        w, h = sizes[name]
        colour = raw.get("colour")
        colour = bytes(colour) if isinstance(colour, (bytes, bytearray, memoryview)) else None
        if colour is not None and len(colour) not in (w * h * 3, w * h * 4):
            raise RuntimeError(f"{name}: colour buffer is {len(colour)} bytes, expected {w}x{h}x3/4")
        depth = None
        if wants_depth[name]:
            depth = raw.get("depth")
            depth = bytes(depth) if isinstance(depth, (bytes, bytearray, memoryview)) else None
            if depth is not None and len(depth) != w * h * 4:
                raise RuntimeError(f"{name}: depth buffer is {len(depth)} bytes, expected {w}x{h} float32 "
                                   f"({w * h * 4}); refusing to record lossy depth")
        out[name] = {"colour": colour, "depth": depth}
    return out


def save_png(rgba: bytes, w: int, h: int, path: Path) -> None:
    arr = np.frombuffer(rgba, dtype=np.uint8)
    arr = arr.reshape(h, w, 4)[:, :, :3] if arr.size == w * h * 4 else arr.reshape(h, w, 3)
    Image.fromarray(arr).save(path, compress_level=1)


def save_depth(raw: bytes, w: int, h: int, path: Path) -> None:
    np.savez_compressed(path, depth=np.frombuffer(raw, dtype=np.float32).reshape(h, w))


def save_points(raw, path: Path) -> int:
    pts = np.asarray(raw, dtype=np.float32).reshape(-1, 3)
    pts = pts[~np.all(pts == 0.0, axis=1)]  # buffer is zero-padded to max returns
    np.savez_compressed(path, points=pts)
    return int(len(pts))


def vec(v) -> list[float]:
    return [float(x) for x in v]


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    hcfg = load_config(args.config)
    route = PlannedRoute.load(args.route)
    if route.level != hcfg.scenario.level:
        raise SystemExit(f"route is on {route.level}, config says {hcfg.scenario.level}")
    if args.cameras:
        unknown = set(args.cameras) - {c.name for c in hcfg.rig.cameras}
        if unknown:
            raise SystemExit(f"unknown cameras {sorted(unknown)}")
        hcfg.rig.cameras = [c for c in hcfg.rig.cameras if c.name in args.cameras]
    if args.no_lidar:
        hcfg.rig.lidar = None
    spf = hcfg.steps_per_frame
    adhoc = args.camera_capture == "adhoc"
    dt = 1.0 / hcfg.capture.hz

    name = args.session_name or f"{args.route}_{datetime.now():%Y%m%d_%H%M%S}"
    out = cfg.REPO_ROOT / hcfg.capture.output_dir / name
    if out.exists():
        raise SystemExit(f"{out} already exists")
    for cam in hcfg.rig.cameras:
        (out / "images" / cam.name).mkdir(parents=True)
        if cam.render_depth:
            (out / "depth" / cam.name).mkdir(parents=True)
    if hcfg.rig.lidar:
        (out / "lidar").mkdir(parents=True)
    shutil.copy2(cfg.ROUTES_DIR / f"{args.route}.json", out / "route.json")
    # Static calibration in the harness format (intrinsics from FOV + mounts).
    (out / "calib.json").write_text(json.dumps(SensorRig(hcfg, None).calibration(), indent=2), encoding="utf-8")

    # --- scenario: ego on the route, waypoints along it ---
    b = hcfg.beamng
    bng = BeamNGpy(b.host, b.port, home=b.home or cfg.BNG_HOME, user=b.user)
    bng.open(launch=b.launch)

    scenario = Scenario(hcfg.scenario.level, hcfg.scenario.name)
    ego = Vehicle("ego", model=hcfg.scenario.vehicle_model, license="PRANU")
    ego.sensors.attach("timer", Timer())
    ego.sensors.attach("electrics", Electrics())
    lane_offset = (args.lane_offset if args.lane_offset is not None
                   else args.lane_fraction * route.points[args.start_index, 3])
    spawn_pos, spawn_rot = route.spawn_pose(args.start_index, lane_offset)
    scenario.add_vehicle(ego, pos=spawn_pos, rot_quat=spawn_rot)
    goal = route.length + args.overlap if route.closed else route.length - args.start_index * route.spacing

    targets: list[str] = []
    if args.driver == "waypoints":
        stride = max(int(round(args.wp_spacing / route.spacing)), 1)
        n = len(route.points)
        wp_idx = [(args.start_index + k) % n for k in range(0, n if route.closed else n - args.start_index, stride)]
        wp_ids = [f"avmap_wp_{i:04d}" for i in range(len(wp_idx))]
        scenario.add_checkpoints(
            [tuple(route.points[i, :3]) for i in wp_idx],
            [(max(route.points[i, 3] / 2, 3.0),) * 3 for i in wp_idx],
            ids=wp_ids,
        )
        # One lap back to the start, then on through the overlap.
        targets = wp_ids[1:]
        if route.closed:
            targets += wp_ids[: 1 + int(np.ceil(args.overlap / args.wp_spacing))]

    scenario.make(bng)
    bng.settings.set_deterministic(hcfg.capture.steps_per_second)
    bng.scenario.load(scenario)
    bng.scenario.start()
    bng.control.pause()

    meta: dict = {
        "created": datetime.now().isoformat(),
        "config": asdict(hcfg),
        "dt": dt,
        "steps_per_frame": spf,
        "route": {"name": args.route, "length_m": route.length, "closed": route.closed,
                  "start_index": args.start_index, "overlap_m": args.overlap},
        "ai": {"driver": args.driver, "speed_limit_kph": args.speed_kph, "aggression": args.aggression},
        "camera_capture": {
            "mode": args.camera_capture,
            "note": "adhoc: all cameras rendered on request at the same paused sim state, raw buffers "
                    "(no shared memory); stream: scheduled renders polled after stepping (not synchronized)",
        },
        "spawn": {"pos": spawn_pos, "rot_quat": spawn_rot},
        "beamngpy": __import__("beamngpy").__version__,
        "depth": {
            "format": "npz key 'depth', float32 HxW, raw shared-memory depth buffer",
            "encoding": "linear planar (z) depth normalized by the far plane: meters = value * far; "
                        ">= 0.999 is sky. Verified against LiDAR on 0.40.6 (tools/check_session.py, "
                        "avmap.camera.depth_to_meters)",
        },
        "conventions": {
            "world": "BeamNG right-handed, Z up; positions in meters",
            "lidar_points": "world-space XYZ",
            "vehicle_space": "+X left, -Y forward, +Z up (sensor mounts)",
            "sim_time": "Timer sensor, seconds since scenario start (measured, not frame*dt)",
        },
    }

    cams: dict[str, Camera] = {}
    lidar = None
    writer = Writer(args.writers)
    frames_file = (out / "frames.jsonl").open("w", encoding="utf-8")
    termination, frame = "unknown", 0
    offset_samples: list[dict[str, list[float]]] = []
    t_wall0 = time.monotonic()
    try:
        for c in hcfg.rig.cameras:
            log.info("attaching %s %dx%d fov_y=%.0f depth=%s", c.name, *c.resolution, c.fov_y_deg, c.render_depth)
            cams[c.name] = Camera(
                c.name, bng, ego,
                # adhoc: no scheduled renders (negative update time); every frame
                # is rendered on request while paused, see capture_adhoc.
                requested_update_time=-1.0 if adhoc else dt,
                pos=tuple(c.pos), dir=tuple(c.dir), up=tuple(c.up),
                resolution=tuple(c.resolution), field_of_view_y=c.fov_y_deg,
                near_far_planes=tuple(c.near_far_planes),
                is_using_shared_memory=hcfg.rig.shared_memory and not adhoc,
                is_render_colours=True, is_render_depth=c.render_depth,
                is_render_annotations=c.render_annotations, is_render_instance=c.render_instance,
                integer_depth=False,  # 8-bit depth over near..far is ~1 m per step
            )
        if hcfg.rig.lidar:
            li = hcfg.rig.lidar
            lidar = Lidar(
                li.name, bng, ego, requested_update_time=dt,
                pos=tuple(li.pos), dir=tuple(li.dir), up=tuple(li.up),
                vertical_resolution=li.vertical_resolution, vertical_angle=li.vertical_angle,
                frequency=li.frequency, max_distance=li.max_distance, is_360_mode=li.is_360_mode,
                is_using_shared_memory=hcfg.rig.shared_memory,
                # Default True draws the point cloud into the world, and every
                # camera then records the dots as (moving) image features.
                is_visualised=False,
            )

        # Let the car drop onto the road before handing it to the AI.
        settle_steps = int(round(args.settle * hcfg.capture.steps_per_second))
        if settle_steps:
            bng.control.step(settle_steps, wait=True)
        if args.driver == "path":
            meta["ai"].update(start_path_driver(bng, ego, route, args, goal, hcfg.capture.steps_per_second))
        else:
            ego.ai.drive_using_waypoints(
                wp_target_list=targets, no_of_laps=1,
                route_speed=args.speed_kph / 3.6, route_speed_mode="limit",
                drive_in_lane=True, aggression=args.aggression, avoid_cars=False,
            )
            meta["ai"].update({"drive_in_lane": True, "waypoint_spacing_m": args.wp_spacing,
                               "waypoints": len(targets)})

        tracker = RouteTracker(route, args.start_index)
        stalled_since = off_since = None
        cam_cfg = {c.name: c for c in hcfg.rig.cameras}
        log.info("recording %s: target %.0f m at %.0f km/h -> %s", args.route, goal, args.speed_kph, out)

        while True:
            bng.control.step(spf, wait=True)
            ego.sensors.poll()
            st = ego.sensors["state"]
            t = float(ego.sensors["timer"]["time"])
            el = ego.sensors["electrics"]
            tracker.update(st["pos"])
            speed = float(np.linalg.norm(st["vel"]))
            stem = f"{frame:06d}"

            record = {
                "frame": frame,
                "sim_time": t,
                "wall_time": time.monotonic() - t_wall0,
                "ego": {"pos": vec(st["pos"]), "dir": vec(st["dir"]), "up": vec(st["up"]),
                        "vel": vec(st["vel"]), "rot_quat": vec(st["rotation"])},
                "speed": speed,
                "electrics": {k: el[k] for k in ELECTRICS_KEYS if k in el},
                "route": {"index": tracker.index, "travelled_m": round(tracker.travelled, 2),
                          "lateral_m": round(tracker.lateral, 2)},
                "actors": [],
            }
            if adhoc:
                captured = capture_adhoc(cams, {n: tuple(cam_cfg[n].resolution) for n in cams},
                                         {n: cam_cfg[n].render_depth for n in cams})
            else:
                captured = {n: snapshot_camera(cam) for n, cam in cams.items()}
            for cname in cams:
                raw = captured[cname]
                w, h = cam_cfg[cname].resolution
                if raw.get("colour") is None:
                    record.setdefault("missing", []).append(f"{cname}/colour")
                else:
                    writer.submit(save_png, raw["colour"], w, h, out / "images" / cname / f"{stem}.png")
                if cam_cfg[cname].render_depth:
                    if raw.get("depth") is None:
                        record.setdefault("missing", []).append(f"{cname}/depth")
                    else:
                        writer.submit(save_depth, raw["depth"], w, h, out / "depth" / cname / f"{stem}.npz")
            if lidar is not None:
                reading = lidar.poll()
                pc = reading.get("pointCloud") if reading else None
                if pc is None or len(pc) == 0:
                    record.setdefault("missing", []).append("lidar")
                else:
                    record["lidar_points"] = save_points(pc, out / "lidar" / f"{stem}.npz")
            if args.extrinsics_every and frame % args.extrinsics_every == 0:
                sensors = {**cams, **({lidar.name: lidar} if lidar is not None else {})}
                record["sensor_offsets"] = measure_sensor_offsets(sensors, st)
                offset_samples.append(record["sensor_offsets"])
            frames_file.write(json.dumps(record) + "\n")
            frame += 1

            if frame % 50 == 0:
                wall = time.monotonic() - t_wall0
                log.info("frame %5d  t=%6.1fs  %5.0f/%.0f m  %4.1f km/h  lateral %4.1f m  %.2fx realtime",
                         frame, t, tracker.travelled, goal, speed * 3.6, tracker.lateral, frame * dt / wall)

            # --- termination / supervision ---
            if tracker.travelled >= goal:
                termination = "completed"
                break
            if args.max_frames and frame >= args.max_frames:
                termination = "max_frames"
                break
            if speed < 0.3 and t > args.settle + 10:
                stalled_since = stalled_since if stalled_since is not None else t
                if t - stalled_since > args.stall_seconds:
                    termination = "stalled"
                    break
            else:
                stalled_since = None
            if tracker.lateral > args.off_route:
                off_since = off_since if off_since is not None else t
                if t - off_since > args.off_route_seconds:
                    termination = "off_route"
                    break
            else:
                off_since = None
    except KeyboardInterrupt:
        termination = "user_interrupt"
    finally:
        frames_file.close()
        log.info("flushing writes...")
        writer.close()
        wall = time.monotonic() - t_wall0
        meta.update({
            "num_frames": frame,
            "termination": termination,
            "wall_seconds": round(wall, 1),
            "travelled_m": round(tracker.travelled, 1) if "tracker" in locals() else 0.0,
        })
        (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if offset_samples:
            (out / "extrinsics.json").write_text(json.dumps({
                "description": "measured sensor positions (Sensor.get_position, world space) as "
                               "vehicle-space offsets from ego state pos: +X left, -Y forward, +Z up",
                "sensors": summarize_offsets(offset_samples),
            }, indent=2), encoding="utf-8")
        log.info("%s after %d frames (%.0f s wall) -> %s", termination, frame, wall, out)
        try:
            ego.ai.set_mode("disabled")
            for cam in cams.values():
                cam.remove()
            if lidar is not None:
                lidar.remove()
            bng.control.resume()
        except Exception:
            log.warning("cleanup failed", exc_info=True)
        # Only quit a simulator this script launched; leave a running one open for the next run.
        if bng.process is None:
            bng.disconnect()
        else:
            bng.close()


if __name__ == "__main__":
    main()
