"""Simulator-side building blocks shared by the recorders (tools.record_ring, tools.collect).

* Writer: bounded background file writes
* capture_adhoc / snapshot_camera: synchronized camera capture (see capture_adhoc)
* start_path_driver: BeamNG AI following a lane-offset script path, with the
  0.40.6 ai.lua workarounds, failing fast if the AI never takes control
* measure_sensor_offsets / summarize_offsets: measured extrinsics
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from beamngpy import BeamNGpy, Vehicle
from PIL import Image

from .camera import to_vehicle_frame
from .route import PlannedRoute

log = logging.getLogger("avmap.sim")

ELECTRICS_KEYS = ("steering", "steering_input", "throttle", "throttle_input", "brake", "brake_input",
                  "parkingbrake", "parkingbrake_input", "wheelspeed", "gear", "rpm")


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


def start_path_driver(bng: BeamNGpy, ego: Vehicle, route: PlannedRoute, start_index: int, goal: float,
                      steps_per_second: int, speed_kph: float, aggression: float = 0.3,
                      lane_fraction: float = 0.25) -> dict:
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
    script = build_path_script(route, start_index, goal + PATH_TAIL_M, st["pos"], st["dir"], st["up"],
                               lane_fraction)
    # beamngpy's drive_using_waypoints does not forward `script`; the tech
    # protocol's DriveUsingPath handler does (lua/vehicle/extensions/tech/techCore.lua).
    ego.ai._send(dict(
        type="DriveUsingPath", script=script, noOfLaps=1,
        routeSpeed=speed_kph / 3.6, routeSpeedMode="limit",
        aggression=aggression, driveInLane=False, avoidCars=False,
    )).ack("DriveUsingPath")
    log.info("path driver: %d nodes over %.0f m, lane offset %.0f%% of road width",
             len(script), goal + PATH_TAIL_M, 100 * lane_fraction)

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
            "lane_fraction": lane_fraction, "drive_in_lane": False}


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
