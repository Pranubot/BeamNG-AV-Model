"""Stage-1 episode data: label validity, telemetry derivations, depth encoding, shards.

Label validity follows the collection plan (section 7): every frame carries the
complete list of ``exclusion_reasons``; ``label_valid`` is True only when it is
empty, and the legacy integer ``keep`` is derived from it by priority.
"""

from __future__ import annotations

import io
import json
import math
import tarfile
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from .camera import SKY_THRESHOLD

# Plan section 7 codes. 0 = keep (expert in control, label valid).
KEEP_CODES = {
    "perturbation": 1,
    "settling": 2,
    "lane_departure": 3, "collision": 3, "stalled": 3, "recovery_failed": 3,
    "episode_start": 4,
    "sensor_missing": 5, "timing": 5,
    "off_route": 6, "command_invalid": 6,
}
# Which reason decides the primary code when several apply.
KEEP_PRIORITY = ("sensor_missing", "timing", "off_route", "command_invalid", "collision", "recovery_failed",
                 "lane_departure", "stalled", "perturbation", "settling", "episode_start")

DEPTH_UNITS_PER_M = 500.0  # uint16 depth PNG: 2 mm steps, up to 131 m; 0 = invalid (sky / out of range)
OFF_ROUTE_M = 4.0  # farther than this from the planned lane line -> route/command no longer valid
LANE_MARGIN_M = 0.3  # lateral slack before a centre-line or road-edge crossing counts
COLLISION_MIN_DAMAGE = 1.0  # damage rise per frame that counts as contact (pilot 5: 0.05 at start-up
                            # was suspension settling, not a collision)


def primary_keep(reasons: list[str]) -> int:
    for r in KEEP_PRIORITY:
        if r in reasons:
            return KEEP_CODES[r]
    return 0


class ExclusionState:
    """Per-frame exclusion reasons for an expert-driven (clean) episode.

    ``lateral`` is the signed offset from the route centreline, positive to the
    right of travel; ``lane_target`` is where the lane line puts the car.
    """

    def __init__(self, start_speed: float = 2.0, stall_s: float = 5.0):
        self.start_speed = start_speed
        self.stall_s = stall_s
        self.started = False
        self.last_damage: float | None = None
        self.stopped_since: float | None = None

    def update(self, speed: float, lateral: float, half_width: float, lane_target: float, damage: float,
               missing: bool, t: float, perturbed: bool = False) -> list[str]:
        # perturbed: the frame belongs to a perturbation or its recovery. Being
        # off-centre is then the intended *state*, not the expert misbehaving
        # (plan: exclude invalid actions, not every frame in a poor position),
        # so lane_departure / off_route are not raised for it.
        reasons = []
        if missing:
            reasons.append("sensor_missing")
        if self.last_damage is not None and damage - self.last_damage >= COLLISION_MIN_DAMAGE:
            reasons.append("collision")
        self.last_damage = damage
        if not perturbed:
            if abs(lateral - lane_target) > OFF_ROUTE_M:
                reasons.append("off_route")
            elif lateral < -LANE_MARGIN_M or lateral > half_width + LANE_MARGIN_M:
                reasons.append("lane_departure")  # left of the centre line, or past the road edge
        if not self.started:
            if speed >= self.start_speed:
                self.started = True
            else:
                reasons.append("episode_start")
        if self.started:
            if speed < 0.3:
                self.stopped_since = t if self.stopped_since is None else self.stopped_since
                if t - self.stopped_since >= self.stall_s:
                    reasons.append("stalled")
            else:
                self.stopped_since = None
        return reasons


def signed_offset(pos_xy, route_xy, heading: float) -> float:
    # Offset of pos from the route point, positive to the right of the heading.
    d = np.asarray(pos_xy, float)[:2] - np.asarray(route_xy, float)[:2]
    return float(math.sin(heading) * d[0] - math.cos(heading) * d[1])


def depth_png_bytes(normalized: np.ndarray, far: float) -> bytes:
    meters = normalized.astype(np.float64) * far
    valid = (normalized < SKY_THRESHOLD) & (meters * DEPTH_UNITS_PER_M < 65535)
    arr = np.where(valid, np.rint(meters * DEPTH_UNITS_PER_M), 0).astype(np.uint16)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def rgb_png_bytes(raw: bytes, w: int, h: int) -> bytes:
    arr = np.frombuffer(raw, dtype=np.uint8)
    arr = arr.reshape(h, w, 4)[:, :, :3] if arr.size == w * h * 4 else arr.reshape(h, w, 3)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def derive_motion(t: np.ndarray, dirs: np.ndarray, vel: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Yaw rate (rad/s, CCW+) and longitudinal / lateral acceleration (m/s^2,
    # vehicle frame, lateral positive to the left) by central differences.
    yaw = np.unwrap(np.arctan2(dirs[:, 1], dirs[:, 0]))
    yaw_rate = np.gradient(yaw, t)
    acc = np.stack([np.gradient(vel[:, k], t) for k in range(3)], 1)
    fwd = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    left = np.column_stack([-fwd[:, 1], fwd[:, 0], np.zeros(len(fwd))])
    left /= np.maximum(np.linalg.norm(left, axis=1, keepdims=True), 1e-9)
    return yaw_rate, np.sum(acc * fwd, 1), np.sum(acc * left, 1)


class ShardSink:
    """Ordered WebDataset-style tar shards: <key>.<ext> members, rolled at max_bytes.

    Encoding runs in a thread pool; members are appended in submission order by
    the calling thread (drain), so frames stay sequential within and across shards.
    """

    def __init__(self, out_dir: Path, prefix: str, max_bytes: int = 300 * 1024 ** 2, workers: int = 6,
                 max_pending: int = 32):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.max_bytes = max_bytes
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.queue: deque[tuple[str, Future]] = deque()
        self.max_pending = max_pending
        self.shards: list[Path] = []
        self.tar: tarfile.TarFile | None = None
        self.size = 0
        self.samples = 0

    def submit(self, key: str, encode: Callable[[], dict[str, bytes]]) -> None:
        self.queue.append((key, self.pool.submit(encode)))
        self.drain(block=len(self.queue) > self.max_pending)

    def drain(self, block: bool = False) -> None:
        while self.queue and (block or self.queue[0][1].done()):
            key, fut = self.queue.popleft()
            self._write(key, fut.result())
            block = block and len(self.queue) > self.max_pending

    def _write(self, key: str, files: dict[str, bytes]) -> None:
        if self.tar is None or self.size >= self.max_bytes:
            self._roll()
        for ext, data in files.items():
            info = tarfile.TarInfo(f"{key}.{ext}")
            info.size = len(data)
            info.mtime = int(time.time())
            self.tar.addfile(info, io.BytesIO(data))
            self.size += len(data) + 512
        self.samples += 1

    def _roll(self) -> None:
        if self.tar is not None:
            self.tar.close()
        path = self.out_dir / f"{self.prefix}-{len(self.shards):04d}.tar"
        self.tar = tarfile.open(path, "w")
        self.shards.append(path)
        self.size = 0

    def close(self) -> list[Path]:
        while self.queue:
            key, fut = self.queue.popleft()
            self._write(key, fut.result())
        if self.tar is not None:
            self.tar.close()
        self.pool.shutdown()
        return self.shards


def sample_json(**fields) -> bytes:
    return json.dumps(fields, separators=(",", ":")).encode("utf-8")
