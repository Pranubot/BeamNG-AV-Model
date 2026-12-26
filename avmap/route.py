"""Planned routes (routes/<name>.json from tools.plan_ring) and progress along them."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

from . import config as cfg


DEFAULT_LANE_FRACTION = 0.25
EDGE_ROOM_SMOOTH_M = 10.0


@dataclass
class PlannedRoute:
    name: str
    level: str
    closed: bool
    spacing: float
    points: np.ndarray  # Nx4: x, y, z, road width
    raw: dict = field(repr=False, default_factory=dict)
    edge_room: float | None = None  # metres to keep free at the right road edge (lane_offsets)

    @classmethod
    def load(cls, name: str) -> "PlannedRoute":
        path = cfg.ROUTES_DIR / f"{name}.json"
        if not path.exists():
            raise FileNotFoundError(f"no route {path}; plan one with: python -m tools.plan_ring")
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(name, raw["level"], raw["closed"], raw["spacing_m"], np.asarray(raw["points"]), raw)

    @property
    def right_edge(self) -> np.ndarray:
        # Per point: centre line -> right road edge (m). From tools.add_road_edges
        # when the route file has it, else half the route's own segment width.
        edge = self.raw.get("right_edge_m")
        if edge is not None and len(edge) == len(self.points):
            return np.asarray(edge, dtype=np.float64)
        return self.points[:, 3] / 2.0

    @property
    def length(self) -> float:
        return len(self.points) * self.spacing if self.closed else (len(self.points) - 1) * self.spacing

    def heading(self, i: int, lookahead: float = 10.0) -> float:
        # Yaw (rad, world XY) of the route direction at point i.
        j = (i + max(int(lookahead / self.spacing), 1)) % len(self.points)
        d = self.points[j, :2] - self.points[i, :2]
        return math.atan2(d[1], d[0])

    def lane_offsets(self, lane_fraction: float = 0.25) -> np.ndarray:
        # Per point: how far right of the centre line to drive. With edge_room
        # set, a larger fraction moves over only where the road is wide enough to
        # leave that much room to its edge, never less than the usual quarter.
        w = self.points[:, 3]
        if self.edge_room is None:
            return lane_fraction * w
        usual = DEFAULT_LANE_FRACTION * w
        off = np.maximum(usual, np.minimum(lane_fraction * w, w / 2 - self.edge_room))
        k = max(int(round(EDGE_ROOM_SMOOTH_M / self.spacing)), 1)  # width steps must not become swerves
        extra = np.convolve(np.pad(off - usual, k, mode="edge"), np.full(2 * k + 1, 1 / (2 * k + 1)), mode="valid")
        return usual + extra

    def _indices(self, start: int, count: int) -> np.ndarray:
        idx = start + np.arange(count)
        if self.closed:
            return idx % len(self.points)
        return idx[idx < len(self.points)]

    def lane_line(self, start_index: int = 0, length_m: float | None = None, stride: int = 2,
                  lane_fraction: float = 0.25, smooth_m: float = 4.0) -> np.ndarray:
        # Nx4 (x, y, z, r): the route shifted right by lane_fraction * road width
        # (center of the right-hand lane on a two-way road), every `stride`
        # points for `length_m` meters (default: one lap). r is the corridor
        # half-width the AI may use, also lane_fraction * width. Directions are
        # central differences over +-smooth_m so corners offset smoothly.
        steps = int(round((self.length if length_m is None else length_m) / self.spacing))
        idx = self._indices(start_index, steps + 1)[::stride]
        k = max(int(round(smooth_m / self.spacing)), 1)
        n = len(self.points)
        if self.closed:
            ahead, behind = (idx + k) % n, (idx - k) % n
        else:
            ahead, behind = np.minimum(idx + k, n - 1), np.maximum(idx - k, 0)
        d = self.points[ahead, :2] - self.points[behind, :2]
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        right = np.column_stack([d[:, 1], -d[:, 0]])
        offset = self.lane_offsets(lane_fraction)[idx]
        xy = self.points[idx, :2] + right * offset[:, None]
        return np.column_stack([xy, self.points[idx, 2], offset])

    def spawn_pose(self, i: int = 0, lane_offset: float = 2.0, lift: float = 0.8):
        # Position on the route shifted `lane_offset` m to the right of the
        # centerline, and the BeamNG rot_quat (x, y, z, w) facing along the route.
        # BeamNG vehicles face -Y at identity, hence the +90 deg. BeamNG's
        # rot_quat is the inverse of the usual rotation (forward = q^-1 * (0,-1,0),
        # measured on pilot2 telemetry), so the yaw rotation is negated.
        yaw = self.heading(i)
        right = np.array([math.sin(yaw), -math.cos(yaw)])
        x, y = self.points[i, :2] + lane_offset * right
        z = self.points[i, 2] + lift
        theta = yaw + math.pi / 2
        return (float(x), float(y), float(z)), (0.0, 0.0, -math.sin(theta / 2), math.cos(theta / 2))


class RouteTracker:
    """Monotonic progress along a planned route.

    The nearest route point is searched only in a window around the current
    one, so a ring that passes close to itself cannot make progress jump.
    """

    def __init__(self, route: PlannedRoute, start_index: int = 0, window_m: float = 40.0):
        self.route = route
        self.n = len(route.points)
        self.index = start_index
        self.window = max(int(window_m / route.spacing), 2)
        self.travelled = 0.0
        self.lateral = 0.0

    def update(self, pos) -> None:
        xy = np.asarray(pos, dtype=float)[:2]
        offsets = np.arange(-self.window, self.window + 1)
        cand = self.index + offsets
        if self.route.closed:
            cand %= self.n
        else:
            cand = cand[(cand >= 0) & (cand < self.n)]
        d = np.linalg.norm(self.route.points[cand, :2] - xy, axis=1)
        k = int(np.argmin(d))
        new = int(cand[k])
        step = new - self.index
        if self.route.closed:
            step = (step + self.n // 2) % self.n - self.n // 2
        self.travelled += step * self.route.spacing
        self.index = new
        self.lateral = float(d[k])

    @property
    def laps(self) -> float:
        return self.travelled / self.route.length
