"""DAgger labels: what the expert would do from wherever the policy put the car.

The simulator's AI cannot be asked for its action while the policy drives, but it
repeats itself: its line over a route varies ~0.1-0.2 m between passes. So the
label for a policy frame is built from the AI's recorded passes of that route:
rejoin its line smoothly, then follow it, at its speed. The lane centre is not a
substitute, the AI drives up to ~2.7 m off it in turns.

Labels made under a turn command are stored but not trained on
(avtrain.pathtargets.stored_path_targets): rejoining the line mid-turn is wrong.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .pathing import PATH_DISTANCES
from .synth import MERGE_M

MERGE_MAX_M = 20.0      # merge distance at MAX_OFFSET_M (larger offsets rejoin more gently)
MAX_OFFSET_M = 4.0      # further from the expert's line than this: no label
MAX_HEADING_ERR = math.radians(60)
MAX_GAP_M = 8.0         # longest stretch without expert data that is bridged
RECOVERY_OFFSET_M = 0.5  # off the line by more than this counts as a recovery frame
STEP_M = 0.5
SPEED_AHEAD_S = 1.0     # as avtrain.pathtargets
COLUMNS = ["route_index", "pos_x", "pos_y", "speed", "phase", "exclusion_reasons"]


@dataclass
class Label:
    offset_m: float            # car relative to the expert's line, positive left
    heading_err: float
    path: np.ndarray | None    # K x 2, vehicle frame (x forward, y left); None = no valid label
    speed: float


class ExpertLine:
    def __init__(self, xy: np.ndarray, speed: np.ndarray, index: np.ndarray):
        # One point per route index, in driving order; resampled every STEP_M.
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
        self.s = np.arange(0.0, s[-1], STEP_M)
        self.xy = np.column_stack([np.interp(self.s, s, xy[:, k]) for k in (0, 1)])
        self.speed = np.interp(self.s, s, speed)
        self.index = np.interp(self.s, s, index)
        gap = np.r_[np.diff(s) > MAX_GAP_M, False]
        self.bridged = gap[np.clip(np.searchsorted(s, self.s, side="right") - 1, 0, len(s) - 1)]
        k = 4  # +-2 m
        i = np.arange(len(self.s))
        d = self.xy[np.minimum(i + k, len(i) - 1)] - self.xy[np.maximum(i - k, 0)]
        self.heading = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))

    @classmethod
    def from_telemetry(cls, frames: list[pd.DataFrame]) -> "ExpertLine":
        # Median position and speed per route point over the passes, undisturbed frames only.
        good = []
        for f in frames:
            only_start = f["exclusion_reasons"].map(lambda r: set(r) <= {"episode_start"})
            good.append(f[(f["phase"] == "clean") & only_start])
        g = pd.concat(good).groupby("route_index")[["pos_x", "pos_y", "speed"]].median().sort_index()
        xy = g[["pos_x", "pos_y"]].to_numpy(float)
        keep = np.r_[True, np.hypot(*np.diff(xy, axis=0).T) > 0.2]
        return cls(xy[keep], g["speed"].to_numpy(float)[keep], g.index.to_numpy(float)[keep])

    def label(self, pos, yaw: float, route_index: float, speed: float, window: float = 15.0) -> Label:
        # Nearest line point near the tracked route index, so a route that crosses
        # itself cannot match the wrong pass.
        near = np.flatnonzero(np.abs(self.index - route_index) <= window)
        if not len(near):
            return Label(math.nan, math.nan, None, math.nan)
        rel = np.asarray(pos, float)[:2] - self.xy[near]
        i = int(near[np.argmin(np.hypot(*rel.T))])
        h = self.heading[i]
        d = np.asarray(pos, float)[:2] - self.xy[i]
        offset = float(-math.sin(h) * d[0] + math.cos(h) * d[1])
        err = (yaw - h + math.pi) % (2 * math.pi) - math.pi
        dist = np.asarray(PATH_DISTANCES)
        last = i + int(round(dist[-1] / STEP_M))
        target = float(np.interp(self.s[i] + max(speed, 2.0) * SPEED_AHEAD_S, self.s, self.speed))
        # float(...): beyond either end of the line the nearest point is not beside the car
        beside = abs(math.cos(h) * d[0] + math.sin(h) * d[1]) <= 2.0
        if (not beside or abs(offset) > MAX_OFFSET_M or abs(err) > MAX_HEADING_ERR
                or last >= len(self.s) or self.bridged[i:last + 1].any()):
            return Label(offset, err, None, target)
        merge = float(np.interp(abs(offset), [1.0, MAX_OFFSET_M], [MERGE_M, MERGE_MAX_M]))
        t = np.clip(dist / merge, 0.0, 1.0)
        left = offset * (1 - t * t * (3 - 2 * t))
        at = self.s[i] + dist
        hh = np.interp(at, self.s, self.heading)
        world = np.column_stack([np.interp(at, self.s, self.xy[:, k]) for k in (0, 1)])
        world += left[:, None] * np.column_stack([-np.sin(hh), np.cos(hh)])
        q = world - np.asarray(pos, float)[:2]
        c, sn = math.cos(yaw), math.sin(yaw)
        path = np.column_stack([c * q[:, 0] + sn * q[:, 1], -sn * q[:, 0] + c * q[:, 1]])
        return Label(offset, err, path.astype(np.float32), target)


def load_expert_line(route_id: str, runs: list[Path]) -> ExpertLine:
    frames = []
    for run in runs:
        for tel in sorted(Path(run).glob(f"episodes/*_{route_id}_r*/telemetry.parquet")):
            frames.append(pd.read_parquet(tel, columns=COLUMNS))
    if not frames:
        raise FileNotFoundError(f"no expert passes of {route_id} in {[str(r) for r in runs]}")
    return ExpertLine.from_telemetry(frames)
