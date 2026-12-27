"""Path and target-speed labels for every frame of an episode (avtrain.pathing).

A frame's path is the expert's own trajectory over the next PATH_DISTANCES[-1]
metres, so it is only a valid label when the AI drove all of it: no
perturbation or handover frame, and no collision / off-route / failed recovery
in that stretch. Recovery frames stay valid (their path is the AI's correction).
The target speed is the expert's speed SPEED_AHEAD_FRAMES later.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .pathing import PATH_DISTANCES, future_path

SPEED_AHEAD_FRAMES = 10  # 1 s at 10 Hz
BAD_PHASES = {"perturbation", "handover"}
BAD_REASONS = {"collision", "off_route", "recovery_failed", "sensor_missing", "timing"}
TELEMETRY_COLUMNS = ["frame", "pos_x", "pos_y", "dir_x", "dir_y", "speed", "phase", "exclusion_reasons"]


def _bad_frames(tel: pd.DataFrame) -> np.ndarray:
    reasons = tel["exclusion_reasons"].map(lambda r: bool(BAD_REASONS & set(list(r))))
    return (tel["phase"].isin(BAD_PHASES) | reasons).to_numpy()


HIT_DAMAGE, HIT_CUT_M, HIT_AFTER_M = 10.0, 40.0, 20.0


def around_hit(tel: pd.DataFrame) -> np.ndarray:
    # Frames in the HIT_CUT_M driven before the AI hit something and HIT_AFTER_M after: what it did there
    # is no example to follow. On maps it was never tried on, it clips a kerb or sign now and then.
    hits = np.flatnonzero(np.diff(tel["damage"].to_numpy(float), prepend=float(tel["damage"].iat[0])) >= HIT_DAMAGE)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(tel["pos_x"]), np.diff(tel["pos_y"])))])
    out = np.zeros(len(tel), bool)
    for h in hits:
        out |= (s > s[h] - HIT_CUT_M) & (s < s[h] + HIT_AFTER_M)
    return out


def episode_path_targets(tel: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    # (paths N x K x 2, target speed N); NaN where there is no valid label.
    tel = tel.sort_values("frame").reset_index(drop=True)
    xy = tel[["pos_x", "pos_y"]].to_numpy(float)
    yaw = np.arctan2(tel["dir_y"].to_numpy(float), tel["dir_x"].to_numpy(float))
    bad = _bad_frames(tel)
    bad_before = np.concatenate([[0], np.cumsum(bad)])  # bad frames in [i, j): bad_before[j] - bad_before[i]
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    n = len(tel)
    paths = np.full((n, len(PATH_DISTANCES), 2), np.nan, np.float32)
    speed = np.full(n, np.nan, np.float32)
    for i in range(n):
        end = int(np.searchsorted(s, s[i] + PATH_DISTANCES[-1]))  # first frame at or past the path's end
        if end < n and bad_before[end + 1] - bad_before[i] == 0:
            p = future_path(xy[: end + 1], yaw, i)
            if p is not None:
                paths[i] = p
        j = i + SPEED_AHEAD_FRAMES
        if j < n and bad_before[j + 1] - bad_before[i] == 0:
            speed[i] = tel["speed"].iat[j]
    return paths, speed


TURN_COMMANDS = ("left", "right")


def stored_path_targets(tel: pd.DataFrame, own_turns: tuple[float, float] | None = None
                        ) -> tuple[np.ndarray, np.ndarray]:
    # DAgger episodes: the expert's path from the policy's pose, stored per frame
    # (avtrain.dagger). The policy's own trajectory is not a label.
    # Frames under a turn command get none: rejoining the expert's line mid-turn
    # tells a car inside the corner to straighten out, and models trained on that
    # missed right turns (dag1: 3/12 test routes, without these labels 6-7/12).
    # own_turns (max metres off the line, max degrees off its direction): keep the turn labels
    # within these. For models that see the route's shape, so that "ease out, you are inside"
    # cannot be mistaken for "no corner here"; needs expert_offset_m and expert_heading_err.
    turn = tel["command"].isin(TURN_COMMANDS).to_numpy()
    if own_turns is not None:
        turn = turn & ~((tel["expert_offset_m"].abs() <= own_turns[0])
                         & (np.degrees(tel["expert_heading_err"].abs()) <= own_turns[1])).to_numpy()
    paths = np.full((len(tel), len(PATH_DISTANCES), 2), np.nan, np.float32)
    speed = np.full(len(tel), np.nan, np.float32)
    for i, (p, v) in enumerate(zip(tel["expert_path"], tel["expert_speed"])):
        if p is not None and not turn[i]:
            paths[i], speed[i] = np.asarray(p, np.float32).reshape(-1, 2), v
    return paths, speed
