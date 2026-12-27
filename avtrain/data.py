"""Training samples from the frame cache: frame selection, targets, recovery mixing."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .augment import vary
from .cache import FrameCache, load_cache
from .synth import shifted_path, shifted_view

COMMANDS = ("follow_lane", "left", "right", "straight")  # branch order of the model heads
FRAME_HZ = 10.0  # recording and driving frame rate
SPEED_SCALE = 10.0  # m/s -> model input (route speed is ~8.3 m/s)
JUNCTION_NEAR_M, JUNCTION_FAR_M = -20.0, 60.0  # route input: signed distance to the junction, clipped to this
JUNCTION_SCALE_M = 20.0


def junction_feature(dist_m) -> np.ndarray:
    # Route input: signed distance (m) to the active or next junction centre
    # (avmap.routeplan.command_at; negative once past it), clipped and scaled.
    # No junction ahead (NaN / None) reads as far away. This is what tells a
    # path model *when* to turn: a command alone can't say if the turn is 5 m
    # or 15 m ahead, so p1 turned early and cut right turns.
    d = np.asarray(dist_m, dtype=np.float64)
    d = np.where(np.isfinite(d), d, JUNCTION_FAR_M)
    return (np.clip(d, JUNCTION_NEAR_M, JUNCTION_FAR_M) / JUNCTION_SCALE_M).astype(np.float32)


def route_feature(dist_m, shape: np.ndarray, turned=None) -> np.ndarray:
    # Route input of a model with the route's shape: the junction distance, then avtrain.routeshape (radians),
    # then for a model with route_heading the car's direction against the route's (RouteShape.turned).
    parts = [junction_feature(np.atleast_1d(dist_m)), shape] + ([] if turned is None else [np.atleast_1d(turned)])
    return np.column_stack(parts).astype(np.float32)


def earlier_rows(index: pd.DataFrame, back_m: float) -> np.ndarray:
    # For every row, the row of the same episode back_m of driving earlier (speed summed over
    # the 10 Hz frames, as avtrain.policy.Policy does it); the episode's first row before that.
    dist = (index["speed"].clip(lower=0) / FRAME_HZ).groupby(index["episode_id"]).cumsum().to_numpy()
    out = np.arange(len(index))
    for rows in index.groupby("episode_id", sort=False).indices.values():
        d = dist[rows]
        out[rows] = rows[np.maximum(np.searchsorted(d, d - back_m, side="right") - 1, 0)]
    return out


def targets(index: pd.DataFrame) -> np.ndarray:
    # [steering, accel]: the expert's normalized steering input and throttle minus
    # brake, both in [-1, 1] (plan section 6: controls as applied by the AI).
    accel = index["throttle_input"].to_numpy() - index["brake_input"].to_numpy()
    return np.column_stack([index["steering_input"].to_numpy(), accel]).astype(np.float32)


def select_frames(index: pd.DataFrame, split: str, include_start: bool = False) -> np.ndarray:
    # Rows usable as training targets: valid label (expert in control; plan
    # section 7) and in the requested route split. include_start adds each
    # episode's clean frames before its first valid one: the AI pulling away
    # from rest, excluded only by the episode_start rule (speed < 2 m/s), which a
    # policy that starts from a standstill has to learn.
    valid = index["label_valid"].astype(bool)
    keep = valid.copy()
    if include_start:
        first = index["frame"].where(valid).groupby(index["episode_id"]).transform("min")
        # first is NaN for an episode that never got a valid frame (a stall at the
        # start, e.g. train_09): it never pulled away, so none of it is a pull-away
        before = first.notna() & (index["frame"] < first)
        keep = keep | (before & (index["phase"] == "clean"))
    return np.flatnonzero(((index["split"] == split) & keep).to_numpy())


def recovery_mixture_weights(phase: pd.Series, recovery_fraction: float) -> np.ndarray:
    # Per-sample weights so recovery frames make up recovery_fraction of draws
    # (plan section 4: start near 80% clean / 20% recovery).
    rec = (phase == "recovery").to_numpy()
    if recovery_fraction <= 0:
        return np.ones(len(phase))
    if not rec.any():
        raise ValueError("recovery_fraction > 0 but there are no recovery frames")
    w = np.where(rec, recovery_fraction / rec.sum(), (1 - recovery_fraction) / max((~rec).sum(), 1))
    return w / w.sum() * len(w)


def command_balance_weights(commands: pd.Series, power: float) -> np.ndarray:
    # Per-sample weights proportional to count(command)^-power: 0 keeps the data
    # as recorded, 1 draws every command equally often (turns are ~7% each).
    counts = commands.map(commands.value_counts()).to_numpy(dtype=float)
    w = counts ** -power
    return w / w.sum() * len(w)


def sampling_weights(rows: pd.DataFrame, recovery_fraction: float, command_power: float) -> np.ndarray:
    # Command balance within clean and within recovery frames, then the
    # recovery share set to recovery_fraction (balance must not dilute it).
    rec = (rows["phase"] == "recovery").to_numpy()
    w = np.zeros(len(rows))
    for part in (rec, ~rec):
        if part.any():
            w[part] = command_balance_weights(rows["command"][part].reset_index(drop=True), command_power)
    mix = recovery_mixture_weights(rows["phase"].reset_index(drop=True), recovery_fraction)
    w *= mix
    return w / w.sum() * len(w)


class DrivingFrames(Dataset):
    """Samples for the rows `rows` of a FrameCache."""

    def __init__(self, cache: FrameCache, rows: np.ndarray, augment: bool = False, target: str = "control",
                 use_route: bool = False, synth: tuple[float, float, float] = (0.0, 0.0, 0.0),
                 vary_pictures: bool = False, history_m: float = 0.0, route_shape: bool = False,
                 route_heading: bool = False):
        # target "control": steering/accel labels; "path": path and target speed (avtrain.pathtargets)
        # use_route: also return the junction-distance input (index column to_junction_m, tools.relabel_commands)
        # synth: (fraction, max shift m, max yaw deg) of synthetic off-centre views (avtrain.synth;
        # path target with augment only)
        self.cache, self.rows, self.augment, self.target = cache, np.asarray(rows), augment, target
        # vary_pictures: the stronger changes of avtrain.augment instead of the mild jitter (with augment only)
        self.synth, self.vary_pictures = synth, vary_pictures
        if synth[0] > 0 and not (augment and target == "path"):
            raise ValueError("synthetic views need target='path' and augment=True (training set only)")
        if target == "path" and (cache.paths is None or cache.target_speed is None):
            raise ValueError("cache has no path targets; run tools.build_path_targets")
        # history_m > 0: also return the picture from this much driving earlier ("past")
        self.past = earlier_rows(cache.index, history_m)[self.rows] if history_m > 0 else None
        sub = cache.index.iloc[self.rows]
        self.targets = targets(sub)
        self.commands = sub["command"].map({c: i for i, c in enumerate(COMMANDS)}).to_numpy()
        if np.isnan(self.commands.astype(float)).any():
            raise ValueError(f"unknown command in {sorted(set(sub['command']) - set(COMMANDS))}")
        self.speed = (sub["speed"].to_numpy() / SPEED_SCALE).astype(np.float32)
        self.recovery = (sub["phase"] == "recovery").to_numpy()  # for the correction ratio (avtrain.train.evaluate)
        if use_route and "to_junction_m" not in sub:
            raise ValueError("cache index has no to_junction_m; run tools.relabel_commands cache <name>")
        self.route = junction_feature(sub["to_junction_m"].to_numpy()) if use_route \
            else np.full(len(self.rows), JUNCTION_FAR_M / JUNCTION_SCALE_M, np.float32)
        if route_shape:  # with use_route: the route's shape as well
            if not use_route or cache.route_shape is None:
                raise ValueError("route_shape needs use_route and a cache with shapes (tools.build_route_shapes)")
            if route_heading and cache.route_turned is None:
                raise ValueError("route_heading needs route_turned.npy (tools.build_route_shapes)")
            self.route = route_feature(sub["to_junction_m"].to_numpy(), cache.route_shape[self.rows],
                                       cache.route_turned[self.rows] if route_heading else None)
        elif route_heading:
            raise ValueError("route_heading needs route_shape")
        self.route_heading = route_heading

    def __getstate__(self) -> dict:
        # Pickling a memmap copies its whole contents (Windows DataLoader workers
        # are spawned and receive a pickled dataset), so send only the cache path.
        state = dict(self.__dict__)
        if self.cache.path is not None:
            state["cache"] = None
            state["cache_path"] = self.cache.path
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        if self.cache is None:
            self.cache = load_cache(state["cache_path"])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        r = int(self.rows[i])
        rgb = np.array(self.cache.images[r])
        depth = torch.from_numpy(np.array(self.cache.depth[r], dtype=np.float32))
        depth_mask = depth > 0
        path = np.array(self.cache.paths[r], dtype=np.float32) if self.target == "path" else None
        fraction, max_shift, max_yaw_deg = self.synth
        route = torch.tensor(self.route[i])
        if fraction > 0 and torch.rand(()) < fraction:  # torch RNG, see the jitter note below
            shift = float(max_shift * (2 * torch.rand(()) - 1))
            yaw = math.radians(float(max_yaw_deg * (2 * torch.rand(()) - 1)))
            rgb = shifted_view(rgb, self.cache.depth[r], shift, yaw)[0]
            path = shifted_path(path, shift, yaw)
            if self.route_heading:
                route[-1] += yaw  # the re-rendered car points this much further left
            depth_mask = torch.zeros_like(depth_mask)  # the depth target is for the original view
        img = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        if self.augment and self.vary_pictures:
            img, hidden = vary(img)
            # no depth target behind a blocked-out patch
            depth_mask = depth_mask & (F.adaptive_max_pool2d(hidden[None].float(), depth.shape)[0] == 0)
        elif self.augment:  # mild photometric jitter; no flips (commands and right-hand traffic are not symmetric)
            # torch RNG: DataLoader seeds it per worker (a numpy Generator would repeat across workers)
            gain, bias = 0.75 + 0.5 * torch.rand(()), -0.1 + 0.2 * torch.rand(())
            tint = 0.92 + 0.16 * torch.rand(3, 1, 1)  # per-channel colour shift
            img = (img * gain * tint + bias + 0.02 * torch.randn_like(img)).clamp(0, 1)
        sample = {"image": img, "command": torch.tensor(int(self.commands[i])), "speed": torch.tensor(self.speed[i]),
                  "route": route, "depth": depth, "depth_mask": depth_mask,
                  "recovery": torch.tensor(bool(self.recovery[i]))}
        if self.past is not None:
            past = torch.from_numpy(np.array(self.cache.images[int(self.past[i])])).permute(2, 0, 1).float() / 255.0
            sample["past"] = vary(past)[0] if self.augment and self.vary_pictures else past
        if self.target == "path":
            sample["path"] = torch.from_numpy(path)
            sample["target_speed"] = torch.tensor(float(self.cache.target_speed[r]))
        else:
            sample["target"] = torch.from_numpy(self.targets[i])
        return sample
