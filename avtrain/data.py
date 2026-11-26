"""Training samples from the frame cache: frame selection, targets, recovery mixing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .cache import FrameCache, load_cache

COMMANDS = ("follow_lane", "left", "right", "straight")  # branch order of the model heads
SPEED_SCALE = 10.0  # m/s -> model input (route speed is ~8.3 m/s)


def targets(index: pd.DataFrame) -> np.ndarray:
    # [steering, accel]: the expert's normalized steering input and throttle minus
    # brake, both in [-1, 1] (plan section 6: controls as applied by the AI).
    accel = index["throttle_input"].to_numpy() - index["brake_input"].to_numpy()
    return np.column_stack([index["steering_input"].to_numpy(), accel]).astype(np.float32)


def select_frames(index: pd.DataFrame, split: str) -> np.ndarray:
    # Rows usable as training targets: valid label (expert in control; plan
    # section 7) and in the requested route split.
    keep = (index["split"] == split) & index["label_valid"].astype(bool)
    return np.flatnonzero(keep.to_numpy())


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


class DrivingFrames(Dataset):
    """Samples for the rows `rows` of a FrameCache."""

    def __init__(self, cache: FrameCache, rows: np.ndarray, augment: bool = False):
        self.cache, self.rows, self.augment = cache, np.asarray(rows), augment
        sub = cache.index.iloc[self.rows]
        self.targets = targets(sub)
        self.commands = sub["command"].map({c: i for i, c in enumerate(COMMANDS)}).to_numpy()
        if np.isnan(self.commands.astype(float)).any():
            raise ValueError(f"unknown command in {sorted(set(sub['command']) - set(COMMANDS))}")
        self.speed = (sub["speed"].to_numpy() / SPEED_SCALE).astype(np.float32)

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
        img = torch.from_numpy(np.array(self.cache.images[r])).permute(2, 0, 1).float() / 255.0
        if self.augment:  # mild photometric jitter; no flips (commands and right-hand traffic are not symmetric)
            # torch RNG: DataLoader seeds it per worker (a numpy Generator would repeat across workers)
            gain, bias = 0.8 + 0.4 * torch.rand(()), -0.08 + 0.16 * torch.rand(())
            img = (img * gain + bias).clamp(0, 1)
        depth = torch.from_numpy(np.array(self.cache.depth[r], dtype=np.float32))
        return {"image": img, "command": torch.tensor(int(self.commands[i])),
                "speed": torch.tensor(self.speed[i]), "target": torch.from_numpy(self.targets[i]),
                "depth": depth, "depth_mask": depth > 0}
