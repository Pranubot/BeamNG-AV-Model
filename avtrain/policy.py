"""A trained checkpoint as a driving policy: camera frame in, steering and accel out.

Frames get exactly the cache's preprocessing (avtrain.cache.resize_rgb to the
cache's image size) so the model sees at inference what it saw in training.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .cache import CacheSpec, resize_rgb
from .data import COMMANDS, SPEED_SCALE
from .model import DrivingNet


class Policy:
    def __init__(self, checkpoint: Path, device: str = "cuda"):
        state = torch.load(Path(checkpoint), map_location=device, weights_only=False)
        self.config = state.get("config", {})
        self.epoch = state.get("epoch")
        spec_path = Path(self.config.get("cache", "")) / "spec.json"
        self.image_hw = tuple(json.loads(spec_path.read_text())["image_hw"]) if spec_path.exists() \
            else CacheSpec().image_hw
        # command windows the policy was trained with (checkpoints before they were recorded: the plan's 30 / 5 m)
        win = self.config.get("command_windows") or {"approach_m": 30.0, "exit_m": 5.0}
        self.command_windows = (float(win["approach_m"]), float(win["exit_m"]))
        self.device = device
        self.net = DrivingNet(pretrained=False)
        self.net.load_state_dict(state["model"])
        self.net.to(device).eval()

    def preprocess(self, rgb: np.ndarray) -> np.ndarray:
        return resize_rgb(rgb, self.image_hw)

    @torch.no_grad()
    def predict(self, rgb: np.ndarray, speed: float, command: str) -> tuple[float, float]:
        img = torch.from_numpy(np.array(self.preprocess(rgb))).permute(2, 0, 1).float()[None].to(self.device) / 255.0
        cmd = torch.tensor([COMMANDS.index(command)], device=self.device)
        spd = torch.tensor([speed / SPEED_SCALE], dtype=torch.float32, device=self.device)
        steer, accel = self.net(img, cmd, spd)["control"][0].tolist()
        return float(steer), float(accel)
