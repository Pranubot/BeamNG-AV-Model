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
from .closedloop import SpeedController
from .data import COMMANDS, SPEED_SCALE, junction_feature
from .model import DrivingNet
from .pathing import pursuit_steer

LOOKAHEAD_M = 8.0  # pure-pursuit look-ahead (best fixed value against the AI's steering on cov1)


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
        self.head = self.config.get("target", "control")
        self.use_route = bool(self.config.get("use_route", False))
        self.net = DrivingNet(pretrained=False, head=self.head, use_speed=self.config.get("use_speed", True),
                              use_route=self.use_route,
                              spatial_hw=self.image_hw if self.config.get("spatial") else None)
        self.speed_ctl = SpeedController(route_speed=8.3)  # path head: tracks the predicted target speed
        self.net.load_state_dict(state["model"])
        self.net.to(device).eval()
        self.last: dict = {}  # path models: the last frame's full path and inverse depth, for display

    def preprocess(self, rgb: np.ndarray) -> np.ndarray:
        return resize_rgb(rgb, self.image_hw)

    @torch.no_grad()
    def predict(self, rgb: np.ndarray, speed: float, command: str) -> tuple[float, float]:
        img = torch.from_numpy(np.array(self.preprocess(rgb))).permute(2, 0, 1).float()[None].to(self.device) / 255.0
        cmd = torch.tensor([COMMANDS.index(command)], device=self.device)
        spd = torch.tensor([speed / SPEED_SCALE], dtype=torch.float32, device=self.device)
        steer, accel = self.net(img, cmd, spd)["control"][0].tolist()
        return float(steer), float(accel)

    @torch.no_grad()
    def predict_path(self, rgb: np.ndarray, command: str, to_junction: float | None = None
                     ) -> tuple[np.ndarray, float]:
        img = torch.from_numpy(np.array(self.preprocess(rgb))).permute(2, 0, 1).float()[None].to(self.device) / 255.0
        route = torch.from_numpy(junction_feature([np.nan if to_junction is None else to_junction])).to(self.device)
        out = self.net(img, torch.tensor([COMMANDS.index(command)], device=self.device), route=route)
        path = out["path"][0].cpu().numpy()
        self.last = {"path": path, "depth": out["depth"][0].float().cpu().numpy()}
        return path, float(out["speed"][0])

    def reset(self) -> None:
        self.speed_ctl.reset()

    def act(self, rgb: np.ndarray, speed: float, command: str, dt: float, to_junction: float | None = None) -> dict:
        # Steering and accel for this frame, whatever the head: a control model
        # outputs them; a path model's path is followed with pure pursuit and its
        # target speed is tracked by a PI controller.
        if self.head == "control":
            steer, accel = self.predict(rgb, speed, command)
            return {"steer": steer, "accel": accel}
        path, target_speed = self.predict_path(rgb, command, to_junction)
        return {"steer": pursuit_steer(path, LOOKAHEAD_M), "accel": self.speed_ctl.accel_to(target_speed, speed, dt),
                "target_speed": target_speed, "path_end": [round(float(v), 2) for v in path[-1]],
                "path_mid": [round(float(v), 2) for v in path[len(path) // 2 - 1]]}
