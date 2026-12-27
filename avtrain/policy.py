"""A trained checkpoint as a driving policy: camera frame in, steering and accel out.

Frames get exactly the cache's preprocessing (avtrain.cache.resize_rgb to the
cache's image size) so the model sees at inference what it saw in training.
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np
import torch

from .cache import CacheSpec, resize_rgb
from .closedloop import SpeedController
from .data import COMMANDS, SPEED_SCALE, junction_feature, route_feature
from .model import DrivingNet
from .pathing import pursuit_steer

LOOKAHEAD_M = 8.0  # pure-pursuit look-ahead (best fixed value against the AI's steering on cov1)


class Policy:
    def __init__(self, checkpoint: Path, device: str = "cuda", lookahead_m: float = LOOKAHEAD_M):
        self.lookahead_m = lookahead_m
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
        self.route_shape = bool(self.config.get("route_shape", False))  # the model needs act(shape=...)
        self.route_heading = bool(self.config.get("route_heading", False))  # ...and act(turned=...)
        self.history_m = float(self.config.get("history_m", 0.0))  # > 0: the model also sees an earlier picture
        self.travelled, self.seen = 0.0, deque()  # metres driven; (metres, picture) of the frames still needed
        self.net = DrivingNet(pretrained=False, head=self.head, use_speed=self.config.get("use_speed", True),
                              use_route=self.use_route, use_history=self.history_m > 0,
                              route_shape=self.route_shape, route_heading=self.route_heading,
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
    def predict_path(self, rgb: np.ndarray, command: str, to_junction: float | None = None,
                     moved_m: float = 0.0, shape: np.ndarray | None = None,
                     turned: np.ndarray | None = None) -> tuple[np.ndarray, float]:
        # moved_m: driven since the last call (only a model with history uses it)
        # shape: avtrain.routeshape.RouteShape.at(progress) (only a model with route_shape uses it)
        # turned: RouteShape.turned(progress, yaw) (only a model with route_heading uses it)
        img = torch.from_numpy(np.array(self.preprocess(rgb))).permute(2, 0, 1).float()[None].to(self.device) / 255.0
        past = self._remember(img, moved_m) if self.history_m > 0 else None
        dist = [np.nan if to_junction is None else to_junction]
        if self.route_shape and shape is None:
            raise ValueError("this model needs the route's shape")
        if self.route_heading and turned is None:
            raise ValueError("this model needs the car's direction against the route's")
        route = route_feature(dist, shape, turned if self.route_heading else None) if self.route_shape else junction_feature(dist)
        route = torch.from_numpy(route).to(self.device)
        out = self.net(img, torch.tensor([COMMANDS.index(command)], device=self.device), route=route, past=past)
        path = out["path"][0].cpu().numpy()
        self.last = {"path": path, "depth": out["depth"][0].float().cpu().numpy()}
        return path, float(out["speed"][0])

    def _remember(self, img: torch.Tensor, moved_m: float) -> torch.Tensor:
        # The latest picture at least history_m of driving old, else the drive's first (avtrain.data.earlier_rows).
        self.travelled += moved_m
        self.seen.append((self.travelled, img))
        while len(self.seen) > 1 and self.seen[1][0] <= self.travelled - self.history_m:
            self.seen.popleft()
        return self.seen[0][1]

    def reset(self) -> None:
        self.speed_ctl.reset()
        self.travelled = 0.0
        self.seen.clear()

    def act(self, rgb: np.ndarray, speed: float, command: str, dt: float, to_junction: float | None = None,
            shape: np.ndarray | None = None, turned: np.ndarray | None = None) -> dict:
        # Steering and accel for this frame, whatever the head: a control model
        # outputs them; a path model's path is followed with pure pursuit and its
        # target speed is tracked by a PI controller.
        if self.head == "control":
            steer, accel = self.predict(rgb, speed, command)
            return {"steer": steer, "accel": accel}
        path, target_speed = self.predict_path(rgb, command, to_junction, max(speed, 0.0) * dt, shape, turned)
        return {"steer": pursuit_steer(path, self.lookahead_m), "accel": self.speed_ctl.accel_to(target_speed, speed, dt),
                "target_speed": target_speed, "path_end": [round(float(v), 2) for v in path[-1]],
                "path_mid": [round(float(v), 2) for v in path[len(path) // 2 - 1]]}


class TeamPolicy(Policy):
    """Path models that drive together: every frame each plans, and the car follows the average.

    A model that turns in too much and one that turns too little miss in opposite directions.
    """

    def __init__(self, checkpoints: list[Path], device: str = "cuda", lookahead_m: float = LOOKAHEAD_M):
        super().__init__(checkpoints[0], device=device, lookahead_m=lookahead_m)
        self.others = [Policy(c, device=device, lookahead_m=lookahead_m) for c in checkpoints[1:]]
        for o in self.others:
            if (o.head, o.command_windows) != ("path", self.command_windows) or self.head != "path":
                raise ValueError("models that drive together must all be path models with the same command windows")

    def predict_path(self, *args, **kwargs) -> tuple[np.ndarray, float]:
        plans = [super().predict_path(*args, **kwargs)] + [o.predict_path(*args, **kwargs) for o in self.others]
        path = np.mean([p for p, _ in plans], axis=0)
        self.last = {**self.last, "path": path}
        return path, float(np.mean([v for _, v in plans]))

    def reset(self) -> None:
        super().reset()
        for o in self.others:
            o.reset()
