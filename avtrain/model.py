"""Command-conditioned driving policy with an auxiliary depth head.

ResNet-18 encoder -> pooled features (+ speed) -> one branch per navigation
command. Two heads:
  * "control": steering and throttle-minus-brake for this frame (v1-v6)
  * "path": the expert's path over the next 2-20 m (vehicle frame) and its speed
    1 s ahead, driven with pure pursuit (avtrain.pathing); trained without the
    speed input, which made control models settle at ~2 m/s (inertia)
With use_history, the model also sees the picture from a few metres earlier: in a sharp
turn the inside kerb leaves the camera's view before the car has to steer.
With use_route, a third input gives the signed distance to the active/next
junction (avtrain.data.junction_feature), so the model knows when to turn; with route_shape
also the planned route's direction around the car (avtrain.routeshape): how sharp the turn is;
with route_heading also how far the car already points off that direction (a compass).
A small decoder predicts inverse depth at 1/4 of the input resolution from the
same encoder (plan section 8); it is a training signal only.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from .data import COMMANDS, SPEED_SCALE
from .pathing import PATH_DISTANCES
from .routeshape import SHAPE_AT_M

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PATH_SCALE_M = 10.0  # path outputs are predicted in units of 10 m


SPATIAL_CHANNELS = 32  # per feature-map cell, for models that keep the picture's layout


def _up(cin: int, cout: int) -> nn.Sequential:
    # x2 upsampling block (bilinear + conv avoids transposed-conv checkerboards)
    return nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                         nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DrivingNet(nn.Module):
    def __init__(self, pretrained: bool = True, n_commands: int = len(COMMANDS), hidden: int = 256,
                 head: str = "control", use_speed: bool = True, use_route: bool = False,
                 spatial_hw: tuple[int, int] | None = None, use_history: bool = False, route_shape: bool = False,
                 route_heading: bool = False):
        super().__init__()
        if head not in ("control", "path"):
            raise ValueError(f"unknown head {head!r}")
        self.head, self.use_speed, self.use_route, self.use_history = head, use_speed, use_route, use_history
        self.n_points = len(PATH_DISTANCES)
        n_out = 2 if head == "control" else 2 * self.n_points + 1
        trunk = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.encoder = nn.Sequential(*list(trunk.children())[:-2])  # up to layer4: 512 ch, stride 32
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.speed_fc = nn.Sequential(nn.Linear(1, 64), nn.ReLU(inplace=True))
        if route_shape and not use_route:
            raise ValueError("route_shape needs use_route")
        if route_heading and not route_shape:
            raise ValueError("route_heading needs route_shape")
        n_in, n_route = (1 + len(SHAPE_AT_M) + route_heading, 64) if route_shape else (1, 32 if use_route else 0)
        self.route_fc = nn.Sequential(nn.Linear(n_in, n_route), nn.ReLU(inplace=True)) if use_route else None
        # spatial_hw (image size): keep where things are in the picture (each feature-map cell, squeezed to
        # SPATIAL_CHANNELS) instead of averaging the map, which keeps what is there but not where.
        self.squeeze, n_image = None, 512
        if spatial_hw is not None:
            cells = math.ceil(spatial_hw[0] / 32) * math.ceil(spatial_hw[1] / 32)
            self.squeeze = nn.Sequential(nn.Conv2d(512, SPATIAL_CHANNELS, 1), nn.ReLU(inplace=True))
            n_image = SPATIAL_CHANNELS * cells
        self.joint = nn.Sequential(nn.Linear(n_image * (2 if use_history else 1) + 64 + n_route, hidden),
                                   nn.ReLU(inplace=True), nn.Dropout(0.3))
        self.branches = nn.ModuleList(
            nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, n_out))
            for _ in range(n_commands))
        self.depth_head = nn.Sequential(_up(512, 256), _up(256, 128), _up(128, 64), nn.Conv2d(64, 1, 3, padding=1))

    def _pool(self, feat: torch.Tensor) -> torch.Tensor:
        return feat.mean((2, 3)) if self.squeeze is None else self.squeeze(feat).flatten(1)

    def forward(self, image: torch.Tensor, command: torch.Tensor, speed: torch.Tensor | None = None,
                route: torch.Tensor | None = None, past: torch.Tensor | None = None) -> dict:
        feat = self.encoder((image - self.mean) / self.std)
        pooled = self._pool(feat)
        if self.use_speed:
            spd = self.speed_fc(speed.view(-1, 1))
        else:  # same layer shapes either way; the speed path carries nothing
            spd = torch.zeros(len(pooled), 64, device=pooled.device, dtype=pooled.dtype)
        parts = [pooled, spd]
        if self.use_route:
            if route is None:
                raise ValueError("this model needs the route (junction distance) input")
            parts.append(self.route_fc(route.view(len(pooled), -1).to(pooled.dtype)))
        if self.use_history:
            if past is None:
                raise ValueError("this model needs the earlier picture")
            with torch.no_grad():  # same encoder, trained on the current picture only: a 6 GB GPU can't hold both
                parts.append(self._pool(self.encoder((past - self.mean) / self.std)))
        x = self.joint(torch.cat(parts, 1))
        every = torch.stack([b(x) for b in self.branches], 1)          # B x commands x n_out
        y = every[torch.arange(len(x), device=x.device), command]
        h, w = image.shape[2] // 4, image.shape[3] // 4
        depth = F.softplus(F.interpolate(self.depth_head(feat), size=(h, w), mode="bilinear",
                                         align_corners=False)[:, 0])
        if self.head == "control":
            return {"control": y, "depth": depth}
        path = y[:, :-1].reshape(-1, self.n_points, 2) * PATH_SCALE_M
        return {"path": path, "speed": F.softplus(y[:, -1]) * SPEED_SCALE, "depth": depth}


def driving_loss(out: dict, batch: dict, depth_weight: float = 0.5, steer_weight: float = 1.0,
                 accel_weight: float = 0.5) -> tuple[torch.Tensor, dict]:
    # L1 on controls; masked L1 on inverse depth (plan section 8). With
    # depth_weight 0 the depth head gets no gradient (the lambda=0 ablation).
    tgt = batch["target"]
    steer = F.l1_loss(out["control"][:, 0], tgt[:, 0])
    accel = F.l1_loss(out["control"][:, 1], tgt[:, 1])
    mask = batch["depth_mask"]
    depth = (out["depth"] - batch["depth"]).abs()[mask].mean() if mask.any() else out["depth"].sum() * 0
    total = steer_weight * steer + accel_weight * accel + (depth_weight * depth if depth_weight > 0 else 0)
    parts = {"steer": steer.item(), "accel": accel.item(), "depth": depth.item(), "total": float(total)}
    return total, parts


def _depth_term(out: dict, batch: dict) -> torch.Tensor:
    mask = batch["depth_mask"]
    return (out["depth"] - batch["depth"]).abs()[mask].mean() if mask.any() else out["depth"].sum() * 0


def path_loss(out: dict, batch: dict, depth_weight: float = 0.5, speed_weight: float = 0.1,
              lateral_weight: float = 1.0) -> tuple[torch.Tensor, dict]:
    # Mean L1 over path points (m) + speed_weight x L1 on the target speed (m/s)
    # + depth_weight x masked L1 on inverse depth.
    # lateral_weight scales the y (left) error against x (forward): the forward
    # coordinate is easy and dominated the plain L1, while the small lateral
    # corrections are what the path models under-reproduced (README, p1/p2 diagnosis).
    xy_weight = out["path"].new_tensor([1.0, lateral_weight])
    path = ((out["path"] - batch["path"]).abs() * xy_weight).mean()
    speed = F.l1_loss(out["speed"], batch["target_speed"])
    depth = _depth_term(out, batch)
    total = path + speed_weight * speed + (depth_weight * depth if depth_weight > 0 else 0)
    return total, {"path": path.item(), "speed": speed.item(), "depth": depth.item(), "total": float(total)}
