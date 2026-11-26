"""Command-conditioned driving policy with an auxiliary depth head.

ResNet-18 encoder -> pooled features + speed -> one control branch per
navigation command (steering, throttle-minus-brake). A small decoder predicts
inverse depth at 1/4 of the input resolution from the same encoder (plan
section 8); it is a training signal only and is ignored at inference.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from .data import COMMANDS

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _up(cin: int, cout: int) -> nn.Sequential:
    # x2 upsampling block (bilinear + conv avoids transposed-conv checkerboards)
    return nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                         nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DrivingNet(nn.Module):
    def __init__(self, pretrained: bool = True, n_commands: int = len(COMMANDS), hidden: int = 256):
        super().__init__()
        trunk = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.encoder = nn.Sequential(*list(trunk.children())[:-2])  # up to layer4: 512 ch, stride 32
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.speed_fc = nn.Sequential(nn.Linear(1, 64), nn.ReLU(inplace=True))
        self.joint = nn.Sequential(nn.Linear(512 + 64, hidden), nn.ReLU(inplace=True), nn.Dropout(0.3))
        self.branches = nn.ModuleList(
            nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 2))
            for _ in range(n_commands))
        self.depth_head = nn.Sequential(_up(512, 256), _up(256, 128), _up(128, 64), nn.Conv2d(64, 1, 3, padding=1))

    def forward(self, image: torch.Tensor, command: torch.Tensor, speed: torch.Tensor) -> dict:
        feat = self.encoder((image - self.mean) / self.std)
        x = self.joint(torch.cat([feat.mean((2, 3)), self.speed_fc(speed.view(-1, 1))], 1))
        every = torch.stack([b(x) for b in self.branches], 1)          # B x commands x 2
        control = every[torch.arange(len(x), device=x.device), command]
        h, w = image.shape[2] // 4, image.shape[3] // 4
        depth = F.interpolate(self.depth_head(feat), size=(h, w), mode="bilinear", align_corners=False)
        return {"control": control, "depth": F.softplus(depth[:, 0])}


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
