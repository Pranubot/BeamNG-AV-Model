"""Stronger picture variation for training (tools.train --vary-pictures).

The training streets are few (~3.3 km), and models learned them by heart: on streets
they had not seen, planned right turns came out metres too wide. These changes alter how
a place looks but not where the road goes, so the path label stays right. No flips or
crops: they would move the road, and right-hand traffic is not symmetric.

torch RNG only: DataLoader seeds it per worker (a numpy Generator would repeat across workers).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

SHADOW_P, BLUR_P, GREY_P, PATCH_P = 0.4, 0.25, 0.1, 0.5
MAX_PATCHES, PATCH_SIDE = 3, (0.08, 0.28)  # blocked-out patches: how many, side as a share of the picture


def _u(lo: float, hi: float) -> float:
    return float(lo + (hi - lo) * torch.rand(()))


def _colours(img: torch.Tensor) -> torch.Tensor:
    img = img.clamp(0, 1) ** _u(0.6, 1.6)
    grey = img.mean(0, keepdim=True)
    img = grey + (img - grey) * (0.0 if torch.rand(()) < GREY_P else _u(0.4, 1.5))  # saturation
    img = img * (0.8 + 0.4 * torch.rand(3, 1, 1))                                    # colour of the light
    mean = img.mean()
    return (img - mean) * _u(0.6, 1.4) + mean * _u(0.7, 1.3)                         # contrast, brightness


def _shadow(img: torch.Tensor) -> torch.Tensor:
    # A dark band with straight, slightly soft edges at a random angle, like a building's shadow.
    h, w = img.shape[1:]
    y, x = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    a = _u(0, 3.1416)
    d = x * torch.cos(torch.tensor(a)) + y * torch.sin(torch.tensor(a)) - _u(-0.8, 0.8)
    band = torch.sigmoid((_u(0.15, 0.6) - d.abs()) / 0.02)
    return img * (1 - band * _u(0.3, 0.65))


def vary(img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # img 3xHxW in 0..1 -> (varied picture, HxW mask of the blocked-out pixels)
    h, w = img.shape[1:]
    img = _colours(img)
    if torch.rand(()) < SHADOW_P:
        img = _shadow(img)
    if torch.rand(()) < BLUR_P:
        k = _u(1.5, 3.0)
        img = F.interpolate(F.interpolate(img[None], scale_factor=1 / k, mode="area"), size=(h, w), mode="bilinear",
                            align_corners=False)[0]
    img = img + _u(0.0, 0.04) * torch.randn_like(img)
    hidden = torch.zeros(h, w, dtype=torch.bool)
    if torch.rand(()) < PATCH_P:
        for _ in range(int(torch.randint(1, MAX_PATCHES + 1, ()))):
            ph, pw = int(h * _u(*PATCH_SIDE)), int(w * _u(*PATCH_SIDE))
            top, left = int(_u(0, h - ph)), int(_u(0, w - pw))
            img[:, top:top + ph, left:left + pw] = torch.rand(3, 1, 1)
            hidden[top:top + ph, left:left + pw] = True
    return img.clamp(0, 1), hidden
