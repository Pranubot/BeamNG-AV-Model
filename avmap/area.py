"""Operating-area definitions (areas/<name>.json): geofence polygon plus named rings."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config as cfg

AREAS_DIR = cfg.REPO_ROOT / "areas"


@dataclass
class Ring:
    name: str
    vias: np.ndarray
    closed: bool = True
    description: str = ""


@dataclass
class Area:
    name: str
    level: str
    geofence: np.ndarray  # Nx2 polygon, world XY
    rings: dict[str, Ring] = field(default_factory=dict)
    description: str = ""
    splits: dict[str, np.ndarray] = field(default_factory=dict)  # split name -> region polygon

    @classmethod
    def load(cls, name: str) -> "Area":
        path = AREAS_DIR / f"{name}.json"
        if not path.exists():
            raise FileNotFoundError(f"no area file {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        rings = {
            k: Ring(k, np.asarray(v["vias"], dtype=float), v.get("closed", True), v.get("description", ""))
            for k, v in raw.get("rings", {}).items()
        }
        splits = {k: np.asarray(v, dtype=float) for k, v in raw.get("splits", {}).items() if k != "description"}
        return cls(raw["name"], raw["level"], np.asarray(raw["geofence"], dtype=float), rings,
                   raw.get("description", ""), splits)

    def bounds(self, margin: float = 0.0) -> tuple[float, float, float, float]:
        (xmin, ymin), (xmax, ymax) = self.geofence.min(0), self.geofence.max(0)
        return xmin - margin, ymin - margin, xmax + margin, ymax + margin
