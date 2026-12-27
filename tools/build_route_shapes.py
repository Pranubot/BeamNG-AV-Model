"""Add the route's shape around the car to a training cache (avtrain.routeshape).

    python -m tools.build_route_shapes v4s

Writes data/train_cache/<name>/route_shape.npy (N x len(SHAPE_AT_M) float32), row-aligned
with index.parquet, from each frame's recorded command_progress_m and its planned route:
the same progress and the same function tools.drive uses. Also route_turned.npy (N float32):
the car's direction against the route's (RouteShape.turned). Changes no other file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from avmap import config as cfg
from avtrain.routeshape import SHAPE_AT_M, RouteShape
from tools.build_train_cache import CACHE_ROOT


def episode_shapes(ep_dir: Path) -> pd.DataFrame:
    meta = json.loads((ep_dir / "meta.json").read_text(encoding="utf-8"))
    route = json.loads((cfg.ROUTES_DIR / meta.get("route_set", "stage1") / f"{meta['route_id']}.json")
                       .read_text(encoding="utf-8"))
    tel = pd.read_parquet(ep_dir / "telemetry.parquet", columns=["episode_id", "frame", "command_progress_m", "dir_x", "dir_y"])
    road = RouteShape(route["points"], route["spacing_m"])
    out = pd.DataFrame(road.at(tel["command_progress_m"]), index=tel.index)
    out["turned"] = road.turned(tel["command_progress_m"], np.arctan2(tel["dir_y"], tel["dir_x"]))
    return pd.concat([tel[["episode_id", "frame"]], out], axis=1)


def build(name: str) -> np.ndarray:
    root = CACHE_ROOT / name
    idx = pd.read_parquet(root / "index.parquet", columns=["episode_id", "frame"])
    episodes = json.loads((root / "spec.json").read_text())["episodes"]
    new = pd.concat([episode_shapes(Path(e)) for e in episodes], ignore_index=True)
    merged = idx.merge(new, on=["episode_id", "frame"], how="left", validate="1:1")
    out = merged[list(range(len(SHAPE_AT_M)))].to_numpy(np.float32)
    turned = merged["turned"].to_numpy(np.float32)
    if len(out) != len(idx) or not np.isfinite(out).all() or not np.isfinite(turned).all():
        raise SystemExit("route shapes do not cover every cached frame")
    np.save(root / "route_shape.npy", out)
    np.save(root / "route_turned.npy", turned)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="+", help="cache names")
    for n in p.parse_args().names:
        out = build(n)
        print(f"{n}: {out.shape}, largest change {np.degrees(np.abs(out).max()):.0f} deg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
