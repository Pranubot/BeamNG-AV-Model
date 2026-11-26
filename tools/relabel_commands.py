"""Add bend maneuvers to planned routes and relabel a training cache's commands.

    python -m tools.relabel_commands routes stage1 stage1_cov     # route files (manifest_version 2)
    python -m tools.relabel_commands cache v2                     # data/train_cache/v2/index.parquet

The branch rule gave "follow_lane" through sharp turns where the filtered road
graph has no branch (avmap.routeplan.bend_maneuvers). Routes keep their points;
only maneuvers are added, so recorded episodes still line up with them. The cache
is relabelled from each frame's recorded command_progress_m (the monotonic route
progress tools.collect used), with the route set from the episode's meta.json;
the previous index is kept as index_v1.parquet.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from avmap import config as cfg
from avmap.routeplan import Maneuver, bend_maneuvers, command_at
from tools.build_train_cache import CACHE_ROOT

MANIFEST_VERSION = 2


def relabel_route_file(path: Path) -> list[Maneuver]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    mans = [Maneuver(**m) for m in raw["maneuvers"]]
    if raw.get("manifest_version", 1) >= MANIFEST_VERSION:
        return []
    added = bend_maneuvers(np.asarray(raw["points"])[:, :2], [m for m in mans if m.kind == "junction"])
    raw["maneuvers"] = [m.to_dict() for m in sorted(mans + added, key=lambda m: m.junction_m)]
    raw["manifest_version"] = MANIFEST_VERSION
    path.write_text(json.dumps(raw, indent=1), encoding="utf-8")
    return added


def relabel_routes(route_sets: list[str]) -> None:
    for rs in route_sets:
        d = cfg.ROUTES_DIR / rs
        for f in sorted(d.glob("*_*.json")):
            added = relabel_route_file(f)
            if added:
                print(f"{rs}/{f.stem}: + {[(round(m.junction_m), m.command) for m in added]}")
        man = d / "manifest.json"
        if man.exists():
            raw = json.loads(man.read_text(encoding="utf-8"))
            raw["manifest_version"] = MANIFEST_VERSION
            raw["bend_rule"] = "sharp bends without a graph branch get a turn command (avmap.routeplan.bend_maneuvers)"
            man.write_text(json.dumps(raw, indent=1), encoding="utf-8")


def episode_commands(ep_dir: Path) -> pd.DataFrame:
    meta = json.loads((ep_dir / "meta.json").read_text(encoding="utf-8"))
    route = json.loads((cfg.ROUTES_DIR / meta.get("route_set", "stage1") / f"{meta['route_id']}.json")
                       .read_text(encoding="utf-8"))
    mans = [Maneuver(**m) for m in route["maneuvers"]]
    tel = pd.read_parquet(ep_dir / "telemetry.parquet", columns=["episode_id", "frame", "command_progress_m"])
    tel["command"] = [command_at(mans, p)[0] for p in tel["command_progress_m"]]
    return tel[["episode_id", "frame", "command"]]


def relabel_cache(name: str) -> None:
    root = CACHE_ROOT / name
    spec = json.loads((root / "spec.json").read_text())
    idx = pd.read_parquet(root / "index.parquet")
    backup = root / "index_v1.parquet"
    if not backup.exists():
        shutil.copy(root / "index.parquet", backup)
    new = pd.concat([episode_commands(Path(e)) for e in spec["episodes"]], ignore_index=True)
    merged = idx.drop(columns="command").merge(new, on=["episode_id", "frame"], how="left", validate="1:1")
    if merged["command"].isna().any() or len(merged) != len(idx):
        raise SystemExit("relabel did not cover every cached frame")
    changed = (merged["command"].to_numpy() != idx["command"].to_numpy())
    merged = merged[idx.columns]
    merged.to_parquet(root / "index.parquet")
    print(f"{name}: {int(changed.sum())} of {len(idx)} frames changed command")
    print(pd.crosstab(idx["command"][changed], merged["command"][changed]))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("routes", "cache"))
    p.add_argument("names", nargs="+", help="route sets, or cache names")
    a = p.parse_args()
    if a.what == "routes":
        relabel_routes(a.names)
    else:
        for n in a.names:
            relabel_cache(n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
