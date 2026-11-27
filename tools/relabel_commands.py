"""Add bend maneuvers to planned routes and relabel a training cache's commands.

    python -m tools.relabel_commands routes stage1 stage1_cov     # route files (manifest_version 2)
    python -m tools.relabel_commands cache v2                     # data/train_cache/v2/index.parquet
    python -m tools.relabel_commands cache v2 --approach-m 15 --exit-m 15   # other command windows

The branch rule gave "follow_lane" through sharp turns where the filtered road
graph has no branch (avmap.routeplan.bend_maneuvers). Routes keep their points;
only maneuvers are added, so recorded episodes still line up with them. The cache
is relabelled from each frame's recorded command_progress_m (the monotonic route
progress tools.collect used), with the route set from the episode's meta.json,
together with to_junction_m, the signed distance to the active/next junction
(the route input of avtrain.data.junction_feature; NaN = none ahead);
the previous index is kept as index_v1.parquet. The command windows used are
stored in spec.json ("command_windows"); avtrain.policy / tools.drive read them,
so a policy is always driven with the windows it was trained on.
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
from avmap.routeplan import PLAN_APPROACH_M, PLAN_EXIT_M, Maneuver, bend_maneuvers, command_at, with_windows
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


def episode_commands(ep_dir: Path, approach_m: float = PLAN_APPROACH_M, exit_m: float = PLAN_EXIT_M
                     ) -> pd.DataFrame:
    meta = json.loads((ep_dir / "meta.json").read_text(encoding="utf-8"))
    route = json.loads((cfg.ROUTES_DIR / meta.get("route_set", "stage1") / f"{meta['route_id']}.json")
                       .read_text(encoding="utf-8"))
    mans = with_windows([Maneuver(**m) for m in route["maneuvers"]], approach_m, exit_m, route["length_m"])
    tel = pd.read_parquet(ep_dir / "telemetry.parquet", columns=["episode_id", "frame", "command_progress_m"])
    at = [command_at(mans, p) for p in tel["command_progress_m"]]
    tel["command"] = [c for c, _ in at]
    tel["to_junction_m"] = np.array([np.nan if d is None else d for _, d in at], dtype=np.float64)
    return tel[["episode_id", "frame", "command", "to_junction_m"]]


def relabel_cache(name: str, approach_m: float = PLAN_APPROACH_M, exit_m: float = PLAN_EXIT_M) -> None:
    root = CACHE_ROOT / name
    spec = json.loads((root / "spec.json").read_text())
    idx = pd.read_parquet(root / "index.parquet")
    backup = root / "index_v1.parquet"
    if not backup.exists():
        shutil.copy(root / "index.parquet", backup)
    new = pd.concat([episode_commands(Path(e), approach_m, exit_m) for e in spec["episodes"]], ignore_index=True)
    merged = idx.drop(columns=["command", "to_junction_m"], errors="ignore").merge(
        new, on=["episode_id", "frame"], how="left", validate="1:1")
    if merged["command"].isna().any() or len(merged) != len(idx):
        raise SystemExit("relabel did not cover every cached frame")
    changed = (merged["command"].to_numpy() != idx["command"].to_numpy())
    merged = merged[[c for c in idx.columns if c != "to_junction_m"] + ["to_junction_m"]]
    merged.to_parquet(root / "index.parquet")
    spec["command_windows"] = {"approach_m": approach_m, "exit_m": exit_m}
    (root / "spec.json").write_text(json.dumps(spec, indent=1))
    print(f"{name}: {int(changed.sum())} of {len(idx)} frames changed command")
    print(pd.crosstab(idx["command"][changed], merged["command"][changed]))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("routes", "cache"))
    p.add_argument("names", nargs="+", help="route sets, or cache names")
    p.add_argument("--approach-m", type=float, default=PLAN_APPROACH_M, help="cache: command starts this far before")
    p.add_argument("--exit-m", type=float, default=PLAN_EXIT_M, help="cache: ...and ends this far after a junction")
    a = p.parse_args()
    if a.what == "routes":
        relabel_routes(a.names)
    else:
        for n in a.names:
            relabel_cache(n, a.approach_m, a.exit_m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
