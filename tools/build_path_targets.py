"""Add path and target-speed labels to a training cache (avtrain.pathtargets).

    python -m tools.build_path_targets v2

Writes data/train_cache/<name>/paths.npy (N x K x 2 float32, NaN = no valid
path) and target_speed.npy (N float32), row-aligned with index.parquet, from
each episode's telemetry (pose, phase, exclusion reasons).
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from avtrain.pathing import PATH_DISTANCES
from avtrain.pathtargets import TELEMETRY_COLUMNS, around_hit, episode_path_targets, stored_path_targets
from tools.build_train_cache import CACHE_ROOT


def _episode(ep_dir: str, own_turns: tuple[float, float] | None = None) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    file = Path(ep_dir) / "telemetry.parquet"
    if "expert_path" in pq.read_schema(file).names:  # tools.dagger_collect: labels made while driving
        tel = pd.read_parquet(file, columns=["episode_id", "frame", "command", "expert_path", "expert_speed",
                                             "expert_offset_m", "expert_heading_err"])
        tel = tel.sort_values("frame").reset_index(drop=True)
        paths, speed = stored_path_targets(tel, own_turns)
    else:
        tel = pd.read_parquet(file, columns=TELEMETRY_COLUMNS + ["episode_id", "damage"])
        tel = tel.sort_values("frame").reset_index(drop=True)
        paths, speed = episode_path_targets(tel)
        hit = around_hit(tel)
        paths[hit], speed[hit] = np.nan, np.nan
    return str(tel["episode_id"].iat[0]), tel["frame"].to_numpy(), paths, speed


def dropped(idx: pd.DataFrame, rules: list[str]) -> np.ndarray:
    # Rows matched by any "<run>:<command>" rule (episode ids start with the run's name).
    out = np.zeros(len(idx), bool)
    for rule in rules:
        run, command = rule.split(":")
        hit = (idx["episode_id"].str.startswith(run + "_") & (idx["command"] == command)).to_numpy()
        if not hit.any():
            raise SystemExit(f"--drop {rule} matches no frames")
        out |= hit
    return out


def build(name: str, workers: int = 8, drop: list[str] = (),
          own_turns: tuple[float, float] | None = None) -> None:
    root = CACHE_ROOT / name
    spec = json.loads((root / "spec.json").read_text())
    idx = pd.read_parquet(root / "index.parquet", columns=["episode_id", "frame", "command"])
    row = {k: i for i, k in enumerate(zip(idx["episode_id"], idx["frame"]))}
    paths = np.full((len(idx), len(PATH_DISTANCES), 2), np.nan, np.float32)
    speed = np.full(len(idx), np.nan, np.float32)
    with ProcessPoolExecutor(workers) as pool:
        for ep, frames, p, s in pool.map(partial(_episode, own_turns=own_turns), spec["episodes"]):
            rows = np.array([row[(ep, int(f))] for f in frames])
            paths[rows], speed[rows] = p, s
    gone = dropped(idx, drop)
    paths[gone], speed[gone] = np.nan, np.nan
    np.save(root / "paths.npy", paths)
    np.save(root / "target_speed.npy", speed)
    spec["path_targets"] = {"distances_m": list(PATH_DISTANCES), "frame": "vehicle: x forward, y left",
                            "speed_ahead_s": 1.0, "dropped": list(drop),
                            "own_turns": own_turns}
    (root / "spec.json").write_text(json.dumps(spec, indent=1))
    ok = np.isfinite(paths[:, 0, 0])
    print(f"{name}: valid paths {ok.sum()} / {len(idx)}, valid target speeds {np.isfinite(speed).sum()}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("caches", nargs="+")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--drop", nargs="*", default=[], metavar="RUN:COMMAND",
                   help="no labels for these frames, e.g. turn_wide:right (the AI cuts right turns up to the "
                        "kerb when it starts from the kerb side); uses the cache's relabelled commands")
    p.add_argument("--own-turns", nargs=2, type=float, default=None, metavar=("M", "DEG"),
                   help="tools.dagger_collect episodes: also use the turn labels made up to this far off the AI's "
                        "line and direction (default: none; meant for models with --route-shape)")
    a = p.parse_args()
    for c in a.caches:
        build(c, a.workers, a.drop, tuple(a.own_turns) if a.own_turns else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
