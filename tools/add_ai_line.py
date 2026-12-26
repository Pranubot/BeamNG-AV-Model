"""Add the game AI's own line to planned routes, for tools.drive --rules ai.

    python -m tools.add_ai_line stage1_cov junction_test --runs cov1 cov2_s25 cov2_s35

Writes "ai_lateral_m" (per point, metres right of the centre line) into each route file: the median
over the AI's recordings of that route, using only the frames where it drove undisturbed. Clips
(cut_from) take it from the route they were cut from. Nothing else in the files changes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from avmap import config as cfg

MAX_GAP_M = 3.0  # a point needs an undisturbed frame this close, else that recording has no say there


def ai_line(recordings: list[pd.DataFrame], s: np.ndarray) -> np.ndarray:
    # Lateral position of the AI at route distances s: median over recordings, NaN-free.
    rows = []
    for tel in recordings:
        t = tel[tel["phase"] == "clean"].sort_values("progress_m")
        if len(t) < 2:
            continue
        p, lat = t["progress_m"].to_numpy(), t["lateral_m"].to_numpy()
        k = np.clip(np.searchsorted(p, s), 1, len(p) - 1)
        near = np.minimum(np.abs(p[k] - s), np.abs(p[k - 1] - s)) <= MAX_GAP_M
        rows.append(np.where(near, np.interp(s, p, lat), np.nan))
    if not rows:
        raise ValueError("no undisturbed AI frames")
    stack = np.array(rows)
    known = np.isfinite(stack).any(0)
    line = np.full(len(s), np.nan)
    line[known] = np.nanmedian(stack[:, known], axis=0)
    return np.interp(s, s[known], line[known])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("route_sets", nargs="+")
    p.add_argument("--runs", nargs="+", required=True, help="recordings under data/stage1 with the AI driving")
    p.add_argument("--data", type=Path, default=cfg.REPO_ROOT / "data" / "stage1")
    a = p.parse_args()
    for route_set in a.route_sets:
        done, missing = 0, []
        for path in sorted((cfg.ROUTES_DIR / route_set).glob("*.json")):
            if path.name == "manifest.json":
                continue
            raw = json.loads(path.read_text(encoding="utf-8"))
            cut = raw.get("cut_from")
            route_id, start = (cut["route_id"], float(cut["start_m"])) if cut else (path.stem, 0.0)
            files = [f for run in a.runs for f in sorted((a.data / run / "episodes").glob(f"*_{route_id}_r*/telemetry.parquet"))]
            if not files:
                missing.append(path.stem)
                continue
            s = start + np.arange(len(raw["points"])) * raw["spacing_m"]
            line = ai_line([pd.read_parquet(f, columns=["phase", "progress_m", "lateral_m"]) for f in files], s)
            raw["ai_lateral_m"] = [round(float(v), 3) for v in line]
            path.write_text(json.dumps(raw, indent=1), encoding="utf-8")
            done += 1
        print(f"{route_set}: AI line added to {done} routes" + (f"; no recording for {missing}" if missing else ""))


if __name__ == "__main__":
    main()
