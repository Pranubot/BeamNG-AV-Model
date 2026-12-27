"""Add the real right road edge to planned routes (avmap.roadedge).

    python -m tools.add_road_edges stage1_cov

Writes "right_edge_m" (per point, metres from the centre line) into each route
file. tools.drive uses it as the road edge for "left_road" and lane departures;
points, widths and lane targets are unchanged, so recorded data still matches.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from avmap import config as cfg
from avmap.level import LevelArchive
from avmap.roadedge import right_edge


# Where the level's lane data stops short of the real road (a street with parking on the right):
# route: (from m, to m, kerb m right of the centre line), measured on 2026-12-27 from the
# recorded depth pictures of cov1. The edge is set KERB_ROOM_M inside the kerb, which is what
# the lane data gives on the streets it has right.
MEASURED_KERBS = {
    "stage1_cov/val_01": [(0, 70, 8.0)],
    "stage1_cov/val_02": [(294, 352, 7.9)],
    "stage1_cov/val_03": [(0, 60, 8.0)],
    "stage1_cov/val_04": [(0, 30, 6.4), (250, 310, 7.9)],
}
KERB_ROOM_M = 0.5


def with_measured_kerbs(edge: np.ndarray, route: str, spacing: float) -> np.ndarray:
    out, at = np.array(edge, dtype=np.float64), np.arange(len(edge)) * spacing
    for start, end, kerb in MEASURED_KERBS.get(route, ()):
        here = (at >= start) & (at <= end)
        out[here] = np.maximum(out[here], kerb - KERB_ROOM_M)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("route_sets", nargs="+")
    args = p.parse_args()
    levels: dict[str, list] = {}
    for route_set in args.route_sets:
        for path in sorted((cfg.ROUTES_DIR / route_set).glob("*.json")):
            if path.name == "manifest.json":
                continue
            raw = json.loads(path.read_text(encoding="utf-8"))
            if raw["level"] not in levels:
                levels[raw["level"]] = LevelArchive(raw["level"], cfg.BNG_HOME).roads
            pts = np.asarray(raw["points"], dtype=np.float64)
            edge = right_edge(pts, levels[raw["level"]])
            edge = with_measured_kerbs(edge, f"{route_set}/{path.stem}", raw["spacing_m"])
            half = pts[:, 3] / 2.0
            raw["right_edge_m"] = [round(float(e), 3) for e in edge]
            path.write_text(json.dumps(raw, indent=1), encoding="utf-8")
            wider = edge > half + 0.5
            print(f"{path.stem}: {wider.mean():4.0%} of points wider; median edge {np.median(edge):.1f} m "
                  f"(own half width {np.median(half):.1f} m), first 40 m: {half[:20].min():.1f} -> {edge[:20].min():.1f} m")


if __name__ == "__main__":
    main()
