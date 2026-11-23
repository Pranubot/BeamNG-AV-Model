"""Plan a ring route through an area's via points and plot it for review.

Offline: uses the level archive only. Writes routes/<area>_<ring>.json (dense
centerline the AI will be pointed along) and outputs/<area>_<ring>.png.

    python -m tools.plan_ring --area belasco_city --ring perimeter
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from avmap import config as cfg
from avmap.area import Area
from avmap.level import LevelArchive, points_in_polygon
from avmap.roadgraph import RoadGraph


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--area", default="belasco_city")
    p.add_argument("--ring", default="perimeter")
    p.add_argument("--margin", type=float, default=120.0, help="meters of road network to load around the area")
    p.add_argument("--spacing", type=float, default=2.0, help="meters between saved route points")
    return p.parse_args()


def reversals(xy: np.ndarray, max_turn_deg: float = 120.0) -> np.ndarray:
    # Indices where the path turns back on itself by more than max_turn_deg
    # between consecutive segments (out-and-back spikes, not corners).
    seg = np.diff(xy, axis=0)
    seg = seg / np.maximum(np.linalg.norm(seg, axis=1, keepdims=True), 1e-9)
    cos = (seg[1:] * seg[:-1]).sum(1)
    return np.nonzero(cos < np.cos(np.radians(max_turn_deg)))[0] + 1


def turn_count(xy: np.ndarray, spacing: float, min_angle_deg: float = 45.0, window: float = 30.0) -> int:
    # Count heading changes larger than min_angle_deg within `window` meters.
    # Expects evenly spaced points (Route.resampled).
    heading = np.unwrap(np.arctan2(*np.diff(xy, axis=0).T[::-1]))
    step = max(int(round(window / spacing)), 1)
    turns, i = 0, 0
    while i + step < len(heading):
        if abs(np.degrees(heading[i + step] - heading[i])) > min_angle_deg:
            turns += 1
            i += step
        else:
            i += 1
    return turns


def main() -> None:
    args = parse_args()
    area = Area.load(args.area)
    ring = area.rings[args.ring]
    lvl = LevelArchive(area.level)
    graph = RoadGraph(lvl.roads, bounds=area.bounds(args.margin))
    route = graph.route_through(list(ring.vias), closed=ring.closed)

    raw_seg = np.linalg.norm(np.diff(route.points[:, :2], axis=0), axis=1)
    jumps = np.nonzero(raw_seg > 6.0)[0]
    if len(jumps):
        print(f"  warning: {len(jumps)} gaps > 6 m in the route (bad junction joins?) at "
              f"{[tuple(route.points[i, :2].round(0)) for i in jumps[:5]]}")

    pts = route.resampled(args.spacing)
    rev = reversals(pts[:, :2])
    if len(rev):
        print(f"  warning: route doubles back at {len(rev)} points (a via snapped onto a side road?) at "
              f"{[tuple(pts[i, :2].round(0)) for i in rev[:5]]}")
    inside = float(points_in_polygon(pts[:, :2], area.geofence).mean())
    z = pts[:, 2]
    dist = np.arange(len(pts)) * args.spacing
    length = len(pts) * args.spacing
    roads = [r for r in dict.fromkeys(route.road_ids) if r != "junction"]
    print(f"{args.area}/{args.ring}: {length:.0f} m, {len(roads)} roads, "
          f"{turn_count(pts[:, :2], args.spacing)} turns >45deg, {inside:.0%} inside geofence, "
          f"z {z.min():.1f}..{z.max():.1f} m (range {np.ptp(z):.1f})")

    cfg.ROUTES_DIR.mkdir(exist_ok=True)
    out_route = cfg.ROUTES_DIR / f"{args.area}_{args.ring}.json"
    out_route.write_text(json.dumps({
        "area": args.area,
        "ring": args.ring,
        "level": area.level,
        "closed": ring.closed,
        "length_m": round(length, 1),
        "spacing_m": args.spacing,
        "vias": ring.vias.tolist(),
        "roads": roads,
        "source": "offline level graph (avmap.roadgraph); verify by driving",
        "points": pts.round(3).tolist(),  # x, y, z, road width
    }, indent=1), encoding="utf-8")

    # --- plot: top-down route + elevation profile ---
    fig = plt.figure(figsize=(12, 15), dpi=130)
    ax = fig.add_axes([0.05, 0.28, 0.9, 0.68])
    for tile in lvl.minimap():
        ax.imshow(tile.image, extent=tile.extent, origin="upper", alpha=0.5, zorder=0)
    for pid, road in graph.roads.items():
        ax.plot(road.xy[:, 0], road.xy[:, 1], color="#9aa7b4", lw=1.0, zorder=1)
    fence = np.vstack([area.geofence, area.geofence[:1]])
    ax.plot(fence[:, 0], fence[:, 1], "k--", lw=1.5, zorder=2, label="geofence")
    sc = ax.scatter(pts[:, 0], pts[:, 1], c=z, cmap="viridis", s=4, zorder=3)
    for k in range(0, len(pts) - 1, max(len(pts) // 30, 1)):
        p, q = pts[k, :2], pts[k + 1, :2]
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color="crimson", lw=1.2), zorder=4)
    ax.scatter(ring.vias[:, 0], ring.vias[:, 1], marker="X", s=70, c="crimson", zorder=5, label="vias")
    for i, v in enumerate(ring.vias):
        ax.text(v[0] + 8, v[1] + 8, str(i), color="crimson", weight="bold", zorder=6)
    ax.plot(*pts[0, :2], "o", ms=10, mfc="none", mec="crimson", mew=2, zorder=6, label="start")
    (xmin, ymin, xmax, ymax) = area.bounds(60)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    ax.set_title(f"{args.area} / {args.ring}: {length:.0f} m, {inside:.0%} inside geofence")
    fig.colorbar(sc, ax=ax, fraction=0.03, label="road z (m)")

    ax2 = fig.add_axes([0.07, 0.05, 0.86, 0.17])
    ax2.plot(dist, z, color="#2c7fb8")
    ax2.set_xlabel("distance along ring (m)")
    ax2.set_ylabel("road z (m)")
    ax2.grid(alpha=0.3)
    ax2.set_title("elevation profile (road centerline, from level data)")

    out_png = cfg.OUTPUT_DIR / f"{args.area}_{args.ring}.png"
    cfg.OUTPUT_DIR.mkdir(exist_ok=True)
    fig.savefig(out_png)
    print(f"  -> {out_route}\n  -> {out_png}")


if __name__ == "__main__":
    main()
