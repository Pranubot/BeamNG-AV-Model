"""Top-down plot of the drivable road network around the chosen operating area.

Works offline from the level archive -- the simulator does not need to run.

    python -m tools.plot_area
    python -m tools.plot_area --zones "Downtown Belasco" Chinatown --margin 250
    python -m tools.plot_area --all-zones          # label every named zone in view
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from avmap import config as cfg
from avmap.level import LevelArchive


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zones", nargs="+", default=list(cfg.AREA_ZONES), help="zones that define the area")
    p.add_argument("--margin", type=float, default=150.0, help="meters of context around the area")
    p.add_argument("--all-zones", action="store_true", help="outline every named zone in view")
    p.add_argument("--out", default=None, help="output PNG (default outputs/area_<zones>.png)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    lvl = LevelArchive()
    area = lvl.zones_named(*args.zones)

    pts = np.concatenate([z.vertices[:, :2] for z in area])
    (xmin, ymin), (xmax, ymax) = pts.min(0) - args.margin, pts.max(0) + args.margin

    fig, ax = plt.subplots(figsize=(12, 12 * (ymax - ymin) / (xmax - xmin)), dpi=150)
    for tile in lvl.minimap():
        ax.imshow(tile.image, extent=tile.extent, origin="upper", alpha=0.55, zorder=0)

    in_view = 0
    for road in lvl.roads:
        xy = road.xy
        if not ((xy[:, 0] > xmin) & (xy[:, 0] < xmax) & (xy[:, 1] > ymin) & (xy[:, 1] < ymax)).any():
            continue
        in_view += 1
        inside = np.zeros(len(xy), dtype=bool)
        for z in area:
            inside |= z.contains(xy)
        color = "#d62728" if inside.any() else "#1f77b4"
        ax.plot(xy[:, 0], xy[:, 1], color=color, lw=1.2 if road.one_way else 1.8, zorder=2)
        if road.one_way:
            # Arrow at the middle node shows the legal direction.
            i = len(xy) // 2
            d = xy[min(i + 1, len(xy) - 1)] - xy[max(i - 1, 0)]
            if road.flip_direction:
                d = -d
            ax.annotate("", xy=xy[i] + 0.01 * d, xytext=xy[i],
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=0.8), zorder=3)

    zones = lvl.zones if args.all_zones else area
    for z in zones:
        poly = np.vstack([z.vertices[:, :2], z.vertices[:1, :2]])
        if not ((poly[:, 0] > xmin) & (poly[:, 0] < xmax) & (poly[:, 1] > ymin) & (poly[:, 1] < ymax)).any():
            continue
        is_area = z in area
        ax.plot(poly[:, 0], poly[:, 1], ls="-" if is_area else "--",
                color="black" if is_area else "dimgray", lw=2.0 if is_area else 0.8, zorder=4)
        cx, cy = z.vertices[:, :2].mean(0)
        ax.text(cx, cy, z.name, ha="center", va="center", fontsize=9 if is_area else 7,
                weight="bold" if is_area else "normal", zorder=5,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7, lw=0), clip_on=True)

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    ax.set_xlabel("world x (m)")
    ax.set_ylabel("world y (m)")
    ax.set_title(f"{lvl.level}: drivable roads around {', '.join(args.zones)} "
                 f"(red = touches area, arrows = one-way)")

    cfg.OUTPUT_DIR.mkdir(exist_ok=True)
    out = args.out or cfg.OUTPUT_DIR / f"area_{'_'.join(z.replace(' ', '') for z in args.zones)}.png"
    fig.savefig(out, bbox_inches="tight")
    print(f"{in_view} drivable roads in view -> {out}")


if __name__ == "__main__":
    main()
