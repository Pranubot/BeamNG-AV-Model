"""Plan the stage-1 route set: directed routes per split, with junction commands.

    python -m tools.plan_routes                      # writes routes/stage1/, outputs/stage1_routes.png
    python -m tools.plan_routes --seed 7 --train 6 --val 2 --test 2

Each split (train / val / test) is a disjoint region from areas/<area>.json, and
its routes use only public two-way roads inside it (drivability >= 0.9, width
>= 6 m), so no road is shared across splits (corridor holdout). Candidate routes are shortest paths between random node
pairs (logged seed) that satisfy length and turn constraints; the set is chosen
greedily to cover the most distinct roads. Commands come from the planned path
at graph branch points (avmap.routeplan).

Output: routes/stage1/<split>_<nn>.json (PlannedRoute format + split, maneuvers,
roads) and routes/stage1/manifest.json. Every route must still be validated by
driving it (the offline graph approximates BeamNG's navgraph).
"""

from __future__ import annotations

import argparse
import json
from datetime import date

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from avmap import config as cfg
from avmap.area import Area
from avmap.level import LevelArchive
from avmap.roadgraph import RoadGraph
from avmap.routeplan import (assign_roads, directed_edge_lengths, generate_coverage_routes, generate_routes,
                             roads_in_region)

MANIFEST_VERSION = 1
SPLIT_COLORS = {"train": "#1f6f8b", "val": "#c77d1a", "test": "#8e3b8a"}
CMD_MARK = {"left": "<", "right": ">", "straight": "^"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--area", default="belasco_city")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--train", type=int, default=6)
    p.add_argument("--val", type=int, default=2)
    p.add_argument("--test", type=int, default=2)
    p.add_argument("--min-len", type=float, default=500.0, help="train routes")
    p.add_argument("--min-len-holdout", type=float, default=300.0, help="val/test routes (smaller networks)")
    p.add_argument("--min-drivability", type=float, default=0.9, help="public streets are 1.0")
    p.add_argument("--min-width", type=float, default=6.0, help="public streets are 8-15 m")
    p.add_argument("--max-len", type=float, default=1400.0)
    p.add_argument("--min-turns", type=int, default=2, help="train: left+right maneuvers (>= 2 needs both kinds)")
    p.add_argument("--min-turns-holdout", type=int, default=1, help="val/test (small corridor groups)")
    p.add_argument("--approach", type=float, default=30.0, help="command active this far before a junction (m)")
    p.add_argument("--exit", type=float, default=5.0, help="...and this far after it (m)")
    p.add_argument("--speed-kph", type=float, default=30.0)
    p.add_argument("--out", default=None, help="routes/<out> (default: stage1, or stage1_cov with --coverage)")
    p.add_argument("--coverage", type=float, default=None,
                   help="instead of --train/--val/--test counts, add routes per split until this fraction of the "
                        "directed street length is driven (e.g. 0.95); holdout routes then need no turn")
    p.add_argument("--max-routes", type=int, default=60, help="per split, --coverage mode")
    args = p.parse_args()
    args.out = args.out or ("stage1_cov" if args.coverage else "stage1")
    return args


def main() -> None:
    args = parse_args()
    area = Area.load(args.area)
    lvl = LevelArchive(area.level)
    rng = np.random.default_rng(args.seed)
    out_dir = cfg.ROUTES_DIR / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.json"):
        old.unlink()

    manifest = {"version": MANIFEST_VERSION, "created": date.today().isoformat(), "area": args.area,
                "level": area.level, "seed": args.seed, "params": vars(args), "routes": []}
    fig, ax = plt.subplots(figsize=(14, 14), dpi=90)
    for t in lvl.minimap():
        ax.imshow(t.image, extent=t.extent, origin="upper", alpha=0.4, zorder=0)

    # Coverage mode: every public road (one-way in its legal direction) goes to the
    # split holding most of it. Count mode keeps the original majority rule so the
    # validated stage1 set regenerates identically.
    assigned = (assign_roads(lvl.roads, area.splits, args.min_drivability, args.min_width, within=area.geofence)
                if args.coverage else None)
    for split in [s for s in ("train", "val", "test") if s in area.splits]:  # extra areas only have train
        n = getattr(args, split)
        poly = area.splits[split]
        roads = assigned[split] if assigned else roads_in_region(lvl.roads, poly, min_drivability=args.min_drivability,
                                                                 min_width=args.min_width)
        graph = RoadGraph(roads, min_drivability=args.min_drivability)
        min_len = args.min_len if split == "train" else args.min_len_holdout
        min_turns = args.min_turns if split == "train" else args.min_turns_holdout
        if args.coverage:
            min_turns = min(min_turns, 1) if split == "train" else 0  # covering every street needs short legs
            routes, got = generate_coverage_routes(graph, rng, args.coverage, min_len, args.max_len, min_turns,
                                                   approach_m=args.approach, exit_m=args.exit,
                                                   max_routes=args.max_routes)
            total = sum(directed_edge_lengths(graph).values())
            manifest.setdefault("coverage", {})[split] = {"directed_m": round(total, 1), "driven_m": round(got, 1),
                                                          "fraction": round(got / total, 4), "routes": len(routes)}
            print(f"{split}: {len(routes)} routes cover {got / total:.1%} of {total / 1000:.2f} km (both directions)")
            n = len(routes)
        else:
            routes = generate_routes(graph, rng, n, min_len, args.max_len, min_turns,
                                     approach_m=args.approach, exit_m=args.exit)
        ring = np.vstack([poly, poly[:1]])
        ax.plot(ring[:, 0], ring[:, 1], "--", color=SPLIT_COLORS[split], lw=1.4, zorder=1)
        for r in graph.roads.values():
            ax.plot(r.xy[:, 0], r.xy[:, 1], color="#9aa7b4", lw=0.8, zorder=1)
        if len(routes) < n:
            print(f"  warning: {split}: only {len(routes)} of {n} routes satisfy the constraints")
        for k, c in enumerate(routes, 1):
            rid = f"{split}_{k:02d}"
            cmds = [m.command for m in c.maneuvers]
            doc = {
                "route_id": rid, "split": split, "level": area.level, "area": args.area, "closed": False,
                "manifest_version": MANIFEST_VERSION, "seed": args.seed,
                "length_m": round(c.length, 1), "spacing_m": 2.0, "speed_kph": args.speed_kph,
                "start": c.points[0, :3].round(2).tolist(), "destination": c.points[-1, :3].round(2).tolist(),
                "roads": sorted(c.roads), "maneuvers": [m.to_dict() for m in c.maneuvers],
                "source": "offline level graph (avmap.routeplan); validate by driving",
                "points": c.points.round(3).tolist(),
            }
            (out_dir / f"{rid}.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
            manifest["routes"].append({"route_id": rid, "split": split, "length_m": doc["length_m"],
                                       "maneuvers": {m: cmds.count(m) for m in ("left", "right", "straight")},
                                       "roads": len(c.roads)})
            p = c.points
            ax.plot(p[:, 0], p[:, 1], color=SPLIT_COLORS[split], lw=2.2, alpha=0.85, zorder=3)
            ax.plot(*p[0, :2], "o", color=SPLIT_COLORS[split], ms=7, zorder=5)
            ax.annotate(rid, p[0, :2], xytext=(5, 5), textcoords="offset points", fontsize=8, zorder=6,
                        color=SPLIT_COLORS[split], weight="bold")
            s = np.arange(len(p)) * 2.0
            for m in c.maneuvers:
                xy = [np.interp(m.junction_m, s, p[:, j]) for j in (0, 1)]
                ax.plot(*xy, CMD_MARK[m.command], color="black", ms=5, zorder=6)
            print(f"{rid}: {c.length:6.0f} m, {len(c.roads):2d} roads, "
                  f"L{cmds.count('left')} R{cmds.count('right')} S{cmds.count('straight')}")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    allp = np.vstack(list(area.splits.values()))
    (x0, y0), (x1, y1) = allp.min(0) - 40, allp.max(0) + 40
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    ax.set_title(f"stage-1 routes (seed {args.seed}); markers at junctions: < left, > right, ^ straight")
    cfg.OUTPUT_DIR.mkdir(exist_ok=True)
    fig.savefig(cfg.OUTPUT_DIR / f"{args.out}_routes.png", bbox_inches="tight")
    print(f"-> {out_dir}, {cfg.OUTPUT_DIR / f"{args.out}_routes.png"}")


if __name__ == "__main__":
    main()
