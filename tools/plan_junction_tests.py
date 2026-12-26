"""One short test drive per distinct junction approach of a route set's split.

    python -m tools.plan_junction_tests                       # stage1_cov test -> routes/junction_test
    python -m tools.drive --route-set junction_test --routes test --model p1

The full test routes repeat junctions (test_03/05/08 all fail at the same one)
and a failure hides every junction behind it. Here each approach (same place,
direction and command) is driven once, from BEFORE_M ahead of it to AFTER_M past it.

Train turns only, with room for a swerve on the approach (tools.collect --route-set junction_train):
    python -m tools.plan_junction_tests --split train --commands left right --before-m 110

Swerves right before a left turn (short approach, and road after it so that the recovery counts):
    python -m tools.plan_junction_tests --split train --commands left --before-m 66 --after-m 70 --out junction_late
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from avmap import config as cfg

BEFORE_M, AFTER_M = 70.0, 45.0  # arrival counts 15 m before the end
SAME_PLACE_M = 20.0
SAME_HEADING = np.radians(40)


def approach(route: dict, m: dict) -> tuple[np.ndarray, float]:
    # (junction position, heading ~20 m before it)
    p, k = np.asarray(route["points"])[:, :2], int(round(m["junction_m"] / route["spacing_m"]))
    k = min(k, len(p) - 1)
    a, b = p[max(k - 14, 0)], p[max(k - 7, 1)]
    return p[k], float(np.arctan2(b[1] - a[1], b[0] - a[0]))


def distinct_junctions(routes: list[dict], before_m: float = BEFORE_M) -> list[tuple[dict, dict]]:
    # First route through each approach that leaves the most road before it.
    kept: list[tuple[dict, dict, np.ndarray, float]] = []
    every = [(r, m) for r in routes for m in r["maneuvers"]]
    for r, m in sorted(every, key=lambda x: -min(x[1]["junction_m"], before_m)):
        pos, head = approach(r, m)
        if not any(k[1]["command"] == m["command"] and np.linalg.norm(k[2] - pos) < SAME_PLACE_M
                   and abs((k[3] - head + np.pi) % (2 * np.pi) - np.pi) < SAME_HEADING for k in kept):
            kept.append((r, m, pos, head))
    return [(r, m) for r, m, _, _ in kept]


def cut(route: dict, m: dict, route_id: str, before_m: float = BEFORE_M, after_m: float = AFTER_M) -> dict:
    # The stretch around one junction as a route of its own.
    sp = route["spacing_m"]
    i0 = max(int((m["junction_m"] - before_m) / sp), 0)
    i1 = min(int((m["junction_m"] + after_m) / sp) + 1, len(route["points"]))
    off, length = i0 * sp, (i1 - i0 - 1) * sp
    mans = [{**x, "junction_m": x["junction_m"] - off, "start_m": max(x["start_m"] - off, 0.0),
             "end_m": min(x["end_m"] - off, length)}
            for x in route["maneuvers"] if off < x["junction_m"] < off + length]
    out = {**route, "route_id": route_id, "points": route["points"][i0:i1], "length_m": length, "maneuvers": mans,
           "start": route["points"][i0][:3], "destination": route["points"][i1 - 1][:3],
           "cut_from": {"route_id": route["route_id"], "start_m": off, "command": m["command"]}}
    if "right_edge_m" in route:
        out["right_edge_m"] = route["right_edge_m"][i0:i1]
    if "ai_lateral_m" in route:
        out["ai_lateral_m"] = route["ai_lateral_m"][i0:i1]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--route-set", default="stage1_cov")
    p.add_argument("--split", default="test")
    p.add_argument("--out", default=None, help="default: junction_<split>")
    p.add_argument("--before-m", type=float, default=BEFORE_M, help="road before the junction")
    p.add_argument("--after-m", type=float, default=AFTER_M, help="road after it")
    p.add_argument("--commands", nargs="+", default=["left", "right", "straight"])
    a = p.parse_args()
    src, dst = cfg.ROUTES_DIR / a.route_set, cfg.ROUTES_DIR / (a.out or f"junction_{a.split}")
    man = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    routes = [json.loads((src / f"{r['route_id']}.json").read_text(encoding="utf-8")) for r in man["routes"]
              if r["split"] == a.split]
    wanted = [x for x in distinct_junctions(routes, a.before_m) if x[1]["command"] in a.commands]
    found = sorted(wanted, key=lambda x: ("left", "right", "straight").index(x[1]["command"]))
    dst.mkdir(parents=True, exist_ok=True)
    rows, count = [], {}
    for r, m in found:
        count[m["command"]] = count.get(m["command"], 0) + 1
        doc = cut(r, m, f"{m['command']}_{count[m['command']]:02d}", a.before_m, a.after_m)
        (dst / f"{doc['route_id']}.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
        rows.append({"route_id": doc["route_id"], "split": a.split, "length_m": doc["length_m"],
                     "cut_from": doc["cut_from"]})
        print(f"{doc['route_id']:12s} from {r['route_id']} at {m['junction_m']:.0f} m, {doc['length_m']:.0f} m")
    (dst / "manifest.json").write_text(json.dumps({"version": 1, "source": a.route_set, "routes": rows}, indent=1),
                                       encoding="utf-8")
    print(count)


if __name__ == "__main__":
    main()
