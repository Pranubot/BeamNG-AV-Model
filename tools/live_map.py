"""Live minimap for a running data collection (tools.collect), in its own window.

    python -m tools.live_map                  # follows the newest run under data/stage1
    python -m tools.live_map --run cov1

Read-only: it tails the episode's telemetry.jsonl, so it can be started, closed
and restarted at any time without touching the collection. Follows each new
episode as the collector moves to the next route. q or Esc closes it.
(tools.drive shows the same map itself.)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from avmap import config as cfg
from avmap.level import LevelArchive
from avmap.livemap import LiveMap
from avmap.route import PlannedRoute
from avmap.routeplan import Maneuver

STAGE1 = cfg.REPO_ROOT / "data" / "stage1"
WINDOW = "AV live map (collection)"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default=None, help="data/stage1/<run> (default: the most recently written)")
    p.add_argument("--route-set", default="stage1_cov")
    p.add_argument("--hz", type=float, default=5.0, help="redraw rate")
    return p.parse_args()


def newest(dirs) -> Path | None:
    dirs = [d for d in dirs if d.is_dir()]
    return max(dirs, key=lambda d: d.stat().st_mtime) if dirs else None


def last_line(path: Path) -> dict | None:
    try:
        with path.open("rb") as fh:
            fh.seek(0, 2)
            fh.seek(max(fh.tell() - 16384, 0))
            lines = fh.read().splitlines()
    except OSError:
        return None
    for raw in reversed(lines):  # the newest line may still be half written
        try:
            return json.loads(raw)
        except ValueError:
            continue
    return None


def open_map(rec: dict, route_set: str, tiles, path: Path) -> LiveMap:
    route = PlannedRoute.load(f"{route_set}/{rec['route_id']}")
    lm = LiveMap(route, tiles, f"{rec['route_id']} ({rec.get('split', '?')})",
                 [Maneuver(**m) for m in route.raw.get("maneuvers", [])], window=WINDOW)
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines()[:-1]:  # trail so far
        try:
            r = json.loads(line)
        except ValueError:
            continue
        pt = tuple(int(v) for v in lm.to_px([r["pos_x"], r["pos_y"]])[0])
        if not lm.trail or lm.trail[-1] != pt:
            lm.trail.append(pt)
    return lm


def main() -> int:
    args = parse_args()
    run = STAGE1 / args.run if args.run else newest(STAGE1.glob("*"))
    if run is None or not run.exists():
        raise SystemExit(f"no collection run under {STAGE1}")
    print(f"following {run} (q / Esc to close)")
    tiles = LevelArchive().minimap()
    lm, episode, last_frame = None, None, -1
    while True:
        ep = newest((run / "episodes").glob("*"))
        tel = ep / "telemetry.jsonl" if ep else None
        rec = last_line(tel) if tel and tel.exists() else None
        if rec is not None:
            if ep != episode:
                if lm is not None:
                    lm.close()
                lm, episode = open_map(rec, args.route_set, tiles, tel), ep
            if rec["frame"] != last_frame or lm._shown is False:
                last_frame = rec["frame"]
                phase = rec.get("phase", "clean")
                extra = f"lane err {abs(rec['lateral_m'] - rec['lane_target_m']):.2f} m"
                if phase != "clean":
                    extra += f"   {phase.upper()}"
                lm.update([rec["pos_x"], rec["pos_y"]], [rec["dir_x"], rec["dir_y"]], command=rec["command"],
                          speed=rec["speed"], progress=rec["progress_m"], extra=extra)
        key = cv2.waitKey(max(int(1000 / args.hz), 1)) & 0xFF
        if key in (ord("q"), 27):
            break
        if lm is not None and lm._shown and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break  # window closed with the X
        if rec is None:
            time.sleep(0.2)
    if lm is not None:
        lm.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
