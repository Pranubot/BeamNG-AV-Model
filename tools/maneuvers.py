"""Per-maneuver scores for closed-loop drive runs (tools.drive): how each kind of
command went, not only the route totals in summary.json.

    python -m tools.maneuvers p1_test                 # one run
    python -m tools.maneuvers base_test p3_test       # side by side

From each run's per-frame logs (outputs/drive/<run>/<route>.jsonl), per command:
  completed   turns / crossings driven through, of those started (a command
              stretch counts as completed if the drive continued past it)
  lane error  mean and 95th percentile of |lateral - lane target| (m)
  distance    metres driven under the command
  failures    routes whose drive ended during that command, by termination
Writes outputs/drive/<run>/maneuvers.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np

from avtrain.data import COMMANDS
from tools.drive import RUN_ROOT


def score_run(run_dir: Path) -> dict:
    report = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    started, completed = Counter(), Counter()
    lane_err = {c: [] for c in COMMANDS}
    dist = Counter()
    failures = {c: Counter() for c in COMMANDS}
    for route in report["routes"]:
        log = run_dir / f"{route['route_id']}.jsonl"
        if not log.exists():  # the route errored before driving
            continue
        frames = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not frames:
            continue
        arrived = route.get("termination") == "arrived"
        stretches = [(cmd, list(g)) for cmd, g in groupby(frames, key=lambda f: f["command"])]
        for i, (cmd, fs) in enumerate(stretches):
            if cmd != "follow_lane":
                started[cmd] += 1
                completed[cmd] += int(arrived or i < len(stretches) - 1)
            lane_err[cmd] += [abs(f["lateral_m"] - f["lane_target_m"]) for f in fs]
        progress = np.array([f["progress_m"] for f in frames])
        for f, step in zip(frames[1:], np.diff(progress)):
            dist[f["command"]] += max(float(step), 0.0)
        if not arrived:
            failures[frames[-1]["command"]][route.get("termination", "?")] += 1

    out = {}
    for c in COMMANDS:
        err = np.array(lane_err[c])
        out[c] = {"started": started[c], "completed": completed[c],
                  "lane_error_mean_m": round(float(err.mean()), 3) if err.size else None,
                  "lane_error_p95_m": round(float(np.percentile(err, 95)), 3) if err.size else None,
                  "distance_m": round(dist[c], 1), "failures": dict(failures[c])}
    return out


def table(runs: dict[str, dict]) -> str:
    names = list(runs)
    rows = [("", names)]
    for c in COMMANDS:
        rows.append((c, [""] * len(names)))
        if c != "follow_lane":
            rows.append(("  completed", [f"{r[c]['completed']}/{r[c]['started']}"
                                         + (f" ({r[c]['completed'] / r[c]['started']:.0%})" if r[c]["started"] else "")
                                         for r in runs.values()]))
        rows.append(("  lane error mean / p95 (m)",
                     [f"{r[c]['lane_error_mean_m']:.2f} / {r[c]['lane_error_p95_m']:.2f}"
                      if r[c]["lane_error_mean_m"] is not None else "-" for r in runs.values()]))
        rows.append(("  failures", [", ".join(f"{n} {t}" for t, n in r[c]["failures"].items()) or "none"
                                    for r in runs.values()]))
    w0 = max(len(label) for label, _ in rows)
    widths = [max(len(n), *(len(cells[i]) for _, cells in rows)) for i, n in enumerate(names)]
    return "\n".join(label.ljust(w0) + "  " + "  ".join(cell.ljust(w) for cell, w in zip(cells, widths))
                     for label, cells in rows)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="drive run names under outputs/drive/ (or paths)")
    a = p.parse_args()
    runs = {}
    for name in a.runs:
        run_dir = Path(name) if Path(name).is_dir() else RUN_ROOT / name
        if not (run_dir / "summary.json").exists():
            raise SystemExit(f"no drive run at {run_dir} (tools.drive writes outputs/drive/<run>/summary.json)")
        runs[run_dir.name] = score_run(run_dir)
        (run_dir / "maneuvers.json").write_text(json.dumps(runs[run_dir.name], indent=2), encoding="utf-8")
    print(table(runs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
