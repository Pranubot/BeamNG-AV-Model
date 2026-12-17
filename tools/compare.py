"""Compare settings across several seeds: is a difference real or run-to-run noise?

    python -m tools.compare base_s0,base_s1 p3_s0,p3_s1               # training runs
    python -m tools.compare base_s0_test,base_s1_test p3_s0_test,p3_s1_test   # drive runs

Each argument is one setting: its runs (same settings, different --seed), comma
separated. A name is read from outputs/train/<name> (best epoch of metrics.csv:
validation path error, correction ratio) and/or outputs/drive/<name> (summary.json
and tools.maneuvers: routes arrived, completion, departures, turns completed).

Prints mean [min-max] per setting. The verdict compares each setting with the
first: "clear" if the two seed ranges do not overlap, "noise" if they do. The
README's p1/p2 lateral bias turned out to be run-to-run noise; this is the check.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys

import numpy as np

from tools.drive import RUN_ROOT, TRAIN_ROOT
from tools.maneuvers import score_run

# key, label, shown as a percentage
METRICS = [("val_path_l1", "val path error (m)", False),
           ("val_correction_ratio", "correction ratio", False),
           ("arrived", "routes arrived", True),
           ("mean_completion", "mean completion", True),
           ("lane_departures_per_km", "lane departures / km", False),
           ("left_done", "left turns completed", True),
           ("right_done", "right turns completed", True)]


def run_metrics(name: str) -> dict[str, float]:
    out: dict[str, float] = {}
    metrics_csv = TRAIN_ROOT / name / "metrics.csv"
    if metrics_csv.exists():
        with open(metrics_csv, newline="") as fh:
            rows = list(csv.DictReader(fh))
        if rows:
            best = min(rows, key=lambda r: float(r["val_score"]))  # the epoch best.pt was saved from
            for key in ("val_path_l1", "val_correction_ratio"):
                value = float(best.get(key) or "nan")
                if not math.isnan(value):
                    out[key] = value
    summary = RUN_ROOT / name / "summary.json"
    if summary.exists():
        agg = json.loads(summary.read_text(encoding="utf-8"))["aggregate"]
        out["arrived"] = agg["arrived"] / max(agg["routes"], 1)
        out["mean_completion"] = agg["mean_completion"]
        out["lane_departures_per_km"] = agg["lane_departures_per_km"]
        for cmd, m in score_run(RUN_ROOT / name).items():
            if cmd in ("left", "right") and m["started"]:
                out[f"{cmd}_done"] = m["completed"] / m["started"]
    if not out:
        raise SystemExit(f"no training run {TRAIN_ROOT / name} or drive run {RUN_ROOT / name}")
    return out


def verdict(base: list[float], other: list[float]) -> str:
    if len(base) < 2 or len(other) < 2:
        return "need 2+ seeds each"
    return "clear" if max(base) < min(other) or max(other) < min(base) else "noise"


def report(groups: list[list[str]]) -> str:
    values = [[run_metrics(n) for n in g] for g in groups]
    names = [g[0].rsplit("_s", 1)[0] if len(g) > 1 else g[0] for g in groups]  # base_s0,base_s1 -> base
    lines = []
    for key, label, pct in METRICS:
        per_group = [[m[key] for m in vs if key in m] for vs in values]
        if not any(per_group):
            continue
        fmt = (lambda v: f"{v:.0%}") if pct else (lambda v: f"{v:.3f}")
        cells = [f"{fmt(np.mean(v))} [{fmt(min(v))}-{fmt(max(v))}] (n={len(v)})" if v else "-" for v in per_group]
        verdicts = [verdict(per_group[0], v) if v and per_group[0] else "" for v in per_group[1:]]
        lines.append((label, cells, verdicts))
    head = ["", *names, *(f"{n} vs {names[0]}" for n in names[1:])]
    rows = [head] + [[label, *cells, *verdicts] for label, cells, verdicts in lines]
    widths = [max(len(r[i]) for r in rows) for i in range(len(head))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("groups", nargs="+", help="one setting per argument: run names, comma separated")
    a = p.parse_args()
    print(report([g.split(",") for g in a.groups]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
