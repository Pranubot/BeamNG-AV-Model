"""Score closed-loop drives in metres against the game AI's own drive of the same road.

    python -m tools.score_drives dag1s_a_junctions turn_a_junctions --reference data/stage1/cov1

Pass/fail hides a lot: a turn that is 4.5 m inside passes or fails by a tenth
of a second. For every run under outputs/drive this prints, relative to where
the AI drove at the same place:
  drift  median offset to the LEFT of the AI on plain road (more than PLAIN_M from any junction)
  off    median distance from the AI on the same road, whichever side: a car that wanders both ways
         has no drift but is still off its line
  cut    how much further inside the corner the car went than the AI, per turn (largest gap within
         TURN_M of the junction). A drive that ended in the turn gives a lower bound, marked ">".
  missed turns the drive ended in without cutting in (under MISSED_M): the car went straight on or wide.
         They are left out of the cut figures, where they would look like perfect turns.
  finished / clean  routes that arrived, and those of them that cut no corner by more than CLEAN_CUT_M.
         The "ai" rules do not end a drive for cutting a corner, so a pass alone does not mean good turns.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from avmap import config as cfg

PLAIN_M, TURN_M, START_M = 30.0, 15.0, 30.0
MISSED_M = 1.0
CLEAN_CUT_M = 3.0  # as far as the "ai" rules let a car sit left of the AI's line (closedloop.AI_OFF_M)
TURN_SIGN = {"left": 1.0, "right": -1.0}  # inside of the corner = left (+) / right (-) of the line


def gap_left(progress: np.ndarray, lateral: np.ndarray, ref_progress: np.ndarray, ref_lateral: np.ndarray) -> np.ndarray:
    # Metres left of the reference drive at the same progress (lateral is positive to the right).
    return np.interp(progress, ref_progress, ref_lateral, left=np.nan, right=np.nan) - lateral


def per_step(progress: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Mean value at each progress. Progress comes in 2 m route steps, and in a turn the car moves
    # sideways within one step: comparing single frames there showed the AI 0.8 m off its own line.
    steps, at = np.unique(progress, return_inverse=True)
    return steps, np.bincount(at, values) / np.bincount(at)


def plain_road(progress: np.ndarray, maneuvers: list[dict]) -> np.ndarray:
    far = progress > START_M
    for m in maneuvers:
        far &= np.abs(progress - m["junction_m"]) > PLAIN_M
    return far


def corner_cuts(progress: np.ndarray, gap: np.ndarray, maneuvers: list[dict]) -> list[dict]:
    out = []
    progress, gap = per_step(progress, gap)
    for m in maneuvers:
        near = np.abs(progress - m["junction_m"]) <= TURN_M
        if m["command"] not in TURN_SIGN or not near.any() or progress.max() < m["junction_m"] - 5.0:
            continue
        inside = TURN_SIGN[m["command"]] * gap[near]
        if np.isfinite(inside).any():
            cut, complete = float(np.nanmax(inside)), bool(progress.max() >= m["junction_m"] + TURN_M)
            out.append({"command": m["command"], "junction_m": m["junction_m"], "cut_m": cut, "complete": complete,
                        "missed": not complete and cut < MISSED_M})
    return out


def reference(run: Path, route: dict) -> tuple[np.ndarray, np.ndarray] | None:
    src = route.get("cut_from") or {"route_id": route["route_id"], "start_m": 0.0}
    hits = sorted((run / "episodes").glob(f"*_{src['route_id']}_r0/telemetry.parquet"))
    if not hits:
        return None
    t = pd.read_parquet(hits[0], columns=["progress_m", "lateral_m"]).sort_values("progress_m")
    return per_step(t["progress_m"].to_numpy() - src["start_m"], t["lateral_m"].to_numpy())


def score_run(folder: Path, ref_run: Path) -> tuple[np.ndarray, list[dict]]:
    # (gaps on plain road, one row per turn)
    route_set = json.loads((folder / "summary.json").read_text(encoding="utf-8")).get("route_set", "stage1_cov")
    gaps, cuts = [], []
    for f in sorted(folder.glob("*.jsonl")):
        route = json.loads((cfg.ROUTES_DIR / route_set / f"{f.stem}.json").read_text(encoding="utf-8"))
        ref = reference(ref_run, route)
        if ref is None:
            continue
        rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]
        s, lat = np.array([r["progress_m"] for r in rows]), np.array([r["lateral_m"] for r in rows])
        gap = gap_left(s, lat, *ref)
        gaps.append(gap[plain_road(s, route["maneuvers"]) & np.isfinite(gap)])
        cuts += [{"route_id": f.stem, **c} for c in corner_cuts(s, gap, route["maneuvers"])]
    return np.concatenate(gaps) if gaps else np.zeros(0), cuts


def finished_and_clean(routes: list[dict], cuts: list[dict]) -> tuple[int, int]:
    # routes: the entries of a run's summary.json; cuts: one row per turn with its route_id
    cut_too_far = {c["route_id"] for c in cuts if c["cut_m"] > CLEAN_CUT_M}
    done = [r["route_id"] for r in routes if r["termination"] == "arrived"]
    return len(done), sum(r not in cut_too_far for r in done)


def drift_text(gaps) -> str:
    if not len(gaps):
        return "n/a"
    return f"{np.median(gaps):+.2f} m left, off {np.median(np.abs(gaps)):.2f} m (n={len(gaps)})"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="names under outputs/drive, or paths")
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--per-turn", action="store_true")
    a = p.parse_args()
    for name in a.runs:
        folder = Path(name) if Path(name).is_dir() else cfg.OUTPUT_DIR / "drive" / name
        gaps, cuts = score_run(folder, a.reference)
        drift = drift_text(gaps)
        routes = json.loads((folder / "summary.json").read_text(encoding="utf-8"))["routes"]
        done, clean = finished_and_clean(routes, cuts)
        turns = []
        for c in ("left", "right"):
            v = [x["cut_m"] for x in cuts if x["command"] == c and not x["missed"]]
            missed = sum(x["missed"] for x in cuts if x["command"] == c)
            if v or missed:
                turns.append((f"{c} cut mean {np.mean(v):.2f} worst {max(v):.2f} m (n={len(v)})" if v else f"{c} cut n/a")
                             + (f", MISSED {missed}" if missed else ""))
        print(f"{folder.name:22s} finished {done}/{len(routes)}, clean {clean} | drift {drift} | " + " | ".join(turns))
        if a.per_turn:
            print("   " + "  ".join(f"{x['route_id']}@{x['junction_m']:.0f} "
                                     + ("missed" if x["missed"] else f"{'' if x['complete'] else '>'}{x['cut_m']:.1f}")
                                     for x in cuts))


if __name__ == "__main__":
    main()
