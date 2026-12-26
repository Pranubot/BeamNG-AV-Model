"""Re-judge swerves the collector called failed, against a normal drive of the same road.

    python -m tools.rejudge_recoveries data/stage1/turn_late --reference data/stage1/cov1

tools.collect calls a recovery good once the car is within 0.5 m of its lane
target for 1 s, inside 8 s. The game's AI itself leaves that line by 2-4 m in
every turn, so swerves right before a left turn came out as "timeout" or
"episode_end" although the car was back on the AI's usual line by the corner.
Here a recovery counts when the car comes back to within TOL_M of where the
reference drive was at the same place, for HOLD_M of road. Only episodes on
routes cut by tools.plan_junction_tests (they name their source route) and only
"recovery_failed" is ever lifted; telemetry.jsonl keeps the original rows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from avmap import config as cfg
from avmap.episode import primary_keep

TOL_M, HOLD_M = 0.5, 10.0
OUTCOME = "recovered_to_reference"


def back_on_line(progress: np.ndarray, gap: np.ndarray) -> bool:
    # True once |gap| stays within TOL_M over HOLD_M of road.
    since = None
    for s, g in zip(progress, np.abs(gap)):
        if not g <= TOL_M:  # also NaN: outside the reference drive
            since = None
        elif since is None:
            since = s
        elif s - since >= HOLD_M:
            return True
    return False


def rejudge(tel: pd.DataFrame, events: list[dict], ref_progress: np.ndarray, ref_lateral: np.ndarray
            ) -> tuple[pd.DataFrame, list[dict]]:
    # tel sorted by frame; ref_progress in the episode's own route metres. Inputs are not modified.
    tel, events = tel.copy(), [dict(e) for e in events]
    s = tel["progress_m"].to_numpy(float)
    gap = tel["lateral_m"].to_numpy(float) - np.interp(s, ref_progress, ref_lateral, left=np.nan, right=np.nan)
    frame, pid = tel["frame"].to_numpy(), tel["perturbation_id"].to_numpy(float)
    reasons = [list(r) for r in tel["exclusion_reasons"]]
    for i, e in enumerate(events):
        if e["outcome"] not in ("timeout", "episode_end") or e["end_frame"] is None:
            continue
        until = events[i + 1]["start_frame"] if i + 1 < len(events) else np.inf
        after = (frame > e["end_frame"]) & (frame < until)
        if not back_on_line(s[after], gap[after]):
            continue
        e["outcome"] = OUTCOME
        for k in np.flatnonzero(pid == e["pid"]):
            reasons[k] = [r for r in reasons[k] if r != "recovery_failed"]
    tel["exclusion_reasons"] = reasons
    tel["label_valid"] = [not r for r in reasons]
    tel["keep"] = [primary_keep(r) for r in reasons]
    return tel, events


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--reference", type=Path, required=True, help="run with a clean drive of each source route")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    lifted = failed = gained = 0
    for ep in sorted(f.parent for run in a.runs for f in (run / "episodes").glob("*/telemetry.parquet")):
        meta = json.loads((ep / "meta.json").read_text(encoding="utf-8"))
        src = json.loads((cfg.ROUTES_DIR / meta["route_set"] / f"{meta['route_id']}.json")
                         .read_text(encoding="utf-8")).get("cut_from")
        if src is None:
            raise SystemExit(f"{ep}: {meta['route_id']} is not cut from another route")
        ref = next(iter(sorted((a.reference / "episodes").glob(f"*_{src['route_id']}_r0/telemetry.parquet"))), None)
        if ref is None:
            print(f"{ep.name}: no reference drive of {src['route_id']}, left as it is")
            continue
        r = pd.read_parquet(ref, columns=["progress_m", "lateral_m"]).sort_values("progress_m")
        old = pd.read_parquet(ep / "telemetry.parquet").sort_values("frame").reset_index(drop=True)
        events = meta["perturbation"]["events"]
        new, judged = rejudge(old, events, r["progress_m"].to_numpy() - src["start_m"], r["lateral_m"].to_numpy())
        n = sum(x["outcome"] == OUTCOME and y["outcome"] != OUTCOME for x, y in zip(judged, events))
        lifted, gained = lifted + n, gained + int(new["label_valid"].sum() - old["label_valid"].sum())
        failed += sum(x["outcome"] in ("timeout", "episode_end") for x in judged)
        if n and not a.dry_run:
            tmp = ep / "telemetry.parquet.tmp"
            new.to_parquet(tmp)
            tmp.replace(ep / "telemetry.parquet")
            meta["perturbation"]["events"] = judged
            meta["label_valid_frames"] = int(new["label_valid"].sum())
            (ep / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{lifted} recoveries accepted, {failed} still failed, {gained} more valid frames")


if __name__ == "__main__":
    main()
