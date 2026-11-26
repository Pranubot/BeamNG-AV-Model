"""Check a stage-1 collection run: shards vs telemetry, timing, validity, commands.

    python -m tools.check_episodes                    # newest run in data/stage1
    python -m tools.check_episodes data/stage1/<run>

Per episode: every telemetry frame has exactly one shard sample (png, depth.png,
json) in frame order and the sampled images decode; sim_step advances by exactly
steps_per_frame; the exclusion-reason breakdown; frames per command and whether
every planned junction produced its command; lane offset and speed. Exit 1 on
any hard failure (missing/out-of-order samples, irregular steps, undecodable data).
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import sys
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from avmap import config as cfg
from avmap.routeplan import Maneuver, command_at

log = logging.getLogger("check_episodes")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", nargs="?", default=None)
    p.add_argument("--decode-samples", type=int, default=5, help="images decoded per episode")
    return p.parse_args()


def shard_index(shard_dir: Path) -> tuple[list[str], dict[str, set[str]]]:
    # Ordered sample keys and the extensions present for each.
    order: list[str] = []
    exts: dict[str, set[str]] = {}
    for shard in sorted(shard_dir.glob("*.tar")):
        with tarfile.open(shard) as tf:
            for name in tf.getnames():
                key, ext = name.split(".", 1)
                if key not in exts:
                    order.append(key)
                    exts[key] = set()
                exts[key].add(ext)
    return order, exts


def read_member(shard_dir: Path, name: str) -> bytes:
    for shard in sorted(shard_dir.glob("*.tar")):
        with tarfile.open(shard) as tf:
            try:
                return tf.extractfile(name).read()
            except KeyError:
                continue
    raise KeyError(name)


def check_episode(ep_dir: Path, n_decode: int) -> tuple[list[str], dict]:
    errors: list[str] = []
    meta = json.loads((ep_dir / "meta.json").read_text(encoding="utf-8"))
    tel = pd.read_parquet(ep_dir / "telemetry.parquet") if (ep_dir / "telemetry.parquet").exists() else pd.DataFrame()
    eid = meta["episode_id"]
    stats = {"episode": eid, "split": meta["split"], "termination": meta["termination"], "frames": len(tel)}
    if tel.empty:
        return [f"{eid}: no frames ({meta['termination']})"], stats

    order, exts = shard_index(ep_dir / "shards")
    expected = [f"{eid}/{f:06d}" for f in tel.loc[tel["missing"].map(len) == 0, "frame"]]
    if order != expected:
        missing = sorted(set(expected) - set(order))
        extra = sorted(set(order) - set(expected))
        errors.append(f"{eid}: shard samples != telemetry (missing {len(missing)}, extra {len(extra)}, "
                      f"order ok: {sorted(order) == order})")
    incomplete = [k for k, e in exts.items() if e != {"png", "depth.png", "json"}]
    if incomplete:
        errors.append(f"{eid}: {len(incomplete)} samples missing png/depth/json (first {incomplete[:3]})")

    steps = np.diff(tel["sim_step"].to_numpy())
    spf = meta["sim"]["steps_per_second"] // meta["sim"]["hz"]
    if len(steps) and not np.all(steps == spf):
        errors.append(f"{eid}: sim_step increments {sorted(set(steps.tolist()))}, expected {spf}")

    w, h = meta["camera"]["resolution"]
    for key in [order[i] for i in np.linspace(0, len(order) - 1, min(n_decode, len(order))).astype(int)]:
        try:
            rgb = np.array(Image.open(io.BytesIO(read_member(ep_dir / "shards", f"{key}.png"))))
            dep = np.array(Image.open(io.BytesIO(read_member(ep_dir / "shards", f"{key}.depth.png"))))
            if rgb.shape != (h, w, 3) or dep.shape != (h, w) or dep.dtype != np.uint16:
                errors.append(f"{key}: rgb {rgb.shape} depth {dep.shape} {dep.dtype}")
        except Exception as exc:  # report and continue checking the rest
            errors.append(f"{key}: decode failed: {exc}")

    reasons = Counter(r for rs in tel["exclusion_reasons"] for r in rs)
    cmd_frames = tel["command"].value_counts().to_dict()
    planned = Counter(m["command"] for m in meta["commands"]["maneuvers"])
    seen = Counter()
    for cmd, grp in tel.groupby((tel["command"] != tel["command"].shift()).cumsum()):
        c = grp["command"].iloc[0]
        if c != "follow_lane":
            seen[c] += 1
    reached = tel["progress_m"].max()
    mans = [Maneuver(**m) for m in meta["commands"]["maneuvers"]]
    if "command_progress_m" in tel:
        # Every frame's command must be what the plan gives at its progress. (Counting command
        # segments fails when adjacent junctions with the same command have overlapping windows:
        # pilot 5 had two "straight" junctions 22-30 m apart, one continuous segment.)
        expected = tel["command_progress_m"].map(lambda p: command_at(mans, p)[0])
        wrong = tel[tel["command"] != expected]
        if len(wrong):
            errors.append(f"{eid}: {len(wrong)} frames with a command other than the plan's "
                          f"(first at frame {int(wrong['frame'].iloc[0])})")
        # A junction before the spawn point (collect --start-m) was never due.
        missed = [m for m in mans if m.start_m <= tel["command_progress_m"].max()
                  and m.end_m >= tel["command_progress_m"].min()
                  and not ((tel["command_progress_m"].between(m.start_m, m.end_m)) & (tel["command"] == m.command)).any()]
        if missed:
            errors.append(f"{eid}: planned junctions never commanded: {[(round(m.junction_m), m.command) for m in missed]}")
    else:  # episodes recorded before command_progress_m existed
        due = Counter(m.command for m in mans if m.start_m <= reached)
        if seen != due:
            errors.append(f"{eid}: commanded junctions {dict(seen)} != planned within {reached:.0f} m {dict(due)}")
    clean = tel[tel["phase"] == "clean"] if "phase" in tel else tel  # perturbations would inflate lane error
    lat_err = (clean["lateral_m"] - clean["lane_target_m"]).abs()
    if meta.get("perturbation"):
        e, p = check_perturbations(tel, meta)
        errors += [f"{eid}: {x}" for x in e]
        stats["perturbation"] = p
    stats.update({
        "valid": float(tel["label_valid"].mean()), "reasons": dict(reasons), "command_frames": cmd_frames,
        "junctions": dict(seen), "planned_junctions": dict(planned), "progress_m": round(float(reached), 1),
        "lane_err_p50": float(lat_err.median()), "lane_err_p95": float(lat_err.quantile(0.95)),
        "speed_kph_p50": float(tel["speed"].median() * 3.6),
        "realtime": float(len(tel) / meta["sim"]["hz"] / max(meta["wall_seconds"], 1e-9)),
        "bytes_per_frame": sum(s["bytes"] for s in meta["shards"]) / max(len(tel), 1),
    })
    return errors, stats


def interrupted_summary(ep: Path) -> str:
    # What an episode stopped without meta.json left: the per-frame telemetry.jsonl.
    path = ep / "telemetry.jsonl"
    if not path.exists():
        return f"{ep.name}: interrupted, no telemetry.jsonl (recorded before incremental telemetry)"
    tel = pd.read_json(path, lines=True)
    if tel.empty:
        return f"{ep.name}: interrupted before the first frame"
    msg = (f"{ep.name}: interrupted after {len(tel)} frames, {tel['progress_m'].max():.0f} m, "
           f"damage {tel['damage'].max():.0f}")
    if "phase" in tel and (tel["phase"] == "perturbation").any():
        err = (tel["lateral_m"] - tel["lane_target_m"]).abs()
        per = tel.assign(err=err).groupby("perturbation_id")["err"].max().round(2).tolist()
        msg += f"; max lane error per perturbation {per}"
    return msg


def push_from_start(tel: pd.DataFrame, event: dict) -> float:
    # Signed largest excursion of the lane error from its value when the override began
    # (positive toward the kerb), over the event's perturbation, handover and recovery frames.
    g = tel[tel["perturbation_id"] == event["pid"]]
    if g.empty:
        return 0.0
    d = (g["lateral_m"] - g["lane_target_m"]) - event.get("start_lane_err_m", 0.0)
    return float(d.loc[d.abs().idxmax()])


def check_perturbations(tel: pd.DataFrame, meta: dict) -> tuple[list[str], dict]:
    # Phases and outcomes, and whether the simulator applied the overrides the
    # labels claim (perturb_steering_applied comes from the vehicle-Lua hook).
    errors: list[str] = []
    events = meta["perturbation"]["events"]
    phases = tel["phase"].value_counts().to_dict()
    pert = tel[tel["phase"] == "perturbation"]
    applied = pd.to_numeric(tel["perturb_steering_applied"], errors="coerce")
    on = applied.fillna(0).abs() > 1e-6
    labelled_on = tel["phase"] == "perturbation"
    if len(pert) and applied.notna().sum() == 0:
        errors.append("no perturb_steering_applied values: the steering hook did not report (installed?)")
    elif len(pert) and not on[labelled_on].any():
        errors.append(f"{len(pert)} perturbation frames but the simulator never applied an override")
    recovery = tel[tel["phase"] == "recovery"]
    stats = {
        "events": len(events), "outcomes": meta["perturbation"]["outcomes"], "phase_frames": phases,
        "applied_matches_label": float((on == labelled_on).mean()),
        "applied_but_unlabelled": int((on & ~labelled_on).sum()), "labelled_not_applied": int((~on & labelled_on).sum()),
        "max_lane_err_m": [round(e["max_abs_lane_err_m"], 2) for e in events],
        # what each override itself did: largest change of lane error from where it started
        "push_m": [round(push_from_start(tel, e), 2) for e in events],
        "min_edge_gap_m": [None if e.get("min_edge_gap_m") is None else round(e["min_edge_gap_m"], 2) for e in events],
        "cut_short": sum(bool(e.get("cut_short")) for e in events),
        "recovery_valid_frames": int(recovery["label_valid"].sum()),
    }
    return errors, stats


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    root = cfg.REPO_ROOT / "data" / "stage1"
    run = Path(args.run) if args.run else max((d for d in root.iterdir() if (d / "run.json").exists()),
                                              key=lambda d: d.stat().st_mtime)
    errors, rows = [], []
    for ep in sorted((run / "episodes").iterdir()):
        if not (ep / "meta.json").exists():
            errors.append(f"{ep.name}: no meta.json (interrupted?)")
            log.info(interrupted_summary(ep))
            continue
        e, s = check_episode(ep, args.decode_samples)
        errors += e
        rows.append(s)
        log.info("%s [%s] %s: %d frames, %.0f m, %.0f%% valid %s", s["episode"], s["split"], s["termination"],
                 s["frames"], s.get("progress_m", 0), 100 * s.get("valid", 0), s.get("reasons", {}))
        if "command_frames" in s:
            log.info("    commands %s | junctions %s (planned %s)", s["command_frames"], s["junctions"],
                     s["planned_junctions"])
            log.info("    lane error p50 %.2f m p95 %.2f m | %.1f km/h | %.2fx realtime | %.0f KB/frame",
                     s["lane_err_p50"], s["lane_err_p95"], s["speed_kph_p50"], s["realtime"],
                     s["bytes_per_frame"] / 1024)
        if "perturbation" in s:
            p = s["perturbation"]
            log.info("    perturbations: %d events %s | phases %s | %d valid recovery frames", p["events"],
                     p["outcomes"], p["phase_frames"], p["recovery_valid_frames"])
            log.info("    override applied vs label: %.1f%% agree (applied-unlabelled %d, labelled-not-applied %d)",
                     100 * p["applied_matches_label"], p["applied_but_unlabelled"], p["labelled_not_applied"])
            log.info("    push per event (m, + toward kerb) %s | closest to road edge (m) %s | cut short %d",
                     p["push_m"], p["min_edge_gap_m"], p["cut_short"])
    df = pd.DataFrame(rows)
    if len(df):
        log.info("\nby split: %s", df.groupby("split")["frames"].sum().to_dict())
    if errors:
        log.info("\nFAILED:\n  " + "\n  ".join(errors))
        return 1
    log.info("\nall hard checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
