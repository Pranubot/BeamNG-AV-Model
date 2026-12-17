import csv
import json

import tools.compare as compare
from tests.test_maneuvers import write_run


def write_training(root, name, ratios):
    # one epoch per value; the best epoch (lowest val_score) is the last one
    (root / name).mkdir(parents=True)
    with open(root / name / "metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["epoch", "val_score", "val_path_l1", "val_correction_ratio"])
        w.writeheader()
        for i, r in enumerate(ratios):
            w.writerow({"epoch": i + 1, "val_score": 1.0 - i * 0.1, "val_path_l1": 0.5 - i * 0.01,
                        "val_correction_ratio": r})


def test_separated_seed_ranges_are_clear_and_overlapping_ones_are_noise(tmp_path, monkeypatch):
    monkeypatch.setattr(compare, "TRAIN_ROOT", tmp_path / "train")
    monkeypatch.setattr(compare, "RUN_ROOT", tmp_path / "drive")
    for name, ratio in [("base_s0", 0.30), ("base_s1", 0.36), ("p3_s0", 0.72), ("p3_s1", 0.78),
                        ("p2_s0", 0.28), ("p2_s1", 0.40)]:
        write_training(tmp_path / "train", name, [0.1, ratio])  # best epoch = the last row
    text = compare.report([["base_s0", "base_s1"], ["p3_s0", "p3_s1"], ["p2_s0", "p2_s1"]])
    line = next(l for l in text.splitlines() if l.startswith("correction ratio"))
    assert "0.330 [0.300-0.360] (n=2)" in line and "0.750 [0.720-0.780]" in line
    assert line.split()[-2:] == ["clear", "noise"]  # p3 vs base, then p2 vs base
    assert compare.verdict([0.3], [0.7]) == "need 2+ seeds each"


def test_drive_runs_report_arrivals_and_turns(tmp_path, monkeypatch):
    monkeypatch.setattr(compare, "TRAIN_ROOT", tmp_path / "train")
    monkeypatch.setattr(compare, "RUN_ROOT", tmp_path / "drive")
    write_run(tmp_path / "drive" / "base_test", {"a": ("off_route", [("right", 3.0)] * 3)})
    summary = json.loads((tmp_path / "drive" / "base_test" / "summary.json").read_text())
    summary["aggregate"] = {"routes": 1, "arrived": 0, "mean_completion": 0.4, "lane_departures_per_km": 5.0}
    (tmp_path / "drive" / "base_test" / "summary.json").write_text(json.dumps(summary))
    m = compare.run_metrics("base_test")
    assert m["arrived"] == 0 and m["right_done"] == 0 and "left_done" not in m and "val_path_l1" not in m
