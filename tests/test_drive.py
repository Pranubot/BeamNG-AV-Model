from pathlib import Path

from tools.drive import TRAIN_ROOT, aggregate, checkpoint_path


def test_checkpoint_path_accepts_a_run_name_or_a_file():
    assert checkpoint_path("depth05") == TRAIN_ROOT / "depth05" / "best.pt"
    assert checkpoint_path("x/y/last.pt") == Path("x/y/last.pt")


def test_aggregate_reports_completion_and_distance_per_failure():
    rows = [{"termination": "arrived", "completion": 1.0, "distance_m": 500.0, "lane_departures": 1},
            {"termination": "left_road", "completion": 0.5, "distance_m": 250.0, "lane_departures": 2},
            {"termination": "error: boom"}]
    a = aggregate(rows)
    assert a["routes"] == 3 and a["arrived"] == 1 and a["distance_km"] == 0.75
    assert a["km_per_failure"] == 0.38 and a["mean_completion"] == 0.5
    assert a["terminations"] == {"arrived": 1, "left_road": 1, "error: boom": 1}
    assert a["lane_departures_per_km"] == 4.0
