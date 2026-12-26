import math

import numpy as np
import pandas as pd
import pytest

from avtrain.dagger import ExpertLine
from avtrain.pathing import PATH_DISTANCES, pursuit_steer
from avtrain.pathtargets import stored_path_targets


def straight(n=60):
    return ExpertLine(np.column_stack([np.arange(n) * 2.0, np.zeros(n)]), np.full(n, 8.0), np.arange(n))


def test_on_the_line_the_path_is_the_line():
    lab = straight().label((20.0, 0.0), 0.0, 10, 8.0)
    assert np.allclose(lab.path, np.column_stack([PATH_DISTANCES, np.zeros(10)]), atol=1e-3)
    assert lab.speed == pytest.approx(8.0)


@pytest.mark.parametrize("y", [1.5, -1.5])
def test_offset_car_is_steered_back(y):
    lab = straight().label((20.0, y), 0.0, 10, 8.0)
    assert lab.offset_m == pytest.approx(y)
    assert lab.path[-1, 1] == pytest.approx(-y, abs=1e-2)      # back on the line after 20 m
    assert np.sign(pursuit_steer(lab.path, 8.0)) == np.sign(y)  # left of the line: steer right (positive)


def test_yawed_car_sees_the_line_rotated():
    lab = straight().label((20.0, 0.0), math.radians(10), 10, 8.0)
    assert lab.path[-1, 1] == pytest.approx(-20 * math.sin(math.radians(10)), abs=1e-2)


def test_left_turn_follows_the_curve():
    a = np.linspace(0, math.pi / 2, 20)
    xy = np.vstack([np.column_stack([np.arange(10) * 2.0, np.zeros(10)]),
                    np.column_stack([20 + 15 * np.sin(a), 15 - 15 * np.cos(a)]),
                    np.column_stack([np.full(15, 35.0), 17 + np.arange(15) * 2.0])])
    lab = ExpertLine(xy, np.full(len(xy), 5.0), np.arange(len(xy))).label((18.0, 0.0), 0.0, 9, 5.0)
    assert lab.path[-1, 1] > 5 and pursuit_steer(lab.path, 8.0) < 0


def test_no_label_when_lost():
    line = straight()
    assert line.label((20.0, 5.0), 0.0, 10, 8.0).path is None              # too far off
    assert line.label((20.0, 0.0), math.pi / 2, 10, 8.0).path is None      # wrong way
    assert line.label((110.0, 0.0), 0.0, 55, 8.0).path is None             # line ends within 20 m


def test_gap_in_expert_data_gives_no_label():
    keep = np.r_[0:20, 28:60]
    line = ExpertLine(np.column_stack([keep * 2.0, np.zeros(len(keep))]), np.full(len(keep), 8.0), keep)
    assert line.label((30.0, 0.0), 0.0, 15, 8.0).path is None
    assert line.label((70.0, 0.0), 0.0, 35, 8.0).path is not None


def test_from_telemetry_ignores_disturbed_frames():
    n = 40
    base = pd.DataFrame({"route_index": np.arange(n), "pos_x": np.arange(n) * 2.0, "pos_y": 0.0, "speed": 8.0,
                         "phase": "clean", "exclusion_reasons": [[] for _ in range(n)]})
    swerve = base.assign(pos_y=3.0, phase="recovery")
    assert np.allclose(ExpertLine.from_telemetry([base, swerve]).xy[:, 1], 0.0)


def test_stored_targets_keep_missing_labels_nan():
    p = np.arange(20, dtype=float)
    tel = pd.DataFrame({"expert_path": [p, None], "expert_speed": [7.0, 6.0],
                        "command": ["follow_lane", "follow_lane"]})
    paths, speed = stored_path_targets(tel)
    assert np.allclose(paths[0], p.reshape(-1, 2)) and np.isnan(paths[1]).all()
    assert speed[0] == 7.0 and np.isnan(speed[1])


def test_turn_frames_get_no_dagger_label():
    commands = ["follow_lane", "left", "right", "straight"]
    tel = pd.DataFrame({"expert_path": [np.arange(20, dtype=float)] * 4, "expert_speed": [7.0] * 4, "command": commands})
    paths, speed = stored_path_targets(tel)
    assert np.isfinite(paths).all((1, 2)).tolist() == [True, False, False, True]
    assert np.isfinite(speed).tolist() == [True, False, False, True]


def test_drop_rules_hit_one_run_and_command():
    from tools.build_path_targets import dropped

    idx = pd.DataFrame({"episode_id": ["wide_train_01_r0"] * 2 + ["centre_train_01_r0"],
                        "command": ["right", "left", "right"]})
    assert dropped(idx, ["wide:right"]).tolist() == [True, False, False]
    assert not dropped(idx, []).any()
    with pytest.raises(SystemExit):
        dropped(idx, ["typo:right"])
