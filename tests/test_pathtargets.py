import numpy as np
import pandas as pd

from avtrain.pathing import PATH_DISTANCES
from avtrain.pathtargets import SPEED_AHEAD_FRAMES, episode_path_targets


def telemetry(n=120, speed=8.0, phases=None, reasons=None):
    x = np.arange(n) * speed * 0.1  # 10 Hz, heading +x
    return pd.DataFrame({"frame": range(n), "pos_x": x, "pos_y": 0.0, "dir_x": 1.0, "dir_y": 0.0,
                         "speed": speed, "phase": phases or ["clean"] * n,
                         "exclusion_reasons": reasons or [[] for _ in range(n)]})


def test_straight_drive_gives_straight_paths_and_the_speed_ahead():
    paths, speed = episode_path_targets(telemetry())
    assert paths.shape == (120, len(PATH_DISTANCES), 2)
    assert np.allclose(paths[0, :, 0], PATH_DISTANCES) and np.allclose(paths[0, :, 1], 0)
    assert np.isclose(speed[0], 8.0)
    # the last 20 m (25 frames at 8 m/s) cannot see a full path; the last second has no speed ahead
    assert np.isnan(paths[-20]).all() and np.isfinite(paths[-30]).all()
    assert np.isnan(speed[-SPEED_AHEAD_FRAMES + 1:]).all()


def test_a_perturbation_ahead_makes_the_path_invalid():
    phases = ["clean"] * 50 + ["perturbation"] * 5 + ["recovery"] * 65
    paths, speed = episode_path_targets(telemetry(phases=phases))
    # frame 30 at 8 m/s: its 20 m (25 frames) reach frame 55 and include the swerve
    assert np.isnan(paths[30]).all() and np.isnan(paths[49]).all()
    assert np.isfinite(paths[56]).all()      # recovery frames: the AI's correction is a valid path
    assert np.isfinite(paths[20]).all()      # 20 m end before the swerve


def test_a_collision_ahead_makes_the_path_invalid():
    reasons = [[] for _ in range(120)]
    reasons[60] = ["collision"]
    paths, _ = episode_path_targets(telemetry(reasons=reasons))
    assert np.isnan(paths[50]).all() and np.isfinite(paths[30]).all()


def test_no_labels_just_before_and_after_the_ai_hits_something():
    import pandas as pd

    from avtrain.pathtargets import HIT_AFTER_M, HIT_CUT_M, around_hit

    tel = pd.DataFrame({"pos_x": np.arange(100.0), "pos_y": 0.0, "damage": np.where(np.arange(100) >= 60, 60.0, 0.0)})
    first, last = int(60 - HIT_CUT_M) + 1, int(60 + HIT_AFTER_M) - 1
    assert np.flatnonzero(around_hit(tel)).tolist() == list(range(first, last + 1))
    assert not around_hit(tel.assign(damage=3.0)).any()
