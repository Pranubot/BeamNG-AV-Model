import numpy as np
import pandas as pd
import pytest
import torch

from avtrain.cache import CacheSpec, FrameCache
from avtrain.data import COMMANDS, DrivingFrames, recovery_mixture_weights, select_frames, targets


def index(n=10, split="train"):
    return pd.DataFrame({
        "episode_id": "e", "route_id": "r", "split": split, "frame": range(n),
        "phase": ["clean"] * (n - 2) + ["recovery", "perturbation"],
        "label_valid": [True] * (n - 1) + [False],
        "command": ["follow_lane", "left", "right", "straight", "follow_lane"] * (n // 5),
        "steering_input": np.linspace(-0.2, 0.2, n), "throttle_input": 0.3, "brake_input": [0.0] * (n - 1) + [0.5],
        "speed": 9.0,
    })


def fake_cache(n=10, split="train"):
    imgs = np.full((n, 8, 12, 3), 128, np.uint8)
    dep = np.zeros((n, 2, 3), np.float16)
    dep[:, 0] = 0.25
    return FrameCache(imgs, dep, index(n, split), CacheSpec((8, 12), (2, 3)))


def test_targets_are_steering_and_throttle_minus_brake():
    t = targets(index())
    assert t.shape == (10, 2)
    assert np.isclose(t[0, 0], -0.2) and np.isclose(t[0, 1], 0.3) and np.isclose(t[-1, 1], -0.2)


def test_select_frames_keeps_valid_labels_of_the_split():
    df = pd.concat([index(10, "train"), index(5, "val")], ignore_index=True)
    rows = select_frames(df, "train")
    assert list(rows) == list(range(9))  # last train frame is a perturbation (invalid)
    assert len(select_frames(df, "val")) == 4


def test_select_frames_can_include_the_pull_away_at_the_episode_start():
    # The policy must learn to drive off from rest (tools.drive: models never left
    # the start because every frame below 2 m/s was excluded as episode_start).
    df = pd.DataFrame({"episode_id": ["a"] * 6 + ["b"] * 4, "split": "train", "frame": list(range(6)) + list(range(4)),
                       "phase": "clean", "label_valid": [False, False, True, True, False, True,
                                                         False, True, True, True]})
    assert list(select_frames(df, "train")) == [2, 3, 5, 7, 8, 9]
    # frames 0-1 of a and 0 of b come before the first valid frame; a's frame 4 stays out
    assert list(select_frames(df, "train", include_start=True)) == [0, 1, 2, 3, 5, 6, 7, 8, 9]
    # an episode that never pulled away (stalled at its start) adds nothing
    stalled = pd.DataFrame({"episode_id": "s", "split": "train", "frame": range(5), "phase": "clean",
                            "label_valid": False})
    assert len(select_frames(pd.concat([df, stalled], ignore_index=True), "train", include_start=True)) == 9


def test_recovery_mixture_weights_give_the_requested_share():
    phase = pd.Series(["clean"] * 90 + ["recovery"] * 10)
    w = recovery_mixture_weights(phase, recovery_fraction=0.2)
    assert np.isclose(w[phase == "recovery"].sum() / w.sum(), 0.2)
    with pytest.raises(ValueError):
        recovery_mixture_weights(pd.Series(["clean"] * 5), 0.2)  # no recovery frames to mix in
    assert np.allclose(recovery_mixture_weights(pd.Series(["clean"] * 5), 0.0), 1.0)


def test_command_balance_weights_lift_rare_commands():
    from avtrain.data import command_balance_weights
    cmds = pd.Series(["follow_lane"] * 90 + ["left"] * 10)
    w = command_balance_weights(cmds, power=1.0)       # full balance: each command drawn equally
    assert np.isclose(w[cmds == "left"].sum(), w[cmds == "follow_lane"].sum())
    w = command_balance_weights(cmds, power=0.5)       # partial: share 10% -> 25%
    assert np.isclose(w[cmds == "left"].sum() / w.sum(), 0.25)
    assert np.allclose(command_balance_weights(cmds, power=0.0), 1.0)


def test_sampling_weights_balance_commands_but_keep_the_recovery_share():
    from avtrain.data import sampling_weights
    rows = pd.DataFrame({"phase": ["clean"] * 80 + ["recovery"] * 20,
                         "command": (["follow_lane"] * 70 + ["left"] * 10) + (["follow_lane"] * 15 + ["right"] * 5)})
    w = sampling_weights(rows, recovery_fraction=0.3, command_power=1.0)
    assert np.isclose(w[rows["phase"] == "recovery"].sum() / w.sum(), 0.3)
    clean = rows["phase"] == "clean"
    assert np.isclose(w[clean & (rows["command"] == "left")].sum(), w[clean & (rows["command"] == "follow_lane")].sum())


def test_driving_frames_returns_tensors_for_the_model():
    ds = DrivingFrames(fake_cache(), np.arange(9))
    s = ds[1]
    assert s["image"].shape == (3, 8, 12) and s["image"].dtype == torch.float32
    assert np.isclose(float(s["image"].max()), 128 / 255, atol=1e-3)
    assert s["command"].item() == COMMANDS.index("left")
    assert s["target"].shape == (2,) and np.isclose(s["speed"].item(), 0.9)
    assert s["depth"].shape == (2, 3) and s["depth_mask"].tolist() == [[True] * 3, [False] * 3]


def test_driving_frames_can_return_path_targets():
    from avtrain.pathing import PATH_DISTANCES
    c = fake_cache()
    k = len(PATH_DISTANCES)
    paths = np.zeros((10, k, 2), np.float32)
    paths[:, :, 0] = PATH_DISTANCES
    c = FrameCache(c.images, c.depth, c.index, c.spec, None, paths, np.full(10, 7.5, np.float32))
    s = DrivingFrames(c, np.arange(9), target="path")[3]
    assert s["path"].shape == (k, 2) and float(s["path"][-1, 0]) == 20.0
    assert float(s["target_speed"]) == 7.5 and "target" not in s


def test_junction_feature_clips_distance_and_treats_no_junction_as_far():
    from avtrain.data import junction_feature
    f = junction_feature(np.array([np.nan, 100.0, 60.0, 10.0, 0.0, -5.0, -50.0]))
    assert f.dtype == np.float32
    assert np.allclose(f, [3.0, 3.0, 3.0, 0.5, 0.0, -0.25, -1.0])


def test_driving_frames_return_the_junction_feature():
    c = fake_cache()
    idx = c.index.assign(to_junction_m=[np.nan, 10.0] + [0.0] * 8)
    s = DrivingFrames(FrameCache(c.images, c.depth, idx, c.spec), np.arange(9), use_route=True)
    assert np.isclose(s[0]["route"].item(), 3.0) and np.isclose(s[1]["route"].item(), 0.5)


def test_driving_frames_need_the_junction_distance_for_a_route_input():
    with pytest.raises(ValueError, match="to_junction_m"):
        DrivingFrames(fake_cache(), np.arange(9), use_route=True)
