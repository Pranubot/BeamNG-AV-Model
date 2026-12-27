"""The route's shape as a model input (--route-shape): training and driving must see the same numbers."""
import numpy as np
import pandas as pd
import pytest
import torch

from avtrain.cache import CacheSpec, build_cache, load_cache
from avtrain.data import DrivingFrames, junction_feature
from avtrain.model import DrivingNet
from avtrain.pathing import PATH_DISTANCES
from avtrain.policy import Policy
from avtrain.routeshape import SHAPE_AT_M, RouteShape
from avtrain.train import TrainConfig, run_training
from tests.test_train_cache import make_episode


def corner(sign=1.0):
    # 60 m east, then 60 m north (sign +1, a left turn) or south, a point every 2 m
    a = np.column_stack([np.arange(0, 60, 2.0), np.zeros(30)])
    b = np.column_stack([np.full(31, 60.0), sign * np.arange(0, 62, 2.0)])
    return np.vstack([a, b])


def test_shape_says_where_the_corner_is_and_which_way():
    at = np.array(SHAPE_AT_M)
    for sign in (1.0, -1.0):
        s = RouteShape(corner(sign), 2.0).at([10.0, 45.0, 90.0])
        assert np.abs(s[0]).max() < 1e-6                                      # corner still 50 m away
        assert np.abs(s[1][at <= 9]).max() < 1e-6                             # 15 m away
        assert np.allclose(s[1][at >= 21], sign * np.pi / 2, atol=1e-6)
        assert np.abs(s[2]).max() < 1e-6                                      # well past it


def test_shape_ignores_the_compass_and_goes_straight_on_past_the_end():
    p = corner()
    c, n = np.cos(2.9), np.sin(2.9)  # turned so the direction crosses +-180 deg
    turned = p @ np.array([[c, n], [-n, c]])
    s = np.arange(0, 121, 5.0)
    assert np.allclose(RouteShape(p, 2.0).at(s), RouteShape(turned, 2.0).at(s), atol=1e-5)
    assert np.abs(RouteShape(p, 2.0).at(120.0)[0][np.array(SHAPE_AT_M) > 0]).max() < 1e-6


def _cache(tmp_path):
    eps = [make_episode(tmp_path / "in", "ep_a", 12, "train"), make_episode(tmp_path / "in", "ep_b", 6, "val")]
    build_cache(eps, tmp_path / "cache", CacheSpec((32, 48), (8, 12)), workers=1)
    paths = np.zeros((18, len(PATH_DISTANCES), 2), np.float32)
    paths[:, :, 0] = PATH_DISTANCES
    progress = np.linspace(30, 70, 18)
    np.save(tmp_path / "cache" / "paths.npy", paths)
    np.save(tmp_path / "cache" / "target_speed.npy", np.full(18, 8.0, np.float32))
    np.save(tmp_path / "cache" / "route_shape.npy", RouteShape(corner(), 2.0).at(progress))
    idx = pd.read_parquet(tmp_path / "cache" / "index.parquet")
    idx["to_junction_m"] = 60.0 - progress
    idx.to_parquet(tmp_path / "cache" / "index.parquet")
    return progress


def test_a_shape_model_trains_and_drives_on_the_same_numbers(tmp_path):
    progress = _cache(tmp_path)
    cfg = TrainConfig(cache=str(tmp_path / "cache"), out=str(tmp_path / "run"), epochs=1, batch_size=4, workers=0,
                      pretrained=False, device="cpu", recovery_fraction=0.2, target="path", use_speed=False,
                      use_route=True, route_shape=True)
    assert np.isfinite(run_training(cfg, log=lambda *a: None)["best_val"])
    pol = Policy(tmp_path / "run" / "last.pt", device="cpu")
    assert pol.route_shape
    ds = DrivingFrames(load_cache(tmp_path / "cache"), np.arange(18), target="path", use_route=True, route_shape=True)
    used, real, road = [], pol.net.forward, RouteShape(corner(), 2.0)
    pol.net.forward = lambda *a, **k: used.append(k["route"]) or real(*a, **k)
    img = np.zeros((32, 48, 3), np.uint8)
    for s in progress:
        pol.act(img, 5.0, "left", 0.1, 60.0 - s, road.at(s))
    assert torch.allclose(torch.cat(used), torch.stack([ds[i]["route"] for i in range(18)]))
    with pytest.raises(ValueError):
        pol.act(img, 5.0, "left", 0.1, 10.0)


def test_models_without_the_shape_are_unchanged(tmp_path):
    _cache(tmp_path)
    c = load_cache(tmp_path / "cache")
    ds = DrivingFrames(c, np.arange(18), target="path", use_route=True)
    assert ds[3]["route"].shape == () and np.isclose(float(ds[3]["route"]), junction_feature(c.index["to_junction_m"][3]))
    assert DrivingNet(pretrained=False, head="path", use_route=True).route_fc[0].in_features == 1
    with pytest.raises(ValueError):
        DrivingFrames(c, np.arange(18), target="path", route_shape=True)
    with pytest.raises(ValueError):
        DrivingNet(pretrained=False, head="path", route_shape=True)


def test_own_turn_labels_are_kept_only_near_the_line_and_only_when_asked():
    from avtrain.pathtargets import stored_path_targets
    good = np.ones(2 * len(PATH_DISTANCES), np.float32)
    tel = pd.DataFrame({"command": ["right", "right", "right", "right", "left", "follow_lane", "left"],
                        "expert_path": [good, good, good, None, good, good, good], "expert_speed": 5.0,
                        "expert_offset_m": [1.0, -2.5, 1.0, 0.0, -1.9, 3.0, np.nan],
                        "expert_heading_err": np.radians([10, 0, -25, 0, 19, 40, 0])})
    kept = lambda *a: np.isfinite(stored_path_targets(tel, *a)[0]).all((1, 2)).tolist()
    assert kept() == [False] * 5 + [True, False]
    assert kept((2.0, 20.0)) == [True, False, False, False, True, True, False]


def test_turned_is_the_cars_direction_against_the_routes():
    r = RouteShape(corner(), 2.0)  # east, then a left turn to north
    t = r.turned([10.0, 10.0, 100.0, 100.0], np.radians([10.0, -10.0, 90.0, 60.0]))
    assert np.allclose(np.degrees(t), [10, -10, 0, -30], atol=1e-3)
    assert np.allclose(np.degrees(r.turned(100.0, np.radians(-265.0))), 5, atol=1e-3)  # wraps


def test_a_heading_model_sees_the_same_direction_in_training_driving_and_synthetic_views(tmp_path):
    progress = _cache(tmp_path)
    road, yaw = RouteShape(corner(), 2.0), np.linspace(-0.2, 1.4, 18)
    np.save(tmp_path / "cache" / "route_turned.npy", road.turned(progress, yaw))
    cfg = TrainConfig(cache=str(tmp_path / "cache"), out=str(tmp_path / "run"), epochs=1, batch_size=4, workers=0,
                      pretrained=False, device="cpu", recovery_fraction=0.2, target="path", use_speed=False,
                      use_route=True, route_shape=True, route_heading=True, synth_fraction=0.5)
    assert np.isfinite(run_training(cfg, log=lambda *a: None)["best_val"])
    pol = Policy(tmp_path / "run" / "last.pt", device="cpu")
    kw = dict(target="path", use_route=True, route_shape=True, route_heading=True)
    c = load_cache(tmp_path / "cache")
    ds = DrivingFrames(c, np.arange(18), **kw)
    used, real = [], pol.net.forward
    pol.net.forward = lambda *a, **k: used.append(k["route"]) or real(*a, **k)
    img = np.zeros((32, 48, 3), np.uint8)
    for s, y in zip(progress, yaw):
        pol.act(img, 5.0, "left", 0.1, 60.0 - s, road.at(s), road.turned(s, y))
    assert torch.allclose(torch.cat(used), torch.stack([ds[i]["route"] for i in range(18)]))
    with pytest.raises(ValueError):
        pol.act(img, 5.0, "left", 0.1, 10.0, road.at(50.0))
    # a synthetic view yawed left by a must report the car a further left, and leave the stored value alone
    syn = DrivingFrames(c, np.arange(18), augment=True, synth=(1.0, 0.0, 10.0), **kw)
    torch.manual_seed(0)
    before = syn.route.copy()
    for i in range(6):
        b = syn[i]
        added = float(b["route"][-1]) - float(before[i, -1])
        straight = np.array(c.paths[i])  # labels run straight ahead, so the yawed car sees them turned by -added
        assert abs(added) > 1e-4
        assert np.isclose(np.arctan2(float(b["path"][-1, 1]), float(b["path"][-1, 0])), -added, atol=1e-3), straight
    assert np.array_equal(before, syn.route)


def test_shape_models_from_before_the_heading_input_still_load():
    net = DrivingNet(pretrained=False, head="path", use_route=True, route_shape=True)
    assert net.route_fc[0].in_features == 1 + len(SHAPE_AT_M)
    with pytest.raises(ValueError):
        DrivingNet(pretrained=False, head="path", use_route=True, route_heading=True)


def test_adding_route_inputs_to_a_trained_start_changes_nothing_until_trained(tmp_path):
    from avtrain.train import load_init
    torch.manual_seed(1)
    old = DrivingNet(pretrained=False, head="path", use_speed=False).eval()
    start = {"target": "path", "use_speed": False, "command_windows": {"approach_m": 15.0, "exit_m": 15.0}}
    torch.save({"model": old.state_dict(), "config": start}, tmp_path / "old.pt")
    cfg = TrainConfig(cache="", out="", target="path", use_speed=False, use_route=True, route_shape=True,
                      command_windows=start["command_windows"], init=str(tmp_path / "old.pt"), init_add_route=True)
    new = DrivingNet(pretrained=False, head="path", use_speed=False, use_route=True, route_shape=True).eval()
    load_init(new, cfg)
    img, cmd, route = torch.rand(2, 3, 64, 96), torch.tensor([1, 2]), torch.randn(2, 1 + len(SHAPE_AT_M))
    assert torch.allclose(old(img, cmd)["path"], new(img, cmd, route=route)["path"], atol=1e-5)
    new(img, cmd, route=route)["path"].abs().sum().backward()
    assert new.joint[0].weight.grad[:, -64:].abs().sum() > 0  # ...but the new inputs can learn
    from dataclasses import replace
    with pytest.raises(ValueError):
        load_init(new, replace(cfg, init_add_route=False))
    with pytest.raises(ValueError):
        load_init(old, replace(cfg, use_route=False, route_shape=False))
