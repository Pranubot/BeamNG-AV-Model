"""The earlier picture (--history-m): training and driving must pick the same one."""
import numpy as np
import pandas as pd
import pytest
import torch

from avtrain.cache import CacheSpec, build_cache
from avtrain.data import earlier_rows
from avtrain.model import DrivingNet
from avtrain.pathing import PATH_DISTANCES
from avtrain.policy import Policy
from avtrain.train import TrainConfig, run_training
from tests.test_train_cache import make_episode


def test_earlier_rows_stay_in_the_episode_and_start_at_its_first_row():
    idx = pd.DataFrame({"episode_id": ["a"] * 6 + ["b"] * 4, "speed": [0, 0, 10, 10, 10, 10, 20, 20, 20, 20.0]})
    # 1 m per frame at 10 m/s; 2 m back
    assert earlier_rows(idx, 2.0).tolist() == [0, 0, 0, 1, 2, 3, 6, 6, 7, 8]


def _train(tmp_path):
    eps = [make_episode(tmp_path / "in", "ep_a", 12, "train"), make_episode(tmp_path / "in", "ep_b", 6, "val")]
    build_cache(eps, tmp_path / "cache", CacheSpec((32, 48), (8, 12)), workers=1)
    paths = np.zeros((18, len(PATH_DISTANCES), 2), np.float32)
    paths[:, :, 0] = PATH_DISTANCES
    np.save(tmp_path / "cache" / "paths.npy", paths)
    np.save(tmp_path / "cache" / "target_speed.npy", np.full(18, 8.0, np.float32))
    cfg = TrainConfig(cache=str(tmp_path / "cache"), out=str(tmp_path / "run"), epochs=1, batch_size=4, workers=0,
                      pretrained=False, device="cpu", recovery_fraction=0.2, target="path", use_speed=False,
                      vary_pictures=True, history_m=2.0)
    return run_training(cfg, log=lambda *a: None)


def test_a_history_model_trains_and_drives_with_the_picture_training_would_use(tmp_path):
    assert np.isfinite(_train(tmp_path)["best_val"])
    pol = Policy(tmp_path / "run" / "last.pt", device="cpu")
    assert pol.history_m == 2.0 and pol.net.use_history
    rng, used = np.random.default_rng(0), []
    speeds = np.r_[0, 0, rng.uniform(0, 12, 40)]
    frames = [np.full((32, 48, 3), k * 5, np.uint8) for k in range(len(speeds))]
    real = pol.net.forward
    pol.net.forward = lambda *a, **k: used.append(round(float(k["past"].mean()) * 255 / 5)) or real(*a, **k)
    for _ in range(2):  # a second drive starts fresh
        pol.reset()
        for f, v in zip(frames, speeds):
            pol.act(f, float(v), "right", 0.1)
    want = earlier_rows(pd.DataFrame({"episode_id": "x", "speed": speeds}), 2.0).tolist()
    assert used == want + want


def test_the_earlier_picture_changes_the_plan_and_is_required():
    torch.manual_seed(0)
    net = DrivingNet(pretrained=False, head="path", use_speed=False, use_history=True).eval()
    img, cmd = torch.rand(1, 3, 64, 96), torch.tensor([2])
    with torch.no_grad():
        a, b = net(img, cmd, past=img)["path"], net(img, cmd, past=torch.zeros_like(img))["path"]
    assert not torch.allclose(a, b)
    with pytest.raises(ValueError):
        net(img, cmd)
