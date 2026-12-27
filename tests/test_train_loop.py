import json

import numpy as np

from avtrain.cache import CacheSpec, build_cache
from avtrain.train import TrainConfig, run_training
from tests.test_train_cache import make_episode


def test_run_training_writes_metrics_and_checkpoints(tmp_path):
    eps = [make_episode(tmp_path / "in", "ep_a", 12, "train"), make_episode(tmp_path / "in", "ep_b", 6, "val")]
    build_cache(eps, tmp_path / "cache", CacheSpec((32, 48), (8, 12)), workers=1)
    cfg = TrainConfig(cache=str(tmp_path / "cache"), out=str(tmp_path / "run"), epochs=2, batch_size=4,
                      workers=0, pretrained=False, device="cpu", recovery_fraction=0.2)
    summary = run_training(cfg, log=lambda *a: None)
    run = tmp_path / "run"
    assert (run / "best.pt").exists() and (run / "last.pt").exists()
    lines = (run / "metrics.csv").read_text().strip().splitlines()
    assert len(lines) == 3 and lines[0].startswith("epoch,")
    conf = json.loads((run / "config.json").read_text())
    assert conf["epochs"] == 2 and conf["command_windows"] == {"approach_m": 30.0, "exit_m": 5.0}
    assert np.isfinite(summary["best_val"]) and summary["best_epoch"] in (1, 2)
    assert summary["train_frames"] == 11 and summary["val_frames"] == 5  # valid labels only


def test_run_training_in_path_mode_uses_frames_with_a_path(tmp_path):
    from avtrain.pathing import PATH_DISTANCES
    eps = [make_episode(tmp_path / "in", "ep_a", 12, "train"), make_episode(tmp_path / "in", "ep_b", 6, "val")]
    build_cache(eps, tmp_path / "cache", CacheSpec((32, 48), (8, 12)), workers=1)
    paths = np.zeros((18, len(PATH_DISTANCES), 2), np.float32)
    paths[:, :, 0] = PATH_DISTANCES
    paths[3] = np.nan  # a train frame with no valid path is skipped
    np.save(tmp_path / "cache" / "paths.npy", paths)
    np.save(tmp_path / "cache" / "target_speed.npy", np.full(18, 8.0, np.float32))
    cfg = TrainConfig(cache=str(tmp_path / "cache"), out=str(tmp_path / "run"), epochs=1, batch_size=4, workers=0,
                      pretrained=False, device="cpu", recovery_fraction=0.2, target="path", use_speed=False)
    summary = run_training(cfg, log=lambda *a: None)
    assert summary["train_frames"] == 10 and np.isfinite(summary["best_val"])
    header = (tmp_path / "run" / "metrics.csv").read_text().splitlines()[0]
    assert "val_path_l1" in header and "val_speed_mae" in header and "val_correction_ratio" in header \
        and "val_steer_mae" not in header


def test_run_training_with_a_route_input_reads_the_junction_distance(tmp_path):
    import pandas as pd
    import torch
    from avtrain.pathing import PATH_DISTANCES
    eps = [make_episode(tmp_path / "in", "ep_a", 12, "train"), make_episode(tmp_path / "in", "ep_b", 6, "val")]
    build_cache(eps, tmp_path / "cache", CacheSpec((32, 48), (8, 12)), workers=1)
    paths = np.zeros((18, len(PATH_DISTANCES), 2), np.float32)
    paths[:, :, 0] = PATH_DISTANCES
    np.save(tmp_path / "cache" / "paths.npy", paths)
    np.save(tmp_path / "cache" / "target_speed.npy", np.full(18, 8.0, np.float32))
    idx = pd.read_parquet(tmp_path / "cache" / "index.parquet")
    idx.assign(to_junction_m=np.linspace(-10, 50, 18)).to_parquet(tmp_path / "cache" / "index.parquet")
    cfg = TrainConfig(cache=str(tmp_path / "cache"), out=str(tmp_path / "run"), epochs=1, batch_size=4, workers=0,
                      pretrained=False, device="cpu", recovery_fraction=0.2, target="path", use_speed=False,
                      use_route=True)
    summary = run_training(cfg, log=lambda *a: None)
    assert np.isfinite(summary["best_val"])
    state = torch.load(tmp_path / "run" / "best.pt", weights_only=False)
    assert state["config"]["use_route"] is True


def test_correction_ratio_compares_lateral_offsets_on_recovery_frames_only():
    import torch
    from avtrain.pathing import PATH_DISTANCES
    from avtrain.train import CORRECTION_AT, evaluate

    k = len(PATH_DISTANCES)
    label = torch.zeros(3, k, 2)
    label[:, :, 0] = torch.tensor(PATH_DISTANCES)
    label[:, CORRECTION_AT, 1] = torch.tensor([1.0, -2.0, 5.0])  # last frame is clean, so it must not count

    class HalfCorrection(torch.nn.Module):  # reproduces half of every lateral offset
        def forward(self, image, command, speed, route, past=None):
            return {"path": label * torch.tensor([1.0, 0.5]), "speed": torch.zeros(3), "depth": torch.zeros(3, 2, 2)}

    b = {"image": torch.zeros(3, 3, 8, 8), "command": torch.zeros(3, dtype=torch.long), "speed": torch.zeros(3),
         "route": torch.zeros(3), "depth": torch.zeros(3, 2, 2), "depth_mask": torch.ones(3, 2, 2, dtype=torch.bool),
         "path": label, "target_speed": torch.zeros(3), "recovery": torch.tensor([True, True, False])}
    cfg = TrainConfig(cache="", out="", device="cpu", target="path")
    assert abs(evaluate(HalfCorrection(), [b], cfg)["val_correction_ratio"] - 0.5) < 1e-6
    b["recovery"][:] = False
    assert np.isnan(evaluate(HalfCorrection(), [b], cfg)["val_correction_ratio"])  # no recovery frames: undefined


def test_synthetic_views_move_the_label_and_train_end_to_end(tmp_path):
    import pytest
    import torch
    from avtrain.cache import load_cache
    from avtrain.data import DrivingFrames
    from avtrain.pathing import PATH_DISTANCES

    eps = [make_episode(tmp_path / "in", "ep_a", 12, "train"), make_episode(tmp_path / "in", "ep_b", 6, "val")]
    build_cache(eps, tmp_path / "cache", CacheSpec((32, 48), (8, 12)), workers=1)
    paths = np.zeros((18, len(PATH_DISTANCES), 2), np.float32)
    paths[:, :, 0] = PATH_DISTANCES
    np.save(tmp_path / "cache" / "paths.npy", paths)
    np.save(tmp_path / "cache" / "target_speed.npy", np.full(18, 8.0, np.float32))

    cache = load_cache(tmp_path / "cache")
    torch.manual_seed(0)
    ds = DrivingFrames(cache, np.arange(4), augment=True, target="path", synth=(1.0, 1.0, 0.0))
    samples = [ds[i] for i in range(4)]
    assert all(s["path"][-1, 1] != 0 and not s["depth_mask"].any() for s in samples)  # every frame moved
    with pytest.raises(ValueError):  # never on validation frames
        DrivingFrames(cache, np.arange(4), target="path", synth=(0.5, 1.0, 5.0))

    varied = DrivingFrames(cache, np.arange(4), augment=True, target="path", vary_pictures=True)
    plain = DrivingFrames(cache, np.arange(4), augment=True, target="path")
    pairs = [(varied[i % 4], plain[i % 4]) for i in range(40)]
    assert all((v["path"] == p["path"]).all() for v, p in pairs)  # the road stays where it was
    assert any(v["depth_mask"].sum() < p["depth_mask"].sum() for v, p in pairs)  # nothing asked behind a patch

    cfg = TrainConfig(cache=str(tmp_path / "cache"), out=str(tmp_path / "run"), epochs=1, batch_size=4, workers=0,
                      pretrained=False, device="cpu", recovery_fraction=0.2, target="path", use_speed=False,
                      synth_fraction=0.5, vary_pictures=True)
    assert np.isfinite(run_training(cfg, log=lambda *a: None)["best_val"])


def test_training_starts_from_a_checkpoint_and_refuses_one_with_other_inputs(tmp_path):
    from dataclasses import replace

    import pytest
    import torch
    eps = [make_episode(tmp_path / "in", "ep_a", 12, "train"), make_episode(tmp_path / "in", "ep_b", 6, "val")]
    build_cache(eps, tmp_path / "cache", CacheSpec((32, 48), (8, 12)), workers=1)
    cfg = TrainConfig(cache=str(tmp_path / "cache"), out=str(tmp_path / "base"), epochs=1, batch_size=4, workers=0,
                      pretrained=False, device="cpu")
    run_training(cfg, log=lambda *a: None)
    base = tmp_path / "base" / "last.pt"
    run_training(replace(cfg, out=str(tmp_path / "tuned"), init=str(base), lr=1e-9, seed=5), log=lambda *a: None)
    a, b = (torch.load(p, weights_only=False)["model"]["joint.0.weight"] for p in (base, tmp_path / "tuned" / "last.pt"))
    assert torch.allclose(a, b, atol=1e-5)  # hardly any learning rate: still the checkpoint, not a fresh start
    with pytest.raises(ValueError, match="use_speed"):
        run_training(replace(cfg, out=str(tmp_path / "bad"), init=str(base), use_speed=False), log=lambda *a: None)
