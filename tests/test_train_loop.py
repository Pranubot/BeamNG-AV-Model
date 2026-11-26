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
