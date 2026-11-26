"""Training loop: weighted sampling, per-epoch validation, checkpoints and metrics."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from .cache import load_cache
from .data import COMMANDS, DrivingFrames, sampling_weights, select_frames
from .model import DrivingNet, driving_loss


@dataclass(frozen=True)
class TrainConfig:
    cache: str
    out: str
    epochs: int = 30
    batch_size: int = 128
    lr: float = 3e-4
    weight_decay: float = 1e-4
    depth_weight: float = 0.5
    steer_weight: float = 1.0
    accel_weight: float = 0.5
    recovery_fraction: float = 0.2
    include_start: bool = False  # also train on each episode's pull-away from rest (avtrain.data.select_frames)
    command_power: float = 0.0  # 0 = commands as recorded, 1 = drawn equally (avtrain.data.command_balance_weights)
    samples_per_epoch: int | None = None  # default: the number of training frames
    workers: int = 6
    pretrained: bool = True
    device: str = "cuda"
    seed: int = 0
    command_windows: dict | None = None  # filled from the cache's spec.json at training time


def _loader(ds, cfg: TrainConfig, sampler=None) -> DataLoader:
    return DataLoader(ds, batch_size=cfg.batch_size, sampler=sampler, shuffle=False, num_workers=cfg.workers,
                      pin_memory=cfg.device.startswith("cuda"), persistent_workers=cfg.workers > 0, drop_last=False)


def _to(batch: dict, device: str) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def evaluate(net: DrivingNet, loader: DataLoader, cfg: TrainConfig) -> dict:
    # Mean absolute errors over all frames, and steering MAE per command.
    net.eval()
    err, n, depth_sum, depth_n = np.zeros(2), 0, 0.0, 0
    per_cmd = np.zeros((len(COMMANDS), 2))  # sum of |steer err|, count
    for b in loader:
        b = _to(b, cfg.device)
        out = net(b["image"], b["command"], b["speed"])
        e = (out["control"] - b["target"]).abs()
        err += e.sum(0).cpu().numpy()
        n += len(e)
        m = b["depth_mask"]
        depth_sum += float((out["depth"] - b["depth"]).abs()[m].sum())
        depth_n += int(m.sum())
        for c in range(len(COMMANDS)):
            sel = b["command"] == c
            per_cmd[c] += [float(e[sel, 0].sum()), int(sel.sum())]
    mae = err / max(n, 1)
    res = {"val_steer_mae": mae[0], "val_accel_mae": mae[1], "val_depth_l1": depth_sum / max(depth_n, 1)}
    res["val_control"] = cfg.steer_weight * mae[0] + cfg.accel_weight * mae[1]  # model selection: controls only
    for c, name in enumerate(COMMANDS):
        res[f"val_steer_mae_{name}"] = per_cmd[c, 0] / per_cmd[c, 1] if per_cmd[c, 1] else float("nan")
    return res


def run_training(cfg: TrainConfig, log=print) -> dict:
    torch.manual_seed(cfg.seed)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = json.loads((Path(cfg.cache) / "spec.json").read_text())
    cfg = replace(cfg, command_windows=spec.get("command_windows", {"approach_m": 30.0, "exit_m": 5.0}))
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    cache = load_cache(Path(cfg.cache))
    train_rows = select_frames(cache.index, "train", cfg.include_start)
    val_rows = select_frames(cache.index, "val", cfg.include_start)
    if len(train_rows) == 0 or len(val_rows) == 0:
        raise ValueError(f"need train and val frames, got {len(train_rows)} / {len(val_rows)}")
    train_ds = DrivingFrames(cache, train_rows, augment=True)
    val_ds = DrivingFrames(cache, val_rows)
    weights = sampling_weights(cache.index.iloc[train_rows].reset_index(drop=True), cfg.recovery_fraction,
                               cfg.command_power)
    sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                    cfg.samples_per_epoch or len(train_rows), replacement=True,
                                    generator=torch.Generator().manual_seed(cfg.seed))
    train_dl, val_dl = _loader(train_ds, cfg, sampler), _loader(val_ds, cfg)
    net = DrivingNet(pretrained=cfg.pretrained).to(cfg.device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * len(train_dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps, pct_start=0.1)
    log(f"train {len(train_rows)} frames ({int((cache.index['phase'].iloc[train_rows] == 'recovery').sum())} "
        f"recovery, sampled at {cfg.recovery_fraction:.0%}), val {len(val_rows)}, {len(train_dl)} batches/epoch")
    best, best_epoch, fields = float("inf"), 0, None
    with open(out / "metrics.csv", "w", newline="") as fh:
        for epoch in range(1, cfg.epochs + 1):
            t0, net = time.monotonic(), net.train()
            sums, nb = {}, 0
            for b in train_dl:
                b = _to(b, cfg.device)
                loss, parts = driving_loss(net(b["image"], b["command"], b["speed"]), b, cfg.depth_weight,
                                           cfg.steer_weight, cfg.accel_weight)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                sums = {k: sums.get(k, 0.0) + v for k, v in parts.items()}
                nb += 1
            row = {"epoch": epoch, **{f"train_{k}": v / nb for k, v in sums.items()}, **evaluate(net, val_dl, cfg),
                   "lr": sched.get_last_lr()[0], "seconds": round(time.monotonic() - t0, 1)}
            if fields is None:
                fields = list(row)
                writer = csv.DictWriter(fh, fieldnames=fields)
                writer.writeheader()
            writer.writerow(row)
            fh.flush()
            state = {"model": net.state_dict(), "config": asdict(cfg), "epoch": epoch, "metrics": row}
            torch.save(state, out / "last.pt")
            if row["val_control"] < best:
                best, best_epoch = row["val_control"], epoch
                torch.save(state, out / "best.pt")
            log(f"epoch {epoch:3d}  train {row['train_total']:.4f}  val steer {row['val_steer_mae']:.4f} "
                f"accel {row['val_accel_mae']:.4f} depth {row['val_depth_l1']:.4f}  {row['seconds']:.0f}s"
                + ("  *" if best_epoch == epoch else ""))
    summary = {"best_val": best, "best_epoch": best_epoch, "train_frames": len(train_rows),
               "val_frames": len(val_rows)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary
