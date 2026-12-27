"""Training loop: weighted sampling, per-epoch validation, checkpoints and metrics.

Two targets (avtrain.model): "control" (steering/accel per frame) and "path"
(the expert's next 20 m and its speed 1 s ahead). Each epoch's validation gives
a val_score (lower is better) that picks best.pt.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from .cache import FrameCache, load_cache
from .data import COMMANDS, DrivingFrames, sampling_weights, select_frames
from .model import DrivingNet, driving_loss, path_loss
from .pathing import PATH_DISTANCES

CORRECTION_AT = PATH_DISTANCES.index(8.0)  # path point compared for the correction ratio (pure-pursuit look-ahead)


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
    target: str = "control"  # "control" or "path"
    use_speed: bool = True   # speed input to the model (path models train without it)
    speed_weight: float = 0.1  # path target: weight of the target-speed L1 (m/s) against the path L1 (m)
    use_route: bool = False  # junction-distance input (avtrain.data.junction_feature)
    route_shape: bool = False  # with use_route: also the planned route's shape around the car (avtrain.routeshape)
    route_heading: bool = False  # with route_shape: also the car's direction against the route's (RouteShape.turned)
    lateral_weight: float = 1.0  # path target: weight of the lateral (y) path error against forward (x)
    synth_fraction: float = 0.0  # path target: share of training frames re-rendered off-centre (avtrain.synth)
    synth_shift_m: float = 1.0   # synthetic views: sideways shift drawn from +-this
    synth_yaw_deg: float = 5.0   # synthetic views: yaw drawn from +-this
    vary_pictures: bool = False  # stronger picture variation (avtrain.augment) instead of the mild jitter
    init: str | None = None  # checkpoint to start from (fine-tuning) instead of ImageNet weights
    init_add_route: bool = False  # init has no route inputs: keep all it knows, let the new inputs start silent
    history_m: float = 0.0  # > 0: also show the picture from this many metres earlier (avtrain.data.earlier_rows)
    spatial: bool = False  # the path/control head sees the picture's layout, not its average (avtrain.model)


def _loader(ds, cfg: TrainConfig, sampler=None) -> DataLoader:
    return DataLoader(ds, batch_size=cfg.batch_size, sampler=sampler, shuffle=False, num_workers=cfg.workers,
                      pin_memory=cfg.device.startswith("cuda"), persistent_workers=cfg.workers > 0, drop_last=False)


def _to(batch: dict, device: str) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def _rows(cache: FrameCache, split: str, cfg: TrainConfig) -> np.ndarray:
    rows = select_frames(cache.index, split, cfg.include_start)
    if cfg.target == "path":
        ok = np.isfinite(cache.paths[rows]).all(axis=(1, 2)) & np.isfinite(cache.target_speed[rows])
        rows = rows[ok]
    return rows


def _loss(net: DrivingNet, b: dict, cfg: TrainConfig) -> tuple[torch.Tensor, dict]:
    out = net(b["image"], b["command"], b["speed"], b["route"], b.get("past"))
    if cfg.target == "path":
        return path_loss(out, b, cfg.depth_weight, cfg.speed_weight, cfg.lateral_weight)
    return driving_loss(out, b, cfg.depth_weight, cfg.steer_weight, cfg.accel_weight)


@torch.no_grad()
def evaluate(net: DrivingNet, loader: DataLoader, cfg: TrainConfig) -> dict:
    # Mean absolute errors over all frames and per command; val_score picks best.pt.
    net.eval()
    n_err = 3 if cfg.target == "path" else 2  # path: mean point L1, final point L1, speed | control: steer, accel
    err, n, depth_sum, depth_n = np.zeros(n_err), 0, 0.0, 0
    per_cmd = np.zeros((len(COMMANDS), 2))  # sum of the main error, count
    pred_label, label_sq = 0.0, 0.0  # correction ratio sums over recovery frames
    for b in loader:
        b = _to(b, cfg.device)
        out = net(b["image"], b["command"], b["speed"], b["route"], b.get("past"))
        if cfg.target == "path":
            pt = (out["path"] - b["path"]).norm(dim=2)  # B x K point distances (m)
            e = torch.stack([pt.mean(1), pt[:, -1], (out["speed"] - b["target_speed"]).abs()], 1)
            rec = b["recovery"]
            y_pred, y_label = out["path"][rec, CORRECTION_AT, 1], b["path"][rec, CORRECTION_AT, 1]
            pred_label += float((y_pred * y_label).sum())
            label_sq += float((y_label ** 2).sum())
        else:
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
    res = {"val_depth_l1": depth_sum / max(depth_n, 1)}
    if cfg.target == "path":
        res.update(val_path_l1=mae[0], val_path_end_l1=mae[1], val_speed_mae=mae[2])
        # How much of the expert's lateral correction the model reproduces on recovery
        # frames: least-squares slope of predicted vs labelled y at 8 m, through the
        # origin (1 = all of it, 0 = drives straight on). README gate for p3: >= 0.7.
        # ponytail: the label's y also holds road curvature, so bends count as
        # "correction" too; subtract the clean-path y at the same spot if that skews it.
        res["val_correction_ratio"] = pred_label / label_sq if label_sq > 0 else float("nan")
        res["val_score"] = mae[0] + cfg.speed_weight * mae[2]
        main = "val_path_l1"
    else:
        res.update(val_steer_mae=mae[0], val_accel_mae=mae[1])
        res["val_control"] = res["val_score"] = cfg.steer_weight * mae[0] + cfg.accel_weight * mae[1]
        main = "val_steer_mae"
    for c, name in enumerate(COMMANDS):
        res[f"{main}_{name}"] = per_cmd[c, 0] / per_cmd[c, 1] if per_cmd[c, 1] else float("nan")
    return res


def _epoch_line(epoch: int, row: dict, cfg: TrainConfig) -> str:
    if cfg.target == "path":
        val = (f"val path {row['val_path_l1']:.3f} m (end {row['val_path_end_l1']:.2f}) "
               f"speed {row['val_speed_mae']:.2f} correction {row['val_correction_ratio']:.2f}")
    else:
        val = f"val steer {row['val_steer_mae']:.4f} accel {row['val_accel_mae']:.4f}"
    return f"epoch {epoch:3d}  train {row['train_total']:.4f}  {val} depth {row['val_depth_l1']:.4f}  {row['seconds']:.0f}s"


INIT_MUST_MATCH = {"target": "control", "use_speed": True, "use_route": False, "spatial": False, "history_m": 0.0,
                   "route_shape": False, "route_heading": False}  # and defaults


def load_init(net: torch.nn.Module, cfg: TrainConfig) -> None:
    # The same network with the same inputs, or the weights would mean something else.
    state = torch.load(cfg.init, map_location="cpu", weights_only=False)
    theirs = state.get("config", {})
    added = ("use_route", "route_shape", "route_heading") if cfg.init_add_route else ()
    if cfg.init_add_route and (theirs.get("use_route") or not cfg.use_route):
        raise ValueError("init_add_route is for a start without route inputs and a run with them")
    for k, default in INIT_MUST_MATCH.items():
        if k not in added and theirs.get(k, default) != getattr(cfg, k):
            raise ValueError(f"{cfg.init} was trained with {k}={theirs.get(k, default)}, this run has {getattr(cfg, k)}")
    windows = theirs.get("command_windows")
    if windows and windows != cfg.command_windows:
        raise ValueError(f"{cfg.init} was trained with command windows {windows}, this cache has {cfg.command_windows}")
    weights = dict(state["model"])
    if cfg.init_add_route:
        # The route features are the last columns of the first joint layer: at zero, the network
        # plans exactly as the start did until training finds a use for them.
        own = net.state_dict()
        old, joint = weights["joint.0.weight"], torch.zeros_like(own["joint.0.weight"]).cpu()
        joint[:, :old.shape[1]] = old
        weights["joint.0.weight"] = joint
        weights.update({k: v for k, v in own.items() if k.startswith("route_fc.")})
    net.load_state_dict(weights)


def run_training(cfg: TrainConfig, log=print) -> dict:
    torch.manual_seed(cfg.seed)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = json.loads((Path(cfg.cache) / "spec.json").read_text())
    cfg = replace(cfg, command_windows=spec.get("command_windows", {"approach_m": 30.0, "exit_m": 5.0}))
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    cache = load_cache(Path(cfg.cache))
    train_rows, val_rows = _rows(cache, "train", cfg), _rows(cache, "val", cfg)
    if len(train_rows) == 0 or len(val_rows) == 0:
        raise ValueError(f"need train and val frames, got {len(train_rows)} / {len(val_rows)}")
    train_ds = DrivingFrames(cache, train_rows, augment=True, target=cfg.target, use_route=cfg.use_route,
                             synth=(cfg.synth_fraction, cfg.synth_shift_m, cfg.synth_yaw_deg),
                             vary_pictures=cfg.vary_pictures, history_m=cfg.history_m, route_shape=cfg.route_shape,
                             route_heading=cfg.route_heading)
    val_ds = DrivingFrames(cache, val_rows, target=cfg.target, use_route=cfg.use_route, history_m=cfg.history_m,
                           route_shape=cfg.route_shape, route_heading=cfg.route_heading)
    weights = sampling_weights(cache.index.iloc[train_rows].reset_index(drop=True), cfg.recovery_fraction,
                               cfg.command_power)
    sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                    cfg.samples_per_epoch or len(train_rows), replacement=True,
                                    generator=torch.Generator().manual_seed(cfg.seed))
    train_dl, val_dl = _loader(train_ds, cfg, sampler), _loader(val_ds, cfg)
    net = DrivingNet(pretrained=cfg.pretrained, head=cfg.target, use_speed=cfg.use_speed,
                     use_route=cfg.use_route, use_history=cfg.history_m > 0, route_shape=cfg.route_shape,
                     route_heading=cfg.route_heading,
                     spatial_hw=cache.images.shape[1:3] if cfg.spatial else None).to(cfg.device)
    if cfg.init:
        load_init(net, cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * len(train_dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps, pct_start=0.1)
    log(f"{cfg.target} model: train {len(train_rows)} frames "
        f"({int((cache.index['phase'].iloc[train_rows] == 'recovery').sum())} recovery, sampled at "
        f"{cfg.recovery_fraction:.0%}), val {len(val_rows)}, {len(train_dl)} batches/epoch")
    best, best_epoch, writer = float("inf"), 0, None
    with open(out / "metrics.csv", "w", newline="") as fh:
        for epoch in range(1, cfg.epochs + 1):
            t0, net = time.monotonic(), net.train()
            sums, nb = {}, 0
            for b in train_dl:
                loss, parts = _loss(net, _to(b, cfg.device), cfg)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                sums = {k: sums.get(k, 0.0) + v for k, v in parts.items()}
                nb += 1
            row = {"epoch": epoch, **{f"train_{k}": v / nb for k, v in sums.items()}, **evaluate(net, val_dl, cfg),
                   "lr": sched.get_last_lr()[0], "seconds": round(time.monotonic() - t0, 1)}
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            fh.flush()
            state = {"model": net.state_dict(), "config": asdict(cfg), "epoch": epoch, "metrics": row}
            torch.save(state, out / "last.pt")
            if row["val_score"] < best:
                best, best_epoch = row["val_score"], epoch
                torch.save(state, out / "best.pt")
            log(_epoch_line(epoch, row, cfg) + ("  *" if best_epoch == epoch else ""))
    summary = {"best_val": best, "best_epoch": best_epoch, "train_frames": len(train_rows),
               "val_frames": len(val_rows)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary
