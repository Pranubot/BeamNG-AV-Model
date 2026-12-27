"""Train the driving policy on a frame cache (tools.build_train_cache).

    python -m tools.train --cache v1 --run-name depth05                    # lambda = 0.5
    python -m tools.train --cache v1 --run-name nodepth --depth-weight 0   # ablation
    python -m tools.train --cache v1 --run-name clean --recovery-fraction 0

Writes outputs/train/<run>/: config.json, metrics.csv (one row per epoch),
best.pt (lowest validation control error), last.pt and summary.json.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from dataclasses import fields

from avmap import config as cfg
from avtrain.train import TrainConfig, run_training
from tools.build_train_cache import CACHE_ROOT

RUN_ROOT = cfg.OUTPUT_DIR / "train"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", required=True, help="name under data/train_cache/")
    p.add_argument("--run-name", required=True)
    defaults = {f.name: f.default for f in fields(TrainConfig)}
    for name in ("epochs", "batch_size", "workers", "seed"):
        p.add_argument("--" + name.replace("_", "-"), type=int, default=defaults[name])
    for name in ("lr", "weight_decay", "depth_weight", "steer_weight", "accel_weight", "recovery_fraction",
                 "command_power", "synth_fraction", "synth_shift_m", "synth_yaw_deg", "history_m"):
        p.add_argument("--" + name.replace("_", "-"), type=float, default=defaults[name])
    p.add_argument("--samples-per-epoch", type=int, default=None)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--init", default=None, metavar="CHECKPOINT",
                   help="start from this .pt (same inputs and command windows); use a low --lr to keep what it knows")
    p.add_argument("--init-add-route", action="store_true",
                   help="with --init and --route-input: the start had no route inputs; add them without changing what it does")
    p.add_argument("--include-start", action="store_true", help="train on the pull-away from rest too")
    p.add_argument("--target", choices=("control", "path"), default="control",
                   help="control: steering/accel per frame; path: the next 20 m + speed (tools.build_path_targets)")
    p.add_argument("--no-speed-input", action="store_true", help="the model does not see the current speed")
    p.add_argument("--route-input", action="store_true",
                   help="the model also sees the distance to the next junction (index column to_junction_m)")
    p.add_argument("--route-shape", action="store_true",
                   help="with --route-input: also the planned route's shape around the car (tools.build_route_shapes)")
    p.add_argument("--route-heading", action="store_true",
                   help="with --route-shape: also how far the car points off the route's direction (compass)")
    p.add_argument("--vary-pictures", action="store_true",
                   help="stronger light, colour, shadow, blur and blocked-out patches (avtrain.augment)")
    p.add_argument("--spatial", action="store_true",
                   help="keep where things are in the picture instead of averaging it before the driving head")
    p.add_argument("--speed-weight", type=float, default=defaults["speed_weight"])
    p.add_argument("--lateral-weight", type=float, default=defaults["lateral_weight"],
                   help="path target: weight of the lateral (y) path error against forward (x)")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    out = RUN_ROOT / a.run_name
    if (out / "metrics.csv").exists():
        raise SystemExit(f"{out} already exists")
    if not (CACHE_ROOT / a.cache / "spec.json").exists():
        raise SystemExit(f"no cache {CACHE_ROOT / a.cache}; build it with tools.build_train_cache")
    conf = TrainConfig(cache=str(CACHE_ROOT / a.cache), out=str(out), epochs=a.epochs, batch_size=a.batch_size,
                       lr=a.lr, weight_decay=a.weight_decay, depth_weight=a.depth_weight,
                       steer_weight=a.steer_weight, accel_weight=a.accel_weight,
                       recovery_fraction=a.recovery_fraction, command_power=a.command_power,
                       include_start=a.include_start, target=a.target, use_speed=not a.no_speed_input,
                       use_route=a.route_input, route_shape=a.route_shape, route_heading=a.route_heading,
                       spatial=a.spatial, history_m=a.history_m, vary_pictures=a.vary_pictures,
                       init_add_route=a.init_add_route,
                       init=str(Path(a.init).resolve()) if a.init else None,
                       speed_weight=a.speed_weight, lateral_weight=a.lateral_weight,
                       synth_fraction=a.synth_fraction, synth_shift_m=a.synth_shift_m, synth_yaw_deg=a.synth_yaw_deg,
                       samples_per_epoch=a.samples_per_epoch,
                       workers=a.workers, pretrained=not a.no_pretrained, device=a.device, seed=a.seed)
    summary = run_training(conf, log=lambda m: print(m, flush=True))
    print(f"best epoch {summary['best_epoch']}: val score {summary['best_val']:.4f} -> {out / 'best.pt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
