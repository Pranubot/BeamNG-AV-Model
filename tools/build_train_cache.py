"""Build the training frame cache (avtrain.cache) from stage-1 runs.

    python -m tools.build_train_cache data/stage1/cov1 data/stage1/cov1_retry2 --name v1

Every episode with telemetry.parquet under each run (or a single episode dir)
is decoded once into data/train_cache/<name>/. Episodes without
telemetry.parquet (interrupted runs) are skipped with a warning.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from avmap import config as cfg
from avtrain.cache import CacheSpec, build_cache, extend_cache

log = logging.getLogger("build_train_cache")
CACHE_ROOT = cfg.REPO_ROOT / "data" / "train_cache"


def episode_dirs(paths: list[str]) -> list[Path]:
    out = []
    for p in map(Path, paths):
        eps = [p] if (p / "shards").is_dir() else sorted(d for d in (p / "episodes").iterdir() if d.is_dir())
        for ep in eps:
            if (ep / "telemetry.parquet").exists():
                out.append(ep)
            else:
                log.warning("skip %s: no telemetry.parquet (interrupted episode)", ep)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="data/stage1/<run> or episode dirs")
    p.add_argument("--name", required=True, help="cache name under data/train_cache/")
    p.add_argument("--image-size", type=int, nargs=2, default=CacheSpec().image_hw, metavar=("H", "W"))
    p.add_argument("--extend", default=None, metavar="CACHE",
                   help="start from this cache's frames (hard links, no second copy) and add the runs to them")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = CACHE_ROOT / args.name
    if (out / "spec.json").exists():
        raise SystemExit(f"{out} already exists")
    eps = episode_dirs(args.runs)
    if not eps:
        raise SystemExit("no episodes found")
    h, w = args.image_size
    spec = CacheSpec((h, w), (h // 4, w // 4))
    log.info("%d episodes -> %s", len(eps), out)
    t0 = time.monotonic()
    if args.extend:
        cache = extend_cache(CACHE_ROOT / args.extend, eps, out, workers=args.workers, log=log.info)
    else:
        cache = build_cache(eps, out, spec, workers=args.workers, log=log.info)
    idx = cache.index
    log.info("%d frames (%d valid) in %.0f s; by split %s", len(idx), int(idx["label_valid"].sum()),
             time.monotonic() - t0, idx[idx["label_valid"]].groupby("split").size().to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main())
