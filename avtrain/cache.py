"""Training frame cache: every episode frame decoded and downsized once.

Decoding two 640x480 PNGs per sample every epoch would bound training speed,
so tools.build_train_cache writes fixed-size arrays instead:

    images.npy   N x H x W x 3 uint8 RGB (memory-mapped)
    depth.npy    N x h x w float16 inverse depth (1/m), 0 = no valid depth
    index.parquet one row per frame: episode, split, phase, labels, command, speed
    spec.json    shapes and the depth range

Rows follow the episode order given and frame order within each episode.
"""

from __future__ import annotations

import io
import json
import os
import tarfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

DEPTH_NEAR_M = 0.5   # plan section 8: clip ~0.5-80 m, predict inverse depth
DEPTH_FAR_M = 80.0
DEPTH_UNITS_PER_M = 500.0  # stage-1 depth PNGs (avmap.episode)
INDEX_COLUMNS = ["episode_id", "route_id", "split", "frame", "phase", "label_valid", "command",
                 "steering_input", "throttle_input", "brake_input", "speed"]


@dataclass(frozen=True)
class CacheSpec:
    image_hw: tuple[int, int] = (168, 224)  # 640x480 scaled to keep 4:3
    depth_hw: tuple[int, int] = (42, 56)    # 1/4 of the image (plan: predict at 1/4 resolution)


@dataclass(frozen=True)
class FrameCache:
    images: np.ndarray
    depth: np.ndarray
    index: pd.DataFrame
    spec: CacheSpec
    path: Path | None = None  # set by load_cache; lets DataLoader workers reopen the memmaps
    paths: np.ndarray | None = None         # N x K x 2 path labels (tools.build_path_targets), NaN = none
    target_speed: np.ndarray | None = None  # N speed 1 s ahead, NaN = none
    route_shape: np.ndarray | None = None   # N x S route directions around the car (tools.build_route_shapes)
    route_turned: np.ndarray | None = None  # N car direction against the route's, radians, + = left (same tool)


def resize_rgb(rgb: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    h, w = out_hw
    return np.asarray(Image.fromarray(rgb[:, :, :3]).resize((w, h), Image.BILINEAR, reducing_gap=2.0))


def inverse_depth_map(depth_u16: np.ndarray, units_per_m: float, out_hw: tuple[int, int]
                      ) -> tuple[np.ndarray, np.ndarray]:
    # Mean inverse depth of the valid pixels in each output cell (box filter on
    # value and weight separately, so invalid pixels don't drag cells to 0).
    valid = depth_u16 > 0
    meters = np.clip(depth_u16.astype(np.float32) / units_per_m, DEPTH_NEAR_M, DEPTH_FAR_M)
    inv = np.where(valid, 1.0 / meters, 0.0).astype(np.float32)
    h, w = out_hw
    num = np.asarray(Image.fromarray(inv, mode="F").resize((w, h), Image.BOX))
    den = np.asarray(Image.fromarray(valid.astype(np.float32), mode="F").resize((w, h), Image.BOX))
    mask = den > 0.5  # most of the cell has depth
    return np.where(mask, num / np.maximum(den, 1e-6), 0.0).astype(np.float32), mask


def tar_index(shards: list[Path]) -> dict[str, tuple[Path, int, int]]:
    out = {}
    for path in shards:
        with tarfile.open(path) as tf:
            for m in tf.getmembers():
                out[m.name] = (path, m.offset_data, m.size)
    return out


def _read(entry: tuple[Path, int, int]) -> bytes:
    path, off, size = entry
    with open(path, "rb") as f:
        f.seek(off)
        return f.read(size)


def _episode_rows(ep_dir: Path) -> pd.DataFrame:
    df = pd.read_parquet(Path(ep_dir) / "telemetry.parquet")
    missing = [c for c in INDEX_COLUMNS if c not in df]
    if missing:
        raise ValueError(f"{ep_dir}: telemetry lacks {missing}")
    return df[INDEX_COLUMNS].sort_values("frame").reset_index(drop=True)


def _decode_episode(args) -> tuple[np.ndarray, np.ndarray]:
    ep_dir, spec = args
    ep_dir = Path(ep_dir)
    rows = _episode_rows(ep_dir)
    idx = tar_index(sorted((ep_dir / "shards").glob("*.tar")))
    ep_id = rows["episode_id"].iloc[0]
    imgs = np.zeros((len(rows), *spec.image_hw, 3), np.uint8)
    deps = np.zeros((len(rows), *spec.depth_hw), np.float16)
    for i, f in enumerate(rows["frame"]):
        key = f"{ep_id}/{int(f):06d}"
        rgb = np.asarray(Image.open(io.BytesIO(_read(idx[key + ".png"]))).convert("RGB"))
        imgs[i] = resize_rgb(rgb, spec.image_hw)
        d = np.asarray(Image.open(io.BytesIO(_read(idx[key + ".depth.png"]))))
        deps[i] = inverse_depth_map(d, DEPTH_UNITS_PER_M, spec.depth_hw)[0]
    return imgs, deps


def build_cache(episode_dirs: list[Path], out: Path, spec: CacheSpec = CacheSpec(), workers: int = 6,
                log=print) -> FrameCache:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [_episode_rows(ep) for ep in episode_dirs]
    n = sum(len(r) for r in rows)
    images = np.lib.format.open_memmap(out / "images.npy", "w+", np.uint8, (n, *spec.image_hw, 3))
    depth = np.lib.format.open_memmap(out / "depth.npy", "w+", np.float16, (n, *spec.depth_hw))
    _fill(images, depth, 0, episode_dirs, spec, workers, log)
    pd.concat(rows, ignore_index=True).to_parquet(out / "index.parquet")
    (out / "spec.json").write_text(json.dumps({**asdict(spec), "depth_near_m": DEPTH_NEAR_M,
                                               "depth_far_m": DEPTH_FAR_M,
                                               "episodes": [str(e) for e in episode_dirs]}, indent=1))
    return load_cache(out)


def _fill(images, depth, start: int, episode_dirs: list[Path], spec: CacheSpec, workers: int, log) -> None:
    jobs = [(str(ep), spec) for ep in episode_dirs]
    pool = ProcessPoolExecutor(workers) if workers > 1 else None
    results = pool.map(_decode_episode, jobs) if pool else map(_decode_episode, jobs)
    for ep, (imgs, deps) in zip(episode_dirs, results):
        images[start:start + len(imgs)] = imgs
        depth[start:start + len(deps)] = deps
        start += len(imgs)
        log(f"  {Path(ep).name}: {len(imgs)} frames")
    if pool:
        pool.shutdown()
    images.flush()
    depth.flush()


def _grow_npy(path: Path, rows: int) -> None:
    # Make a .npy file longer along axis 0 without touching the rows it has
    # (numpy pads the header so that the first dimension can grow in place).
    with open(path, "r+b") as f:
        version = np.lib.format.read_magic(f)
        if version != (1, 0):
            raise ValueError(f"{path}: unsupported npy version {version}")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        data_at = f.tell()
        header = io.BytesIO()
        np.lib.format.write_array_header_1_0(header, {"shape": (rows, *shape[1:]), "fortran_order": fortran,
                                                      "descr": np.lib.format.dtype_to_descr(dtype)})
        if fortran or rows < shape[0] or len(header.getvalue()) != data_at:
            raise ValueError(f"{path}: can't grow {shape} to {rows} rows in place")
        f.truncate(data_at + int(np.prod((rows, *shape[1:]), dtype=np.int64)) * dtype.itemsize)
        f.seek(0)
        f.write(header.getvalue())


def extend_cache(base: Path, episode_dirs: list[Path], out: Path, workers: int = 6, log=print) -> FrameCache:
    """New cache = base's frames plus more episodes, without a second copy of the frames.

    images.npy and depth.npy are hard links to base's files, grown at the end.
    base stays usable: its index never points at the new rows. Labels
    (tools.relabel_commands, tools.build_path_targets) must be made for the new cache.
    """
    base, out = Path(base), Path(out)
    old = load_cache(base)
    n, spec, raw = len(old.index), old.spec, json.loads((base / "spec.json").read_text())
    if len(old.images) != n or len(old.depth) != n:
        raise ValueError(f"{base} was already extended; extend the newest cache instead")
    rows = [_episode_rows(ep) for ep in episode_dirs]
    clash = set(old.index["episode_id"]) & {r["episode_id"].iloc[0] for r in rows}
    if clash:
        raise ValueError(f"already in {base}: {sorted(clash)[:3]}")
    index = pd.concat([old.index[INDEX_COLUMNS], *rows], ignore_index=True)
    del old  # Windows can't resize a file that is still memory-mapped
    out.mkdir(parents=True)
    for name in ("images.npy", "depth.npy"):
        os.link(base / name, out / name)
        _grow_npy(out / name, len(index))
    _fill(np.load(out / "images.npy", mmap_mode="r+"), np.load(out / "depth.npy", mmap_mode="r+"),
          n, episode_dirs, spec, workers, log)
    index.to_parquet(out / "index.parquet")
    keep = {k: raw[k] for k in (*asdict(spec), "depth_near_m", "depth_far_m")}
    (out / "spec.json").write_text(json.dumps({**keep, "extends": base.name, "episodes":
                                               raw["episodes"] + [str(e) for e in episode_dirs]}, indent=1))
    return load_cache(out)


def load_cache(path: Path) -> FrameCache:
    path = Path(path)
    raw = json.loads((path / "spec.json").read_text())
    spec = CacheSpec(tuple(raw["image_hw"]), tuple(raw["depth_hw"]))
    optional = {name: np.load(path / f"{name}.npy") if (path / f"{name}.npy").exists() else None
                for name in ("paths", "target_speed", "route_shape", "route_turned")}
    return FrameCache(np.load(path / "images.npy", mmap_mode="r"), np.load(path / "depth.npy", mmap_mode="r"),
                      pd.read_parquet(path / "index.parquet"), spec, path, **optional)
