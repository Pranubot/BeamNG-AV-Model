import io
import tarfile

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from avtrain.cache import (DEPTH_FAR_M, DEPTH_NEAR_M, CacheSpec, build_cache, extend_cache, inverse_depth_map,
                           load_cache, resize_rgb, tar_index)


def png(arr) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_inverse_depth_map_averages_valid_pixels_and_masks_empty_cells():
    d = np.zeros((8, 8), np.uint16)
    d[:4, :] = 10 * 500           # top half: 10 m
    d[4:, :4] = 0                 # bottom-left: invalid (sky / out of range)
    d[4:, 4:] = 1 * 500           # bottom-right: 1 m
    inv, mask = inverse_depth_map(d, units_per_m=500.0, out_hw=(2, 2))
    assert mask.tolist() == [[True, True], [False, True]]
    assert np.allclose(inv[0], 0.1) and np.isclose(inv[1, 1], 1.0) and inv[1, 0] == 0


def test_inverse_depth_map_clips_to_the_plan_range():
    d = np.full((4, 4), int(0.2 * 500), np.uint16)   # 0.2 m -> clipped to the near limit
    inv, _ = inverse_depth_map(d, 500.0, (1, 1))
    assert np.isclose(inv[0, 0], 1 / DEPTH_NEAR_M)
    d = np.full((4, 4), 120 * 500, np.uint16)        # 120 m -> clipped to the far limit
    inv, _ = inverse_depth_map(d, 500.0, (1, 1))
    assert np.isclose(inv[0, 0], 1 / DEPTH_FAR_M)


def test_resize_rgb_keeps_the_requested_size():
    out = resize_rgb(np.zeros((480, 640, 3), np.uint8), (168, 224))
    assert out.shape == (168, 224, 3) and out.dtype == np.uint8


def make_episode(root, name="ep_a", frames=5, split="train"):
    ep = root / name
    (ep / "shards").mkdir(parents=True)
    with tarfile.open(ep / "shards" / f"{name}-0000.tar", "w") as tf:
        for f in range(frames):
            for ext, data in ((".png", png(np.full((48, 64, 3), f * 10, np.uint8))),
                              (".depth.png", png(np.full((48, 64), 2000 + f, np.uint16)))):
                info = tarfile.TarInfo(f"{name}/{f:06d}{ext}")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    df = pd.DataFrame({
        "episode_id": name, "route_id": "r", "split": split, "frame": range(frames),
        "phase": ["clean"] * (frames - 1) + ["recovery"], "label_valid": [False] + [True] * (frames - 1),
        "command": "follow_lane", "steering_input": np.linspace(-0.1, 0.1, frames),
        "throttle_input": 0.2, "brake_input": 0.0, "speed": 8.0,
    })
    df.to_parquet(ep / "telemetry.parquet")
    return ep


def test_tar_index_maps_member_names_to_byte_ranges(tmp_path):
    ep = make_episode(tmp_path)
    idx = tar_index(sorted((ep / "shards").glob("*.tar")))
    path, off, size = idx["ep_a/000002.png"]
    with open(path, "rb") as f:
        f.seek(off)
        img = np.asarray(Image.open(io.BytesIO(f.read(size))))
    assert img[0, 0, 0] == 20


def test_build_cache_writes_every_frame_in_episode_order(tmp_path):
    eps = [make_episode(tmp_path / "in", "ep_a", 5), make_episode(tmp_path / "in", "ep_b", 3, "val")]
    spec = CacheSpec(image_hw=(24, 32), depth_hw=(6, 8))
    build_cache(eps, tmp_path / "cache", spec, workers=1)
    c = load_cache(tmp_path / "cache")
    assert len(c.index) == 8 and c.images.shape == (8, 24, 32, 3) and c.depth.shape == (8, 6, 8)
    assert list(c.index["episode_id"]) == ["ep_a"] * 5 + ["ep_b"] * 3
    assert c.images[2, 0, 0, 0] == 20 and c.images[5, 0, 0, 0] == 0  # ep_b frame 0
    assert np.isclose(c.depth[0, 0, 0], 500 / 2000, atol=1e-3)       # 4 m -> 0.25 1/m
    assert c.index["label_valid"].sum() == 6 and set(c.index["split"]) == {"train", "val"}


def test_dataset_pickles_the_cache_path_not_the_arrays(tmp_path):
    import pickle

    from avtrain.data import DrivingFrames
    build_cache([make_episode(tmp_path / "in", "ep_a", 5)], tmp_path / "cache", CacheSpec((24, 32), (6, 8)), 1)
    ds = DrivingFrames(load_cache(tmp_path / "cache"), np.arange(1, 5))
    blob = pickle.dumps(ds)
    assert len(blob) < 24 * 32 * 3 * 5  # smaller than the image array itself
    again = pickle.loads(blob)
    assert np.allclose(again[1]["image"].numpy(), ds[1]["image"].numpy())


def test_extend_cache_adds_episodes_and_leaves_the_base_usable(tmp_path):
    spec = CacheSpec(image_hw=(24, 32), depth_hw=(6, 8))
    a, b = make_episode(tmp_path / "in", "ep_a", 5), make_episode(tmp_path / "in", "ep_b", 3, "val")
    base, out = tmp_path / "base", tmp_path / "more"
    build_cache([a], base, spec, workers=1)
    before = np.array(load_cache(base).images)
    extend_cache(base, [b], out, workers=1)
    c, whole = load_cache(out), build_cache([a, b], tmp_path / "whole", spec, workers=1)
    assert np.array_equal(c.images, whole.images) and np.array_equal(c.depth, whole.depth)
    pd.testing.assert_frame_equal(c.index, whole.index)
    old = load_cache(base)
    assert len(old.index) == 5 and np.array_equal(old.images[:5], before)
    assert (base / "images.npy").samefile(out / "images.npy")  # no second copy
    with pytest.raises(ValueError, match="already extended"):
        extend_cache(base, [b], tmp_path / "again", workers=1)
    with pytest.raises(ValueError, match="already in"):
        extend_cache(out, [b], tmp_path / "twice", workers=1)
