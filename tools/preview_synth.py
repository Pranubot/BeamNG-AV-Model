"""Look at synthetic recovery views (avtrain.synth) before training on them.

    python -m tools.preview_synth v2                    # 4 random train frames with path labels
    python -m tools.preview_synth v2 --rows 120 4410    # specific cache rows

Writes outputs/preview_synth_<cache>.png: one row per frame, one column per pose
(original, shifted left/right, yawed left/right), each with its path label drawn
on the road. Check that the re-rendered road looks plausible and that the label
still lies on it. The original column checks the drawing itself: if its path
floats above or sinks below the road, adjust --camera-height.
"""

from __future__ import annotations

import argparse
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_closing

from avmap import config as cfg
from avtrain.cache import load_cache
from avtrain.synth import CAMERA_XY, FOV_Y_DEG, shifted_path, shifted_view
from tools.build_train_cache import CACHE_ROOT


def project_path(path: np.ndarray, hw: tuple[int, int], camera_height: float) -> np.ndarray:
    # Path points (vehicle frame, on the ground) -> pixel (u, v); points behind the camera dropped
    h, w = hw
    f = (h / 2) / math.tan(math.radians(FOV_Y_DEG) / 2)
    x, y = path[:, 0] - CAMERA_XY[0], path[:, 1] - CAMERA_XY[1]
    ok = x > 0.5
    return np.column_stack([(w - 1) / 2 - f * y[ok] / x[ok], (h - 1) / 2 + f * camera_height / x[ok]])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cache", help="name under data/train_cache/ (needs path targets)")
    p.add_argument("--rows", type=int, nargs="*", help="cache rows to show (default: random train frames)")
    p.add_argument("--n", type=int, default=4, help="number of random frames")
    p.add_argument("--shift", type=float, default=1.0, help="sideways shift for the shifted columns (m)")
    p.add_argument("--yaw", type=float, default=5.0, help="yaw for the yawed columns (deg)")
    p.add_argument("--camera-height", type=float, default=1.3, help="camera height above the road, for drawing (m)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    if not (CACHE_ROOT / a.cache / "spec.json").exists():
        raise SystemExit(f"no cache {CACHE_ROOT / a.cache}; build it with tools.build_train_cache "
                         "(or copy one over: the caches are not in git)")
    cache = load_cache(CACHE_ROOT / a.cache)
    if cache.paths is None:
        raise SystemExit("cache has no path targets; run tools.build_path_targets")
    rows = a.rows
    if not rows:
        ok = np.flatnonzero((cache.index["split"] == "train").to_numpy() & np.isfinite(cache.paths).all(axis=(1, 2)))
        rows = np.random.default_rng(a.seed).choice(ok, size=min(a.n, len(ok)), replace=False).tolist()
    poses = [("original", 0.0, 0.0), (f"{a.shift:g} m left", a.shift, 0.0), (f"{a.shift:g} m right", -a.shift, 0.0),
             (f"{a.yaw:g}° left", 0.0, math.radians(a.yaw)), (f"{a.yaw:g}° right", 0.0, -math.radians(a.yaw))]

    fig, axes = plt.subplots(len(rows), len(poses), figsize=(3.2 * len(poses), 2.6 * len(rows)), squeeze=False)
    for i, r in enumerate(rows):
        rgb, depth, path = np.array(cache.images[r]), cache.depth[r], cache.paths[r]
        for j, (name, shift, yaw) in enumerate(poses):
            img, seen = shifted_view(rgb, depth, shift, yaw) if (shift or yaw) else (rgb, None)
            uv = project_path(shifted_path(path, shift, yaw), rgb.shape[:2], a.camera_height)
            ax = axes[i, j]
            ax.imshow(img)
            if seen is not None:  # hatch real gaps (hole-filled, not seen); 1-px cracks closed first
                gaps = ~binary_closing(seen, structure=np.ones((3, 3)), border_value=1)
                ax.contourf(gaps, levels=[0.5, 1], colors="none", hatches=["////"])
            ax.plot(uv[:, 0], uv[:, 1], "o-", color="#ff3b30", ms=3, lw=1.5)
            ax.set_xlim(0, rgb.shape[1] - 1)
            ax.set_ylim(rgb.shape[0] - 1, 0)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"row {r}: {name}" if j == 0 else name, fontsize=9)
    fig.tight_layout()
    out = cfg.OUTPUT_DIR / f"preview_synth_{a.cache}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
