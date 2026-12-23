"""Right road edge along a planned route, from the side-by-side lanes of the AI navgraph.

A route's width column comes from the one navgraph segment it follows. On wide
city roads the level stores each direction (or each lane) as its own segment,
so that width can be a single lane, and at some segment ends (test_03/05/08
starts) it tapers to ~3 m on a four-lane road. A drive monitor that uses it as
the road edge stops cars that are still on the tarmac.

right_edge() widens it with every roughly parallel segment on the right at the
same height that touches the edge found so far (chained, so a road across a
median or an overpass above does not count). It cannot see walls between lanes;
the monitor's collision rule covers those.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import grey_closing, grey_opening
from scipy.spatial import cKDTree

from .roadgraph import catmull_rom

MAX_OFFSET_M = 12.0  # look this far right of the route centre line
MAX_DZ_M = 2.0       # same deck: overpasses and underpasses are ignored
MIN_COS = 0.9        # parallel (either direction) within ~25 deg
GAP_M = 1.0          # neighbouring segments this close count as the same tarmac
GAP_POINTS = 11      # narrower stretches shorter than this many route points are filled
SPIKE_POINTS = 7     # ...then wider stretches shorter than this are dropped
ALONG_M = 1.5        # samples within this distance along the route belong to the cross-section


def _directions(xy: np.ndarray, k: int = 2) -> np.ndarray:
    n = len(xy)
    idx = np.arange(n)
    d = xy[np.minimum(idx + k, n - 1)] - xy[np.maximum(idx - k, 0)]
    norm = np.linalg.norm(d, axis=1, keepdims=True)
    return d / np.where(norm > 0, norm, 1.0)


def right_edge(points: np.ndarray, roads, max_offset: float = MAX_OFFSET_M, max_dz: float = MAX_DZ_M,
               min_cos: float = MIN_COS, gap: float = GAP_M) -> np.ndarray:
    """Per route point: distance (m) from the centre line to the right road edge.

    points: route Nx4 (x, y, z, width); roads: avmap.level Road objects (nodes Nx4,
    width in column 3). Never less than the route's own half width.
    """
    pts = np.asarray(points, dtype=np.float64)
    samples, dirs = [], []
    for road in roads:
        if getattr(road, "drivability", 1.0) <= 0 or len(road.nodes) < 2:
            continue
        dense = catmull_rom(np.asarray(road.nodes, dtype=np.float64), 1.0)
        if len(dense) < 2:
            continue
        samples.append(dense)
        dirs.append(_directions(dense[:, :2]))
    edge = pts[:, 3] / 2.0
    if not samples:
        return edge
    allp, alld = np.vstack(samples), np.vstack(dirs)
    tree = cKDTree(allp[:, :2])
    rdir = _directions(pts[:, :2])
    right = np.column_stack([rdir[:, 1], -rdir[:, 0]])
    for i, near in enumerate(tree.query_ball_point(pts[:, :2], max_offset + 0.5)):
        if not near:
            continue
        q = allp[near]
        rel = q[:, :2] - pts[i, :2]
        off = rel @ right[i]
        along = rel @ rdir[i]
        ok = ((off > 0) & (np.abs(along) <= ALONG_M) & (np.abs(q[:, 2] - pts[i, 2]) <= max_dz)
              & (np.abs(alld[near] @ rdir[i]) >= min_cos))
        e = edge[i]
        spans = [(o - h, o + h) for o, h in zip(off[ok], q[ok, 3] / 2.0)]
        grown = True
        while grown:  # chain touching segments outward until nothing extends the edge
            grown = False
            for lo, hi in spans:
                if lo <= e + gap and hi > e + 1e-6:
                    e, grown = hi, True
        edge[i] = e
    # Lanes that split or merge leave gaps of a few points, and junction samples can
    # chain onto a side road for a point or two: fill the gaps, then drop the spikes.
    edge = grey_opening(grey_closing(edge, GAP_POINTS, mode="nearest"), SPIKE_POINTS, mode="nearest")
    return np.maximum(edge, pts[:, 3] / 2.0)
