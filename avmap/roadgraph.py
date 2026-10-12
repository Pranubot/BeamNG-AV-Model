"""Directed graph over the level's drivable roads, for planning routes offline.

Each road's spline control points are densified (centripetal Catmull-Rom) to
roughly `spacing` meters, consecutive samples become edges (both directions
unless the road is one-way), and roads are joined where they meet:

* an endpoint of one road lying within `end_tol` of another road's centerline
  (T-junctions, road continuations), and
* two roads whose centerlines cross within `cross_tol` at similar height
  (4-way intersections where neither road ends; the height check keeps
  overpasses apart).

This approximates BeamNG's own navgraph closely enough to plan which streets a
route uses. The AI still does its own path following on the real navgraph, so
every planned route has to be checked by actually driving it.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from .level import Road, points_in_polygon


def catmull_rom(points: np.ndarray, spacing: float) -> np.ndarray:
    # Centripetal Catmull-Rom through all control points, ~`spacing` m apart.
    # Interpolates every column (x, y, z, width); parameterized on xyz.
    if len(points) < 3:
        seg = np.linalg.norm(points[1, :3] - points[0, :3])
        n = max(int(np.ceil(seg / spacing)), 1)
        t = np.linspace(0.0, 1.0, n + 1)[:, None]
        return points[0] * (1 - t) + points[1] * t

    p = np.vstack([2 * points[0] - points[1], points, 2 * points[-1] - points[-2]])
    out = [points[:1]]
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]

        def knot(a, b):
            return max(np.linalg.norm(b[:3] - a[:3]) ** 0.5, 1e-6)

        t0, t1 = 0.0, knot(p0, p1)
        t2 = t1 + knot(p1, p2)
        t3 = t2 + knot(p2, p3)
        seg = np.linalg.norm(p2[:3] - p1[:3])
        n = max(int(np.ceil(seg / spacing)), 1)
        t = np.linspace(t1, t2, n + 1)[1:, None]
        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    return np.vstack(out)


@dataclass
class Route:
    nodes: list[int]
    points: np.ndarray  # Nx4: x, y, z, road width
    road_ids: list[str]  # road pid per point

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.diff(self.points[:, :3], axis=0), axis=1).sum())

    def resampled(self, spacing: float) -> np.ndarray:
        # Nx4 points every `spacing` m of arc length. Junction joins can step
        # slightly backwards (the nearest sample on the next road lies behind the
        # join), so samples that reverse direction are dropped first.
        pts = self.points
        keep = [0]
        for i in range(1, len(pts)):
            if np.linalg.norm(pts[i, :2] - pts[keep[-1], :2]) < 1e-6:
                continue
            if len(keep) >= 2:
                prev = pts[keep[-1], :2] - pts[keep[-2], :2]
                if np.dot(prev, pts[i, :2] - pts[keep[-1], :2]) < 0:
                    keep.pop()
            keep.append(i)
        pts = pts[keep]
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts[:, :3], axis=0), axis=1))])
        targets = np.arange(0.0, s[-1], spacing)
        return np.column_stack([np.interp(targets, s, pts[:, k]) for k in range(pts.shape[1])])


class RoadGraph:
    def __init__(
        self,
        roads: list[Road],
        bounds: tuple[float, float, float, float] | None = None,
        min_drivability: float = 0.5,
        spacing: float = 2.0,
        end_tol: float = 4.0,
        cross_tol: float = 1.5,
        max_dz: float = 2.5,
    ):
        # bounds = (xmin, ymin, xmax, ymax); roads entirely outside are dropped.
        self.graph = nx.DiGraph()
        pts, owner = [], []
        self.roads: dict[str, Road] = {}

        for road in roads:
            if road.drivability < min_drivability:
                continue
            if bounds is not None:
                x, y = road.nodes[:, 0], road.nodes[:, 1]
                if not ((x > bounds[0]) & (x < bounds[2]) & (y > bounds[1]) & (y < bounds[3])).any():
                    continue
            self.roads[road.pid] = road
            dense = catmull_rom(road.nodes, spacing)
            if road.looped:
                dense = np.vstack([dense, dense[:1]])
            base = len(pts)
            ids = list(range(base, base + len(dense)))
            pts.extend(dense)
            owner.extend([road.pid] * len(dense))
            if road.looped:
                ids[-1] = base  # close the loop on the first sample
            for a, b in zip(ids[:-1], ids[1:]):
                if a == b:
                    continue
                w = float(np.linalg.norm(pts[b][:3] - pts[a][:3]))
                fwd = not road.flip_direction
                if not road.one_way or fwd:
                    self.graph.add_edge(a, b, weight=w, road=road.pid)
                if not road.one_way or not fwd:
                    self.graph.add_edge(b, a, weight=w, road=road.pid)

        self.points = np.asarray(pts)
        self.owner = np.asarray(owner)
        self._tree = cKDTree(self.points[:, :2])
        self._join(end_tol, cross_tol, max_dz)

    def _connect(self, a: int, b: int) -> None:
        w = float(np.linalg.norm(self.points[a, :3] - self.points[b, :3]))
        self.graph.add_edge(a, b, weight=w, road="junction")
        self.graph.add_edge(b, a, weight=w, road="junction")

    def _join(self, end_tol: float, cross_tol: float, max_dz: float) -> None:
        # Road endpoints: first/last sample of each road run.
        is_end = np.zeros(len(self.points), dtype=bool)
        is_end[0] = is_end[-1] = True
        change = np.nonzero(self.owner[1:] != self.owner[:-1])[0]
        is_end[change] = is_end[change + 1] = True

        for i in np.nonzero(is_end)[0]:
            best: dict[str, tuple[float, int]] = {}
            for j in self._tree.query_ball_point(self.points[i, :2], end_tol):
                if self.owner[j] == self.owner[i] or abs(self.points[j, 2] - self.points[i, 2]) > max_dz:
                    continue
                d = float(np.linalg.norm(self.points[j, :2] - self.points[i, :2]))
                if d < best.get(self.owner[j], (np.inf, -1))[0]:
                    best[self.owner[j]] = (d, j)
            for _, j in best.values():
                self._connect(i, j)

        # Crossings: closest sample pair per road pair, within cross_tol.
        best_pair: dict[tuple[str, str], tuple[float, int, int]] = {}
        for i, j in self._tree.query_pairs(cross_tol):
            ri, rj = self.owner[i], self.owner[j]
            if ri == rj or abs(self.points[j, 2] - self.points[i, 2]) > max_dz:
                continue
            key = (ri, rj) if ri < rj else (rj, ri)
            d = float(np.linalg.norm(self.points[j, :2] - self.points[i, :2]))
            if d < best_pair.get(key, (np.inf, -1, -1))[0]:
                best_pair[key] = (d, i, j)
        for _, i, j in best_pair.values():
            self._connect(i, j)

    def nearest(self, xy) -> int:
        _, idx = self._tree.query(np.asarray(xy, dtype=float)[:2])
        return int(idx)

    def route_through(self, vias: list, closed: bool = False) -> Route:
        # Shortest directed path visiting each via point in order.
        stops = [self.nearest(v) for v in vias]
        if closed:
            stops.append(stops[0])
        nodes: list[int] = [stops[0]]
        for a, b in zip(stops[:-1], stops[1:]):
            try:
                leg = nx.shortest_path(self.graph, a, b, weight="weight")
            except nx.NetworkXNoPath:
                raise ValueError(f"no legal path from {self.points[a, :2].round(1)} "
                                 f"to {self.points[b, :2].round(1)}") from None
            nodes.extend(leg[1:])
        return Route(nodes, self.points[nodes], [str(self.owner[n]) for n in nodes])

    def inside_fraction(self, route: Route, polygon: np.ndarray) -> float:
        return float(points_in_polygon(route.points[:, :2], polygon[:, :2]).mean())
