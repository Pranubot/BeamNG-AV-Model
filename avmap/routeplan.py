"""Route planning for training data: decision points, maneuvers, commands, generation.

Commands follow the collection plan: ``follow_lane`` everywhere except around a
junction where the road graph branches, where the planned path's heading change
gives ``left`` / ``right`` / ``straight``. The command is active from
``approach_m`` before the junction until ``exit_m`` after it, and is derived from
the plan, never from what the driver did.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import networkx as nx
import numpy as np

from .level import Road, points_in_polygon
from .roadgraph import RoadGraph

TURN_THRESHOLD_DEG = 35.0
HEADING_WINDOW_M = 20.0


@dataclass(frozen=True)
class Maneuver:
    junction_m: float  # arc length of the junction centre along the route
    start_m: float  # command becomes active
    end_m: float  # command ends (back to follow_lane)
    command: str
    turn_deg: float  # signed heading change across the junction, CCW positive

    def to_dict(self) -> dict:
        return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def classify_turn(deg: float) -> str:
    if deg > TURN_THRESHOLD_DEG:
        return "left"
    if deg < -TURN_THRESHOLD_DEG:
        return "right"
    return "straight"


def arc_length(xy: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])


def cluster_indices(idx: list[int], s: np.ndarray, gap_m: float = 15.0) -> list[tuple[int, int]]:
    # Group sorted route indices whose arc lengths are within gap_m of the previous one.
    out: list[tuple[int, int]] = []
    for i in sorted(idx):
        if out and s[i] - s[out[-1][1]] <= gap_m:
            out[-1] = (out[-1][0], i)
        else:
            out.append((i, i))
    return out


def heading_at(xy: np.ndarray, s: np.ndarray, at_m: float, forward: bool) -> float:
    # Heading (rad) of the path segment HEADING_WINDOW_M before/after at_m.
    a, b = (at_m, at_m + HEADING_WINDOW_M) if forward else (at_m - HEADING_WINDOW_M, at_m)
    pa = np.array([np.interp(np.clip(a, 0, s[-1]), s, xy[:, k]) for k in range(2)])
    pb = np.array([np.interp(np.clip(b, 0, s[-1]), s, xy[:, k]) for k in range(2)])
    d = pb - pa
    return float(np.arctan2(d[1], d[0]))


def maneuvers_along(xy: np.ndarray, decision_idx: list[int], approach_m: float = 30.0,
                    exit_m: float = 5.0) -> list[Maneuver]:
    s = arc_length(xy[:, :2])
    out = []
    for a, b in cluster_indices(decision_idx, s):
        h_in = heading_at(xy, s, s[a], forward=False)
        h_out = heading_at(xy, s, s[b], forward=True)
        turn = float(np.degrees((h_out - h_in + np.pi) % (2 * np.pi) - np.pi))
        out.append(Maneuver(junction_m=float((s[a] + s[b]) / 2), start_m=float(max(s[a] - approach_m, 0.0)),
                            end_m=float(min(s[b] + exit_m, s[-1])), command=classify_turn(turn), turn_deg=turn))
    return out


def command_at(maneuvers: list[Maneuver], progress_m: float) -> tuple[str, float | None]:
    # Active command and signed distance to the next/current junction centre.
    for m in maneuvers:
        if m.start_m <= progress_m <= m.end_m:
            return m.command, m.junction_m - progress_m
    upcoming = [m.junction_m - progress_m for m in maneuvers if m.junction_m > progress_m]
    return "follow_lane", (min(upcoming) if upcoming else None)


class CommandSchedule:
    """Per-frame commands along a route from monotonic progress.

    Route-tracker progress can step back a little at corners (the lane-offset
    position sits between centreline points); following the furthest progress
    reached keeps a command from flickering off and on at its window edges.
    """

    def __init__(self, maneuvers: list[Maneuver]):
        self.maneuvers = maneuvers
        self.progress = 0.0

    def update(self, progress_m: float) -> tuple[str, float | None, float]:
        self.progress = max(self.progress, progress_m)
        command, dist = command_at(self.maneuvers, self.progress)
        return command, dist, self.progress


def roads_in_region(roads: list[Road], polygon: np.ndarray, min_inside: float = 0.5,
                    min_drivability: float = 0.9, min_width: float = 6.0) -> list[Road]:
    # Public two-way roads with more than min_inside of their nodes in the
    # region. With the default majority rule a road can belong to at most one of
    # several disjoint regions, so splits never share a road. Public city streets
    # on west_coast_usa have drivability 1.0 and are 8-15 m wide; the pilot's
    # bad routes came from 3-6 m, 0.4-0.7 roads (a construction dirt track, the
    # steel factory's internal network), which these limits exclude.
    return [r for r in roads if not r.one_way and r.drivability >= min_drivability
            and float(np.mean(r.nodes[:, 3])) >= min_width
            and points_in_polygon(r.xy, polygon).mean() > min_inside]


def decision_nodes(graph: RoadGraph, nodes: list[int]) -> list[int]:
    # Route positions where the graph branches: >= 3 distinct neighbours.
    und = graph.graph.to_undirected(as_view=True)
    return [k for k, n in enumerate(nodes) if und.degree(n) >= 3]


def directed_traversals(nodes: list[int], owners: list[str]) -> set[str]:
    # "<road>:+" / "<road>:-" for each road driven, by the order of its samples
    # (graph nodes of one road are numbered along it). The plan treats the
    # reverse direction of a road as a separate route.
    out = set()
    for a, b, ra, rb in zip(nodes[:-1], nodes[1:], owners[:-1], owners[1:]):
        if ra == rb and ra != "junction":
            out.add(f"{ra}:{'+' if b > a else '-'}")
    return out


@dataclass
class Candidate:
    nodes: list[int]
    points: np.ndarray  # Nx4 resampled
    decision_idx: list[int]  # into points
    maneuvers: list[Maneuver]
    roads: set[str]
    length: float
    traversals: set[str] = field(default_factory=set)


def build_candidate(graph: RoadGraph, nodes: list[int], spacing: float, approach_m: float,
                    exit_m: float) -> Candidate:
    from .roadgraph import Route

    route = Route(nodes, graph.points[nodes], [str(graph.owner[n]) for n in nodes])
    pts = route.resampled(spacing)
    # Map decision nodes onto the resampled points by nearest position along the path.
    raw_dec = decision_nodes(graph, nodes)
    s_raw = arc_length(route.points[:, :2])
    s_pts = np.arange(len(pts)) * spacing
    dec_idx = sorted({int(np.clip(np.searchsorted(s_pts, s_raw[k]), 0, len(pts) - 1)) for k in raw_dec})
    mans = maneuvers_along(pts, dec_idx, approach_m, exit_m)
    roads = {r for r in route.road_ids if r != "junction"}
    return Candidate(nodes, pts, dec_idx, mans, roads, float(len(pts) * spacing),
                     directed_traversals(nodes, route.road_ids))


START_MARGIN_M = 10.0  # beyond the command approach before the first junction
END_CLEAR_M = 20.0  # last junction at least this far before the route end


def clear_ends(maneuvers: list[Maneuver], length: float, approach_m: float) -> bool:
    # The episode must not start inside a junction's command window (the plan
    # excludes starts inside junctions) nor end in the middle of one.
    if not maneuvers:
        return True
    return (maneuvers[0].junction_m >= approach_m + START_MARGIN_M
            and maneuvers[-1].junction_m <= length - END_CLEAR_M)


def generate_routes(graph: RoadGraph, rng: np.random.Generator, n_routes: int, min_len: float, max_len: float,
                    min_turns: int, spacing: float = 2.0, approach_m: float = 30.0, exit_m: float = 5.0,
                    tries: int = 400) -> list[Candidate]:
    # Shortest paths between random node pairs that meet the constraints, picked
    # greedily to cover the most not-yet-driven road directions (ties: more
    # junctions). min_turns >= 2 also requires both a left and a right.
    node_ids = np.array(list(graph.graph.nodes))
    pool: list[Candidate] = []
    for _ in range(tries):
        a, b = rng.choice(node_ids, 2, replace=False)
        try:
            nodes = nx.shortest_path(graph.graph, int(a), int(b), weight="weight")
        except nx.NetworkXNoPath:
            continue
        c = build_candidate(graph, nodes, spacing, approach_m, exit_m)
        cmds = [m.command for m in c.maneuvers]
        turns = cmds.count("left") + cmds.count("right")
        both = "left" in cmds and "right" in cmds
        if (min_len <= c.length <= max_len and turns >= min_turns and (both or min_turns < 2)
                and clear_ends(c.maneuvers, c.length, approach_m)):
            pool.append(c)
    chosen: list[Candidate] = []
    covered: set[str] = set()
    while pool and len(chosen) < n_routes:
        best = max(pool, key=lambda c: (len(c.traversals - covered), len(c.maneuvers)))
        if not best.traversals - covered and chosen:
            break
        chosen.append(best)
        covered |= best.traversals
        pool.remove(best)
    return chosen
