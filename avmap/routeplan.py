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
    kind: str = "junction"  # "junction": graph branch point; "bend": sharp bend with no branch (bend_maneuvers)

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


BEND_MERGE_M = 30.0  # a bend this close to a junction maneuver is that junction's turn


def bend_maneuvers(xy: np.ndarray, existing: list[Maneuver], approach_m: float = 30.0,
                   exit_m: float = 5.0) -> list[Maneuver]:
    # Turns the branch rule misses: where the path's heading changes by more than
    # TURN_THRESHOLD_DEG across +-HEADING_WINDOW_M but the filtered road graph has
    # no branch (e.g. an open junction whose other roads fail the public-road
    # filter). A camera sees a junction there; a "follow_lane" command is wrong.
    s = arc_length(xy[:, :2])
    inside = (s >= HEADING_WINDOW_M) & (s <= s[-1] - HEADING_WINDOW_M)  # both heading windows on the path
    turn = np.array([np.degrees((heading_at(xy, s, at, True) - heading_at(xy, s, at, False) + np.pi)
                                % (2 * np.pi) - np.pi) if ok else 0.0 for at, ok in zip(s, inside)])
    sharp = np.flatnonzero(np.abs(turn) > TURN_THRESHOLD_DEG).tolist()
    out = []
    for a, b in cluster_indices(sharp, s, gap_m=2 * HEADING_WINDOW_M):
        peak = a + int(np.argmax(np.abs(turn[a:b + 1])))
        at = float(s[peak])
        if any(abs(at - m.junction_m) <= BEND_MERGE_M for m in existing):
            continue
        out.append(Maneuver(junction_m=at, start_m=float(max(at - approach_m, 0.0)),
                            end_m=float(min(at + exit_m, s[-1])), command=classify_turn(float(turn[peak])),
                            turn_deg=float(turn[peak]), kind="bend"))
    return out


PLAN_APPROACH_M, PLAN_EXIT_M = 30.0, 5.0  # windows the route files were written with


def with_windows(maneuvers: list[Maneuver], approach_m: float, exit_m: float, length: float) -> list[Maneuver]:
    # The same maneuvers with a different command window: active approach_m
    # before the junction cluster to exit_m after it (route files use 30 / 5).
    out = []
    for m in maneuvers:
        # cluster start; a start clamped to 0 in the file hides it, so use the junction
        first = m.start_m + PLAN_APPROACH_M if m.start_m > 0 else m.junction_m
        start = max(first - approach_m, 0.0)
        end = min(m.end_m - PLAN_EXIT_M + exit_m, length)
        out.append(Maneuver(m.junction_m, start, end, m.command, m.turn_deg, m.kind))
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


def assign_roads(roads: list[Road], regions: dict[str, np.ndarray], min_drivability: float = 0.9,
                 min_width: float = 6.0, min_inside: float = 0.3, within: np.ndarray | None = None,
                 min_within: float = 0.8) -> dict[str, list[Road]]:
    # Each public road (one-way included: the graph drives it only in its legal
    # direction) goes to the region holding the largest share of its nodes, if
    # that share is at least min_inside. Unlike the majority rule of
    # roads_in_region, roads straddling a region boundary are not lost (443 m of
    # metro streets were), and no road lands in two regions. With `within` (the
    # area geofence), a road must also lie min_within inside it: otherwise long
    # roads only partly in a region (freeway ramps, outbound avenues) pull routes
    # out of the operating area.
    out: dict[str, list[Road]] = {k: [] for k in regions}
    names = list(regions)
    for r in roads:
        if r.drivability < min_drivability or float(np.mean(r.nodes[:, 3])) < min_width:
            continue
        if within is not None and points_in_polygon(r.xy, within).mean() < min_within:
            continue
        share = [points_in_polygon(r.xy, regions[k]).mean() for k in names]
        best = int(np.argmax(share))
        if share[best] >= min_inside:
            out[names[best]].append(r)
    return out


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


def directed_edge_lengths(graph: RoadGraph) -> dict[tuple[int, int], float]:
    # Every drivable directed road edge (junction connectors excluded) and its length.
    return {(a, b): float(d["weight"]) for a, b, d in graph.graph.edges(data=True) if d.get("road") != "junction"}


def route_edges(graph: RoadGraph, nodes: list[int]) -> dict[tuple[int, int], float]:
    lengths = {}
    for a, b in zip(nodes[:-1], nodes[1:]):
        d = graph.graph.get_edge_data(a, b) or {}
        if d.get("road") not in (None, "junction"):
            lengths[(a, b)] = float(d["weight"])
    return lengths


@dataclass
class Candidate:
    nodes: list[int]
    points: np.ndarray  # Nx4 resampled
    decision_idx: list[int]  # into points
    maneuvers: list[Maneuver]
    roads: set[str]
    length: float
    traversals: set[str] = field(default_factory=set)
    edges: dict[tuple[int, int], float] = field(default_factory=dict)  # directed road edges driven -> metres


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
                     directed_traversals(nodes, route.road_ids), route_edges(graph, nodes))


START_MARGIN_M = 10.0  # beyond the command approach before the first junction
END_CLEAR_M = 20.0  # last junction at least this far before the route end


def clear_ends(maneuvers: list[Maneuver], length: float, approach_m: float) -> bool:
    # The episode must not start inside a junction's command window (the plan
    # excludes starts inside junctions) nor end in the middle of one.
    if not maneuvers:
        return True
    return (maneuvers[0].junction_m >= approach_m + START_MARGIN_M
            and maneuvers[-1].junction_m <= length - END_CLEAR_M)


def acceptable(c: Candidate, min_len: float, max_len: float, min_turns: int, approach_m: float) -> bool:
    cmds = [m.command for m in c.maneuvers]
    turns = cmds.count("left") + cmds.count("right")
    both = "left" in cmds and "right" in cmds
    return (min_len <= c.length <= max_len and turns >= min_turns and (both or min_turns < 2)
            and clear_ends(c.maneuvers, c.length, approach_m))


def generate_coverage_routes(graph: RoadGraph, rng: np.random.Generator, target: float, min_len: float,
                             max_len: float, min_turns: int, spacing: float = 2.0, approach_m: float = 30.0,
                             exit_m: float = 5.0, tries_per_round: int = 300, max_routes: int = 60,
                             min_gain_m: float = 15.0) -> tuple[list[Candidate], float]:
    # Add routes until `target` of the directed road length is driven. Each round
    # samples shortest paths from random nodes to the ends of still-uncovered
    # edges (so both directions of every street get aimed at) and keeps the
    # acceptable candidate adding the most new metres. Stops at the target, at
    # max_routes, or when no candidate adds min_gain_m.
    all_edges = directed_edge_lengths(graph)
    total = sum(all_edges.values())
    nodes = np.array(list(graph.graph.nodes))
    covered: set[tuple[int, int]] = set()
    chosen: list[Candidate] = []
    gained = 0.0
    while gained < target * total and len(chosen) < max_routes:
        open_edges = [e for e in all_edges if e not in covered]
        best, best_gain = None, min_gain_m
        for _ in range(tries_per_round):
            a = int(rng.choice(nodes))
            u, v = open_edges[int(rng.integers(len(open_edges)))]
            b = int(v) if rng.random() < 0.5 else int(u)  # end beyond or before the open edge
            if a == b:
                continue
            try:
                path = nx.shortest_path(graph.graph, a, b, weight="weight")
            except nx.NetworkXNoPath:
                continue
            c = build_candidate(graph, path, spacing, approach_m, exit_m)
            gain = sum(m for e, m in c.edges.items() if e not in covered)
            if gain > best_gain and acceptable(c, min_len, max_len, min_turns, approach_m):
                best, best_gain = c, gain
        if best is None:
            break
        chosen.append(best)
        covered |= set(best.edges)
        gained += best_gain
    return chosen, gained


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
