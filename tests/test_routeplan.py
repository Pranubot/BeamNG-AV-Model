import numpy as np
import pytest

from avmap.routeplan import CommandSchedule, Maneuver, classify_turn, cluster_indices, command_at, maneuvers_along


def test_command_schedule_does_not_flicker_when_progress_steps_back():
    sched = CommandSchedule([Maneuver(junction_m=100.0, start_m=70.0, end_m=105.0, command="right", turn_deg=-90.0)])
    seq = [sched.update(p)[0] for p in (60, 80, 104, 106, 104, 103, 108)]  # tracker jitters back at the corner
    assert seq == ["follow_lane", "right", "right", "follow_lane", "follow_lane", "follow_lane", "follow_lane"]


def l_path(spacing=2.0, leg=100.0, turn="left"):
    # East for `leg` m, then 90 deg turn north (left) or south (right) for `leg` m.
    a = np.arange(0, leg, spacing)
    east = np.column_stack([a, np.zeros_like(a)])
    sign = 1 if turn == "left" else -1
    north = np.column_stack([np.full_like(a, leg), sign * a])
    return np.vstack([east, north])


@pytest.mark.parametrize("deg,expected", [(0, "straight"), (20, "straight"), (-30, "straight"),
                                          (90, "left"), (45, "left"), (-90, "right"), (-50, "right")])
def test_classify_turn(deg, expected):
    assert classify_turn(deg) == expected


def test_cluster_indices_groups_nearby_decision_points():
    s = np.arange(0, 400, 2.0)  # arc length of each route point
    idx = [10, 11, 13, 60, 61, 150]
    assert cluster_indices(idx, s, gap_m=15.0) == [(10, 13), (60, 61), (150, 150)]


@pytest.mark.parametrize("turn", ["left", "right"])
def test_maneuver_on_an_l_shaped_route(turn):
    pts = l_path(turn=turn)
    corner = 50  # index of (100, 0)
    m = maneuvers_along(pts, [corner - 1, corner, corner + 1], approach_m=30.0, exit_m=5.0)
    assert len(m) == 1 and m[0].command == turn
    assert m[0].start_m == pytest.approx(98 - 30, abs=2.1) and m[0].end_m == pytest.approx(102 + 5, abs=2.1)


def test_straight_through_junction_is_commanded_straight():
    a = np.arange(0, 200, 2.0)
    pts = np.column_stack([a, np.zeros_like(a)])
    m = maneuvers_along(pts, [50], approach_m=30.0, exit_m=5.0)
    assert [x.command for x in m] == ["straight"]


def test_command_at_progress():
    mans = [Maneuver(junction_m=100.0, start_m=70.0, end_m=105.0, command="left", turn_deg=90.0)]
    assert command_at(mans, 10.0) == ("follow_lane", 90.0)
    assert command_at(mans, 80.0) == ("left", 20.0)
    assert command_at(mans, 104.0) == ("left", -4.0)
    assert command_at(mans, 120.0) == ("follow_lane", None)
    starts_in_junction = [Maneuver(junction_m=0.0, start_m=0.0, end_m=5.0, command="right", turn_deg=-90.0)]
    assert command_at(starts_in_junction, 0.0) == ("right", 0.0)


def grid_graph(n=3, spacing=120.0):
    # n x n street grid of two-way roads (horizontal and vertical), 8 m wide.
    from avmap.level import Road
    from avmap.roadgraph import RoadGraph
    roads, span = [], spacing * (n - 1)
    for k in range(n):
        c = k * spacing
        xs = np.linspace(0, span, 9)
        roads.append(Road(f"h{k}", "g", np.column_stack([xs, np.full(9, c), np.zeros(9), np.full(9, 8.0)]), 1.0))
        roads.append(Road(f"v{k}", "g", np.column_stack([np.full(9, c), xs, np.zeros(9), np.full(9, 8.0)]), 1.0))
    return RoadGraph(roads)


def test_coverage_routes_drive_most_of_a_grid_in_both_directions():
    from avmap.routeplan import directed_edge_lengths, generate_coverage_routes
    g = grid_graph()
    total = sum(directed_edge_lengths(g).values())
    routes, covered = generate_coverage_routes(g, np.random.default_rng(0), target=0.9, min_len=150.0,
                                               max_len=900.0, min_turns=0, tries_per_round=60, max_routes=40)
    assert covered >= 0.9 * total
    assert all(150.0 <= r.length <= 900.0 for r in routes)
    edges = set().union(*[set(r.edges) for r in routes])
    reversed_pairs = sum(1 for a, b in edges if (b, a) in edges)
    assert reversed_pairs > 0.5 * len(edges)  # most streets are driven both ways


def test_directed_traversals_distinguish_road_directions():
    from avmap.routeplan import directed_traversals
    nodes = [10, 11, 12, 40, 39, 38]
    owners = ["A", "A", "A", "B", "B", "B"]  # A driven forward, B against its sample order
    assert directed_traversals(nodes, owners) == {"A:+", "B:-"}
    assert directed_traversals([5, 4, 3], ["A", "A", "A"]) == {"A:-"}
    assert directed_traversals([1, 50, 2], ["A", "junction", "C"]) == set()


def test_clear_ends_rejects_starts_and_ends_inside_junctions():
    from avmap.routeplan import clear_ends
    def man(j):
        return Maneuver(junction_m=j, start_m=j - 30, end_m=j + 5, command="left", turn_deg=90.0)
    assert clear_ends([man(60.0), man(300.0)], 400.0, 30.0)
    assert not clear_ends([man(6.0), man(300.0)], 400.0, 30.0)    # pilot2 train_06: junction 6 m in
    assert not clear_ends([man(18.0)], 400.0, 30.0)                # pilot2 test_02
    assert not clear_ends([man(60.0), man(390.0)], 400.0, 30.0)   # ends mid-turn
    assert clear_ends([], 400.0, 30.0)


def test_assign_roads_gives_each_road_to_one_split_including_one_way_and_boundary_roads():
    from avmap.level import Road
    from avmap.routeplan import assign_roads
    left = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)
    right = np.array([[100, 0], [200, 0], [200, 100], [100, 100]], float)
    def road(pid, x0, x1, one_way=False, drv=1.0, w=8.0):
        xs = np.linspace(x0, x1, 11)
        return Road(pid, "g", np.column_stack([xs, np.full(11, 50.0), np.zeros(11), np.full(11, w)]), drv, one_way=one_way)
    roads = [road("in_left", 10, 90), road("straddle", 55, 165), road("oneway", 120, 190, one_way=True),
             road("alley", 20, 80, drv=0.2, w=4.0), road("outside", 300, 400)]
    got = assign_roads(roads, {"train": left, "test": right})
    names = {k: sorted(r.pid for r in v) for k, v in got.items()}
    assert names == {"train": ["in_left"], "test": ["oneway", "straddle"]}  # straddle: 6 of 11 nodes right; alley dropped
    # A road mostly outside the operating area (a ramp leaving it) is dropped even though 30%+ lies in a region.
    fence = np.array([[0, 0], [200, 0], [200, 100], [0, 100]], float)
    ramp = road("ramp", 150, 400)  # 2 of 11 nodes inside the fence
    got = assign_roads(roads + [ramp], {"train": left, "test": right}, within=fence)
    assert "ramp" not in {r.pid for v in got.values() for r in v}
    assert {r.pid for r in got["test"]} == {"oneway", "straddle"}


def angled_path(turn_deg: float, leg: float = 120.0, step: float = 2.0) -> np.ndarray:
    # Straight east for `leg` m, then straight at turn_deg (CCW+) for `leg` m.
    a = np.radians(turn_deg)
    first = np.column_stack([np.arange(0, leg, step), np.zeros(int(leg / step))])
    second = first[-1] + np.column_stack([np.cos(a), np.sin(a)]) * np.arange(step, leg, step)[:, None]
    return np.vstack([first, second])


def test_bend_maneuvers_mark_sharp_bends_without_a_junction():
    # coverage routes: the route turns ~85 deg right under the freeway where the
    # filtered road graph has no branch, so no command was given (tools.drive test_01)
    from avmap.routeplan import bend_maneuvers
    xy = angled_path(-85.0)
    mans = bend_maneuvers(xy, existing=[])
    assert len(mans) == 1 and mans[0].command == "right" and mans[0].kind == "bend"
    assert abs(mans[0].junction_m - 118) < 6 and mans[0].start_m < mans[0].junction_m - 25
    assert bend_maneuvers(angled_path(-20.0), existing=[]) == []  # gentle bends stay follow_lane


def test_bend_maneuvers_skip_bends_already_at_a_junction():
    from avmap.routeplan import bend_maneuvers
    xy = angled_path(90.0)
    at_junction = Maneuver(junction_m=119.0, start_m=89.0, end_m=124.0, command="left", turn_deg=90.0)
    assert bend_maneuvers(xy, existing=[at_junction]) == []


def test_maneuver_kind_defaults_to_junction_for_old_route_files():
    m = Maneuver(**{"junction_m": 1.0, "start_m": 0.0, "end_m": 2.0, "command": "left", "turn_deg": 90.0})
    assert m.kind == "junction"


def test_with_windows_moves_command_start_and_end_but_keeps_the_junction():
    from avmap.routeplan import with_windows
    m = Maneuver(junction_m=100.0, start_m=66.0, end_m=109.0, command="left", turn_deg=90.0)  # cluster 96-104
    (n,) = with_windows([m], approach_m=15.0, exit_m=15.0, length=200.0)
    assert (n.start_m, n.end_m, n.junction_m, n.command) == (81.0, 119.0, 100.0, "left")
    (n,) = with_windows([Maneuver(10.0, 0.0, 15.0, "right", -90.0)], 15.0, 15.0, length=20.0)
    assert n.start_m == 0.0 and n.end_m == 20.0  # clamped to the route
