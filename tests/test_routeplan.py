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
