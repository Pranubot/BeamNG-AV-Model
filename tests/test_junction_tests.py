import numpy as np

from avmap.perturb import stretch_is_clear
from avmap.route import PlannedRoute
from avmap.routeplan import Maneuver
from tools.collect import daylight_time
from tools.plan_junction_tests import cut, distinct_junctions


def _route(rid: str, x0: float, junction_m: float, command: str = "left") -> dict:
    n = 151
    return {"route_id": rid, "spacing_m": 2.0, "length_m": 300.0, "right_edge_m": list(range(n)),
            "points": [[x0 + 2.0 * i, 0.0, 0.0, 8.0] for i in range(n)],
            "maneuvers": [{"junction_m": junction_m, "start_m": max(junction_m - 30, 0), "end_m": junction_m + 5,
                           "command": command, "turn_deg": 90.0, "kind": "junction"}]}


def test_the_same_approach_is_kept_once_with_the_most_road_before_it():
    a, b = _route("a", 100.0, 50.0), _route("b", 0.0, 150.0)  # both at x = 150, heading east
    kept = distinct_junctions([a, b])
    assert [r["route_id"] for r, _ in kept] == ["b"]
    assert len(distinct_junctions([a, _route("c", 0.0, 150.0, "right")])) == 2


def test_cut_keeps_the_junction_in_place():
    r = _route("b", 0.0, 150.0)
    c = cut(r, r["maneuvers"][0], "left_01")
    m = c["maneuvers"][0]
    assert c["points"][int(m["junction_m"] / 2)][0] == 150.0
    assert len(c["points"]) == len(c["right_edge_m"]) and c["length_m"] == (len(c["points"]) - 1) * 2.0
    assert m["junction_m"] - m["start_m"] == 30.0
    longer = cut(r, r["maneuvers"][0], "left_01", 66.0, 70.0)
    assert longer["maneuvers"][0]["junction_m"] == 66.0 and longer["length_m"] == 136.0


def test_swerves_can_be_allowed_closer_to_a_junction():
    m = [Maneuver(200.0, 170.0, 205.0, "left", 90.0)]
    assert not stretch_is_clear(m, 170.0)
    assert stretch_is_clear(m, 170.0, before_m=12.0) and not stretch_is_clear(m, 190.0, before_m=12.0)


def test_daylight_is_reproducible_and_never_night():
    t = np.array([daylight_time(f"e{i}", 0.2) for i in range(200)])
    assert daylight_time("e1", 0.2) == t[1]
    assert (np.minimum(t, 1 - t) <= 0.2001).all() and t.std() > 0.1


def test_edge_room_moves_over_only_on_wide_roads():
    x = np.arange(0, 401, 2.0)
    w = np.where(x < 200, 8.0, 16.0)
    r = PlannedRoute("t", "lvl", False, 2.0, np.column_stack([x, 0 * x, 0 * x, w]), {})
    assert np.allclose(r.lane_offsets(0.4), 0.4 * w)  # no edge_room: as always
    r.edge_room = 2.5
    off = r.lane_offsets(0.4)
    assert off[20] == 2.0 and abs(off[180] - 5.5) < 1e-6  # narrow: the usual quarter; wide: 2.5 m left
    line = r.lane_line(lane_fraction=0.4, stride=1)
    assert np.allclose(line[:, 1], -off)
