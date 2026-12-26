import numpy as np

from tools.score_drives import corner_cuts, drift_text, finished_and_clean, gap_left, per_step, plain_road

MANS = [{"junction_m": 100.0, "command": "left"}, {"junction_m": 200.0, "command": "right"},
        {"junction_m": 300.0, "command": "straight"}]


def test_gap_is_positive_left_of_the_reference():
    s = np.array([0.0, 5.0, 50.0])
    gap = gap_left(s, np.array([1.0, 1.0, 1.0]), np.array([0.0, 10.0]), np.array([2.0, 2.0]))
    assert gap[:2].tolist() == [1.0, 1.0] and np.isnan(gap[2])


def test_cut_is_measured_toward_the_inside_of_each_turn():
    s = np.arange(0.0, 206.0)
    gap = np.zeros(len(s))
    gap[100], gap[90] = 2.5, -4.0   # left turn: 2.5 m inside, 4 m outside does not count
    gap[200] = -3.0                 # right turn: inside is to the right
    cuts = corner_cuts(s, gap, MANS)
    assert [(c["command"], c["cut_m"], c["complete"]) for c in cuts] == [("left", 2.5, True), ("right", 3.0, False)]


def test_plain_road_excludes_the_start_and_every_junction():
    keep = plain_road(np.array([10.0, 50.0, 80.0, 150.0, 290.0, 340.0]), MANS)
    assert keep.tolist() == [False, True, False, True, False, True]


def test_driving_straight_on_is_a_missed_turn_not_a_perfect_one():
    s = np.arange(0.0, 103.0)
    assert corner_cuts(s, np.zeros(len(s)), MANS)[0]["missed"]
    whole = np.arange(0.0, 130.0)
    assert not corner_cuts(whole, np.zeros(len(whole)), MANS)[0]["missed"]  # drove through the turn on the AI's line


def test_wandering_both_ways_is_not_reported_as_on_the_line():
    text = drift_text(np.array([-1.0, -1.0, 0.0, 1.0, 1.0]))
    assert "+0.00 m left" in text and "off 1.00 m" in text


def test_a_pass_that_cuts_a_corner_is_finished_but_not_clean():
    routes = [{"route_id": "a", "termination": "arrived"}, {"route_id": "b", "termination": "arrived"},
              {"route_id": "c", "termination": "collision"}]
    cuts = [{"route_id": "a", "cut_m": 5.3}, {"route_id": "b", "cut_m": 2.9}, {"route_id": "c", "cut_m": 0.5}]
    assert finished_and_clean(routes, cuts) == (2, 1)


def test_the_reference_drive_does_not_cut_its_own_corner():
    # several frames share one 2 m route step while the car moves sideways
    s, lat = np.repeat(np.arange(80.0, 122.0, 2.0), 3), np.linspace(4.0, -4.0, 63)
    cut = corner_cuts(s, gap_left(s, lat, *per_step(s, lat)), MANS)[0]
    assert abs(cut["cut_m"]) < 1e-9
