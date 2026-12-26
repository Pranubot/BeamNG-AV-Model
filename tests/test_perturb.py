import numpy as np
import pytest

from avmap.perturb import LUA_INSTALL, PerturbationScheduler, lua_clear, lua_set, stretch_is_clear
from avmap.routeplan import Maneuver


def man(j):
    return Maneuver(junction_m=j, start_m=j - 30, end_m=j + 5, command="left", turn_deg=90.0)


def test_stretch_is_clear_keeps_away_from_junctions_and_route_start():
    mans = [man(200.0), man(400.0)]
    assert not stretch_is_clear(mans, 20.0)    # too close to the route start
    assert stretch_is_clear(mans, 100.0)
    assert not stretch_is_clear(mans, 160.0)   # 40 m before a junction (< 45)
    assert not stretch_is_clear(mans, 210.0)   # 10 m after a junction (< 15)
    assert stretch_is_clear(mans, 300.0)


def test_stretch_is_clear_counts_the_start_margin_from_where_the_episode_began():
    # --start-m: an episode that spawns 50 m along the route keeps the same 40 m
    # clean lead-in before its first perturbation.
    mans = [man(400.0)]
    assert stretch_is_clear(mans, 60.0)                    # route start at 0: 60 m driven
    assert not stretch_is_clear(mans, 60.0, start_m=50.0)  # only 10 m driven
    assert stretch_is_clear(mans, 95.0, start_m=50.0)


def run(sched, frames, lane_err_fn, speed=8.0, start=60.0, dt=0.1):
    out = []
    for f in range(frames):
        t, progress = f * dt, start + f * speed * dt
        out.append(sched.update(f, t, progress, speed, lane_err_fn(f), clear=True))
    return out


def test_scheduler_runs_perturb_handover_recover_cycle():
    sched = PerturbationScheduler(np.random.default_rng(3), every_m=30.0, steer_range=(0.1, 0.2), duration_range=(0.5, 0.5))
    # Car is 1.5 m off target for a while after the perturbation, then back within 0.3 m.
    res = run(sched, 140, lambda f: 1.5 if 20 <= f < 50 else 0.2)
    sends = [(f, r.send) for f, r in enumerate(res) if r.send is not None]
    labels = [r.phase for r in res]
    first_set = next(f for f, s in sends if s != "clear")
    assert labels[first_set] == "clean"                     # the deciding frame's controls were unperturbed
    pert = [i for i, p in enumerate(labels) if p == "perturbation"]
    assert pert[0] == first_set + 1 and len(pert[:5]) == 5  # 0.5 s at 10 Hz
    clear_frame = next(f for f, s in sends if s == "clear")
    assert labels[clear_frame + 1] == "handover" and labels[clear_frame + 2] == "recovery"
    p = sched.perturbations[0]
    assert p.outcome == "recovered" and 0.1 <= abs(p.steer) <= 0.2 and p.duration_frames == 5
    assert all(r.pid == 0 for r in res[first_set + 1:clear_frame + 2])


def test_scheduler_marks_timeout_when_car_never_recovers():
    # Settled in lane until the first override, then stuck 3 m off and never back.
    sched = PerturbationScheduler(np.random.default_rng(1), every_m=20.0, recover_timeout_s=2.0)
    err = 0.0
    for f in range(160):
        r = sched.update(f, f * 0.1, 60 + f * 0.8, 8.0, err, clear=True)
        if r.send not in (None, "clear"):
            err = 3.0
    assert sched.perturbations and sched.perturbations[0].outcome == "timeout"


def test_scheduler_waits_when_not_clear_or_too_slow():
    sched = PerturbationScheduler(np.random.default_rng(0), every_m=10.0)
    for f in range(50):
        r = sched.update(f, f * 0.1, 60 + f, speed=8.0, lane_err=0.0, clear=False)
        assert r.send is None
    for f in range(50, 100):
        r = sched.update(f, f * 0.1, 60 + f, speed=2.0, lane_err=0.0, clear=True)
        assert r.send is None


def test_lua_snippets_install_once_and_set_values():
    assert "input.event" in LUA_INSTALL and "rawget(_G, 'avmapPerturb')" in LUA_INSTALL
    assert "avmap_ai_steering" in LUA_INSTALL and "avmap_perturb_steering" in LUA_INSTALL
    assert lua_set(-0.125) == "rawget(_G, 'avmapPerturb').steer = -0.125000"
    assert lua_clear() == "rawget(_G, 'avmapPerturb').steer = nil"
    with pytest.raises(ValueError):
        lua_set(1.5)


def test_relabel_failed_recoveries_only_touches_failed_recovery_frames():
    from avmap.perturb import Perturbation, relabel_failed_recoveries
    rows = [{"frame": 0, "phase": "perturbation", "perturbation_id": 0, "exclusion_reasons": ["perturbation"],
             "label_valid": False, "keep": 1},
            {"frame": 1, "phase": "recovery", "perturbation_id": 0, "exclusion_reasons": [], "label_valid": True, "keep": 0},
            {"frame": 2, "phase": "recovery", "perturbation_id": 1, "exclusion_reasons": [], "label_valid": True, "keep": 0},
            {"frame": 3, "phase": "clean", "perturbation_id": None, "exclusion_reasons": [], "label_valid": True, "keep": 0}]
    perts = [Perturbation(0, 0, 0.2, 5, 100.0, outcome="timeout"), Perturbation(1, 10, -0.1, 3, 300.0, outcome="recovered")]
    out = relabel_failed_recoveries(rows, perts)
    assert out[1]["exclusion_reasons"] == ["recovery_failed"] and out[1]["keep"] == 3 and not out[1]["label_valid"]
    assert out[0] == rows[0] and out[2] == rows[2] and out[3] == rows[3]
    assert rows[1]["label_valid"] is True  # inputs untouched


def test_scheduler_cuts_an_override_short_when_the_car_drifts_too_far():
    # Planned for 1.0 s (10 frames); the car drifts 0.4 m per overridden frame, so it
    # passes the 1.0 m limit on the third overridden frame and the override must end there.
    sched = PerturbationScheduler(np.random.default_rng(3), every_m=30.0, steer_range=(0.1, 0.1),
                                  duration_range=(1.0, 1.0), max_lane_err_m=1.0)
    res, drift, active = [], 0.0, False
    for f in range(120):
        r = sched.update(f, f * 0.1, 60 + f * 0.8, 8.0, drift, clear=True)
        res.append(r)
        if r.send is not None:
            active = r.send != "clear"
        drift = drift + 0.4 if active else max(drift - 0.5, 0.0)
    p = sched.perturbations[0]
    assert p.cut_short and p.duration_frames == 10
    overridden = sum(1 for r in res if r.phase == "perturbation" and r.pid == 0)
    assert overridden == 3                     # cut at the frame it reached 1.2 m, not after 10
    clear_at = next(f for f, r in enumerate(res) if r.send == "clear")
    assert res[clear_at].phase == "perturbation" and res[clear_at + 1].phase == "handover"
    assert p.max_abs_lane_err_m >= 1.0


def test_default_perturbations_are_mild():
    sched = PerturbationScheduler(np.random.default_rng(0))
    assert sched.steer_range == (0.03, 0.10) and sched.duration_range == (0.3, 0.6)
    assert sched.max_lane_err_m == 1.2 and sched.min_edge_gap_m == 1.8 and sched.kerb_scale == 0.6


def test_scheduler_waits_until_the_car_has_settled_in_its_lane():
    sched = PerturbationScheduler(np.random.default_rng(0), every_m=5.0)
    # 1.8 m off target (still settling after a corner): no perturbation may start
    for f in range(40):
        assert sched.update(f, f * 0.1, 60 + f, 8.0, 1.8, clear=True, edge_gap=3.0).send is None
    # back within 0.6 m: starts only after holding it for 1 s (10 frames)
    starts = [f for f in range(40, 80) if sched.update(f, f * 0.1, 60 + f, 8.0, 0.3, clear=True, edge_gap=3.0).send]
    assert starts and starts[0] >= 50


def test_kerb_side_cutoff_uses_room_to_the_road_edge():
    # Positive steering pushes right (toward the kerb). Edge gap shrinks 0.3 m per overridden frame.
    sched = PerturbationScheduler(np.random.default_rng(5), every_m=5.0, steer_range=(0.1, 0.1),
                                  duration_range=(1.0, 1.0), min_edge_gap_m=1.8)
    gap, active, events = 3.0, False, []
    for f in range(200):
        r = sched.update(f, f * 0.1, 60 + f, 8.0, 3.0 - gap, clear=True, edge_gap=gap)
        if r.send is not None:
            active = r.send != "clear"
            if active:
                events.append(r.send)
        push = 0.3 if active and r.send != "clear" and sched.perturbations[-1].steer > 0 else 0.0
        gap = gap - push if active else min(gap + 0.2, 3.0)
    kerbward = [p for p in sched.perturbations if p.steer > 0]
    assert kerbward and all(p.min_edge_gap_m >= 1.8 - 0.3 for p in kerbward)   # cut within one frame of 1.8 m
    assert all(abs(s) <= 0.1 * 0.6 + 1e-9 for s in events if s > 0)            # kerb-ward overrides scaled down


def test_no_perturbation_without_room_to_the_kerb():
    sched = PerturbationScheduler(np.random.default_rng(0), every_m=5.0)
    for f in range(100):
        assert sched.update(f, f * 0.1, 60 + f, 8.0, 0.0, clear=True, edge_gap=2.0).send is None  # < 1.8 + 0.6


def test_little_kerb_room_starts_centre_ward_overrides_only_when_asked():
    from avmap.perturb import PerturbationScheduler

    def run(gap, centre_only, seed):
        s = PerturbationScheduler(np.random.default_rng(seed), every_m=20.0, duration_range=(0.4, 0.4),
                                  centre_only_gap_m=centre_only)
        for f in range(60):
            s.update(f, f / 10, f * 1.0, 8.0, 0.0, True, gap)
        return s.perturbations

    for seed in range(6):
        assert run(1.5, None, seed) == [] and run(1.0, 1.2, seed) == []
        got = run(1.5, 1.2, seed)
        assert got and all(p.steer < 0 and not p.cut_short for p in got)
    assert {p.steer > 0 for seed in range(6) for p in run(4.0, 1.2, seed)} == {True, False}
