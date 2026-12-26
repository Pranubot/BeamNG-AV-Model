"""End-to-end without the simulator: a synthetic drive along a real stage-1 route
goes through the collector's row/shard/write path and must pass check_episodes."""

import argparse
import math

import numpy as np
import pytest

from beamng_harness.config import load_config

from avmap import config as cfg
from avmap.episode import ExclusionState, ShardSink, sample_json, signed_offset
from avmap.route import RouteTracker
from avmap.perturb import Decision, stretch_is_clear
from avmap.routeplan import CommandSchedule
from tools.check_episodes import check_episode
from tools.collect import Episode


class FakeTimerSensors(dict):
    pass


def make_args(**kw):
    base = dict(speed_kph=None, aggression=0.3, lane_fraction=0.25, settle=3.0, max_frames=None, stall_seconds=20.0,
                off_route=12.0, off_route_seconds=3.0, extrinsics_every=100, writers=2)
    return argparse.Namespace(**{**base, **kw})


def drive(tmp_path, perturb: bool):
    # Mirrors tools.collect.Episode.run on a fake car following the lane line.
    # With perturb, a fake vehicle-Lua hook applies each override from the frame
    # after it is sent (as the queued Lua command would), the car drifts off its
    # lane while it is applied and decays back afterwards.
    hcfg = load_config(str(cfg.REPO_ROOT / "configs" / "training_rig.yaml"))
    args = make_args(perturb=perturb, perturb_seed=0, perturb_every_m=60.0, perturb_steer=(0.1, 0.2),
                     perturb_duration=(0.4, 0.8), perturb_max_lane_err=1.2, perturb_min_edge_gap=1.8, perturb_centre_only_gap=None, abort_damage=1000.0, route_set="stage1")
    ep = Episode(None, hcfg, args, "train_01", "synthetic", tmp_path)
    r = ep.route
    w, h = hcfg.rig.cameras[0].resolution
    ep.ego = argparse.Namespace(sensors=FakeTimerSensors(timer={"time": 0.0}))
    tracker, excl = RouteTracker(r, 0), ExclusionState()
    schedule = CommandSchedule(ep.maneuvers)
    sink = ShardSink(tmp_path / "shards", "synthetic", max_bytes=50_000, workers=2)
    ep.step = 180
    speed = 8.0
    rgb = np.zeros((h, w, 3), np.uint8).tobytes()
    depth = np.full((h, w), 0.05, np.float32)
    frame, drift, override = 0, 0.0, None
    while tracker.travelled < r.length - 15:
        drift = drift + 0.3 * np.sign(override) if override is not None else drift * 0.6
        i = min(int(frame * speed * 0.1 / r.spacing), len(r.points) - 1)
        heading = r.heading(i, 4.0)
        right = np.array([math.sin(heading), -math.cos(heading)])
        pos = [*(r.points[i, :2] + right * (0.25 * r.points[i, 3] + drift)), r.points[i, 2]]
        d = [math.cos(heading), math.sin(heading), 0.0]
        st = {"pos": pos, "dir": d, "up": [0, 0, 1], "vel": [speed * d[0], speed * d[1], 0], "rotation": [0, 0, 0, 1]}
        el = {"steering": 0.0, "steering_input": 0.0, "throttle": 0.2, "throttle_input": 0.2, "brake": 0.0,
              "brake_input": 0.0, "gear": "D", "rpm": 1500.0}
        if perturb:
            el.update(avmap_ai_steering=0.01, avmap_perturb_steering=override or 0)
        ep.step += 6
        sim_time = ep.step / 60
        tracker.update(pos)
        lateral = signed_offset(pos, r.points[tracker.index], r.heading(tracker.index, 4.0))
        target = 0.25 * r.points[tracker.index, 3]
        command, to_j, cmd_p = schedule.update(tracker.travelled)
        decision = Decision("clean", None, None)
        if ep.scheduler is not None:
            decision = ep.scheduler.update(frame, sim_time, cmd_p, speed, lateral - target,
                                           stretch_is_clear(ep.maneuvers, cmd_p))
        reasons = excl.update(speed, lateral, r.points[tracker.index, 3] / 2, target, 0.0, False, sim_time,
                              perturbed=decision.phase != "clean")
        reasons += {"perturbation": ["perturbation"], "handover": ["settling"]}.get(decision.phase, [])
        ep.rows.append(ep.row(frame, sim_time, 0.1 * frame, st, el, 0.0, speed, tracker, lateral, target,
                              r.heading(tracker.index, 4.0), heading, command, to_j, reasons, [], cmd_p, decision))
        if decision.send is not None:
            override = None if decision.send == "clear" else decision.send
        sink.submit(f"synthetic/{frame:06d}", lambda: {"png": _png(rgb, w, h), "depth.png": _dpng(depth),
                                                        "json": sample_json(frame=frame)})
        frame += 1
    if ep.scheduler is not None:
        ep.scheduler.finish()
    ep.shards, ep.wall, ep.ai = sink.close(), frame * 0.2, {"path_nodes": 0}
    ep.spawn, ep.lane_offset = r.spawn_pose(0, 2.0), 2.0
    meta = ep.write("arrived", {"run": "test"})
    return tmp_path, meta, ep


@pytest.fixture()
def synthetic_episode(tmp_path):
    return drive(tmp_path, perturb=False)


def test_perturbed_synthetic_episode_records_recoveries_and_passes_the_checker(tmp_path):
    import pandas as pd
    ep_dir, meta, ep = drive(tmp_path, perturb=True)
    errors, stats = check_episode(ep_dir, n_decode=2)
    assert errors == []
    p = stats["perturbation"]
    assert p["events"] >= 3 and p["outcomes"]["recovered"] >= 3
    assert p["phase_frames"]["perturbation"] > 0 and p["phase_frames"]["recovery"] > 0
    assert p["recovery_valid_frames"] > 0 and p["labelled_not_applied"] == 0
    tel = pd.read_parquet(ep_dir / "telemetry.parquet")
    pert = tel[tel["phase"] == "perturbation"]
    assert (pert["keep"] == 1).all() and (pert["controller_source"] == "perturbation").all()
    assert (tel.loc[tel["phase"] == "handover", "keep"] == 2).all()
    assert stats["junctions"] == stats["planned_junctions"]  # commands unaffected by perturbations


def _png(rgb, w, h):
    from avmap.episode import rgb_png_bytes
    return rgb_png_bytes(rgb, w, h)


def _dpng(depth):
    from avmap.episode import depth_png_bytes
    return depth_png_bytes(depth, far=200.0)


def test_synthetic_episode_passes_the_checker(synthetic_episode):
    ep_dir, meta, ep = synthetic_episode
    errors, stats = check_episode(ep_dir, n_decode=3)
    assert errors == []
    assert stats["frames"] == meta["frames"] > 50
    assert stats["valid"] > 0.95  # an in-lane synthetic drive is clean apart from nothing
    planned = {k: v for k, v in stats["planned_junctions"].items()}
    assert stats["junctions"] == planned  # every planned junction produced its command
    assert len(meta["shards"]) >= 2  # rolled over with the small max_bytes


def test_start_m_moves_the_spawn_along_the_route():
    hcfg = load_config(str(cfg.REPO_ROOT / "configs" / "training_rig.yaml"))
    ep = Episode(None, hcfg, make_args(start_m=50.0, route_set="stage1_cov"), "train_09", "x", None)
    assert ep.start_index == 25 and ep.start_m == 50.0
    ep0 = Episode(None, hcfg, make_args(route_set="stage1_cov"), "train_09", "x", None)
    assert ep0.start_index == 0 and ep0.start_m == 0.0  # default: the route's first point


def test_start_m_must_leave_room_to_drive():
    hcfg = load_config(str(cfg.REPO_ROOT / "configs" / "training_rig.yaml"))
    with pytest.raises(SystemExit):
        Episode(None, hcfg, make_args(start_m=10_000.0, route_set="stage1_cov"), "train_09", "x", None)


def test_checker_flags_a_missing_sample(synthetic_episode):
    import tarfile
    ep_dir, meta, _ = synthetic_episode
    first = sorted((ep_dir / "shards").glob("*.tar"))[0]
    with tarfile.open(first) as tf:
        members = [(m, tf.extractfile(m).read()) for m in tf.getmembers()]
    import io
    with tarfile.open(first, "w") as tf:
        for m, data in members:
            if not m.name.startswith("synthetic/000003."):
                tf.addfile(m, io.BytesIO(data))
    errors, _ = check_episode(ep_dir, n_decode=1)
    assert any("shard samples != telemetry" in e for e in errors)


def test_a_skipped_route_runs_only_when_named(tmp_path, monkeypatch):
    import json

    from tools import collect
    (tmp_path / "set").mkdir()
    (tmp_path / "set" / "manifest.json").write_text(json.dumps({"routes": [
        {"route_id": "a", "split": "test"}, {"route_id": "b", "split": "test", "skip": "U-turn"}]}))
    monkeypatch.setattr(collect.cfg, "ROUTES_DIR", tmp_path)
    assert collect.resolve_routes(["test"], "set") == ["a"] == collect.resolve_routes(["all"], "set")
    assert collect.resolve_routes(["b"], "set") == ["b"]
