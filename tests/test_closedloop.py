import numpy as np
import pytest
import torch

from avtrain.closedloop import DriveMonitor, controls_from_output
from avtrain.model import DrivingNet
from avtrain.policy import Policy


def test_controls_split_accel_into_throttle_and_brake():
    c = controls_from_output(steer=0.2, accel=0.4, speed=8.0)
    assert c == {"steering": 0.2, "throttle": 0.4, "brake": 0.0, "parkingbrake": 0.0}
    c = controls_from_output(steer=-1.7, accel=-0.3, speed=8.0)
    assert c["steering"] == -1.0 and c["brake"] == 0.3 and c["throttle"] == 0.0


def test_controls_hold_the_parking_brake_instead_of_braking_at_a_standstill():
    # arcade shifting engages reverse when the brake is held at a standstill
    c = controls_from_output(steer=0.0, accel=-0.5, speed=0.1)
    assert c["brake"] == 0.0 and c["parkingbrake"] == 1.0


def test_launch_assist_gives_minimum_throttle_from_rest_only():
    # The AI's pull-away throttle is ~0.05-0.10, inside the model's accel error,
    # so a model can sit at a standstill predicting -0.03 forever (v3-v5).
    c = controls_from_output(steer=0.0, accel=-0.03, speed=0.0, launch_assist=True)
    assert c["throttle"] == 0.1 and c["parkingbrake"] == 0.0 and c["launch"]
    assert controls_from_output(0.0, -0.5, 0.0, launch_assist=True)["parkingbrake"] == 1.0  # real braking wins
    assert not controls_from_output(0.0, -0.03, 8.0, launch_assist=True)["launch"]           # moving: no assist
    assert "launch" not in controls_from_output(0.0, 0.2, 0.0)


def step(m, t, **kw):
    base = dict(progress_m=t * 8.0, lateral=2.75, lane_target=2.75, half_width=5.5, damage=0.0, speed=8.0)
    return m.update(t=t, **{**base, **kw})


def test_monitor_arrives_and_reports_lane_keeping():
    m = DriveMonitor(route_length=200.0, start_m=0.0, speed_mps=8.0)
    t, out = 0.0, None
    while out is None:
        out = step(m, t, lateral=2.75 + 0.2 * np.sin(t))
        t += 0.1
    s = m.summary()
    assert out == "arrived" and s["completion"] > 0.9 and s["lane_departures"] == 0
    assert 0.05 < s["lane_error_mean_m"] < 0.2


def test_monitor_ends_when_the_car_leaves_the_road():
    m = DriveMonitor(route_length=500.0, start_m=0.0, speed_mps=8.0)
    for i in range(5):
        assert step(m, i * 0.1) is None
    outs = [step(m, 0.5 + i * 0.1, lateral=7.0) for i in range(10)]  # 1.5 m past the road edge
    assert "left_road" in outs
    assert m.summary()["lane_departures"] == 1


def test_monitor_uses_a_minimum_road_width():
    # a tapering route width (1.6 m half-width at a road end) is not a 3.2 m road
    m = DriveMonitor(route_length=500.0, start_m=0.0, speed_mps=8.0)
    outs = [step(m, i * 0.1, lateral=3.4, lane_target=0.8, half_width=1.6) for i in range(10)]
    assert "left_road" not in outs


def test_monitor_ends_on_collision_and_on_a_stall():
    m = DriveMonitor(route_length=500.0, start_m=0.0, speed_mps=8.0)
    step(m, 0.0)
    assert step(m, 0.1, damage=80.0) == "collision"
    m = DriveMonitor(route_length=500.0, start_m=0.0, speed_mps=8.0, stall_s=2.0)
    for i in range(10):
        step(m, i * 0.1)
    outs = [step(m, 1.0 + i * 0.1, speed=0.0, progress_m=8.0) for i in range(30)]
    assert "stalled" in outs


def test_monitor_counts_completion_from_the_start_point():
    m = DriveMonitor(route_length=300.0, start_m=100.0, speed_mps=8.0)
    step(m, 0.0, progress_m=100.0)
    step(m, 0.1, progress_m=150.0)
    assert np.isclose(m.summary()["completion"], 0.25)


def test_policy_matches_the_model_on_a_preprocessed_frame(tmp_path):
    torch.manual_seed(0)
    net = DrivingNet(pretrained=False).eval()
    ckpt = tmp_path / "best.pt"
    torch.save({"model": net.state_dict(), "config": {"cache": str(tmp_path / "nocache")}, "epoch": 1}, ckpt)
    pol = Policy(ckpt, device="cpu")
    rgb = (np.random.default_rng(0).random((480, 640, 3)) * 255).astype(np.uint8)
    steer, accel = pol.predict(rgb, speed=8.0, command="left")
    img = torch.from_numpy(pol.preprocess(rgb)).permute(2, 0, 1).float()[None] / 255
    with torch.no_grad():
        ref = net(img, torch.tensor([1]), torch.tensor([0.8]))["control"][0]
    assert np.isclose(steer, ref[0].item(), atol=1e-5) and np.isclose(accel, ref[1].item(), atol=1e-5)
    assert pol.preprocess(rgb).shape == (168, 224, 3)


def test_policy_uses_the_command_windows_it_was_trained_with(tmp_path):
    net = DrivingNet(pretrained=False)
    old = tmp_path / "old.pt"
    torch.save({"model": net.state_dict(), "config": {"cache": "none"}}, old)
    assert Policy(old, device="cpu").command_windows == (30.0, 5.0)  # before windows were recorded
    new = tmp_path / "new.pt"
    torch.save({"model": net.state_dict(), "config": {"cache": "none",
                                                       "command_windows": {"approach_m": 15, "exit_m": 15}}}, new)
    assert Policy(new, device="cpu").command_windows == (15.0, 15.0)


def test_speed_controller_tracks_the_command_speed():
    from avtrain.closedloop import SpeedController
    sc = SpeedController(route_speed=8.3)
    assert sc.target("follow_lane") == 8.3 and sc.target("right") < sc.target("left") < 8.3
    v, dt = 0.0, 0.1
    for _ in range(300):  # crude longitudinal model: accel 3 m/s^2 per unit throttle, drag
        a = sc.accel("follow_lane", v, dt)
        v = max(v + dt * (3.0 * a - 0.05 * v), 0.0)
    assert abs(v - 8.3) < 0.5
    assert sc.accel("follow_lane", 12.0, dt) < 0  # too fast: brake


def test_path_policy_acts_with_pure_pursuit_and_the_predicted_speed(tmp_path):
    torch.manual_seed(0)
    net = DrivingNet(pretrained=False, head="path", use_speed=False).eval()
    ckpt = tmp_path / "path.pt"
    torch.save({"model": net.state_dict(), "config": {"cache": "none", "target": "path", "use_speed": False}}, ckpt)
    pol = Policy(ckpt, device="cpu")
    rgb = (np.random.default_rng(1).random((480, 640, 3)) * 255).astype(np.uint8)
    d = pol.act(rgb, speed=0.0, command="right", dt=0.1)
    path, tgt = pol.predict_path(rgb, "right")
    from avtrain.pathing import pursuit_steer
    assert np.isclose(d["steer"], pursuit_steer(path, 8.0)) and np.isclose(d["target_speed"], tgt)
    assert (d["accel"] > 0) == (tgt > 0.0)  # from rest, any positive target speed means throttle
    # straight for 6 m, then a bend: only a longer look-ahead steers already
    bend = np.array([[2, 0], [4, 0], [6, 0], [8, 0.5], [9.5, 2]] + [[10.5, 4 + 2 * k] for k in range(5)], float)
    near = Policy(ckpt, device="cpu", lookahead_m=5.0)
    for p in (pol, near):
        p.predict_path = lambda *a: (bend, 5.0)
    assert near.act(rgb, 5.0, "left", 0.1)["steer"] == 0.0 != pol.act(rgb, 5.0, "left", 0.1)["steer"]


def test_a_crash_just_after_leaving_the_route_is_seen():
    from avtrain.closedloop import AfterFailure

    hit = AfterFailure(damage=0.0, t=10.0)
    assert not hit.update(10.5, 0.0)
    assert hit.update(11.0, 800.0) and hit.crashed
    clean = AfterFailure(damage=0.0, t=10.0)
    assert not clean.update(11.9, 0.0)
    assert clean.update(12.0, 0.0) and not clean.crashed


def drive_beside_ai(offsets, rules, dt=0.1):
    # offsets: metres left of the AI's line per frame; the AI drives 3.5 m left of the lane line
    m = DriveMonitor(route_length=500.0, start_m=0.0, speed_mps=8.0, rules=rules)
    for i, off in enumerate(offsets):
        end = m.update(i * dt, i * 0.8, 0.5 - off, 4.0, 12.0, 0.0, 8.0, ai_lateral=0.5)
        if end:
            return end, i * dt, m
    return None, None, m


def test_ai_rules_let_a_cut_corner_go_on_and_measure_it():
    cut = [0.0] * 10 + [3.5] * 30 + [0.0] * 10
    assert drive_beside_ai(cut, "lane")[0] == "off_route"  # 7 m left of the lane line
    end, _, m = drive_beside_ai(cut, "ai")
    assert end is None and m.summary()["ai_off_max_m"] == 3.5


def test_ai_rules_end_a_drive_that_does_not_come_back_or_takes_another_road():
    end, t, _ = drive_beside_ai([3.5] * 100, "ai")
    assert end == "not_recovering" and 4.9 < t < 5.2
    assert drive_beside_ai([-9.0] * 20, "ai")[0] == "off_route"


def test_ai_rules_need_the_ai_line():
    m = DriveMonitor(route_length=500.0, start_m=0.0, speed_mps=8.0, rules="ai")
    with pytest.raises(ValueError):
        m.update(0.0, 0.0, 1.0, 1.0, 8.0, 0.0, 8.0)
