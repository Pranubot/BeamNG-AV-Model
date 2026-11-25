import io
import json
import tarfile

import numpy as np
import pytest
from PIL import Image

from avmap.episode import (DEPTH_UNITS_PER_M, KEEP_CODES, ExclusionState, ShardSink, derive_motion,
                           depth_png_bytes, primary_keep, signed_offset)


def test_primary_keep_uses_priority_order():
    assert primary_keep([]) == 0
    assert primary_keep(["episode_start"]) == KEEP_CODES["episode_start"] == 4
    assert primary_keep(["episode_start", "collision"]) == 3
    assert primary_keep(["lane_departure", "off_route"]) == 6
    assert primary_keep(["off_route", "sensor_missing"]) == 5


def test_exclusion_state_episode_start_until_moving_then_clean():
    st = ExclusionState(start_speed=2.0)
    assert st.update(speed=0.5, lateral=2.7, half_width=5.5, lane_target=2.7, damage=0.0, missing=False, t=0.0) == ["episode_start"]
    assert st.update(speed=2.5, lateral=2.7, half_width=5.5, lane_target=2.7, damage=0.0, missing=False, t=0.1) == []
    # once started, a slowdown does not re-flag the start
    assert st.update(speed=0.5, lateral=2.7, half_width=5.5, lane_target=2.7, damage=0.0, missing=False, t=0.2) == []


def test_exclusion_state_flags_departure_collision_offroute_and_stall():
    st = ExclusionState(start_speed=2.0, stall_s=1.0)
    st.update(speed=5, lateral=2.7, half_width=5.5, lane_target=2.7, damage=0, missing=False, t=0.0)
    assert "lane_departure" in st.update(speed=5, lateral=-0.4, half_width=5.5, lane_target=2.7, damage=0, missing=False, t=0.1)
    assert "lane_departure" in st.update(speed=5, lateral=5.9, half_width=5.5, lane_target=2.7, damage=0, missing=False, t=0.2)
    assert "off_route" in st.update(speed=5, lateral=7.5, half_width=8.0, lane_target=2.7, damage=0, missing=False, t=0.3)
    assert st.update(speed=5, lateral=2.7, half_width=5.5, lane_target=2.7, damage=12.0, missing=True, t=0.4) == [
        "sensor_missing", "collision"]
    assert st.update(speed=5, lateral=2.7, half_width=5.5, lane_target=2.7, damage=12.0, missing=False, t=0.5) == []
    st.update(speed=0.1, lateral=2.7, half_width=5.5, lane_target=2.7, damage=12.0, missing=False, t=1.0)
    assert "stalled" in st.update(speed=0.1, lateral=2.7, half_width=5.5, lane_target=2.7, damage=12.0, missing=False, t=2.2)


def test_signed_offset_positive_right_of_travel():
    # Travelling +X; a point at y=-2 is 2 m to the right.
    assert signed_offset([5.0, -2.0], [5.0, 0.0], heading=0.0) == pytest.approx(2.0)
    assert signed_offset([5.0, 1.5], [5.0, 0.0], heading=0.0) == pytest.approx(-1.5)


def test_depth_png_roundtrip_and_invalid():
    normalized = np.array([[0.0025, 0.4], [0.7, 1.0005]], np.float32)  # 0.5 m, 80 m, 140 m (>131 m), sky
    png = depth_png_bytes(normalized, far=200.0)
    arr = np.array(Image.open(io.BytesIO(png)))
    assert arr.dtype == np.uint16
    np.testing.assert_allclose(arr[0] / DEPTH_UNITS_PER_M, [0.5, 80.0], atol=1 / DEPTH_UNITS_PER_M)
    assert arr[1].tolist() == [0, 0]


def test_derive_motion_yaw_rate_and_accelerations():
    t = np.arange(0, 2.0, 0.1)
    yaw = 0.3 * t  # 0.3 rad/s
    dirs = np.column_stack([np.cos(yaw), np.sin(yaw), np.zeros_like(t)])
    speed = 5.0 + 1.0 * t  # 1 m/s^2 forward
    vel = dirs * speed[:, None]
    yaw_rate, a_long, a_lat = derive_motion(t, dirs, vel)
    np.testing.assert_allclose(yaw_rate[1:-1], 0.3, atol=1e-3)
    np.testing.assert_allclose(a_long[1:-1], 1.0, atol=0.02)
    np.testing.assert_allclose(a_lat[1:-1], speed[1:-1] * 0.3, rtol=0.02)  # v * yaw rate


def test_shard_sink_writes_in_order_and_rolls_over(tmp_path):
    sink = ShardSink(tmp_path, "ep1", max_bytes=2500, workers=3)
    for k in range(6):
        sink.submit(f"ep1/{k:06d}", lambda k=k: {"png": bytes([k]) * 1000, "json": json.dumps({"frame": k}).encode()})
    shards = sink.close()
    assert len(shards) >= 2 and all(p.exists() for p in shards)
    names = []
    for p in shards:
        with tarfile.open(p) as tf:
            names += tf.getnames()
    keys = [n.rsplit(".", 1)[0] for n in names if n.endswith(".json")]
    assert keys == [f"ep1/{k:06d}" for k in range(6)]  # order preserved across threads and shards


def test_perturbed_frames_are_not_flagged_for_their_position_but_collisions_still_count():
    st = ExclusionState(start_speed=2.0)
    st.update(speed=5, lateral=2.7, half_width=5.5, lane_target=2.7, damage=0, missing=False, t=0.0)
    assert st.update(speed=5, lateral=-1.2, half_width=5.5, lane_target=2.7, damage=0, missing=False, t=0.1,
                     perturbed=True) == []
    assert st.update(speed=5, lateral=8.0, half_width=5.5, lane_target=2.7, damage=3, missing=False, t=0.2,
                     perturbed=True) == ["collision"]
    assert primary_keep(["recovery_failed", "lane_departure"]) == 3
    assert primary_keep(["perturbation"]) == 1 and primary_keep(["settling"]) == 2


def test_tiny_damage_at_start_up_is_not_a_collision():
    st = ExclusionState(start_speed=2.0)
    st.update(speed=0.3, lateral=2.7, half_width=5.5, lane_target=2.7, damage=0.0, missing=False, t=0.0)
    assert "collision" not in st.update(speed=0.5, lateral=2.7, half_width=5.5, lane_target=2.7, damage=0.05,
                                        missing=False, t=0.1)  # pilot 5 train_03: suspension settling
    assert "collision" in st.update(speed=5, lateral=2.7, half_width=5.5, lane_target=2.7, damage=40.0,
                                    missing=False, t=0.2)
