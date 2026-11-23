import numpy as np

from tests.test_route import square_ring
from tools.record_ring import (PATH_LEAD_M, ai_is_driving, build_path_script, measure_sensor_offsets,
                               snapshot_camera, summarize_offsets)


class FakePositionedSensor:
    def __init__(self, world_pos):
        self.world_pos = world_pos

    def get_position(self):
        return tuple(self.world_pos)


def test_measured_offsets_are_vehicle_space_from_state_pos():
    # Car at (100, 50, 10) facing +Y (north): left is -X, back is -Y.
    state = {"pos": [100.0, 50.0, 10.0], "dir": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0]}
    cam = FakePositionedSensor([99.62, 49.0, 11.3])  # 0.38 left, 1.0 back, 1.3 up
    off = measure_sensor_offsets({"cam": cam}, state)["cam"]
    np.testing.assert_allclose(off, [0.38, 1.0, 1.3], atol=1e-9)


def test_summarize_offsets_reports_median_and_spread():
    samples = [{"cam": [0.6, 0.1, 1.3]}, {"cam": [0.61, 0.1, 1.3]}, {"cam": [0.6, 0.12, 1.3]}]
    s = summarize_offsets(samples)["cam"]
    assert s["offset_vehicle"] == [0.6, 0.1, 1.3]
    assert s["samples"] == 3 and abs(s["max_deviation_m"] - 0.02) < 1e-9


def test_ai_is_driving_rejects_the_coasting_car_from_the_failed_pilot():
    # 0.40.6 path-driver pilot: AI never engaged, electrics frozen at these values
    # while the car rolled downhill into a wall.
    coasting = {"steering_input": 0.02, "throttle_input": 0.0, "brake_input": 0.0}
    assert not ai_is_driving(coasting, idle_steering=0.02)


def test_ai_is_driving_accepts_throttle_brake_or_steering():
    assert ai_is_driving({"throttle_input": 0.3}, idle_steering=0.0)
    assert ai_is_driving({"brake_input": 0.2}, idle_steering=0.0)
    assert ai_is_driving({"steering_input": -0.2}, idle_steering=0.02)


def test_path_script_starts_at_car_pose_then_follows_lane_ahead():
    r = square_ring()  # 400 m CCW ring, width 8, z 10
    car = [3.0, -2.2, 10.6]
    script = build_path_script(r, 0, 120.0, car, [1, 0, 0], [0, 0, 1])
    first, second = script[0], script[1]
    assert (first["x"], first["y"], first["z"]) == (3.0, -2.2, 10.6)
    assert first["dir"] == {"x": 1.0, "y": 0.0, "z": 0.0} and first["up"]["z"] == 1.0
    assert second["x"] == PATH_LEAD_M and second["y"] < 0  # ahead of the car, right of center
    assert all(set(n) >= {"x", "y", "z", "r"} for n in script)
    assert all("dir" not in n for n in script[1:])
    xy = np.array([[n["x"], n["y"]] for n in script[1:]])
    length = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
    assert 100 < length < 120  # lane line is ~120 m minus the lead, inside corners a bit shorter


class FakeShmemCamera:
    # Mimics beamngpy's shared-memory Camera: poll_raw() hands out memoryviews
    # into buffers that the simulator overwrites on the next render.

    def __init__(self, size: int = 16):
        self.colour = bytearray(size)
        self.depth = bytearray(size)

    def poll_raw(self) -> dict:
        return {"colour": memoryview(self.colour), "depth": memoryview(self.depth), "annotation": None}

    def render_next_frame(self, value: int) -> None:
        self.colour[:] = bytes([value]) * len(self.colour)
        self.depth[:] = bytes([value]) * len(self.depth)


def test_snapshot_is_not_overwritten_by_the_next_render():
    cam = FakeShmemCamera()
    cam.render_next_frame(1)
    snap = snapshot_camera(cam)
    cam.render_next_frame(2)  # simulator renders the next frame into the same buffers
    assert set(snap["colour"]) == {1}
    assert set(snap["depth"]) == {1}


def test_snapshot_returns_plain_bytes_and_keeps_missing_streams_none():
    cam = FakeShmemCamera()
    snap = snapshot_camera(cam)
    assert isinstance(snap["colour"], bytes) and isinstance(snap["depth"], bytes)
    assert snap["annotation"] is None
    # Decodable the way the writers use it.
    assert np.frombuffer(snap["depth"], dtype=np.uint8).size == 16


def test_snapshot_ignores_non_buffer_values_for_streams_not_rendered():
    # The simulator reports streams a camera does not render (no shared memory
    # bound) as plain numbers, e.g. the buffer size, rather than data.
    class NoDepthCamera(FakeShmemCamera):
        def poll_raw(self) -> dict:
            return {"colour": memoryview(self.colour), "depth": 3686400.0, "annotation": 3686400.0}

    snap = snapshot_camera(NoDepthCamera())
    assert isinstance(snap["colour"], bytes)
    assert snap["depth"] is None and snap["annotation"] is None
