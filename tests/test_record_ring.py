import numpy as np

from tools.record_ring import snapshot_camera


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
