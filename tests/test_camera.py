import numpy as np
import pytest

from avmap.camera import camera_pose, depth_to_meters, project

K = dict(fx=500.0, fy=500.0, cx=320.0, cy=240.0)


def test_forward_camera_on_car_heading_east():
    # Car at origin facing +X (east), camera 1.5 m up, 0.27 m to the left.
    pose = camera_pose([0, 0, 0], [1, 0, 0], [0, 0, 1], mount_pos=[0.27, 0.0, 1.5])
    np.testing.assert_allclose(pose.center, [0, 0.27, 1.5])  # left of east is +Y
    np.testing.assert_allclose(pose.forward, [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(pose.right, [0, -1, 0], atol=1e-12)
    np.testing.assert_allclose(pose.down, [0, 0, -1], atol=1e-12)


def test_mount_forward_offset_uses_minus_y():
    pose = camera_pose([10, 0, 0], [1, 0, 0], [0, 0, 1], mount_pos=[0, -1.0, 0])
    np.testing.assert_allclose(pose.center, [11, 0, 0])


def test_side_camera_looks_left():
    pose = camera_pose([0, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, 0], mount_dir=[1.0, 0.0, 0.0])
    np.testing.assert_allclose(pose.forward, [0, 1, 0], atol=1e-12)


def test_project_center_right_and_below():
    pose = camera_pose([0, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, 0])
    pts = np.array([[10, 0, 0], [10, -1, 0], [10, 0, -1]], float)  # ahead, right, below
    uv, z = project(pts, pose, **K)
    np.testing.assert_allclose(z, 10)
    np.testing.assert_allclose(uv[0], [320, 240])
    assert uv[1, 0] == pytest.approx(370) and uv[1, 1] == pytest.approx(240)
    assert uv[2, 0] == pytest.approx(320) and uv[2, 1] == pytest.approx(290)


def test_depth_to_meters_scales_by_far_and_masks_sky():
    d = depth_to_meters(np.array([0.0125, 0.5, 1.0005], np.float32), far=200.0)
    np.testing.assert_allclose(d[:2], [2.5, 100.0], rtol=1e-6)
    assert np.isnan(d[2])
