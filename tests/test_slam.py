import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from avmap.slam import (DEPTH_SCALE, camera_trajectory, depth_png_array, orbslam_settings, stereo_baseline,
                        tum_line)

K = {"fx": 623.5, "fy": 623.5, "cx": 640.0, "cy": 360.0, "width": 1280, "height": 720}


def frame(pos, fwd, up=(0, 0, 1), t=0.0):
    return {"sim_time": t, "ego": {"pos": list(pos), "dir": list(fwd), "up": list(up)}}


def test_camera_trajectory_applies_offset_and_opencv_axes():
    # Car facing +Y (north); camera 0.6 m left (-X world), 0.77 m forward, 1.32 m up.
    t, centers, rots = camera_trajectory([frame([10, 20, 5], [0, 1, 0], t=1.5)], [0.6, -0.77, 1.32])
    assert t.tolist() == [1.5]
    np.testing.assert_allclose(centers[0], [9.4, 20.77, 6.32])
    r = rots[0]  # camera-to-world, columns = camera x (right), y (down), z (forward)
    np.testing.assert_allclose(r[:, 0], [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(r[:, 1], [0, 0, -1], atol=1e-12)
    np.testing.assert_allclose(r[:, 2], [0, 1, 0], atol=1e-12)
    assert np.linalg.det(r) == pytest.approx(1.0)


def test_tum_line_is_timestamp_position_quaternion_xyzw():
    r = Rotation.from_euler("z", 30, degrees=True).as_matrix()
    parts = tum_line(12.25, np.array([1.0, 2.0, 3.0]), r).split()
    assert len(parts) == 8 and float(parts[0]) == 12.25
    np.testing.assert_allclose([float(p) for p in parts[1:4]], [1, 2, 3])
    q = np.array([float(p) for p in parts[4:]])
    np.testing.assert_allclose(Rotation.from_quat(q).as_matrix(), r, atol=1e-6)


def test_depth_png_is_millimetres_with_sky_and_out_of_range_invalid():
    normalized = np.array([[0.01, 0.2], [0.5, 1.0005]], np.float32)  # 2 m, 40 m, 100 m, sky
    out = depth_png_array(normalized, far=200.0)
    assert out.dtype == np.uint16 and DEPTH_SCALE == 1000.0
    assert out.tolist() == [[2000, 40000], [0, 0]]  # 100 m > 65.535 m max -> invalid


def test_stereo_baseline_from_measured_offsets():
    b = stereo_baseline([0.6, -0.77, 1.32], [0.06, -0.77, 1.32])
    assert b == pytest.approx(0.54)


def test_orbslam_settings_stereo_and_rgbd():
    # Upstream v1.0: a rectified stereo pair is Camera.type "Rectified" with Camera1
    # intrinsics + Stereo.b only ("PinHole" stereo demands Camera2.* and
    # Stereo.T_c1_c2); RGB-D is "PinHole" with distortion terms (TUM1.yaml).
    s = orbslam_settings(K, fps=10, baseline=0.54, mode="stereo")
    assert s.startswith("%YAML:1.0")
    for key in ('File.version: "1.0"', 'Camera.type: "Rectified"', "Camera1.fx: 623.5", "Camera.width: 1280",
                "Camera.fps: 10", "Stereo.b: 0.54", "Stereo.ThDepth:", "ORBextractor.nFeatures:"):
        assert key in s
    assert "DepthMapFactor" not in s and "Camera1.k1" not in s and "Camera2" not in s
    d = orbslam_settings(K, fps=10, baseline=0.54, mode="rgbd")
    assert 'Camera.type: "PinHole"' in d and "Camera1.k1: 0.0" in d
    assert "RGBD.DepthMapFactor: 1000.0" in d
    with pytest.raises(ValueError):
        orbslam_settings(K, fps=10, baseline=0.54, mode="mono-inertial")


def test_orbslam_settings_custom_depth_factor_and_features():
    d = orbslam_settings(K, fps=10, baseline=0.54, mode="rgbd", depth_factor=500, n_features=1500)
    assert "RGBD.DepthMapFactor: 500.0" in d and "ORBextractor.nFeatures: 1500" in d
