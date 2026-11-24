"""Building blocks for exporting recorded sessions to SLAM tools (ORB-SLAM3, evo).

* Ground truth: camera-to-world poses of a rig camera in OpenCV axes (x right,
  y down, z forward), from the ego state plus the measured vehicle-space offset
  (extrinsics.json), as TUM lines ``t tx ty tz qx qy qz qw``.
* Depth: 16-bit PNG in millimetres (TUM-style, DepthMapFactor 1000); sky and
  anything beyond the 16-bit range (65.5 m) are 0 = invalid.
* Settings: ORB-SLAM3 v1.0 YAML for a rectified pinhole stereo pair or RGB-D.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .camera import SKY_THRESHOLD, camera_pose

DEPTH_SCALE = 1000.0  # PNG units per meter
DEPTH_MAX_M = np.iinfo(np.uint16).max / DEPTH_SCALE

# ORB-SLAM3 parameters. Stereo.ThDepth * baseline is the "close point" range
# (40 * 0.54 m ~ 22 m). Feature count scaled up from KITTI's 2000 at ~0.47 MP
# for 1280x720 (~0.92 MP).
ORB_THDEPTH = 40.0
ORB_FEATURES = 3000


def camera_trajectory(frames: list[dict], offset_vehicle, mount_dir=(0.0, -1.0, 0.0)):
    # -> timestamps (N,), camera centers (N, 3), camera-to-world rotations (N, 3, 3)
    t = np.array([f["sim_time"] for f in frames], dtype=float)
    centers, rots = [], []
    for f in frames:
        pose = camera_pose(f["ego"]["pos"], f["ego"]["dir"], f["ego"]["up"], offset_vehicle, mount_dir)
        centers.append(pose.center)
        rots.append(np.column_stack([pose.right, pose.down, pose.forward]))
    return t, np.array(centers), np.array(rots)


def tum_line(t: float, center: np.ndarray, rot_c2w: np.ndarray) -> str:
    qx, qy, qz, qw = Rotation.from_matrix(rot_c2w).as_quat()
    return (f"{t:.6f} {center[0]:.6f} {center[1]:.6f} {center[2]:.6f} "
            f"{qx:.9f} {qy:.9f} {qz:.9f} {qw:.9f}")


def depth_png_array(normalized: np.ndarray, far: float) -> np.ndarray:
    # Normalized simulator depth -> uint16 millimetres; 0 where invalid.
    meters = normalized.astype(np.float64) * far
    valid = (normalized < SKY_THRESHOLD) & (meters < DEPTH_MAX_M)
    return np.where(valid, np.rint(meters * DEPTH_SCALE), 0).astype(np.uint16)


def stereo_baseline(left_offset, right_offset) -> float:
    return float(np.linalg.norm(np.asarray(left_offset, float) - np.asarray(right_offset, float)))


def orbslam_settings(intrinsics: dict, fps: float, baseline: float, mode: str,
                     depth_factor: float = DEPTH_SCALE, n_features: int = ORB_FEATURES) -> str:
    # ORB-SLAM3 settings (File.version 1.0, as in upstream KITTI00-02.yaml and
    # TUM1.yaml). Images are rendered without distortion. The stereo pair is
    # already rectified (identical intrinsics, parallel axes): type "Rectified"
    # takes Camera1 + Stereo.b, whereas "PinHole" stereo would demand Camera2.*
    # and Stereo.T_c1_c2 and rectify again.
    if mode not in ("stereo", "rgbd"):
        raise ValueError(f"mode must be 'stereo' or 'rgbd', not {mode!r}")
    k = intrinsics
    lines = [
        "%YAML:1.0",
        "",
        'File.version: "1.0"',
        'Camera.type: "Rectified"' if mode == "stereo" else 'Camera.type: "PinHole"',
        f"Camera1.fx: {k['fx']}", f"Camera1.fy: {k['fy']}",
        f"Camera1.cx: {k['cx']}", f"Camera1.cy: {k['cy']}",
    ]
    if mode == "rgbd":
        lines += ["Camera1.k1: 0.0", "Camera1.k2: 0.0", "Camera1.p1: 0.0", "Camera1.p2: 0.0"]
    lines += [
        f"Camera.width: {int(k['width'])}", f"Camera.height: {int(k['height'])}",
        f"Camera.fps: {fps:g}",
        "Camera.RGB: 1",
        "",
        f"Stereo.ThDepth: {ORB_THDEPTH}",
        f"Stereo.b: {baseline:.6g}",
    ]
    if mode == "rgbd":
        lines.append(f"RGBD.DepthMapFactor: {float(depth_factor)}")
    lines += [
        "",
        f"ORBextractor.nFeatures: {int(n_features)}",
        "ORBextractor.scaleFactor: 1.2",
        "ORBextractor.nLevels: 8",
        "ORBextractor.iniThFAST: 20",
        "ORBextractor.minThFAST: 7",
        "",
        "Viewer.KeyFrameSize: 0.6", "Viewer.KeyFrameLineWidth: 2.0", "Viewer.GraphLineWidth: 1.0",
        "Viewer.PointSize: 2.0", "Viewer.CameraSize: 0.7", "Viewer.CameraLineWidth: 3.0",
        "Viewer.ViewpointX: 0.0", "Viewer.ViewpointY: -100.0", "Viewer.ViewpointZ: -0.1",
        "Viewer.ViewpointF: 2000.0",
    ]
    return "\n".join(lines) + "\n"
