import math

import numpy as np

from avtrain.pathing import PATH_DISTANCES
from avtrain.synth import CAMERA_XY, FOV_Y_DEG, shifted_path, shifted_view

H, W = 168, 224
F = (H / 2) / math.tan(math.radians(FOV_Y_DEG) / 2)
CX, CY = (W - 1) / 2, (H - 1) / 2
CAM_HEIGHT = 1.3


def ground_scene():
    # Flat ground below the horizon, no depth (sky) above it. Red encodes each ground
    # point's lateral position in the vehicle frame (0.1 m per level), so a re-rendered
    # pixel can be checked against where the moved camera's ray really hits the ground.
    v, u = np.mgrid[0:H, 0:W].astype(float)
    below = v > CY + 2
    z = np.where(below, CAM_HEIGHT * F / np.maximum(v - CY, 1e-6), 0.0)
    world_y = CAMERA_XY[1] - (u - CX) / F * z
    rgb = np.zeros((H, W, 3), np.uint8)
    rgb[..., 0] = np.where(below, np.clip(128 + 10 * world_y, 0, 255), 0).round()
    rgb[..., 2] = np.where(below, 0, 255)  # sky is blue
    return rgb, np.where(below, 1 / np.maximum(z, 1e-6), 0.0).astype(np.float32)


def test_no_move_returns_the_same_frame():
    rgb, inv = ground_scene()
    out, seen = shifted_view(rgb, inv, 0.0, 0.0)
    assert np.array_equal(out, rgb) and seen.all()


def test_a_sideways_shift_shows_the_ground_from_the_new_position():
    rgb, inv = ground_scene()
    shift = 0.8  # car moved 0.8 m left
    out, seen = shifted_view(rgb, inv, shift, 0.0)
    v, u = np.mgrid[0:H, 0:W].astype(float)
    z = CAM_HEIGHT * F / np.maximum(v - CY, 1e-6)
    expected_y = CAMERA_XY[1] + shift - (u - CX) / F * z  # where the new camera's ray meets the ground
    check = seen & (v > CY + 20) & (np.abs(expected_y) < 12)  # near ground, inside the colour range
    got_y = (out[..., 0].astype(float) - 128) / 10
    err = np.abs(got_y - expected_y)[check]
    assert check.sum() > 5000
    assert np.median(err) < 0.06 and np.percentile(err, 99) < 0.3
    # The car moved left, so the strip on the left edge near the bonnet was never seen
    assert not seen[-1, :10].any() and seen[-1, -10:].all()


def test_a_yaw_turns_the_far_scene_across_the_image():
    rgb, inv = ground_scene()
    sky = rgb.copy()
    sky[..., 1] = np.arange(W)  # columns are labelled in the green channel
    yaw = math.atan(10 / F)     # turning left by this much moves the far scene 10 px right
    out, _ = shifted_view(sky, np.zeros_like(inv), 0.0, yaw)
    assert np.array_equal(out[:5, int(CX) + 10, 1], sky[:5, int(CX), 1])


def test_the_label_path_rejoins_the_expert_line():
    straight = np.column_stack([PATH_DISTANCES, np.zeros(len(PATH_DISTANCES))])
    assert np.allclose(shifted_path(straight, 0.0, 0.0), straight)
    moved = shifted_path(straight, 1.0, 0.0, merge_m=12.0)  # car 1 m left of the expert's line
    lateral = moved[:, 1]
    assert -0.1 < lateral[0] < 0 and np.allclose(lateral[PATH_DISTANCES.index(12.0):], -1.0)
    assert np.all(np.diff(lateral) <= 0)  # steers back steadily, never away
    turned = shifted_path(straight, 0.0, math.radians(10))  # car yawed left: the line now lies to its right
    assert np.allclose(turned[:, 1], -np.sin(math.radians(10)) * straight[:, 0], atol=1e-5)
