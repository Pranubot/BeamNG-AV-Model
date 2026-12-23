import numpy as np

from avmap.driveview import DriveView


def _view() -> DriveView:
    return DriveView("t", fov_y_deg=60.0, cam_forward_m=0.0, cam_height_m=1.5)


def test_road_points_land_on_the_right_side_and_rise_with_distance():
    (u_l, v_l), (u_r, _), (u_c, v_far) = _view().road_to_px([[10, 2], [10, -2], [20, 0]], (480, 640))
    assert u_l < 320 < u_r and u_c == 320
    assert 240 < v_far < v_l  # farther points are nearer the horizon


def test_flat_road_is_no_obstacle_but_a_wall_is():
    v = _view()
    h, w = 42, 56
    slope = (np.arange(h) + 0.5 - h / 2) / v.focal(h)
    road = np.where(slope > 0, slope / 1.5, 0.0)[:, None].repeat(w, 1)  # inverse depth of a flat road
    assert not v.obstacles(road)[0].any()
    wall = road.copy()
    wall[:, :10] = np.maximum(wall[:, :10], 1 / 8.0)  # 8 m ahead on the left
    mask, dist = v.obstacles(wall)
    assert mask[:, :10].any() and not mask[:, 10:].any()
    assert np.allclose(dist[mask], 8.0)


def test_render_draws_the_path_without_touching_the_policy_frame():
    rgb = np.full((480, 640, 3), 100, np.uint8)
    path = np.column_stack([np.arange(2, 21, 2), np.zeros(10)]).astype(float)
    img = _view().render(rgb, path=path, depth=np.zeros((42, 56)), command="left", speed=8.0, to_junction=12.0)
    assert (rgb == 100).all()
    u, v = np.round(_view().road_to_px([[10, 0]], (480, 640))[0]).astype(int)
    assert img[v, u, 1] > 150 and tuple(img[v, 20]) == (100, 100, 100)


def test_sky_is_never_an_obstacle():
    sky = np.zeros((42, 56))
    sky[:8] = 1.0  # the model calls the sky 1 m away
    assert not _view().obstacles(sky)[0].any()
