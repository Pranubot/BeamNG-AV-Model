import numpy as np
from PIL import Image

from avmap.level import MinimapTile
from avmap.livemap import LiveMap
from avmap.route import PlannedRoute
from avmap.routeplan import Maneuver


def _route() -> PlannedRoute:
    x = np.arange(0, 201, 1.0)
    pts = np.stack([x, 0.5 * x, np.zeros_like(x), np.full_like(x, 8.0)], 1)
    return PlannedRoute("t", "lvl", False, 1.0, pts, {"split": "test"})


def test_world_to_pixel_is_north_up():
    lm = LiveMap(_route(), [], size_px=400)
    (u0, v0), (u1, v1) = lm.to_px([[0, 0], [100, 50]])
    assert u1 > u0 and v1 < v0  # east is right, north is up


def test_render_draws_car_trail_and_tiles():
    tile = MinimapTile(Image.new("RGBA", (512, 512), (0, 255, 0, 255)), (-256, 256, -256, 256))
    lm = LiveMap(_route(), [tile], title="t", maneuvers=[Maneuver(100, 85, 115, "left", 90)], size_px=400)
    assert lm.background[:, :, 1].mean() > 100  # the tile was pasted
    for k in range(0, 100, 10):
        img = lm.render([k, 0.5 * k, 0], [1, 0.5, 0], command="left", speed=8.0, progress=k * 1.118)
    assert img.shape == lm.background.shape
    assert len(lm.trail) == 10
    car = lm.to_px([90, 45])[0]
    assert tuple(img[car[1], car[0]]) != tuple(lm.background[car[1], car[0]])
