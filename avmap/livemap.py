"""Live minimap of a drive: level map, planned route, junction commands, the car and its trail.

    lm = LiveMap(route, LevelArchive().minimap(), title="test_01")
    lm.update(pos, forward, command=..., speed=..., progress=...)   # every frame
    lm.close()

Shown in its own OpenCV window, so the policy's camera never sees it (unlike
debug drawing in the sim, which the sensor cameras render too). `render()`
returns the BGR image without a window (tests, saving to video).
"""

from __future__ import annotations

import numpy as np

from avmap.level import MinimapTile
from avmap.route import PlannedRoute

# BGR
COMMAND_COLOURS = {"left": (235, 140, 40), "right": (40, 140, 255), "straight": (80, 200, 80),
                   "follow_lane": (200, 200, 200)}
ROUTE_COLOUR = (60, 180, 255)
DONE_COLOUR = (120, 120, 120)
TRAIL_COLOUR = (60, 60, 230)
CAR_COLOUR = (40, 40, 255)


class LiveMap:
    def __init__(self, route: PlannedRoute, tiles: list[MinimapTile], title: str = "", maneuvers=None,
                 size_px: int = 640, margin_m: float = 60.0, window: str = "AV live map"):
        import cv2  # local: only drives with a map need OpenCV's GUI

        self.cv2, self.route, self.title, self.window = cv2, route, title, window
        xy = route.points[:, :2]
        lo, hi = xy.min(0) - margin_m, xy.max(0) + margin_m
        self.scale = size_px / float((hi - lo).max())  # px per metre
        self.x0, self.y1 = lo[0], hi[1]
        w, h = (np.ceil((hi - lo) * self.scale)).astype(int)
        self.background = self._background(tiles, lo, hi, int(w), int(h))
        self.route_px = self.to_px(xy)
        self.maneuvers = [] if maneuvers is None else list(maneuvers)
        self.trail: list[tuple[int, int]] = []
        self._shown = False

    def to_px(self, xy) -> np.ndarray:
        xy = np.atleast_2d(np.asarray(xy, dtype=np.float64))[:, :2]
        u = (xy[:, 0] - self.x0) * self.scale
        v = (self.y1 - xy[:, 1]) * self.scale
        return np.round(np.stack([u, v], 1)).astype(np.int32)

    def _background(self, tiles, lo, hi, w, h) -> np.ndarray:
        cv2 = self.cv2
        canvas = np.full((h, w, 3), 40, np.uint8)
        for t in tiles:
            left, right, bottom, top = t.extent
            ix0, ix1 = max(left, lo[0]), min(right, hi[0])
            iy0, iy1 = max(bottom, lo[1]), min(top, hi[1])
            if ix0 >= ix1 or iy0 >= iy1:
                continue
            img = np.asarray(t.image.convert("RGB"))
            sx, sy = img.shape[1] / (right - left), img.shape[0] / (top - bottom)
            crop = img[int((top - iy1) * sy):int(np.ceil((top - iy0) * sy)),
                       int((ix0 - left) * sx):int(np.ceil((ix1 - left) * sx))]
            (u0, v0), (u1, v1) = self.to_px([[ix0, iy1], [ix1, iy0]])
            u1, v1 = min(u1, w), min(v1, h)
            if crop.size == 0 or u1 <= u0 or v1 <= v0:
                continue
            canvas[v0:v1, u0:u1] = cv2.resize(crop, (u1 - u0, v1 - v0), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        return (canvas * 0.55).astype(np.uint8)  # dim so the overlay stands out

    def render(self, pos, forward, command: str = "follow_lane", speed: float = 0.0,
               progress: float | None = None, extra: str = "") -> np.ndarray:
        cv2, r = self.cv2, self.route
        img = self.background.copy()
        done = 0 if progress is None else int(np.clip(progress / r.spacing, 0, len(self.route_px) - 1))
        if done > 0:
            cv2.polylines(img, [self.route_px[:done + 1]], False, DONE_COLOUR, 3, cv2.LINE_AA)
        cv2.polylines(img, [self.route_px[done:]], False, ROUTE_COLOUR, 3, cv2.LINE_AA)
        cv2.circle(img, tuple(int(v) for v in self.route_px[0]), 7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.drawMarker(img, tuple(int(v) for v in self.route_px[-1]), (255, 255, 255), cv2.MARKER_TILTED_CROSS,
                       16, 2, cv2.LINE_AA)
        for m in self.maneuvers:
            i = int(np.clip(m.junction_m / r.spacing, 0, len(self.route_px) - 1))
            cv2.circle(img, tuple(int(v) for v in self.route_px[i]), 6,
                       COMMAND_COLOURS.get(m.command, (255, 255, 255)), -1, cv2.LINE_AA)

        car = tuple(int(v) for v in self.to_px(pos)[0])
        if not self.trail or self.trail[-1] != car:
            self.trail.append(car)
        if len(self.trail) > 1:
            cv2.polylines(img, [np.asarray(self.trail, np.int32)], False, TRAIL_COLOUR, 2, cv2.LINE_AA)
        f = np.asarray(forward, dtype=np.float64)[:2]
        f = f / (np.linalg.norm(f) or 1.0)
        tip = np.array([f[0], -f[1]])  # screen v points down
        side = np.array([-tip[1], tip[0]])
        c = np.array(car, np.float64)
        tri = np.round([c + 14 * tip, c - 8 * tip + 7 * side, c - 8 * tip - 7 * side]).astype(np.int32)
        cv2.fillPoly(img, [tri], CAR_COLOUR, cv2.LINE_AA)
        cv2.polylines(img, [tri], True, (255, 255, 255), 1, cv2.LINE_AA)

        lines = [self.title, f"{speed * 3.6:5.1f} km/h   {command}"]
        if progress is not None:
            lines.append(f"{progress:5.0f} / {r.length:.0f} m  ({100 * progress / max(r.length, 1):.0f}%)")
        if extra:
            lines.append(extra)
        cv2.rectangle(img, (0, 0), (300, 12 + 22 * len(lines)), (0, 0, 0), -1)
        for k, text in enumerate(lines):
            colour = COMMAND_COLOURS.get(command, (255, 255, 255)) if k == 1 else (255, 255, 255)
            cv2.putText(img, text, (8, 24 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 1, cv2.LINE_AA)
        return img

    def update(self, pos, forward, **kw) -> np.ndarray:
        img = self.render(pos, forward, **kw)
        if not self._shown:
            self.cv2.namedWindow(self.window, self.cv2.WINDOW_AUTOSIZE)
            self._shown = True
        self.cv2.imshow(self.window, img)
        self.cv2.waitKey(1)  # pump window events; the sim is paused between frames anyway
        return img

    def close(self) -> None:
        if self._shown:
            try:
                self.cv2.destroyWindow(self.window)
                self.cv2.waitKey(1)
            except self.cv2.error:  # already closed by the user
                pass
            self._shown = False


def draw_route_in_sim(bng, route: PlannedRoute, every_m: float = 2.0, height_m: float = 0.15) -> list:
    """Draw the planned route on the road with BeamNG debug lines. Returns ids for `clear_route_in_sim`.

    The sensor cameras render debug drawing too, so the policy will see this line.
    """
    step = max(int(round(every_m / route.spacing)), 1)
    pts = [tuple(float(v) for v in p[:3]) for p in route.points[::step]]
    ids = []
    for k in range(0, len(pts) - 1, 400):  # long polylines in chunks
        ids.append(bng.debug.add_polyline(pts[k:k + 401], (1.0, 0.55, 0.1, 0.9), cling=True, offset=height_m))
    return ids


def clear_route_in_sim(bng, ids: list) -> None:
    for i in ids:
        try:
            bng.debug.remove_polyline(i)
        except Exception:  # noqa: BLE001 - scenario may already be gone
            pass
