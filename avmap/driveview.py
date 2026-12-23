"""Driver's view of a policy drive: camera frame, planned path and the solid things the model sees.

    view = DriveView(title="test_01")
    view.update(rgb, path=policy.last["path"], depth=policy.last["depth"], command=..., speed=...)
    view.close()

  * line: the path the model plans to drive over the next 20 m, drawn on the road
  * coloured patches: surfaces standing above the road (walls, barriers, kerb-side
    objects), from the model's own depth estimate; red = close, yellow = far.
    This is geometry, not object recognition: it cannot tell a car from a wall.

Shown in its own OpenCV window: drawing in the sim would be visible to the
policy's camera. Display only, nothing here feeds back into the driving.
"""

from __future__ import annotations

import numpy as np

from avmap.livemap import COMMAND_COLOURS

PATH_COLOUR = (90, 230, 90)  # BGR
CAR_HALF_WIDTH_M = 0.95
OBSTACLE_MIN_M, OBSTACLE_MAX_M = 0.6, 3.0  # height above the road
OBSTACLE_RANGE_M = 25.0
SKY_FRACTION = 0.25  # top part of the picture never marked; a 3 m wall only reaches it within ~5 m


class DriveView:
    def __init__(self, title: str = "", fov_y_deg: float = 60.0, cam_forward_m: float = 0.0, cam_height_m: float = 1.5,
                 window: str = "AV driver view"):
        # The camera sits on the car's centre line and the vehicle position ~0.3 m beside it, so the
        # path drawn from the picture's centre is the one the middle of the car follows.
        # cam_forward_m: camera ahead of the vehicle position (the path's origin); cam_height_m: above the road
        import cv2  # local: only drives with a view need OpenCV's GUI

        self.cv2, self.title, self.window = cv2, title, window
        self.fov_y_deg, self.cam_forward_m, self.cam_height_m = fov_y_deg, cam_forward_m, cam_height_m
        self._shown = False

    def focal(self, h: int) -> float:
        return 0.5 * h / np.tan(np.radians(self.fov_y_deg) / 2)

    def road_to_px(self, xy, hw: tuple[int, int]) -> np.ndarray:
        # Road points (vehicle frame: x forward, y left) -> pixels; flat road, level camera.
        h, w = hw
        xy = np.atleast_2d(np.asarray(xy, dtype=np.float64))
        f, z = self.focal(h), xy[:, 0] - self.cam_forward_m
        z = np.maximum(z, 0.5)
        return np.column_stack([w / 2 - f * xy[:, 1] / z, h / 2 + f * self.cam_height_m / z])

    def obstacles(self, inv_depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # (mask, distance m) per depth cell: surfaces OBSTACLE_MIN..MAX_M above the road and in range.
        h, w = inv_depth.shape
        dist = 1.0 / np.maximum(inv_depth, 1e-3)
        v = np.arange(h)[:, None] + 0.5
        height = self.cam_height_m - (v - h / 2) / self.focal(h) * dist
        # the depth head never learned the sky (no valid depth there) and can call it close
        below_sky = v > SKY_FRACTION * h
        return below_sky & (height > OBSTACLE_MIN_M) & (height < OBSTACLE_MAX_M) & (dist < OBSTACLE_RANGE_M), dist

    def render(self, rgb: np.ndarray, path: np.ndarray | None = None, depth: np.ndarray | None = None,
               command: str = "follow_lane", speed: float = 0.0, steer: float = 0.0,
               target_speed: float | None = None, to_junction: float | None = None) -> np.ndarray:
        cv2 = self.cv2
        img = np.ascontiguousarray(rgb[:, :, ::-1])  # copy: the policy's frame stays untouched
        h, w = img.shape[:2]
        if depth is not None:
            mask, dist = self.obstacles(np.asarray(depth, dtype=np.float64))
            near = np.clip(1.0 - dist / OBSTACLE_RANGE_M, 0, 1)
            tint = np.zeros((*mask.shape, 3), np.float32)
            tint[..., 1], tint[..., 2] = 230 * (1 - near), 255
            alpha = cv2.resize((mask * 0.45).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
            tint = cv2.resize(tint, (w, h), interpolation=cv2.INTER_NEAREST)
            img = (img * (1 - alpha) + tint * alpha).astype(np.uint8)
        if path is not None:
            self._draw_path(img, np.asarray(path, dtype=np.float64))
        lines = [self.title, f"{speed * 3.6:4.1f} km/h" + ("" if target_speed is None
                                                             else f"  (wants {target_speed * 3.6:.0f})"),
                 command.replace("_", " ") + ("" if to_junction is None else f"   junction {to_junction:.0f} m"),
                 f"steer {steer:+.2f}"]
        cv2.rectangle(img, (0, 0), (250, 12 + 22 * len(lines)), (0, 0, 0), -1)
        for k, text in enumerate(lines):
            colour = COMMAND_COLOURS.get(command, (255, 255, 255)) if k == 2 else (255, 255, 255)
            cv2.putText(img, text, (8, 24 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)
        return img

    def _draw_path(self, img: np.ndarray, path: np.ndarray) -> None:
        cv2 = self.cv2
        # start where the road enters the picture (nearer points are below the frame)
        near = self.cam_forward_m + self.cam_height_m * self.focal(img.shape[0]) / (img.shape[0] / 2)
        pts = np.vstack([[0.0, 0.0], path])
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
        t = np.linspace(0, s[-1], 60)
        line = np.column_stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])])
        step = np.gradient(line, axis=0)
        normal = np.column_stack([-step[:, 1], step[:, 0]])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)
        keep = line[:, 0] > near
        if keep.sum() < 2:
            return
        line, normal = line[keep], normal[keep]
        left = self.road_to_px(line + CAR_HALF_WIDTH_M * normal, img.shape[:2])
        right = self.road_to_px(line - CAR_HALF_WIDTH_M * normal, img.shape[:2])
        shade = img.copy()
        cv2.fillPoly(shade, [np.round(np.vstack([left, right[::-1]])).astype(np.int32)], PATH_COLOUR, cv2.LINE_AA)
        cv2.addWeighted(shade, 0.35, img, 0.65, 0, dst=img)
        centre = np.round(self.road_to_px(line, img.shape[:2])).astype(np.int32)
        cv2.polylines(img, [centre], False, PATH_COLOUR, 3, cv2.LINE_AA)

    def update(self, rgb: np.ndarray, **kw) -> np.ndarray:
        img = self.render(rgb, **kw)
        if not self._shown:
            self.cv2.namedWindow(self.window, self.cv2.WINDOW_AUTOSIZE)
            self._shown = True
        self.cv2.imshow(self.window, img)
        self.cv2.waitKey(1)
        return img

    def close(self) -> None:
        if self._shown:
            try:
                self.cv2.destroyWindow(self.window)
                self.cv2.waitKey(1)
            except self.cv2.error:  # already closed by the user
                pass
            self._shown = False
