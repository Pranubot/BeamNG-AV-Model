"""Closed-loop evaluation logic (no simulator): control mapping and the drive monitor.

The plan compares models by closed-loop route completion, not validation loss
(section 8). DriveMonitor ends a policy drive the way a safety driver would
take over, and summarizes how far and how cleanly it got.
"""

from __future__ import annotations

import numpy as np

from avmap.episode import LANE_MARGIN_M, OFF_ROUTE_M

STOP_SPEED_MPS = 0.5      # below this, braking is done with the parking brake (arcade shifting reverses)
ARRIVAL_M = 15.0          # as in tools.collect
LEFT_ROAD_MARGIN_M = 1.0  # car centre this far past the road edge -> off the road
MIN_HALF_WIDTH_M = 3.0    # route widths taper to ~3 m at some road ends (test_03/05 starts); real lanes don't
FAIL_HOLD_S = 0.5         # a failure condition must persist this long
COLLISION_DAMAGE = 50.0   # damage rise per frame that ends the drive
TIME_FACTOR = 2.5         # time limit: this many times the route time at the target speed


LAUNCH_SPEED_MPS = 1.5    # launch assist below this speed...
LAUNCH_THROTTLE = 0.1     # ...gives at least this much throttle (the AI pulls away with ~0.05-0.12)
LAUNCH_BRAKE_ACCEL = -0.2  # ...unless the policy asks for real braking


def controls_from_output(steer: float, accel: float, speed: float, launch_assist: bool = False) -> dict:
    # launch_assist: from rest, the policy's small accel (inside its error) is
    # lifted to LAUNCH_THROTTLE; the result says whether it applied ("launch").
    launch = launch_assist and speed < LAUNCH_SPEED_MPS and LAUNCH_BRAKE_ACCEL < accel < LAUNCH_THROTTLE
    if launch:
        accel = LAUNCH_THROTTLE
    throttle, brake = max(accel, 0.0), max(-accel, 0.0)
    parking = 0.0
    if speed < STOP_SPEED_MPS and brake > 0:
        brake, parking = 0.0, 1.0
    out = {"steering": float(np.clip(steer, -1.0, 1.0)), "throttle": float(min(throttle, 1.0)),
           "brake": float(min(brake, 1.0)), "parkingbrake": parking}
    return {**out, "launch": launch} if launch_assist else out


class DriveMonitor:
    """Termination and metrics for one policy drive along a planned route."""

    def __init__(self, route_length: float, start_m: float, speed_mps: float, stall_s: float = 10.0,
                 start_grace_s: float = 10.0):
        self.route_length, self.start_m = route_length, start_m
        self.time_limit = TIME_FACTOR * (route_length - start_m) / max(speed_mps, 1.0) + start_grace_s
        self.stall_s, self.start_grace_s = stall_s, start_grace_s
        self.progress = start_m
        self.lane_err: list[float] = []
        self.departures, self.in_departure = 0, False
        self.last_damage: float | None = None
        self.since: dict[str, float] = {}
        self.t = 0.0
        self.moving = False

    def _held(self, name: str, cond: bool, t: float, hold: float) -> bool:
        if not cond:
            self.since.pop(name, None)
            return False
        start = self.since.setdefault(name, t)
        return t - start >= hold - 1e-9

    def update(self, t: float, progress_m: float, lateral: float, lane_target: float, half_width: float,
               damage: float, speed: float) -> str | None:
        self.t = t
        self.progress = max(self.progress, progress_m)
        self.lane_err.append(abs(lateral - lane_target))
        half_width = max(half_width, MIN_HALF_WIDTH_M)
        departed = lateral < -LANE_MARGIN_M or lateral > half_width + LANE_MARGIN_M
        self.departures += int(departed and not self.in_departure)
        self.in_departure = departed
        collided = self.last_damage is not None and damage - self.last_damage >= COLLISION_DAMAGE
        self.last_damage = damage
        if collided:
            return "collision"
        if self.progress >= self.route_length - ARRIVAL_M:
            return "arrived"
        if self._held("left_road", lateral > half_width + LEFT_ROAD_MARGIN_M, t, FAIL_HOLD_S):
            return "left_road"
        # Right of the lane line but still on the road is another lane, not another
        # route: the lane line hugs the centre where the route's width data tapers.
        off_left = lane_target - lateral > OFF_ROUTE_M
        off_right = lateral - lane_target > OFF_ROUTE_M and lateral > half_width
        if self._held("off_route", off_left or off_right, t, FAIL_HOLD_S):
            return "off_route"
        self.moving = self.moving or speed >= 2.0
        # a stop counts once the car has moved (or never pulled away within the grace period)
        if self._held("stalled", (self.moving or t > self.start_grace_s) and speed < 0.3, t, self.stall_s):
            return "stalled"
        if t > self.time_limit:
            return "timeout"
        return None

    def summary(self) -> dict:
        err = np.asarray(self.lane_err) if self.lane_err else np.zeros(1)
        driven = self.progress - self.start_m
        return {"completion": round(driven / max(self.route_length - self.start_m, 1e-6), 4),
                "distance_m": round(driven, 1), "sim_seconds": round(self.t, 1),
                "lane_error_mean_m": round(float(err.mean()), 3),
                "lane_error_p95_m": round(float(np.percentile(err, 95)), 3),
                "lane_departures": self.departures,
                "departures_per_km": round(self.departures / max(driven / 1000, 1e-3), 2)}


class SpeedController:
    """Longitudinal control for steering-only evaluation (tools.drive --speed-control).

    The trained policies settle at ~2 m/s in closed loop (speed input plus tiny
    pull-away throttle labels: the "inertia" problem), which hides how they
    steer. This PI controller holds the AI driver's typical speed per command
    instead (stage-1 data at 30 km/h: medians 8.3 / 7.6 left / 5.9 right m/s),
    while the policy keeps steering.
    """

    COMMAND_FACTOR = {"follow_lane": 1.0, "straight": 1.0, "left": 0.9, "right": 0.66}

    def __init__(self, route_speed: float, kp: float = 0.25, ki: float = 0.05, i_max: float = 2.0):
        self.route_speed, self.kp, self.ki, self.i_max = route_speed, kp, ki, i_max
        self.integral = 0.0

    def target(self, command: str) -> float:
        return self.route_speed * self.COMMAND_FACTOR.get(command, 1.0)

    def reset(self) -> None:
        self.integral = 0.0

    def accel(self, command: str, speed: float, dt: float) -> float:
        return self.accel_to(self.target(command), speed, dt)

    def accel_to(self, target_speed: float, speed: float, dt: float) -> float:
        err = target_speed - speed
        self.integral = float(np.clip(self.integral + err * dt, -self.i_max, self.i_max))
        return float(np.clip(self.kp * err + self.ki * self.integral, -1.0, 1.0))
