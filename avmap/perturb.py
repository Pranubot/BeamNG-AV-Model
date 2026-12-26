"""Disengage-perturb-recover for recovery data (collection plan, section 4a).

Re-sending the AI's script path after disabling it teleports the car back onto
the path (0.40.6 ai.lua driveUsingPath), which would erase the off-centre state
we want. Instead the AI stays engaged and a vehicle-Lua hook replaces its
steering for the perturbation window: BeamNG's AI applies steering through the
global ``input.event("steering", ..., "ai")`` (ai.lua driveCar), looked up at
call time. When the override ends the AI recovers from wherever the car is,
with its route and planning state intact.

The hook also publishes, via electrics (polled with the Electrics sensor):
``avmap_ai_steering`` (what the AI requested) and ``avmap_perturb_steering``
(the override actually applied, 0 when none), so labels can be checked against
what the simulator did.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .episode import primary_keep
from .routeplan import Maneuver

# Installed once per vehicle (idempotent). rawget/rawset avoid strict-global warnings.
LUA_INSTALL = """
if not rawget(_G, 'avmapPerturb') then
  rawset(_G, 'avmapPerturb', {steer = nil})
  local origEvent = input.event
  input.event = function(itype, ivalue, filter, angle, lockType, osClockHP, source)
    if itype == "steering" and source == "ai" then
      local st = rawget(_G, 'avmapPerturb')
      electrics.values.avmap_ai_steering = ivalue
      if st.steer ~= nil then
        ivalue = st.steer
        electrics.values.avmap_perturb_steering = ivalue
      else
        electrics.values.avmap_perturb_steering = 0
      end
    end
    return origEvent(itype, ivalue, filter, angle, lockType, osClockHP, source)
  end
end
""".strip()

JUNCTION_BEFORE_M = 45.0  # no perturbation this close before a junction (command approach 30 m + margin)
JUNCTION_AFTER_M = 15.0  # ...or this close after one
ROUTE_START_M = 40.0
# Positive normalized steering pushes the car right, toward the kerb in right-hand
# traffic (pilot 5: 8 of 10 events with clear movement; the other two started
# unsettled). Kerb-ward overrides are weaker and guarded by the room to the edge.
KERB_STEER_SIGN = 1.0


def lua_set(steer: float) -> str:
    if not -1.0 <= steer <= 1.0:
        raise ValueError(f"steering override {steer} outside -1..1")
    return f"rawget(_G, 'avmapPerturb').steer = {steer:.6f}"


def lua_clear() -> str:
    return "rawget(_G, 'avmapPerturb').steer = nil"


def stretch_is_clear(maneuvers: list[Maneuver], progress_m: float, start_m: float = 0.0,
                     before_m: float = JUNCTION_BEFORE_M) -> bool:
    # Away from the episode start and from every junction (plan: initially away
    # from junctions, barriers and high-speed corners). start_m: where along the
    # route the episode spawned (collect --start-m). A smaller before_m lets
    # overrides start on the approach, so the AI recovers going into the turn.
    if progress_m - start_m < ROUTE_START_M:
        return False
    return all(not (m.junction_m - before_m <= progress_m <= m.junction_m + JUNCTION_AFTER_M)
               for m in maneuvers)


@dataclass
class Perturbation:
    pid: int
    start_frame: int  # first frame whose controls are overridden
    steer: float
    duration_frames: int
    start_progress_m: float
    end_frame: int | None = None  # last overridden frame
    recovered_frame: int | None = None
    outcome: str | None = None  # recovered | timeout | episode_end
    cut_short: bool = False  # ended early by a safety limit (lane error or room to the kerb)
    max_abs_lane_err_m: float = 0.0
    start_lane_err_m: float = 0.0  # where the car was when the override began (its own effect = the change)
    min_edge_gap_m: float | None = None  # closest the car's centre came to the road edge (None: not measured)

    def to_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}


@dataclass(frozen=True)
class Decision:
    phase: str  # label for the frame just observed: clean | perturbation | handover | recovery
    pid: int | None  # perturbation the frame belongs to
    send: float | str | None  # override to apply before the next step: steering value, "clear", or None


class PerturbationScheduler:
    """Seeded schedule of steering overrides and the phase of every frame.

    Call update() once per frame after observing it; apply ``send`` before the
    next physics step. A frame's controls are those applied during the steps
    leading to it, so the frame on which a perturbation is decided is still
    clean, and the override starts with the next frame.
    """

    def __init__(self, rng: np.random.Generator, every_m: float = 80.0, steer_range=(0.03, 0.10),
                 duration_range=(0.3, 0.6), hz: float = 10.0, min_speed: float = 4.0, recover_tol_m: float = 0.5,
                 recover_hold_s: float = 1.0, recover_timeout_s: float = 8.0, max_lane_err_m: float = 1.2,
                 min_edge_gap_m: float = 1.8, start_edge_margin_m: float = 0.6, settle_tol_m: float = 0.6,
                 settle_s: float = 1.0, kerb_scale: float = 0.6,
                 centre_only_gap_m: float | None = None):
        # Pilot 4: 0.05-0.25 for up to 1.0 s put the car into a kerbside lamp post.
        # Pilot 5 (0.03-0.10, 0.3-0.6 s, 1.0 m symmetric cut-off): overrides themselves were mild, but
        # several started while the car was still ~1.8 m off target after a corner, and four events
        # left only 0.6-1.0 m between the car's centre and the road edge (wheels at the kerb).
        # So: start only when settled (within settle_tol_m for settle_s); on the kerb side cut on the
        # room to the edge (min_edge_gap_m, centre-to-edge; ~0.85 m tyre margin for the etk800) and
        # start only with min_edge_gap_m + start_edge_margin_m of room; kerb-ward overrides scaled by
        # kerb_scale; on the centre side (empty opposite lane) cut at max_lane_err_m. Without edge_gap
        # max_lane_err_m applies to both sides.
        # centre_only_gap_m: where the kerb side lacks that room but has at least this much, still start,
        # always toward the centre (the usual lane line leaves under 2.4 m on many streets, so without
        # this whole turn clips passed with no override). None = start nothing there.
        self.rng = rng
        self.every_m = every_m
        self.steer_range = steer_range
        self.duration_range = duration_range
        self.hz = hz
        self.min_speed = min_speed
        self.recover_tol_m = recover_tol_m
        self.recover_hold_s = recover_hold_s
        self.recover_timeout_s = recover_timeout_s
        self.max_lane_err_m = max_lane_err_m
        self.min_edge_gap_m = min_edge_gap_m
        self.start_edge_margin_m = start_edge_margin_m
        self.settle_tol_m = settle_tol_m
        self.settle_s = settle_s
        self.kerb_scale = kerb_scale
        self.centre_only_gap_m = centre_only_gap_m
        self.state = "idle"
        self.perturbations: list[Perturbation] = []
        self.next_trigger_m: float | None = None
        self.frames_left = 0
        self.recovery_t0 = self.hold_t0 = None
        self.settled_since: float | None = None

    def _schedule_next(self, progress_m: float) -> None:
        self.next_trigger_m = progress_m + self.every_m * self.rng.uniform(0.6, 1.4)

    def _too_far(self, lane_err: float, edge_gap: float | None) -> bool:
        if edge_gap is None:
            return abs(lane_err) >= self.max_lane_err_m
        if self.centre_only_gap_m is not None and self.perturbations[-1].steer * KERB_STEER_SIGN < 0:
            return lane_err <= -self.max_lane_err_m  # moving away from the kerb
        return lane_err <= -self.max_lane_err_m or edge_gap < self.min_edge_gap_m

    def _track(self, cur: Perturbation, lane_err: float, edge_gap: float | None) -> None:
        cur.max_abs_lane_err_m = max(cur.max_abs_lane_err_m, abs(lane_err))
        if edge_gap is not None:
            cur.min_edge_gap_m = edge_gap if cur.min_edge_gap_m is None else min(cur.min_edge_gap_m, edge_gap)

    def update(self, frame: int, t: float, progress_m: float, speed: float, lane_err: float, clear: bool,
               edge_gap: float | None = None) -> Decision:
        # lane_err: signed offset from the lane target, positive toward the kerb (right).
        # edge_gap: room from the car's centre to the road edge on the kerb side (m), if known.
        if self.next_trigger_m is None:
            self._schedule_next(progress_m)
        cur = self.perturbations[-1] if self.perturbations else None

        if self.state == "perturbing":
            self._track(cur, lane_err, edge_gap)
            self.frames_left -= 1
            if self.frames_left == 0 or self._too_far(lane_err, edge_gap):
                cur.end_frame, cur.cut_short = frame, self.frames_left > 0
                self.state = "handover"
                return Decision("perturbation", cur.pid, "clear")
            return Decision("perturbation", cur.pid, None)

        if self.state == "handover":
            self._track(cur, lane_err, edge_gap)
            self.state, self.recovery_t0, self.hold_t0 = "recovering", t, None
            return Decision("handover", cur.pid, None)

        if self.state == "recovering":
            self._track(cur, lane_err, edge_gap)
            if abs(lane_err) <= self.recover_tol_m:
                self.hold_t0 = t if self.hold_t0 is None else self.hold_t0
                if t - self.hold_t0 >= self.recover_hold_s:
                    cur.outcome, cur.recovered_frame = "recovered", frame
                    self.state = "idle"
                    self._schedule_next(progress_m)
            else:
                self.hold_t0 = None
            if self.state == "recovering" and t - self.recovery_t0 > self.recover_timeout_s:
                cur.outcome = "timeout"
                self.state = "idle"
                self._schedule_next(progress_m)
            return Decision("recovery", cur.pid, None)

        # idle: start only when the car has settled in its lane and has room to the kerb
        if abs(lane_err) <= self.settle_tol_m:
            self.settled_since = t if self.settled_since is None else self.settled_since
        else:
            self.settled_since = None
        settled = self.settled_since is not None and t - self.settled_since >= self.settle_s
        room = edge_gap is None or edge_gap >= self.min_edge_gap_m + self.start_edge_margin_m
        centre_only = not room and self.centre_only_gap_m is not None and edge_gap >= self.centre_only_gap_m
        if clear and settled and (room or centre_only) and speed >= self.min_speed and progress_m >= self.next_trigger_m:
            sign = float(self.rng.choice([-1.0, 1.0]))
            if centre_only:
                sign = -KERB_STEER_SIGN
            magnitude = float(self.rng.uniform(*self.steer_range)) * (self.kerb_scale if sign == KERB_STEER_SIGN else 1.0)
            steer = sign * magnitude
            frames = max(int(round(self.rng.uniform(*self.duration_range) * self.hz)), 1)
            self.perturbations.append(Perturbation(len(self.perturbations), frame + 1, steer, frames, progress_m,
                                                   start_lane_err_m=lane_err, min_edge_gap_m=edge_gap))
            self.settled_since = None
            self.state, self.frames_left = "perturbing", frames
            return Decision("clean", None, steer)
        return Decision("clean", None, None)

    def finish(self) -> None:
        # Episode ended mid-perturbation or mid-recovery.
        if self.perturbations and self.perturbations[-1].outcome is None:
            self.perturbations[-1].outcome = "episode_end"


def relabel_failed_recoveries(rows: list[dict], perturbations: list[Perturbation]) -> list[dict]:
    # Recovery frames of a perturbation the AI did not recover from (timeout,
    # or the episode ended first) must not become expert labels (plan 4a).
    # Returns new row dicts; the inputs are not modified.
    failed = {p.pid for p in perturbations if p.outcome in ("timeout", "episode_end")}
    out = []
    for r in rows:
        if r.get("perturbation_id") in failed and r.get("phase") in ("handover", "recovery") \
                and "recovery_failed" not in r["exclusion_reasons"]:
            reasons = [*r["exclusion_reasons"], "recovery_failed"]
            r = {**r, "exclusion_reasons": reasons, "label_valid": False, "keep": primary_keep(reasons)}
        out.append(r)
    return out
