"""Waypoints the arm drives itself along, for the wiping task.
Fills `absolute_pose_source` with a list of poses instead of a tracked hand, leash left ON deliberately."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Iterable, Literal, Sequence

import numpy as np

SegmentKind = Literal["transit", "contact"]


def _rotation_error(target: np.ndarray, measured: np.ndarray) -> float:
    """Angle in radians between two rotations, via the trace of their relative one.
    Reimplemented rather than imported from ``teleop_math``, to keep this module numpy-only."""
    relative = np.asarray(target, dtype=np.float64) @ np.asarray(measured, dtype=np.float64).T
    cosine = (float(np.trace(relative)) - 1.0) * 0.5
    return float(math.acos(max(-1.0, min(1.0, cosine))))

# Generous on purpose: the leash lets the target lead by up to `lead_limit`, so a
# tight tolerance would stall waiting for a gap held open deliberately.
DEFAULT_ARRIVE_TOLERANCE_M = 0.010

# 5 s at 60 Hz: longer than any wipe segment, short enough an unreachable pose does
# not hang a headless run.
DEFAULT_WAYPOINT_TIMEOUT_TICKS = 300

# Slow: threading a 90 mm block into a 47.363 mm slot.
DEFAULT_DESCEND_SPEED_M_S = 0.05

# Well clear of the 75 mm sponge, so alignment happens with air under the fingers
# rather than sweeping them through the object.
DEFAULT_HOVER_HEIGHT_M = 0.150

# Matches kitchen_spill_check's --sweep-speed default; measured worse at 0.05 m/s
# (31% against 55%), so not a knob to turn down for smoothness.
DEFAULT_WIPE_SPEED_M_S = 0.10


@dataclass(frozen=True)
class Waypoint:
    """One pose to drive to, in WORLD metres, plus what the jaws should be doing.
    World rather than solver frame, matching how the task itself is measured; ``WaypointSource`` converts in one place."""

    position: tuple[float, float, float]
    kind: SegmentKind = "transit"
    # None -> hold whatever the jaws are already doing. True -> closed.
    grip_closed: bool | None = None
    label: str = ""
    # Overrides the plan's default tolerance for this one pose. A wipe's endpoints
    # want the default; a grasp wants to be tight before the jaws close.
    arrive_tolerance_m: float | None = None
    # Ticks to HOLD after arriving. The jaws need travel time a wrist pose does not,
    # or the plan would lift a sponge before the fingers have closed on it.
    dwell_ticks: int = 0
    # Hold Z at the segment's start height until X, Y and the wrist align, then
    # descend -- otherwise the arm takes a diagonal into the target instead of a descent onto it.
    hold_z_until_aligned: bool = False
    # How close X, Y and the wrist must be before Z releases; must sit above the
    # arm's own steady-state wander (~3 mm) or the gate can never open.
    align_tolerance_m: float = 0.005
    # Same rule as above, in radians; got set below the measured wrist wander twice
    # before, so this is sized off the physical jam limit (11.52 deg) instead.
    align_tolerance_rad: float = 0.12
    # Metres per second along the segment; when set, the target is interpolated from
    # the segment start rather than jumped to the goal, which is what makes `contact` mean anything.
    speed_m_s: float | None = None

    def with_position(self, position) -> "Waypoint":
        from dataclasses import replace

        return replace(self, position=tuple(float(v) for v in position))


@dataclass
class WaypointSource:
    """Drives a list of ``Waypoint`` through ``absolute_pose_source``.
    Tool orientation is fixed for the whole plan, which also keeps the orientation floor constant."""

    waypoints: Sequence[Waypoint]
    # World -> solver frame; base_link is yawed 180 degrees so a bare subtraction
    # would mirror the point about the mount.
    mount_rotation: np.ndarray
    root_position: np.ndarray
    # The flange rotation to hold, ALREADY in the solver frame.
    solver_rotation: np.ndarray
    # Returns (translation, rotation) in solver frame; the rotation is the wrist
    # term of the alignment gate, not decoration.
    measured_pose: Callable[[], tuple[np.ndarray, np.ndarray]]
    arrive_tolerance_m: float = DEFAULT_ARRIVE_TOLERANCE_M
    timeout_ticks: int = DEFAULT_WAYPOINT_TIMEOUT_TICKS
    # Seconds per tick for interpolating a segment at its commanded speed; passed in
    # since this module must stay importable without a SimulationApp.
    physics_dt: float = 1.0 / 60.0

    index: int = 0
    ticks_on_current: int = 0
    ticks_arrived: int = 0
    grip_closed: bool = False
    finished: bool = False
    # Filled as the plan runs; a waypoint that timed out is not a crash and must not
    # be silent either.
    timed_out: list[str] = field(default_factory=list)
    last_error_m: float = 0.0
    # Reported per axis: one distance can't tell a stalled descent from a lateral miss.
    last_xy_error_m: float = 0.0
    last_z_error_m: float = 0.0
    last_rot_error_rad: float = 0.0
    last_staged: bool = False

    def __post_init__(self) -> None:
        self.mount_rotation = np.asarray(self.mount_rotation, dtype=np.float64)
        self.root_position = np.asarray(self.root_position, dtype=np.float64)
        self.solver_rotation = np.asarray(self.solver_rotation, dtype=np.float64)
        self.waypoints = list(self.waypoints)
        # Where the current segment began, in solver coordinates; re-based on release
        # so interpolation resumes from where the arm actually settled.
        self._segment_start: np.ndarray | None = None
        # Whether this segment's staged hold has already been released once.
        self._released: bool = False

    def set_waypoints(self, waypoints: Sequence[Waypoint]) -> None:
        """Replace the plan and start it from the top.
        The re-planning hook: a stroke chosen from measured leftovers replaces the one derived from the seeded spill."""
        self.waypoints = list(waypoints)
        self.restart()

    def to_solver(self, world_position) -> np.ndarray:
        """World point -> solver root frame. The one place this conversion lives."""
        world = np.asarray(world_position, dtype=np.float64)
        return self.mount_rotation.T @ (world - self.root_position)

    @property
    def current(self) -> Waypoint | None:
        if self.finished or self.index >= len(self.waypoints):
            return None
        return self.waypoints[self.index]

    def progress(self) -> str:
        total = len(self.waypoints)
        if self.finished:
            return f"done ({total}/{total})"
        wp = self.current
        return (
            f"{self.index + 1}/{total} {wp.label or wp.kind} "
            f"xy {self.last_xy_error_m * 1000:.1f} z {self.last_z_error_m * 1000:.1f} mm "
            f"wrist {math.degrees(self.last_rot_error_rad):.2f}deg"
            + (" [staged]" if self.last_staged else "")
        )

    def _segment_ticks(self, wp: Waypoint, goal: np.ndarray) -> int:
        """Ticks an interpolated segment should take, from its own length and speed.
        ``kitchen_spill_check._sweep``'s budget: travel / speed / dt."""
        if not wp.speed_m_s or self._segment_start is None:
            return 0
        travel = float(np.linalg.norm(goal - self._segment_start))
        return max(1, int(round(travel / max(1e-6, wp.speed_m_s) / max(1e-6, self.physics_dt))))

    def __call__(self):
        """The ``absolute_pose_source`` contract: a solver-frame pose, or ``None``."""
        wp = self.current
        if wp is None:
            self.finished = True
            return None
        if wp.grip_closed is not None:
            self.grip_closed = bool(wp.grip_closed)

        goal = self.to_solver(wp.position)
        position, rotation = self.measured_pose()
        measured = np.asarray(position, dtype=np.float64)
        measured_rot = np.asarray(rotation, dtype=np.float64)
        if self._segment_start is None:
            self._segment_start = measured.copy()

        delta = goal - measured
        self.last_xy_error_m = float(np.linalg.norm(delta[:2]))
        self.last_z_error_m = float(abs(delta[2]))
        self.last_rot_error_rad = _rotation_error(self.solver_rotation, measured_rot)
        self.last_error_m = float(np.linalg.norm(delta))

        # Stage the descent: X, Y and the wrist first, Z only afterwards, tracking
        # across at the height the segment began.
        target = goal.copy()
        staged = bool(wp.hold_z_until_aligned) and (
            self.last_xy_error_m > wp.align_tolerance_m
            or self.last_rot_error_rad > wp.align_tolerance_rad
        )
        if staged:
            target[2] = float(self._segment_start[2])
        elif self.last_staged and not self._released:
            # Re-base once so the descent starts from where the arm settled; without
            # the latch a gate hovering at its tolerance resets the timeout forever.
            self._released = True
            self._segment_start = measured.copy()
            self.ticks_on_current = 0
        self.last_staged = staged

        self.ticks_on_current += 1

        # Interpolate when a speed is set, so the path is held, not just the
        # endpoints -- what makes `kind == "contact"` meaningful.
        budget = self._segment_ticks(wp, goal)
        if not staged and budget:
            fraction = min(1.0, self.ticks_on_current / budget)
            target = self._segment_start + (goal - self._segment_start) * fraction

        tolerance = (
            self.arrive_tolerance_m
            if wp.arrive_tolerance_m is None
            else float(wp.arrive_tolerance_m)
        )
        # Per axis, not on the norm: a 53 mm shortfall in Z with 9 mm of lateral
        # error reads as one 54 mm number, and the two want opposite fixes.
        arrived = (
            not staged
            and self.last_xy_error_m <= tolerance
            and self.last_z_error_m <= tolerance
        )
        # An interpolated segment must also finish walking its path, or an early
        # in-tolerance endpoint short-circuits the stroke.
        if budget and self.ticks_on_current < budget:
            arrived = False

        # Scaled with the segment, because a constant would silently abort any stroke
        # slower than the one it was sized for.
        timeout = max(self.timeout_ticks, 2 * budget)
        if arrived:
            self.ticks_arrived += 1
            if self.ticks_arrived > wp.dwell_ticks:
                self._advance()
        elif self.ticks_on_current >= timeout:
            # Both endpoints plus the axis of the gap: one error number can't tell a
            # refused solve from a clamped floor from the wrong frame.
            self.timed_out.append(
                f"{wp.label or wp.kind}: wanted solver "
                f"({goal[0]:+.4f}, {goal[1]:+.4f}, {goal[2]:+.4f}) "
                f"got ({measured[0]:+.4f}, {measured[1]:+.4f}, {measured[2]:+.4f}) "
                f"-- short by ({delta[0]:+.4f}, {delta[1]:+.4f}, {delta[2]:+.4f}) m, "
                f"wrist {math.degrees(self.last_rot_error_rad):.2f} deg off"
                + (" (still staged: XY/wrist never aligned)" if staged else "")
            )
            self._advance()
        return target, self.solver_rotation

    def restart(self) -> None:
        """Back to the first waypoint, for a plan that repeats.
        Deliberately keeps ``timed_out``: a stall on the first pass is still a fact about the plan."""
        self.index = 0
        self.ticks_on_current = 0
        self.ticks_arrived = 0
        self.finished = False
        self.last_staged = False
        self._segment_start = None
        self._released = False

    def _advance(self) -> None:
        self.index += 1
        self.ticks_on_current = 0
        self.ticks_arrived = 0
        self.last_staged = False
        # Cleared, not carried: the next segment starts wherever this one ended, and
        # a stale start point would make its interpolation walk from the wrong place.
        self._segment_start = None
        self._released = False
        if self.index >= len(self.waypoints):
            self.finished = True


class HandoverSource:
    """The operator has the arm until a plan is handed in, then takes it back.
    Handing over/back is one attribute flipping between a ``WaypointSource`` and ``None``; not armed by a button."""

    def __init__(self) -> None:
        self.active: WaypointSource | None = None
        self.finished_plans: int = 0
        self.last_note: str = "operator has the arm"

    @property
    def busy(self) -> bool:
        return self.active is not None

    def hand_over(self, source: "WaypointSource", note: str = "") -> None:
        self.active = source
        self.last_note = note or f"running {len(source.waypoints)} waypoints"

    def release(self, note: str = "operator has the arm") -> None:
        """Give the arm back mid-plan. The controller's idle branch latches it."""
        self.active = None
        self.last_note = note

    def __call__(self):
        if self.active is None:
            return None
        out = self.active()
        if out is None:
            self.finished_plans += 1
            stalls = len(self.active.timed_out)
            self.active = None
            self.last_note = (
                f"plan finished ({self.finished_plans} so far"
                + (f", {stalls} stalled waypoint(s)" if stalls else "")
                + "); operator has the arm"
            )
            return None
        return out


class AutonomyGamepad:
    """The controller's 8-wide gamepad interface, driven by the plan.
    Only the grip channel is filled; motion and rail stay zero since the pose source and rail carry handle them."""

    def __init__(self, source: WaypointSource):
        self.source = source

    def advance(self) -> np.ndarray:
        # The jaw code reads `< 0` as closed, matching Se3Gamepad's toggle channel.
        grip = -1.0 if self.source.grip_closed else 1.0
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, grip, 0.0], dtype=np.float64)

    def reset(self) -> None:
        return None

    def close(self) -> None:
        return None


def tcp_z_for_wipe(mount, sponge, *, press_depth_m: float) -> float:
    """World z for the TOOL POINT while wiping -- not the sponge's centre.
    Substituting one for the other is this project's most repeated bug."""
    return float(mount.surface_z) + float(sponge.wipe_tcp_height) - float(press_depth_m)


def grasp_waypoints(
    mount,
    sponge,
    *,
    lift_m: float,
    dwell_ticks: int,
    descend_speed_m_s: float = DEFAULT_DESCEND_SPEED_M_S,
    hover_height_m: float = DEFAULT_HOVER_HEIGHT_M,
    position: tuple[float, float, float] | None = None,
    label: str = "grasp",
) -> list[Waypoint]:
    """Pick the sponge up: hover high, settle, come straight down, close, lift.
    ``position`` overrides the sponge's authored placement, e.g. after a failed attempt has nudged it."""
    if position is None:
        x, y, _ = sponge.world_position(mount)
    else:
        x, y = float(position[0]), float(position[1])
    grasp_z = float(mount.surface_z) + float(sponge.grasp_tcp_height)
    hover_z = float(mount.surface_z) + float(hover_height_m)
    # Must sit above the arm's own steady-state wander (~3 mm) or the descent gate
    # can never open; still well inside the sponge's straddle in its slot.
    approach_tolerance = 0.005
    return [
        Waypoint(
            (x, y, hover_z), "transit", grip_closed=False, label=f"{label} hover",
            arrive_tolerance_m=approach_tolerance, dwell_ticks=dwell_ticks,
        ),
        # Holds hover_z until X, Y and the wrist align, then comes straight down, so
        # the fingers are over the slot before any descent happens.
        Waypoint(
            (x, y, grasp_z), "transit", grip_closed=False,
            label=f"{label} descend", arrive_tolerance_m=approach_tolerance,
            hold_z_until_aligned=True, align_tolerance_m=approach_tolerance,
            speed_m_s=descend_speed_m_s,
        ),
        Waypoint(
            (x, y, grasp_z), "contact", grip_closed=True,
            label=f"{label} close", arrive_tolerance_m=approach_tolerance, dwell_ticks=dwell_ticks,
        ),
        Waypoint(
            (x, y, grasp_z + float(lift_m)), "transit", grip_closed=True,
            label=f"{label} lift", speed_m_s=descend_speed_m_s,
        ),
    ]


def grasp_at(
    hover: tuple[float, float, float],
    grasp: tuple[float, float, float],
    *,
    lift_m: float,
    dwell_ticks: int,
    descend_speed_m_s: float = DEFAULT_DESCEND_SPEED_M_S,
    label: str = "grasp",
) -> list[Waypoint]:
    """Grasp using two poses given outright, in world metres, TCP frame.
    Unlike ``grasp_waypoints``, takes poses from a caller who already knows where the object can be picked up."""
    hx, hy, hz = (float(v) for v in hover)
    gz = float(grasp[2])
    return [
        Waypoint(
            (hx, hy, hz), "transit", grip_closed=False, label=f"{label} hover",
            dwell_ticks=dwell_ticks,
        ),
        Waypoint(
            (hx, hy, gz), "transit", grip_closed=False, label=f"{label} descend",
            hold_z_until_aligned=True, speed_m_s=descend_speed_m_s,
        ),
        Waypoint(
            (hx, hy, gz), "contact", grip_closed=True, label=f"{label} close",
            dwell_ticks=dwell_ticks,
        ),
        Waypoint(
            (hx, hy, gz + float(lift_m)), "transit", grip_closed=True,
            label=f"{label} lift", speed_m_s=descend_speed_m_s,
        ),
    ]


def wipe_waypoints(
    stroke: tuple[float, float, float, float],
    *,
    lift_m: float,
    tcp_z: float | None = None,
    descend_speed_m_s: float = DEFAULT_DESCEND_SPEED_M_S,
    wipe_speed_m_s: float = DEFAULT_WIPE_SPEED_M_S,
    label: str = "wipe",
) -> list[Waypoint]:
    """One push stroke as five poses, matching ``kitchen_spill_check``'s box.
    The push is the only ``contact`` segment; descent and push are interpolated so the sponge holds its press plane."""
    x, start_y, end_y, press_z = (float(v) for v in stroke)
    if tcp_z is not None:
        press_z = float(tcp_z)
    high_z = press_z + float(lift_m)
    return [
        Waypoint((x, start_y, high_z), "transit", label=f"{label} approach"),
        Waypoint(
            (x, start_y, press_z), "transit", label=f"{label} descend",
            hold_z_until_aligned=True, speed_m_s=descend_speed_m_s,
        ),
        Waypoint(
            (x, end_y, press_z), "contact", label=f"{label} push",
            speed_m_s=wipe_speed_m_s,
        ),
        Waypoint((x, end_y, high_z), "transit", label=f"{label} lift"),
        Waypoint((x, start_y, high_z), "transit", label=f"{label} return"),
    ]


def offset_strokes(
    stroke: tuple[float, float, float, float],
    *,
    count: int,
    step_m: float,
) -> list[tuple[float, float, float, float]]:
    """``count`` strokes fanned sideways about the spill's centreline.
    Repeating one stroke measurably does nothing; ordered centre-out so a cut plan does the pass that matters most."""
    x, start_y, end_y, press_z = (float(v) for v in stroke)
    count = max(1, int(count))
    order = [0]
    for n in range(1, count // 2 + 2):
        order.extend([-n, n])
    return [(x + k * float(step_m), start_y, end_y, press_z) for k in order[:count]]


def plan_clean(
    strokes: Iterable[tuple[float, float, float, float]],
    *,
    lift_m: float,
    tcp_z: float | None = None,
    descend_speed_m_s: float = DEFAULT_DESCEND_SPEED_M_S,
    wipe_speed_m_s: float = DEFAULT_WIPE_SPEED_M_S,
    labels: Sequence[str] | None = None,
) -> list[Waypoint]:
    """A whole wiping job: every stroke, in order, as one waypoint list.
    Deliberately plain data over a fixed fan -- this is the piece a planner replaces with a view of the leftovers."""
    strokes = list(strokes)
    names = list(labels) if labels is not None else [f"stroke {i + 1}" for i in range(len(strokes))]
    out: list[Waypoint] = []
    for stroke, name in zip(strokes, names):
        out.extend(
            wipe_waypoints(
                stroke,
                lift_m=lift_m,
                tcp_z=tcp_z,
                descend_speed_m_s=descend_speed_m_s,
                wipe_speed_m_s=wipe_speed_m_s,
                label=name,
            )
        )
    return out


__all__ = [
    "DEFAULT_ARRIVE_TOLERANCE_M",
    "DEFAULT_WAYPOINT_TIMEOUT_TICKS",
    "AutonomyGamepad",
    "HandoverSource",
    "SegmentKind",
    "Waypoint",
    "WaypointSource",
    "grasp_at",
    "grasp_waypoints",
    "offset_strokes",
    "plan_clean",
    "tcp_z_for_wipe",
    "wipe_waypoints",
]
