"""Waypoints the arm drives itself along, for the wiping task.

**This is the seam an agent plans into.** ``parol6_teleop`` already accepts an
absolute Cartesian target through ``Parol6GamepadController.absolute_pose_source``
-- one zero-arg callable returning ``(translation, rotation)`` in the solver's root
frame, or ``None`` to latch the arm. VR fills it from a tracked hand
(the VR path, now removed); this module fills it from a *list of poses*, which
is the narrowest possible autonomous driver: everything downstream -- the
orientation floor, the IK solve, the failed-solve re-base, the jaws, the rail carry
-- is the code a human already drives.

Why waypoints rather than an agent in the control loop, recorded because it is the
whole cost argument: at 60 Hz a 30 s task is ~1800 decisions. As waypoints it is
one plan per patch plus a re-score, so 5-15. The executor below is what makes that
ratio, and it is the same ratio whether the transit between waypoints is a straight
line or a cuMotion trajectory.

## Two kinds of segment, and the distinction is not "does it touch something"

``Waypoint.kind`` is ``transit`` or ``contact``, and the question it answers is
**does the path shape matter**:

* ``transit`` -- only the endpoints mean anything. Getting to the sponge, lifting
  clear, sliding to the next patch. Any safe path will do, so this is the segment a
  collision-aware planner can own.
* ``contact`` -- *the path is the task*. A wipe is a straight line held at a press
  height; deviate in the middle and you have not wiped, whatever the endpoints say.
  ``kitchen_spill_check`` fails its own run at ``worst_drive_error > 0.010`` for
  exactly this reason.

So a trajectory optimiser must never be handed a ``contact`` segment on the grounds
that it reaches the same endpoint.

## The leash is ON here, and the reason is not the VR one

``Parol6GamepadController`` reports the target's lead over the measured tool on the
absolute path but does **not** clamp it, because a VR operator can see the gap and
close it by moving their hand. A planner cannot. But the windup argument that
justifies the leash for a stick does not apply either -- a waypoint is a *bounded*
pose, so it cannot run away the way an accumulating stick target does.

The actual reason is better: **the leash turns a coarse waypoint into a
rate-limited approach.** Clamped to 0.12 m ahead of the measured tool, a target
0.4 m away becomes a controlled follow rather than a full-speed slew at whatever
the drives will do. That is what makes it safe to write a stroke as four poses
instead of ninety-six, and it is why ``arrive_tolerance_m`` below can be generous.

Pure Python and numpy. Isaac imports stay function-local so this module can be
imported, and its geometry checked, without a ``SimulationApp``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Iterable, Literal, Sequence

import numpy as np

SegmentKind = Literal["transit", "contact"]


def _rotation_error(target: np.ndarray, measured: np.ndarray) -> float:
    """Angle in radians between two rotations, via the trace of their relative one.

    ``parol6_teleop_math.rodrigues_log`` would do this too, but importing it here
    would drag that module in for one scalar; this is the same arithmetic in four
    lines and keeps ``parol6_autonomy`` standing on numpy alone.
    """
    relative = np.asarray(target, dtype=np.float64) @ np.asarray(measured, dtype=np.float64).T
    cosine = (float(np.trace(relative)) - 1.0) * 0.5
    return float(math.acos(max(-1.0, min(1.0, cosine))))

# How close the tool must get to a waypoint before the plan advances. Generous on
# purpose: the leash means the target leads the arm by up to `lead_limit` while it
# is moving, so a tight tolerance would stall every waypoint waiting for a gap the
# leash is deliberately holding open.
DEFAULT_ARRIVE_TOLERANCE_M = 0.010

# Ticks a single waypoint may hold the plan up before it is abandoned. At 60 Hz
# this is 5 s, which is longer than any segment in a wipe and short enough that an
# unreachable pose does not hang a headless run. Interpolated segments scale their
# own budget up from this rather than living under it.
DEFAULT_WAYPOINT_TIMEOUT_TICKS = 300

# Descent onto the sponge, once XY and the wrist are aligned. Slow, because this is
# the segment that has to thread a 90 mm block into a 47.363 mm slot.
DEFAULT_DESCEND_SPEED_M_S = 0.05

# Where the tool waits while it lines up, above the work surface. Well clear of the
# 75 mm sponge on purpose: the whole point of hovering is that the alignment happens
# with air under the fingers, so a lateral correction cannot sweep them through the
# object they are about to pick up.
DEFAULT_HOVER_HEIGHT_M = 0.150

# The wipe itself, matching kitchen_spill_check's --sweep-speed default. That check
# measured 0.05 m/s as *worse* than 0.10 (31% against 55%), so this is not a knob to
# turn down for smoothness.
DEFAULT_WIPE_SPEED_M_S = 0.10


@dataclass(frozen=True)
class Waypoint:
    """One pose to drive to, in WORLD metres, plus what the jaws should be doing.

    World rather than solver frame because that is the frame the task is measured
    in -- ``stroke_for`` returns world x/y/z, the sink opening is world, the counter
    height is world. ``WaypointSource`` does the conversion in one place, which is
    the only place it can be got wrong.
    """

    position: tuple[float, float, float]
    kind: SegmentKind = "transit"
    # None -> hold whatever the jaws are already doing. True -> closed.
    grip_closed: bool | None = None
    label: str = ""
    # Overrides the plan's default tolerance for this one pose. A wipe's endpoints
    # want the default; a grasp wants to be tight before the jaws close.
    arrive_tolerance_m: float | None = None
    # Ticks to HOLD after arriving, before the plan advances. The jaws need this and
    # the tool poses do not: a prismatic pair driven from a toggle takes time to
    # travel, and advancing the instant the wrist arrives would lift a sponge the
    # fingers have not closed on yet -- which is exactly how the B601's `--cable-test`
    # reports a solved grasp that retains nothing.
    dwell_ticks: int = 0
    # **Hold Z at the height the segment started from until X, Y and the wrist are
    # aligned, and only then descend.** Without it the commanded pose is the full 3-D
    # goal from the first tick, so the arm takes the straight line to it -- a diagonal
    # into the target rather than a descent onto it. Measured on the grasp: the tool
    # drifted 9.5 mm sideways through a nominally vertical 60 mm descent, which on a
    # 90 mm block in a 47.363 mm slot is most of the yaw-and-offset budget spent
    # before the fingers are past the sponge's top face.
    hold_z_until_aligned: bool = False
    # How close X, Y and the wrist must be before that Z is released.
    #
    # **This has to sit above the arm's own steady-state wander, or it can never be
    # satisfied.** At 0.002 it was not: measured, the tool holds a commanded pose to
    # about 3 mm laterally -- consistent with the 0.0015..0.0021 rad of drive sag
    # parol6_sim_check reports holding the home pose -- so the gate stayed shut, Z
    # stayed pinned at the segment's start height, and the descent timed out 52.8 mm
    # short having never been allowed to begin. A gate below the platform's noise
    # floor reads exactly like an obstruction.
    #
    # 0.005 is still comfortably inside the straddle: a 30 mm sponge in the measured
    # 47.363 mm slot has 8.68 mm a side.
    align_tolerance_m: float = 0.005
    # **Same rule as the metres above, and it was got wrong the same way.** 0.02 rad
    # is 1.15 degrees, and the measured wrist sits at 0.15..2.97 degrees while merely
    # holding station -- so the gate could not be met, Z stayed pinned, and the
    # descent timed out 94.5 mm short reporting "XY/wrist never aligned" with XY at
    # 0.1 mm. The wrist was the half that was never in tolerance.
    #
    # **And it was then got wrong a THIRD time at 0.06.** That is 3.44 degrees, and
    # the wander is not one number: it is a property of the pose. Measured on the
    # `--auto-clean` grasp, the first time that mode was ever run, the wrist held
    # station at **3.76 degrees** -- 0.32 degrees outside the gate. So the descent
    # gate never opened, Z stayed pinned at the hover height, and the waypoint timed
    # out **78.4 mm short** reporting "XY/wrist never aligned" with XY at 4.2/6.3 mm.
    # The `close` that followed then fired 36.5 mm above the sponge with the wrist
    # 103.83 degrees off, and the run scored 0.0% on both liquid and dirt.
    #
    # The lesson the first two instances did not draw: **do not set this from the
    # wander measured at one pose.** Set it from the physical limit and leave the
    # margin on that side. 0.12 rad is 6.9 degrees -- 3.1 degrees of headroom over
    # the worst wander seen so far, and still 4.6 degrees inside the 11.52 degrees
    # of yaw at which a 30 mm sponge jams in the 47.363 mm slot.
    align_tolerance_rad: float = 0.12
    # Metres per second along the segment. When set, the target is INTERPOLATED from
    # where the segment started rather than jumped to the goal -- which is what makes
    # ``kind == "contact"`` mean anything: a wipe has to hold its press plane along
    # the path, and only the endpoints are constrained otherwise. The tick budget is
    # ``kitchen_spill_check._sweep``'s: travel / speed / physics_dt.
    speed_m_s: float | None = None

    def with_position(self, position) -> "Waypoint":
        from dataclasses import replace

        return replace(self, position=tuple(float(v) for v in position))


@dataclass
class WaypointSource:
    """Drives a list of ``Waypoint`` through ``absolute_pose_source``.

    Installed exactly where ``Parol6VRSource`` is installed, and returning ``None``
    means the same thing to the controller: fall through to the idle branch, re-base
    the target onto the measured pose and latch the arm. Here that happens when the
    plan is finished, which is what leaves the arm still at the end of a run rather
    than holding a stale target.

    The tool orientation is **fixed for the whole plan**. Wiping does not need the
    wrist to turn: the sponge is held in one grasp and pushed, and every pose in
    ``plan_clean`` shares the approach the sponge was picked up with. Keeping it
    constant also keeps the orientation floor constant, so a descent cannot be
    clamped by a rotation the plan did not intend.
    """

    waypoints: Sequence[Waypoint]
    # World -> solver frame. base_link is yawed 180 degrees to face the counter, so
    # a bare subtraction gives a point mirrored about the mount, which the solver
    # answers with a plausible pose in the wrong place. This is the same
    # `mount_rotation.T @ (world - root_position)` the home solve uses.
    mount_rotation: np.ndarray
    root_position: np.ndarray
    # The flange rotation to hold, ALREADY in the solver frame.
    solver_rotation: np.ndarray
    # Returns ``(translation, rotation)`` in the solver frame -- exactly
    # ``Parol6GamepadController.measured_tool_pose``. The rotation half is not
    # decoration: it is the wrist term of the alignment gate, and without it a
    # descent could be released while the tool is still turning into place.
    measured_pose: Callable[[], tuple[np.ndarray, np.ndarray]]
    arrive_tolerance_m: float = DEFAULT_ARRIVE_TOLERANCE_M
    timeout_ticks: int = DEFAULT_WAYPOINT_TIMEOUT_TICKS
    # Seconds per tick, for interpolating a segment at its commanded speed. Passed in
    # rather than read off ``world``: this module must stay importable without a
    # ``SimulationApp``, which is why its Isaac imports are function-local.
    physics_dt: float = 1.0 / 60.0

    index: int = 0
    ticks_on_current: int = 0
    ticks_arrived: int = 0
    grip_closed: bool = False
    finished: bool = False
    # Filled as the plan runs, for the caller's report. A waypoint that timed out is
    # not a crash and must not be silent either.
    timed_out: list[str] = field(default_factory=list)
    last_error_m: float = 0.0
    # Reported per axis, because one distance cannot tell a stalled descent from a
    # lateral miss -- the same reason arctos_probe reports FK, joint and tool error
    # separately rather than summing them.
    last_xy_error_m: float = 0.0
    last_z_error_m: float = 0.0
    last_rot_error_rad: float = 0.0
    last_staged: bool = False

    def __post_init__(self) -> None:
        self.mount_rotation = np.asarray(self.mount_rotation, dtype=np.float64)
        self.root_position = np.asarray(self.root_position, dtype=np.float64)
        self.solver_rotation = np.asarray(self.solver_rotation, dtype=np.float64)
        self.waypoints = list(self.waypoints)
        # Where the current segment began, in solver coordinates. Both the staged
        # descent's held Z and the interpolation's start point come from it, and it is
        # re-based when the stage releases so the descent interpolates from where the
        # arm actually settled rather than from where the segment started.
        self._segment_start: np.ndarray | None = None
        # Whether this segment's staged hold has already been released once.
        self._released: bool = False

    def set_waypoints(self, waypoints: Sequence[Waypoint]) -> None:
        """Replace the plan and start it from the top.

        The re-planning hook: a stroke chosen from *measured* leftovers replaces the
        one derived from where the spill was seeded. ``timed_out`` survives, for the
        reason ``restart`` keeps it.
        """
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

        ``kitchen_spill_check._sweep``'s budget: travel / speed / dt.
        """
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

        # **Stage the descent: X, Y and the wrist first, Z only afterwards.** The
        # held height is where this segment began, so the arm tracks across at the
        # height it arrived at rather than at some separately-configured altitude
        # that could itself be wrong.
        target = goal.copy()
        staged = bool(wp.hold_z_until_aligned) and (
            self.last_xy_error_m > wp.align_tolerance_m
            or self.last_rot_error_rad > wp.align_tolerance_rad
        )
        if staged:
            target[2] = float(self._segment_start[2])
        elif self.last_staged and not self._released:
            # Just released, and **once only**. Re-base so an interpolated descent
            # starts from where the arm actually settled rather than from where the
            # whole segment began.
            #
            # The `_released` latch is not tidiness. Without it a gate hovering at
            # its tolerance flips staged on and off, and every flip reset
            # `ticks_on_current` -- so the timeout could never fire, the segment held
            # Z at its start height forever, and the run burned its whole outer
            # budget reporting a stall it had caused itself. Measured: 3600 ticks,
            # 50.8 mm short, and not one timeout line.
            self._released = True
            self._segment_start = measured.copy()
            self.ticks_on_current = 0
        self.last_staged = staged

        self.ticks_on_current += 1

        # Interpolate along the segment when a speed is set, so the PATH is held and
        # not merely the endpoints. This is what makes `kind == "contact"` mean
        # something: a wipe that reaches the right endpoint by an arbitrary route has
        # not wiped.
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
        # An interpolated segment must also be allowed to finish walking its path --
        # otherwise a wipe whose endpoint happens to fall inside tolerance early
        # short-circuits the very stroke it exists to make.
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
            # Both points and the axis the gap lies on. A single error number cannot
            # tell "the solver refused the pose" from "the floor clamped the descent"
            # from "the target is in the wrong frame", and this project has paid for
            # all three.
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

        Deliberately keeps ``timed_out`` and clears the rest: a stall that happened
        on the first pass is still a fact about the plan, and losing it on every
        cycle would make a repeating run look healthier than a single one.
        """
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

    **The ``absolute_pose_source`` contract makes shared control almost free.**
    Returning ``None`` is already exactly "somebody else is driving": the controller
    falls through to its stick branch and the pad works as it always does. Returning
    a pose takes the arm. So handing over and handing back is one attribute flipping
    between a ``WaypointSource`` and ``None``, with no mode plumbed through the
    control law and no second code path for the operator to fall out of.

    Deliberately NOT armed by a button. A plan is handed in from outside the
    process, which is what lets the poses be chosen after looking at where the
    sponge and the mess have actually ended up -- and a sweep that has begun runs to
    its end rather than dying the moment a finger slips off a shoulder button.
    """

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

    The same shape the VR path's own stub had: the six motion channels stay zero
    because the target comes from the pose source, and only the two channels a pose
    cannot carry are filled. Here the rail channel stays zero as well -- the plan
    moves the carriage by *positioning waypoints along the counter* and letting the
    absolute path's rail carry handle the rest, rather than integrating a trigger.
    """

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

    **These are different numbers and substituting one for the other is this
    project's most repeated bug.** ``stroke_for`` returns ``press_z``, the sponge
    *body* centre, because ``kitchen_spill_check`` drives a kinematic sponge
    directly. An arm commands its tool point, and the sponge hangs below it: the
    pads grip the top ``MEASURED_JAW_PAD_SPAN_M`` and only ``sponge.protrusion``
    sticks out past the fingertips.

    So the arm's wipe height is the protrusion, not half the sponge -- 24.1 mm
    against 37.5 mm here. Command the centre height and the sponge is driven 13 mm
    into the counter.
    """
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

    **The hover is a FIXED height well above the sponge, not "wherever the last
    segment ended".** That is the operator's own procedure, and it is the one that
    works by hand: get above the grasp point with clear air underneath, settle X, Y
    and the wrist there, and only then close the Z. Holding Z at the previous
    segment's end instead -- which is what this did before -- means the alignment
    happens at whatever height the arm happened to be at, which on a lift-and-return
    can be inches from the sponge's top face.

    ``position`` overrides the sponge's authored placement. Pass the MEASURED prim
    pose whenever there is one: once a failed attempt has nudged the sponge, the
    authored position is where it used to be.

    The close is its own waypoint holding the same pose, because the jaws need
    travel time the wrist does not.
    """
    if position is None:
        x, y, _ = sponge.world_position(mount)
    else:
        x, y = float(position[0]), float(position[1])
    grasp_z = float(mount.surface_z) + float(sponge.grasp_tcp_height)
    hover_z = float(mount.surface_z) + float(hover_height_m)
    # **Both gates must sit above the arm's own steady-state wander, or they can
    # never be met.** Measured, the tool holds a commanded pose to about 3 mm
    # laterally -- consistent with the 0.0015..0.0021 rad of drive sag
    # parol6_sim_check reports holding the home pose -- and that is a bias, not
    # zero-mean noise, so "it only has to be touched transiently" is not true of it
    # either. At 0.002 the descent gate stayed shut, Z stayed pinned, and the run
    # burned its whole budget 52.8 mm short of a pose it had never been allowed to
    # approach. A gate below the platform's noise floor reads exactly like an
    # obstruction, which is how it cost five attempts to find.
    #
    # 0.005 is still well inside the straddle: a 30 mm sponge in the measured
    # 47.363 mm slot has 8.68 mm a side, jamming only past 11.52 degrees of yaw.
    approach_tolerance = 0.005
    return [
        Waypoint(
            (x, y, hover_z), "transit", grip_closed=False, label=f"{label} hover",
            arrive_tolerance_m=approach_tolerance, dwell_ticks=dwell_ticks,
        ),
        # Holds hover_z until X, Y and the wrist are inside `align_tolerance_m`, then
        # comes straight down. The fingers are over the slot before any of the
        # descent happens, so the 9.5 mm of lateral drift measured through the old
        # diagonal descent has nowhere to come from.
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

    ``grasp_waypoints`` derives its poses from ``SpongeConfig`` and the sponge's
    placement. This takes them from whoever already knows where the object can
    actually be picked up -- an operator who has done it by hand, or a planner that
    measured it. Everything else is the same shape: hover with the jaws open, hold
    that height until X, Y and the wrist settle, descend on Z alone, close, lift.

    The hover's X and Y are used for the descent too, so the pair only has to agree
    on where; the descent is vertical by construction rather than by hoping the two
    poses line up.
    """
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

    ``stroke`` is ``kitchen_spill.stroke_for``'s ``(x, start_y, end_y, press_z)``.
    The shape is the check's: come in high, descend, push, lift, return high. The
    push is the only ``contact`` segment -- the rest only has to be safe, and the
    lift on the *return* leg is what stops the sponge dragging back what it has
    just pushed.

    ``tcp_z`` overrides the stroke's fourth element, and an arm must pass it: see
    ``tcp_z_for_wipe``. The default is the stroke's own value, which is a *sponge
    centre* and correct only for the kinematic check.

    Both the descent and the push are **interpolated**, and for the same reason from
    opposite ends: the descent has to come straight down onto the counter rather
    than swing in, and the push has to hold its press plane the whole way or it is
    not a wipe. ``kitchen_spill_check`` fails its own run at
    ``worst_drive_error > 0.010`` to enforce exactly that on its kinematic sponge.
    """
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

    **This exists because repeating one stroke measurably does nothing.** Run
    headless on the shipped spill, ``kitchen_spill_check --strokes 4`` reports the
    identical 47.2% liquid / 41.7% dirt after every one of its four strokes: the
    first takes what it can reach and the rest sweep clean worktop. The leftovers
    span 115 mm in x against a 90 mm sponge band, so what is left has escaped past
    *both ends* and only a laterally displaced stroke can reach it.

    Ordered centre-out, so a plan cut short by a timeout has still done the pass
    that matters most.
    """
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

    Deliberately a plain function over plain data. **This is the piece an agent
    replaces** -- it decides which strokes to run and in what order, which is
    exactly the decision a planner with a view of the leftovers should be making
    instead of a fixed fan. ``next_stroke`` is the closed-loop version of it.
    """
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
