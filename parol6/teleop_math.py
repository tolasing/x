"""Pure math behind the PAROL6 gamepad teleop: frames, leashes, floor.

``numpy`` only -- no ``pinocchio``, no ``pxr``, no Isaac Sim -- so every decision
the control law makes can be unit-tested on a plain interpreter. That is the rule
``parol6/gamepad_ik.py``, ``vr_teleop_math.py``, ``arctos_teleop_math.py`` and
``parol6/scene.py`` already keep, and it matters for the same reason:
``parol6_teleop.py`` constructs a ``SimulationApp`` at module scope and is
therefore unimportable by pytest.

**Deliberate duplication.** The command-frame rotation and the anti-windup leash
also exist in ``rebot_vr_teleop.IsaacLabGamepadController.step()`` and in
``arctos_teleop_math``. They are not shared: the B601's module cannot be imported
(it parses args and builds a ``SimulationApp`` at import time), and each arm's axis
convention is genuinely different and must not be copied across. Keep them in sync
if the *policy* changes, never the axes.

## What is different from the Arctos, measured rather than assumed

**There are no jaws.** Upstream's PAROL6 description ends at the ``L6`` flange, so
``arctos_teleop_math``'s ``JAW_TRAVEL_M``, ``JAW_OPEN_M``, ``JAW_CLOSED_M`` and
``jaw_targets()`` have no analogue and are deliberately absent rather than
stubbed. ``tcp_offset_vector()`` survives, returning the zero vector, because it
is the seam a grafted SSG-48 would fill -- and because the B601's lesson that "the
jaws are not at the tool frame" is one this branch wants to keep a place for.

**The heading sign was re-derived, and came out the same.** The Arctos negates its
``normal`` branch because its two candidates point in opposite directions. That is
a property of a particular arm's measured axes, not a rule, so it was measured here
too. On this flange (``approach`` = local -Z, ``spread`` = +X, ``normal`` = -Y):

    roll    top-down  -(R @ normal)     level  R @ approach     dot
      0     (+0.000, +1.000)                  (+0.000, +1.000)  +1
    +90     (-1.000, +0.000)                  (-1.000, +0.000)  +1

Without the negation the raw branches sit at dot **-1.000** at every roll -- exactly
opposite -- and the operator's "forward" would flip 180 degrees the instant they
pitched the wrist between the two grasps. Same conclusion as the Arctos, reached
independently; ``tests/test_parol6_teleop_math.py`` sweeps the handover and asserts
continuity so neither can be undone by accident.

A consequence, and the reason ``--home-yaw`` has the value it does: with the sign
fixed, the top-down heading at roll *y* is ``(-sin y, cos y)``, so stick-forward is
world +X at roll **-90 degrees**.
"""

from __future__ import annotations

import math

import numpy as np

from parol6.gripper import JAW_CLOSED_M, JAW_OPEN_M

# Measured on the **composed scene** by parol6_sim_check.py --clearance-sweep:
# command the tool to a ladder of heights over the work surface at a work-zone
# point and read where it stops tracking.
#
# **These are TCP floors. The previous pair were flange floors and are not
# comparable**, because the SSG-48 hangs its fingertip plane 0.1811 m below the
# flange. Re-measured with the gripper fitted, on the rail in front of the counter:
#
#   commanded   top-down measured        level measured
#   0.200..0.060   tracks, -0.5 mm       tracks, -0.4 mm
#   0.050          tracks, -0.5 mm       stalls at 0.0531 (+3.1 mm)
#   0.030          tracks, -0.5 mm       stalls at 0.0571 (+27.1 mm)
#   0.020          tracks, -0.5 mm       no IK solution
#
# Re-measured after the rail dropped to counter height (it was 53 mm above). That
# moved the level floor 0.100 -> 0.060: holding the wrist horizontal while reaching
# down needs less folding when the base is not above the surface. Top-down did not
# move -- it never stalls at any height tried, because the fingertips hang below
# the flange and reach the surface while the flange stays high.
#
# **Top-down reaches lower than level here, which is the reverse of the previous
# (flange) table and back to the Arctos's ordering** -- for a different reason than
# either. Top-down never stalls at all down to 0.020 m: the fingertips hang below
# the flange, so the flange stays high while the TCP comes right down to the
# surface. Level runs out of *IK*, not of clearance, because holding the wrist
# horizontal while reaching down needs the arm to fold further than joint2/joint3
# allow at this radius.
#
# The old flange pair (0.080 / 0.040) is actively dangerous now: a flange held at
# surface + 0.080 puts the fingertips at surface - 0.101, i.e. 101 mm THROUGH the
# counter. The scripted test caught it as "the tool floor never engaged", which is
# the same defect seen from the other end -- the floor sat so far below the arm
# that 0.150 m of commanded descent could not reach it.
TOPDOWN_FLOOR_M = 0.020
LEVEL_FLOOR_M = 0.060

WORLD_DOWN = np.array([0.0, 0.0, -1.0])

_SMALL_ANGLE = 1e-8


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = (float(v) for v in vector)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def rodrigues_exp(rotvec: np.ndarray) -> np.ndarray:
    """Matrix exponential on so(3): a rotation vector to its rotation matrix.

    Equivalent to ``pinocchio.exp3``. Written in numpy rather than reaching into
    ``PinocchioArmIK._pin`` (which is what ``rebot_vr_teleop.py`` does) so the
    leash below stays testable with no pinocchio in the process, and so nothing
    here depends on another class's private attribute.
    """
    vector = np.asarray(rotvec, dtype=np.float64)
    if vector.shape != (3,):
        raise ValueError(f"rotvec must have shape (3,), got {vector.shape}")
    theta = float(np.linalg.norm(vector))
    skew = _skew(vector)
    if theta < _SMALL_ANGLE:
        # Series expansion of sin(t)/t and (1-cos t)/t^2 about 0. The closed form
        # divides by theta and theta^2, so it is not merely inaccurate here -- it
        # is undefined.
        sinc = 1.0 - theta * theta / 6.0
        cosc = 0.5 - theta * theta / 24.0
    else:
        sinc = math.sin(theta) / theta
        cosc = (1.0 - math.cos(theta)) / (theta * theta)
    return np.eye(3) + sinc * skew + cosc * (skew @ skew)


def rodrigues_log(rotation: np.ndarray) -> np.ndarray:
    """Matrix logarithm on SO(3): a rotation matrix to its rotation vector.

    Equivalent to ``pinocchio.log3``. Two degeneracies, both handled explicitly
    because the leash calls this every tick on a pose the operator controls:

    * ``theta -> 0``: the antisymmetric part is the answer, scaled by 1/2.
    * ``theta -> pi``: ``sin(theta) -> 0`` and the antisymmetric part *vanishes*,
      so the usual formula divides by zero. At pi, ``(R + I)/2 == a a^T``, which
      still carries the axis. The sign of a half-turn is genuinely ambiguous
      (+pi*a and -pi*a are the same rotation); either is fine for a leash, which
      only ever rescales the magnitude.
    """
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError(f"rotation must have shape (3, 3), got {matrix.shape}")
    antisymmetric = np.array(
        [
            matrix[2, 1] - matrix[1, 2],
            matrix[0, 2] - matrix[2, 0],
            matrix[1, 0] - matrix[0, 1],
        ],
        dtype=np.float64,
    )
    cos_theta = float(np.clip((np.trace(matrix) - 1.0) * 0.5, -1.0, 1.0))
    theta = math.acos(cos_theta)
    if theta < _SMALL_ANGLE:
        return antisymmetric * 0.5
    sin_theta = math.sin(theta)
    if sin_theta > 1e-7:
        return antisymmetric * (theta / (2.0 * sin_theta))
    symmetric = (matrix + np.eye(3)) * 0.5
    axis = np.sqrt(np.clip(np.diag(symmetric), 0.0, 1.0))
    dominant = int(np.argmax(axis))
    if axis[dominant] < 1e-12:
        return np.zeros(3, dtype=np.float64)
    for index in range(3):
        if index != dominant:
            axis[index] = math.copysign(axis[index], symmetric[dominant, index])
    return axis / float(np.linalg.norm(axis)) * theta


def tool_yaw_heading(
    tool_rotation: np.ndarray,
    approach_local: np.ndarray,
    normal_local: np.ndarray,
) -> np.ndarray | None:
    """Horizontal ``(cos, sin)`` heading the ``tool-yaw`` sticks translate along.

    The B601's rule picks whichever of the tool's raw X/Y *columns* keeps more of
    itself horizontal, because on that arm the reach axis is tool -X and the pitch
    axis is tool Y. Those column indices mean nothing here: this flange's approach
    axis is local **-Z** and its normal **-Y** (``parol6_probe.flange_frame()``),
    so the arm's own measured axes are used instead.

    ``topdown_rotation`` sends ``approach`` fully vertical, leaving ``normal``
    horizontal; ``level_rotation`` does the reverse. They are orthogonal, so at most
    one can be vertical and the heading is always defined -- the ``None`` below is
    unreachable for any real orthonormal frame and exists only so a degenerate
    matrix cannot divide by zero.

    **This function has a discontinuity and cannot be repaired by a sign change.**
    Found by driving it: pitching the wrist with the D-pad flips the heading through
    180 degrees at 45 degrees of pitch, so the operator's forward becomes backward
    mid-motion.

        pitch   reach_h  compl_h   branch   heading
          40d     0.643    0.766   normal   (+1.000, +0.000)
          45d     0.707    0.707   normal   (+1.000, +0.000)
          50d     0.766    0.643    reach   (-1.000, +0.000)  <- flip

    The reason it cannot be fixed here: ``approach`` and ``normal`` are **orthogonal
    in 3D**, so their horizontal projections are generally not parallel, and in a
    pitch sweep they are anti-parallel. No fixed negation makes a branch switch
    between them continuous. The negation below does make the two canonical grasp
    poses agree, which is what the original test checked -- and that test passed
    while the arm was unusable, because it compared two *different* rotations rather
    than sweeping one continuous path.

    Kept for A/B against the ``polar`` frame, which has no such problem because it
    takes its heading from the tool's position rather than its orientation. Do not
    make this the default again without a sweep test.
    """
    rotation = np.asarray(tool_rotation, dtype=np.float64)
    reach = rotation @ np.asarray(approach_local, dtype=np.float64)
    complement = -(rotation @ np.asarray(normal_local, dtype=np.float64))
    reach_horizontal = float(np.hypot(reach[0], reach[1]))
    complement_horizontal = float(np.hypot(complement[0], complement[1]))
    if reach_horizontal >= complement_horizontal and reach_horizontal > 1e-6:
        return np.array([reach[0], reach[1]], dtype=np.float64) / reach_horizontal
    if complement_horizontal > 1e-6:
        return np.array([complement[0], complement[1]], dtype=np.float64) / complement_horizontal
    return None


def polar_heading(
    tool_position_local: np.ndarray, origin: np.ndarray | None = None
) -> np.ndarray | None:
    """Horizontal ``(cos, sin)`` of the tool's own azimuth about the base.

    ``origin`` is where the **shoulder** sits in the solver's frame, and it defaults
    to that frame's own origin. It is not decoration: once the rail became a solved
    DOF the solver's model is rooted at the *fixed* ``rail_base`` at rail centre,
    while ``base_link`` rides the carriage below it. Measuring the azimuth about the
    root would then measure it about a point up to 1.37 m away along the rail --
    "radially out" would come to mean "along the counter", and the annulus this
    whole frame is built on would be off-centre. Nothing would raise.

    The heading the ``polar`` frame translates along, and **it is derived from the
    tool's POSITION, not its orientation**. That is the entire point, and it is what
    makes the frame immune to the failure that ``tool_yaw_heading`` has: a wrist
    rotation cannot move the tool's azimuth about the base, so no amount of pitching
    or rolling can change what the sticks mean.

    Returns ``None`` on the base axis itself, where the azimuth is undefined. The
    work zone's 0.10 m keep-out radius means the tool should never be there, but the
    caller falls back to the base frame rather than dividing by zero.
    """
    position = np.asarray(tool_position_local, dtype=np.float64)
    if origin is not None:
        position = position - np.asarray(origin, dtype=np.float64)
    radius = float(np.hypot(position[0], position[1]))
    if radius < 1e-6:
        return None
    return np.array([position[0], position[1]], dtype=np.float64) / radius


def advance_polar_target(
    target_position: np.ndarray,
    linear: np.ndarray,
    dt: float,
    origin: np.ndarray | None = None,
) -> np.ndarray:
    """Integrate a polar stick command EXACTLY, in polar coordinates.

    ``linear`` is the raw stick vector read as ``(radial, tangential, vertical)``
    rates, before any frame conversion. Returns the new target position in the
    solver's root frame.

    **This exists because adding a tangent vector ratchets.** The obvious
    implementation -- convert the polar command to a world direction with
    ``apply_command_frame`` and add ``direction * dt`` to the position -- steps along
    the *tangent* of the circle, and a tangent step always lands outside it. The
    error does not cancel when the operator swings back, because the tangent points
    outward in both directions, so it accumulates monotonically:

        swing cycle    1     2     3  ...   12
        radius drift  +1.3  +2.6  +4.0  ... +15.4 mm

    Measured with a net-zero commanded arc, so every millimetre of that is error.
    On an arm whose working annulus is 0.21 m deep it walks the tool out of the
    reachable set during ordinary driving, which is exactly what "it runs fine at
    first and then misbehaves" looks like from the sticks. The ``base`` frame drifts
    0.00 mm over the same schedule.

    Rotating the target about the base by the arc angle instead is exact: the radius
    then changes only when the radial channel asks it to.
    """
    position = np.asarray(target_position, dtype=np.float64)
    # The arc is swept about the SHOULDER. With the rail solved, the solver's root
    # is the fixed rail centre and the shoulder rides the carriage, so rotating
    # about the root would swing the target around a point metres away -- see
    # polar_heading. Defaults to the root origin, which is where the shoulder is on
    # a rail-less build.
    base = (
        np.zeros(3, dtype=np.float64)
        if origin is None
        else np.asarray(origin, dtype=np.float64)
    )
    position = position - base
    radius = float(np.hypot(position[0], position[1]))
    if radius < 1e-6:
        # On the base axis the azimuth is undefined and there is no arc to travel;
        # fall back to a plain Cartesian step rather than dividing by zero.
        return base + position + np.asarray(linear, dtype=np.float64) * float(dt)
    azimuth = math.atan2(position[1], position[0])
    radial_rate, tangential_rate, vertical_rate = (float(v) for v in linear[:3])

    new_radius = radius + radial_rate * float(dt)
    # Arc length -> angle. Taken at the CURRENT radius, which is what makes the
    # tangential stick a constant linear speed rather than a constant angular one.
    new_azimuth = azimuth + (tangential_rate * float(dt)) / radius
    return base + np.array(
        [
            new_radius * math.cos(new_azimuth),
            new_radius * math.sin(new_azimuth),
            position[2] + vertical_rate * float(dt),
        ],
        dtype=np.float64,
    )


def apply_command_frame(
    linear: np.ndarray,
    angular: np.ndarray,
    tool_rotation: np.ndarray,
    frame: str,
    *,
    approach_local: np.ndarray,
    normal_local: np.ndarray,
    tool_position_local: np.ndarray | None = None,
    polar_origin_local: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Re-express a stick command in the requested frame.

    ``polar`` (the default) is built for **this arm's shape**. Its workspace is an
    annulus 0.21 m deep spanning +-80 degrees, so a Cartesian sideways push drives
    the tool outward and runs out of reach almost at once -- measured live: 0.25 m
    of sideways stick took the radius from 0.227 m to 0.348 m against a 0.3565 m
    limit and left the work zone. Polar instead sends the sideways stick **around**
    the base at constant radius and the forward stick **in and out** radially, which
    is the shape of the space the arm actually has. Rotations stay about the root
    axes and Z stays world Z.

    ``base`` pins the axes to the solver's fixed root frame: forward is always root
    +X however the tool is turned. Predictable, and the right choice if you want the
    stick axes to mean world axes and nothing else.

    ``tool-yaw`` re-expresses the translation in the tool's own heading. **It has a
    known discontinuity** -- see ``tool_yaw_heading`` -- and is kept for A/B only.

    ``tool`` is the full end-effector body frame, rotations included, which also
    tilts "forward" into the bench when the tool is pitched down.
    """
    linear = np.asarray(linear, dtype=np.float64)
    angular = np.asarray(angular, dtype=np.float64)
    rotation = np.asarray(tool_rotation, dtype=np.float64)
    if frame == "base":
        return linear.copy(), angular.copy()
    if frame == "tool":
        return rotation @ linear, rotation @ angular
    if frame == "polar":
        # The instantaneous DIRECTION of a polar command, which is what the axis
        # check and the frame tests want. **Do not integrate with this** -- adding
        # direction * dt steps along the tangent and ratchets the radius outward.
        # ``advance_polar_target`` is the exact flow and is what the controller uses.
        if tool_position_local is None:
            raise ValueError("the polar frame needs tool_position_local")
        heading = polar_heading(tool_position_local, polar_origin_local)
    elif frame == "tool-yaw":
        heading = tool_yaw_heading(rotation, approach_local, normal_local)
    else:
        raise ValueError(f"unknown command frame {frame!r}")
    if heading is None:
        return linear.copy(), angular.copy()
    cos_yaw, sin_yaw = float(heading[0]), float(heading[1])
    rotated = np.array(
        [
            cos_yaw * linear[0] - sin_yaw * linear[1],
            sin_yaw * linear[0] + cos_yaw * linear[1],
            linear[2],
        ],
        dtype=np.float64,
    )
    return rotated, angular.copy()


def leash_translation(
    target_translation: np.ndarray,
    measured_translation: np.ndarray,
    limit: float,
) -> tuple[np.ndarray, float]:
    """Cap how far the commanded position may run ahead of the measured tool.

    Returns ``(leashed, lead)``. A stick is a *velocity* input driving an *absolute*
    target, so without this the two diverge the moment the arm cannot follow --
    unreachable pose, joint limit, singularity -- and every further nudge makes it
    worse, because the operator cannot see how far ahead the target has drifted.
    Costs nothing while the arm keeps up.
    """
    if limit <= 0.0:
        raise ValueError(f"limit must be positive, got {limit}")
    target = np.asarray(target_translation, dtype=np.float64)
    measured = np.asarray(measured_translation, dtype=np.float64)
    lead = target - measured
    distance = float(np.linalg.norm(lead))
    if distance <= float(limit):
        return target.copy(), distance
    return measured + lead * (float(limit) / distance), float(limit)


def leash_rotation(
    target_rotation: np.ndarray,
    measured_rotation: np.ndarray,
    limit: float,
) -> tuple[np.ndarray, float]:
    """The same cap, on orientation. Returns ``(leashed, lead_in_radians)``.

    ``limit`` is deliberately the *same number* the position leash uses, in radians
    rather than metres, not the same time-worth of lead. The pose error stacks
    position (m) and axis-angle (rad) into one vector, so the two compete directly
    inside the solve; sizing this by time instead gave 0.50 rad against 0.12 m on
    the B601 -- 4.2x the numeric magnitude -- and any wrist error then dominated,
    with the arm giving up position to chase orientation.
    """
    if limit <= 0.0:
        raise ValueError(f"limit must be positive, got {limit}")
    target = np.asarray(target_rotation, dtype=np.float64)
    measured = np.asarray(measured_rotation, dtype=np.float64)
    lead_vector = rodrigues_log(target @ measured.T)
    distance = float(np.linalg.norm(lead_vector))
    if distance <= float(limit):
        return target.copy(), distance
    scaled = lead_vector * (float(limit) / distance)
    return rodrigues_exp(scaled) @ measured, float(limit)


def clamp_above_floor(translation: np.ndarray, floor_z: float) -> tuple[np.ndarray, bool]:
    """Stop the commanded tool height dropping below ``floor_z``.

    Returns ``(clamped, engaged)``. ``engaged`` drives the ``floor`` column of the
    debug readout, so a stalled-feeling arm has a stated cause instead of looking
    like a bug.
    """
    clamped = np.array(translation, dtype=np.float64)
    if clamped[2] < float(floor_z):
        clamped[2] = float(floor_z)
        return clamped, True
    return clamped, False


def orientation_floor(
    tool_rotation: np.ndarray,
    approach_local: np.ndarray,
    *,
    topdown_floor: float = TOPDOWN_FLOOR_M,
    level_floor: float = LEVEL_FLOOR_M,
) -> float:
    """How low the tool frame may be commanded, given how it is pointing.

    A single constant floor cannot be right for both approaches. Top-down is the
    lower floor here (0.020 m against level's 0.060) -- see the measured ladder
    against ``TOPDOWN_FLOOR_M``, and note this is the reverse of the flange-era
    numbers this file used to carry.

    **It bounds the TCP, which with the SSG-48 fitted is the fingertip plane** --
    the lowest point of the tool and the thing that would actually hit the surface.
    That is a real change from the bare-flange version, where the tool frame and
    the tool point coincided and a flange floor was the only floor available. It
    still does not bound the elbow, so it remains a measurement-backed mitigation
    and not a proof of no collision.
    """
    rotation = np.asarray(tool_rotation, dtype=np.float64)
    reach = rotation @ np.asarray(approach_local, dtype=np.float64)
    alignment = float(np.clip(float(np.dot(reach, WORLD_DOWN)), 0.0, 1.0))
    return float(level_floor) + (float(topdown_floor) - float(level_floor)) * alignment


def jaw_targets(
    closed: bool,
    *,
    open_position: float = JAW_OPEN_M,
    closed_position: float = JAW_CLOSED_M,
) -> tuple[float, float]:
    """Positions for the SSG-48's two jaw joints as a symmetric grip.

    Both jaws are commanded to the **same** value: ``parol6_gripper.JAW_SIGNS`` puts
    them on opposite axes, so one number moves them symmetrically toward or away
    from the centreline. Verified in PhysX -- ``parol6_sim_check`` measures the jaw
    link origins separating by twice the travel when closed.

    **``arctos_teleop_math.jaw_targets()`` is deliberately not reused, and this is
    not only the module-independence rule.** Its defaults are numerically wrong here
    *and* inverted:

    * that arm's jaw travels 0.001..0.014 m, 58% of this one's 0.024 m;
    * and its convention is the opposite way round -- there ``open`` is the *larger*
      value, while the SSG-48's meshes are authored fully open at **0.0** and close
      by moving *out* to 0.024.

    So porting those constants would command the jaws to open when the operator
    pressed close, and clamp silently at the ends of a travel 40% too short. That is
    the same trap one layer down that the Arctos recorded against
    ``vr_teleop_math.gripper_from_trigger()``, whose 0.07 m B601 finger position was
    4.7x its own jaw's entire range -- third arm, third jaw scale, and the reason
    each one states its endpoints rather than inheriting them.
    """
    value = float(closed_position if closed else open_position)
    return value, value


def tcp_offset_vector(flange: object) -> np.ndarray:
    """Tool-local vector from the tool frame to the controlled tool point.

    ``flange`` is a ``parol6_probe.FlangeFrame``, taken duck-typed so this module
    keeps its numpy-only import list.

    **This returns the zero vector on the bare arm, and that is the point of
    keeping it.** The B601 recorded what skipping the offset costs: its fingers sit
    0.042 m out along tool-local -X, and aiming the tool frame at a connector put
    the jaws 42 mm past it, closing on air -- "two points on one rigid body,
    silently substituted for each other". There is no tool here yet, so the two
    points coincide; the function exists so that fitting one is a change to
    ``flange_frame()`` alone rather than a change to the control law.
    """
    return np.asarray(flange.approach, dtype=np.float64) * float(flange.offset)


def tool_from_tcp(
    rotation: np.ndarray, tcp_translation: np.ndarray, offset_vector: np.ndarray
) -> np.ndarray:
    """Where the tool frame must sit to put the tool point at ``tcp``."""
    rotation = np.asarray(rotation, dtype=np.float64)
    return np.asarray(tcp_translation, dtype=np.float64) - rotation @ np.asarray(
        offset_vector, dtype=np.float64
    )


def tcp_from_tool(
    rotation: np.ndarray, tool_translation: np.ndarray, offset_vector: np.ndarray
) -> np.ndarray:
    """Where the tool point is, given the tool frame. Inverse of the above."""
    rotation = np.asarray(rotation, dtype=np.float64)
    return np.asarray(tool_translation, dtype=np.float64) + rotation @ np.asarray(
        offset_vector, dtype=np.float64
    )
