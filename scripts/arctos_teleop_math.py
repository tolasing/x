"""Pure math behind the Arctos gamepad teleop: frames, leashes, floor, jaws.

``numpy`` only -- no ``pinocchio``, no ``pxr``, no Isaac Sim -- so every decision
the control law makes can be unit-tested on a plain interpreter. That is the rule
``gamepad_ik.py``, ``vr_teleop_math.py`` and ``arctos_scene.py`` already keep, and
it matters more here: ``arctos_teleop.py`` constructs a ``SimulationApp`` at module
scope and is therefore unimportable by pytest, exactly like ``rebot_vr_teleop.py``.
Splitting this out is what makes the port testable at all.

**Deliberate duplication.** The command-frame rotation and the anti-windup leash
also exist inside ``rebot_vr_teleop.IsaacLabGamepadController.step()``. They are
not shared, because that module cannot be imported (it parses args and builds a
``SimulationApp`` at import time) and because the B601's bench stack must not be
edited from this branch. Keep the two in sync if the *policy* changes; the axis
convention below is genuinely different and must not be copied across.
"""

from __future__ import annotations

import math

import numpy as np

# The authored per-jaw upper limit, asserted by tests/test_arctos_robot.py. Two
# jaws travelling in opposite directions along one line, so 30 mm of total
# opening -- a hard ceiling on anything this arm can ever pinch.
JAW_TRAVEL_M = 0.015
# 1 mm off each authored limit rather than the limits themselves, for the reason
# vr_teleop_math.gripper_from_trigger() records for the B601: PhysX's default
# self-collision between the two fingers is plausibly active, and a drive
# commanded exactly onto a joint limit fights the limit constraint.
JAW_OPEN_M = 0.014
JAW_CLOSED_M = 0.001

# Measured in the composed scene (CLAUDE.md, "Top-down is not merely available
# here -- it is the only one that works"): a level approach reaches 2 of 5
# work-zone points at bench height and 5 of 5 at 0.200 m, because coming in
# horizontally at working height puts the arm's own links through the surface it
# is bolted to. This is the height a level pose is known to clear.
LEVEL_SAFE_HEIGHT_M = 0.20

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
        # divides by theta and theta^2, so it is not merely inaccurate here --
        # it is undefined.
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
    itself in the horizontal plane, because on that arm the reach axis is tool -X
    and the pitch axis is tool Y. Those column indices mean nothing here:
    ``arctos_probe.gripper_frame()`` measured the fingers extending along tool -Y
    and the jaws spreading along tool -Z, so this uses the arm's own **measured**
    axes -- ``approach`` (the way the hand reaches) and ``normal`` (which
    completes the triad) -- instead.

    Same structure, and the same reason: ``topdown_rotation`` sends ``approach``
    fully vertical, leaving ``normal`` horizontal, while ``level_rotation`` does
    the reverse. They are orthogonal, so at most one can be vertical and the
    heading is always defined -- the fallback below is unreachable for any real
    orthonormal frame and exists only so a degenerate matrix cannot divide by 0.

    **The sign is load-bearing and was verified, not assumed.** At yaw 0 the
    top-down pose gives ``R @ normal == (0, -1, 0)`` while the level pose gives
    ``R @ approach == (0, +1, 0)``; at yaw +90 degrees, ``(+1, 0, 0)`` against
    ``(-1, 0, 0)``. Exactly opposite. Without the negation below, the operator's
    "forward" flips 180 degrees the instant they pitch the wrist from top-down to
    level -- the same class of silent mapping break as the B601's measured
    1.000 -> 0.866 -> 0.500 -> 0.000 heading collapse.
    """
    rotation = np.asarray(tool_rotation, dtype=np.float64)
    reach = rotation @ np.asarray(approach_local, dtype=np.float64)
    complement = -(rotation @ np.asarray(normal_local, dtype=np.float64))
    reach_horizontal = float(np.hypot(reach[0], reach[1]))
    complement_horizontal = float(np.hypot(complement[0], complement[1]))
    if reach_horizontal >= complement_horizontal and reach_horizontal > 1e-6:
        return np.array([reach[0], reach[1]], dtype=np.float64) / reach_horizontal
    if complement_horizontal > 1e-6:
        return (
            np.array([complement[0], complement[1]], dtype=np.float64)
            / complement_horizontal
        )
    return None


def apply_command_frame(
    linear: np.ndarray,
    angular: np.ndarray,
    tool_rotation: np.ndarray,
    frame: str,
    *,
    approach_local: np.ndarray,
    normal_local: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Re-express a stick command in the requested frame.

    ``base`` pins the axes to the solver's fixed root frame: forward is always
    root +X however the tool is turned. Correct, but it stops matching what the
    operator sees the moment the arm is rotated away from its start pose.

    ``tool-yaw`` (the default) re-expresses the *translation* in the tool's own
    heading projected onto the horizontal plane, so forward stays forward as the
    arm swings, while up stays up and rotations stay about the root axes -- a
    wrist that redefines its own rotation axes as it turns is far harder to aim.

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
    if frame != "tool-yaw":
        raise ValueError(f"unknown command frame {frame!r}")
    heading = tool_yaw_heading(rotation, approach_local, normal_local)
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

    Returns ``(leashed, lead)``. A stick is a *velocity* input driving an
    *absolute* target, so without this the two diverge the moment the arm cannot
    follow -- unreachable pose, joint limit, singularity -- and every further
    nudge makes it worse, because the operator cannot see how far ahead the
    target has drifted. Costs nothing while the arm keeps up.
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

    ``limit`` is deliberately the *same number* the position leash uses, in
    radians rather than metres, not the same time-worth of lead. The pose error
    stacks position (m) and axis-angle (rad) into one vector, so the two compete
    directly inside the solve; sizing this by time instead gave 0.50 rad against
    0.12 m on the B601 -- 4.2x the numeric magnitude -- and any wrist error then
    dominated, with the arm giving up position to chase orientation.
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


def clamp_above_floor(
    translation: np.ndarray, floor_z: float
) -> tuple[np.ndarray, bool]:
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
    topdown_floor: float,
    level_floor: float = LEVEL_SAFE_HEIGHT_M,
) -> float:
    """How low the tool frame may be commanded, given how it is pointing.

    A single constant floor cannot be right for both approaches. The measured
    gripper-body clearances are 0.080 m top-down and 0.070 m level, but the level
    number is not the binding constraint: at bench height a level pose puts the
    arm's own *elbow* through the table, which is what actually failed 3 of 5
    work-zone points. Level is only known to clear at 0.200 m.

    So the floor rises as the approach axis leaves vertical, interpolating between
    the measured top-down clearance and the measured safe level height. It bounds
    the **tool frame**, not the fingers and not the elbow -- a mitigation backed
    by measurement, not a proof of no collision.
    """
    rotation = np.asarray(tool_rotation, dtype=np.float64)
    reach = rotation @ np.asarray(approach_local, dtype=np.float64)
    alignment = float(np.clip(float(np.dot(reach, WORLD_DOWN)), 0.0, 1.0))
    return float(level_floor) + (float(topdown_floor) - float(level_floor)) * alignment


def tcp_offset_vector(gripper: object) -> np.ndarray:
    """Tool-local vector from the tool frame to the finger midpoint.

    ``gripper`` is an ``arctos_probe.GripperFrame``, taken duck-typed so this
    module keeps its numpy-only import list. The B601 recorded what skipping this
    costs: its fingers sit 0.042 m out along tool-local -X, and aiming the tool
    frame at a connector put the jaws 42 mm past it, closing on air -- "two points
    on one rigid body, silently substituted for each other". This arm's offset is
    0.0407 m along ``approach``, measured rather than assumed.
    """
    return np.asarray(gripper.approach, dtype=np.float64) * float(gripper.offset)


def tool_from_tcp(
    rotation: np.ndarray, tcp_translation: np.ndarray, offset_vector: np.ndarray
) -> np.ndarray:
    """Where the tool frame must sit to put the finger midpoint at ``tcp``."""
    rotation = np.asarray(rotation, dtype=np.float64)
    return np.asarray(tcp_translation, dtype=np.float64) - rotation @ np.asarray(
        offset_vector, dtype=np.float64
    )


def tcp_from_tool(
    rotation: np.ndarray, tool_translation: np.ndarray, offset_vector: np.ndarray
) -> np.ndarray:
    """Where the finger midpoint is, given the tool frame. Inverse of the above."""
    rotation = np.asarray(rotation, dtype=np.float64)
    return np.asarray(tool_translation, dtype=np.float64) + rotation @ np.asarray(
        offset_vector, dtype=np.float64
    )


def jaw_targets(
    closed: bool,
    *,
    open_position: float = JAW_OPEN_M,
    closed_position: float = JAW_CLOSED_M,
) -> tuple[float, float]:
    """Positions for ``jaw1``/``jaw2`` as a symmetric grip.

    The two jaws travel in opposite directions along one line, so commanding both
    to the same value opens or closes them symmetrically.

    ``vr_teleop_math.gripper_from_trigger()`` is deliberately NOT reused here. Its
    ``open_position`` of 0.07 m is a B601 finger position on a joint whose upper
    limit is 0.0715 m -- 4.7x this jaw's entire 0.015 m travel. PhysX would clamp
    it silently, and the symptom would read as "the gripper never opens".
    """
    value = float(closed_position if closed else open_position)
    return value, value
