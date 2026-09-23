"""Pure math behind the PAROL6 gamepad teleop: frames, leashes, floor.
numpy-only, testable without pinocchio or Isaac Sim; duplicated with `arctos_teleop_math` since axis conventions differ."""

from __future__ import annotations

import math

import numpy as np

from parol6.gripper import JAW_CLOSED_M, JAW_OPEN_M

# Measured on the composed scene (parol6_sim_check.py --clearance-sweep) with the
# SSG-48 fitted: top-down never stalls down to 0.020 m TCP height; level runs out of IK at 0.060 m.
TOPDOWN_FLOOR_M = 0.020
LEVEL_FLOOR_M = 0.060

WORLD_DOWN = np.array([0.0, 0.0, -1.0])

_SMALL_ANGLE = 1e-8


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = (float(v) for v in vector)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def rodrigues_exp(rotvec: np.ndarray) -> np.ndarray:
    """Matrix exponential on so(3): a rotation vector to its rotation matrix.
    Equivalent to ``pinocchio.exp3``, reimplemented in numpy so this stays testable without pinocchio in the process."""
    vector = np.asarray(rotvec, dtype=np.float64)
    if vector.shape != (3,):
        raise ValueError(f"rotvec must have shape (3,), got {vector.shape}")
    theta = float(np.linalg.norm(vector))
    skew = _skew(vector)
    if theta < _SMALL_ANGLE:
        # Series expansion about 0; the closed form divides by theta and is
        # undefined there, not just inaccurate.
        sinc = 1.0 - theta * theta / 6.0
        cosc = 0.5 - theta * theta / 24.0
    else:
        sinc = math.sin(theta) / theta
        cosc = (1.0 - math.cos(theta)) / (theta * theta)
    return np.eye(3) + sinc * skew + cosc * (skew @ skew)


def rodrigues_log(rotation: np.ndarray) -> np.ndarray:
    """Matrix logarithm on SO(3): a rotation matrix to its rotation vector.
    Handles both degeneracies (theta -> 0 and pi) explicitly; called every tick on an operator-controlled pose."""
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
    Has a discontinuity at 45 degrees of pitch no sign fixes; kept for A/B against `polar`, which has no such problem."""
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
    Derived from the tool's POSITION, not orientation, so a wrist flip can't break it; `origin` must be the shoulder."""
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
    A tangent step ratchets the radius outward every swing, measured; rotating about the base instead is exact."""
    position = np.asarray(target_position, dtype=np.float64)
    # The arc is swept about the SHOULDER, not the solver root -- with the rail
    # solved those are metres apart (see polar_heading).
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
    `polar` (the default) sends sideways around the base, forward in/out radially, matching this arm's workspace."""
    linear = np.asarray(linear, dtype=np.float64)
    angular = np.asarray(angular, dtype=np.float64)
    rotation = np.asarray(tool_rotation, dtype=np.float64)
    if frame == "base":
        return linear.copy(), angular.copy()
    if frame == "tool":
        return rotation @ linear, rotation @ angular
    if frame == "polar":
        # The instantaneous DIRECTION only; do NOT integrate with this, since it
        # steps along the tangent and ratchets the radius outward.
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
    Returns ``(leashed, lead)``; costs nothing while the arm keeps up, and prevents runaway once it can't."""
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
    Sized by the same number as the translation leash, in radians not a time-worth of lead, or wrist error dominates."""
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
    Returns ``(clamped, engaged)``; ``engaged`` drives the debug readout's ``floor`` column."""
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
    Bounds the TCP (fingertip plane with the SSG-48 fitted), not the elbow -- a mitigation, not a collision proof."""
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
    Both jaws take the same value; not reusing `arctos_teleop_math.jaw_targets()`, whose travel and sign differ."""
    value = float(closed_position if closed else open_position)
    return value, value


def tcp_offset_vector(flange: object) -> np.ndarray:
    """Tool-local vector from the tool frame to the controlled tool point.
    Returns the zero vector on the bare arm -- the seam a grafted tool's offset fills, via ``flange_frame()`` alone."""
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
