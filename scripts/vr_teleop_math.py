"""Pure pose and input mapping helpers for B601 OpenXR teleoperation.

The Isaac Sim entrypoint owns OpenXR/Kit callbacks and the physics controller.
These helpers deliberately contain no Isaac Sim imports so calibration and
camera-independent frame behavior can be tested on a normal Python runtime.
Quaternions use the wxyz convention used by the B601 IK code.
"""

from __future__ import annotations

from dataclasses import dataclass
import shlex

import numpy as np

from gamepad_ik import quat_from_rotvec, quat_mul, quat_normalize, quat_to_rotvec


def parse_export_env(contents: str) -> dict[str, str]:
    """Parse the ``export KEY=value`` format written by Isaac Teleop CloudXR."""
    result: dict[str, str] = {}
    for raw_line in str(contents).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        parsed = shlex.split(value, comments=False, posix=True)
        result[key] = parsed[0] if parsed else ""
    return result


def quaternion_to_rotation(quaternion: np.ndarray) -> np.ndarray:
    """Convert a wxyz quaternion to a 3x3 rotation matrix."""
    w, x, y, z = quat_normalize(quaternion)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quaternion_inverse(quaternion: np.ndarray) -> np.ndarray:
    """Return the inverse of a normalized wxyz quaternion."""
    w, x, y, z = quat_normalize(quaternion)
    return np.array([w, -x, -y, -z], dtype=np.float64)


def xyzw_to_wxyz(quaternion: tuple[float, float, float, float] | np.ndarray) -> np.ndarray:
    """Convert an OpenXR/IsaacTeleop xyzw quaternion to wxyz."""
    values = np.asarray(quaternion, dtype=np.float64)
    if values.shape != (4,):
        raise ValueError(f"Expected quaternion shape (4,), got {values.shape}")
    return quat_normalize(np.array([values[3], values[0], values[1], values[2]], dtype=np.float64))


@dataclass(frozen=True)
class VRCalibration:
    """Initial controller and EEF poses used as a stable teleop reference."""

    controller_position: np.ndarray
    controller_orientation: np.ndarray
    eef_position: np.ndarray
    eef_orientation: np.ndarray
    base_rotation: np.ndarray


def make_calibration(
    controller_position: np.ndarray,
    controller_orientation: np.ndarray,
    eef_position: np.ndarray,
    eef_orientation: np.ndarray,
    base_rotation: np.ndarray,
) -> VRCalibration:
    """Validate and copy a controller-to-EEF calibration snapshot."""
    controller_position = np.asarray(controller_position, dtype=np.float64)
    eef_position = np.asarray(eef_position, dtype=np.float64)
    base_rotation = np.asarray(base_rotation, dtype=np.float64)
    if controller_position.shape != (3,) or eef_position.shape != (3,):
        raise ValueError("Controller and EEF positions must have shape (3,)")
    if base_rotation.shape != (3, 3) or not np.isfinite(base_rotation).all():
        raise ValueError("Base rotation must be a finite 3x3 matrix")
    if not np.isfinite(controller_position).all() or not np.isfinite(eef_position).all():
        raise ValueError("Controller and EEF positions must be finite")
    return VRCalibration(
        controller_position=controller_position.copy(),
        controller_orientation=quat_normalize(controller_orientation).copy(),
        eef_position=eef_position.copy(),
        eef_orientation=quat_normalize(eef_orientation).copy(),
        base_rotation=base_rotation.copy(),
    )


def target_from_controller(
    calibration: VRCalibration,
    controller_position: np.ndarray,
    controller_orientation: np.ndarray,
    *,
    position_scale: float = 1.0,
    rotation_scale: float = 1.0,
    workspace_radius: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """Map a calibrated controller pose to a camera-independent EEF target.

    Position deltas are expressed in the fixed B601 base frame before being
    returned to world coordinates. Orientation is composed in the calibrated
    EEF-local frame, so roll/pitch do not become shoulder/world rotations after
    another axis has already been moved.
    """
    if position_scale <= 0.0 or rotation_scale <= 0.0 or workspace_radius <= 0.0:
        raise ValueError("position_scale, rotation_scale, and workspace_radius must be positive")
    controller_position = np.asarray(controller_position, dtype=np.float64)
    if controller_position.shape != (3,) or not np.isfinite(controller_position).all():
        raise ValueError("Controller position must be a finite vector with shape (3,)")
    controller_orientation = quat_normalize(controller_orientation)

    # Convert through the fixed base frame explicitly. This makes the chosen
    # frame a documented invariant rather than an accidental viewport/world
    # convention, even when the robot is authored with a rotated base.
    delta_world = controller_position - calibration.controller_position
    delta_base = calibration.base_rotation.T @ delta_world
    delta_base *= float(position_scale)
    delta_base = np.clip(delta_base, -float(workspace_radius), float(workspace_radius))
    target_position = calibration.eef_position + calibration.base_rotation @ delta_base

    relative_controller = quat_mul(
        quaternion_inverse(calibration.controller_orientation), controller_orientation
    )
    relative_rotvec = quat_to_rotvec(relative_controller) * float(rotation_scale)
    target_orientation = quat_mul(calibration.eef_orientation, quat_from_rotvec(relative_rotvec))
    return target_position, quat_normalize(target_orientation)


def gripper_from_trigger(trigger: float, *, open_position: float = 0.045, closed_position: float = 0.008) -> float:
    """Map a Quest trigger value (0=open, 1=closed) to B601 finger position."""
    trigger = float(np.clip(trigger, 0.0, 1.0))
    return float(open_position + (closed_position - open_position) * trigger)


def tracking_is_fresh(last_valid_time: float | None, now: float, max_age: float) -> bool:
    """Return whether a valid controller pose has arrived within ``max_age``."""
    if last_valid_time is None or max_age <= 0.0:
        return False
    return float(now) - float(last_valid_time) <= float(max_age)
