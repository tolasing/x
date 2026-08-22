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

from gamepad_ik import (
    apply_deadzone,
    quat_error_rotvec,
    quat_from_rotvec,
    quat_mul,
    quat_normalize,
    quat_to_rotvec,
)


# OpenXR: X+ right, Y+ up, Z- forward. B601/Isaac Sim base axes:
# X+ forward, Y+ left, Z+ up. Keep this conversion here rather than using
# viewport or XR-anchor transforms so robot controls remain camera-independent.
OPENXR_TO_BASE_ROTATION = np.array(
    [
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)
OPENXR_TO_BASE_QUAT_XYZW = np.array([0.5, -0.5, -0.5, 0.5], dtype=np.float64)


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


def euler_zyx_from_quaternion(quaternion: np.ndarray) -> tuple[float, float, float]:
    """Return base-frame yaw, pitch, and roll from a wxyz quaternion."""
    rotation = quaternion_to_rotation(quaternion)
    pitch = float(np.arcsin(np.clip(-rotation[2, 0], -1.0, 1.0)))
    if abs(np.cos(pitch)) > 1e-8:
        yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
        roll = float(np.arctan2(rotation[2, 1], rotation[2, 2]))
    else:
        # At gimbal lock, preserve a deterministic yaw and let roll be zero.
        yaw = float(np.arctan2(-rotation[0, 1], rotation[1, 1]))
        roll = 0.0
    return yaw, pitch, roll


def quaternion_from_euler_zyx(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Create a wxyz quaternion from base-frame ZYX Euler angles."""
    return quat_normalize(
        quat_mul(
            quat_mul(quat_from_rotvec([0.0, 0.0, float(yaw)]), quat_from_rotvec([0.0, float(pitch), 0.0])),
            quat_from_rotvec([float(roll), 0.0, 0.0]),
        )
    )


def _wrap_angle(angle: float) -> float:
    return float((float(angle) + np.pi) % (2.0 * np.pi) - np.pi)


def xyzw_to_wxyz(quaternion: tuple[float, float, float, float] | np.ndarray) -> np.ndarray:
    """Convert an OpenXR/IsaacTeleop xyzw quaternion to wxyz."""
    values = np.asarray(quaternion, dtype=np.float64)
    if values.shape != (4,):
        raise ValueError(f"Expected quaternion shape (4,), got {values.shape}")
    return quat_normalize(np.array([values[3], values[0], values[1], values[2]], dtype=np.float64))


def wxyz_to_xyzw(quaternion: tuple[float, float, float, float] | np.ndarray) -> np.ndarray:
    """Convert a normalized wxyz quaternion to OpenXR/IsaacTeleop xyzw."""
    w, x, y, z = quat_normalize(quaternion)
    return np.array([x, y, z, w], dtype=np.float64)


def openxr_pose_to_base(
    position: tuple[float, float, float] | np.ndarray,
    orientation_xyzw: tuple[float, float, float, float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert one raw OpenXR pose exactly once into B601 base-axis units.

    The returned position uses ``+X forward, +Y left, +Z up``. The returned
    quaternion uses wxyz and describes the corresponding converted rotation.
    No robot-root, camera, viewport, or XR-anchor rotation is applied here.
    """
    position = np.asarray(position, dtype=np.float64)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("OpenXR position must be a finite vector with shape (3,)")
    orientation = xyzw_to_wxyz(orientation_xyzw)
    converted_orientation = quat_mul(xyzw_to_wxyz(OPENXR_TO_BASE_QUAT_XYZW), orientation)
    return OPENXR_TO_BASE_ROTATION @ position, quat_normalize(converted_orientation)


def controller_pose_to_root(
    position: np.ndarray,
    orientation: np.ndarray,
    root_orientation_world: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Re-express an ``openxr_pose_to_base`` pose in the robot root's own axes.

    ``openxr_pose_to_base`` deliberately applies no robot-root rotation, which
    is correct only while the root's world orientation is identity -- as it was
    for both the bare stage and the counter-mounted kitchen B601. An inverted
    (or otherwise rotated) mount breaks that coincidence: root ``+Z`` becomes
    world ``-Z``, so raising the controller would drive the EEF *downward*, and
    tracked wrist yaw would be mirrored.

    This rotates the controller's axes into the root frame so the documented
    "physical up is base ``+Z``" mapping keeps holding for any mount rotation.
    Only the rotation is applied, never the root's translation: the calibration
    is purely delta-based (see ``target_from_controller``), so the controller
    frame's origin is arbitrary and subtracting a root position would be
    meaningless. The caller must apply this identically to the calibration
    snapshot and to every subsequent pose. With an identity
    ``root_orientation_world`` it is an exact no-op.
    """
    position = np.asarray(position, dtype=np.float64)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("Controller position must be a finite vector with shape (3,)")
    root_orientation_world = quat_normalize(root_orientation_world)
    position_root = quaternion_to_rotation(root_orientation_world).T @ position
    orientation_root = quat_mul(quaternion_inverse(root_orientation_world), quat_normalize(orientation))
    return position_root, quat_normalize(orientation_root)


def compute_xr_anchor(
    head_position_openxr: tuple[float, float, float] | np.ndarray,
    head_orientation_xyzw: tuple[float, float, float, float] | np.ndarray,
    eye_position: tuple[float, float, float] | np.ndarray,
    look_at: tuple[float, float, float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Calibrate a yaw-only XR anchor from the live raw headset pose.

    The anchor places the tracked eyes exactly at ``eye_position`` and rotates
    only about world Z so the current horizontal headset-forward direction
    points at ``look_at``. Headset roll and pitch remain physical head motion;
    they can never tilt the USD/XR world.

    Returns:
        ``(anchor_position, anchor_orientation_xyzw)`` in Isaac Sim world axes.
    """
    raw_position = np.asarray(head_position_openxr, dtype=np.float64)
    eye_position = np.asarray(eye_position, dtype=np.float64)
    look_at = np.asarray(look_at, dtype=np.float64)
    if raw_position.shape != (3,) or eye_position.shape != (3,) or look_at.shape != (3,):
        raise ValueError("Head, eye, and look-at positions must have shape (3,)")
    if not all(np.isfinite(value).all() for value in (raw_position, eye_position, look_at)):
        raise ValueError("Head, eye, and look-at positions must be finite")

    raw_head_rotation = quaternion_to_rotation(xyzw_to_wxyz(head_orientation_xyzw))
    converted_head_position = OPENXR_TO_BASE_ROTATION @ raw_position
    converted_head_forward = OPENXR_TO_BASE_ROTATION @ raw_head_rotation @ np.array([0.0, 0.0, -1.0])
    current_forward_xy = converted_head_forward[:2]
    desired_forward_xy = (look_at - eye_position)[:2]
    current_norm = float(np.linalg.norm(current_forward_xy))
    desired_norm = float(np.linalg.norm(desired_forward_xy))
    if current_norm < 1e-6:
        raise ValueError("Headset is looking nearly straight up/down; face horizontally and retry")
    if desired_norm < 1e-6:
        raise ValueError("XR eye position and look-at point must differ horizontally")

    current_yaw = float(np.arctan2(current_forward_xy[1], current_forward_xy[0]))
    desired_yaw = float(np.arctan2(desired_forward_xy[1], desired_forward_xy[0]))
    anchor_yaw = desired_yaw - current_yaw
    half_yaw = 0.5 * anchor_yaw
    anchor_orientation_xyzw = np.array([0.0, 0.0, np.sin(half_yaw), np.cos(half_yaw)], dtype=np.float64)
    anchor_rotation = quaternion_to_rotation(xyzw_to_wxyz(anchor_orientation_xyzw))
    anchor_position = eye_position - anchor_rotation @ converted_head_position
    return anchor_position, anchor_orientation_xyzw


@dataclass(frozen=True)
class VRCalibration:
    """Initial controller and base-frame EEF poses for Franka-style control."""

    controller_position: np.ndarray
    controller_orientation: np.ndarray
    eef_position: np.ndarray
    eef_orientation: np.ndarray


def make_calibration(
    controller_position: np.ndarray,
    controller_orientation: np.ndarray,
    eef_position: np.ndarray,
    eef_orientation: np.ndarray,
) -> VRCalibration:
    """Snapshot the controller and EEF poses in B601 base axes at clutch engagement."""
    controller_position = np.asarray(controller_position, dtype=np.float64)
    eef_position = np.asarray(eef_position, dtype=np.float64)
    if controller_position.shape != (3,) or eef_position.shape != (3,):
        raise ValueError("Controller and EEF positions must have shape (3,)")
    if not np.isfinite(controller_position).all() or not np.isfinite(eef_position).all():
        raise ValueError("Controller and EEF positions must be finite")
    return VRCalibration(
        controller_position=controller_position.copy(),
        controller_orientation=quat_normalize(controller_orientation).copy(),
        eef_position=eef_position.copy(),
        eef_orientation=quat_normalize(eef_orientation).copy(),
    )


def franka_yaw_target_orientation(
    calibration: VRCalibration,
    controller_orientation: np.ndarray,
    *,
    rotation_scale: float = 1.0,
    rotation_deadband: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Track aligned grip yaw only, holding calibrated EEF roll/pitch fixed.

    NVIDIA's Franka absolute-IK example suppresses the X/Y orientation axes.
    This B601 variant preserves the EEF's calibrated base-frame roll and pitch
    while allowing only grip yaw about robot-base Z to change.

    Yaw is extracted from the controller's own world-frame delta rotation
    since calibration (``controller_orientation * inverse(calibration
    .controller_orientation)``), not by decomposing the absolute grip/EEF
    orientations into Euler angles and subtracting. The latter only isolates
    a clean yaw when the calibrated EEF orientation has zero pitch: any
    incidental roll/pitch in a real wrist gesture otherwise leaks into the
    extracted yaw, worse the further the calibrated EEF pitch is from zero
    (e.g. a gripper reaching at a steep angle). Extracting yaw from the
    controller's own delta sidesteps this: the ZYX yaw term is exactly
    roll-independent regardless of the delta's magnitude, so it stays
    correct even for a large in-session rotation.
    """
    if rotation_scale <= 0.0 or rotation_deadband < 0.0:
        raise ValueError("rotation_scale must be positive and rotation_deadband cannot be negative")
    controller_orientation = quat_normalize(controller_orientation)
    delta_orientation = quat_mul(controller_orientation, quaternion_inverse(calibration.controller_orientation))
    yaw_delta, _, _ = euler_zyx_from_quaternion(delta_orientation)
    yaw_delta = _wrap_angle(yaw_delta)
    if abs(yaw_delta) < float(rotation_deadband):
        yaw_delta = 0.0
    yaw_delta *= float(rotation_scale)
    target_orientation = quat_normalize(quat_mul(quat_from_rotvec([0.0, 0.0, yaw_delta]), calibration.eef_orientation))
    return target_orientation, yaw_delta


def franka_full_orientation_target(
    calibration: VRCalibration,
    controller_orientation: np.ndarray,
    *,
    rotation_scale: float = 1.0,
    rotation_deadband: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Track the controller's full rotation (roll, pitch, and yaw) since calibration.

    Unlike ``franka_yaw_target_orientation``, calibrated roll/pitch are not
    held fixed here -- the controller's full world-frame rotation delta since
    calibration is applied directly onto the calibrated EEF orientation, the
    same delta this module already computes for yaw-only tracking, just
    applied whole instead of projected onto its yaw component. No Euler
    decomposition is involved, so this has none of the pitch-contamination
    fragility that motivated the yaw-only extraction in the first place.

    ``rotation_scale`` scales the delta's rotation angle uniformly across all
    three axes; ``rotation_deadband`` suppresses the whole delta below that
    angle. Returns the target orientation and the applied (unscaled-sign,
    always non-negative) rotation angle in radians, for logging parity with
    ``franka_yaw_target_orientation``'s signed ``yaw_delta``.
    """
    if rotation_scale <= 0.0 or rotation_deadband < 0.0:
        raise ValueError("rotation_scale must be positive and rotation_deadband cannot be negative")
    controller_orientation = quat_normalize(controller_orientation)
    delta_orientation = quat_mul(controller_orientation, quaternion_inverse(calibration.controller_orientation))
    delta_rotvec = quat_to_rotvec(delta_orientation)
    applied_angle = float(np.linalg.norm(delta_rotvec))
    if applied_angle < float(rotation_deadband):
        delta_rotvec = np.zeros(3, dtype=np.float64)
        applied_angle = 0.0
    else:
        delta_rotvec = delta_rotvec * float(rotation_scale)
        applied_angle *= float(rotation_scale)
    target_orientation = quat_normalize(quat_mul(quat_from_rotvec(delta_rotvec), calibration.eef_orientation))
    return target_orientation, applied_angle


def target_from_controller(
    calibration: VRCalibration,
    controller_position: np.ndarray,
    controller_orientation: np.ndarray,
    *,
    position_scale: float = 1.0,
    rotation_scale: float = 1.0,
    workspace_radius: float = 0.45,
    translation_deadband: float = 0.0,
    rotation_deadband: float = 0.0,
    full_orientation: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Map a calibrated grip pose to a base-frame XYZ-plus-orientation EEF target.

    The returned position and orientation are both expressed in the B601 root
    frame. By default (``full_orientation=False``) controller roll and pitch
    are intentionally discarded and only yaw is tracked
    (``franka_yaw_target_orientation``); pass ``full_orientation=True`` to
    track the controller's full rotation instead
    (``franka_full_orientation_target``).
    """
    if position_scale <= 0.0 or rotation_scale <= 0.0 or workspace_radius <= 0.0:
        raise ValueError("position_scale, rotation_scale, and workspace_radius must be positive")
    if translation_deadband < 0.0 or rotation_deadband < 0.0:
        raise ValueError("translation_deadband and rotation_deadband cannot be negative")
    controller_position = np.asarray(controller_position, dtype=np.float64)
    if controller_position.shape != (3,) or not np.isfinite(controller_position).all():
        raise ValueError("Controller position must be a finite vector with shape (3,)")
    controller_orientation = quat_normalize(controller_orientation)

    # Controller positions have already undergone the one OpenXR-to-base axis
    # conversion. Keep the target in that base frame; the XR anchor, viewport,
    # and robot's world rotation are never part of this control mapping.
    delta_base = controller_position - calibration.controller_position
    if np.linalg.norm(delta_base) < float(translation_deadband):
        delta_base = np.zeros(3, dtype=np.float64)
    delta_base *= float(position_scale)
    delta_base = np.clip(delta_base, -float(workspace_radius), float(workspace_radius))
    target_position = calibration.eef_position + delta_base

    orientation_fn = franka_full_orientation_target if full_orientation else franka_yaw_target_orientation
    target_orientation, rotation_delta = orientation_fn(
        calibration,
        controller_orientation,
        rotation_scale=rotation_scale,
        rotation_deadband=rotation_deadband,
    )
    return target_position, target_orientation, rotation_delta


def root_frame_jacobian(world_jacobian: np.ndarray, base_rotation: np.ndarray) -> np.ndarray:
    """Rotate a world geometric Jacobian's rows into robot-root coordinates."""
    world_jacobian = np.asarray(world_jacobian, dtype=np.float64)
    base_rotation = np.asarray(base_rotation, dtype=np.float64)
    if world_jacobian.ndim != 2 or world_jacobian.shape[0] != 6:
        raise ValueError(f"Expected Jacobian shape (6, N), got {world_jacobian.shape}")
    if base_rotation.shape != (3, 3):
        raise ValueError(f"Expected base rotation shape (3, 3), got {base_rotation.shape}")
    if not np.isfinite(world_jacobian).all() or not np.isfinite(base_rotation).all():
        raise ValueError("Jacobian and base rotation must be finite")
    inverse_base_rotation = base_rotation.T
    return np.vstack(
        (
            inverse_base_rotation @ world_jacobian[:3],
            inverse_base_rotation @ world_jacobian[3:],
        )
    )


def pose_in_root_frame(
    root_position_world: np.ndarray,
    root_orientation_world: np.ndarray,
    body_position_world: np.ndarray,
    body_orientation_world: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Express a world body pose in the robot articulation's root frame."""
    root_position_world = np.asarray(root_position_world, dtype=np.float64)
    body_position_world = np.asarray(body_position_world, dtype=np.float64)
    if root_position_world.shape != (3,) or body_position_world.shape != (3,):
        raise ValueError("Root and body positions must have shape (3,)")
    if not np.isfinite(root_position_world).all() or not np.isfinite(body_position_world).all():
        raise ValueError("Root and body positions must be finite")
    root_orientation_world = quat_normalize(root_orientation_world)
    body_orientation_world = quat_normalize(body_orientation_world)
    inverse_root_orientation = quaternion_inverse(root_orientation_world)
    position_root = quaternion_to_rotation(root_orientation_world).T @ (
        body_position_world - root_position_world
    )
    orientation_root = quat_mul(inverse_root_orientation, body_orientation_world)
    return position_root, quat_normalize(orientation_root)


def decoupled_pose_error(
    current_position: np.ndarray,
    current_orientation: np.ndarray,
    target_position: np.ndarray,
    target_orientation: np.ndarray,
) -> np.ndarray:
    """Return independent base-frame position and axis-angle errors."""
    current_position = np.asarray(current_position, dtype=np.float64)
    target_position = np.asarray(target_position, dtype=np.float64)
    if current_position.shape != (3,) or target_position.shape != (3,):
        raise ValueError("Positions must have shape (3,)")
    if not np.isfinite(current_position).all() or not np.isfinite(target_position).all():
        raise ValueError("Positions must be finite")
    return np.concatenate(
        (
            target_position - current_position,
            quat_error_rotvec(target_orientation, current_orientation),
        )
    )


def select_valid_grip_pose(controller: object | None) -> object | None:
    """Return only a valid OpenXR grip pose; never substitute the aim pose."""
    if controller is None:
        return None
    grip_pose = getattr(controller, "grip_pose", None)
    if grip_pose is None or not bool(getattr(grip_pose, "is_valid", False)):
        return None
    return grip_pose


def update_clutch_state(
    active: bool,
    squeeze: float,
    *,
    tracking_valid: bool = True,
    engage_threshold: float = 0.55,
    release_threshold: float = 0.45,
) -> bool:
    """Apply tracking safety and hysteresis to the right-grip motion clutch."""
    if not 0.0 <= release_threshold < engage_threshold <= 1.0:
        raise ValueError("Clutch thresholds must satisfy 0 <= release < engage <= 1")
    if not tracking_valid:
        return False
    squeeze = float(np.clip(squeeze, 0.0, 1.0))
    if active:
        return squeeze > float(release_threshold)
    return squeeze >= float(engage_threshold)


def apply_pose_deadbands(
    accepted_position: np.ndarray,
    accepted_orientation: np.ndarray,
    controller_position: np.ndarray,
    controller_orientation: np.ndarray,
    *,
    translation_deadband: float = 0.0015,
    rotation_deadband: float = np.deg2rad(0.5),
) -> tuple[np.ndarray, np.ndarray]:
    """Hold the last accepted controller pose until either deadband is crossed.

    Deadbanding against the last accepted pose suppresses tracking jitter at
    every target, not just close to the initial clutch calibration.
    """
    if translation_deadband < 0.0 or rotation_deadband < 0.0:
        raise ValueError("translation_deadband and rotation_deadband cannot be negative")
    accepted_position = np.asarray(accepted_position, dtype=np.float64)
    controller_position = np.asarray(controller_position, dtype=np.float64)
    if accepted_position.shape != (3,) or controller_position.shape != (3,):
        raise ValueError("Controller positions must have shape (3,)")
    if not np.isfinite(accepted_position).all() or not np.isfinite(controller_position).all():
        raise ValueError("Controller positions must be finite")
    accepted_orientation = quat_normalize(accepted_orientation)
    controller_orientation = quat_normalize(controller_orientation)

    filtered_position = accepted_position
    if np.linalg.norm(controller_position - accepted_position) >= float(translation_deadband):
        filtered_position = controller_position

    filtered_orientation = accepted_orientation
    orientation_delta = quat_mul(quaternion_inverse(accepted_orientation), controller_orientation)
    if np.linalg.norm(quat_to_rotvec(orientation_delta)) >= float(rotation_deadband):
        filtered_orientation = controller_orientation
    return filtered_position.copy(), filtered_orientation.copy()


def gripper_from_trigger(trigger: float, *, open_position: float = 0.07, closed_position: float = 0.002) -> float:
    """Map a Quest trigger value (0=open, 1=closed) to B601 finger position.

    ``closed_position`` is close to the authored joint's lowerLimit (0.0,
    mechanically closed) rather than the previous 0.008 -- that value left
    each finger ~8mm short of true closure (~16mm total gap), independent
    of drive stiffness/damping, and was the direct cause of the gripper
    failing to close on the onion/bowl. Not exactly 0.0: PhysX's default
    self-collision between the two fingers is plausibly active (unlike
    Newton, which explicitly disables it), so a small margin is kept as a
    cheap hedge against closing on empty air.

    ``open_position`` is close to the authored joint's upperLimit (0.0715)
    rather than the previous 0.045 -- 0.045 gives only 0.09m of total finger
    spread, narrower than either kitchen-counter object's own SimReady
    Grasp_Point annotations call for (onion ~0.127m, bowl ~0.20m), so the
    gripper previously could never open wide enough to approach them at all,
    independent of the closed-value bug above. Not exactly 0.0715, for the
    same self-collision-margin reasoning as closed_position.
    """
    trigger = float(np.clip(trigger, 0.0, 1.0))
    return float(open_position + (closed_position - open_position) * trigger)


def integrate_rail_target(
    current_target: float,
    stick_x: float,
    *,
    dt: float,
    max_speed: float,
    deadzone: float,
    lower: float,
    upper: float,
) -> float:
    """Advance the overhang rail's commanded position from a thumbstick axis.

    Velocity control rather than position control: the stick commands a slide
    *rate*, so releasing it holds the carriage wherever it is, matching how the
    released EEF clutch latches the arm. ``apply_deadzone`` rescales the live
    region back to a full 0..1 range, so the first millimetre past the deadzone
    does not jump to a large speed.
    """
    if dt < 0.0:
        raise ValueError("dt cannot be negative")
    if max_speed <= 0.0:
        raise ValueError("max_speed must be positive")
    if lower > upper:
        raise ValueError(f"Rail travel limits are inverted: [{lower}, {upper}]")
    current_target = float(current_target)
    if not np.isfinite(current_target):
        raise ValueError("current_target must be finite")
    command = apply_deadzone(float(stick_x), float(deadzone))
    return float(np.clip(current_target + command * float(max_speed) * float(dt), float(lower), float(upper)))


def integrate_virtual_hand(
    position: np.ndarray,
    *,
    linear_axes: np.ndarray,
    dt: float,
    linear_speed: float,
    workspace_radius: float,
) -> np.ndarray:
    """Advance a desktop-driven stand-in for a tracked controller position.

    Keyboard and gamepad modes fill the same ``VRControllerSnapshot`` the OpenXR
    path does, so they need an absolute hand pose rather than a velocity: held
    inputs integrate into one here, and the controller takes its delta from that
    exactly as it does from a real grip pose.

    Clamped per axis to ``workspace_radius`` -- the same bound
    ``target_from_controller`` applies to the resulting delta. Without clamping
    here the hand keeps integrating past a limit the target cannot follow, and
    the operator then has to unwind that invisible slack before the arm responds
    again.
    """
    if dt < 0.0:
        raise ValueError("dt cannot be negative")
    if linear_speed <= 0.0:
        raise ValueError("linear_speed must be positive")
    if workspace_radius <= 0.0:
        raise ValueError("workspace_radius must be positive")
    position = np.asarray(position, dtype=np.float64)
    linear_axes = np.asarray(linear_axes, dtype=np.float64)
    if position.shape != (3,) or linear_axes.shape != (3,):
        raise ValueError("Virtual hand position and axes must both have shape (3,)")
    if not np.isfinite(position).all() or not np.isfinite(linear_axes).all():
        raise ValueError("Virtual hand position and axes must be finite")
    moved = position + np.clip(linear_axes, -1.0, 1.0) * float(linear_speed) * float(dt)
    return np.clip(moved, -float(workspace_radius), float(workspace_radius))


def integrate_virtual_wrist(
    rpy: np.ndarray,
    *,
    angular_axes: np.ndarray,
    dt: float,
    angular_speed: float,
) -> np.ndarray:
    """Advance a desktop-driven stand-in for tracked wrist roll/pitch/yaw.

    Separate from the position integrator because the two carry independent
    speeds, and because only the gamepad drives all three axes -- the keyboard
    has yaw alone.

    Deliberately unwrapped: these angles are consumed as a rotation *delta* from
    the calibrated pose, so letting them run continuous keeps that delta
    monotonic instead of jumping by 2*pi at the wrap point.
    """
    if dt < 0.0:
        raise ValueError("dt cannot be negative")
    if angular_speed <= 0.0:
        raise ValueError("angular_speed must be positive")
    rpy = np.asarray(rpy, dtype=np.float64)
    angular_axes = np.asarray(angular_axes, dtype=np.float64)
    if rpy.shape != (3,) or angular_axes.shape != (3,):
        raise ValueError("Virtual wrist angles and axes must both have shape (3,)")
    if not np.isfinite(rpy).all() or not np.isfinite(angular_axes).all():
        raise ValueError("Virtual wrist angles and axes must be finite")
    return rpy + np.clip(angular_axes, -1.0, 1.0) * float(angular_speed) * float(dt)


def gamepad_virtual_hand_axes(
    command: object, *, deadzone: float = 0.18
) -> tuple[np.ndarray, np.ndarray]:
    """Map a GamepadCommand onto virtual-hand linear and angular axes.

    Translation matches ``scripts/rebot_gamepad_teleop.py``'s layout so the two
    entrypoints feel the same: left stick is base X/Y and the triggers are
    base Z.

    Rotation returns all three of roll/pitch/yaw. The right stick alone cannot
    cover a 3-DOF wrist, so pitch and yaw take its two axes and roll goes to the
    D-pad. Mapping yaw alone -- as this first did -- leaves the tool unable to
    angle itself at the work, which on a gantry robot reaching down at a
    countertop is most of the point.

    Note the Y sign: pushing the stick *right* yields base ``+Y``, which the
    documented convention calls physically *left*. That is inherited from the
    existing gamepad script rather than chosen here -- flip the two terms below
    if it reads backwards in the hand.
    """

    def axis(positive: float, negative: float) -> float:
        return apply_deadzone(float(positive) - float(negative), float(deadzone))

    linear_axes = np.array(
        [
            axis(command.left_up, command.left_down),
            axis(command.left_right, command.left_left),
            axis(command.right_trigger, command.left_trigger),
        ],
        dtype=np.float64,
    )
    angular_axes = np.array(
        [
            axis(getattr(command, "dpad_right", 0.0), getattr(command, "dpad_left", 0.0)),
            axis(command.right_down, command.right_up),
            axis(command.right_right, command.right_left),
        ],
        dtype=np.float64,
    )
    return linear_axes, angular_axes


def leash_target_to_reach(
    target_position: np.ndarray,
    measured_position: np.ndarray,
    *,
    max_lead: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Stop a velocity-driven target running away from the arm that follows it.

    Returns ``(leashed_target, correction)``, where ``correction`` is what was
    removed so the caller can subtract the same amount from whatever it is
    integrating and avoid winding up again next frame.

    A stick is a *velocity* input, but the controller slaves the tool to an
    *absolute* target. Without a leash the two diverge the moment the arm cannot
    follow -- unreachable pose, joint limit, singularity -- and every further
    nudge makes it worse, because the operator has no way to see how far ahead
    the target has drifted. Measured from a real session: the target reached the
    0.45 m workspace clamp while position error grew to 0.59 m and the minimum
    singular value collapsed to 7.2e-4, the arm flailing at a singularity.

    Leashing costs nothing while the arm keeps up: the target only ever gets
    clamped once it is already further ahead than the arm can be driven.
    """
    if max_lead <= 0.0:
        raise ValueError("max_lead must be positive")
    target_position = np.asarray(target_position, dtype=np.float64)
    measured_position = np.asarray(measured_position, dtype=np.float64)
    if target_position.shape != (3,) or measured_position.shape != (3,):
        raise ValueError("Target and measured positions must both have shape (3,)")
    lead = target_position - measured_position
    distance = float(np.linalg.norm(lead))
    if distance <= float(max_lead):
        return target_position, np.zeros(3, dtype=np.float64)
    leashed = measured_position + lead * (float(max_lead) / distance)
    return leashed, leashed - target_position


def tracking_is_fresh(last_valid_time: float | None, now: float, max_age: float) -> bool:
    """Return whether a valid controller pose has arrived within ``max_age``."""
    if last_valid_time is None or max_age <= 0.0:
        return False
    return float(now) - float(last_valid_time) <= float(max_age)
