"""Meta Quest teleoperation of the PAROL6: the VR half, free of Isaac Sim.

The B601's VR path in ``rebot_vr_teleop.py`` and this one drive the same control
law and share all of their math through ``vr_teleop_math``. What this module adds
is the PAROL6's own frame handling, its jaws, and its rail -- and one of those is
not a detail.

## ``controller_pose_to_root()`` is load-bearing here, and it is inert on the B601

``CLAUDE.md`` records that on the B601 bench this function is a **provable no-op**:
``base_link``'s world quaternion measures exactly ``(1, 0, 0, 0)``, so the
conversion is kept, called, and *asserted inert* -- "the guard that would fire
immediately if that joint origin ever picked up a rotation again."

**On the PAROL6 it fires.** The arm stands on a rail in front of the counter and is
yawed **180 degrees** to face it (``parol6_rail.MOUNT_YAW_DEG``), so the root's
world orientation is nowhere near identity. Skipping the conversion here would do
exactly what that entry predicts for a rotated mount: the operator moves their hand
away from themselves and the tool comes toward them, and tracked wrist yaw is
mirrored. It is not a subtle degradation -- the mapping is inverted in X and Y.

So ``Parol6VRSource`` takes the mount's world quaternion and applies the conversion
to the calibration snapshot *and* to every pose after it, which is the contract
``controller_pose_to_root``'s own docstring states.

## What else differs from the B601

* **No leash.** ``CLAUDE.md``: VR passes ``target_lead_limit=None`` on purpose,
  because a tracked hand is an absolute pose the operator can see and physically
  move back -- exactly the feedback a stick lacks. The lead is still *reported*, so
  ``--debug-input`` shows how far ahead the hand is, but it is never clamped.
* **The jaws are the SSG-48's, not the B601's fingers.**
  ``vr_teleop_math.gripper_from_trigger()`` is deliberately not reused: its 0.07 m
  open position is a B601 finger position, **4.7x this jaw's entire travel**, and
  PhysX would clamp it silently while the symptom read as "the gripper never
  opens". ``parol6_teleop_math.jaw_targets()`` and the endpoints read off the live
  articulation are what this path uses, the same as the gamepad path.
* **The rail is the operator's**, as on the gamepad path -- left thumbstick X here
  rather than the triggers, since the right hand already owns the pose and the
  trigger is the gripper.

``vr_teleop_math`` and ``parol6_teleop_math`` are both Isaac-free, so this module is
too and ``tests/`` can drive it on a plain interpreter. The ``SimulationApp`` and the
``TeleopManager`` live in ``parol6_vr_teleop.py``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from vr_teleop_math import (
    VRCalibration,
    controller_pose_to_root,
    integrate_rail_target,
    make_calibration,
    openxr_pose_to_base,
    quaternion_to_rotation,
    select_valid_grip_pose,
    target_from_controller,
    tracking_is_fresh,
    update_clutch_state,
)

# How stale a tracked pose may be before the clutch is dropped. The B601 uses the
# same figure; a headset that stops reporting must not leave the arm driving to a
# pose that is no longer being updated.
MAX_POSE_AGE_S = 0.25

# How far the hand may move the target from the calibration point, in metres. **Not
# the B601's 0.45.** This arm's whole reachable annulus is 0.10..0.31 m about the
# shoulder, so a 0.45 m excursion is well past the envelope in every direction and
# the clamp would never engage before the solver gave up. 0.25 covers the annulus
# with margin and still lets the operator cross it in one hand movement.
DEFAULT_WORKSPACE_RADIUS_M = 0.25


@dataclass
class Parol6VRSnapshot:
    """Latest right-controller pose and inputs, as ``TeleopManager`` reports them.

    Ported from ``rebot_vr_teleop.VRControllerSnapshot`` and kept to the same
    fail-open rule: **missing input data must never retain a pressed value.** A
    dropped snapshot that left ``squeeze`` latched would hold the motion clutch
    engaged with nobody holding the controller.
    """

    raw_position: np.ndarray | None = None
    raw_orientation_xyzw: np.ndarray | None = None
    position: np.ndarray | None = None
    orientation: np.ndarray | None = None
    trigger: float = 0.0
    squeeze: float = 0.0
    rail_axis: float = 0.0
    last_valid_time: float | None = None
    reset_pressed: bool = False
    _previous_reset: bool = False
    callback_count: int = 0
    pose_source: str = "none"
    last_tracking_state: str = "waiting for controller snapshot"

    @staticmethod
    def _read_pose(controller: object | None):
        pose_wrapper = select_valid_grip_pose(controller)
        if pose_wrapper is None:
            return None
        pose = getattr(pose_wrapper, "pose", None)
        if pose is None:
            return None
        position = getattr(pose, "position", None)
        orientation = getattr(pose, "orientation", None)
        if position is None or orientation is None:
            return None
        raw_position = np.array(
            [float(position.x), float(position.y), float(position.z)], dtype=np.float64
        )
        raw_orientation = np.array(
            [
                float(orientation.x),
                float(orientation.y),
                float(orientation.z),
                float(orientation.w),
            ],
            dtype=np.float64,
        )
        converted = openxr_pose_to_base(raw_position, raw_orientation)
        return raw_position, raw_orientation, converted[0], converted[1]

    def update(self, left_controller: object | None, right_controller: object | None) -> None:
        self.callback_count += 1
        if right_controller is None:
            self.last_tracking_state = "no right controller snapshot"
        else:
            aim = bool(getattr(getattr(right_controller, "aim_pose", None), "is_valid", False))
            grip = bool(getattr(getattr(right_controller, "grip_pose", None), "is_valid", False))
            self.last_tracking_state = f"right snapshot aim_valid={aim} grip_valid={grip}"

        right_inputs = getattr(right_controller, "inputs", None)
        left_inputs = getattr(left_controller, "inputs", None)
        # Fail open, all three: a missing snapshot reads as released, not as the last
        # value seen.
        self.trigger = float(np.clip(getattr(right_inputs, "trigger_value", 0.0), 0.0, 1.0))
        self.squeeze = float(np.clip(getattr(right_inputs, "squeeze_value", 0.0), 0.0, 1.0))
        self.rail_axis = float(np.clip(getattr(left_inputs, "thumbstick_x", 0.0), -1.0, 1.0))
        pressed = bool(getattr(left_inputs, "secondary_click", False))
        self.reset_pressed = pressed and not self._previous_reset
        self._previous_reset = pressed

        pose = self._read_pose(right_controller)
        if pose is None:
            self.raw_position = None
            self.raw_orientation_xyzw = None
            self.position = None
            self.orientation = None
            self.pose_source = "none"
            return
        self.pose_source = "grip"
        self.last_tracking_state += " source=grip"
        (
            self.raw_position,
            self.raw_orientation_xyzw,
            self.position,
            self.orientation,
        ) = pose
        self.last_valid_time = time.monotonic()

    def tracking_valid(self, now: float | None = None) -> bool:
        return self.position is not None and tracking_is_fresh(
            self.last_valid_time, time.monotonic() if now is None else now, MAX_POSE_AGE_S
        )


@dataclass
class Parol6HeadSnapshot:
    """Latest raw OpenXR headset pose, for the one-time XR view calibration.

    Ported from ``rebot_vr_teleop.HeadPoseSnapshot``. Only the *raw* pose is kept:
    ``compute_xr_anchor`` works in OpenXR axes, before any conversion.
    """

    raw_position: np.ndarray | None = None
    raw_orientation_xyzw: np.ndarray | None = None
    callback_count: int = 0
    last_tracking_state: str = "waiting for headset snapshot"

    def update(self, head: object | None) -> None:
        self.callback_count += 1
        if head is None or not bool(getattr(head, "is_valid", False)):
            self.raw_position = None
            self.raw_orientation_xyzw = None
            self.last_tracking_state = "headset snapshot invalid"
            return
        pose = getattr(head, "pose", None)
        position = getattr(pose, "position", None)
        orientation = getattr(pose, "orientation", None)
        if position is None or orientation is None:
            self.raw_position = None
            self.raw_orientation_xyzw = None
            self.last_tracking_state = "headset pose unavailable"
            return
        raw_position = np.array(
            [float(position.x), float(position.y), float(position.z)], dtype=np.float64
        )
        raw_orientation = np.array(
            [
                float(orientation.x),
                float(orientation.y),
                float(orientation.z),
                float(orientation.w),
            ],
            dtype=np.float64,
        )
        if not np.isfinite(raw_position).all() or not np.isfinite(raw_orientation).all():
            self.raw_position = None
            self.raw_orientation_xyzw = None
            self.last_tracking_state = "headset pose not finite"
            return
        self.raw_position = raw_position
        self.raw_orientation_xyzw = raw_orientation
        self.last_tracking_state = "headset pose valid"


@dataclass
class Parol6VRSource:
    """Turns the snapshot into an absolute solver-frame target, or ``None``.

    Installed on ``Parol6GamepadController.absolute_pose_source``. Returning
    ``None`` is what "the clutch is out" means to the controller: it falls through
    to the idle branch, which re-bases the target onto the measured pose and latches
    the arm exactly where it is.
    """

    snapshot: Parol6VRSnapshot
    # The mount's world orientation, wxyz. **The whole reason this class exists** --
    # see the module docstring. On this arm it is a 180 degree yaw, not identity.
    mount_quat_wxyz: tuple[float, float, float, float]
    measured_pose: object  # callable -> (translation, rotation matrix) in solver frame
    position_scale: float = 1.0
    rotation_scale: float = 1.0
    workspace_radius: float = DEFAULT_WORKSPACE_RADIUS_M
    # Full wrist tracking rather than yaw-only. Wiping needs the operator to tilt
    # the sponge, which a yaw-only mapping cannot express; the B601 defaults the
    # other way because its task was a lateral pinch.
    full_orientation: bool = True
    calibration: VRCalibration | None = field(default=None, repr=False)
    clutch_active: bool = False
    last_clutch_change: str = "never engaged"

    def _to_root(self, position, orientation):
        """The contract from ``controller_pose_to_root``: apply it to the calibration
        snapshot and to every pose after it, identically. Doing it in one place is
        how that is guaranteed."""
        return controller_pose_to_root(position, orientation, np.asarray(self.mount_quat_wxyz))

    def __call__(self):
        snapshot = self.snapshot
        valid = snapshot.tracking_valid()
        engaged = update_clutch_state(
            self.clutch_active, snapshot.squeeze, tracking_valid=valid
        )
        if engaged != self.clutch_active:
            self.last_clutch_change = "engaged" if engaged else "released"
            self.clutch_active = engaged
            if not engaged:
                self.calibration = None
        if not engaged or not valid:
            # Dropping the calibration on release is what makes the next engage pick
            # up from wherever the arm actually is, so the operator can reposition
            # their hand without the arm following -- the clutch's whole purpose.
            self.calibration = None
            return None

        position_root, orientation_root = self._to_root(snapshot.position, snapshot.orientation)
        if self.calibration is None:
            tool_position, tool_rotation = self.measured_pose()
            self.calibration = make_calibration(
                position_root,
                orientation_root,
                np.asarray(tool_position, dtype=np.float64),
                _matrix_to_quat(np.asarray(tool_rotation, dtype=np.float64)),
            )
        target_position, target_orientation, _ = target_from_controller(
            self.calibration,
            position_root,
            orientation_root,
            position_scale=self.position_scale,
            rotation_scale=self.rotation_scale,
            workspace_radius=self.workspace_radius,
            full_orientation=self.full_orientation,
        )
        return target_position, quaternion_to_rotation(target_orientation)

    def rail_command(self, current: float, dt: float, *, speed: float, limits) -> float:
        """Left thumbstick X -> commanded rail position, velocity-style.

        The same ``integrate_rail_target`` the B601's gantry uses, and velocity
        rather than position for the same reason: releasing the stick holds the
        carriage where it is, matching how the released pose clutch latches the arm.
        """
        return integrate_rail_target(
            current,
            self.snapshot.rail_axis,
            dt=dt,
            max_speed=speed,
            deadzone=0.18,
            lower=float(limits[0]),
            upper=float(limits[1]),
        )


class Parol6VRGamepad:
    """Presents the controller's 8-wide gamepad interface, driven from the headset.

    The six motion channels stay **zero**: on this path the target comes from the
    absolute pose source, not from integrating a stick. Only the two channels the
    pose does not carry are filled -- the gripper and the rail -- so the controller's
    jaw handling, rail leash and idle latch all work unchanged rather than being
    reimplemented for VR.

    ``advance()`` is the whole interface ``Parol6GamepadController`` uses, which is
    what lets this stand in for ``RailGamepad`` with no changes on that side.
    """

    def __init__(self, snapshot: "Parol6VRSnapshot", *, rail_speed: float, deadzone: float = 0.18):
        self.snapshot = snapshot
        self.rail_speed = float(rail_speed)
        self.deadzone = float(deadzone)

    def advance(self) -> np.ndarray:
        from gamepad_ik import apply_deadzone

        # Analog trigger -> the binary toggle the controller expects. Se3Gamepad's
        # gripper channel is a toggle and the jaw code reads `< 0` as closed, so the
        # trigger is thresholded rather than interpolated. It must NOT be mapped
        # through vr_teleop_math.gripper_from_trigger, whose 0.07 m open position is
        # a B601 finger position and 4.7x this jaw's entire travel.
        grip = -1.0 if self.snapshot.trigger > 0.5 else 1.0
        rail = apply_deadzone(self.snapshot.rail_axis, self.deadzone) * self.rail_speed
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, grip, rail], dtype=np.float64)

    def reset(self) -> None:
        return None

    def close(self) -> None:
        return None


def _matrix_to_quat(rotation: np.ndarray) -> np.ndarray:
    """3x3 rotation -> wxyz quaternion, the convention ``vr_teleop_math`` uses."""
    m = np.asarray(rotation, dtype=np.float64)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = 0.5 / np.sqrt(trace + 1.0)
        return np.array(
            [0.25 / s, (m[2, 1] - m[1, 2]) * s, (m[0, 2] - m[2, 0]) * s, (m[1, 0] - m[0, 1]) * s]
        )
    i = int(np.argmax([m[0, 0], m[1, 1], m[2, 2]]))
    if i == 0:
        s = 2.0 * np.sqrt(max(1e-12, 1.0 + m[0, 0] - m[1, 1] - m[2, 2]))
        return np.array(
            [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
        )
    if i == 1:
        s = 2.0 * np.sqrt(max(1e-12, 1.0 + m[1, 1] - m[0, 0] - m[2, 2]))
        return np.array(
            [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
        )
    s = 2.0 * np.sqrt(max(1e-12, 1.0 + m[2, 2] - m[0, 0] - m[1, 1]))
    return np.array(
        [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    )


__all__ = [
    "DEFAULT_WORKSPACE_RADIUS_M",
    "MAX_POSE_AGE_S",
    "Parol6HeadSnapshot",
    "Parol6VRGamepad",
    "Parol6VRSnapshot",
    "Parol6VRSource",
]
