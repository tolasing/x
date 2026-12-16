"""Quest hands and sticks -> Kosha over Isaac Sim's own XR (CloudXR). Pure Python except XrSession.

Source: tolasing/x, branch `xlerobot`, `xlerobot/xr.py` (Isaac Sim 6.0.1, isaacteleop 1.0.193), by way of a 6-DOF arm
port to this image's Isaac Sim 6.2.0 (`isaacsim.replicator.teleop` 0.5.0, isaacteleop 1.4.145). Both keep the same
split between what the render and the controller matrix assume (KIT_XR_YAW_OFFSET_RAD below). What is kept:
- Isaac Sim's teleop is used only for the raw controllers and head, and for the XR anchor, which this places itself
  every tick (FIXED rotation mode). No NVIDIA retargeter, no tracking-space prim, no markers.
- Recentring: the first head pose centres you, and **squeezing both grips together** recentres. The first pose is
  often taken with the headset still on the table, and every crossed or mirrored arm seen live came from that.
- The view: your head, as it was at the recentre, goes to a point off the robot's head camera, facing robot-forward.
- Each hand moves its grasp point *relative* to where both were at the recentre: hand travel (and turn) in the
  recentred frame becomes grasp travel (and turn) in the arm base frame, solved by kosha/ik.py. Relative following
  cannot cross the arms, whatever the shoulder offsets.

New for Kosha: the thumbsticks and A/B/X/Y in ControllerState (OpenXR: stick up and right are +1), and the anchor
is placed off the base every tick, so the view drives with the robot.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

SIDES = ("left", "right")

# OpenXR -> Isaac Sim axes (x_iss = -z, y_iss = -x, z_iss = y), as isaacsim.replicator.teleop's
# coordinate_utils.OXR_TO_ISS_ROTATION; repeated here so this module imports without Kit.
OXR_TO_ISS = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
# What Kit's XR renderer does with the anchor: XrAnchorManager._sync hands XR Core the bare anchor pose, and the render
# then turns OpenXR forward (-z) to world +y, a quarter turn left of OXR_TO_ISS (forward +x), which
# XrAnchorManager._build_matrix assumes. Measured live on the XLeRobot; the same split is in Isaac Sim 6.2's
# xr_anchor_manager.py (_sync vs _build_matrix) and in Isaac Lab 3.0's xr_anchor_utils.py.
KIT_XR_YAW_OFFSET_RAD = math.pi / 2


def yaw_matrix(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class ControllerState:
    """One controller, copied out of an isaacteleop snapshot (OpenXR STAGE space, quaternions xyzw)."""

    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float]
    trigger: float
    squeeze: float
    thumbstick_x: float = 0.0  # right +
    thumbstick_y: float = 0.0  # pushed forward +
    primary: bool = False  # A (right) / X (left)
    secondary: bool = False  # B (right) / Y (left)

    @classmethod
    def from_snapshot(cls, snapshot) -> ControllerState | None:
        # The GRIP pose, as WebXR's gripSpace.
        if snapshot is None or not snapshot.grip_pose.is_valid:
            return None
        pose, inputs = snapshot.grip_pose.pose, snapshot.inputs
        p, o = pose.position, pose.orientation
        return cls(
            (p.x, p.y, p.z),
            (o.x, o.y, o.z, o.w),
            float(inputs.trigger_value),
            float(inputs.squeeze_value),
            float(inputs.thumbstick_x),
            float(inputs.thumbstick_y),
            bool(inputs.primary_click),
            bool(inputs.secondary_click),
        )


def head_pose(snapshot):
    if snapshot is None or not snapshot.is_valid or snapshot.pose is None:
        return None
    p, o = snapshot.pose.position, snapshot.pose.orientation
    return (p.x, p.y, p.z), (o.x, o.y, o.z, o.w)


class RecentreGesture:
    """Both grips squeezed together recentres; one alone does nothing, so it does not fire by accident."""

    def __init__(self, pressed: float) -> None:
        self._pressed = pressed
        self._held = False

    def update(self, controllers: dict[str, ControllerState | None]) -> bool:
        held = all(s is not None and s.squeeze > self._pressed for s in controllers.values())
        fired = held and not self._held
        self._held = held
        return fired


@dataclass(frozen=True)
class Recentre:
    """Where the operator stood and faced, in STAGE space, at the last recentre: origin on the floor under the head,
    -Z the way the head faced (WebXR's local-floor, which STAGE is not: its x/z are the play area's)."""

    head: tuple[float, float, float]
    yaw: float  # about +Y; 0 faces stage -Z

    @classmethod
    def from_head(cls, position, orientation_xyzw) -> Recentre:
        forward = Rotation.from_quat(orientation_xyzw).apply([0.0, 0.0, -1.0])
        return cls(tuple(float(v) for v in position), math.atan2(-forward[0], -forward[2]))

    def to_local(self, position, orientation_xyzw) -> tuple[np.ndarray, Rotation]:
        """A STAGE pose in the recentred frame (x right, y up, z back)."""
        undo = Rotation.from_rotvec([0.0, -self.yaw, 0.0])
        offset = np.asarray(position, dtype=np.float64) - np.array([self.head[0], 0.0, self.head[2]])
        return undo.apply(offset), undo * Rotation.from_quat(orientation_xyzw)


def anchor_pose(base_position, base_yaw: float, eye_in_base, recentre: Recentre):
    """The XR anchor that puts the operator's head, as it was at the recentre, on ``eye_in_base`` (the view point in
    base_link's frame), facing the way the robot faces. The render maps a STAGE point p to
    ``anchor + Rz(anchor_yaw + KIT_XR_YAW_OFFSET_RAD) @ OXR_TO_ISS @ p``. (XLeRobot's anchor_pose, unchanged.)"""
    eye = np.asarray(base_position, dtype=np.float64) + yaw_matrix(base_yaw) @ np.asarray(eye_in_base)
    view_yaw = base_yaw - recentre.yaw
    position = eye - yaw_matrix(view_yaw) @ OXR_TO_ISS @ np.asarray(recentre.head)
    anchor_yaw = view_yaw - KIT_XR_YAW_OFFSET_RAD
    return position, (0.0, 0.0, math.sin(anchor_yaw / 2.0), math.cos(anchor_yaw / 2.0))


class HandFollow:
    """One arm's grasp target from one hand, relative to both at the recentre, in the arm base frame.

    Kosha's arm bases are not rotated off base_link (kosha/robot.py `{side}_mount`), so a direction in the recentred
    frame maps to the arm base frame by OXR_TO_ISS alone: back (+z) -> -x, right (+x) -> -y, up -> +z."""

    def __init__(
        self,
        hand_position,
        hand_rotation: Rotation,
        grasp_position,
        grasp_rotation: np.ndarray,
        scale: float,
        track_rotation: bool,
        max_jump_m: float,
        reference_rotation: np.ndarray | None = None,
        reference_position=None,
        ramp_ticks: int = 0,
    ) -> None:
        """``reference_rotation`` / ``reference_position``: the grasp pose the hand's pose now maps to (default: the
        gripper's own, which is purely relative following). The gripper moves from where it is onto it over
        ``ramp_ticks`` updates."""
        self._p0 = np.asarray(hand_position, dtype=np.float64)
        self._r0 = OXR_TO_ISS @ hand_rotation.as_matrix() @ OXR_TO_ISS.T
        self._start_p = np.asarray(grasp_position, dtype=np.float64)
        self._g0 = np.asarray(grasp_position if reference_position is None else reference_position, dtype=np.float64)
        self._start = Rotation.from_matrix(np.asarray(grasp_rotation, dtype=np.float64))
        self._gr0 = np.asarray(grasp_rotation if reference_rotation is None else reference_rotation, dtype=np.float64)
        self._ramp, self._ticks = max(int(ramp_ticks), 0), 0
        self._scale, self._track_rotation, self._max_jump = scale, track_rotation, max_jump_m
        self._last = self._p0.copy()
        self.target = (self._start_p.copy(), self._start.as_matrix())

    def update(self, hand_position, hand_rotation: Rotation) -> tuple[np.ndarray, np.ndarray]:
        p = np.asarray(hand_position, dtype=np.float64)
        if np.linalg.norm(p - self._last) > self._max_jump:  # tracking loss: hold, and follow from here on
            self._p0 += p - self._last
        self._last = p
        position = self._g0 + self._scale * (OXR_TO_ISS @ (p - self._p0))
        rotation = self._gr0
        if self._track_rotation:
            r = OXR_TO_ISS @ hand_rotation.as_matrix() @ OXR_TO_ISS.T
            rotation = (r @ self._r0.T) @ self._gr0  # the hand's turn since the recentre, in the robot frame
        self._ticks += 1
        if self._ticks < self._ramp:  # ease off the gripper's own pose onto the hand's, no snap
            a = self._ticks / self._ramp
            delta = Rotation.from_matrix(rotation) * self._start.inv()
            rotation = (Rotation.from_rotvec(a * delta.as_rotvec()) * self._start).as_matrix()
            position = self._start_p + a * (position - self._start_p)
        self.target = (position, rotation)
        return self.target

    def hand_for(self, position, rotation: np.ndarray) -> tuple[np.ndarray, Rotation]:
        """The inverse of ``update`` once the ramp is over: the hand pose (recentred frame) that asks for this grasp
        pose. For scripted operators (kosha_xr_teleop.py --check)."""
        p = self._p0 + OXR_TO_ISS.T @ (np.asarray(position, dtype=np.float64) - self._g0) / self._scale
        r = np.asarray(rotation, dtype=np.float64) @ self._gr0.T @ self._r0 if self._track_rotation else self._r0
        return p, Rotation.from_matrix(OXR_TO_ISS.T @ r @ OXR_TO_ISS)


class XrSession:
    """Isaac Sim's teleop session, for the Quest's raw controllers and head and the XR anchor only."""

    def __init__(self) -> None:
        from isaacsim.replicator.teleop import TeleopManager

        self.manager = TeleopManager()
        self.manager.disable_tracking_space()
        self.controllers: dict[str, ControllerState | None] = {s: None for s in SIDES}
        self.head = None
        self.manager.add_controller_inputs_observer(self._on_controllers)
        self.manager.add_head_observer(self._on_head)

    def _on_controllers(self, left, right) -> None:
        # Copied out at once: the snapshots belong to isaacteleop's session.
        self.controllers = {"left": ControllerState.from_snapshot(left), "right": ControllerState.from_snapshot(right)}

    def _on_head(self, head) -> None:
        self.head = head_pose(head)

    def connect(self, on_status) -> tuple[bool, str]:
        from isaacsim.replicator.teleop import TeleopCommand
        from isaacsim.replicator.teleop.xr_anchor_manager import AnchorRotationMode

        self.manager.set_on_status_changed(on_status)
        ok, message = self.manager.execute_command(TeleopCommand.CONNECT)
        if ok:
            if self.manager.xr_anchor is None:
                return False, "connected, but Isaac Sim created no XR anchor"
            self.manager.xr_anchor.set_rotation_mode(AnchorRotationMode.FIXED)
        return ok, message

    @staticmethod
    def start_display(quality: str, resolution: float) -> None:
        """What the XR panel's Start does: enable the "vr" profile at this preset and resolution multiplier."""
        import carb.settings
        from omni.kit.xr.core import XRCore

        settings = carb.settings.get_settings()
        settings.set("/persistent/xr/profile/vr/renderQuality", quality)
        settings.set("/persistent/xr/profile/vr/render/resolutionMultiplier", float(resolution))
        XRCore.request_enable_profile("vr")

    def place(self, position, orientation_xyzw) -> None:
        anchor = self.manager.xr_anchor
        anchor.set_anchor_rot(tuple(float(v) for v in orientation_xyzw))
        anchor.set_anchor_pos(tuple(float(v) for v in position))
