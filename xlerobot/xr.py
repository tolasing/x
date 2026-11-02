"""See the kitchen from the XLeRobot's head in the Quest, through Isaac Sim's own XR (CloudXR), and drive it
with upstream's VR control law. Isaac Sim's teleop reads the Quest's controllers and head in OpenXR STAGE
space; they are recentred on where you stand and handed to XLeVR's own message processing in exactly the
format its web page sends, so everything after that is the --vr path unchanged."""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from xlerobot.scene import BASE_LINK, ROBOT_PRIM, as_numpy, quat_to_matrix, yaw_matrix
from xlerobot.vr import import_xlevr

TELEOP_EXTENSION = "isaacsim.replicator.teleop"
# The Quest's CloudXR client, matched to the runtime bundled with Isaac Sim 6.0.1's teleop (isaacteleop
# 1.0.193). IsaacTeleop is now IsaacCapture: the old nvidia.github.io/IsaacTeleop/client/... is a 404.
CLIENT_URL = "https://nvidia.github.io/IsaacCapture/client/release-1.0.x/"
# What to pick on that page. VR, not its default AR: the kitchen, not your room. local-floor, not its
# default local: upstream's hand constants are heights above the floor, and local puts y = 0 at your eyes.
# The device profile sets the rest (Quest 3/3S: 2048x1792 per eye, 90 Hz, AV1, 150 Mbps). XR offsets must
# be 0: the recentre places you, and a stale offset left by an earlier session shifts every hand.
CLIENT_SETTINGS = "Immersive Mode = VR; Device Profile = your Quest; Reference Space = local-floor; XR Offset X/Y/Z = 0"
# Below this, the head pose's y cannot be a height above the floor: the client is in "local" space.
FLOOR_SPACE_MIN_EYE_HEIGHT_M = 0.5

# The view sits on the head camera, at zero pan and tilt: the URDF's head_camera_joint, which the
# importer merged into head_tilt_link as an Xform.
EYE_LINK = "head_tilt_link"
EYE_FRAME = "head_camera_link"
# Where the view sits off that camera, in base_link's frame (x forward, z up). "head" is the camera itself:
# any step back puts you inside the robot's head. "behind" is a chase view, as in a game: behind the
# robot and above its head, so both arms and the way it faces stay in sight, and it follows every move.
VIEW_OFFSETS_M = {"head": (0.0, 0.0, 0.0), "behind": (-1.5, 0.0, 0.5)}

# OpenXR -> Isaac Sim axes (x_iss = -z, y_iss = -x, z_iss = y), as isaacsim.replicator.teleop's
# coordinate_utils.OXR_TO_ISS_ROTATION; repeated here so this module imports without Kit.
OXR_TO_ISS = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
# What Kit's XR renderer does with the anchor: XrAnchorManager._sync hands XR Core the bare anchor
# pose, and the render then turns OpenXR forward (-z) to world +y, a quarter turn left of OXR_TO_ISS
# (forward +x), which XrAnchorManager._build_matrix assumes. Measured live: with the anchor yawed
# for OXR_TO_ISS, an operator recentred facing one way saw the robot to their right, facing right.
KIT_XR_YAW_OFFSET_RAD = math.pi / 2

# A Quest trigger or grip counts as pressed past half travel. vr_app.js sends 1/0 from A-Frame's
# triggerdown, whose threshold is the browser's; upstream then thresholds that at 0.5 itself.
ASSUMED_PRESSED_VALUE = 0.5
# ControllerState's buttons: A/X, B/Y and the stick click.
BUTTON_NAMES = ("primary", "secondary", "stick_click")


class RecentreGesture:
    """Both grips squeezed together recentres. Not A: in the first live session only the triggers and
    grips ever reached the sim, never A, B or a stick click, though the operator pressed A. Upstream's
    law reads the triggers and sticks and leaves the grips unused (vr_ws_server.py's grip logic is
    commented out), and one hand squeezing alone does nothing, so it does not fire by accident."""

    def __init__(self) -> None:
        self._held = False

    def update(self, controllers: dict[str, ControllerState | None]) -> bool:
        """True on the frame both grips become squeezed."""
        held = all(s is not None and s.squeeze > ASSUMED_PRESSED_VALUE for s in controllers.values())
        fired = held and not self._held
        self._held = held
        return fired


@dataclass(frozen=True)
class ControllerState:
    """One controller, copied out of an isaacteleop snapshot (OpenXR STAGE space, quaternions xyzw)."""

    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float]
    trigger: float
    squeeze: float
    stick: tuple[float, float]
    primary: bool
    secondary: bool
    stick_click: bool

    @classmethod
    def from_snapshot(cls, snapshot) -> ControllerState | None:
        # The GRIP pose: A-Frame 1.7.1's tracked-controls reads frame.getPose(controller.gripSpace, ...)
        # and vr_app.js sends that object's position and quaternion.
        if snapshot is None or not snapshot.grip_pose.is_valid:
            return None
        pose, inputs = snapshot.grip_pose.pose, snapshot.inputs
        p, o = pose.position, pose.orientation
        return cls(
            position=(p.x, p.y, p.z),
            orientation=(o.x, o.y, o.z, o.w),
            trigger=float(inputs.trigger_value),
            squeeze=float(inputs.squeeze_value),
            stick=(float(inputs.thumbstick_x), float(inputs.thumbstick_y)),
            primary=bool(inputs.primary_click),
            secondary=bool(inputs.secondary_click),
            stick_click=bool(inputs.thumbstick_click),
        )


def head_pose(snapshot) -> tuple[tuple[float, float, float], tuple[float, float, float, float]] | None:
    if snapshot is None or not snapshot.is_valid or snapshot.pose is None:
        return None
    p, o = snapshot.pose.position, snapshot.pose.orientation
    return (p.x, p.y, p.z), (o.x, o.y, o.z, o.w)


@dataclass(frozen=True)
class Recentre:
    """Where the operator stood and faced, in STAGE space, when the view was last centred. It stands in
    for WebXR's local-floor, which upstream's constants assume: origin on the floor under the head, -Z
    the way the head faced. STAGE is read off isaacteleop's oxr module: create_reference_space() asks
    for XR_REFERENCE_SPACE_TYPE_STAGE, so y is already height above the floor, but x/z are relative to
    the play area's centre and its -Z is the boundary's, not yours."""

    head: tuple[float, float, float]
    yaw: float  # about +Y; 0 faces stage -Z

    @classmethod
    def from_head(cls, position, orientation_xyzw) -> Recentre:
        forward = Rotation.from_quat(orientation_xyzw).apply([0.0, 0.0, -1.0])
        return cls(tuple(float(v) for v in position), math.atan2(-forward[0], -forward[2]))

    def to_local(self, position, orientation_xyzw) -> tuple[np.ndarray, np.ndarray]:
        undo = Rotation.from_rotvec([0.0, -self.yaw, 0.0])
        offset = np.asarray(position, dtype=np.float64) - np.array([self.head[0], 0.0, self.head[2]])
        return undo.apply(offset), (undo * Rotation.from_quat(orientation_xyzw)).as_quat()


def page_message(controllers: dict[str, ControllerState | None], recentre: Recentre) -> dict:
    """What XLeVR's vr_app.js would send for these controllers had the Quest's browser seen them."""
    message = {}
    for side, state in controllers.items():
        if state is None:
            continue
        position, quaternion = recentre.to_local(state.position, state.orientation)
        # three.js's default Euler order is intrinsic XYZ; upstream only reads it with no quaternion.
        euler = Rotation.from_quat(quaternion).as_euler("XYZ", degrees=True)
        message[f"{side}Controller"] = {
            "hand": side,
            "position": dict(zip("xyz", (float(v) for v in position))),
            "rotation": dict(zip("xyz", (float(v) for v in euler))),
            "quaternion": dict(zip("xyzw", (float(v) for v in quaternion))),
            "gripActive": state.squeeze > ASSUMED_PRESSED_VALUE,
            "trigger": 1 if state.trigger > ASSUMED_PRESSED_VALUE else 0,
            # WebXR's xr-standard gamepad reports stick-forward as -1 (vr_app.js sends axes[3] as is);
            # OpenXR's thumbstick/y reports it as +1.
            "thumbstick": {"x": state.stick[0], "y": -state.stick[1]},
            "buttons": {
                "a": state.primary,
                "b": state.secondary,
                "squeeze": state.squeeze > ASSUMED_PRESSED_VALUE,
                "thumbstick": state.stick_click,
                "menu": False,
            },
        }
    return message


class XLeVRFeed:
    """Upstream's VRWebSocketServer with no socket: page messages go straight into its own
    process_controller_data, and the latest ControlGoal per side comes back, as XLeVRServer keeps it.
    A fresh feed per recentre, because upstream fixes each wrist's zero on the first message it sees."""

    def __init__(self) -> None:
        config_cls, server_cls, _ = import_xlevr()
        self._loop = asyncio.new_event_loop()
        self._queue: asyncio.Queue = asyncio.Queue()
        self._server = server_cls(self._queue, config_cls())
        self._goals: dict[str, object] = {"left": None, "right": None}

    def push(self, message: dict) -> dict[str, object]:
        if message:
            self._loop.run_until_complete(self._server.process_controller_data(message))
        while not self._queue.empty():
            goal = self._queue.get_nowait()
            if goal.arm in self._goals:
                self._goals[goal.arm] = goal
        return dict(self._goals)

    def close(self) -> None:
        self._loop.close()


def anchor_pose(
    base_position, base_yaw: float, eye_in_base, recentre: Recentre
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """The XR anchor that puts the operator's head, as it was at the recentre, on ``eye_in_base`` (the
    view point in base_link's frame), facing the way the robot faces. The render maps a STAGE point p to
    ``anchor + Rz(view_yaw) @ OXR_TO_ISS @ p``, where view_yaw is the anchor's yaw plus
    KIT_XR_YAW_OFFSET_RAD; a head facing stage yaw psi faces Isaac yaw psi after OXR_TO_ISS, so the
    view's yaw is the base's minus psi."""
    eye = np.asarray(base_position, dtype=np.float64) + yaw_matrix(base_yaw) @ np.asarray(eye_in_base)
    view_yaw = base_yaw - recentre.yaw
    position = eye - yaw_matrix(view_yaw) @ OXR_TO_ISS @ np.asarray(recentre.head)
    anchor_yaw = view_yaw - KIT_XR_YAW_OFFSET_RAD
    return position, (0.0, 0.0, math.sin(anchor_yaw / 2.0), math.cos(anchor_yaw / 2.0))


class RobotEye:
    """The base's pose and the head camera's fixed offset in it, read off PhysX. Build before world.reset()."""

    def __init__(self, stage, robot_prim: str = ROBOT_PRIM) -> None:
        from isaacsim.core.experimental.prims import RigidPrim
        from pxr import UsdGeom

        frame = stage.GetPrimAtPath(f"{robot_prim}/{EYE_LINK}/{EYE_FRAME}")
        if not frame.IsValid():
            raise RuntimeError(f"{EYE_LINK}/{EYE_FRAME} is not on the composed stage")
        matrix = np.array(UsdGeom.Xformable(frame).GetLocalTransformation(), dtype=np.float64)
        self._local = matrix[3, :3]  # USD matrices are row-vector: translation is row 3
        self._base = RigidPrim(f"{robot_prim}/{BASE_LINK}", reset_xform_op_properties=False)
        self._head = RigidPrim(f"{robot_prim}/{EYE_LINK}", reset_xform_op_properties=False)
        self.offset: np.ndarray | None = None

    @staticmethod
    def _pose(prim) -> tuple[np.ndarray, np.ndarray]:
        positions, orientations = prim.get_world_poses()
        return as_numpy(positions)[0].copy(), quat_to_matrix(as_numpy(orientations)[0])

    def base(self) -> tuple[np.ndarray, float]:
        position, rotation = self._pose(self._base)
        return position, math.atan2(rotation[1, 0], rotation[0, 0])

    def measure(self) -> np.ndarray:
        """The camera in base_link's frame, now. Call once, with the head at zero pan and tilt."""
        head, head_rotation = self._pose(self._head)
        base, base_rotation = self._pose(self._base)
        self.offset = base_rotation.T @ (head + head_rotation @ self._local - base)
        return self.offset

    def world(self) -> np.ndarray:
        position, yaw = self.base()
        return position + yaw_matrix(yaw) @ self.offset


class XrSession:
    """Isaac Sim's teleop session, used for two things only: the Quest's raw controllers and head, and
    the XR anchor, which this places itself every tick. No tracking-space prim, no IK, no markers."""

    def __init__(self) -> None:
        from isaacsim.replicator.teleop import TeleopManager

        self.manager = TeleopManager()
        self.manager.disable_tracking_space()
        self.controllers: dict[str, ControllerState | None] = {"left": None, "right": None}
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

        # No public setter; _cmd_connect forwards exactly this attribute to connect().
        self.manager._on_status_changed = on_status
        ok, message = self.manager.execute_command(TeleopCommand.CONNECT)
        if ok:
            if self.manager.xr_anchor is None:
                return False, "connected, but Isaac Sim created no XR anchor"
            self.manager.xr_anchor.set_rotation_mode(AnchorRotationMode.FIXED)
        return ok, message

    @staticmethod
    def start_display(quality: str, resolution: float) -> None:
        """What the XR panel's Start does: enable the "vr" profile, at this render preset and resolution
        multiplier (the profile's own settings, as omni.kit.xr.core's VR test case sets them)."""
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
