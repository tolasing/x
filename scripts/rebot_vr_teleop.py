"""Meta Quest/OpenXR teleoperation for the reBot B601.

The installed Isaac Sim ``replicator.teleop`` extension owns the OpenXR
session and provides controller snapshots. This entrypoint deliberately keeps
the B601 control path separate from the gamepad script: the right Quest grip
pose drives base-frame XYZ plus orientation (yaw only by default, or full
roll+pitch+yaw with ``--full-orientation``) through a multi-iteration
Levenberg-Marquardt IK solve.

Launch with the XR experience (a headset and CloudXR runtime are required for
CloudXR live mode)::

    /isaac-sim/python.sh scripts/rebot_vr_teleop.py --bare --cloudxr

Use ``--desktop`` only when a local Kit viewport is useful for debugging;
the live path is XR-only by default.

For a scene/IK smoke check without OpenXR hardware::

    /isaac-sim/python.sh scripts/rebot_vr_teleop.py --bare --headless --no-render

For a robot-only VR test (no kitchen scene)::

    /isaac-sim/python.sh scripts/rebot_vr_teleop.py --bare --cloudxr
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from isaacsim import SimulationApp

from vr_teleop_math import parse_export_env

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCENE = REPO_ROOT / "assets" / "kitchen_scene.usd"
ROBOT_ROOT = "/CounterWithSink/reBot_B601_DM"
ARTICULATION_ROOT = f"{ROBOT_ROOT}/Geometry/base_link"
ARM_DOFS = [f"joint{i}" for i in range(1, 7)]
GRIPPER_DOFS = ["gripper_joint1", "gripper_joint2"]

# Default XR view anchors, front-right-diagonal-looking-down at the robot.
# The bare stage references the B601 asset directly at the world origin, so
# a near-ground-level eye height works there. The kitchen scene's B601 sits
# on top of an authored counter (measured world translation of
# ROBOT_ROOT ~= (0.0, 0.66, 0.93), i.e. roughly counter height) -- reusing
# the bare-stage eye height put the viewer's eyes below the counter surface
# (hard to see the table, needed to look up instead of down at it). These
# defaults are only used when --xr-eye-position/--xr-look-at are not passed
# explicitly.
BARE_XR_EYE_POSITION = (0.70, 0.70, 0.50)
BARE_XR_LOOK_AT = (0.00, 0.00, 0.25)
KITCHEN_XR_EYE_POSITION = (0.70, 1.36, 1.55)
KITCHEN_XR_LOOK_AT = (0.00, 0.66, 1.00)

POSITION_DRIVE_GAINS = {
    "joint1": (300.0, 30.0),
    "joint2": (600.0, 50.0),
    "joint3": (400.0, 35.0),
    "joint4": (100.0, 12.0),
    "joint5": (60.0, 8.0),
    "joint6": (40.0, 5.0),
    "gripper_joint1": (500.0, 20.0),
    "gripper_joint2": (500.0, 20.0),
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument(
        "--bare",
        action="store_true",
        help="Load only the official B601 robot asset into a minimal empty stage (ignore --scene)",
    )
    parser.add_argument(
        "--xr-anchor-position",
        nargs=3,
        type=float,
        default=None,
        metavar=("X", "Y", "Z"),
        help="DEPRECATED: fixed XR anchor position, bypassing live headset camera calibration",
    )
    parser.add_argument(
        "--xr-eye-position",
        nargs=3,
        type=float,
        default=None,
        metavar=("X", "Y", "Z"),
        help=(
            "Desired virtual eye position after live headset calibration. Defaults to "
            f"{BARE_XR_EYE_POSITION} for --bare or {KITCHEN_XR_EYE_POSITION} for the "
            "kitchen scene (world Z is above the counter, looking down at it)"
        ),
    )
    parser.add_argument(
        "--xr-look-at",
        nargs=3,
        type=float,
        default=None,
        metavar=("X", "Y", "Z"),
        help=(
            "World point faced by the yaw-only calibrated XR view. Defaults to "
            f"{BARE_XR_LOOK_AT} for --bare or {KITCHEN_XR_LOOK_AT} for the kitchen scene"
        ),
    )
    parser.add_argument(
        "--desktop",
        action="store_false",
        dest="headless",
        help="Show the local Kit viewport while streaming XR (debugging only)",
    )
    parser.add_argument("--headless", action="store_true", dest="headless", help=argparse.SUPPRESS)
    parser.set_defaults(headless=True)
    parser.add_argument(
        "--cloudxr",
        action="store_true",
        help="Load the CloudXR environment file before Isaac Sim starts",
    )
    parser.add_argument(
        "--cloudxr-install-dir",
        type=Path,
        default=Path("~/.cloudxr").expanduser(),
        metavar="PATH",
        help="CloudXR install directory used to locate run/cloudxr.env",
    )
    parser.add_argument(
        "--cloudxr-env",
        type=Path,
        default=None,
        metavar="PATH",
        help="Explicit CloudXR env file (default: PATH/run/cloudxr.env)",
    )
    parser.add_argument("--no-render", action="store_true", help="Disable viewport rendering during the check")
    parser.add_argument("--render-every", type=int, default=1, metavar="N")
    parser.add_argument("--control-every", type=int, default=1, metavar="N")
    parser.add_argument("--refresh-every", type=int, default=1, metavar="N")
    parser.add_argument("--position-scale", type=float, default=1.0, metavar="SCALE")
    parser.add_argument(
        "--rotation-scale",
        type=float,
        default=1.0,
        metavar="SCALE",
        help=(
            "Scale the tracked wrist rotation (yaw only by default, calibrated "
            "EEF roll/pitch stay fixed; scales the full rotation angle with "
            "--full-orientation)"
        ),
    )
    parser.add_argument(
        "--full-orientation",
        action="store_true",
        help=(
            "Track the grip's full rotation (roll+pitch+yaw) instead of the default "
            "yaw-only mode. Yaw-only exists to prevent wrist roll/pitch from coupling "
            "into unwanted arm motion; only enable this if you specifically want full "
            "3-DOF wrist orientation control"
        ),
    )
    parser.add_argument("--workspace-radius", type=float, default=0.45, metavar="M")
    parser.add_argument(
        "--grip-engage",
        type=float,
        default=0.55,
        metavar="VALUE",
        help="Right squeeze value that engages the EEF motion clutch",
    )
    parser.add_argument(
        "--grip-release",
        type=float,
        default=0.45,
        metavar="VALUE",
        help="Right squeeze value that releases the EEF motion clutch",
    )
    parser.add_argument(
        "--translation-deadband",
        type=float,
        default=0.0015,
        metavar="M",
        help="Ignore controller translation shorter than this distance from the clutch origin",
    )
    parser.add_argument(
        "--rotation-deadband-deg",
        type=float,
        default=0.5,
        metavar="DEG",
        help="Ignore tracked wrist rotation changes shorter than this angle",
    )
    parser.add_argument(
        "--stale-timeout",
        type=float,
        default=0.25,
        metavar="SEC",
        help="Hold the current arm pose after this long without a valid right-controller pose",
    )
    parser.add_argument(
        "--calibration-timeout",
        type=float,
        default=30.0,
        metavar="SEC",
        help="Wait this long for the right Quest controller at startup",
    )
    parser.add_argument("--debug-input", action="store_true", help="Print VR pose/input status once per second")
    parser.add_argument(
        "--wrist-test",
        action="store_true",
        help=(
            "Headless-only: after the usual --bare smoke checks, drive the clutch with a "
            "scripted synthetic wrist-yaw sequence (no real OpenXR/CloudXR) and print full "
            "per-step diagnostics, to reproduce/diagnose live-session behavior offline"
        ),
    )
    return parser.parse_args()


ARGS = _parse_args()
if ARGS.xr_eye_position is None:
    ARGS.xr_eye_position = BARE_XR_EYE_POSITION if ARGS.bare else KITCHEN_XR_EYE_POSITION
if ARGS.xr_look_at is None:
    ARGS.xr_look_at = BARE_XR_LOOK_AT if ARGS.bare else KITCHEN_XR_LOOK_AT


def _source_cloudxr_env() -> None:
    """Apply the env file generated by ``python -m isaacteleop.cloudxr``.

    Isaac Sim reads ``XR_RUNTIME_JSON`` while the OpenXR extension is being
    initialized, so this must happen before ``SimulationApp`` is constructed.
    """
    env_path = ARGS.cloudxr_env or ARGS.cloudxr_install_dir / "run" / "cloudxr.env"
    if env_path.is_file():
        values = parse_export_env(env_path.read_text(encoding="utf-8"))
        os.environ.update(values)
        print(f"[rebot_vr] sourced CloudXR environment: {env_path}", flush=True)
    elif os.environ.get("XR_RUNTIME_JSON") and os.environ.get("NV_CXR_RUNTIME_DIR"):
        print("[rebot_vr] CloudXR environment already present in the process", flush=True)
    else:
        raise RuntimeError(
            f"CloudXR env file not found: {env_path}. Start CloudXR first with "
            "/isaac-sim/python.sh -m isaacteleop.cloudxr, then rerun this command."
        )

    runtime_json = os.environ.get("XR_RUNTIME_JSON", "")
    runtime_dir = os.environ.get("NV_CXR_RUNTIME_DIR", "")
    if not runtime_json or not Path(runtime_json).is_file():
        raise RuntimeError(
            "CloudXR environment is missing a valid XR_RUNTIME_JSON; restart CloudXR and "
            "rerun the XR entrypoint."
        )
    if not runtime_dir or not (Path(runtime_dir) / "ipc_cloudxr").exists():
        raise RuntimeError(
            "CloudXR runtime socket is unavailable at "
            f"{Path(runtime_dir) / 'ipc_cloudxr' if runtime_dir else '<unset>'}; "
            "start CloudXR and wait for its runtime before launching Isaac Sim."
        )


if ARGS.cloudxr:
    _source_cloudxr_env()


simulation_app = SimulationApp(
    {
        "headless": ARGS.headless,
        # XR stereo submission is owned by the VR experience.  Keep the
        # renderer on its normal Vulkan path; MinimalRendering is suitable for
        # the desktop gamepad loop but can leave the XR compositor unbound.
        "renderer": "RaytracedLighting",
        "width": 960,
        "height": 540,
        "multi_gpu": False,
        "limit_cpu_threads": 8,
    },
    experience="/isaac-sim/apps/isaacsim.exp.base.xr.vr.kit",
)

import carb  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.usd  # noqa: E402
from gamepad_ik import (  # noqa: E402
    levenberg_marquardt_ik_step,
    quat_error_rotvec,
    quat_from_rotvec,
    quat_normalize,
)
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
from isaacsim.replicator.teleop import CoordinateSystem, TeleopCommand, TeleopManager  # noqa: E402
from launch_rebot_b601 import ensure_robot_asset  # noqa: E402
from pxr import Gf, Sdf, UsdLux, UsdPhysics  # noqa: E402
from vr_teleop_math import (  # noqa: E402
    VRCalibration,
    apply_pose_deadbands,
    compute_xr_anchor,
    decoupled_pose_error,
    gripper_from_trigger,
    make_calibration,
    openxr_pose_to_base,
    pose_in_root_frame,
    quaternion_to_rotation,
    root_frame_jacobian,
    select_valid_grip_pose,
    target_from_controller,
    tracking_is_fresh,
    update_clutch_state,
)


class PhysXArticulationJacobian:
    """PhysX EEF Jacobian and pose expressed in the fixed B601 root frame."""

    def __init__(self, robot: Articulation) -> None:
        self.robot = robot
        link_names = list(robot.link_names)
        if "gripper_link" not in link_names:
            raise RuntimeError(f"B601 articulation has no gripper_link: {link_names}")
        self.ee_link_index = int(robot.get_link_indices("gripper_link").numpy().item())
        if self.ee_link_index <= 0:
            raise RuntimeError(f"Invalid gripper_link index: {self.ee_link_index}")
        self.jacobian_body_index = -1
        self.arm_column_start = -1
        self.fixed_base: bool | None = None
        self.base_prim = RigidPrim(ARTICULATION_ROOT, reset_xform_op_properties=False)
        self.ee_prim = RigidPrim(
            robot.link_paths[0][self.ee_link_index],
            reset_xform_op_properties=False,
        )
        self.last_min_singular_value = 0.0

    def evaluate(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        base_positions, base_orientations = self.base_prim.get_world_poses()
        ee_positions, ee_orientations = self.ee_prim.get_world_poses()
        base_position_world = np.asarray(base_positions.numpy()[0], dtype=np.float64)
        base_orientation_world = quat_normalize(np.asarray(base_orientations.numpy()[0], dtype=np.float64))
        ee_position_world = np.asarray(ee_positions.numpy()[0], dtype=np.float64)
        ee_orientation_world = quat_normalize(np.asarray(ee_orientations.numpy()[0], dtype=np.float64))

        jacobians = np.asarray(self.robot.get_jacobian_matrices().numpy(), dtype=np.float64)
        if jacobians.ndim != 4:
            raise RuntimeError(
                "Unexpected PhysX articulation Jacobian shape "
                f"{jacobians.shape} for gripper link index {self.ee_link_index}"
            )
        num_dofs = len(self.robot.dof_names)
        if jacobians.shape[-1] == num_dofs:
            self.fixed_base = True
            self.jacobian_body_index = self.ee_link_index - 1
            self.arm_column_start = 0
        elif jacobians.shape[-1] == num_dofs + 6:
            self.fixed_base = False
            self.jacobian_body_index = self.ee_link_index
            self.arm_column_start = 6
        else:
            raise RuntimeError(
                f"Cannot classify B601 Jacobian shape {jacobians.shape}; num_dofs={num_dofs}"
            )
        if self.jacobian_body_index >= jacobians.shape[1]:
            raise RuntimeError(
                f"gripper_link Jacobian row {self.jacobian_body_index} is outside {jacobians.shape}"
            )
        arm_column_stop = self.arm_column_start + len(ARM_DOFS)
        world_jacobian = jacobians[
            0,
            self.jacobian_body_index,
            :,
            self.arm_column_start : arm_column_stop,
        ]
        base_rotation = quaternion_to_rotation(base_orientation_world)
        jacobian = root_frame_jacobian(world_jacobian, base_rotation)
        position, orientation = pose_in_root_frame(
            base_position_world,
            base_orientation_world,
            ee_position_world,
            ee_orientation_world,
        )
        if jacobian.shape != (6, len(ARM_DOFS)) or not np.isfinite(jacobian).all():
            raise RuntimeError(f"Invalid B601 PhysX Jacobian: shape={jacobian.shape}")
        singular_values = np.linalg.svd(jacobian, compute_uv=False)
        self.last_min_singular_value = float(singular_values[-1])
        if not np.isfinite(self.last_min_singular_value):
            raise RuntimeError("B601 PhysX Jacobian has a non-finite singular value")
        return position, orientation, jacobian, self.last_min_singular_value


@dataclass
class VRControllerSnapshot:
    """Latest right-controller pose and trigger state from TeleopManager."""

    raw_position: np.ndarray | None = None
    raw_orientation_xyzw: np.ndarray | None = None
    position: np.ndarray | None = None
    orientation: np.ndarray | None = None
    trigger: float = 0.0
    squeeze: float = 0.0
    last_valid_time: float | None = None
    reset_pressed: bool = False
    _previous_reset: bool = False
    callback_count: int = 0
    right_seen_count: int = 0
    aim_valid_count: int = 0
    grip_valid_count: int = 0
    pose_source: str = "none"
    last_tracking_state: str = "waiting for controller snapshot"

    @staticmethod
    def _read_pose(
        controller: object | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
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
        raw_position = np.array([float(position.x), float(position.y), float(position.z)], dtype=np.float64)
        raw_orientation = np.array(
            [float(orientation.x), float(orientation.y), float(orientation.z), float(orientation.w)],
            dtype=np.float64,
        )
        converted_position, converted_orientation = openxr_pose_to_base(raw_position, raw_orientation)
        return raw_position, raw_orientation, converted_position, converted_orientation

    def update(self, left_controller: object | None, right_controller: object | None) -> None:
        now = time.monotonic()
        self.callback_count += 1
        if right_controller is None:
            self.last_tracking_state = "no right controller snapshot"
        else:
            self.right_seen_count += 1
            aim_pose = getattr(right_controller, "aim_pose", None)
            grip_pose = getattr(right_controller, "grip_pose", None)
            aim_valid = bool(getattr(aim_pose, "is_valid", False))
            grip_valid = bool(getattr(grip_pose, "is_valid", False))
            self.aim_valid_count += int(aim_valid)
            self.grip_valid_count += int(grip_valid)
            self.last_tracking_state = f"right snapshot aim_valid={aim_valid} grip_valid={grip_valid}"
        right_inputs = getattr(right_controller, "inputs", None)
        left_inputs = getattr(left_controller, "inputs", None)
        # Missing input data must fail open: never retain a previously pressed
        # squeeze value, which could leave motion engaged autonomously.
        self.trigger = float(np.clip(getattr(right_inputs, "trigger_value", 0.0), 0.0, 1.0))
        self.squeeze = float(np.clip(getattr(right_inputs, "squeeze_value", 0.0), 0.0, 1.0))
        y_pressed = bool(getattr(left_inputs, "secondary_click", False))
        self.reset_pressed = y_pressed and not self._previous_reset
        self._previous_reset = y_pressed
        pose = self._read_pose(right_controller)
        if pose is None:
            self.raw_position = None
            self.raw_orientation_xyzw = None
            self.position = None
            self.orientation = None
            self.pose_source = "none"
            return
        self.pose_source = "grip"
        self.last_tracking_state += f" source={self.pose_source}"
        self.raw_position, self.raw_orientation_xyzw, self.position, self.orientation = pose
        self.last_valid_time = now


@dataclass
class HeadPoseSnapshot:
    """Latest raw OpenXR headset pose for one-time view calibration."""

    raw_position: np.ndarray | None = None
    raw_orientation_xyzw: np.ndarray | None = None
    last_valid_time: float | None = None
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
        raw_position = np.array([float(position.x), float(position.y), float(position.z)], dtype=np.float64)
        raw_orientation = np.array(
            [float(orientation.x), float(orientation.y), float(orientation.z), float(orientation.w)],
            dtype=np.float64,
        )
        if not np.isfinite(raw_position).all() or not np.isfinite(raw_orientation).all():
            self.raw_position = None
            self.raw_orientation_xyzw = None
            self.last_tracking_state = "headset pose non-finite"
            return
        self.raw_position = raw_position
        self.raw_orientation_xyzw = raw_orientation
        self.last_valid_time = time.monotonic()
        self.last_tracking_state = "headset pose valid"


class CartesianVRController:
    """B601 base-frame PhysX DLS controller driven by a calibrated grip pose."""

    def __init__(
        self,
        robot: Articulation,
        jacobian: PhysXArticulationJacobian,
        *,
        dt: float,
        refresh_every: int,
        control_every: int,
        position_scale: float,
        rotation_scale: float,
        workspace_radius: float,
        stale_timeout: float,
        grip_engage: float,
        grip_release: float,
        translation_deadband: float,
        rotation_deadband: float,
        full_orientation: bool = False,
    ) -> None:
        if robot.dof_names != ARM_DOFS + GRIPPER_DOFS:
            raise RuntimeError(f"Unexpected B601 DOF order: {robot.dof_names}")
        self.robot = robot
        self.jacobian = jacobian
        self.dt = float(dt)
        self.refresh_every = max(1, int(refresh_every))
        self.control_every = max(1, int(control_every))
        self.position_scale = float(position_scale)
        self.rotation_scale = float(rotation_scale)
        self.workspace_radius = float(workspace_radius)
        self.full_orientation = bool(full_orientation)
        self.stale_timeout = float(stale_timeout)
        self.grip_engage = float(grip_engage)
        self.grip_release = float(grip_release)
        self.translation_deadband = float(translation_deadband)
        self.rotation_deadband = float(rotation_deadband)
        self.step_count = 0
        position, orientation, current_jacobian, min_singular_value = jacobian.evaluate()
        self.current_position = position.copy()
        self.current_orientation = orientation.copy()
        self.current_jacobian = current_jacobian
        self.min_singular_value = float(min_singular_value)
        self.target_position = position.copy()
        self.target_orientation = orientation.copy()
        self.origin_position = position.copy()
        lower, upper = robot.get_dof_limits()
        self.arm_lower = np.asarray(lower.numpy()[0, :6], dtype=np.float64)
        self.arm_upper = np.asarray(upper.numpy()[0, :6], dtype=np.float64)
        self.measured_arm_position = np.asarray(robot.get_dof_positions().numpy()[0, :6], dtype=np.float64)
        self.arm_target = self.measured_arm_position.copy()
        self.gripper_target = 0.045
        self.last_sent_gripper: float | None = None
        self.calibration: VRCalibration | None = None
        self.raw_controller_origin: np.ndarray | None = None
        self.accepted_controller_position: np.ndarray | None = None
        self.accepted_controller_orientation: np.ndarray | None = None
        self.clutch_active = False
        self.holding_pose = True
        self.last_raw_delta = np.zeros(3, dtype=np.float64)
        self.last_base_delta = np.zeros(3, dtype=np.float64)
        self.last_yaw_delta = 0.0
        self.last_position_error = np.zeros(3, dtype=np.float64)
        self.last_orientation_error = np.zeros(3, dtype=np.float64)
        self.last_joint_delta = np.zeros(6, dtype=np.float64)
        self.last_error = np.zeros(6, dtype=np.float64)

    def calibrate(
        self,
        controller_position: np.ndarray,
        controller_orientation: np.ndarray,
        raw_controller_position: np.ndarray | None = None,
    ) -> VRCalibration:
        """Rebase controller motion to the measured EEF without a target jump."""
        self.calibration = make_calibration(
            controller_position,
            controller_orientation,
            self.current_position,
            self.current_orientation,
        )
        self.target_position = self.current_position.copy()
        self.target_orientation = self.current_orientation.copy()
        self.raw_controller_origin = (
            None if raw_controller_position is None else np.asarray(raw_controller_position, dtype=np.float64).copy()
        )
        self.accepted_controller_position = np.asarray(controller_position, dtype=np.float64).copy()
        self.accepted_controller_orientation = quat_normalize(controller_orientation).copy()
        self.last_raw_delta.fill(0.0)
        self.last_base_delta.fill(0.0)
        self.last_yaw_delta = 0.0
        self.last_position_error.fill(0.0)
        self.last_orientation_error.fill(0.0)
        self.last_joint_delta.fill(0.0)
        self.last_error.fill(0.0)
        return self.calibration

    def _refresh(self) -> None:
        position, orientation, jacobian, min_singular_value = self.jacobian.evaluate()
        self.current_position = position
        self.current_orientation = orientation
        self.current_jacobian = jacobian
        self.min_singular_value = float(min_singular_value)
        self.measured_arm_position = np.asarray(self.robot.get_dof_positions().numpy()[0, :6], dtype=np.float64)

    def _capture_hold_pose(self) -> None:
        """Latch the measured pose once when motion becomes disengaged."""
        self.target_position = self.current_position.copy()
        self.target_orientation = self.current_orientation.copy()
        self.arm_target = self.measured_arm_position.copy()
        self.holding_pose = True
        self.robot.set_dof_position_targets(self.arm_target, dof_indices=list(range(6)))

    def _send_fixed_hold_pose(self) -> None:
        """Keep commanding the latched joints without following gravity drift."""
        self.robot.set_dof_position_targets(self.arm_target, dof_indices=list(range(6)))

    def _update_gripper(self, trigger: float) -> None:
        self.gripper_target = gripper_from_trigger(trigger)
        if self.last_sent_gripper is None or abs(self.last_sent_gripper - self.gripper_target) > 1e-6:
            self.robot.set_dof_position_targets(
                [self.gripper_target, self.gripper_target],
                dof_indices=[6, 7],
            )
            self.last_sent_gripper = self.gripper_target

    def _disengage_and_hold(self) -> None:
        was_moving = not self.holding_pose
        self.clutch_active = False
        self.calibration = None
        self.raw_controller_origin = None
        self.accepted_controller_position = None
        self.accepted_controller_orientation = None
        self.last_raw_delta.fill(0.0)
        self.last_base_delta.fill(0.0)
        self.last_yaw_delta = 0.0
        self.last_position_error.fill(0.0)
        self.last_orientation_error.fill(0.0)
        self.last_joint_delta.fill(0.0)
        self.last_error.fill(0.0)
        if was_moving:
            self._capture_hold_pose()
        else:
            self._send_fixed_hold_pose()

    def step(self, snapshot: VRControllerSnapshot, now: float) -> tuple[np.ndarray, np.ndarray]:
        self.step_count += 1
        if self.step_count == 1 or self.step_count % self.refresh_every == 0:
            self._refresh()
        tracked = (
            snapshot.position is not None
            and snapshot.orientation is not None
            and tracking_is_fresh(snapshot.last_valid_time, now, self.stale_timeout)
        )
        if not tracked:
            # Loss of even one valid tracking snapshot opens the clutch. A
            # later valid pose is always rebased before movement resumes.
            was_active = self.clutch_active
            self._disengage_and_hold()
            if was_active:
                print("[rebot_vr] tracking lost/stale: motion clutch disengaged; holding pose", flush=True)
            return self.arm_target, np.zeros(6, dtype=np.float64)

        # Trigger input is accepted only alongside a fresh grip pose. A
        # disconnect must hold both the arm and the last gripper target rather
        # than interpreting missing controller inputs as trigger=0.
        self._update_gripper(snapshot.trigger)

        requested_active = update_clutch_state(
            self.clutch_active,
            snapshot.squeeze,
            engage_threshold=self.grip_engage,
            release_threshold=self.grip_release,
        )
        if snapshot.reset_pressed:
            self.calibrate(
                snapshot.position,
                snapshot.orientation,
                snapshot.raw_position,
            )
            print("[rebot_vr] left Y: target rebased to measured EEF", flush=True)

        if requested_active and not self.clutch_active:
            self.calibrate(
                snapshot.position,
                snapshot.orientation,
                snapshot.raw_position,
            )
            self.clutch_active = True
            self.holding_pose = False
            print("[rebot_vr] right grip: motion clutch engaged and rebased", flush=True)
        elif not requested_active and self.clutch_active:
            self._disengage_and_hold()
            print("[rebot_vr] right grip: motion clutch released; holding measured pose", flush=True)
            return self.arm_target, np.zeros(6, dtype=np.float64)

        if (
            not self.clutch_active
            or self.calibration is None
            or self.accepted_controller_position is None
            or self.accepted_controller_orientation is None
        ):
            self._send_fixed_hold_pose()
            self.last_error.fill(0.0)
            return self.arm_target, self.last_error.copy()

        self.last_base_delta = snapshot.position - self.calibration.controller_position
        if snapshot.raw_position is not None and self.raw_controller_origin is not None:
            self.last_raw_delta = snapshot.raw_position - self.raw_controller_origin
        else:
            self.last_raw_delta.fill(0.0)

        self.accepted_controller_position, self.accepted_controller_orientation = apply_pose_deadbands(
            self.accepted_controller_position,
            self.accepted_controller_orientation,
            snapshot.position,
            snapshot.orientation,
            translation_deadband=self.translation_deadband,
            rotation_deadband=self.rotation_deadband,
        )
        self.target_position, self.target_orientation, self.last_yaw_delta = target_from_controller(
            self.calibration,
            self.accepted_controller_position,
            self.accepted_controller_orientation,
            position_scale=self.position_scale,
            rotation_scale=self.rotation_scale,
            workspace_radius=self.workspace_radius,
            rotation_deadband=self.rotation_deadband,
            full_orientation=self.full_orientation,
        )
        error = decoupled_pose_error(
            self.current_position,
            self.current_orientation,
            self.target_position,
            self.target_orientation,
        )
        self.last_position_error = error[:3].copy()
        self.last_orientation_error = error[3:].copy()
        self.last_error = error.copy()
        # Multi-iteration Levenberg-Marquardt (up to 20 damped-least-squares
        # iterations per call, re-linearizing against a running pose estimate
        # between iterations) converges much closer to the target within one
        # call than a single DLS step, which is what a large/fast commanded
        # rotation needs. The per-iteration Tikhonov damping already handles
        # near-singular configurations gracefully, so no separate external
        # singularity-slowdown scalar is needed on top of it.
        solved_joints = levenberg_marquardt_ik_step(
            self.current_jacobian,
            self.current_position,
            self.current_orientation,
            self.target_position,
            self.target_orientation,
            self.measured_arm_position,
            self.arm_lower,
            self.arm_upper,
            damping=0.01,
            max_iters=20,
            convergence_threshold=1e-4,
        )
        self.last_joint_delta = (solved_joints - self.measured_arm_position).copy()
        self.arm_target = solved_joints
        if self.step_count == 1 or self.step_count % self.control_every == 0:
            self.robot.set_dof_position_targets(self.arm_target, dof_indices=list(range(6)))

        return self.arm_target, error


def _open_scene(scene_path: Path, *, bare: bool = False) -> object:
    if bare:
        from isaacsim.core.utils.stage import add_reference_to_stage

        context = omni.usd.get_context()
        print("[rebot_vr] creating bare B601 stage (no kitchen scene)", flush=True)
        if not context.new_stage():
            raise RuntimeError("Isaac Sim could not create the bare B601 stage")
        for _ in range(4):
            if not simulation_app.is_running():
                raise RuntimeError("Isaac Sim stopped while creating the bare B601 stage")
            simulation_app.update()
        asset_path = ensure_robot_asset()
        add_reference_to_stage(usd_path=str(asset_path), prim_path=ROBOT_ROOT)
        stage = context.get_stage()
        if stage is None:
            raise RuntimeError("Bare B601 stage is unavailable after adding the robot reference")
        physics_scene = UsdPhysics.Scene.Define(stage, Sdf.Path("/World/PhysicsScene"))
        physics_scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
        physics_scene.CreateGravityMagnitudeAttr().Set(9.81)
        # The upstream asset is authored as a floating articulation. A bare
        # robot has no counter or world joint to support it, so anchor its root
        # explicitly; otherwise the whole robot falls even while arm joints
        # correctly hold position and appears as autonomous controller drift.
        fixed_base = UsdPhysics.FixedJoint.Define(stage, Sdf.Path("/World/B601FixedBaseJoint"))
        fixed_base.CreateBody1Rel().SetTargets([Sdf.Path(ARTICULATION_ROOT)])
        # The desktop viewport can use its own studio lighting, but the XR
        # compositor renders stage lights. Keep the robot visible in Quest
        # without adding any kitchen geometry.
        dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/B601VRLight"))
        dome.CreateIntensityAttr().Set(450.0)
        dome.CreateColorAttr().Set(Gf.Vec3f(0.94, 0.96, 1.0))
        for _ in range(4):
            simulation_app.update()
        if not stage.GetPrimAtPath(ROBOT_ROOT).IsValid():
            raise RuntimeError(f"Bare B601 asset did not compose at {ROBOT_ROOT}")
        return stage
    if not scene_path.is_file():
        raise FileNotFoundError(f"Kitchen scene does not exist: {scene_path}")
    context = omni.usd.get_context()
    print(f"[rebot_vr] opening authored scene: {scene_path}", flush=True)
    if not context.open_stage(str(scene_path)):
        raise RuntimeError(f"Isaac Sim could not open kitchen scene: {scene_path}")
    for _ in range(8):
        if not simulation_app.is_running():
            raise RuntimeError("Isaac Sim stopped while loading the kitchen scene")
        simulation_app.update()
    stage = context.get_stage()
    if stage is None or not stage.GetPrimAtPath(ROBOT_ROOT).IsValid():
        raise RuntimeError(f"Authored B601 root is missing from {scene_path}: {ROBOT_ROOT}")
    # The kitchen scene authors its own SphereLight (under
    # ROBOT_ROOT/../default_environment), tuned for the desktop viewport's
    # render/tonemapping settings. As with the bare stage, the XR compositor
    # renders stage lights rather than viewport-only lighting, and this
    # scene's RTX render settings (auto-exposure, tonemapping) are tuned for
    # that desktop path, not necessarily the XR stereo path -- add a
    # supplemental dome light so XR always has a lighting floor regardless.
    supplemental_dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/KitchenVRSupplementalLight"))
    supplemental_dome.CreateIntensityAttr().Set(450.0)
    supplemental_dome.CreateColorAttr().Set(Gf.Vec3f(0.94, 0.96, 1.0))
    for _ in range(4):
        simulation_app.update()
    return stage


def _configure_position_drives(stage: object) -> None:
    for joint_name, (stiffness, damping) in POSITION_DRIVE_GAINS.items():
        prim = stage.GetPrimAtPath(f"{ROBOT_ROOT}/Physics/{joint_name}")
        if not prim or not prim.IsValid():
            raise RuntimeError(f"Missing B601 drive joint: {ROBOT_ROOT}/Physics/{joint_name}")
        drive_type = "linear" if joint_name.startswith("gripper_") else "angular"
        drive = UsdPhysics.DriveAPI.Get(prim, drive_type)
        if not drive:
            drive = UsdPhysics.DriveAPI.Apply(prim, drive_type)
        drive.CreateStiffnessAttr().Set(float(stiffness))
        drive.CreateDampingAttr().Set(float(damping))


def _validate_args() -> None:
    if ARGS.render_every < 1 or ARGS.control_every < 1 or ARGS.refresh_every < 1:
        raise ValueError("--render-every, --control-every, and --refresh-every must be at least 1")
    if ARGS.position_scale <= 0.0 or ARGS.rotation_scale <= 0.0:
        raise ValueError("--position-scale and --rotation-scale must be positive")
    if ARGS.workspace_radius <= 0.0 or ARGS.stale_timeout <= 0.0 or ARGS.calibration_timeout <= 0.0:
        raise ValueError("--workspace-radius, --stale-timeout, and --calibration-timeout must be positive")
    if not 0.0 <= ARGS.grip_release < ARGS.grip_engage <= 1.0:
        raise ValueError("Grip thresholds must satisfy 0 <= --grip-release < --grip-engage <= 1")
    if ARGS.translation_deadband < 0.0 or ARGS.rotation_deadband_deg < 0.0:
        raise ValueError("--translation-deadband and --rotation-deadband-deg cannot be negative")
    eye_position = np.asarray(ARGS.xr_eye_position, dtype=np.float64)
    look_at = np.asarray(ARGS.xr_look_at, dtype=np.float64)
    if not np.isfinite(eye_position).all() or not np.isfinite(look_at).all():
        raise ValueError("--xr-eye-position and --xr-look-at must be finite")
    if np.linalg.norm((look_at - eye_position)[:2]) < 1e-6:
        raise ValueError("--xr-eye-position and --xr-look-at must differ horizontally")
    if ARGS.xr_anchor_position is not None and not np.isfinite(ARGS.xr_anchor_position).all():
        raise ValueError("--xr-anchor-position must be finite")
    if ARGS.no_render and ARGS.cloudxr:
        raise ValueError("--no-render cannot be combined with --cloudxr; live XR must render frames")
    if not ARGS.headless and ARGS.no_render:
        raise ValueError("--no-render is only valid for the headless smoke check; live XR must render frames")


def _configure_xr_view(
    manager: TeleopManager,
    head_snapshot: HeadPoseSnapshot,
    world: World,
    *,
    render: bool,
) -> None:
    """Place the tracked eyes at a stable front-right robot viewpoint."""
    if ARGS.xr_anchor_position is not None:
        anchor_position = tuple(float(value) for value in ARGS.xr_anchor_position)
        manager.set_xr_anchor_pos(anchor_position)
        print(
            "[rebot_vr] WARNING: --xr-anchor-position is deprecated; using its old "
            f"fixed-position/identity-rotation behavior at {anchor_position}",
            flush=True,
        )
        return

    deadline = time.monotonic() + ARGS.calibration_timeout
    while simulation_app.is_running():
        if head_snapshot.raw_position is not None and head_snapshot.raw_orientation_xyzw is not None:
            anchor_position, anchor_orientation = compute_xr_anchor(
                head_snapshot.raw_position,
                head_snapshot.raw_orientation_xyzw,
                ARGS.xr_eye_position,
                ARGS.xr_look_at,
            )
            if manager.xr_anchor is None:
                raise RuntimeError("TeleopManager connected without creating an XR anchor")
            # Rotation first, then translation: the final combined transform
            # places the current raw head pose exactly at the requested eye.
            manager.xr_anchor.set_anchor_rot(tuple(float(value) for value in anchor_orientation))
            manager.set_xr_anchor_pos(tuple(float(value) for value in anchor_position))
            yaw_deg = np.degrees(2.0 * np.arctan2(anchor_orientation[2], anchor_orientation[3]))
            print(
                "[rebot_vr] XR view calibrated from live headset: "
                f"eye={tuple(float(v) for v in ARGS.xr_eye_position)} "
                f"look_at={tuple(float(v) for v in ARGS.xr_look_at)} "
                f"anchor={tuple(np.round(anchor_position, 4))} yaw={yaw_deg:+.1f}deg",
                flush=True,
            )
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(
                "Timed out waiting for a valid headset pose for XR view calibration: "
                f"callbacks={head_snapshot.callback_count} state={head_snapshot.last_tracking_state}"
            )
        world.step(render=render)


def _start_stereo_xr() -> None:
    """Select and start Kit's stereo VR display before teleop connects.

    TeleopManager owns tracking and controller callbacks, but it does not
    start the XR display itself.  Starting only the manager leaves the normal
    desktop viewport running while CloudXR receives an empty/black stream.
    """
    try:
        from omni.kit.xr.core import XRCore, XRSettings
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError("Isaac Sim XR Core is unavailable; use the XR VR experience") from exc

    extension_manager = omni.kit.app.get_app().get_extension_manager()
    required = ("omni.kit.xr.core", "omni.kit.xr.system.openxr")
    missing = [name for name in required if not extension_manager.is_extension_enabled(name)]
    if missing:
        raise RuntimeError(f"Stereo XR extensions are not enabled: {missing}")

    xr_core = XRCore.get_singleton()
    if xr_core is None:
        raise RuntimeError("XR Core did not initialize; refusing to start tracking-only teleoperation")
    xr_settings = XRSettings.get_singleton()

    registration_deadline = time.monotonic() + 15.0
    profile_names: set[str] = set()
    system_names: set[str] = set()
    while simulation_app.is_running() and time.monotonic() < registration_deadline:
        profile_names = {str(name) for name in xr_core.get_profile_name_list()}
        system_names = {str(name) for name in xr_core.get_system_names()}
        if "vr" in profile_names and "OpenXR" in system_names:
            break
        simulation_app.update()
    if "vr" not in profile_names or "OpenXR" not in system_names:
        raise RuntimeError(
            "Stereo XR did not register the required profile/system: "
            f"profiles={sorted(profile_names)} systems={sorted(system_names)}"
        )

    # XR 109 can reset an early per-profile enable request.  Select the
    # profile first, then toggle the global setting after one Kit update.
    xr_settings.set_setting("persistent/activeProfile", "vr")
    xr_settings.set_setting(("profile/persistent/system/display", "vr"), "OpenXR")
    # Near-native resolution/quality by explicit choice: a 0.25 multiplier
    # (1/16th the pixel count) paired with the "performance" preset was
    # producing a visibly blurry stream. Valid renderQuality values are
    # "performance" | "balanced" | "quality" | "off" (use the stage's own
    # render settings) -- "quality" matches the near-native resolution
    # target instead of undercutting it. This increases GPU render and
    # encoder load; if the stream stutters or drops further, that's the
    # tradeoff to revisit (lower resolutionMultiplier back down, or "balanced").
    xr_settings.set_setting(("profile/persistent/renderQuality", "vr"), "quality")
    xr_settings.set_setting(("profile/persistent/device/requestQuadviewMode", "vr"), False)
    xr_settings.set_setting(("profile/persistent/render/resolutionMultiplier", "vr"), 0.9)
    xr_settings.set_setting("enabled", False)
    simulation_app.update()
    xr_settings.set_setting("enabled", True)

    print("[rebot_vr] starting stereo XR display (waiting for headset frames)", flush=True)
    display_deadline = time.monotonic() + 15.0
    while simulation_app.is_running() and time.monotonic() < display_deadline:
        status_message = str(carb.settings.get_settings().get("/xr/status/message") or "")
        waiting_for_client = status_message.strip().lower() in {"waiting for connection", "no xr system"}
        if (
            xr_core.get_current_profile_name() == "vr"
            and xr_core.is_xr_enabled()
            and xr_core.is_xr_display_enabled()
            and not waiting_for_client
        ):
            break
        simulation_app.update()

    profile_name = xr_core.get_current_profile_name()
    xr_enabled = xr_core.is_xr_enabled()
    display_enabled = xr_core.is_xr_display_enabled()
    status_message = str(carb.settings.get_settings().get("/xr/status/message") or "")
    waiting_for_client = status_message.strip().lower() in {"waiting for connection", "no xr system"}
    print(
        "[rebot_vr] XR state: "
        f"profile={profile_name!r} enabled={xr_enabled} display={display_enabled} "
        f"status={status_message or 'none'}",
        flush=True,
    )
    if profile_name != "vr" or not xr_enabled or not display_enabled or waiting_for_client:
        xr_error = carb.settings.get_settings().get("/xr/status/error")
        raise RuntimeError(
            "Stereo XR display is not ready: "
            f"profile={profile_name!r} enabled={xr_enabled} display={display_enabled} "
            f"status={status_message or 'none'} error={xr_error or 'none'}"
        )


def _wrist_test_snapshot(yaw_deg: float, *, reset_pressed: bool = False) -> VRControllerSnapshot:
    """Build a synthetic right-controller snapshot for a pure base-Z yaw command.

    Position is held at the calibration origin throughout, isolating
    rotation-only effects. No real OpenXR/CloudXR pose is involved.
    """
    orientation = quat_from_rotvec([0.0, 0.0, float(np.radians(yaw_deg))])
    return VRControllerSnapshot(
        raw_position=np.zeros(3, dtype=np.float64),
        raw_orientation_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        position=np.zeros(3, dtype=np.float64),
        orientation=orientation,
        squeeze=1.0,
        reset_pressed=reset_pressed,
        pose_source="wrist-test",
    )


def _run_wrist_test(
    controller: CartesianVRController,
    jacobian: PhysXArticulationJacobian,
    world: World,
) -> None:
    """Headless-only: drive the clutch with scripted synthetic wrist rotations.

    Mimics the right Quest grip pose end to end (no OpenXR/CloudXR involved)
    so the "point wrist right" live-session behavior can be reproduced and
    inspected step by step, at full per-physics-step resolution, without a
    headset. ``--debug-input`` only prints once per second, which cannot
    distinguish a genuinely discontinuous per-frame signal from a large but
    smooth, continuous swing sampled coarsely -- this prints every step.
    """
    dt = float(world.get_physics_dt())
    steps_per_second = max(1, round(1.0 / dt)) if dt > 0.0 else 60

    previous_orientation: list[np.ndarray | None] = [None]

    def log_step(label: str, step_index: int, yaw_deg: float) -> None:
        measured_position, measured_orientation, _, _ = jacobian.evaluate()
        actual_joints = np.asarray(controller.robot.get_dof_positions().numpy()[0, :6], dtype=np.float64)
        # Linearized prediction from the Jacobian/dq actually applied this
        # step, versus the orientation change actually observed. If these
        # disagree (direction or magnitude), the Jacobian/DOF mapping itself
        # is suspect for rotation; if they agree, the arm is moving exactly
        # as the solve intends and any remaining lag is a convergence-rate
        # question, not a correctness bug.
        predicted_step = controller.current_jacobian @ controller.last_joint_delta
        if previous_orientation[0] is not None:
            actual_rot_step = quat_error_rotvec(measured_orientation, previous_orientation[0])
        else:
            actual_rot_step = np.zeros(3, dtype=np.float64)
        previous_orientation[0] = measured_orientation.copy()
        print(
            f"[wrist_test] {label} step={step_index} cmd_yaw_deg={yaw_deg:+.2f} "
            f"target_b={np.array2string(controller.target_position, precision=4)} "
            f"measured_b={np.array2string(measured_position, precision=4)} "
            f"measured_orient_b={np.array2string(measured_orientation, precision=4)} "
            f"pos_err_b={np.array2string(controller.last_position_error, precision=4)} "
            f"rot_err_b={np.array2string(controller.last_orientation_error, precision=4)} "
            f"rot_delta_deg={np.degrees(controller.last_yaw_delta):+.2f} "
            f"min_sv={controller.min_singular_value:.3e} "
            f"ik_err={np.linalg.norm(controller.last_error):.3e} "
            f"dq_norm={np.linalg.norm(controller.last_joint_delta):.3e} "
            f"predicted_rot_step={np.array2string(predicted_step[3:], precision=5)} "
            f"actual_rot_step={np.array2string(actual_rot_step, precision=5)} "
            f"arm_target={np.array2string(controller.arm_target, precision=4)} "
            f"actual_joints={np.array2string(actual_joints, precision=4)}",
            flush=True,
        )

    print(
        f"[wrist_test] arm_lower={np.array2string(controller.arm_lower, precision=4)} "
        f"arm_upper={np.array2string(controller.arm_upper, precision=4)}",
        flush=True,
    )

    # Engage the clutch at a clean zero-yaw origin.
    synthetic = _wrist_test_snapshot(0.0)
    synthetic.last_valid_time = time.monotonic()
    controller.step(synthetic, synthetic.last_valid_time)
    initial_position, _, _, _ = jacobian.evaluate()
    print(
        f"[wrist_test] engaged; initial measured EEF position={np.array2string(initial_position, precision=4)}",
        flush=True,
    )

    # Sequence A: clean pure-yaw ramp, 0 -> 90 degrees over ~2 seconds. Tests
    # whether a smooth, continuous, position-held yaw command alone keeps
    # the measured EEF Z essentially constant.
    ramp_steps = int(round(2.0 * steps_per_second))
    for i in range(1, ramp_steps + 1):
        yaw_deg = 90.0 * (i / ramp_steps)
        synthetic = _wrist_test_snapshot(yaw_deg)
        synthetic.last_valid_time = time.monotonic()
        controller.step(synthetic, synthetic.last_valid_time)
        world.step(render=False)
        log_step("A", i, yaw_deg)
    ramp_end_position, _, _, _ = jacobian.evaluate()
    ramp_z_drift = float(ramp_end_position[2] - initial_position[2])
    print(f"[wrist_test] sequence A complete; z_drift={ramp_z_drift:+.4e}", flush=True)

    # Sequence A-hold: keep the target fixed at 90 degrees for another ~2
    # seconds. Real wrist motion rotates then holds, unlike a perpetually
    # advancing ramp -- this checks whether the error actually converges to
    # zero once the target stops moving, which the ramp alone cannot show.
    hold_steps = int(round(2.0 * steps_per_second))
    for i in range(1, hold_steps + 1):
        synthetic = _wrist_test_snapshot(90.0)
        synthetic.last_valid_time = time.monotonic()
        controller.step(synthetic, synthetic.last_valid_time)
        world.step(render=False)
        log_step("A-hold", i, 90.0)
    hold_end_position, _, _, _ = jacobian.evaluate()
    hold_z_drift = float(hold_end_position[2] - ramp_end_position[2])
    print(
        f"[wrist_test] sequence A-hold complete; z_drift_during_hold={hold_z_drift:+.4e} "
        f"final_rot_err_norm={np.linalg.norm(controller.last_orientation_error):.3e}",
        flush=True,
    )

    # Rebase to a clean zero-yaw baseline (same mechanism as the real
    # left-Y rebase) before sequence B, so B's numbers are directly
    # comparable to a fresh live session.
    synthetic = _wrist_test_snapshot(0.0, reset_pressed=True)
    synthetic.last_valid_time = time.monotonic()
    controller.step(synthetic, synthetic.last_valid_time)
    baseline_position, _, _, _ = jacobian.evaluate()

    # Sequence B: replay the yaw-delta swing pattern from the live session's
    # 1-second-apart debug log, stepped smoothly between waypoints (that is
    # what actually happened between two consecutive prints). Tests whether
    # a genuinely large/fast -- but still continuous -- commanded yaw swing
    # is what drives the EEF down, even though each instant is a clean signal.
    waypoints_deg = [
        0.0, -13.0, 0.0, 7.0, 22.0, -10.0, -4.0, -17.0, 3.0, 16.0,
        -62.0, 27.0, 38.0, 33.0, 16.0, 55.0, 72.0,
    ]
    transition_steps = max(1, int(round(0.3 * steps_per_second)))
    step_counter = 0
    for start_deg, end_deg in zip(waypoints_deg[:-1], waypoints_deg[1:]):
        for i in range(1, transition_steps + 1):
            step_counter += 1
            yaw_deg = start_deg + (end_deg - start_deg) * (i / transition_steps)
            synthetic = _wrist_test_snapshot(yaw_deg)
            synthetic.last_valid_time = time.monotonic()
            controller.step(synthetic, synthetic.last_valid_time)
            world.step(render=False)
            log_step("B", step_counter, yaw_deg)
    swing_end_position, _, _, _ = jacobian.evaluate()
    swing_z_drift = float(swing_end_position[2] - baseline_position[2])
    print(f"[wrist_test] sequence B complete; z_drift={swing_z_drift:+.4e}", flush=True)


def main() -> None:
    manager: TeleopManager | None = None
    controller_observer = None
    head_observer = None
    try:
        _validate_args()
        ensure_robot_asset()
        from isaacsim.core.simulation_manager import SimulationManager

        if not SimulationManager.switch_physics_engine("physx", verbose=True):
            raise RuntimeError("Could not switch Isaac Sim to PhysX")
        stage = _open_scene(ARGS.scene, bare=ARGS.bare)
        _configure_position_drives(stage)
        print(f"[rebot_vr] validated B601 root {ROBOT_ROOT}", flush=True)

        world = World()
        robot = Articulation(ARTICULATION_ROOT)
        # Register the articulation, root, and EEF tensor views before reset;
        # adding a new view after PhysX tensor initialization invalidates the
        # existing simulation view in Isaac Sim 6.
        jacobian = PhysXArticulationJacobian(robot)
        render = not ARGS.no_render
        world.reset()
        world.step(render=render)
        if not world.is_playing():
            raise RuntimeError("Physics timeline did not start; check the selected physics backend")
        controller = CartesianVRController(
            robot,
            jacobian,
            dt=float(world.get_physics_dt()),
            refresh_every=ARGS.refresh_every,
            control_every=ARGS.control_every,
            position_scale=ARGS.position_scale,
            rotation_scale=ARGS.rotation_scale,
            workspace_radius=ARGS.workspace_radius,
            stale_timeout=ARGS.stale_timeout,
            grip_engage=ARGS.grip_engage,
            grip_release=ARGS.grip_release,
            translation_deadband=ARGS.translation_deadband,
            rotation_deadband=np.deg2rad(ARGS.rotation_deadband_deg),
            full_orientation=ARGS.full_orientation,
        )
        scene_label = "bare B601" if ARGS.bare else "kitchen"
        orientation_label = "full roll+pitch+yaw" if ARGS.full_orientation else "yaw-only"
        print(
            f"[rebot_vr] PHYSX {scene_label} scene ready; "
            f"B601 base-frame XYZ+{orientation_label} VR IK active",
            flush=True,
        )
        initial_jacobian = jacobian.evaluate()[2]
        print(
            f"[rebot_vr] PhysX Jacobian shape: {initial_jacobian.shape}; "
            f"gripper_link_index={jacobian.ee_link_index} "
            f"fixed_base={jacobian.fixed_base} arm_column_start={jacobian.arm_column_start} "
            f"min_sv={jacobian.last_min_singular_value:.3e}",
            flush=True,
        )

        snapshot = VRControllerSnapshot()
        head_snapshot = HeadPoseSnapshot()
        # ``headless`` controls only the local Kit window.  The default is a
        # live XR session rendered without a desktop viewport; the explicit
        # ``--no-render`` flag is the non-XR scene/Jacobian smoke path.
        if ARGS.no_render:
            latched_hold_target = controller.arm_target.copy()
            for _ in range(30):
                controller.step(snapshot, time.monotonic())
                world.step(render=False)
            hold_target_delta = float(np.linalg.norm(controller.arm_target - latched_hold_target))
            measured_joint_error = float(np.linalg.norm(controller.measured_arm_position - latched_hold_target))
            if hold_target_delta > 1e-12:
                raise RuntimeError(
                    "Released-clutch hold target drifted during smoke check: "
                    f"target_delta={hold_target_delta:.3e}"
                )

            # Bare-stage directional regression: engage at an arbitrary grip
            # origin, move that converted pose +1 cm along base Z, and verify
            # both the linearized PhysX-Jacobian command and measured EEF move
            # upward. Orientation remains at the calibrated value.
            directional_message = ""
            if ARGS.bare:
                synthetic = VRControllerSnapshot(
                    raw_position=np.zeros(3, dtype=np.float64),
                    raw_orientation_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
                    position=np.zeros(3, dtype=np.float64),
                    orientation=np.array([1.0, 0.0, 0.0, 0.0]),
                    squeeze=1.0,
                    pose_source="grip-smoke",
                )
                synthetic.last_valid_time = time.monotonic()
                controller.step(synthetic, synthetic.last_valid_time)
                initial_eef_position = controller.current_position.copy()
                initial_base_positions, _ = jacobian.base_prim.get_world_poses()
                initial_base_position = np.asarray(initial_base_positions.numpy()[0], dtype=np.float64)
                synthetic.position = np.array([0.0, 0.0, 0.01], dtype=np.float64)
                synthetic.raw_position = np.array([0.0, 0.01, 0.0], dtype=np.float64)
                synthetic.last_valid_time = time.monotonic()
                controller.step(synthetic, synthetic.last_valid_time)
                predicted_cartesian_step = controller.current_jacobian @ controller.last_joint_delta
                if predicted_cartesian_step[2] <= 0.0:
                    raise RuntimeError(
                        "PhysX IK predicted the wrong base-Z direction: "
                        f"Jdq={np.array2string(predicted_cartesian_step, precision=4)}"
                    )
                for _ in range(120):
                    now = time.monotonic()
                    synthetic.last_valid_time = now
                    controller.step(synthetic, now)
                    world.step(render=False)
                measured_position, _, _, _ = jacobian.evaluate()
                measured_z_delta = float(measured_position[2] - initial_eef_position[2])
                final_base_positions, _ = jacobian.base_prim.get_world_poses()
                final_base_position = np.asarray(final_base_positions.numpy()[0], dtype=np.float64)
                base_position_delta = float(np.linalg.norm(final_base_position - initial_base_position))
                if measured_z_delta <= 1e-4:
                    raise RuntimeError(
                        "Bare B601 failed the +Z motion check: "
                        f"measured_z_delta={measured_z_delta:.3e}"
                    )
                if base_position_delta > 1e-4:
                    raise RuntimeError(
                        "Bare B601 fixed base drifted during smoke check: "
                        f"base_position_delta={base_position_delta:.3e}"
                    )
                directional_message = (
                    f" predicted_z_step={predicted_cartesian_step[2]:.3e}"
                    f" measured_z_delta={measured_z_delta:.3e}"
                    f" base_position_delta={base_position_delta:.3e}"
                )
            print(
                "[rebot_vr] PASS: headless scene/PhysX-Jacobian/IK check complete; "
                f"fixed_hold_target_delta={hold_target_delta:.3e} "
                f"measured_joint_error={measured_joint_error:.3e}"
                f"{directional_message}",
                flush=True,
            )
            if ARGS.wrist_test:
                if not ARGS.bare:
                    raise RuntimeError("--wrist-test requires --bare")
                _run_wrist_test(controller, jacobian, world)
            return

        _start_stereo_xr()
        manager = TeleopManager()
        manager.set_coordinate_system(CoordinateSystem.ISAAC_SIM)
        controller_observer = snapshot.update
        head_observer = head_snapshot.update
        manager.add_controller_inputs_observer(controller_observer)
        manager.add_head_observer(head_observer)
        connected, connect_message = manager.execute_command(TeleopCommand.CONNECT)
        if not connected:
            raise RuntimeError(
                "OpenXR connection failed. Launch with isaac-sim.xr.vr.sh on an XR-capable host "
                "and verify the Meta Quest OpenXR runtime is active."
            )
        print(f"[rebot_vr] OpenXR: {connect_message}", flush=True)
        _configure_xr_view(manager, head_snapshot, world, render=render)

        print(
            f"[rebot_vr] Quest mapping: right grip pose=base XYZ+{orientation_label} EEF, "
            "hold right grip button=motion clutch, right trigger=gripper, left Y=rebase target",
            flush=True,
        )
        calibration_deadline = time.monotonic() + ARGS.calibration_timeout
        while simulation_app.is_running():
            if snapshot.position is not None and snapshot.orientation is not None:
                print(
                    "[rebot_vr] right controller ready; hold right grip to engage and rebase EEF motion",
                    flush=True,
                )
                break
            if time.monotonic() >= calibration_deadline:
                print(
                    "[rebot_vr] tracking diagnostics: "
                    f"callbacks={snapshot.callback_count} "
                    f"right_snapshots={snapshot.right_seen_count} "
                    f"aim_valid={snapshot.aim_valid_count} "
                    f"grip_valid={snapshot.grip_valid_count} "
                    f"source={snapshot.pose_source} "
                    f"state={snapshot.last_tracking_state}",
                    flush=True,
                )
                raise RuntimeError(
                    "Timed out waiting for a valid right Quest controller pose; "
                    "check headset tracking and OpenXR runtime."
                )
            # Keep submitting XR frames while waiting for the operator to
            # move the right controller into the calibration pose.
            world.step(render=render)

        last_time = time.monotonic()
        physics_step = 0
        last_debug = 0.0
        while simulation_app.is_running() and world.is_playing():
            now = time.monotonic()
            controller.dt = min(float(world.get_physics_dt()), max(0.0, now - last_time))
            last_time = now
            controller.step(snapshot, now)
            physics_step += 1
            should_render = render and physics_step % ARGS.render_every == 0
            world.step(render=should_render)
            if not should_render:
                # Physics-only World.step does not dispatch Kit's global
                # update event, so keep OpenXR snapshots flowing when a
                # reduced render cadence is requested.  The default cadence
                # renders once per step and does not take this extra path.
                simulation_app.update()
            if ARGS.debug_input and now - last_debug >= 1.0:
                last_debug = now
                fresh = tracking_is_fresh(snapshot.last_valid_time, now, ARGS.stale_timeout)
                print(
                    f"[rebot_vr] tracked={fresh} squeeze={snapshot.squeeze:.2f} "
                    f"clutch={controller.clutch_active} trigger={snapshot.trigger:.2f} "
                    f"source={snapshot.pose_source} raw_oxr_delta="
                    f"{np.array2string(controller.last_raw_delta, precision=3)} base_delta="
                    f"{np.array2string(controller.last_base_delta, precision=3)} "
                    f"raw_orient_xyzw={np.array2string(snapshot.raw_orientation_xyzw, precision=4) if snapshot.raw_orientation_xyzw is not None else None} "
                    f"rot_delta_deg={np.degrees(controller.last_yaw_delta):+.1f} "
                    f"target_b={np.array2string(controller.target_position, precision=3)} "
                    f"pos_err_b={np.array2string(controller.last_position_error, precision=3)} "
                    f"rot_err_b={np.array2string(controller.last_orientation_error, precision=3)} "
                    f"min_sv={controller.min_singular_value:.3e} "
                    f"gripper={controller.gripper_target:.3f} "
                    f"ik_err={np.linalg.norm(controller.last_error):.3e}",
                    flush=True,
                )
    except Exception as exc:
        print(f"[rebot_vr] ERROR: {exc}", flush=True)
        raise
    finally:
        if manager is not None:
            try:
                if controller_observer is not None:
                    manager.remove_controller_inputs_observer(controller_observer)
                if head_observer is not None:
                    manager.remove_head_observer(head_observer)
                manager.destroy()
            except Exception as exc:  # pragma: no cover - Kit shutdown path
                print(f"[rebot_vr] cleanup warning: {exc}", flush=True)
        simulation_app.close()


if __name__ == "__main__":
    main()
