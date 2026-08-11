"""Meta Quest/OpenXR teleoperation for the reBot B601 kitchen scene.

The installed Isaac Sim ``replicator.teleop`` extension owns the OpenXR
session and provides controller snapshots.  This entrypoint deliberately
keeps the B601 control path separate from the gamepad script: the right Quest
aim pose is mapped through a startup calibration and solved by the same
camera-independent, EEF-local geometric Jacobian IK used by the gamepad path.

Launch with the XR experience (a headset is required for live mode)::

    /isaac-sim/isaac-sim.xr.vr.sh --no-ros-env --exec scripts/rebot_vr_teleop.py

For a scene/IK smoke check without OpenXR hardware::

    /isaac-sim/python.sh scripts/rebot_vr_teleop.py --headless --no-render
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from isaacsim import SimulationApp

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCENE = REPO_ROOT / "assets" / "kitchen_scene.usd"
ROBOT_ROOT = "/CounterWithSink/reBot_B601_DM"
ARTICULATION_ROOT = f"{ROBOT_ROOT}/Geometry/base_link"
EE_PATH = f"{ARTICULATION_ROOT}/link1/link2/link3/link4/link5/link6/gripper_link"
ARM_DOFS = [f"joint{i}" for i in range(1, 7)]
GRIPPER_DOFS = ["gripper_joint1", "gripper_joint2"]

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
    parser.add_argument("--headless", action="store_true", help="Run the scene/IK smoke check without OpenXR")
    parser.add_argument("--no-render", action="store_true", help="Disable viewport rendering during the check")
    parser.add_argument("--render-every", type=int, default=1, metavar="N")
    parser.add_argument("--control-every", type=int, default=1, metavar="N")
    parser.add_argument("--refresh-every", type=int, default=1, metavar="N")
    parser.add_argument("--position-scale", type=float, default=1.0, metavar="SCALE")
    parser.add_argument("--rotation-scale", type=float, default=1.0, metavar="SCALE")
    parser.add_argument("--workspace-radius", type=float, default=0.45, metavar="M")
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
    return parser.parse_args()


ARGS = _parse_args()
simulation_app = SimulationApp(
    {
        "headless": ARGS.headless,
        "renderer": "MinimalRendering",
        "minimal_shading_mode": 2,
        "width": 960,
        "height": 540,
        "multi_gpu": False,
        "limit_cpu_threads": 8,
    },
    experience="/isaac-sim/apps/isaacsim.exp.base.xr.vr.kit",
)

import carb  # noqa: E402
import omni.usd  # noqa: E402
from gamepad_ik import (  # noqa: E402
    damped_least_squares_step,
    local_frame_jacobian,
    se3_error_local,
    quat_normalize,
)
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
from isaacsim.replicator.teleop import CoordinateSystem, TeleopManager  # noqa: E402
from isaacsim.replicator.teleop.coordinate_utils import transform_pose  # noqa: E402
from launch_rebot_b601 import ensure_robot_asset  # noqa: E402
from pxr import Gf, UsdPhysics  # noqa: E402
from vr_teleop_math import (  # noqa: E402
    VRCalibration,
    gripper_from_trigger,
    make_calibration,
    quaternion_to_rotation,
    target_from_controller,
    tracking_is_fresh,
    xyzw_to_wxyz,
)


@dataclass(frozen=True)
class JointFrame:
    body0_path: str
    local_position: np.ndarray
    local_orientation: np.ndarray
    axis: np.ndarray


def _quat_from_gf(quaternion: Gf.Quatf | Gf.Quatd) -> np.ndarray:
    return quat_normalize(np.array([quaternion.GetReal(), *quaternion.GetImaginary()], dtype=np.float64))


def _axis_from_token(axis: str) -> np.ndarray:
    vectors = {"X": [1.0, 0.0, 0.0], "Y": [0.0, 1.0, 0.0], "Z": [0.0, 0.0, 1.0]}
    try:
        return np.asarray(vectors[str(axis).upper()], dtype=np.float64)
    except KeyError as exc:
        raise ValueError(f"Unsupported B601 joint axis: {axis!r}") from exc


def _read_joint_frames(stage: object) -> list[JointFrame]:
    frames: list[JointFrame] = []
    for name in ARM_DOFS:
        prim = stage.GetPrimAtPath(f"{ROBOT_ROOT}/Physics/{name}")
        if not prim or not prim.IsValid():
            raise RuntimeError(f"Missing authored B601 joint: {ROBOT_ROOT}/Physics/{name}")
        joint = UsdPhysics.RevoluteJoint(prim)
        body_targets = joint.GetBody0Rel().GetTargets()
        if len(body_targets) != 1:
            raise RuntimeError(f"B601 joint {name} must have one body0 target, got {body_targets}")
        frames.append(
            JointFrame(
                body0_path=str(body_targets[0]),
                local_position=np.asarray(joint.GetLocalPos0Attr().Get(), dtype=np.float64),
                local_orientation=_quat_from_gf(joint.GetLocalRot0Attr().Get()),
                axis=_axis_from_token(str(joint.GetAxisAttr().Get())),
            )
        )
    return frames


class GeometricJacobian:
    """World geometric Jacobian reconstructed from authored B601 joint frames."""

    def __init__(self, frames: list[JointFrame]) -> None:
        self.frames = frames
        self.body_prims = RigidPrim([frame.body0_path for frame in frames])
        self.base_prim = RigidPrim(ARTICULATION_ROOT)
        self.ee_prim = RigidPrim(EE_PATH)

    @staticmethod
    def _quat_to_matrix(quaternion: np.ndarray) -> np.ndarray:
        w, x, y, z = quat_normalize(quaternion)
        return np.array(
            [
                [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
                [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
                [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )

    def base_orientation(self) -> np.ndarray:
        _, orientations = self.base_prim.get_world_poses()
        return quat_normalize(np.asarray(orientations.numpy()[0], dtype=np.float64))

    def evaluate(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        body_positions, body_orientations = self.body_prims.get_world_poses()
        ee_positions, ee_orientations = self.ee_prim.get_world_poses()
        body_positions = body_positions.numpy()
        body_orientations = body_orientations.numpy()
        ee_position = np.asarray(ee_positions.numpy()[0], dtype=np.float64)
        ee_orientation = quat_normalize(np.asarray(ee_orientations.numpy()[0], dtype=np.float64))
        jacobian = np.zeros((6, len(self.frames)), dtype=np.float64)
        for index, frame in enumerate(self.frames):
            body_rotation = self._quat_to_matrix(body_orientations[index])
            joint_position = np.asarray(body_positions[index], dtype=np.float64) + body_rotation @ frame.local_position
            axis_world = body_rotation @ self._quat_to_matrix(frame.local_orientation) @ frame.axis
            jacobian[:3, index] = np.cross(axis_world, ee_position - joint_position)
            jacobian[3:, index] = axis_world
        if not np.isfinite(jacobian).all():
            raise RuntimeError("B601 geometric Jacobian contains non-finite values")
        return ee_position, ee_orientation, jacobian


@dataclass
class VRControllerSnapshot:
    """Latest right-controller pose and trigger state from TeleopManager."""

    position: np.ndarray | None = None
    orientation: np.ndarray | None = None
    trigger: float = 0.0
    last_valid_time: float | None = None
    reset_pressed: bool = False
    _previous_reset: bool = False

    @staticmethod
    def _read_pose(controller: object | None) -> tuple[np.ndarray, np.ndarray] | None:
        if controller is None:
            return None
        aim_pose = getattr(controller, "aim_pose", None)
        if aim_pose is None or not bool(getattr(aim_pose, "is_valid", False)):
            return None
        pose = getattr(aim_pose, "pose", None)
        position = getattr(pose, "position", None)
        orientation = getattr(pose, "orientation", None)
        if position is None or orientation is None:
            return None
        raw_position = (float(position.x), float(position.y), float(position.z))
        raw_orientation = (float(orientation.x), float(orientation.y), float(orientation.z), float(orientation.w))
        converted_position, converted_orientation = transform_pose(
            raw_position,
            raw_orientation,
            CoordinateSystem.ISAAC_SIM,
        )
        if converted_orientation is None:
            return None
        return np.asarray(converted_position, dtype=np.float64), xyzw_to_wxyz(converted_orientation)

    def update(self, left_controller: object | None, right_controller: object | None) -> None:
        now = time.monotonic()
        right_inputs = getattr(right_controller, "inputs", None)
        left_inputs = getattr(left_controller, "inputs", None)
        self.trigger = float(np.clip(getattr(right_inputs, "trigger_value", self.trigger), 0.0, 1.0))
        y_pressed = bool(getattr(left_inputs, "secondary_click", False))
        self.reset_pressed = y_pressed and not self._previous_reset
        self._previous_reset = y_pressed
        pose = self._read_pose(right_controller)
        if pose is None:
            self.position = None
            self.orientation = None
            return
        self.position, self.orientation = pose
        self.last_valid_time = now


class CartesianVRController:
    """B601 local-frame DLS controller driven by a calibrated VR pose."""

    def __init__(
        self,
        robot: Articulation,
        jacobian: GeometricJacobian,
        *,
        dt: float,
        refresh_every: int,
        control_every: int,
        position_scale: float,
        rotation_scale: float,
        workspace_radius: float,
        stale_timeout: float,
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
        self.stale_timeout = float(stale_timeout)
        self.step_count = 0
        position, orientation, current_jacobian = jacobian.evaluate()
        self.current_position = position.copy()
        self.current_orientation = orientation.copy()
        self.current_jacobian = current_jacobian
        self.target_position = position.copy()
        self.target_orientation = orientation.copy()
        self.origin_position = position.copy()
        self.base_rotation = quaternion_to_rotation(jacobian.base_orientation())
        lower, upper = robot.get_dof_limits()
        self.arm_lower = np.asarray(lower.numpy()[0, :6], dtype=np.float64)
        self.arm_upper = np.asarray(upper.numpy()[0, :6], dtype=np.float64)
        self.arm_target = np.asarray(robot.get_dof_positions().numpy()[0, :6], dtype=np.float64)
        self.gripper_target = 0.045
        self.last_sent_gripper: float | None = None
        self.calibration: VRCalibration | None = None

    def calibrate(self, controller_position: np.ndarray, controller_orientation: np.ndarray) -> VRCalibration:
        self.calibration = make_calibration(
            controller_position,
            controller_orientation,
            self.current_position,
            self.current_orientation,
            self.base_rotation,
        )
        self.target_position = self.current_position.copy()
        self.target_orientation = self.current_orientation.copy()
        return self.calibration

    def _refresh(self) -> None:
        position, orientation, jacobian = self.jacobian.evaluate()
        self.current_position = position
        self.current_orientation = orientation
        self.current_jacobian = jacobian
        self.base_rotation = quaternion_to_rotation(self.jacobian.base_orientation())
        self.arm_target = np.asarray(self.robot.get_dof_positions().numpy()[0, :6], dtype=np.float64)

    def _hold_current_pose(self) -> None:
        self.target_position = self.current_position.copy()
        self.target_orientation = self.current_orientation.copy()
        self.arm_target = np.asarray(self.robot.get_dof_positions().numpy()[0, :6], dtype=np.float64)
        self.robot.set_dof_position_targets(self.arm_target, dof_indices=list(range(6)))

    def step(self, snapshot: VRControllerSnapshot, now: float) -> tuple[np.ndarray, np.ndarray]:
        self.step_count += 1
        if self.step_count == 1 or self.step_count % self.refresh_every == 0:
            self._refresh()
        if snapshot.reset_pressed and snapshot.position is not None and snapshot.orientation is not None:
            self.calibrate(snapshot.position, snapshot.orientation)
        fresh = (
            self.calibration is not None
            and snapshot.position is not None
            and snapshot.orientation is not None
            and tracking_is_fresh(snapshot.last_valid_time, now, self.stale_timeout)
        )
        if not fresh:
            self._hold_current_pose()
            return self.arm_target, np.zeros(6, dtype=np.float64)

        self.target_position, self.target_orientation = target_from_controller(
            self.calibration,
            snapshot.position,
            snapshot.orientation,
            position_scale=self.position_scale,
            rotation_scale=self.rotation_scale,
            workspace_radius=self.workspace_radius,
        )
        current_rotation = quaternion_to_rotation(self.current_orientation)
        local_jacobian = local_frame_jacobian(self.current_jacobian, current_rotation)
        error = se3_error_local(
            self.current_position,
            self.current_orientation,
            self.target_position,
            self.target_orientation,
        )
        delta = damped_least_squares_step(
            local_jacobian,
            error,
            damping=1e-6,
            gain=0.5,
            max_step=0.035,
            adaptive_damping=True,
        )
        self.arm_target = np.clip(self.arm_target + delta, self.arm_lower, self.arm_upper)
        if self.step_count == 1 or self.step_count % self.control_every == 0:
            self.robot.set_dof_position_targets(self.arm_target, dof_indices=list(range(6)))

        self.gripper_target = gripper_from_trigger(snapshot.trigger)
        if self.last_sent_gripper is None or abs(self.last_sent_gripper - self.gripper_target) > 1e-6:
            self.robot.set_dof_position_targets(
                [self.gripper_target, self.gripper_target],
                dof_indices=[6, 7],
            )
            self.last_sent_gripper = self.gripper_target
        return self.arm_target, error


def _open_scene(scene_path: Path) -> object:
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


def main() -> None:
    manager: TeleopManager | None = None
    observer = None
    try:
        _validate_args()
        ensure_robot_asset()
        from isaacsim.core.simulation_manager import SimulationManager

        if not SimulationManager.switch_physics_engine("physx", verbose=True):
            raise RuntimeError("Could not switch Isaac Sim to PhysX")
        stage = _open_scene(ARGS.scene)
        frames = _read_joint_frames(stage)
        _configure_position_drives(stage)
        print(f"[rebot_vr] validated B601 root {ROBOT_ROOT} and six joint frames", flush=True)

        world = World()
        robot = Articulation(ARTICULATION_ROOT)
        jacobian = GeometricJacobian(frames)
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
        )
        print("[rebot_vr] PHYSX kitchen scene ready; B601 local-frame VR IK active", flush=True)
        print(f"[rebot_vr] Jacobian shape: {jacobian.evaluate()[2].shape}", flush=True)

        snapshot = VRControllerSnapshot()
        if ARGS.headless:
            for _ in range(4):
                controller.step(snapshot, time.monotonic())
                world.step(render=False)
            print("[rebot_vr] PASS: headless scene/Jacobian/IK check complete", flush=True)
            return

        manager = TeleopManager()
        manager.set_coordinate_system(CoordinateSystem.ISAAC_SIM)
        observer = snapshot.update
        manager.add_controller_inputs_observer(observer)
        if not manager.connect(on_status_changed=lambda status: print(f"[rebot_vr] OpenXR: {status}", flush=True)):
            raise RuntimeError(
                "OpenXR connection failed. Launch with isaac-sim.xr.vr.sh on an XR-capable host "
                "and verify the Meta Quest OpenXR runtime is active."
            )

        print(
            "[rebot_vr] Quest mapping: right aim=EEF, right trigger=gripper, left Y=reset; "
            "move the right controller to calibrate",
            flush=True,
        )
        calibration_deadline = time.monotonic() + ARGS.calibration_timeout
        while simulation_app.is_running() and controller.calibration is None:
            if snapshot.position is not None and snapshot.orientation is not None:
                controller.calibrate(snapshot.position, snapshot.orientation)
                print("[rebot_vr] calibrated controller pose to current EEF", flush=True)
                break
            if time.monotonic() >= calibration_deadline:
                raise RuntimeError(
                    "Timed out waiting for a valid right Quest controller pose; "
                    "check headset tracking and OpenXR runtime."
                )
            world.step(render=False)

        last_time = time.monotonic()
        physics_step = 0
        last_debug = 0.0
        while simulation_app.is_running() and world.is_playing():
            now = time.monotonic()
            controller.dt = min(float(world.get_physics_dt()), max(0.0, now - last_time))
            last_time = now
            controller.step(snapshot, now)
            physics_step += 1
            world.step(render=render and physics_step % ARGS.render_every == 0)
            if ARGS.debug_input and now - last_debug >= 1.0:
                last_debug = now
                fresh = tracking_is_fresh(snapshot.last_valid_time, now, ARGS.stale_timeout)
                print(
                    f"[rebot_vr] tracked={fresh} trigger={snapshot.trigger:.2f} "
                    f"target={np.array2string(controller.target_position, precision=3)} "
                    f"gripper={controller.gripper_target:.3f}",
                    flush=True,
                )
    except Exception as exc:
        print(f"[rebot_vr] ERROR: {exc}", flush=True)
        raise
    finally:
        if manager is not None:
            try:
                if observer is not None:
                    manager.remove_controller_inputs_observer(observer)
                manager.destroy()
            except Exception as exc:  # pragma: no cover - Kit shutdown path
                print(f"[rebot_vr] cleanup warning: {exc}", flush=True)
        simulation_app.close()


if __name__ == "__main__":
    main()
