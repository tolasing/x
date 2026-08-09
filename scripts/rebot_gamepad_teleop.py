"""Gamepad Cartesian teleoperation for the reBot B601 kitchen scene.

The controller maps a standard USB/Xbox-style gamepad to a small Cartesian
twist and solves each incremental command with damped-least-squares Jacobian
IK.  This keeps the operator command smooth near singularities while Newton
continues to own contact and deformation physics.

Controls (world frame, authored kitchen scene):

* left stick: +X/-X and +Y/-Y translation;
* right/left trigger: +Z/-Z translation;
* right stick: pitch/yaw;
* right/left shoulder: roll;
* A/B: close/open both gripper fingers;
* Start: reset the Cartesian target to the current end-effector pose.

Run with a local desktop window because Isaac Sim's standard gamepad device is
provided by the Kit app window:

    /isaac-sim/python.sh scripts/rebot_gamepad_teleop.py

Use ``--headless`` for a scene/IK startup check without a controller.
"""

from __future__ import annotations

import argparse
import sys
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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--headless", action="store_true", help="Run without a local window/controller.")
    parser.add_argument("--no-render", action="store_true", help="Do not render while checking IK.")
    return parser.parse_args()


ARGS = _parse_args()
simulation_app = SimulationApp(
    {
        "headless": ARGS.headless,
        "renderer": "RaytracedLighting",
        "width": 1280,
        "height": 720,
        "multi_gpu": False,
        "limit_cpu_threads": 8,
    },
    experience="/isaac-sim/apps/isaacsim.exp.full.newton.kit",
)

import carb  # noqa: E402
import omni.appwindow  # noqa: E402
import omni.usd  # noqa: E402
from gamepad_ik import (  # noqa: E402
    GamepadCommand,
    damped_least_squares_step,
    quat_error_rotvec,
    quat_from_rotvec,
    quat_mul,
    quat_normalize,
)
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
from isaacsim.core.utils.viewports import set_camera_view  # noqa: E402
from launch_rebot_b601 import ensure_robot_asset  # noqa: E402
from newton_backend import enable_newton_physics  # noqa: E402
from pxr import Gf, UsdPhysics  # noqa: E402


@dataclass(frozen=True)
class JointFrame:
    """Authored USD frame for one revolute arm joint."""

    body0_path: str
    local_position: np.ndarray
    local_orientation: np.ndarray
    axis: np.ndarray


def _quat_from_gf(quaternion: Gf.Quatf | Gf.Quatd) -> np.ndarray:
    return quat_normalize(
        np.array(
            [quaternion.GetReal(), *quaternion.GetImaginary()],
            dtype=np.float64,
        )
    )


def _axis_from_token(axis: str) -> np.ndarray:
    vectors = {"X": [1.0, 0.0, 0.0], "Y": [0.0, 1.0, 0.0], "Z": [0.0, 0.0, 1.0]}
    try:
        return np.asarray(vectors[str(axis).upper()], dtype=np.float64)
    except KeyError as exc:
        raise ValueError(f"Unsupported B601 joint axis: {axis!r}") from exc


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


def _read_joint_frames(stage: object) -> list[JointFrame]:
    frames: list[JointFrame] = []
    for name in ARM_DOFS:
        prim = stage.GetPrimAtPath(f"{ROBOT_ROOT}/Physics/{name}")
        if not prim or not prim.IsValid():
            raise RuntimeError(f"Missing authored B601 joint: {ROBOT_ROOT}/Physics/{name}")
        # RevoluteJoint exposes the authored axis in addition to the common
        # body/frame attributes on the base Joint schema.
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


class GamepadInput:
    """Small carb.input adapter with signed axis and button state."""

    _AXES = (
        "LEFT_STICK_UP",
        "LEFT_STICK_DOWN",
        "LEFT_STICK_LEFT",
        "LEFT_STICK_RIGHT",
        "RIGHT_STICK_UP",
        "RIGHT_STICK_DOWN",
        "RIGHT_STICK_LEFT",
        "RIGHT_STICK_RIGHT",
        "LEFT_TRIGGER",
        "RIGHT_TRIGGER",
        "LEFT_SHOULDER",
        "RIGHT_SHOULDER",
    )

    def __init__(self) -> None:
        self._input = carb.input.acquire_input_interface()
        app_window = omni.appwindow.get_default_app_window()
        if app_window is None:
            raise RuntimeError("Isaac Sim has no app window; run without --headless to use a gamepad")
        self._gamepad = app_window.get_gamepad(0)
        if self._gamepad is None:
            input_nodes = sorted(str(path) for path in Path("/dev/input").glob("event*"))
            if not input_nodes:
                hint = "the container has no /dev/input nodes; recreate it with the evdev mapping in .devcontainer/x"
            else:
                hint = "input nodes exist but Kit did not enumerate a gamepad; verify the host controller is paired"
            raise RuntimeError(f"No gamepad 0 is available to Isaac Sim ({hint})")
        self._state = {getattr(carb.input.GamepadInput, name): 0.0 for name in self._AXES}
        self._state.update(
            {
                carb.input.GamepadInput.A: 0.0,
                carb.input.GamepadInput.B: 0.0,
                carb.input.GamepadInput.START: 0.0,
            }
        )
        self._subscription = self._input.subscribe_to_gamepad_events(self._gamepad, self._on_event)

    def _on_event(self, event: carb.input.GamepadEvent, *_args: object, **_kwargs: object) -> None:
        if event.input in self._state:
            self._state[event.input] = float(event.value)

    def _value(self, name: str) -> float:
        return self._state[getattr(carb.input.GamepadInput, name)]

    def command(self) -> GamepadCommand:
        return GamepadCommand(
            left_up=self._value("LEFT_STICK_UP"),
            left_down=self._value("LEFT_STICK_DOWN"),
            left_left=self._value("LEFT_STICK_LEFT"),
            left_right=self._value("LEFT_STICK_RIGHT"),
            right_up=self._value("RIGHT_STICK_UP"),
            right_down=self._value("RIGHT_STICK_DOWN"),
            right_left=self._value("RIGHT_STICK_LEFT"),
            right_right=self._value("RIGHT_STICK_RIGHT"),
            left_trigger=self._value("LEFT_TRIGGER"),
            right_trigger=self._value("RIGHT_TRIGGER"),
            left_shoulder=self._value("LEFT_SHOULDER"),
            right_shoulder=self._value("RIGHT_SHOULDER"),
            open_pressed=self._value("B") > 0.5,
            close_pressed=self._value("A") > 0.5,
            reset_pressed=self._value("START") > 0.5,
        )

    def close(self) -> None:
        if self._subscription is not None:
            self._input.unsubscribe_to_gamepad_events(self._gamepad, self._subscription)
            self._subscription = None


class GeometricJacobian:
    """World-frame geometric Jacobian from the authored USD joint frames."""

    def __init__(self, stage: object, frames: list[JointFrame]) -> None:
        self.frames = frames
        self.body_prims = RigidPrim([frame.body0_path for frame in frames])
        self.ee_prim = RigidPrim(EE_PATH)

    def evaluate(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        body_positions, body_orientations = self.body_prims.get_world_poses()
        ee_positions, ee_orientations = self.ee_prim.get_world_poses()
        body_positions = body_positions.numpy()
        body_orientations = body_orientations.numpy()
        ee_position = np.asarray(ee_positions.numpy()[0], dtype=np.float64)
        ee_orientation = quat_normalize(np.asarray(ee_orientations.numpy()[0], dtype=np.float64))
        jacobian = np.zeros((6, len(self.frames)), dtype=np.float64)
        for index, frame in enumerate(self.frames):
            body_rotation = _quat_to_matrix(body_orientations[index])
            joint_position = np.asarray(body_positions[index], dtype=np.float64) + body_rotation @ frame.local_position
            axis_world = body_rotation @ _quat_to_matrix(frame.local_orientation) @ frame.axis
            jacobian[:3, index] = np.cross(axis_world, ee_position - joint_position)
            jacobian[3:, index] = axis_world
        if not np.isfinite(jacobian).all():
            raise RuntimeError(f"B601 geometric Jacobian contains non-finite values: {jacobian}")
        return ee_position, ee_orientation, jacobian


class CartesianGamepadController:
    """Position-target controller driven by a bounded Cartesian DLS step."""

    def __init__(self, robot: Articulation, jacobian: GeometricJacobian, *, dt: float) -> None:
        if robot.dof_names != ARM_DOFS + GRIPPER_DOFS:
            raise RuntimeError(f"Unexpected B601 DOF order: {robot.dof_names}")
        self.robot = robot
        self.jacobian = jacobian
        self.dt = float(dt)
        ee_position, ee_orientation, _ = jacobian.evaluate()
        self.target_position = ee_position.copy()
        self.target_orientation = ee_orientation.copy()
        self.origin_position = ee_position.copy()
        self._gripper_target = 0.045
        self._previous_reset = False
        lower, upper = robot.get_dof_limits()
        self._arm_lower = np.asarray(lower.numpy()[0, :6], dtype=np.float64)
        self._arm_upper = np.asarray(upper.numpy()[0, :6], dtype=np.float64)

    def _reset_target(self, position: np.ndarray, orientation: np.ndarray) -> None:
        self.target_position = position.copy()
        self.target_orientation = orientation.copy()

    def step(self, command: GamepadCommand) -> tuple[np.ndarray, np.ndarray]:
        current_position, current_orientation, jacobian = self.jacobian.evaluate()
        if command.reset_pressed and not self._previous_reset:
            self._reset_target(current_position, current_orientation)
        self._previous_reset = command.reset_pressed

        twist = command.twist(translation_speed=0.12, rotation_speed=0.8)
        self.target_position += twist[:3] * self.dt
        self.target_position = np.clip(self.target_position, self.origin_position - 0.45, self.origin_position + 0.45)
        self.target_orientation = quat_mul(quat_from_rotvec(twist[3:] * self.dt), self.target_orientation)

        error = np.concatenate(
            [
                self.target_position - current_position,
                quat_error_rotvec(self.target_orientation, current_orientation),
            ]
        )
        delta = damped_least_squares_step(jacobian, error, damping=0.08, gain=0.8, max_step=0.035)
        current_joints = np.asarray(self.robot.get_dof_positions().numpy()[0, :6], dtype=np.float64)
        arm_target = np.clip(current_joints + delta, self._arm_lower, self._arm_upper)
        self.robot.set_dof_position_targets(arm_target, dof_indices=list(range(6)))

        if command.close_pressed:
            self._gripper_target = 0.008
        elif command.open_pressed:
            self._gripper_target = 0.045
        self.robot.set_dof_position_targets([self._gripper_target, self._gripper_target], dof_indices=[6, 7])
        return arm_target, error


def _open_scene(scene_path: Path) -> object:
    if not scene_path.is_file():
        raise FileNotFoundError(f"Kitchen scene does not exist: {scene_path}")
    context = omni.usd.get_context()
    print(f"[rebot_gamepad] opening authored scene: {scene_path}", flush=True)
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


def _configure_newton_contacts(max_contacts: int = 1024) -> None:
    """Raise Newton's MuJoCo contact buffer for the dense kitchen scene."""
    import isaacsim.physics.newton as newton

    newton_stage = newton.acquire_stage()
    if newton_stage is None:
        raise RuntimeError("Newton stage is unavailable; cannot configure contact capacity")
    newton_stage.cfg.solver_cfg.nconmax = int(max_contacts)
    print(f"[rebot_gamepad] Newton contact capacity: nconmax={max_contacts}", flush=True)


def main() -> None:
    try:
        # Materialize the embedded Seeed payload before opening kitchen_scene.usd
        # on a clean checkout; no second robot reference is added.
        ensure_robot_asset()
        if not enable_newton_physics():
            raise RuntimeError("Could not enable Isaac Sim Newton physics")
        stage = _open_scene(ARGS.scene)
        _configure_newton_contacts()
        frames = _read_joint_frames(stage)
        print(f"[rebot_gamepad] validated B601 root {ROBOT_ROOT} and six joint frames", flush=True)

        world = World()
        robot = Articulation(ARTICULATION_ROOT)
        jacobian = GeometricJacobian(stage, frames)
        render = not ARGS.no_render
        world.reset()
        world.step(render=render)
        controller = CartesianGamepadController(robot, jacobian, dt=float(world.get_physics_dt()))
        print("[rebot_gamepad] Newton kitchen scene ready; geometric Jacobian IK active", flush=True)
        print(f"[rebot_gamepad] Jacobian shape: {jacobian.evaluate()[2].shape}", flush=True)

        gamepad = None if ARGS.headless else GamepadInput()
        if gamepad is None:
            print("[rebot_gamepad] no gamepad input (--headless); holding the B601 home pose", flush=True)
        else:
            print("[rebot_gamepad] gamepad connected: sticks=Cartesian, A/B=gripper, Start=reset", flush=True)
            set_camera_view(
                eye=[1.8, 1.7, 1.35],
                target=[0.0, 0.66, 0.9],
                camera_prim_path="/OmniverseKit_Persp",
            )

        if ARGS.headless:
            for _ in range(4):
                if not simulation_app.is_running():
                    raise RuntimeError("Isaac Sim stopped during the headless gamepad IK check")
                controller.step(GamepadCommand())
                world.step(render=False)
            print("[rebot_gamepad] PASS: headless scene/Jacobian/IK check complete", flush=True)
            return

        last_time = time.monotonic()
        while simulation_app.is_running():
            now = time.monotonic()
            # Physics uses a fixed dt; wall-clock time is only used to avoid
            # accumulating a giant command when a debugger pauses the app.
            dt = min(float(world.get_physics_dt()), max(0.0, now - last_time))
            last_time = now
            command = gamepad.command() if gamepad is not None else GamepadCommand()
            controller.dt = dt if dt > 0.0 else float(world.get_physics_dt())
            controller.step(command)
            world.step(render=render)
    except Exception as exc:
        print(f"[rebot_gamepad] ERROR: {exc}", file=sys.stderr, flush=True)
        raise
    finally:
        if "gamepad" in locals() and gamepad is not None:
            gamepad.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
