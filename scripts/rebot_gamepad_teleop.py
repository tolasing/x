"""Gamepad Cartesian teleoperation for the reBot B601 kitchen scene.

The controller maps a standard USB/Xbox-style gamepad to a small Cartesian
twist and solves each incremental command with damped-least-squares Jacobian
IK. This keeps the operator command smooth near singularities while the
selected Isaac Sim physics backend owns contact and deformation physics.

Controls (B601 base frame, independent of the viewport camera):

* left stick: base-frame +X/-X and +Y/-Y translation;
* right/left trigger: base-frame +Z/-Z translation;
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

# The upstream B601 physics layer authors maxForce/limits but omits the
# position-drive gains.  Without these attributes PhysX accepts target writes
# yet applies almost no corrective torque, leaving the arm to fall under
# gravity.  These moderate gains are intentionally below the validated RS arm
# gains and remain capped by the authored joint maxForce values.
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
    parser.add_argument("--headless", action="store_true", help="Run without a local window/controller.")
    parser.add_argument("--no-render", action="store_true", help="Do not render while checking IK.")
    parser.add_argument(
        "--render-every",
        type=int,
        default=1,
        metavar="N",
        help="Render the viewport every N physics steps (default: 1; use 4 to reduce GPU load).",
    )
    parser.add_argument("--profile", action="store_true", help="Print controller and physics step timings.")
    parser.add_argument(
        "--debug-input",
        action="store_true",
        help="Print the connected gamepad identity and sampled values (once per second).",
    )
    parser.add_argument(
        "--keyboard-test",
        action="store_true",
        help="Headless deterministic keyboard-equivalent motion test (W/+X, 30 steps).",
    )
    parser.add_argument(
        "--physics-engine",
        choices=("newton", "physx"),
        default="physx",
        help="Physics backend (default: physx; use newton only when its contact model is required).",
    )
    parser.add_argument(
        "--control-every",
        type=int,
        default=1,
        metavar="N",
        help="Send arm drive targets every N physics steps (default: 1).",
    )
    parser.add_argument(
        "--refresh-every",
        type=int,
        default=0,
        metavar="N",
        help="Refresh measured pose/Jacobian every N control loops (default: auto: 1 PhysX, 4 Newton).",
    )
    parser.add_argument(
        "--deadzone",
        type=float,
        default=0.18,
        metavar="D",
        help="Ignore gamepad axis magnitudes below D (default: 0.18).",
    )
    return parser.parse_args()


ARGS = _parse_args()
simulation_app = SimulationApp(
    {
        "headless": ARGS.headless,
        # The kitchen asset is large enough that RTX lighting is not
        # interactive on this GPU. MinimalRendering keeps the scene visible
        # while avoiding the expensive lighting/material passes.
        "renderer": "MinimalRendering",
        "minimal_shading_mode": 2,  # textured diffuse
        "width": 960,
        "height": 540,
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
    local_frame_jacobian,
    quat_from_rotvec,
    quat_mul,
    quat_normalize,
    se3_error_local,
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

    @staticmethod
    def _enum(*names: str) -> object:
        """Resolve input names across carb.input API versions."""
        for name in names:
            value = getattr(carb.input.GamepadInput, name, None)
            if value is not None:
                return value
        raise RuntimeError(f"carb.input has none of the expected gamepad inputs: {', '.join(names)}")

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
        if ARGS.debug_input:
            print(
                f"[rebot_gamepad] gamepad device: "
                f"{self._input.get_gamepad_name(self._gamepad)!r} "
                f"guid={self._input.get_gamepad_guid(self._gamepad)!r}",
                flush=True,
            )
        self._inputs = {name: self._enum(name) for name in self._AXES}
        self._inputs.update(
            {
                "A": self._enum("A"),
                "B": self._enum("B"),
                # Kit 108 names the Back/Start buttons MENU1/MENU2.
                "START": self._enum("START", "MENU2"),
            }
        )
        self._state = {gamepad_input: 0.0 for gamepad_input in self._inputs.values()}
        self._last_debug_at = 0.0
        self._subscription = self._input.subscribe_to_gamepad_events(self._gamepad, self._on_event)

    def _on_event(self, event: carb.input.GamepadEvent, *_args: object, **_kwargs: object) -> None:
        if event.input in self._state:
            self._state[event.input] = float(event.value)

    def _value(self, name: str) -> float:
        return self._state[self._inputs[name]]

    def _poll(self) -> None:
        """Refresh values directly from Kit's device state.

        Some GLFW gamepad backends enumerate correctly but do not deliver
        buffered callbacks consistently. Polling also handles axes that are
        already non-zero when the subscription is created.
        """
        for gamepad_input in self._state:
            self._state[gamepad_input] = float(self._input.get_gamepad_value(self._gamepad, gamepad_input))

    def command(self) -> GamepadCommand:
        self._poll()
        command = GamepadCommand(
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
        if ARGS.debug_input:
            now = time.monotonic()
            if now - self._last_debug_at >= 1.0:
                self._last_debug_at = now
                print(
                    "[rebot_gamepad] input "
                    f"LX={self._value('LEFT_STICK_RIGHT') - self._value('LEFT_STICK_LEFT'):+.2f} "
                    f"LY={self._value('LEFT_STICK_UP') - self._value('LEFT_STICK_DOWN'):+.2f} "
                    f"RX={self._value('RIGHT_STICK_RIGHT') - self._value('RIGHT_STICK_LEFT'):+.2f} "
                    f"RY={self._value('RIGHT_STICK_DOWN') - self._value('RIGHT_STICK_UP'):+.2f} "
                    f"LT={self._value('LEFT_TRIGGER'):.2f} RT={self._value('RIGHT_TRIGGER'):.2f} "
                    f"A={self._value('A'):.0f} B={self._value('B'):.0f}",
                    flush=True,
                )
        return command

    def close(self) -> None:
        if self._subscription is not None:
            self._input.unsubscribe_to_gamepad_events(self._gamepad, self._subscription)
            self._subscription = None


class GeometricJacobian:
    """World-frame geometric Jacobian from the authored USD joint frames."""

    def __init__(self, stage: object, frames: list[JointFrame]) -> None:
        self.frames = frames
        self.body_prims = RigidPrim([frame.body0_path for frame in frames])
        self.base_prim = RigidPrim(ARTICULATION_ROOT)
        self.ee_prim = RigidPrim(EE_PATH)

    def base_orientation(self) -> np.ndarray:
        """Return the B601 base orientation in world coordinates (wxyz)."""
        _, orientations = self.base_prim.get_world_poses()
        return quat_normalize(np.asarray(orientations.numpy()[0], dtype=np.float64))

    def evaluate(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        evaluate_started = time.perf_counter()
        body_positions, body_orientations = self.body_prims.get_world_poses()
        body_read_elapsed = time.perf_counter() - evaluate_started
        ee_positions, ee_orientations = self.ee_prim.get_world_poses()
        ee_read_elapsed = time.perf_counter() - evaluate_started - body_read_elapsed
        conversion_started = time.perf_counter()
        body_positions = body_positions.numpy()
        body_orientations = body_orientations.numpy()
        ee_position = np.asarray(ee_positions.numpy()[0], dtype=np.float64)
        ee_orientation = quat_normalize(np.asarray(ee_orientations.numpy()[0], dtype=np.float64))
        conversion_elapsed = time.perf_counter() - conversion_started
        jacobian = np.zeros((6, len(self.frames)), dtype=np.float64)
        for index, frame in enumerate(self.frames):
            body_rotation = _quat_to_matrix(body_orientations[index])
            joint_position = np.asarray(body_positions[index], dtype=np.float64) + body_rotation @ frame.local_position
            axis_world = body_rotation @ _quat_to_matrix(frame.local_orientation) @ frame.axis
            jacobian[:3, index] = np.cross(axis_world, ee_position - joint_position)
            jacobian[3:, index] = axis_world
        if not np.isfinite(jacobian).all():
            raise RuntimeError(f"B601 geometric Jacobian contains non-finite values: {jacobian}")
        if ARGS.profile:
            print(
                f"[rebot_gamepad] profile jacobian body_read={body_read_elapsed * 1000.0:.1f}ms "
                f"ee_read={ee_read_elapsed * 1000.0:.1f}ms "
                f"conversion={conversion_elapsed * 1000.0:.1f}ms "
                f"total={(time.perf_counter() - evaluate_started) * 1000.0:.1f}ms",
                flush=True,
            )
        return ee_position, ee_orientation, jacobian


class CartesianGamepadController:
    """Position-target controller driven by the reBotArm LOCAL-frame DLS IK.

    The linked controller solves ``J_LOCAL * dq = log6(T_current^-1 *
    T_target)``.  The USD stage still supplies the measured world Jacobian,
    so this class performs the equivalent body-frame conversion before the
    DLS step.
    """

    def __init__(
        self,
        robot: Articulation,
        jacobian: GeometricJacobian,
        *,
        dt: float,
        refresh_every: int = 1,
        control_every: int = 4,
        deadzone: float = 0.18,
    ) -> None:
        if robot.dof_names != ARM_DOFS + GRIPPER_DOFS:
            raise RuntimeError(f"Unexpected B601 DOF order: {robot.dof_names}")
        self.robot = robot
        self.jacobian = jacobian
        self.dt = float(dt)
        self._refresh_every = max(1, int(refresh_every))
        self._control_every = max(1, int(control_every))
        self._deadzone = float(deadzone)
        if not 0.0 <= self._deadzone < 1.0:
            raise ValueError("deadzone must be in [0, 1)")
        self._step_count = 0
        ee_position, ee_orientation, initial_jacobian = jacobian.evaluate()
        self.target_position = ee_position.copy()
        self.target_orientation = ee_orientation.copy()
        self._current_position = ee_position.copy()
        self._current_orientation = ee_orientation.copy()
        self._current_jacobian = initial_jacobian
        self._base_rotation = _quat_to_matrix(jacobian.base_orientation())
        self.origin_position = ee_position.copy()
        self._gripper_target = 0.045
        self._last_sent_gripper_target: float | None = None
        self._previous_reset = False
        lower, upper = robot.get_dof_limits()
        self._arm_lower = np.asarray(lower.numpy()[0, :6], dtype=np.float64)
        self._arm_upper = np.asarray(upper.numpy()[0, :6], dtype=np.float64)
        self._arm_target = np.asarray(robot.get_dof_positions().numpy()[0, :6], dtype=np.float64)
        self._last_debug_at = 0.0
        self._last_debug_target = self._arm_target.copy()
        self._last_debug_measured = self._arm_target.copy()
        self._last_command_active = False

    def _reset_target(self, position: np.ndarray, orientation: np.ndarray) -> None:
        self.target_position = position.copy()
        self.target_orientation = orientation.copy()

    def step(self, command: GamepadCommand) -> tuple[np.ndarray, np.ndarray]:
        self._step_count += 1
        refresh = self._step_count == 1 or self._step_count % self._refresh_every == 0
        if refresh:
            # Warp arrays are on CUDA under Newton. Their NumPy conversion is
            # an expensive synchronization, so do it periodically instead of
            # blocking every interactive tick.
            current_position, current_orientation, jacobian = self.jacobian.evaluate()
            self._current_position = current_position
            self._current_orientation = current_orientation
            self._current_jacobian = jacobian
            self._base_rotation = _quat_to_matrix(self.jacobian.base_orientation())
            self._arm_target = np.asarray(self.robot.get_dof_positions().numpy()[0, :6], dtype=np.float64)
        else:
            current_position = self._current_position
            current_orientation = self._current_orientation
            jacobian = self._current_jacobian
        if command.reset_pressed and not self._previous_reset:
            self._reset_target(current_position, current_orientation)
        self._previous_reset = command.reset_pressed

        twist_base = command.twist(translation_speed=0.12, rotation_speed=0.8, deadzone=self._deadzone)
        # The Jacobian and Cartesian error below are world-frame quantities.
        # Convert the operator command from the fixed B601 base frame once,
        # so moving the viewport camera cannot change the control directions.
        twist = np.concatenate(
            [self._base_rotation @ twist_base[:3], self._base_rotation @ twist_base[3:]]
        )
        command_active = bool(np.linalg.norm(twist) > 1e-5)
        if command_active:
            self.target_position += twist[:3] * self.dt
            self.target_position = np.clip(self.target_position, self.origin_position - 0.45, self.origin_position + 0.45)
            self.target_orientation = quat_mul(quat_from_rotvec(twist[3:] * self.dt), self.target_orientation)
        else:
            # This is a velocity-style teleop control: releasing the stick
            # stops the arm at its current pose instead of leaving a stale
            # Cartesian position target that keeps moving autonomously.
            self._reset_target(current_position, current_orientation)
            if self._last_command_active:
                self._arm_target = np.asarray(self.robot.get_dof_positions().numpy()[0, :6], dtype=np.float64)
        self._last_command_active = command_active

        current_rotation = _quat_to_matrix(current_orientation)
        local_jacobian = local_frame_jacobian(jacobian, current_rotation)
        # Match vectorBH6/reBotArm_control_py: LOCAL Jacobian plus
        # log6(T_current.inverse() * T_target) error, with adaptive damping.
        error = se3_error_local(
            current_position,
            current_orientation,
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
        arm_target = np.clip(self._arm_target + delta, self._arm_lower, self._arm_upper)
        self._arm_target = arm_target
        arm_set_elapsed = 0.0
        if self._step_count == 1 or self._step_count % self._control_every == 0:
            arm_set_started = time.perf_counter()
            self.robot.set_dof_position_targets(arm_target, dof_indices=list(range(6)))
            arm_set_elapsed = time.perf_counter() - arm_set_started

        if command.close_pressed:
            self._gripper_target = 0.008
        elif command.open_pressed:
            self._gripper_target = 0.045
        gripper_set_elapsed = 0.0
        if self._last_sent_gripper_target != self._gripper_target:
            gripper_set_started = time.perf_counter()
            self.robot.set_dof_position_targets([self._gripper_target, self._gripper_target], dof_indices=[6, 7])
            gripper_set_elapsed = time.perf_counter() - gripper_set_started
            self._last_sent_gripper_target = self._gripper_target
        if ARGS.profile:
            print(
                f"[rebot_gamepad] profile targets arm_set={arm_set_elapsed * 1000.0:.1f}ms "
                f"gripper_set={gripper_set_elapsed * 1000.0:.1f}ms",
                flush=True,
            )
        if ARGS.debug_input and np.linalg.norm(twist) > 1e-5:
            now = time.monotonic()
            if now - self._last_debug_at >= 0.5:
                target_delta = float(np.linalg.norm(self._arm_target - self._last_debug_target))
                measured = np.asarray(self.robot.get_dof_positions().numpy()[0, :6], dtype=np.float64)
                measured_delta = float(np.linalg.norm(measured - self._last_debug_measured))
                target_error = float(np.linalg.norm(measured - self._arm_target))
                self._last_debug_at = now
                self._last_debug_target = self._arm_target.copy()
                self._last_debug_measured = measured
                print(
                    f"[rebot_gamepad] command active base_twist={np.array2string(twist_base, precision=3)} "
                    f"world_twist={np.array2string(twist, precision=3)} "
                    f"arm_target_delta={target_delta:.6f} "
                    f"joint_delta={measured_delta:.6f} target_error={target_error:.6f} "
                    f"arm_target={np.array2string(self._arm_target, precision=3)}",
                    flush=True,
                )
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


def _configure_fast_viewport() -> None:
    """Reapply interactive render settings after the USD stage is opened.

    The authored kitchen asset contains a RenderProduct prim selecting
    RealTimePathTracing at 1280x720. That authored value overrides
    SimulationApp's startup renderer, so change the actual USD render product
    as well as the Kit settings.
    """
    settings = carb.settings.get_settings()
    settings.set("/rtx/rendermode", "MinimalRendering")
    settings.set("/rtx/minimal/mode", 2)  # textured diffuse
    settings.set("/app/renderer/resolution/width", 960)
    settings.set("/app/renderer/resolution/height", 540)
    stage = omni.usd.get_context().get_stage()
    render_product = stage.GetPrimAtPath(
        "/Render/OmniverseKit/HydraTextures/omni_kit_widget_viewport_ViewportTexture_0"
    )
    if render_product and render_product.IsValid():
        render_mode = render_product.GetAttribute("omni:rtx:rendermode")
        if render_mode:
            render_mode.Set("MinimalRendering")
        resolution = render_product.GetAttribute("resolution")
        if resolution:
            resolution.Set(Gf.Vec2i(960, 540))
        print("[rebot_gamepad] viewport override: MinimalRendering 960x540", flush=True)


def _configure_newton_contacts(max_contacts: int = 1024) -> None:
    """Raise Newton's MuJoCo contact buffer for the dense kitchen scene."""
    import isaacsim.physics.newton as newton

    newton_stage = newton.acquire_stage()
    if newton_stage is None:
        raise RuntimeError("Newton stage is unavailable; cannot configure contact capacity")
    newton_stage.cfg.solver_cfg.nconmax = int(max_contacts)
    print(f"[rebot_gamepad] Newton contact capacity: nconmax={max_contacts}", flush=True)


def _configure_position_drives(stage: object) -> None:
    """Ensure the B601 joints have active position drives on both backends."""
    configured: list[str] = []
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
        configured.append(f"{joint_name}={stiffness:g}/{damping:g}")
    print(f"[rebot_gamepad] position drives configured (stiffness/damping): {', '.join(configured)}", flush=True)


def main() -> None:
    try:
        if ARGS.render_every < 1:
            raise ValueError("--render-every must be at least 1")
        if ARGS.control_every < 1:
            raise ValueError("--control-every must be at least 1")
        if ARGS.refresh_every < 0:
            raise ValueError("--refresh-every must be non-negative (0 selects the backend default)")
        if not 0.0 <= ARGS.deadzone < 1.0:
            raise ValueError("--deadzone must be in [0, 1)")
        # Materialize the embedded Seeed payload before opening kitchen_scene.usd
        # on a clean checkout; no second robot reference is added.
        ensure_robot_asset()
        from isaacsim.core.simulation_manager import SimulationManager

        if ARGS.physics_engine == "newton":
            if not enable_newton_physics():
                raise RuntimeError("Could not enable Isaac Sim Newton physics")
        elif not SimulationManager.switch_physics_engine("physx", verbose=True):
            raise RuntimeError("Could not switch Isaac Sim to PhysX")
        stage = _open_scene(ARGS.scene)
        _configure_fast_viewport()
        if ARGS.physics_engine == "newton":
            _configure_newton_contacts()
        frames = _read_joint_frames(stage)
        _configure_position_drives(stage)
        print(f"[rebot_gamepad] validated B601 root {ROBOT_ROOT} and six joint frames", flush=True)

        world = World()
        robot = Articulation(ARTICULATION_ROOT)
        jacobian = GeometricJacobian(stage, frames)
        render = not ARGS.no_render
        world.reset()
        world.step(render=render)
        if not world.is_playing():
            raise RuntimeError("Physics timeline did not start; click Play or check the selected physics backend")
        controller = CartesianGamepadController(
            robot,
            jacobian,
            dt=float(world.get_physics_dt()),
            refresh_every=(
                ARGS.refresh_every
                if ARGS.refresh_every > 0
                else (4 if ARGS.physics_engine == "newton" else 1)
            ),
            control_every=ARGS.control_every,
            deadzone=ARGS.deadzone,
        )
        print(
            f"[rebot_gamepad] {ARGS.physics_engine.upper()} kitchen scene ready; "
            "reBotArm LOCAL-frame DLS IK active",
            flush=True,
        )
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
            test_steps = 30 if ARGS.keyboard_test else 4
            initial_target = controller._arm_target.copy()
            initial_joints = np.asarray(robot.get_dof_positions().numpy()[0, :6], dtype=np.float64)
            final_target = initial_target.copy()
            peak_target_delta = 0.0
            for step_index in range(test_steps):
                if not simulation_app.is_running():
                    raise RuntimeError("Isaac Sim stopped during the headless gamepad IK check")
                # A deterministic W-key equivalent drives base-frame +X for the first
                # half of the test, then releases it to check settling.
                test_command = (
                    GamepadCommand(left_up=1.0)
                    if ARGS.keyboard_test and step_index < test_steps // 2
                    else GamepadCommand()
                )
                controller_started = time.perf_counter()
                final_target, _ = controller.step(test_command)
                controller_elapsed = time.perf_counter() - controller_started
                step_started = time.perf_counter()
                world.step(render=False)
                step_elapsed = time.perf_counter() - step_started
                if ARGS.keyboard_test:
                    peak_target_delta = max(
                        peak_target_delta,
                        float(np.linalg.norm(final_target - initial_target)),
                    )
                if ARGS.profile:
                    print(
                        f"[rebot_gamepad] profile step={step_index + 1} "
                        f"controller={controller_elapsed * 1000.0:.1f}ms "
                        f"world_step={step_elapsed * 1000.0:.1f}ms",
                        flush=True,
                    )
            if ARGS.keyboard_test:
                target_delta = peak_target_delta
                measured_joints = np.asarray(robot.get_dof_positions().numpy()[0, :6], dtype=np.float64)
                measured_delta = float(np.linalg.norm(measured_joints - initial_joints))
                tracking_error = float(np.linalg.norm(measured_joints - final_target))
                if target_delta <= 1e-5:
                    raise RuntimeError("Keyboard motion test failed: controller target did not change")
                if measured_delta <= 1e-4:
                    raise RuntimeError(
                        "Keyboard motion test failed: joint positions did not respond to the position drives"
                    )
                print(
                    f"[rebot_gamepad] PASS: keyboard motion test target_delta={target_delta:.6f} "
                    f"joint_delta={measured_delta:.6f} tracking_error={tracking_error:.6f}",
                    flush=True,
                )
                return
            print("[rebot_gamepad] PASS: headless scene/Jacobian/IK check complete", flush=True)
            return

        last_time = time.monotonic()
        physics_step = 0
        while simulation_app.is_running():
            # A user pressing Stop (or closing the app) tears down the physics
            # tensor entity before Kit fully reports that the app stopped.
            # Never issue articulation reads/writes after that transition.
            if not world.is_playing():
                break
            now = time.monotonic()
            # Physics uses a fixed dt; wall-clock time is only used to avoid
            # accumulating a giant command when a debugger pauses the app.
            dt = min(float(world.get_physics_dt()), max(0.0, now - last_time))
            last_time = now
            command = gamepad.command() if gamepad is not None else GamepadCommand()
            controller.dt = dt if dt > 0.0 else float(world.get_physics_dt())
            controller_started = time.perf_counter()
            controller.step(command)
            controller_elapsed = time.perf_counter() - controller_started
            physics_step += 1
            # Viewport rendering is substantially more expensive than physics
            # stepping. Keep physics/input responsive while
            # refreshing the displayed frame at a usable rate.
            step_started = time.perf_counter()
            world.step(render=render and physics_step % ARGS.render_every == 0)
            step_elapsed = time.perf_counter() - step_started
            if ARGS.profile and (physics_step <= 3 or physics_step % 30 == 0):
                print(
                    f"[rebot_gamepad] profile step={physics_step} "
                    f"controller={controller_elapsed * 1000.0:.1f}ms "
                    f"world_step={step_elapsed * 1000.0:.1f}ms",
                    flush=True,
                )
    except Exception as exc:
        print(f"[rebot_gamepad] ERROR: {exc}", file=sys.stderr, flush=True)
        raise
    finally:
        if "gamepad" in locals() and gamepad is not None:
            gamepad.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
