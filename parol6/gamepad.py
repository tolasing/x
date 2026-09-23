"""Cartesian end-effector teleoperation of the PAROL6 arm from a gamepad.
Keeps every Isaac import function-local, so it is testable end to end on a plain interpreter."""

from __future__ import annotations

import numpy as np

from parol6.gripper import JAW_CLOSED_M, JAW_JOINT_NAMES, JAW_OPEN_M
from parol6.robot import ARM_JOINT_NAMES, RAIL_JOINT_NAME
from parol6.robot import RAIL_AXIS_LOCAL as _RAIL_AXIS_LOCAL
from parol6.teleop_math import (
    advance_polar_target,
    apply_command_frame,
    clamp_above_floor,
    jaw_targets,
    leash_rotation,
    leash_translation,
    orientation_floor,
    rodrigues_exp,
    tcp_from_tool,
    tcp_offset_vector,
    tool_from_tcp,
)

COMMAND_FRAMES = ("polar", "base", "tool-yaw", "tool")
# "tcp" and "frame" coincide until a tool sets flange_frame()'s offset to nonzero.
TOOL_POINTS = ("tcp", "frame")


def _as_numpy(value) -> np.ndarray:
    """Accept a torch tensor (real Se3Gamepad) or a plain array (the stub)."""
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value, dtype=np.float64)


def _as_float(value) -> float:
    return float(value.item() if hasattr(value, "item") else value)


class ScriptedGamepadStub:
    """Fake Se3Gamepad replaying a fixed schedule, for headless diagnostics.
    Returns a plain numpy array rather than a torch tensor, so this path needs no Isaac Lab."""

    def __init__(self, schedule: list[tuple[str, int, np.ndarray]]) -> None:
        self.schedule = schedule
        self.phase_index = 0
        self.tick_in_phase = 0

    def advance(self) -> np.ndarray:
        if self.phase_index >= len(self.schedule):
            # 8 wide: ..., gripper open, rail at rest.
            return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float64)
        _, count, vector = self.schedule[self.phase_index]
        self.tick_in_phase += 1
        if self.tick_in_phase >= count:
            self.phase_index += 1
            self.tick_in_phase = 0
        return np.asarray(vector, dtype=np.float64)

    def reset(self) -> None:
        self.phase_index = 0
        self.tick_in_phase = 0


class RailGamepad:
    """``Se3Gamepad`` plus a rail channel, as one 8-wide ``advance()``.
    Rail read off the triggers separately, since ``Se3Gamepad``'s own vector caps at seven."""

    def __init__(self, se3, *, rail_speed: float, deadzone: float, debug_input: bool = False):
        # Both function-local, so this module still imports on plain Python with no Isaac Sim.
        from parol6.gamepad_ik import apply_deadzone
        from parol6.gamepad_input import GamepadInput

        self._apply_deadzone = apply_deadzone
        self._se3 = se3
        self._pad = GamepadInput(debug_input=bool(debug_input), log_prefix="[parol6_teleop]")
        self.rail_speed = float(rail_speed)
        self.deadzone = float(deadzone)

    def advance(self) -> np.ndarray:
        command = np.asarray(_as_numpy(self._se3.advance()), dtype=np.float64)
        pad = self._pad.command()
        # Right trigger drives +rail, left drives -rail; deadzone rescales the remainder to 0..1.
        raw = float(pad.right_trigger) - float(pad.left_trigger)
        rail = self._apply_deadzone(raw, self.deadzone) * self.rail_speed
        return np.concatenate((command, [rail]))

    def reset(self) -> None:
        self._se3.reset()


# The rail's direction in the solver's root frame, from the URDF writer's own constant.
RAIL_AXIS_LOCAL = np.array(_RAIL_AXIS_LOCAL, dtype=np.float64)


class Parol6GamepadController:
    """Drive the PAROL6 flange from an Isaac Lab Se3Gamepad through Pinocchio IK.
    ``Se3Gamepad.advance()`` has no dt scaling, so sensitivities are rates multiplied by dt."""

    def __init__(
        self,
        robot,
        solver,
        *,
        mount_position,
        # The mount's world rotation; defaults to identity for stub-driven tests.
        mount_rotation=None,
        flange,
        deadzone: float,
        # Metres per second of carriage at full trigger, well under the rail's own 0.5 m/s limit.
        rail_speed: float = 0.25,
        pos_sensitivity: float,
        rot_sensitivity: float,
        lead_limit: float,
        tool_floor_z: float,
        level_floor_z: float,
        flat_floor: bool = False,
        command_frame: str = "polar",
        tool_point: str = "tcp",
        device: str = "cpu",
        gamepad_override: object | None = None,
    ) -> None:
        import pinocchio as pin

        if command_frame not in COMMAND_FRAMES:
            raise ValueError(f"command_frame must be one of {COMMAND_FRAMES}")
        if tool_point not in TOOL_POINTS:
            raise ValueError(f"tool_point must be one of {TOOL_POINTS}")

        self._pin = pin
        self.robot = robot
        self.solver = solver
        self.flange = flange

        # Resolve every DOF by name, never by index -- upstream's L1..L6 joint names
        # collide with its own link names, and parol6_robot renames them.
        dof_names = list(robot.dof_names)
        missing = [name for name in ARM_JOINT_NAMES if name not in dof_names]
        if missing:
            raise RuntimeError(f"PAROL6 articulation is missing DOFs {missing}: {dof_names}")
        self.dof_names = dof_names
        # Taken from the solver, not restated, so the vector it returns can't be
        # written into the wrong DOFs by two independent lists agreeing only by luck.
        self.chain_dof_names = list(solver.controlled_dof_names)
        absent = [name for name in self.chain_dof_names if name not in dof_names]
        if absent:
            raise RuntimeError(
                f"the solver controls {absent}, which this articulation does not have: "
                f"{dof_names}. The derived URDF and the composed robot disagree; "
                "re-derive rather than dropping the joints"
            )
        self.chain_dof_indices = [dof_names.index(name) for name in self.chain_dof_names]
        # The rail, resolved against the articulation rather than the chain; absent
        # is allowed, so a rail-less build still drives.
        self.rail_dof_index = (
            dof_names.index(RAIL_JOINT_NAME) if RAIL_JOINT_NAME in dof_names else None
        )
        # Whether the SOLVER owns the rail; False by default since the minimum-norm step
        # prefers the prismatic column (magnitude 1) over this arm's 0.1-0.35 revolute columns.
        self.rail_in_chain = RAIL_JOINT_NAME in self.chain_dof_names
        self.rail_chain_index = (
            self.chain_dof_names.index(RAIL_JOINT_NAME) if self.rail_in_chain else None
        )
        if self.rail_dof_index is not None and not self.rail_in_chain:
            # The arm is solved about the carriage, so the model must know where it
            # is, or it answers for a robot standing elsewhere.
            solver.set_fixed_joint(RAIL_JOINT_NAME, 0.0)

        # get_dof_limits() returns either a 2-tuple or an (envs, dofs, 2) array
        # depending on the Isaac Sim build; the sim checks already found both.
        limits = robot.get_dof_limits()
        lower = _as_numpy(limits[0] if isinstance(limits, tuple) else limits)
        if lower.ndim == 3:
            lower_all, upper_all = lower[0, :, 0], lower[0, :, 1]
        else:
            upper = _as_numpy(limits[1])
            lower_all, upper_all = np.atleast_2d(lower)[0], np.atleast_2d(upper)[0]
        self.arm_lower = np.asarray(lower_all[self.chain_dof_indices], dtype=np.float64)
        self.arm_upper = np.asarray(upper_all[self.chain_dof_indices], dtype=np.float64)
        # The rail's travel, off the articulation and out of the derived URDF -- the
        # only copy of that number the solver obeys.
        self.rail_limits = (
            (float(lower_all[self.rail_dof_index]), float(upper_all[self.rail_dof_index]))
            if self.rail_dof_index is not None
            else (0.0, 0.0)
        )

        # The jaws, when a tool is fitted; conditional since the bare flange
        # (`--tool none`) has no jaw DOFs at all.
        self.jaw_dof_names = [name for name in JAW_JOINT_NAMES if name in dof_names]
        if self.jaw_dof_names and len(self.jaw_dof_names) != len(JAW_JOINT_NAMES):
            raise RuntimeError(
                f"PAROL6 articulation has only {self.jaw_dof_names} of the gripper's "
                f"{list(JAW_JOINT_NAMES)}; a partly-composed tool cannot be driven"
            )
        self.jaw_dof_indices = [dof_names.index(name) for name in self.jaw_dof_names]
        # Both endpoints read off the live articulation, then cross-checked against the
        # description -- upstream authors these joints as `fixed`, confirming the rewritten type reached PhysX.
        if self.jaw_dof_indices:
            self.jaw_open = float(lower_all[self.jaw_dof_indices].max())
            self.jaw_closed = float(upper_all[self.jaw_dof_indices].min())
            drift = max(abs(self.jaw_open - JAW_OPEN_M), abs(self.jaw_closed - JAW_CLOSED_M))
            if drift > 1e-4:
                raise RuntimeError(
                    f"PhysX reports the jaws travelling {self.jaw_open:.5f}.."
                    f"{self.jaw_closed:.5f} m, but the description says "
                    f"{JAW_OPEN_M:.5f}..{JAW_CLOSED_M:.5f}; the jaw limits did not "
                    "reach PhysX and every commanded grip would be clamped silently"
                )
        else:
            self.jaw_open = self.jaw_closed = 0.0

        self.pos_sensitivity = float(pos_sensitivity)
        self.rot_sensitivity = float(rot_sensitivity)
        self.command_frame = str(command_frame)
        self.tool_point = str(tool_point)
        self.lead_limit = float(lead_limit)
        # Deliberately the SAME NUMBER as the position leash, in radians: pose error stacks metres
        # and radians into one vector, and sizing by time instead let orientation dominate.
        self.rot_lead_limit = float(lead_limit)
        self.rail_speed = float(rail_speed)
        # A tenth of a second of travel: tracks the stick without the target running
        # away, and stops within a few millimetres on release.
        self.rail_lead_limit = max(0.02, 0.1 * self.rail_speed)

        self.mount = np.asarray(mount_position, dtype=np.float64)
        self.mount_rotation = (
            np.eye(3, dtype=np.float64)
            if mount_rotation is None
            else np.asarray(mount_rotation, dtype=np.float64)
        )
        self.tool_floor_z = float(tool_floor_z)
        self.level_floor_z = float(level_floor_z)
        self.flat_floor = bool(flat_floor)

        # flange_frame() measures upstream's 0.105 m TCP offset, so `tcp` and `frame` no longer
        # coincide; skipping it closed the jaws on air. `--tool-point frame` restores old semantics.
        self.tcp_offset = (
            tcp_offset_vector(flange) if tool_point == "tcp" else np.zeros(3, dtype=np.float64)
        )

        if gamepad_override is not None:
            # Headless/hardware-free diagnostic path: anything with .advance()/.reset() works.
            self.gamepad = gamepad_override
        else:
            import omni.appwindow
            from isaaclab.devices import Se3Gamepad, Se3GamepadCfg

            # Se3Gamepad has no None-handle guard of its own; reproduce GamepadInput's
            # so a missing pad fails clearly rather than deep inside carb.
            app_window = omni.appwindow.get_default_app_window()
            if app_window is None or app_window.get_gamepad(0) is None:
                raise RuntimeError(
                    "No gamepad 0 is available to Isaac Sim; check /dev/input and the "
                    "devcontainer evdev mapping (.devcontainer/isaaclab)"
                )
            self.gamepad = RailGamepad(
                Se3Gamepad(
                    Se3GamepadCfg(
                        dead_zone=float(deadzone),
                        pos_sensitivity=self.pos_sensitivity,
                        rot_sensitivity=self.rot_sensitivity,
                        sim_device=device,
                    )
                ),
                rail_speed=self.rail_speed,
                deadzone=float(deadzone),
            )

        # The accumulated target, held as rotation + translation rather than a
        # pin.SE3, so every step runs through the tested numpy helpers.
        measured_q = self._measured_chain_q()
        self.target_rotation, self.target_translation = self._measured_target(measured_q)

        self.arm_target: np.ndarray | None = None
        self.last_command_active = False
        # Measured carriage, and the COMMANDED one the polar frame is centred on;
        # seeded from where the arm actually composed.
        self.last_rail_position = self._measured_rail()
        self.rail_target_position = self.last_rail_position
        self.last_command = np.zeros(8, dtype=np.float64)
        # Optional absolute-pose source, set by the VR path; when it returns a pose
        # that pose IS the target and stick accumulation below is bypassed entirely.
        self.absolute_pose_source = None
        # Whether to CLAMP the absolute path's lead, not merely report it; False
        # keeps VR's measured behaviour, an autonomous source sets it True.
        self.leash_absolute_target = False
        # Rail travel accumulated while an absolute pose is driving -- needed because the absolute
        # target is RECOMPUTED from calibration every tick, so an unaccumulated slide is lost.
        self._absolute_rail_offset = np.zeros(3, dtype=np.float64)
        self.last_gripper_toggle = False
        # Set while an external goal is walking the carriage, so the idle branch in step() doesn't
        # re-base rail_target_position onto the measured position and wipe an uncommitted slide.
        self.rail_goal_active = False
        # None -> the pad owns the jaws. True/False -> an external plan does, since
        # last_gripper_toggle is rewritten from the pad's channel 6 every tick.
        self.jaw_override: bool | None = None
        # Written on change only, so a held button is not a per-tick tensor write.
        self.last_sent_jaw: float | None = None
        self.min_singular_value = 0.0
        self.last_lead = 0.0
        self.last_rot_lead = 0.0
        self.last_ik_error = 0.0
        self.last_ik_iterations = 0
        self.last_floor_clamped = False
        self.last_saturated_joints = 0
        self.last_world_translation = self.to_world(self.target_translation)
        self.last_measured_tool_world = self.mount.copy()
        self.last_measured_tcp_world = self.mount.copy()

    # frames

    def to_world(self, local) -> np.ndarray:
        """A point in the solver's root frame, in world coordinates.
        Rotates before translating, or a yawed mount would silently mirror the tool."""
        return self.mount_rotation @ np.asarray(local, dtype=np.float64) + self.mount

    # measurement

    def _measured_rail(self) -> float:
        """The carriage's measured position, off the live articulation."""
        if self.rail_dof_index is None:
            return 0.0
        positions = _as_numpy(self.robot.get_dof_positions())
        return float(np.atleast_2d(positions)[0][self.rail_dof_index])

    def _measured_chain_q(self) -> np.ndarray:
        """The controlled joints, measured -- and the carriage synced into the model.
        Belongs here since every caller needs the model holding the live rail position."""
        if self.rail_dof_index is not None and not self.rail_in_chain:
            self.last_rail_position = self._measured_rail()
            self.solver.set_fixed_joint(RAIL_JOINT_NAME, self.last_rail_position)
        return self._chain_q()

    def _chain_q(self) -> np.ndarray:
        positions = _as_numpy(self.robot.get_dof_positions())
        return np.asarray(np.atleast_2d(positions)[0][self.chain_dof_indices], dtype=np.float64)

    def _measured_target(self, measured_q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Measured (rotation, commanded-point) in the solver's fixed root frame."""
        pose = self.solver.forward(measured_q)
        rotation = np.asarray(pose.rotation, dtype=np.float64)
        tool = np.asarray(pose.translation, dtype=np.float64)
        return rotation, tcp_from_tool(rotation, tool, self.tcp_offset)

    def floor_z_solver(self, tool_rotation: np.ndarray) -> float:
        """The commanded tool height floor, in solver coordinates.
        Orientation-aware unless ``--flat-floor``: measured 0.080 m top-down, 0.040 m level."""
        if self.flat_floor:
            world = self.tool_floor_z
        else:
            world = orientation_floor(
                tool_rotation,
                self.flange.approach,
                topdown_floor=self.tool_floor_z,
                level_floor=self.level_floor_z,
            )
        return float(world) - float(self.mount[2])

    def measured_tool_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """The commanded point's measured pose, in the SOLVER's frame.
        Returns ``(translation, rotation)``, the reverse of ``_measured_target``'s order."""
        rotation, translation = self._measured_target(self._measured_chain_q())
        return translation, rotation

    def tool_target_translation(self) -> np.ndarray:
        """Where the tool frame must sit to put the commanded point on target."""
        return tool_from_tcp(self.target_rotation, self.target_translation, self.tcp_offset)

    # the control law

    def step(self, dt: float) -> None:
        # _measured_chain_q() also syncs the carriage into the solver's model, or
        # every pose below would be for a robot standing at rail centre.
        measured_q = self._measured_chain_q()
        self.last_rail_position = self._measured_rail()
        measured_pose = self.solver.forward(measured_q)
        measured_rotation = np.asarray(measured_pose.rotation, dtype=np.float64)
        measured_tool = np.asarray(measured_pose.translation, dtype=np.float64)
        measured_point = tcp_from_tool(measured_rotation, measured_tool, self.tcp_offset)
        self.last_measured_tool_world = self.to_world(measured_tool)
        # The FLANGE above, the TOOL POINT here -- they differ by the SSG-48's 0.105 m
        # TCP offset, and confusing them cost a session (a 16 mm gap read as 121 mm).
        self.last_measured_tcp_world = self.to_world(measured_point)
        # Straight from the solver, not a PhysX tensor read: Pinocchio reports the
        # tool frame, so no centre-of-mass correction is needed here.
        self.min_singular_value = self.solver.min_singular_value(measured_q)

        command = self.gamepad.advance()  # (8,): dx,dy,dz,rx,ry,rz,gripper,rail
        self.last_command = _as_numpy(command)
        # command[:6] carries rates with no dt scaling of their own; multiplying by
        # dt below turns them into this tick's step.
        raw_command = self.last_command[:6]
        # Binary, not analog: Se3Gamepad's gripper channel is a toggle, same as the Arctos.
        self.last_gripper_toggle = bool(_as_float(self.last_command[6]) < 0.0)
        self._apply_jaws()
        # The slide, read off the triggers via gamepad_input since Se3Gamepad's vector
        # ends at the gripper toggle; absent/0 on a rail-less build.
        rail_rate = (
            _as_float(self.last_command[7])
            if (self.rail_dof_index is not None and self.last_command.size > 7)
            else 0.0
        )

        # Where the SHOULDER sits in the solver's frame, which the polar frame sweeps azimuth
        # about; taken from the COMMANDED carriage, not measured, or a swing feeds back into itself.
        shoulder_local = (
            RAIL_AXIS_LOCAL * self.rail_target_position
            if self.rail_dof_index is not None
            else None
        )

        linear_command, angular_command = apply_command_frame(
            raw_command[:3],
            raw_command[3:6],
            measured_rotation,
            self.command_frame,
            approach_local=self.flange.approach,
            normal_local=self.flange.normal,
            # The MEASURED tool point; the polar frame takes heading from position,
            # not orientation, so a wrist rotation can't change what the sticks mean.
            tool_position_local=measured_point,
            polar_origin_local=shoulder_local,
        )

        # The slide counts as input, or holding only the trigger falls into the idle
        # branch and cancels it every tick.
        command_active = bool(
            np.linalg.norm(raw_command) > 1e-5 or abs(rail_rate) > 1e-5
        )

        # An absolute pose replaces the accumulation, it does not feed it -- a tracked
        # hand can be seen and moved back, so there's nothing to wind up.
        absolute = None if self.absolute_pose_source is None else self.absolute_pose_source()
        if absolute is not None:
            translation, rotation = absolute
            translation = np.asarray(translation, dtype=np.float64)
            rotation = np.asarray(rotation, dtype=np.float64)
            if self.rail_dof_index is not None and abs(rail_rate) > 1e-12:
                travelled = self._advance_rail_target(rail_rate, float(dt))
                self._absolute_rail_offset = (
                    self._absolute_rail_offset + RAIL_AXIS_LOCAL * travelled
                )
            # Carried, not added once, so the hand's target rides the carriage instead
            # of being left behind at the clutch-engage rail position.
            translation = translation + self._absolute_rail_offset
            translation, self.last_floor_clamped = clamp_above_floor(
                translation, self.floor_z_solver(rotation)
            )
            # Reported always; clamped only when leash_absolute_target says the source isn't a
            # person -- an autonomous source sets it so a waypoint becomes a rate-limited approach.
            leashed_translation, self.last_lead = leash_translation(
                translation, measured_point, self.lead_limit
            )
            leashed_rotation, self.last_rot_lead = leash_rotation(
                rotation, measured_rotation, self.rot_lead_limit
            )
            if self.leash_absolute_target:
                translation, rotation = leashed_translation, leashed_rotation
            self.target_translation = translation
            self.target_rotation = rotation
            command_active = True
        elif command_active:
            if self.command_frame == "polar":
                # Integrated in polar coordinates, not as a tangent step: a tangent
                # step walks the radius outward ~1.3 mm per swing cycle.
                translation = advance_polar_target(
                    self.target_translation, raw_command[:3], float(dt), shoulder_local
                )
            else:
                translation = self.target_translation + linear_command * float(dt)
            # The slide is added after the frame conversion, deliberately: run through polar it
            # would be read as radial/tangential and swing the target instead of sliding the rail.
            if self.rail_dof_index is not None and abs(rail_rate) > 1e-12:
                travelled = self._advance_rail_target(rail_rate, float(dt))
                translation = translation + RAIL_AXIS_LOCAL * travelled
            rotation = self.target_rotation
            rotation_step = angular_command * float(dt)
            if float(np.linalg.norm(rotation_step)) > 1e-9:
                rotation = rodrigues_exp(rotation_step) @ rotation

            # Floor first, leash second, or a target pinned at the floor would also count as
            # unclosed lead. Bounds the commanded TCP, not the flange -- the SSG-48's fingertips hang below it.
            translation, self.last_floor_clamped = clamp_above_floor(
                translation, self.floor_z_solver(rotation)
            )

            translation, self.last_lead = leash_translation(
                translation, measured_point, self.lead_limit
            )
            rotation, self.last_rot_lead = leash_rotation(
                rotation, measured_rotation, self.rot_lead_limit
            )
            self.target_rotation = rotation
            self.target_translation = translation
        else:
            # Velocity-style teleop: releasing the sticks stops the arm instead of
            # leaving a stale target still driving it.
            self.target_rotation, self.target_translation = measured_rotation, measured_point
            # The commanded carriage re-bases too: it's the origin the polar frame
            # sweeps about, and must stay put during a swing or the ratchet returns.
            if not self.rail_goal_active:
                self.rail_target_position = self.last_rail_position
            # Released clutch re-calibrates onto the measured pose, which already
            # includes the carriage, so the offset must not be applied twice.
            self._absolute_rail_offset = np.zeros(3, dtype=np.float64)
            self.last_floor_clamped = False
            self.last_lead = 0.0
            self.last_rot_lead = 0.0

        if command_active:
            target_pose = self._pin.SE3(self.target_rotation, self.tool_target_translation())
            self.arm_target = self.solver.solve(target_pose, measured_q)
            self.last_ik_error = self.solver.last_error
            self.last_ik_iterations = self.solver.last_iterations
            if not self.solver.last_success:
                # The target is not reachable from here; re-base onto the pose the solver could
                # deliver, or the arm locks up: the line search refuses a step but the target keeps winding up.
                self.target_rotation, self.target_translation = self._measured_target(
                    self.arm_target
                )
            self.robot.set_dof_position_targets(
                self.arm_target, dof_indices=self.chain_dof_indices
            )
        elif self.last_command_active or self.arm_target is None:
            # Freeze the JOINT target once, at release, then stop re-issuing it -- re-deriving it
            # every idle tick leaves ~zero error and the arm sags under gravity.
            self.arm_target = measured_q.copy()
            self.robot.set_dof_position_targets(
                self.arm_target, dof_indices=self.chain_dof_indices
            )
        if not command_active:
            # The target was just re-based onto the measured pose, so the error
            # really is zero -- otherwise a released stick shows a stale error.
            self.last_ik_error = 0.0
            self.last_ik_iterations = 0
        self.last_command_active = command_active

        # On a square arm a joint against its limit is a LOST DOF, not slack taken up elsewhere --
        # surfacing the count separates that from a singularity, which it otherwise imitates.
        self.last_saturated_joints = int(
            np.count_nonzero(
                (measured_q - self.arm_lower < 1e-3) | (self.arm_upper - measured_q < 1e-3)
            )
        )
        self.last_world_translation = self.to_world(self.target_translation)
        self._apply_rail()

    def _apply_rail(self) -> None:
        """Command the carriage, when the operator rather than the solver owns it.
        Written every tick, unlike the jaws, since this is a moving target during a slide."""
        if self.rail_dof_index is None or self.rail_in_chain:
            return
        self.robot.set_dof_position_targets(
            np.array([self.rail_target_position], dtype=np.float32),
            dof_indices=[self.rail_dof_index],
        )

    def _advance_rail_target(self, rate: float, dt: float) -> float:
        """Integrate the slide command, clamped to the rail's own travel.
        Returns the distance actually travelled, so the target stops with the carriage at a limit."""
        lower, upper = self.rail_limits
        before = self.rail_target_position
        # Leashed against the measured carriage, not optional: an accumulated velocity target the
        # hardware can't keep up with winds up invisibly (measured 20 mm of post-release overrun).
        advanced = float(
            np.clip(
                before + rate * dt,
                self.last_rail_position - self.rail_lead_limit,
                self.last_rail_position + self.rail_lead_limit,
            )
        )
        self.rail_target_position = float(np.clip(advanced, lower, upper))
        return self.rail_target_position - before

    def _apply_jaws(self) -> None:
        """Drive the jaws from the toggle, writing only when the value changes.
        Independent of the arm solve: a failed solve or saturated joint must not strand the gripper."""
        if not self.jaw_dof_indices:
            return
        toggle = (
            self.last_gripper_toggle if self.jaw_override is None else self.jaw_override
        )
        value, _ = jaw_targets(
            toggle,
            open_position=self.jaw_open,
            closed_position=self.jaw_closed,
        )
        if self.last_sent_jaw is not None and abs(self.last_sent_jaw - value) <= 1e-9:
            return
        self.robot.set_dof_position_targets(
            np.full(len(self.jaw_dof_indices), value, dtype=np.float32),
            dof_indices=self.jaw_dof_indices,
        )
        self.last_sent_jaw = value

    # lifecycle

    def reset(self) -> None:
        self.gamepad.reset()
        # Rebase the accumulated target onto wherever the arm actually is, so a
        # restart never replays a stale lead as one jump.
        self.target_rotation, self.target_translation = self._measured_target(
            self._measured_chain_q()
        )
        # Re-latch the hold on the next idle tick rather than keeping a joint target
        # captured before the restart.
        self.arm_target = None
        self.last_command_active = False
        # Not zero: the carriage is wherever it was left; assuming rail centre would
        # silently recentre the polar frame.
        self.last_rail_position = self._measured_rail()
        self.rail_target_position = self.last_rail_position
        self.last_lead = 0.0
        self.last_rot_lead = 0.0
        self.last_floor_clamped = False
        # Se3Gamepad.reset() zeros its own gripper toggle, so the cached value must go
        # too or the write is skipped as a no-op.
        self.last_gripper_toggle = False
        self.last_sent_jaw = None

    def resume_after_timeline_restart(self) -> None:
        """Recover after Stop/Play.
        ``world.reset()`` returns the arm to its imported home, not the teleop one; rebasing is safe."""
        self.reset()

    def close(self) -> None:
        # Se3Gamepad has no public close()/unsubscribe(); only __del__ does, so
        # dropping the reference forces it deterministically.
        self.gamepad = None

    def mapping_banner(self) -> str:
        floor = self.tool_floor_z - self.mount[2]
        level = self.level_floor_z - self.mount[2]
        # Read off isaaclab/devices/gamepad/se3_gamepad.py's own bindings, not assumed;
        # what the channels MEAN depends on the frame, hence the per-frame branch below.
        if self.command_frame == "polar":
            controls = (
                "[parol6_teleop] gamepad (POLAR): left stick UP/DOWN = OUT/IN from the "
                "base, left stick LEFT/RIGHT = SWING around it,\n"
                "[parol6_teleop]          right stick UP/DOWN = Z, right stick LEFT/RIGHT "
                "= yaw, D-pad UP/DOWN = pitch, D-pad LEFT/RIGHT = roll.\n"
            )
        else:
            controls = (
                "[parol6_teleop] gamepad: left stick UP/DOWN = X, left stick LEFT/RIGHT "
                "= Y, right stick UP/DOWN = Z,\n"
                "[parol6_teleop]          right stick LEFT/RIGHT = yaw, D-pad UP/DOWN = "
                "pitch, D-pad LEFT/RIGHT = roll.\n"
            )
        return (
            controls
            + (
                "[parol6_teleop] TRIGGERS = slide the carriage along the rail "
                f"(RT = +Y, LT = -Y, {self.rail_speed:.2f} m/s at full pull).\n"
                if self.rail_dof_index is not None
                else ""
            )
            + "[parol6_teleop] X = toggle the SSG-48 jaws (binary, not analog: "
            "Se3Gamepad's gripper channel is a toggle).\n"
            "[parol6_teleop] no rebase button -- release the sticks to re-base the "
            "target onto the arm.\n"
            + (
                "[parol6_teleop] WARNING frame=tool-yaw has a MEASURED 180 degree "
                "heading flip at 45 degrees of wrist pitch: forward becomes backward "
                "mid-motion. Kept for A/B only -- prefer polar or base.\n"
                if self.command_frame == "tool-yaw"
                else ""
            )
            + f"[parol6_teleop] frame={self.command_frame} point={self.tool_point} "
            f"speed={self.pos_sensitivity:.3f} m/s {np.rad2deg(self.rot_sensitivity):.0f} deg/s "
            f"lead<={self.lead_limit:.3f} tool floor {floor:.3f} m top-down"
            f"{'' if self.flat_floor else f', falling to {level:.3f} m as the wrist levels'}"
        )
