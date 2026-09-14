"""Cartesian end-effector teleoperation of the PAROL6 arm from a gamepad.

Same control law as the B601's ``--gamepad`` path and the Arctos's: a stick is a
velocity input, so the commanded pose is *accumulated*, *leashed* against where the
tool actually is, and solved by ``PinocchioArmIK`` every physics tick. Everything
those paths learned the hard way carries over -- the dt-scaled sensitivities, the
released-stick rebase, the once-only idle latch, the re-base onto a failed solve's
deliverable pose -- with each reason recorded at the line it applies to.

Four things are different from the Arctos, and none is guessable from it:

* **The gripper's jaw scale is its own, and inverted.** The SSG-48's jaws are
  actuated from ``Se3Gamepad``'s toggle channel exactly as the Arctos's are, but its
  endpoints cannot be ported: this jaw travels **0.0 open to 0.024 closed** while the
  Arctos's runs 0.014 open to 0.001 closed -- the opposite way round, over a range
  40% shorter. See ``parol6_teleop_math.jaw_targets()``.
* **The height floor runs the other way.** On the Arctos a level approach was the
  *higher* floor (0.200 m) because coming in horizontally put its elbow through the
  table. Measured on this arm, level is the **lower** floor (0.040 m against
  top-down's 0.080) and no elbow collision happens at all. Porting that arm's
  constants would have banned the poses this one is best at. See
  ``parol6_teleop_math.TOPDOWN_FLOOR_M``.
* **The tool point and the tool frame no longer coincide.** ``flange_frame()``
  measures upstream's published 0.105 m TCP offset out of the description, so the
  sticks drive the fingertip plane. In a top-down grasp that offset is 105 mm of
  *height*, which is why it is 2.5x the B601's 0.042 m and matters more.
* **The workspace is a half-annulus.** ``joint1`` stops at +-97.4 degrees, so the
  arm cannot turn behind itself and the operator can drive into a wall that is a
  *joint limit*, not a singularity. ``last_saturated_joints`` is what tells those
  two apart, and it matters more here than on the Arctos.

Both arms share the important structural point: the chain is **square**, six joints
against a 6-DOF task, with no rail and therefore no null space. A joint against its
limit is a *lost DOF*, not slack taken up elsewhere.

This module keeps every Isaac import function-local and holds no ``SimulationApp``,
so ``tests/test_parol6_gamepad.py`` can drive ``step()`` end to end against a stub
articulation on a plain interpreter.
"""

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
# "tcp" and "frame" currently coincide -- flange_frame() reports a 0.0 m offset,
# because there is no tool to be offset from. Both are kept so that fitting the
# SSG-48 is a change to flange_frame() alone, never to the control law.
TOOL_POINTS = ("tcp", "frame")


def _as_numpy(value) -> np.ndarray:
    """Accept a torch tensor (real Se3Gamepad) or a plain array (the stub)."""
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value, dtype=np.float64)


def _as_float(value) -> float:
    return float(value.item() if hasattr(value, "item") else value)


class ScriptedGamepadStub:
    """Fake Se3Gamepad replaying a fixed schedule, for headless diagnostics.

    The real ``Se3Gamepad`` needs a live Kit window and physical hardware, so it
    cannot be driven from a headless script. ``Parol6GamepadController`` only ever
    calls ``.advance()``/``.reset()`` on whatever sits in ``self.gamepad``, so
    swapping this in exercises the exact same solver and PhysX code path with a
    deterministic command sequence instead of a human hand.

    Returns a plain numpy array rather than a torch tensor. The controller accepts
    either, which keeps this path free of torch as well as of Isaac Lab -- and
    since ``DifferentialIKController`` is not used either, the scripted test runs
    on the plain ``x-base`` profile with no Isaac Lab installed at all.
    """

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

    ``Se3Gamepad``'s vector is full: three translation channels, three rotation
    channels and the gripper toggle, bound to both sticks, the D-pad and X. Its
    binding table (isaaclab/devices/gamepad/se3_gamepad.py) reaches no trigger and
    no shoulder at all, and the vector is hard-capped at seven. So the slide is
    read separately, off the **triggers**, through this repo's own ``carb.input``
    adapter -- the same pair, turned into the same signed axis, that
    ``parol6/gamepad_ik.py`` already drives the B601's rail with.

    ``GamepadInput._poll()`` reads live device state rather than trusting buffered
    callbacks, which its docstring records as necessary because some GLFW backends
    enumerate a pad correctly and then deliver events unreliably.

    Composed rather than subclassed on purpose: ``Se3Gamepad`` is vendored code and
    forking it to widen a return value would have to be re-forked at every Isaac Lab
    bump, for one channel it will never own.
    """

    def __init__(self, se3, *, rail_speed: float, deadzone: float, debug_input: bool = False):
        # Both function-local, so this module still imports on plain Python with no
        # Isaac Sim: GamepadInput needs carb, and apply_deadzone is the B601's --
        # seven generic lines with no arm in them, shared rather than copied, the
        # same call stl_normals makes.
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
        # Right trigger drives along +rail, left along -rail. Signed from the pair
        # rather than one axis, so both directions get the analog travel a rate
        # channel wants; the deadzone rescales what is left back to a full 0..1 so
        # the first millimetre past it is not already a large speed.
        raw = float(pad.right_trigger) - float(pad.left_trigger)
        rail = self._apply_deadzone(raw, self.deadzone) * self.rail_speed
        return np.concatenate((command, [rail]))

    def reset(self) -> None:
        self._se3.reset()


# The rail's direction in the solver's root frame, as an array. From the URDF
# writer's own constant, so the carriage cannot be commanded one way and
# authored the other.
RAIL_AXIS_LOCAL = np.array(_RAIL_AXIS_LOCAL, dtype=np.float64)


class Parol6GamepadController:
    """Drive the PAROL6 flange from an Isaac Lab Se3Gamepad through Pinocchio IK.

    ``Se3Gamepad.advance()`` returns a fixed per-call delta with no dt scaling of
    its own -- measured on the B601: at its ``pos_sensitivity=1.0`` default, full
    stick deflection commands a full 1 m jump on every physics tick, about 60 m/s,
    uncontrollable. So ``pos_sensitivity``/``rot_sensitivity`` are treated here as
    *rates* (m/s, rad/s) and multiplied by dt in ``step()``.

    Isaac Lab's ``DifferentialIKController`` is deliberately absent. It measured
    worse than ``PinocchioArmIK`` on the B601 (72% of commanded pitch, 44% of
    position, ``min_sv`` 1.5e-5, never recovered) because a single damped solve
    applies its step unconditionally and can increase the error every tick, where
    Pinocchio's CLIK has a backtracking line search that refuses a worsening step.
    On a square arm with no null space to absorb a bad step that difference matters
    more, not less. Dropping it also removes the only unconditional Isaac Lab
    import, which is what lets the scripted test run without that profile.

    **Upstream's 3.0 rad/s velocity limit is this arm's, not ours.** The Arctos had
    to invent 1.0 rad/s, and ``CLAUDE.md`` records that assumption "faking three
    different bugs" and forcing a 1500-step settle. Here the number is published and
    corroborated by the vendor's own max-speed video, so the stick feel rests on
    measurement rather than on a guess.
    """

    def __init__(
        self,
        robot,
        solver,
        *,
        mount_position,
        # The mount's world rotation. Defaults to identity so a stub-driven test
        # keeps the old semantics; the rail cell passes a 180 degree yaw, because
        # the arm faces the counter it stands in front of.
        mount_rotation=None,
        flange,
        deadzone: float,
        # Metres per second of carriage at full trigger. Well under the rail
        # joint's own 0.5 m/s velocity limit, so the stick rather than the drive
        # is what sets the feel.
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

        # Resolve every DOF by name, never by index -- the repo convention, and on
        # this arm also the read-back for a repair: upstream names its joints
        # L1..L6, colliding with its own link names, and parol6_robot renames them.
        dof_names = list(robot.dof_names)
        missing = [name for name in ARM_JOINT_NAMES if name not in dof_names]
        if missing:
            raise RuntimeError(f"PAROL6 articulation is missing DOFs {missing}: {dof_names}")
        self.dof_names = dof_names
        # **Taken from the solver, not restated.** The chain is whatever the solver
        # was built to control -- seven joints with the rail, six without -- and two
        # independent lists would let the vector the solver returns be written into
        # the wrong DOFs, silently, because both are the right length only by luck.
        # The B601 does the same for the same reason.
        self.chain_dof_names = list(solver.controlled_dof_names)
        absent = [name for name in self.chain_dof_names if name not in dof_names]
        if absent:
            raise RuntimeError(
                f"the solver controls {absent}, which this articulation does not have: "
                f"{dof_names}. The derived URDF and the composed robot disagree; "
                "re-derive rather than dropping the joints"
            )
        self.chain_dof_indices = [dof_names.index(name) for name in self.chain_dof_names]
        # The rail, resolved against the ARTICULATION rather than the chain, because
        # it exists as a DOF whether or not the solver controls it. Allowed to be
        # absent, so a rail-less build still drives.
        self.rail_dof_index = (
            dof_names.index(RAIL_JOINT_NAME) if RAIL_JOINT_NAME in dof_names else None
        )
        # Whether the SOLVER owns it. False is the shipped default and the reason is
        # measured: with the rail in the chain, the minimum-norm step prefers it over
        # every arm joint, because a prismatic column is metres-of-tool per metre-of
        # joint (magnitude 1) while this short arm's revolute columns are metres per
        # radian (0.1..0.35). ||dq|| mixes the two units, so the carriage is 3-10x
        # "cheaper" and the solver reaches for it on anything with a world-Y
        # component. Driven live, a swing delivered 96% of itself by sliding the
        # base and a pure wrist ROLL travelled the carriage 81 mm.
        self.rail_in_chain = RAIL_JOINT_NAME in self.chain_dof_names
        self.rail_chain_index = (
            self.chain_dof_names.index(RAIL_JOINT_NAME) if self.rail_in_chain else None
        )
        if self.rail_dof_index is not None and not self.rail_in_chain:
            # The arm is solved ABOUT the carriage, so the model has to know where
            # the carriage is. Left at neutral, the solver answers for a robot
            # standing somewhere else -- by however far the rail has travelled.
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
        # The rail's travel, off the articulation and so out of the derived URDF --
        # the only copy of that number the solver obeys. Kept separately because the
        # rail is not in the chain when the operator drives it.
        self.rail_limits = (
            (float(lower_all[self.rail_dof_index]), float(upper_all[self.rail_dof_index]))
            if self.rail_dof_index is not None
            else (0.0, 0.0)
        )

        # The jaws, when a tool is fitted. Conditional rather than assumed: the bare
        # flange is still a supported build (`--tool none`) and has no jaw DOFs at
        # all, while half a gripper is a broken one and says so.
        self.jaw_dof_names = [name for name in JAW_JOINT_NAMES if name in dof_names]
        if self.jaw_dof_names and len(self.jaw_dof_names) != len(JAW_JOINT_NAMES):
            raise RuntimeError(
                f"PAROL6 articulation has only {self.jaw_dof_names} of the gripper's "
                f"{list(JAW_JOINT_NAMES)}; a partly-composed tool cannot be driven"
            )
        self.jaw_dof_indices = [dof_names.index(name) for name in self.jaw_dof_names]
        # **Both endpoints read off the live articulation, then cross-checked against
        # the description.** Upstream authors these joints as `fixed`, so what is
        # being confirmed is a rewritten joint type reaching PhysX -- exactly the
        # shape of the cases this project has found where it did not, and the reason
        # the Arctos does the same for its own never-before-driven jaw pair. Reading
        # them and *not* checking them would hide a silent clamp as "the gripper
        # never opens".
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
        # Deliberately the SAME NUMBER as the position leash, in radians, not the
        # same time-worth of lead. The pose error stacks position (m) and axis-angle
        # (rad) into one vector, so metres and radians compete directly inside the
        # solve. Sizing this by time instead gave 0.50 rad against 0.12 m on the
        # B601 -- 4.2x the numeric magnitude -- and any wrist error then dominated,
        # with the arm giving up position to chase orientation.
        self.rot_lead_limit = float(lead_limit)
        self.rail_speed = float(rail_speed)
        # A tenth of a second of travel. Enough that the carriage tracks the stick
        # without the target running away from it, small enough that releasing the
        # trigger stops it within a few millimetres.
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

        # A real correction now the SSG-48 is fitted: flange_frame() measures
        # upstream's own 0.105 m TCP offset out of the description, so `tcp` and
        # `frame` no longer coincide. On the B601 the equivalent offset was 0.042 m
        # and skipping it put the jaws past the connector so they closed on air --
        # "two points on one rigid body, silently substituted for each other". This
        # offset is 2.5x that one, and it points along the approach axis, so in a
        # top-down grasp it is 105 mm of *height*. `--tool-point frame` still
        # restores the bare-flange semantics for an A/B.
        self.tcp_offset = (
            tcp_offset_vector(flange) if tool_point == "tcp" else np.zeros(3, dtype=np.float64)
        )

        if gamepad_override is not None:
            # Headless/hardware-free diagnostic path: anything with
            # .advance()/.reset() works, so a scripted stub exercises this exact
            # class with no window and no physical pad.
            self.gamepad = gamepad_override
        else:
            import omni.appwindow
            from isaaclab.devices import Se3Gamepad, Se3GamepadCfg

            # Se3Gamepad has no None-handle guard of its own; reproduce the one
            # gamepad_input.GamepadInput has, so a missing pad fails clearly rather
            # than deep inside carb.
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

        # The accumulated target, in the solver model's fixed base_link frame, held
        # as rotation + translation rather than a pin.SE3 so every step of the
        # control law runs through the tested numpy helpers.
        measured_q = self._measured_chain_q()
        self.target_rotation, self.target_translation = self._measured_target(measured_q)

        self.arm_target: np.ndarray | None = None
        self.last_command_active = False
        # Measured carriage, and the COMMANDED one the polar frame is centred on.
        # Seeded from where the arm actually composed, so the frame is right on the
        # very first tick rather than one tick late.
        self.last_rail_position = self._measured_rail()
        self.rail_target_position = self.last_rail_position
        self.last_command = np.zeros(8, dtype=np.float64)
        # Optional absolute-pose source, set by the VR path. When it returns a pose,
        # that pose IS the target and the stick accumulation below is bypassed
        # entirely -- see step(). None on every other path, which is what keeps the
        # gamepad numbers this file's measurements were taken against untouched.
        self.absolute_pose_source = None
        # Whether to CLAMP the absolute path's lead, not merely report it. False
        # keeps VR's measured behaviour exactly; an autonomous source sets it True.
        # See the absolute branch in step() for why the reason differs from the
        # stick paths'.
        self.leash_absolute_target = False
        # Rail travel accumulated while an absolute pose is driving. **Needed because
        # the absolute target is RECOMPUTED from the calibration every tick**, so a
        # slide added straight onto it survives exactly one tick and is then thrown
        # away -- measured, a 0.236 m carriage move dragged the tool only 0.068 m and
        # left the solver at ik_err 1.1e-01 chasing a target the rail kept moving out
        # from under. The stick path has no equivalent because it INTEGRATES its
        # target, so the slide simply stays in it.
        self._absolute_rail_offset = np.zeros(3, dtype=np.float64)
        self.last_gripper_toggle = False
        # **Set while an external goal is walking the carriage**, so the idle branch
        # in step() does not re-base `rail_target_position` onto the measured
        # position and wipe it. CLAUDE.md's reason for that re-base is "only here,
        # never while driving" -- a commanded slide IS driving, it just is not a held
        # trigger. Without this a handed-in {"rail": y} advances ~4 mm per tick and is
        # undone every tick, which reads as a carriage creeping at ~1 mm/s for no
        # reason, and left two thirds of the counter unreachable by any plan.
        self.rail_goal_active = False
        # None -> the pad owns the jaws (the default). True/False -> an external plan
        # owns them. Needed because `last_gripper_toggle` is rewritten from the
        # gamepad's channel 6 on EVERY tick, so a one-shot write to it cannot last --
        # which is why a handed-in grasp plan's `grip_closed` did nothing at all.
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

    # -- frames ------------------------------------------------------------

    def to_world(self, local) -> np.ndarray:
        """A point in the solver's root frame, in world coordinates.

        **Rotate, then translate.** The control law runs entirely in ``base_link``'s
        frame, and while the arm was bolted flat facing world +X that frame differed
        from the world only by ``self.mount``, so every crossing was a bare addition.
        On the rail the arm is yawed to face the counter and a bare addition reports
        a tool that is mirrored about the mount -- silently, because the number is
        the right magnitude and only the direction is wrong.
        """
        return self.mount_rotation @ np.asarray(local, dtype=np.float64) + self.mount

    # -- measurement -------------------------------------------------------

    def _measured_rail(self) -> float:
        """The carriage's measured position, off the live articulation."""
        if self.rail_dof_index is None:
            return 0.0
        positions = _as_numpy(self.robot.get_dof_positions())
        return float(np.atleast_2d(positions)[0][self.rail_dof_index])

    def _measured_chain_q(self) -> np.ndarray:
        """The controlled joints, measured -- and the carriage synced into the model.

        The sync belongs here rather than at the top of ``step()`` because every
        caller of this is about to hand the result to ``solver.forward()`` or
        ``min_singular_value()``, and those are right only if the model holds the
        rail where the robot actually has it. The scripted test reads FK across a
        physics step, and doing it in ``step()`` alone left the model one tick stale
        -- 4.2 mm of carriage travel per tick at 0.25 m/s, which showed up as a
        solver-frame residual that would have tripped its own 5 mm assertion the
        moment the rail got any faster.
        """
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

        Orientation-aware unless ``--flat-floor``: a single constant cannot be right
        for both approaches. **The two heights run the opposite way from the
        Arctos's**, measured on the composed scene -- top-down bottoms out at
        0.080 m and level tracks cleanly to 0.040 m, where on that arm level was the
        higher floor because a horizontal approach drove its elbow through the
        table. Neither number here is a gripper clearance; there is no gripper.
        """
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

        What the VR clutch calibrates against: engaging has to snapshot where the
        tool actually is, in the same frame the controller pose is carried into.
        Goes through ``_measured_chain_q`` so the carriage is synced into the model
        first -- without that the pose is for a robot standing at rail centre.

        Returns ``(translation, rotation)`` in that order, which is NOT the order
        ``_measured_target`` uses internally -- it returns rotation first. Spelled out
        here because unpacking it backwards produces a 3-vector where a 3x3 is
        expected, which surfaces several frames away as "too many indices".
        """
        rotation, translation = self._measured_target(self._measured_chain_q())
        return translation, rotation

    def tool_target_translation(self) -> np.ndarray:
        """Where the tool frame must sit to put the commanded point on target."""
        return tool_from_tcp(self.target_rotation, self.target_translation, self.tcp_offset)

    # -- the control law ---------------------------------------------------

    def step(self, dt: float) -> None:
        # _measured_chain_q() also syncs the carriage into the solver's model. When
        # the operator owns the rail it is not a controlled joint, so the model
        # holds it at neutral unless told otherwise -- and every pose below would
        # then be for a robot standing at rail centre, wrong by the whole excursion.
        # Measured when that sync was missing: the arm chased a target the carriage
        # was already carrying it toward, so a slide moved the tool twice as far as
        # the rail and the solver-frame residual read 364.6 mm.
        measured_q = self._measured_chain_q()
        self.last_rail_position = self._measured_rail()
        measured_pose = self.solver.forward(measured_q)
        measured_rotation = np.asarray(measured_pose.rotation, dtype=np.float64)
        measured_tool = np.asarray(measured_pose.translation, dtype=np.float64)
        measured_point = tcp_from_tool(measured_rotation, measured_tool, self.tcp_offset)
        self.last_measured_tool_world = self.to_world(measured_tool)
        # **The FLANGE above, the TOOL POINT here, and the two differ by the SSG-48's
        # published 0.105 m TCP offset.** Reported separately because reading one for
        # the other cost most of a session: every `measured=` in the debug line is
        # the flange, so a tool-to-object gap taken from it reads 105 mm too large. A
        # sponge held 16 mm below the fingertips was diagnosed as held at 121 mm,
        # which made a correctly-seated grasp look like a friction pinch and sent the
        # wipe height 105 mm into the air.
        self.last_measured_tcp_world = self.to_world(measured_point)
        # Straight from the solver, not from a PhysX tensor read: Pinocchio reports
        # the tool *frame*, so this needs no centre-of-mass correction. The B601's
        # 0.114 m shift_jacobian_reference_point() is structurally unnecessary here.
        self.min_singular_value = self.solver.min_singular_value(measured_q)

        command = self.gamepad.advance()  # (8,): dx,dy,dz,rx,ry,rz,gripper,rail
        self.last_command = _as_numpy(command)
        # command[:6] carries pos_sensitivity/rot_sensitivity (rates) straight
        # through with no dt scaling of its own -- multiplying by dt below is what
        # turns "metres/radians per second" back into "metres/radians this tick".
        raw_command = self.last_command[:6]
        # Binary, not analog: Se3Gamepad's gripper channel is a toggle. The same
        # call the Arctos makes, for the same reason -- there is no trigger axis to
        # interpolate a grip from.
        self.last_gripper_toggle = bool(_as_float(self.last_command[6]) < 0.0)
        self._apply_jaws()
        # The slide. Se3Gamepad's vector ends at the gripper toggle, so this channel
        # comes from the triggers read through gamepad_input alongside it; the stub
        # supplies it directly. Absent on a rail-less build, and read as 0 there.
        rail_rate = (
            _as_float(self.last_command[7])
            if (self.rail_dof_index is not None and self.last_command.size > 7)
            else 0.0
        )

        # Where the SHOULDER sits in the solver's frame. The model is rooted at the
        # fixed rail centre and base_link rides the carriage, so this is what the
        # polar frame has to measure its azimuth about -- see polar_heading. Zero on
        # a rail-less build, where root and shoulder coincide.
        #
        # **Taken from the COMMANDED carriage, not the measured one, and that is not
        # a detail.** Using the measured rail closes a feedback loop: a tangential
        # swing lets the redundant solver slide the rail a little, which moves the
        # centre the next arc is swept about, which changes the radius, which the
        # solver answers with more rail. Measured with the measured rail as origin,
        # a net-zero 30-swing schedule walked the radius **21.5 mm** -- the exact
        # ratchet advance_polar_target was written to eliminate, arriving by a new
        # route. The commanded carriage moves only when the operator pulls a
        # trigger, so the frame stays put while they steer.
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
            # The MEASURED tool point, in the solver's root frame -- which is
            # base_link, so it is already relative to the mount. The polar frame
            # takes its heading from here rather than from the tool's orientation,
            # which is exactly what makes a wrist rotation unable to change what the
            # sticks mean. Measured rather than commanded: the heading has to follow
            # where the arm actually is, or a leashed target would steer the frame.
            tool_position_local=measured_point,
            polar_origin_local=shoulder_local,
        )

        # The slide counts as input: without it, holding only the trigger would
        # fall into the idle branch, which re-bases the target onto the measured
        # pose every tick and would cancel the slide as fast as it was applied.
        command_active = bool(
            np.linalg.norm(raw_command) > 1e-5 or abs(rail_rate) > 1e-5
        )

        # **An absolute pose replaces the accumulation, it does not feed it.** A
        # tracked hand is a pose the operator can see and physically move back, so
        # there is nothing to integrate and nothing to wind up -- which is also why
        # CLAUDE.md records VR passing target_lead_limit=None on the B601 while both
        # desktop drivers carry the leash. The floor, the solve, the failed-solve
        # re-base, the jaws and the rail below are all shared unchanged.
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
            # Carried, not added once: this is what keeps the hand's target riding
            # the carriage instead of being left behind at the rail position the
            # clutch was engaged at.
            translation = translation + self._absolute_rail_offset
            translation, self.last_floor_clamped = clamp_above_floor(
                translation, self.floor_z_solver(rotation)
            )
            # Reported always; clamped only when `leash_absolute_target` says the
            # pose source is not a person. For VR it stays reported-only, because
            # the operator can see the gap and close it by moving their hand, which
            # is the feedback a stick cannot give.
            #
            # An autonomous source sets it, and NOT for the windup reason the stick
            # paths carry: a waypoint is a bounded pose and cannot run away. It is
            # that the leash turns a coarse waypoint into a **rate-limited
            # approach** -- capped 0.12 m ahead of the measured tool, a target
            # 0.4 m away becomes a controlled follow instead of a full-speed slew.
            # That is what makes a stroke safe to write as five poses.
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
                # Integrated in polar coordinates, not as a tangent step: see
                # advance_polar_target. Adding linear_command * dt here instead
                # walks the radius outward ~1.3 mm per swing cycle, monotonically,
                # and that is what "it runs fine at first then misbehaves" was.
                translation = advance_polar_target(
                    self.target_translation, raw_command[:3], float(dt), shoulder_local
                )
            else:
                translation = self.target_translation + linear_command * float(dt)
            # **The slide is added after the frame conversion, deliberately.** It is
            # a translation along the rail and must stay one: run through `polar` it
            # would be read as a radial/tangential pair and swing the target around
            # the shoulder instead of carrying it down the counter. The solver then
            # has to run the rail to follow, because the arm alone cannot reach --
            # and the leash below bounds how far ahead the target may get, which is
            # what keeps a held trigger from winding up.
            if self.rail_dof_index is not None and abs(rail_rate) > 1e-12:
                travelled = self._advance_rail_target(rail_rate, float(dt))
                translation = translation + RAIL_AXIS_LOCAL * travelled
            rotation = self.target_rotation
            rotation_step = angular_command * float(dt)
            if float(np.linalg.norm(rotation_step)) > 1e-9:
                rotation = rodrigues_exp(rotation_step) @ rotation

            # Floor FIRST, leash second. Clamping afterwards would let a target
            # pinned at the floor also count as lead the arm is failing to close,
            # which reads as a stall the operator cannot explain.
            #
            # The floor bounds the COMMANDED POINT -- the TCP, the fingertip plane
            # -- not the flange. It used to clamp the flange, which was the same
            # thing on a bare arm and is not with the SSG-48 fitted: its fingertips
            # hang 0.1811 m below the flange, so a flange held at the old 0.080 m
            # floor put them 0.101 m through the counter. Same lesson as the home
            # pose, which already records "the home height is the TOOL POINT's".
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
            # Velocity-style teleop: releasing the sticks stops the arm where it is
            # instead of leaving a stale Cartesian target still driving it. The
            # leash alone is not enough -- it caps how far the target may lead but
            # never retires a lead the arm has already proven it cannot close.
            self.target_rotation, self.target_translation = measured_rotation, measured_point
            # The commanded carriage re-bases onto the measured one for the same
            # reason: it is the origin the polar frame is swept about, and leaving
            # it where the operator last steered would keep the frame centred on a
            # shoulder the arm has since moved away from. Only here, never while
            # driving -- during a swing this number has to stay put or the ratchet
            # comes straight back.
            if not self.rail_goal_active:
                self.rail_target_position = self.last_rail_position
            # Released clutch re-calibrates onto the measured pose, which already has
            # the carriage in it, so the accumulated offset has done its job and must
            # not be applied twice.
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
                # The target is not reachable from here. Re-base it onto the pose
                # the solver could actually deliver, so the next tick starts from
                # something achievable instead of integrating further into an
                # impossible target.
                #
                # Without this the arm locks up: the line search correctly refuses a
                # step that makes the error worse, so it returns the measured pose
                # unchanged, while the target keeps accumulating against the leash
                # cap. Every further stick push then adds to a target the arm has
                # already proven it cannot reach, and the operator has no way to
                # steer back out -- measured on the B601 as the arm simply ceasing
                # to respond.
                #
                # It matters more on this arm than on either other: the workspace is
                # a half-annulus of 0.21 m radial depth, so an operator reaches its
                # edge in about a second of stick.
                self.target_rotation, self.target_translation = self._measured_target(
                    self.arm_target
                )
            self.robot.set_dof_position_targets(
                self.arm_target, dof_indices=self.chain_dof_indices
            )
        elif self.last_command_active or self.arm_target is None:
            # Freeze the JOINT target once, at the configuration the arm was
            # actually in when the sticks were released, then stop re-issuing it.
            # Re-deriving it from the measured pose every idle tick leaves the drive
            # with ~zero error, so nothing resists gravity and the arm sags --
            # measured 0.198 m of Z droop on the B601 before this branch existed.
            # Holding one fixed joint target is what makes the drive push back.
            self.arm_target = measured_q.copy()
            self.robot.set_dof_position_targets(
                self.arm_target, dof_indices=self.chain_dof_indices
            )
        if not command_active:
            # The target was just re-based onto the measured pose, so the error
            # really is zero. Leaving the last active solve's value on display made
            # a released stick look like a stuck 1e-1 error.
            self.last_ik_error = 0.0
            self.last_ik_iterations = 0
        self.last_command_active = command_active

        # On a square arm a joint against its limit is a LOST DOF, not slack taken
        # up elsewhere: the tool stops tracking in one direction while min_sv can
        # still look healthy. Surfacing the count is what separates that from an
        # actual singularity, which is the fault it otherwise imitates -- and on
        # this arm joint1's +-97.4 degree limit makes it the common case, because
        # the operator hits it simply by swinging too far to one side.
        self.last_saturated_joints = int(
            np.count_nonzero(
                (measured_q - self.arm_lower < 1e-3) | (self.arm_upper - measured_q < 1e-3)
            )
        )
        self.last_world_translation = self.to_world(self.target_translation)
        self._apply_rail()

    def _apply_rail(self) -> None:
        """Command the carriage, when the operator rather than the solver owns it.

        Written every tick rather than on change, unlike the jaws: this is a moving
        target during a slide and a settling one afterwards. When the rail IS in the
        chain the solver has already commanded it as part of the arm write, and a
        second write here would fight it.
        """
        if self.rail_dof_index is None or self.rail_in_chain:
            return
        self.robot.set_dof_position_targets(
            np.array([self.rail_target_position], dtype=np.float32),
            dof_indices=[self.rail_dof_index],
        )

    def _advance_rail_target(self, rate: float, dt: float) -> float:
        """Integrate the slide command, clamped to the rail's own travel.

        Returns the distance actually travelled, which is what gets added to the
        Cartesian target -- so at the end of the rail the target stops with the
        carriage instead of winding up past a limit the arm can never reach.
        The travel comes from the **articulation's** limits, which come from the
        derived URDF, which is the only copy of that number the solver obeys.
        """
        lower, upper = self.rail_limits
        before = self.rail_target_position
        # **Leashed against the measured carriage, and it is not optional.** This is
        # a velocity input, and CLAUDE.md's rule for those is the same everywhere on
        # this project: an accumulated target the hardware cannot keep up with winds
        # up, and the operator has no way to see how far ahead it has got. Measured
        # without it: releasing the trigger left the target ~20 mm past the carriage,
        # so the carriage kept travelling after the operator stopped asking, and the
        # idle-latch check read 17.4 mm of "droop" that was really the slide
        # finishing itself.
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

        Independent of the arm solve on purpose. A failed IK solve, a saturated
        joint or a released stick must not strand the gripper mid-grip -- the jaws
        are not part of the 6-DOF task and nothing about the arm's conditioning has
        any bearing on whether the operator wants them shut.
        """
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

    # -- lifecycle ---------------------------------------------------------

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
        # Not zero: reset() runs on a live articulation and the carriage is wherever
        # it was left. Assuming rail centre would centre the polar frame on a
        # shoulder the arm is not at, silently.
        self.last_rail_position = self._measured_rail()
        self.rail_target_position = self.last_rail_position
        self.last_lead = 0.0
        self.last_rot_lead = 0.0
        self.last_floor_clamped = False
        # Se3Gamepad.reset() zeros its own gripper toggle, i.e. back to open, so the
        # cached value has to go too or the next write is skipped as a no-op and the
        # jaws stay wherever they were.
        self.last_gripper_toggle = False
        self.last_sent_jaw = None

    def resume_after_timeline_restart(self) -> None:
        """Recover after Stop/Play.

        The accumulated pose target is the only cross-tick state that could replay a
        stale lead as one jump. Note that ``world.reset()`` also returns the arm to
        its *imported* all-zeros home rather than the teleop home pose -- rebasing
        keeps that safe, but the caller should say so.
        """
        self.reset()

    def close(self) -> None:
        # Se3Gamepad has no public close()/unsubscribe(); only its __del__
        # unsubscribes. Dropping the last reference forces that deterministically,
        # before the caller's own simulation_app.close().
        self.gamepad = None

    def mapping_banner(self) -> str:
        floor = self.tool_floor_z - self.mount[2]
        level = self.level_floor_z - self.mount[2]
        # Read off isaaclab/devices/gamepad/se3_gamepad.py's own bindings, not
        # assumed: LEFT_STICK_UP -> channel 0, LEFT_STICK_RIGHT -> 1,
        # RIGHT_STICK_UP -> 2, D-pad right/left -> roll, D-pad down/up -> pitch,
        # RIGHT_STICK_RIGHT -> yaw. What those channels MEAN depends on the frame,
        # which is why the first two lines below are per-frame rather than fixed.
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
