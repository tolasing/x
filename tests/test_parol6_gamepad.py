"""The PAROL6 gamepad control law, driven end to end without Isaac Sim.

``Parol6GamepadController`` keeps every Isaac import function-local and holds no
``SimulationApp``, so ``step()`` can be run against a stub articulation on a plain
interpreter with a *real* ``PinocchioArmIK`` behind it. That is what makes the
properties CLAUDE.md calls non-optional -- the anti-windup leash, the anti-sag
latch, the re-base onto an unreachable target -- testable at all; on the B601 they
live inside an unimportable entrypoint and are only ever exercised by a full
headless Isaac Sim run.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import parol6_teleop_math as tm  # noqa: E402
from parol6_asset import SOURCE_URDF  # noqa: E402
from parol6_gamepad import Parol6GamepadController, ScriptedGamepadStub  # noqa: E402
from parol6_probe import flange_frame  # noqa: E402
from parol6_robot import (  # noqa: E402
    ARM_JOINT_NAMES,
    TOOL_LINK_NAME,
    Parol6UrdfConfig,
    build_parol6_urdf,
)

requires_upstream = pytest.mark.skipif(
    not SOURCE_URDF.is_file(),
    reason="upstream PAROL6 checkout absent; run scripts/parol6_asset.py first",
)

pytestmark = requires_upstream

# No gripper: upstream's description ends at the L6 flange, so the whole
# articulation is the six arm joints.
DOF_NAMES = list(ARM_JOINT_NAMES)
MOUNT = (-0.10, 0.0, 0.99405)
SURFACE_Z = MOUNT[2]
TOOL_FLOOR_Z = SURFACE_Z + tm.TOPDOWN_FLOOR_M
LEVEL_FLOOR_Z = SURFACE_Z + tm.LEVEL_FLOOR_M
DT = 1.0 / 60.0


class FakeArticulation:
    """Minimal stand-in for ``isaacsim.core.experimental.prims.Articulation``.

    ``perfect`` echoes each commanded joint straight back as the measured state --
    an arm with infinitely fast drives. ``frozen`` never moves, which is what a
    stalled arm looks like to the controller and is the only way to reproduce the
    windup case deterministically.
    """

    def __init__(self, lower, upper, *, mode: str = "perfect") -> None:
        self.dof_names = list(DOF_NAMES)
        self._lower = np.asarray(lower, dtype=np.float64)
        self._upper = np.asarray(upper, dtype=np.float64)
        self._positions = np.zeros(len(DOF_NAMES), dtype=np.float64)
        self.mode = mode
        self.writes: list[tuple[tuple[int, ...], np.ndarray]] = []

    def get_dof_positions(self):
        return self._positions[None, :].copy()

    def get_dof_limits(self):
        return (self._lower[None, :].copy(), self._upper[None, :].copy())

    def set_dof_position_targets(self, values, dof_indices=None):
        indices = tuple(int(i) for i in dof_indices)
        commanded = np.asarray(values, dtype=np.float64).reshape(-1)
        self.writes.append((indices, commanded.copy()))
        if self.mode == "perfect":
            self._positions[list(indices)] = commanded

    # -- helpers the tests read ------------------------------------------
    @property
    def chain_writes(self):
        return [w for w in self.writes if len(w[0]) == len(ARM_JOINT_NAMES)]

    # No jaw_writes property: this articulation has no jaw DOFs to write.


@pytest.fixture(scope="module")
def urdf_path() -> Path:
    return build_parol6_urdf(Parol6UrdfConfig())


@pytest.fixture(scope="module")
def gripper(urdf_path):
    """Named `gripper` for symmetry with the sibling modules; it is a flange."""
    return flange_frame(urdf_path)


def make_solver(urdf_path):
    from arm_ik import PinocchioArmIK

    return PinocchioArmIK(
        str(urdf_path), list(ARM_JOINT_NAMES), ee_frame=TOOL_LINK_NAME
    )


def make_controller(urdf_path, gripper, *, mode="perfect", schedule=None, **kwargs):
    solver = make_solver(urdf_path)
    lower = np.zeros(len(DOF_NAMES))
    upper = np.zeros(len(DOF_NAMES))
    arm_lower, arm_upper = solver.controlled_limits
    lower[: len(ARM_JOINT_NAMES)] = arm_lower
    upper[: len(ARM_JOINT_NAMES)] = arm_upper
    robot = FakeArticulation(lower, upper, mode=mode)
    options = dict(
        mount_position=MOUNT,
        flange=gripper,
        deadzone=0.18,
        pos_sensitivity=0.15,
        rot_sensitivity=np.deg2rad(40.0),
        lead_limit=0.12,
        tool_floor_z=TOOL_FLOOR_Z,
        level_floor_z=LEVEL_FLOOR_Z,
        gamepad_override=ScriptedGamepadStub(schedule or []),
    )
    options.update(kwargs)
    return robot, Parol6GamepadController(robot, solver, **options)


def hold(vector, ticks):
    return [("phase", ticks, np.asarray(vector, dtype=np.float64))]


STILL = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]


# --------------------------------------------------------------------------
# Construction
# --------------------------------------------------------------------------


def test_dofs_resolve_by_name_not_index(urdf_path, gripper):
    robot, controller = make_controller(urdf_path, gripper)
    assert controller.chain_dof_names == list(ARM_JOINT_NAMES)
    assert controller.chain_dof_indices == [
        robot.dof_names.index(n) for n in ARM_JOINT_NAMES
    ]
    # And these are the RENAMED names. Upstream calls the joints L1..L6, the same
    # names it gives the links, which is why parol6_robot renames them -- a
    # resolve-by-name convention needs the names to identify one thing each.
    assert all(name.startswith("joint") for name in controller.chain_dof_names)


def test_a_missing_arm_dof_is_named_in_the_error(urdf_path, gripper):
    """And note WHICH name: upstream calls this joint L4, and the rename must hold."""
    solver = make_solver(urdf_path)
    robot = FakeArticulation(np.zeros(len(DOF_NAMES)), np.zeros(len(DOF_NAMES)))
    robot.dof_names = [n for n in DOF_NAMES if n != "joint4"]
    with pytest.raises(RuntimeError, match="joint4"):
        Parol6GamepadController(
            robot,
            solver,
            mount_position=MOUNT,
            flange=gripper,
            deadzone=0.18,
            pos_sensitivity=0.15,
            rot_sensitivity=0.7,
            lead_limit=0.12,
            tool_floor_z=TOOL_FLOOR_Z,
            level_floor_z=LEVEL_FLOOR_Z,
            gamepad_override=ScriptedGamepadStub([]),
        )


def test_the_chain_is_six_joints_with_no_rail(urdf_path, gripper):
    """Square against a 6-DOF task: this is the arm's defining control property."""
    _, controller = make_controller(urdf_path, gripper)
    assert len(controller.chain_dof_indices) == 6
    assert not any("rail" in name for name in controller.chain_dof_names)


# --------------------------------------------------------------------------
# The anti-sag latch
# --------------------------------------------------------------------------


def test_centred_sticks_write_the_hold_once_and_never_again(urdf_path, gripper):
    """Re-deriving the hold every idle tick leaves the drive with zero error.

    Measured on the B601 before this branch existed: 0.198 m of Z droop with the
    sticks centred, because nothing was resisting gravity. Holding ONE fixed joint
    target is what makes the drive push back.
    """
    robot, controller = make_controller(urdf_path, gripper, schedule=hold(STILL, 500))
    for _ in range(200):
        controller.step(DT)
    assert len(robot.chain_writes) == 1
    assert controller.last_ik_error == 0.0


def test_the_latch_re_arms_after_the_sticks_are_used(urdf_path, gripper):
    schedule = [
        ("still", 20, np.array(STILL)),
        ("push", 20, np.array([0.15, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])),
        ("still", 20, np.array(STILL)),
    ]
    robot, controller = make_controller(urdf_path, gripper, schedule=schedule)
    for _ in range(60):
        controller.step(DT)
    trailing = [w for w in robot.chain_writes]
    # One idle latch, twenty active solves, then exactly one more idle latch.
    assert len(trailing) == 22


# --------------------------------------------------------------------------
# Rate integration
# --------------------------------------------------------------------------


def test_the_target_integrates_at_the_commanded_rate(urdf_path, gripper):
    """Se3Gamepad has no dt of its own; the controller is what makes it a speed."""
    ticks = 30
    robot, controller = make_controller(
        urdf_path,
        gripper,
        schedule=hold([0.15, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], ticks + 5),
        command_frame="base",
    )
    start = controller.target_translation.copy()
    for _ in range(ticks):
        controller.step(DT)
    travelled = controller.target_translation - start
    assert travelled[0] == pytest.approx(0.15 * ticks * DT, rel=0.05)
    assert np.allclose(travelled[1:], 0.0, atol=1e-6)


# --------------------------------------------------------------------------
# Anti-windup -- CLAUDE.md: "not optional"
# --------------------------------------------------------------------------


def test_a_stalled_arm_cannot_wind_the_target_up(urdf_path, gripper):
    """A frozen articulation is exactly what a stalled arm looks like from here.

    Without the leash the target integrates forever and every further stick push
    adds to something already unreachable, with the operator unable to see how far
    ahead it has drifted -- measured on the B601 at 0.589 m of position error and
    min_sv 7.2e-4. Unleashed, 500 ticks at 0.15 m/s would be 1.25 m of runaway.

    **The lead settles exactly ON the 0.12 m cap here, where the Arctos's settles
    below it**, and the difference is worth stating because it looks like a weaker
    leash and is not. Measured on this run: the solver succeeds on only 43 of 500
    ticks, so the re-base is firing constantly -- but the articulation is frozen,
    so re-basing onto the pose the solver delivered still leaves the target offset
    from the measured tool, and the next tick's leash pulls it straight back to the
    cap. The property under test is that the lead is BOUNDED and stops growing,
    which is what the two assertions below check. The Arctos's strict `<` was
    incidental to that arm, not a stronger guarantee.

    The cap itself is tested directly in tests/test_parol6_teleop_math.py, and the
    re-base by test_an_unreachable_target_rebases_onto_what_the_solver_delivered.
    """
    _, controller = make_controller(
        urdf_path,
        gripper,
        mode="frozen",
        schedule=hold([0.15, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], 600),
        command_frame="base",
    )
    leads = []
    for _ in range(500):
        controller.step(DT)
        assert controller.last_lead <= controller.lead_limit + 1e-9
        leads.append(controller.last_lead)
    # Bounded and no longer growing: the second half must not exceed the first.
    assert max(leads[250:]) <= max(leads[:250]) + 1e-9
    assert leads[-1] <= controller.lead_limit + 1e-9
    assert leads[-1] > 0.0


def test_the_rotation_leash_caps_independently(urdf_path, gripper):
    _, controller = make_controller(
        urdf_path,
        gripper,
        mode="frozen",
        schedule=hold([0.0, 0.0, 0.0, 0.0, 0.0, 0.7, 1.0], 600),
        command_frame="base",
    )
    for _ in range(400):
        controller.step(DT)
        assert controller.last_rot_lead <= controller.rot_lead_limit + 1e-9
    assert controller.last_rot_lead == pytest.approx(controller.rot_lead_limit, abs=1e-9)


def test_releasing_the_sticks_retires_the_lead(urdf_path, gripper):
    """The leash caps a lead; only the rebase actually retires one."""
    schedule = [
        ("stall", 300, np.array([0.15, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])),
        ("release", 60, np.array(STILL)),
    ]
    _, controller = make_controller(
        urdf_path, gripper, mode="frozen", schedule=schedule, command_frame="base"
    )
    for _ in range(300):
        controller.step(DT)
    assert controller.last_lead > 0.0
    for _ in range(30):
        controller.step(DT)
    assert controller.last_lead == 0.0


# --------------------------------------------------------------------------
# The unreachable-target rebase
# --------------------------------------------------------------------------


def test_an_unreachable_target_rebases_onto_what_the_solver_delivered(urdf_path, gripper):
    """Without this the arm locks up and the operator cannot steer back out."""
    _, controller = make_controller(
        urdf_path,
        gripper,
        mode="frozen",
        schedule=hold([0.15, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], 900),
        command_frame="base",
    )
    rebases = 0
    for _ in range(400):
        controller.step(DT)
        if controller.solver.last_success:
            continue
        # Every tick the solve fails, the target must land on the pose the solver
        # could actually deliver -- not stay parked against the leash cap, which
        # is what left the B601 unsteerable.
        rebases += 1
        rotation, point = controller._measured_target(controller.arm_target)
        assert np.allclose(controller.target_translation, point, atol=1e-9)
        assert np.allclose(controller.target_rotation, rotation, atol=1e-9)
    assert rebases > 0, "the drive-past never stalled, so this proved nothing"


# --------------------------------------------------------------------------
# The bench floor
# --------------------------------------------------------------------------


def test_driving_down_cannot_push_the_tool_through_the_bench(urdf_path, gripper):
    """The bound is the ORIENTATION-AWARE floor, not the top-down constant.

    Asserting against ``TOOL_FLOOR_Z`` -- which is what the Arctos version does --
    fails here by 1 mm, and the failure is the guard working rather than leaking.
    Driving straight down tilts the wrist off vertical as the arm folds, and on
    this arm the floor FALLS as that happens (0.080 m top-down to 0.040 m level),
    so a tool legitimately below the top-down constant is still above its own
    floor. Measured over this descent: the worst (tool_z - its own floor) is
    +0.0000 mm and the lowest commanded height is exactly the level floor. The arm
    rides its floor down and stops on it.
    """
    _, controller = make_controller(
        urdf_path,
        gripper,
        schedule=hold([0.0, 0.0, -0.15, 0.0, 0.0, 0.0, 1.0], 900),
        command_frame="base",
    )
    engaged = False
    lowest = float("inf")
    for _ in range(600):
        controller.step(DT)
        world_tool_z = controller.tool_target_translation()[2] + MOUNT[2]
        own_floor = controller.floor_z_solver(controller.target_rotation) + MOUNT[2]
        assert world_tool_z >= own_floor - 1e-9
        # ...and the level floor is the hard bound underneath every orientation.
        assert world_tool_z >= LEVEL_FLOOR_Z - 1e-9
        lowest = min(lowest, world_tool_z)
        engaged |= controller.last_floor_clamped
    assert engaged, "the floor never engaged, so this proved nothing"
    assert lowest < TOOL_FLOOR_Z, (
        "the descent never went below the top-down constant, so it never exercised "
        "the orientation-aware branch this test exists for"
    )


def test_the_flat_floor_option_uses_the_constant_clearance(urdf_path, gripper):
    _, controller = make_controller(urdf_path, gripper, flat_floor=True)
    assert controller.floor_z_solver(np.eye(3)) == pytest.approx(
        TOOL_FLOOR_Z - MOUNT[2]
    )


def test_the_default_floor_falls_when_the_wrist_is_level(urdf_path, gripper):
    from parol6_probe import level_rotation, topdown_rotation

    _, controller = make_controller(urdf_path, gripper)
    topdown = controller.floor_z_solver(topdown_rotation(0.0, gripper))
    level = controller.floor_z_solver(level_rotation(0.0, gripper))
    assert topdown == pytest.approx(TOOL_FLOOR_Z - MOUNT[2])
    assert level == pytest.approx(LEVEL_FLOOR_Z - MOUNT[2])
    # FALLS, not rises -- the reverse of the Arctos, and measured. See
    # parol6_teleop_math.TOPDOWN_FLOOR_M for the clearance ladder behind it.
    assert level < topdown


# --------------------------------------------------------------------------
# The gripper channel, which is read and deliberately inert
# --------------------------------------------------------------------------


def test_the_gripper_button_is_recorded_but_drives_nothing(urdf_path, gripper):
    """There are no jaws to drive, and the button must not silently do something.

    The Arctos actuates jaw1/jaw2 from this same channel. Here the articulation has
    six DOFs and no jaw pair, so the only correct behaviour is to record the toggle
    for the debug line and write nothing. A write of any other width would mean the
    controller had invented a DOF.
    """
    schedule = [
        ("open", 20, np.array(STILL)),
        ("close", 20, np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])),
        ("open", 20, np.array(STILL)),
    ]
    robot, controller = make_controller(urdf_path, gripper, schedule=schedule)
    toggles = []
    for _ in range(60):
        controller.step(DT)
        toggles.append(controller.last_gripper_toggle)
    assert any(toggles) and not all(toggles), "the toggle was never read"
    for indices, _ in robot.writes:
        assert len(indices) == len(ARM_JOINT_NAMES), (
            f"a write of width {len(indices)} -- the only DOFs here are the six arm joints"
        )


def test_the_chain_jacobian_is_a_genuine_six_by_six(urdf_path, gripper):
    """min_sv must be a real 6x6 quantity, not padded by non-chain DOFs."""
    _, controller = make_controller(urdf_path, gripper)
    assert controller.solver.frame_jacobian(np.zeros(6)).shape == (6, 6)
    assert len(controller.chain_dof_indices) == len(set(controller.chain_dof_indices))


# --------------------------------------------------------------------------
# The tool point -- "the control should target the eef"
# --------------------------------------------------------------------------


def test_both_tool_points_coincide_because_there_is_no_tool(urdf_path, gripper):
    """Asserted so that grafting a gripper makes this fail rather than drift.

    ``flange_frame()`` reports a 0.0 m offset, so 'tcp' and 'frame' are the same
    point today. The B601 recorded what a silently-wrong offset costs -- its jaws
    closed 42 mm past the connector -- so the day ``flange_frame()`` learns an
    SSG-48's offset, this test should fail and be rewritten, not quietly pass.
    """
    _, tcp_controller = make_controller(urdf_path, gripper, tool_point="tcp")
    _, frame_controller = make_controller(urdf_path, gripper, tool_point="frame")
    assert np.allclose(tcp_controller.tcp_offset, 0.0)
    assert np.allclose(frame_controller.tcp_offset, 0.0)
    for controller in (tcp_controller, frame_controller):
        assert np.allclose(
            controller.tool_target_translation(), controller.target_translation
        )


# --------------------------------------------------------------------------
# Lifecycle
# --------------------------------------------------------------------------


def test_reset_drops_a_stale_lead_instead_of_replaying_it(urdf_path, gripper):
    _, controller = make_controller(
        urdf_path,
        gripper,
        mode="frozen",
        schedule=hold([0.15, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], 600),
        command_frame="base",
    )
    for _ in range(300):
        controller.step(DT)
    assert controller.last_lead > 0.0
    controller.reset()
    assert controller.arm_target is None
    assert controller.last_gripper_toggle is False
    assert controller.last_command_active is False
    rotation, point = controller._measured_target(controller._measured_chain_q())
    assert np.allclose(controller.target_translation, point)
    assert np.allclose(controller.target_rotation, rotation)


def test_an_invalid_command_frame_is_rejected_at_construction(urdf_path, gripper):
    with pytest.raises(ValueError, match="command_frame"):
        make_controller(urdf_path, gripper, command_frame="wrist")


def test_an_invalid_tool_point_is_rejected_at_construction(urdf_path, gripper):
    with pytest.raises(ValueError, match="tool_point"):
        make_controller(urdf_path, gripper, tool_point="elbow")


# --------------------------------------------------------------------------
# The polar frame must not ratchet
# --------------------------------------------------------------------------


def _target_radius(controller) -> float:
    position = controller.target_translation
    return float(np.hypot(position[0], position[1]))


@pytest.mark.parametrize("frame", ["polar", "base"])
def test_swinging_back_and_forth_does_not_walk_the_radius(urdf_path, gripper, frame):
    """A net-zero commanded arc must leave the radius where it started.

    The bug this guards, reported from live driving as "it runs good but the errors
    build up and it misbehaves": integrating a polar command by adding
    ``direction * dt`` steps along the TANGENT of the circle, which always lands
    outside it -- in both directions, so swinging back does not cancel it. Measured
    before the fix, with a net-zero arc:

        swing cycle    1     2     3  ...   12
        radius drift  +1.3  +2.6  +4.0  ... +15.4 mm

    On a working annulus 0.21 m deep that walks the tool out of the reachable set
    during ordinary driving. ``advance_polar_target`` integrates in polar
    coordinates instead, where the radius only moves when the radial channel says so.
    """
    pos = 0.15
    cycle = [
        ("right", 40, np.array([0.0, pos, 0.0, 0.0, 0.0, 0.0, 1.0])),
        ("left", 40, np.array([0.0, -pos, 0.0, 0.0, 0.0, 0.0, 1.0])),
    ]
    _, controller = make_controller(
        urdf_path, gripper, command_frame=frame, schedule=cycle * 30
    )
    start = _target_radius(controller)
    for _ in range(30 * 80):
        controller.step(DT)
    drift = abs(_target_radius(controller) - start)
    assert drift < 1e-4, f"{frame} walked the radius {drift * 1000:.2f} mm over 30 swings"


def test_the_polar_radial_channel_still_moves_the_radius(urdf_path, gripper):
    """The other half: fixing the ratchet must not freeze the radius entirely."""
    pos = 0.15
    _, controller = make_controller(
        urdf_path,
        gripper,
        command_frame="polar",
        schedule=hold([pos, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], 60),
    )
    start = _target_radius(controller)
    for _ in range(40):
        controller.step(DT)
    moved = _target_radius(controller) - start
    assert moved == pytest.approx(pos * 40 * DT, rel=0.02)


def test_the_polar_tangential_channel_is_a_constant_LINEAR_speed(urdf_path, gripper):
    """Arc length per tick, not angle per tick -- so the stick feels the same
    whatever radius the tool is at. Asserted because dividing by the wrong radius
    is an easy slip that only shows up far from the base."""
    pos = 0.15
    _, controller = make_controller(
        urdf_path,
        gripper,
        command_frame="polar",
        schedule=hold([0.0, pos, 0.0, 0.0, 0.0, 0.0, 1.0], 60),
    )
    start = controller.target_translation.copy()
    radius = float(np.hypot(start[0], start[1]))
    for _ in range(40):
        controller.step(DT)
    end = controller.target_translation
    swept = abs(math.atan2(end[1], end[0]) - math.atan2(start[1], start[0]))
    assert swept * radius == pytest.approx(pos * 40 * DT, rel=0.02)
