"""The Arctos gamepad control law, driven end to end without Isaac Sim.

``ArctosGamepadController`` keeps every Isaac import function-local and holds no
``SimulationApp``, so ``step()`` can be run against a stub articulation on a plain
interpreter with a *real* ``PinocchioArmIK`` behind it. That is what makes the
properties CLAUDE.md calls non-optional -- the anti-windup leash, the anti-sag
latch, the re-base onto an unreachable target -- testable at all; on the B601 they
live inside an unimportable entrypoint and are only ever exercised by a full
headless Isaac Sim run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import arctos_teleop_math as tm  # noqa: E402
from arctos_asset import SOURCE_XACRO  # noqa: E402
from arctos_gamepad import ArctosGamepadController, ScriptedGamepadStub  # noqa: E402
from arctos_probe import gripper_frame  # noqa: E402
from arctos_robot import (  # noqa: E402
    ARM_JOINT_NAMES,
    JAW_JOINT_NAMES,
    TOOL_LINK_NAME,
    ArctosUrdfConfig,
    build_arctos_urdf,
)

requires_upstream = pytest.mark.skipif(
    not SOURCE_XACRO.is_file(),
    reason="upstream Arctos checkout absent; run scripts/arctos_asset.py first",
)

pytestmark = requires_upstream

DOF_NAMES = [*ARM_JOINT_NAMES, *JAW_JOINT_NAMES]
MOUNT = (-0.10, 0.0, 0.99405)
SURFACE_Z = MOUNT[2]
TOOL_FLOOR_Z = SURFACE_Z + 0.080
LEVEL_FLOOR_Z = SURFACE_Z + tm.LEVEL_SAFE_HEIGHT_M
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

    @property
    def jaw_writes(self):
        return [w for w in self.writes if len(w[0]) == len(JAW_JOINT_NAMES)]


@pytest.fixture(scope="module")
def urdf_path() -> Path:
    return build_arctos_urdf(ArctosUrdfConfig())


@pytest.fixture(scope="module")
def gripper(urdf_path):
    return gripper_frame(urdf_path)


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
    upper[len(ARM_JOINT_NAMES) :] = tm.JAW_TRAVEL_M
    robot = FakeArticulation(lower, upper, mode=mode)
    options = dict(
        mount_position=MOUNT,
        gripper=gripper,
        deadzone=0.18,
        pos_sensitivity=0.15,
        rot_sensitivity=np.deg2rad(40.0),
        lead_limit=0.12,
        tool_floor_z=TOOL_FLOOR_Z,
        level_floor_z=LEVEL_FLOOR_Z,
        gamepad_override=ScriptedGamepadStub(schedule or []),
    )
    options.update(kwargs)
    return robot, ArctosGamepadController(robot, solver, **options)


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
    assert controller.jaw_dof_indices == [
        robot.dof_names.index(n) for n in JAW_JOINT_NAMES
    ]


def test_a_missing_jaw_dof_is_named_in_the_error(urdf_path, gripper):
    solver = make_solver(urdf_path)
    robot = FakeArticulation(np.zeros(len(DOF_NAMES)), np.zeros(len(DOF_NAMES)))
    robot.dof_names = [n for n in DOF_NAMES if n != "jaw1"]
    with pytest.raises(RuntimeError, match="jaw1"):
        ArctosGamepadController(
            robot,
            solver,
            mount_position=MOUNT,
            gripper=gripper,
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

    The lead settles *below* the 0.12 m cap, not at it, and that is the two
    mechanisms composing rather than a weak leash: the leash caps how far the
    target may lead, and the re-base then retires the part the solver has proven
    undeliverable, leaving the target exactly on the reachable frontier. The cap
    itself is tested directly in tests/test_arctos_teleop_math.py.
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
    assert leads[-1] < controller.lead_limit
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
    _, controller = make_controller(
        urdf_path,
        gripper,
        schedule=hold([0.0, 0.0, -0.15, 0.0, 0.0, 0.0, 1.0], 900),
        command_frame="base",
    )
    engaged = False
    for _ in range(600):
        controller.step(DT)
        world_tool_z = controller.tool_target_translation()[2] + MOUNT[2]
        assert world_tool_z >= TOOL_FLOOR_Z - 1e-9
        engaged |= controller.last_floor_clamped
    assert engaged, "the floor never engaged, so this proved nothing"


def test_the_flat_floor_option_uses_the_constant_clearance(urdf_path, gripper):
    _, controller = make_controller(urdf_path, gripper, flat_floor=True)
    assert controller.floor_z_solver(np.eye(3)) == pytest.approx(
        TOOL_FLOOR_Z - MOUNT[2]
    )


def test_the_default_floor_rises_when_the_wrist_is_level(urdf_path, gripper):
    from arctos_probe import level_rotation, topdown_rotation

    _, controller = make_controller(urdf_path, gripper)
    topdown = controller.floor_z_solver(topdown_rotation(0.0, gripper))
    level = controller.floor_z_solver(level_rotation(0.0, gripper))
    assert topdown == pytest.approx(TOOL_FLOOR_Z - MOUNT[2])
    assert level == pytest.approx(LEVEL_FLOOR_Z - MOUNT[2])
    assert level > topdown


# --------------------------------------------------------------------------
# The jaws
# --------------------------------------------------------------------------


def test_the_jaws_are_written_once_per_change(urdf_path, gripper):
    schedule = [
        ("open", 30, np.array(STILL)),
        ("close", 30, np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])),
        ("open", 30, np.array(STILL)),
    ]
    robot, controller = make_controller(urdf_path, gripper, schedule=schedule)
    for _ in range(90):
        controller.step(DT)
    values = [float(w[1][0]) for w in robot.jaw_writes]
    assert values == [
        pytest.approx(tm.JAW_OPEN_M),
        pytest.approx(tm.JAW_CLOSED_M),
        pytest.approx(tm.JAW_OPEN_M),
    ]
    for _, commanded in robot.jaw_writes:
        assert commanded[0] == commanded[1], "the grip must stay symmetric"


def test_the_jaws_are_not_part_of_the_ik_chain(urdf_path, gripper):
    """min_sv must stay a genuine 6x6 quantity, not two structural zeros wide."""
    _, controller = make_controller(urdf_path, gripper)
    assert controller.solver.frame_jacobian(np.zeros(6)).shape == (6, 6)
    for index in controller.jaw_dof_indices:
        assert index not in controller.chain_dof_indices


# --------------------------------------------------------------------------
# The tool point -- "the control should target the eef"
# --------------------------------------------------------------------------


def test_the_sticks_drive_the_finger_midpoint_by_default(urdf_path, gripper):
    _, controller = make_controller(urdf_path, gripper)
    assert np.allclose(controller.tcp_offset, tm.tcp_offset_vector(gripper))
    separation = float(
        np.linalg.norm(controller.tool_target_translation() - controller.target_translation)
    )
    assert separation == pytest.approx(gripper.offset, abs=1e-9)


def test_tool_point_frame_reproduces_the_b601_semantics(urdf_path, gripper):
    _, controller = make_controller(urdf_path, gripper, tool_point="frame")
    assert np.allclose(controller.tcp_offset, 0.0)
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
    assert controller.last_sent_jaw is None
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
