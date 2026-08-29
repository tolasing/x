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
from parol6_gripper import (  # noqa: E402
    JAW_CLOSED_M,
    JAW_JOINT_NAMES,
    JAW_OPEN_M,
    UPSTREAM_TCP_OFFSET_M,
)
from parol6_robot import (  # noqa: E402
    ARM_JOINT_NAMES,
    RAIL_JOINT_NAME,
    TOOL_LINK_NAME,
    Parol6UrdfConfig,
    build_parol6_urdf,
)

requires_upstream = pytest.mark.skipif(
    not SOURCE_URDF.is_file(),
    reason="upstream PAROL6 checkout absent; run scripts/parol6_asset.py first",
)

pytestmark = requires_upstream

# Six arm joints plus the SSG-48's two jaws. Deliberately in the order **PhysX**
# reports on the real import -- right jaw before left, which is the reverse of the
# URDF -- so a controller that resolved jaws by index rather than by name would fail
# here instead of only on hardware.
# Rail first, matching Parol6UrdfConfig.dof_names and the real import.
DOF_NAMES = [RAIL_JOINT_NAME, *ARM_JOINT_NAMES, JAW_JOINT_NAMES[1], JAW_JOINT_NAMES[0]]
CHAIN_JOINT_NAMES = [RAIL_JOINT_NAME, *ARM_JOINT_NAMES]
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

    def __init__(self, lower, upper, *, mode: str = "perfect", dof_names=None) -> None:
        self.dof_names = list(DOF_NAMES if dof_names is None else dof_names)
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
    # Three writers now, told apart by width: the arm chain, the jaw pair, and the
    # single rail slot the operator owns. Classifying "chain" as "not the jaws"
    # stopped working the moment the rail became its own write, and it failed by
    # counting rail writes as chain writes rather than by raising.
    @property
    def chain_writes(self):
        return [w for w in self.writes if len(w[0]) not in (1, len(JAW_JOINT_NAMES))]

    @property
    def rail_writes(self):
        return [w for w in self.writes if len(w[0]) == 1]

    @property
    def jaw_writes(self):
        return [w for w in self.writes if len(w[0]) == len(JAW_JOINT_NAMES)]


@pytest.fixture(scope="module")
def urdf_path() -> Path:
    return build_parol6_urdf(Parol6UrdfConfig())


@pytest.fixture(scope="module")
def gripper(urdf_path):
    """Named `gripper` for symmetry with the sibling modules; it is a flange."""
    return flange_frame(urdf_path)


def make_solver(urdf_path, *, rail="driven"):
    """``rail`` mirrors --rail-mode, plus "none" for a build with no rail at all.

    "driven" is the shipped default: the operator owns the carriage and the solver
    controls the six arm joints about it.
    """
    from arm_ik import PinocchioArmIK

    names = CHAIN_JOINT_NAMES if rail == "solved" else list(ARM_JOINT_NAMES)
    return PinocchioArmIK(str(urdf_path), list(names), ee_frame=TOOL_LINK_NAME)


def make_controller(urdf_path, gripper, *, mode="perfect", schedule=None, rail="driven", **kwargs):
    solver = make_solver(urdf_path, rail=rail)
    dof_names = [n for n in DOF_NAMES if rail != "none" or n != RAIL_JOINT_NAME]
    lower = np.zeros(len(dof_names))
    upper = np.zeros(len(dof_names))
    chain_lower, chain_upper = solver.controlled_limits
    for name, low, high in zip(solver.controlled_dof_names, chain_lower, chain_upper):
        lower[dof_names.index(name)] = low
        upper[dof_names.index(name)] = high
    for name in JAW_JOINT_NAMES:
        lower[dof_names.index(name)] = JAW_OPEN_M
        upper[dof_names.index(name)] = JAW_CLOSED_M
    robot = FakeArticulation(lower, upper, mode=mode, dof_names=dof_names)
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


# 8 wide: six motion channels, the gripper toggle, and the rail slide.
STILL = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]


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
    # resolve-by-name convention needs the names to identify one thing each. The
    # rail is the one exception, and it is this repo's own insertion.
    assert all(name.startswith("joint") for name in controller.chain_dof_names)
    # The rail lands at DOF 0, ahead of every arm joint, which is exactly why no
    # call site may hardcode an index: every one of them moved when it arrived.
    assert robot.dof_names.index(RAIL_JOINT_NAME) == 0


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


def test_the_operator_owns_the_rail_by_default(urdf_path, gripper):
    """The shipped mode: the rail is a DOF, and the SOLVER does not control it.

    Putting it in the chain makes the arm redundant, which sounds strictly better
    and measured worse to drive. The minimum-norm IK step minimises ``||dq||`` over
    a vector mixing metres and radians; a prismatic column is magnitude 1 against
    this short arm's 0.1..0.35, so the carriage is the cheapest way to satisfy
    anything with a world-Y component. Live, a swing delivered 96% of itself by
    sliding the base and a pure wrist roll travelled the carriage 81 mm.

    The action vector is the articulation's own either way -- rail plus six joints
    plus jaws -- so this changes who decides the rail's value, not what a policy
    trained on these demonstrations predicts.
    """
    _, controller = make_controller(urdf_path, gripper)
    assert controller.chain_dof_names == list(ARM_JOINT_NAMES)
    assert not controller.rail_in_chain
    # But the rail is still a DOF the controller drives, resolved by name.
    assert controller.rail_dof_index == DOF_NAMES.index(RAIL_JOINT_NAME)
    # And the jaws stay out of the chain: they move the fingers, not the tool frame.
    assert not set(JAW_JOINT_NAMES) & set(controller.chain_dof_names)


def test_the_solved_mode_puts_the_rail_in_the_chain(urdf_path, gripper):
    """``--rail-mode solved``, kept for A/B. Seven joints, rail first.

    The chain is taken from the SOLVER, never restated, so a controller cannot end
    up writing the solver's answer into a different set of DOFs -- the two lists
    would be the right length only by luck.
    """
    _, controller = make_controller(urdf_path, gripper, rail="solved")
    assert controller.chain_dof_names == CHAIN_JOINT_NAMES
    assert controller.rail_in_chain and controller.rail_chain_index == 0


def test_a_rail_less_build_still_drives(urdf_path, gripper):
    """``--tool none``-style builds and every pre-rail figure still have to work."""
    _, controller = make_controller(urdf_path, gripper, rail="none")
    assert controller.chain_dof_names == list(ARM_JOINT_NAMES)
    assert controller.rail_dof_index is None
    controller.step(DT)
    assert controller.last_rail_position == 0.0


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
        ("push", 20, np.array([0.15, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])),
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


def test_driving_down_cannot_push_the_tool_point_through_the_bench(urdf_path, gripper):
    """The bound is the ORIENTATION-AWARE floor, applied to the TOOL POINT.

    Two things changed here together, and the second is the substantive one.

    The floor now bounds the **TCP** -- the SSG-48's fingertip plane -- rather than
    the flange. On a bare arm the two coincided; with the gripper fitted the
    fingertips hang 0.1811 m below the flange, so bounding the flange left the
    fingers 0.101 m through the counter. This test therefore watches
    ``target_translation`` (the commanded point) rather than
    ``tool_target_translation()`` (the flange), which is now legitimately free to
    go wherever the wrist puts it.

    And the floor RISES as the wrist levels (0.020 m top-down to 0.100 m level),
    the reverse of the flange-era numbers. Driving straight down tilts the wrist
    off vertical as the arm folds, so the tool point rides a floor that climbs
    under it and stops on it.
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
        world_point_z = controller.target_translation[2] + MOUNT[2]
        own_floor = controller.floor_z_solver(controller.target_rotation) + MOUNT[2]
        assert world_point_z >= own_floor - 1e-9
        # ...and the top-down floor is the hard bound underneath every orientation,
        # because it is now the LOWER of the two.
        assert world_point_z >= TOOL_FLOOR_Z - 1e-9
        lowest = min(lowest, world_point_z)
        engaged |= controller.last_floor_clamped
    assert engaged, "the floor never engaged, so this proved nothing"
    # The wrist tilts off vertical as the arm folds, so the floor CLIMBS under the
    # descending tool and stops it above the top-down constant. That gap is the
    # orientation-aware branch doing something: a flat floor would have let it all
    # the way down to TOOL_FLOOR_Z.
    assert lowest > TOOL_FLOOR_Z + 1e-6, (
        "the descent reached the top-down constant, so the orientation-aware branch "
        "never bound anything"
    )
    assert lowest == pytest.approx(LEVEL_FLOOR_Z), (
        "the tool should come to rest exactly on the floor for the orientation it "
        "ends up in, which for this descent is level"
    )


def test_the_flat_floor_option_uses_the_constant_clearance(urdf_path, gripper):
    _, controller = make_controller(urdf_path, gripper, flat_floor=True)
    assert controller.floor_z_solver(np.eye(3)) == pytest.approx(
        TOOL_FLOOR_Z - MOUNT[2]
    )


def test_the_default_floor_rises_when_the_wrist_is_level(urdf_path, gripper):
    from parol6_probe import level_rotation, topdown_rotation

    _, controller = make_controller(urdf_path, gripper)
    topdown = controller.floor_z_solver(topdown_rotation(0.0, gripper))
    level = controller.floor_z_solver(level_rotation(0.0, gripper))
    assert topdown == pytest.approx(TOOL_FLOOR_Z - MOUNT[2])
    assert level == pytest.approx(LEVEL_FLOOR_Z - MOUNT[2])
    # RISES as the wrist levels. These are TCP floors now, not the flange floors
    # this assertion was written against, and the direction flipped with them:
    # top-down reaches lower because the fingertips hang below the flange. See
    # parol6_teleop_math.TOPDOWN_FLOOR_M for the clearance ladder behind it.
    assert topdown < level


# --------------------------------------------------------------------------
# The gripper channel, which is read and deliberately inert
# --------------------------------------------------------------------------


def test_the_gripper_button_drives_the_jaws_over_a_live_schedule(urdf_path, gripper):
    """Replaces an assertion that the button drove *nothing*, now a tool is fitted.

    That earlier test was a tripwire: with no jaws to drive, a write of any width
    other than the six arm joints would have meant the controller invented a DOF.
    The tool exists now, so the property to hold is that a full open/close/open
    schedule reaches the jaws -- and that every write is still addressed to either
    the arm chain or the jaw pair and never to some third width.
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

    widths = {len(indices) for indices, _ in robot.writes}
    assert widths <= {len(ARM_JOINT_NAMES), len(JAW_JOINT_NAMES), 1}, (
        f"a write of an unexpected width in {sorted(widths)}"
    )
    # Open, closed, open again -- and exactly three writes, because the value only
    # changes at the phase boundaries and a held button must not re-write per tick.
    commanded = [float(values[0]) for _, values in robot.jaw_writes]
    assert commanded == pytest.approx([JAW_OPEN_M, JAW_CLOSED_M, JAW_OPEN_M])


def test_the_chain_jacobian_spans_the_whole_chain(urdf_path, gripper):
    """Six rows because the TASK is 6-DOF; seven columns because the arm is not.

    ``min_sv`` has to be taken over every joint that moves the tool. Leaving the
    rail out would compute conditioning for an arm that cannot slide and report it
    for one that can -- and it would read *worse* than the truth, exactly where the
    rail is doing the work.
    """
    _, controller = make_controller(urdf_path, gripper)
    assert controller.solver.frame_jacobian(np.zeros(6)).shape == (6, 6)
    assert len(controller.chain_dof_indices) == len(set(controller.chain_dof_indices))
    _, redundant = make_controller(urdf_path, gripper, rail="solved")
    assert redundant.solver.frame_jacobian(np.zeros(7)).shape == (6, 7)


# --------------------------------------------------------------------------
# The tool point -- "the control should target the eef"
# --------------------------------------------------------------------------


def test_the_tool_points_now_differ_by_the_gripper_s_published_tcp_offset(urdf_path, gripper):
    """The seam is live: this replaces an assertion that the two points coincided.

    That earlier test existed to fail loudly the day a gripper was grafted rather
    than let a silently-wrong offset through, which is what the B601 paid for when
    its jaws closed 42 mm past the connector. The gripper is now fitted, so the
    invariant to hold is the *other* one: ``tcp`` leads ``frame`` by exactly
    upstream's published offset, along the approach axis and nowhere else.
    """
    _, tcp_controller = make_controller(urdf_path, gripper, tool_point="tcp")
    _, frame_controller = make_controller(urdf_path, gripper, tool_point="frame")

    # `frame` still means the bare flange, which is what makes it a usable A/B.
    assert np.allclose(frame_controller.tcp_offset, 0.0)
    assert np.allclose(
        frame_controller.tool_target_translation(), frame_controller.target_translation
    )

    offset = np.asarray(tcp_controller.tcp_offset, dtype=float)
    # The effective offset is the seating distance PLUS upstream's published 0.105 m,
    # because the arm and the tool come from different upstream revisions and the tool
    # has to be seated clear of this arm's own L6 casting. Asserted against what
    # flange_frame() measured out of the derived URDF rather than against either
    # constant, so neither can drift from the description.
    assert np.linalg.norm(offset) == pytest.approx(gripper.offset, abs=1e-9)
    assert gripper.offset > UPSTREAM_TCP_OFFSET_M, (
        "the tool is seated at the flange origin, where it interpenetrates the L6 casting"
    )
    # Along the approach axis, with no sideways component: a sideways TCP would mean
    # the fingers do not point where the flange does, and every grasp pose built by
    # topdown_rotation/level_rotation assumes they do.
    approach = np.asarray(gripper.approach, dtype=float)
    assert np.dot(offset / np.linalg.norm(offset), approach) == pytest.approx(1.0, abs=1e-9)

    # And it actually moves the controlled point, rather than being carried unused.
    lead = tcp_controller.tool_target_translation() - tcp_controller.target_translation
    assert np.linalg.norm(lead) == pytest.approx(gripper.offset, abs=1e-9)


def test_jaw_endpoints_are_read_off_the_articulation_not_assumed(urdf_path, gripper):
    """Both endpoints come from the live articulation and are checked against it.

    Upstream authors both jaw joints as ``fixed``, so what this guards is a rewritten
    joint type reaching the runtime. A stub reporting a travel the description does
    not agree with has to raise, because the symptom otherwise reads as "the gripper
    never opens" while every joint position looks healthy.
    """
    _, controller = make_controller(urdf_path, gripper)
    assert list(controller.jaw_dof_names) == list(JAW_JOINT_NAMES)
    assert controller.jaw_open == pytest.approx(JAW_OPEN_M, abs=1e-9)
    assert controller.jaw_closed == pytest.approx(JAW_CLOSED_M, abs=1e-9)


def test_the_gripper_toggle_drives_both_jaws_and_writes_only_on_change(urdf_path, gripper):
    """The toggle actuates, and a held button is not a per-tick tensor write."""
    robot, controller = make_controller(urdf_path, gripper)

    controller.last_gripper_toggle = True
    controller._apply_jaws()
    assert controller.last_sent_jaw == pytest.approx(JAW_CLOSED_M)
    writes = len(robot.jaw_writes)
    assert writes == 1
    # Both jaws get the SAME value: JAW_SIGNS puts them on opposite axes, so one
    # number closes them symmetrically.
    indices, values = robot.jaw_writes[-1]
    assert sorted(indices) == sorted(controller.jaw_dof_indices)
    assert np.allclose(values, JAW_CLOSED_M)

    controller._apply_jaws()
    assert len(robot.jaw_writes) == writes, "a held toggle must not re-write every tick"

    controller.last_gripper_toggle = False
    controller._apply_jaws()
    assert controller.last_sent_jaw == pytest.approx(JAW_OPEN_M)
    assert len(robot.jaw_writes) == writes + 1


def test_reset_lets_the_jaws_be_re_commanded(urdf_path, gripper):
    """``Se3Gamepad.reset()`` zeros its own toggle, so the cached value must go too.

    Without clearing it the next write is skipped as a no-op and the jaws stay
    wherever they were while the pad believes they are open.
    """
    robot, controller = make_controller(urdf_path, gripper)
    controller.last_gripper_toggle = True
    controller._apply_jaws()
    controller.reset()
    assert controller.last_sent_jaw is None
    assert controller.last_gripper_toggle is False
    before = len(robot.jaw_writes)
    controller._apply_jaws()
    assert len(robot.jaw_writes) == before + 1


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
