"""Checks on the PAROL6 URDF repair.

Pure Python with no Isaac Sim in the process, the same rule every other module in
``tests/`` follows. The repair rewrites masses, joint types, joint *names* and mesh
paths on a file this repo does not own, so each of the six defects
``parol6_robot`` fixes has a test that fails if the fix is undone.
"""

from __future__ import annotations

import math
import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from parol6_asset import (  # noqa: E402
    EXPECTED_MESH_NAMES,
    MESH_URI_PREFIX,
    SOURCE_MESH_DIR,
    SOURCE_TOOL_MESH_DIR,
    SOURCE_URDF,
)
from parol6_gripper import TOOL_JOINT_NAMES, TOOL_LINK_NAMES  # noqa: E402
from parol6_rail import DEFAULT_TRAVEL as DEFAULT_RAIL_TRAVEL  # noqa: E402
from parol6_robot import (  # noqa: E402
    ARM_JOINT_NAMES,
    BASE_LINK_NAME,
    EXPECTED_JOINT_COUNT,
    EXPECTED_LINK_COUNT,
    RAIL_AXIS_LOCAL,
    RAIL_JOINT_NAME,
    RAIL_LINK_NAME,
    REDUCTION_RATIOS,
    TOOL_LINK_NAME,
    UPSTREAM_JOINT_LIMITS_RAD,
    UPSTREAM_JOINT_NAMES,
    WORLD_JOINT_NAME,
    WORLD_LINK_NAME,
    Parol6UrdfConfig,
    _check_materials_are_defined,
    build_parol6_urdf,
    measured_total_mass,
)

requires_upstream = pytest.mark.skipif(
    not SOURCE_URDF.is_file(),
    reason="upstream PAROL6 checkout absent; run scripts/parol6_asset.py first",
)


@pytest.fixture(scope="module")
def derived_root() -> ElementTree.Element:
    return ElementTree.parse(build_parol6_urdf(Parol6UrdfConfig())).getroot()


@pytest.fixture(scope="module")
def upstream_root() -> ElementTree.Element:
    return ElementTree.parse(SOURCE_URDF).getroot()


# --- the config guards its own inputs ---------------------------------------


def test_config_rejects_unknown_joint() -> None:
    limits = dict(Parol6UrdfConfig().joint_limits_rad)
    limits["joint7"] = (-1.0, 1.0)
    with pytest.raises(ValueError, match="unknown joints"):
        Parol6UrdfConfig(joint_limits_rad=limits)


def test_config_rejects_missing_joint() -> None:
    limits = dict(Parol6UrdfConfig().joint_limits_rad)
    del limits["joint3"]
    with pytest.raises(ValueError, match="missing"):
        Parol6UrdfConfig(joint_limits_rad=limits)


def test_config_rejects_inverted_limit() -> None:
    limits = dict(Parol6UrdfConfig().joint_limits_rad)
    limits["joint2"] = (1.0, -1.0)
    with pytest.raises(ValueError, match="not an interval"):
        Parol6UrdfConfig(joint_limits_rad=limits)


def test_config_rejects_more_than_a_turn() -> None:
    limits = dict(Parol6UrdfConfig().joint_limits_rad)
    limits["joint1"] = (-4.0, 4.0)
    with pytest.raises(ValueError, match="more than a turn"):
        Parol6UrdfConfig(joint_limits_rad=limits)


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("target_total_mass_kg", 0.0, "must be positive"),
        ("motor_torque_scale", -1.0, "must be positive"),
        ("max_velocity", 0.0, "must be positive"),
    ],
)
def test_config_rejects_bad_scalars(field: str, value: float, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Parol6UrdfConfig(**{field: value})


def test_config_rejects_non_positive_ratio() -> None:
    ratios = dict(Parol6UrdfConfig().reduction_ratios)
    ratios["joint4"] = 0.0
    with pytest.raises(ValueError, match="reduction ratio must be positive"):
        Parol6UrdfConfig(reduction_ratios=ratios)


@pytest.mark.parametrize("value", [1.5, 0.0])
def test_config_rejects_an_out_of_range_efficiency(value: float) -> None:
    efficiency = dict(Parol6UrdfConfig().drivetrain_efficiency)
    efficiency["joint3"] = value
    with pytest.raises(ValueError, match="must be in"):
        Parol6UrdfConfig(drivetrain_efficiency=efficiency)


def test_config_rejects_a_motor_that_is_not_in_the_bom() -> None:
    """The assignment is the one unpublished input, so a typo in it must be loud."""
    assignment = dict(Parol6UrdfConfig().motor_assignment)
    assignment["joint2"] = "17HS99-9999S"
    with pytest.raises(ValueError, match="not in the BOM"):
        Parol6UrdfConfig(motor_assignment=assignment)


# --- effort is derived from the published reductions, not guessed flat -------


def test_effort_comes_from_each_joint_s_own_bom_motor() -> None:
    """Motor x published reduction x that joint's own drivetrain, per joint.

    **This assertion used to say something different and weaker**: that
    ``effort / ratio`` was the same constant on all six joints, which is what one
    invented motor torque across the whole arm produces. The BOM calls for three
    different motors, so that constant-ratio property is now deliberately false --
    if it ever comes back, the arm has been collapsed onto a single motor again.

    Upstream authors a flat ``effort="300"``, so the non-flat check stays too.
    """
    config = Parol6UrdfConfig()
    derated = Parol6UrdfConfig(usable_torque_fraction=0.5)
    efforts = {name: config.effort_nm(name) for name in ARM_JOINT_NAMES}
    assert len(set(round(v, 9) for v in efforts.values())) > 1, "effort is flat again"
    for name in ARM_JOINT_NAMES:
        stall = (
            config.motor(name).holding_torque_nm
            * REDUCTION_RATIOS[name]
            * config.drivetrain_efficiency[name]
        )
        assert math.isclose(config.stall_torque_nm(name), stall, rel_tol=1e-12)
        assert math.isclose(
            efforts[name], stall * config.usable_torque_fraction, rel_tol=1e-12
        )
        # **The shipped effort IS the stall figure now**, by explicit decision, so
        # this no longer asserts a derate. What it asserts instead is that the
        # derate still works, which is the property that actually matters: feeding
        # stall torque in gave 8.5 kg of payload against a vendor claim of 1 kg,
        # from entirely correct published inputs, so the escape hatch back to the
        # conventional half-of-holding sizing has to keep functioning.
        assert math.isclose(efforts[name], stall, rel_tol=1e-12)
        assert derated.effort_nm(name) < stall
        assert math.isclose(derated.effort_nm(name), 0.5 * stall, rel_tol=1e-12)
    # Three distinct motors reach the six joints, which is the whole correction.
    assert len({config.motor(name).model for name in ARM_JOINT_NAMES}) == 3
    # The shoulder is the strongest joint and the wrist the weakest -- which is what
    # makes "1 kg near the base, 0.5 kg across the workspace" testable.
    assert max(efforts, key=efforts.get) == "joint2"
    assert efforts["joint2"] > 4.0 * efforts["joint5"]


def test_effort_scales_with_the_assumed_scale_factor() -> None:
    base = Parol6UrdfConfig()
    doubled = Parol6UrdfConfig(motor_torque_scale=2.0 * base.motor_torque_scale)
    for name in ARM_JOINT_NAMES:
        assert math.isclose(doubled.effort_nm(name), 2.0 * base.effort_nm(name), rel_tol=1e-12)


# --- defect 1: the continuous joint is bounded ------------------------------


@requires_upstream
def test_upstream_still_ships_a_continuous_joint(upstream_root: ElementTree.Element) -> None:
    """The reason ``_bound_arm_joints`` exists. If upstream fixes it, simplify."""
    continuous = [j.get("name") for j in upstream_root.iter("joint") if j.get("type") == "continuous"]
    assert continuous == ["L6"], continuous


@requires_upstream
def test_no_continuous_joints_survive(derived_root: ElementTree.Element) -> None:
    """``nq == nv`` depends on this: Pinocchio models continuous joints as nq=2."""
    assert [j.get("name") for j in derived_root.iter("joint") if j.get("type") == "continuous"] == []
    for name in ARM_JOINT_NAMES:
        joint = derived_root.find(f"./joint[@name='{name}']")
        assert joint is not None and joint.get("type") == "revolute"


# --- defect 2: joint and link names no longer collide -----------------------


@requires_upstream
def test_upstream_names_joints_and_links_the_same(upstream_root: ElementTree.Element) -> None:
    """The collision this repo cannot live with, asserted at the source."""
    links = {link.get("name") for link in upstream_root.findall("link")}
    joints = {joint.get("name") for joint in upstream_root.findall("joint")}
    assert links & joints == set(UPSTREAM_JOINT_NAMES)


@requires_upstream
def test_derived_names_do_not_collide(derived_root: ElementTree.Element) -> None:
    links = {link.get("name") for link in derived_root.findall("link")}
    joints = {joint.get("name") for joint in derived_root.findall("joint")}
    assert not links & joints
    assert set(ARM_JOINT_NAMES) <= joints
    # The gripper contributes four joints of its own, and upstream names them
    # tool_body/tool_body_joint and so on -- close enough to a collision to assert.
    assert joints - set(ARM_JOINT_NAMES) == set(TOOL_JOINT_NAMES) | {RAIL_JOINT_NAME}
    # The links keep upstream's names; only the joints move.
    assert set(UPSTREAM_JOINT_NAMES) <= links


# --- defect 3: effort reaches the file --------------------------------------


@requires_upstream
def test_upstream_effort_is_a_flat_placeholder(upstream_root: ElementTree.Element) -> None:
    efforts = {
        limit.get("effort") for joint in upstream_root.iter("joint") for limit in joint.findall("limit")
    }
    assert efforts == {"300"}


@requires_upstream
def test_derived_effort_and_velocity(derived_root: ElementTree.Element) -> None:
    config = Parol6UrdfConfig()
    for name in ARM_JOINT_NAMES:
        limit = derived_root.find(f"./joint[@name='{name}']/limit")
        assert limit is not None
        assert math.isclose(float(limit.get("effort")), config.effort_nm(name), rel_tol=1e-9)
        assert math.isclose(float(limit.get("velocity")), config.max_velocity, rel_tol=1e-9)


# --- defect 4: the mass correction ------------------------------------------


@requires_upstream
def test_upstream_mass_is_light(upstream_root: ElementTree.Element) -> None:
    """~3.17 kg for an arm the vendor sells as 5.5. The opposite sign to the Arctos."""
    total = measured_total_mass(upstream_root)
    assert 3.0 < total < 3.3, total
    assert total < Parol6UrdfConfig().target_total_mass_kg


@requires_upstream
def test_derived_mass_matches_the_target(derived_root: ElementTree.Element) -> None:
    """The rescale hits the arm's 5.5 kg and the tool's own mass rides on top.

    Two figures, deliberately separate: the factor is derived from the arm's links
    against the vendor's 5.5 kg, while the gripper's 400 g is the vendor's own
    published number for a different product and must not be rescaled by it. That is
    why the graft runs *after* the rescale, and this asserts both halves.
    """
    config = Parol6UrdfConfig()
    # Against physx_total_mass_kg, not total_mass_kg. The carriage is a third thing
    # again: scene hardware bolted under the robot, not part of the arm's published
    # 5.5 kg and not part of the tool's 400 g. Folding it into either would turn a
    # figure that can be checked against a vendor into one that cannot.
    assert math.isclose(
        measured_total_mass(derived_root), config.physx_total_mass_kg, rel_tol=1e-9
    )
    assert math.isclose(
        config.physx_total_mass_kg - config.total_mass_kg, config.carriage_mass, rel_tol=1e-9
    )
    assert math.isclose(
        config.total_mass_kg - config.target_total_mass_kg,
        config.gripper.total_mass_kg,
        rel_tol=1e-9,
    )


@requires_upstream
def test_mass_target_is_configurable(tmp_path: Path) -> None:
    """One dataclass field re-derives the whole arm, so a better figure is one edit."""
    config = Parol6UrdfConfig(target_total_mass_kg=7.25)
    root = ElementTree.parse(build_parol6_urdf(config)).getroot()
    # 7.25 is the *arm* target; the tool's published mass rides on top of it.
    assert math.isclose(measured_total_mass(root), config.physx_total_mass_kg, rel_tol=1e-9)
    assert math.isclose(config.total_mass_kg, 7.25 + config.gripper.total_mass_kg, rel_tol=1e-9)
    build_parol6_urdf(Parol6UrdfConfig())  # restore the shipped artifact


@requires_upstream
def test_inertia_scales_with_mass(
    derived_root: ElementTree.Element, upstream_root: ElementTree.Element
) -> None:
    """One factor on both, so the second moments stay consistent with the masses."""
    factor = 5.5 / measured_total_mass(upstream_root)
    for name in EXPECTED_MESH_NAMES:
        before = upstream_root.find(f"./link[@name='{name}']/inertial/inertia")
        after = derived_root.find(f"./link[@name='{name}']/inertial/inertia")
        assert before is not None and after is not None
        for moment in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"):
            assert math.isclose(
                float(after.get(moment)), float(before.get(moment)) * factor, rel_tol=1e-9
            )


@requires_upstream
def test_centres_of_mass_are_untouched(
    derived_root: ElementTree.Element, upstream_root: ElementTree.Element
) -> None:
    """A uniform scale must move no geometry. If it does, it is not a mass fix."""
    for name in EXPECTED_MESH_NAMES:
        before = upstream_root.find(f"./link[@name='{name}']/inertial/origin")
        after = derived_root.find(f"./link[@name='{name}']/inertial/origin")
        assert before is not None and after is not None
        assert before.get("xyz") == after.get("xyz")


# --- defect 5: the world link is gone ---------------------------------------


@requires_upstream
def test_upstream_has_a_world_link(upstream_root: ElementTree.Element) -> None:
    assert upstream_root.find(f"./link[@name='{WORLD_LINK_NAME}']") is not None
    assert upstream_root.find(f"./joint[@name='{WORLD_JOINT_NAME}']") is not None


@requires_upstream
def test_derived_root_is_the_rail_carriage(derived_root: ElementTree.Element) -> None:
    """``rail_base``, not ``base_link``, and that is what makes the rail a DOF.

    ``fix_base=True`` pins the URDF root. With ``rail_base`` there and ``base_link``
    hanging off a prismatic joint below it, the carriage is the anchor and the whole
    robot rides the slide. Pinning ``base_link`` instead is precisely the failure
    ``bench_robot.py``'s docstring records: the DOF exists, its drive tracks its
    target perfectly, and the *anchor* slides while the robot stays put.
    """
    assert derived_root.find(f"./link[@name='{WORLD_LINK_NAME}']") is None
    assert derived_root.find(f"./joint[@name='{WORLD_JOINT_NAME}']") is None
    children = {joint.find("child").get("link") for joint in derived_root.findall("joint")}
    parents = {joint.find("parent").get("link") for joint in derived_root.findall("joint")}
    assert parents - children == {RAIL_LINK_NAME}

    rail = derived_root.find(f"./joint[@name='{RAIL_JOINT_NAME}']")
    assert rail is not None and rail.get("type") == "prismatic"
    assert rail.find("parent").get("link") == RAIL_LINK_NAME
    assert rail.find("child").get("link") == BASE_LINK_NAME
    # The axis is the module's own constant, so the URDF and the controller cannot
    # disagree about which way the carriage goes -- a disagreement that would be
    # silent, the arm simply sliding the wrong way with every joint looking healthy.
    assert tuple(float(v) for v in rail.find("axis").get("xyz").split()) == RAIL_AXIS_LOCAL
    # The travel is the SCENE's number. CLAUDE.md: the limit the solver obeys lives
    # in the URDF, and a travel raised in the config alone changes nothing at all.
    lower = float(rail.find("limit").get("lower"))
    upper = float(rail.find("limit").get("upper"))
    assert math.isclose(upper, DEFAULT_RAIL_TRAVEL, rel_tol=1e-9)
    assert math.isclose(lower, -DEFAULT_RAIL_TRAVEL, rel_tol=1e-9)


@requires_upstream
def test_the_rail_can_be_left_out(tmp_path: Path) -> None:
    """``rail=False`` rebuilds the flat-bolted arm every earlier figure was taken on."""
    config = Parol6UrdfConfig(rail=False)
    root = ElementTree.parse(build_parol6_urdf(config)).getroot()
    assert root.find(f"./link[@name='{RAIL_LINK_NAME}']") is None
    assert root.find(f"./joint[@name='{RAIL_JOINT_NAME}']") is None
    parents = {joint.find("parent").get("link") for joint in root.findall("joint")}
    children = {joint.find("child").get("link") for joint in root.findall("joint")}
    assert parents - children == {BASE_LINK_NAME}
    assert config.dof_names[0] != RAIL_JOINT_NAME
    assert math.isclose(config.physx_total_mass_kg, config.total_mass_kg, rel_tol=1e-9)
    build_parol6_urdf(Parol6UrdfConfig())  # restore the shipped artifact


# --- defect 6: materials are named and defined ------------------------------


@requires_upstream
def test_upstream_materials_are_all_unnamed(upstream_root: ElementTree.Element) -> None:
    names = {material.get("name") for material in upstream_root.iter("material")}
    assert names == {""}


@requires_upstream
def test_derived_materials_are_named_and_defined(derived_root: ElementTree.Element) -> None:
    referenced = {
        material.get("name")
        for visual in derived_root.iter("visual")
        for material in visual.findall("material")
    }
    assert referenced and "" not in referenced
    assert _check_materials_are_defined(derived_root) >= len(referenced)


def test_dangling_material_reference_raises() -> None:
    """The Arctos's black-and-transparent failure, guarded here before it happens."""
    robot = ElementTree.fromstring(
        '<robot name="t"><link name="a"><visual><material name="ghost"/></visual></link></robot>'
    )
    with pytest.raises(RuntimeError, match="never defined"):
        _check_materials_are_defined(robot)


def test_zero_alpha_material_raises() -> None:
    robot = ElementTree.fromstring(
        '<robot name="t">'
        '<material name="clear"><color rgba="1 1 1 0"/></material>'
        '<link name="a"><visual><material name="clear"/></visual></link>'
        "</robot>"
    )
    with pytest.raises(RuntimeError, match="would be invisible"):
        _check_materials_are_defined(robot)


# --- the published limits, and the guard against them moving ----------------


@requires_upstream
def test_transcribed_limits_match_upstream(upstream_root: ElementTree.Element) -> None:
    """The honest claim on this branch is "upstream publishes these". Check it.

    ``UPSTREAM_JOINT_LIMITS_RAD`` is a transcription, and a transcription that has
    drifted from its source is worse than no transcription: it would let this branch
    keep saying "published" about numbers that are no longer published.
    """
    for upstream_name, derived_name in zip(UPSTREAM_JOINT_NAMES, ARM_JOINT_NAMES):
        limit = upstream_root.find(f"./joint[@name='{upstream_name}']/limit")
        assert limit is not None
        assert (float(limit.get("lower")), float(limit.get("upper"))) == pytest.approx(
            UPSTREAM_JOINT_LIMITS_RAD[derived_name]
        )


@requires_upstream
def test_derived_limits_are_the_configured_ones(derived_root: ElementTree.Element) -> None:
    for name in ARM_JOINT_NAMES:
        limit = derived_root.find(f"./joint[@name='{name}']/limit")
        lower, upper = UPSTREAM_JOINT_LIMITS_RAD[name]
        assert float(limit.get("lower")) == pytest.approx(lower)
        assert float(limit.get("upper")) == pytest.approx(upper)


def test_limits_are_asymmetric() -> None:
    """Worth asserting, because it is the whole difference from the Arctos.

    ``arctos_robot.JOINT_LIMITS_DEG`` is six invented symmetric ranges. These are
    upstream's, and three of them are not symmetric -- which is what a real
    mechanism looks like and what a guess does not.
    """
    asymmetric = [
        name
        for name, (lower, upper) in UPSTREAM_JOINT_LIMITS_RAD.items()
        if not math.isclose(-lower, upper, rel_tol=1e-9)
    ]
    assert sorted(asymmetric) == ["joint2", "joint3"]


# --- structure and paths ----------------------------------------------------


@requires_upstream
def test_upstream_counts(upstream_root: ElementTree.Element) -> None:
    assert len(upstream_root.findall("link")) == EXPECTED_LINK_COUNT
    assert len(upstream_root.findall("joint")) == EXPECTED_JOINT_COUNT


@requires_upstream
def test_derived_counts_and_required_links(derived_root: ElementTree.Element) -> None:
    """Upstream's counts, less the stripped world link, plus the grafted tool."""
    links = [link.get("name") for link in derived_root.findall("link")]
    joints = [joint.get("name") for joint in derived_root.findall("joint")]
    # -1 for the stripped world link, +1 for the rail carriage inserted above it.
    assert len(links) == EXPECTED_LINK_COUNT - 1 + len(TOOL_LINK_NAMES) + 1
    assert len(joints) == EXPECTED_JOINT_COUNT - 1 + len(TOOL_JOINT_NAMES) + 1
    assert len(set(links)) == len(links), "a link is defined twice"
    for required in (BASE_LINK_NAME, TOOL_LINK_NAME, *TOOL_LINK_NAMES):
        assert required in links


@requires_upstream
def test_the_bare_flange_build_adds_no_tool() -> None:
    """``--tool none`` stays a supported build, and is what the old numbers used.

    Every figure this branch measured before the gripper existed was taken on that
    build, so it has to remain reproducible rather than becoming unreachable.
    """
    config = Parol6UrdfConfig(tool="none")
    root = ElementTree.parse(build_parol6_urdf(config)).getroot()
    links = {link.get("name") for link in root.findall("link")}
    assert not links & set(TOOL_LINK_NAMES)
    assert math.isclose(
        measured_total_mass(root),
        config.target_total_mass_kg + config.carriage_mass,
        rel_tol=1e-9,
    )
    assert config.nominal_tcp_offset_m == 0.0
    assert config.dof_names == (RAIL_JOINT_NAME, *ARM_JOINT_NAMES)
    build_parol6_urdf(Parol6UrdfConfig())  # restore the shipped artifact


@requires_upstream
def test_ros_runtime_elements_are_dropped(derived_root: ElementTree.Element) -> None:
    assert derived_root.findall("transmission") == []
    assert derived_root.findall("gazebo") == []


@requires_upstream
def test_mesh_uris_are_absolute_and_exist(derived_root: ElementTree.Element) -> None:
    filenames = [mesh.get("filename") for mesh in derived_root.iter("mesh")]
    assert filenames
    arm_meshes = tool_meshes = 0
    for filename in filenames:
        assert not filename.startswith(MESH_URI_PREFIX)
        path = Path(filename)
        assert path.is_absolute()
        assert path.is_file(), filename
        # Upstream answers `package://parol6/meshes/` with TWO directories, each
        # holding only half the files: the committed colcon install tree carries the
        # arm meshes, the source package carries the tool meshes. One rewrite cannot
        # serve both, and getting it wrong fails by silently missing meshes rather
        # than by an error -- so assert which root each came from, not just that it
        # exists. See parol6_asset.TOOL_MESH_ROOT_TRAP.
        if SOURCE_MESH_DIR in path.parents:
            arm_meshes += 1
        elif SOURCE_TOOL_MESH_DIR in path.parents:
            tool_meshes += 1
        else:
            raise AssertionError(f"{filename} is under neither mesh root")
    assert arm_meshes, "no mesh resolved against the arm's install-tree root"
    assert tool_meshes, "no mesh resolved against the tool's source-tree root"


@requires_upstream
def test_rebuild_is_byte_identical() -> None:
    """The USD import caches on this file's mtime; an unstable write re-imports 9 MB."""
    first = build_parol6_urdf(Parol6UrdfConfig()).read_bytes()
    assert build_parol6_urdf(Parol6UrdfConfig()).read_bytes() == first
