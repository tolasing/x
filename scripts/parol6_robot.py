"""Derive a usable PAROL6 URDF from upstream's description, and import it to USD.

**Start with what is *not* wrong here, because the Arctos experience does not
transfer.** ``parol6.urdf`` is a single valid XML document, 513 lines, with each of
its 8 links and 7 joints defined exactly once. It carries real inertia tensors on
every link. It publishes **position limits**, and a ``velocity`` of 3.0 rad/s that
is corroborated by the vendor's own max-speed video (J2/J3 ~25 RPM ~ 2.6 rad/s,
J4/J5 ~50 RPM ~ 5.2 rad/s). The Arctos branch's largest caveat -- "the joint limits
are guesses, and every number rests on them" -- simply does not apply, and neither
does its invented 1.0 rad/s velocity limit, the assumption ``CLAUDE.md`` records as
having "faked three different bugs".

Six repairs remain. Both descriptions are SolidWorks URDF exporter output, so the
family of defect is the same even where the severity is not:

**1. ``L6`` is ``type="continuous"``.** Same structural break as the Arctos's, and
for the same reason: Pinocchio models a continuous joint as ``JointModelRUBZ`` with
``nq=2, nv=1`` (a cos/sin pair), while ``arm_ik.PinocchioArmIK._full_q()`` indexes
``q`` by joint ordinal and ``__init__`` reads finite limits to clamp against. It is
one joint here rather than all six -- and upstream even authors a ``<limit>`` on it,
which a continuous joint makes Pinocchio ignore. Converting to bounded ``revolute``
is what makes ``nq == nv``.

**2. The joints and the links have the same names.** Upstream names its joints
``L1..L6`` and its links ``L1..L6``. This repo's first convention is "resolve DOFs
and links by name, never by hardcoded index", which that collision makes
ambiguous at every call site; upstream's own MoveIt README warns about its naming.
Renamed to ``joint1..joint6``, which also lets the Arctos modules port across with a
rename rather than a rewrite.

**3. ``effort="300"`` on all six joints** is a placeholder -- 300 N m out of a
NEMA17 is off by two orders of magnitude. Replaced with a per-joint figure
**derived** from the vendor's published reduction ratios (6.4 belt, 20 planetary,
18.095 planetary x belt, 4 belt, 4 belt, 10 planetary). The *shape* of that -- a
shoulder five times stronger than a wrist -- is published fact; the motor's holding
torque and the drivetrain efficiency behind the scale are assumed, and named as
such in ``Parol6UrdfConfig``. It makes a falsifiable prediction, which is the point:
J2 at ~8 N m should hold about 1 kg near the base and give up further out, which is
exactly the "1 kg near the base, 0.5 kg across the workspace" split the vendor
publishes. ``parol6_sim_check.py`` measures whether it does.

**4. The masses are about 1.7x too light** -- the opposite sign to the Arctos's
3.9x-too-heavy. Upstream's links total **3.1697 kg** against a vendor figure of
**5.5 kg**. One uniform scale on mass *and* inertia, the same correction
``arctos_robot`` applies and deliberately not a density, for the reason
``CLAUDE.md`` records against ``CableConfig.segment_mass``.

**This correction is weaker than the Arctos's and must not be quoted as though it
were the same.** There the error was a single wrong density, so one scale was
*exactly* right: mass and every second moment were wrong by one factor, and the
geometry and centres of mass stayed consistent. Here the missing 2.33 kg is almost
certainly six unmodelled NEMA17 steppers, which are **lumped at the joints**, not
spread through the geometry. Scaling uniformly puts the right total on the arm and
the wrong distribution of it -- too much mass in the long links, too little at the
joints. It is better than shipping a 3.17 kg arm, and it is not a measurement.

**5. A ``<link name="world"/>`` and a fixed ``base_joint`` sit above
``base_link``.** ``CLAUDE.md`` records that a joint from world to any link is
consumed as a fixed-base *marker* with its type ignored. Both are stripped so
``base_link`` is the URDF root exactly as on the Arctos, and ``fix_base=True`` does
the pinning.

**6. All seven materials are ``<material name="">``** -- with their rgba defined
inline, so the Arctos's black-and-fully-transparent trap does **not** repeat here.
But an empty name repeated seven times is not a valid material key, and this project
has now found six cases of authored appearance or physics silently never reaching
the runtime. The distinct colours are hoisted to named top-level definitions and
every visual rewritten to reference one, after which ``_check_materials_are_defined``
guards them the same way it guards the Arctos's.

Transmissions (6) and Gazebo elements (7) are dropped, as on the Arctos: Isaac Sim
uses neither.

Everything written here lands under ``robots/parol6/``, which is gitignored:
generated build artifacts, re-derived on demand, with the upstream checkout never
modified.

## The limits upstream publishes twice, differently

The URDF's limits and the vendor documentation's specification table do not agree,
and cannot be reconciled without hardware:

| joint | URDF (rad)     | URDF width | docs width | note                       |
|-------|----------------|------------|------------|----------------------------|
| L1    | -1.7  .. 1.7   | 194.8 deg  | 246.1 deg  | docs wider                 |
| L2    | -0.98 .. 1.0   | 113.5 deg  | 141.6 deg  | docs quoted about -90 deg  |
| L3    | -2.0  .. 1.3   | 189.1 deg  | 395.7 deg  | docs quoted about +180 deg |
| L4    | -2.0  .. 2.0   | 229.2 deg  | 210.9 deg  | URDF wider                 |
| L5    | -2.1  .. 2.1   | 240.6 deg  | 180.0 deg  | URDF wider                 |
| L6    | -3.1  .. 3.1   | 355.2 deg  | 360.0 deg  | agree                      |

The documentation quotes J2, J3 and J6 about non-zero standby poses (-90, +180,
+180 deg), so the zero offset between the two conventions is unknown and the widths
cannot simply be intersected. **We take the URDF's**, because they are
self-consistent with the kinematics actually being solved. ``UPSTREAM_JOINT_LIMITS_RAD``
transcribes them and the build asserts the file still matches, so an upstream change
is loud rather than silent; ``Parol6UrdfConfig.joint_limits_rad`` is where a
deliberate override goes.
"""

from __future__ import annotations

import math
import shutil
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass, field
from pathlib import Path

from stl_normals import author_face_normals, crease_normals  # noqa: F401  (re-exported)

from parol6_asset import (
    ASSET_CHECKOUT,
    MESH_URI_PREFIX,
    SOURCE_MESH_DIR,
    SOURCE_URDF,
    ensure_parol6_asset,
)
from parol6_gripper import (  # noqa: F401  (JAW_* re-exported for resolve-by-name)
    JAW_CLOSED_M,
    JAW_JOINT_NAMES,
    JAW_OPEN_M,
    TOOL_LINK_NAMES,
    UPSTREAM_TCP_OFFSET_M,
    Ssg48Config,
    graft_onto,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

DERIVED_DIR = REPO_ROOT / "robots" / "parol6" / "derived"
DERIVED_URDF = DERIVED_DIR / "urdf" / "parol6_fixed.urdf"
DERIVED_USD_DIR = DERIVED_DIR / "usd"
ROBOT_NAME = "Parol6_Fixed"

BASE_LINK_NAME = "base_link"
# The **solver** frame, and it stays the bare flange even with a tool fitted: every
# Jacobian and conditioning number on this branch is referenced to it, and the tool
# enters as an offset through ``flange_frame().offset`` rather than by moving the
# frame. That is the seam ``parol6_teleop_math.tcp_offset_vector()`` was written for.
TOOL_LINK_NAME = "L6"
# The controlled point when a tool is fitted -- upstream's own frame, at the
# fingertip plane. ``TOOL_NONE`` leaves it absent and the offset at zero.
TCP_LINK_NAME = "tool_tcp"

TOOL_NONE = "none"
TOOL_SSG48 = "ssg48"
TOOL_CHOICES = (TOOL_NONE, TOOL_SSG48)

# Upstream's joint names, which collide with its link names. Repair (2) renames
# them; nothing downstream of build_parol6_urdf() should ever see these again.
UPSTREAM_JOINT_NAMES = tuple(f"L{i}" for i in range(1, 7))
ARM_JOINT_NAMES = tuple(f"joint{i}" for i in range(1, 7))
JOINT_RENAMES = dict(zip(UPSTREAM_JOINT_NAMES, ARM_JOINT_NAMES))

WORLD_LINK_NAME = "world"
WORLD_JOINT_NAME = "base_joint"

# world + base_link + L1..L6, and base_joint + L1..L6, as fetched.
EXPECTED_LINK_COUNT = 8
EXPECTED_JOINT_COUNT = 7

# The vendor's published figure for the assembled arm. The correction factor is
# computed against the URDF's own measured total at build time rather than being
# hardcoded, so re-deriving after any upstream change stays honest.
TARGET_TOTAL_MASS_KG = 5.5

# PUBLISHED, and transcribed from upstream's URDF so a change to it is loud. See
# the module docstring for why these rather than the documentation's table.
UPSTREAM_JOINT_LIMITS_RAD: dict[str, tuple[float, float]] = {
    "joint1": (-1.7, 1.7),
    "joint2": (-0.98, 1.0),
    "joint3": (-2.0, 1.3),
    "joint4": (-2.0, 2.0),
    "joint5": (-2.1, 2.1),
    "joint6": (-3.1, 3.1),
}

# PUBLISHED, from the vendor's Robot Specifications page. J1/J4/J5 are belts, J2/J6
# planetary gearboxes, J3 a planetary gearbox through a belt.
REDUCTION_RATIOS: dict[str, float] = {
    "joint1": 6.4,
    "joint2": 20.0,
    "joint3": 18.0952381,
    "joint4": 4.0,
    "joint5": 4.0,
    "joint6": 10.0,
}

# PUBLISHED: upstream authors velocity="3" on every joint, and the vendor's
# max-speed video corroborates it (J2/J3 ~25 RPM = 2.6 rad/s, J4/J5 ~50 RPM =
# 5.2 rad/s). Three times the Arctos's invented 1.0, and not our number.
UPSTREAM_MAX_VELOCITY = 3.0


def derived_urdf() -> Path:
    return DERIVED_URDF


def derived_usd_dir() -> Path:
    return DERIVED_USD_DIR


@dataclass(frozen=True)
class Parol6UrdfConfig:
    """Every number the repair depends on, in one place and unit-testable.

    Kept free of any ``pxr`` or Isaac Sim import so it can be constructed and
    checked on plain Python, the rule ``BenchRailConfig``, ``CableConfig`` and
    ``ArctosUrdfConfig`` all follow.
    """

    target_total_mass_kg: float = TARGET_TOTAL_MASS_KG
    joint_limits_rad: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(UPSTREAM_JOINT_LIMITS_RAD)
    )
    reduction_ratios: dict[str, float] = field(default_factory=lambda: dict(REDUCTION_RATIOS))
    # ASSUMED, both of them, and the only assumed numbers in the effort derivation.
    # The BOM calls for six 48 mm 2 A NEMA17s across three torque variants; that
    # frame at that current is typically 0.5-0.6 N m holding, so 0.50 is the
    # conservative end. Efficiency covers a two-stage planetary (~0.8) or a belt
    # (~0.95); 0.80 is again the conservative end. The per-joint *ratio* between
    # the six efforts is published fact -- only this overall scale is a guess.
    motor_holding_torque_nm: float = 0.50
    drivetrain_efficiency: float = 0.80
    max_velocity: float = UPSTREAM_MAX_VELOCITY
    # The SSG-48 is fitted by default. `target_total_mass_kg` remains the **arm's**
    # 5.5 kg: the mass rescale runs before the graft, so the gripper's own published
    # 400 g is added on top rather than being scaled by a factor derived for the arm.
    # `total_mass_kg` is what PhysX should then report.
    tool: str = TOOL_SSG48
    gripper: Ssg48Config = field(default_factory=Ssg48Config)

    def __post_init__(self) -> None:
        if self.target_total_mass_kg <= 0.0:
            raise ValueError(
                f"target_total_mass_kg must be positive, got {self.target_total_mass_kg}"
            )
        for label, table in (
            ("joint_limits_rad", self.joint_limits_rad),
            ("reduction_ratios", self.reduction_ratios),
        ):
            missing = [name for name in ARM_JOINT_NAMES if name not in table]
            if missing:
                raise ValueError(f"{label} is missing {missing}")
            extra = [name for name in table if name not in ARM_JOINT_NAMES]
            if extra:
                raise ValueError(f"{label} has unknown joints {extra}")
        for name, (lower, upper) in self.joint_limits_rad.items():
            if not lower < upper:
                raise ValueError(f"{name} limit ({lower}, {upper}) is not an interval")
            if upper - lower > 2.0 * math.pi:
                raise ValueError(
                    f"{name} spans {math.degrees(upper - lower):.1f} deg, more than a turn"
                )
        for name, ratio in self.reduction_ratios.items():
            if ratio <= 0.0:
                raise ValueError(f"{name} reduction ratio must be positive, got {ratio}")
        if self.motor_holding_torque_nm <= 0.0:
            raise ValueError(
                f"motor_holding_torque_nm must be positive, got {self.motor_holding_torque_nm}"
            )
        if not 0.0 < self.drivetrain_efficiency <= 1.0:
            raise ValueError(
                f"drivetrain_efficiency must be in (0, 1], got {self.drivetrain_efficiency}"
            )
        if self.max_velocity <= 0.0:
            raise ValueError(f"max_velocity must be positive, got {self.max_velocity}")
        if self.tool not in TOOL_CHOICES:
            raise ValueError(f"tool must be one of {TOOL_CHOICES}, got {self.tool!r}")

    @property
    def has_tool(self) -> bool:
        return self.tool != TOOL_NONE

    @property
    def total_mass_kg(self) -> float:
        """Arm plus tool -- what ``parol6_sim_check`` reads back off PhysX."""
        tool_mass = self.gripper.total_mass_kg if self.has_tool else 0.0
        return float(self.target_total_mass_kg) + float(tool_mass)

    @property
    def nominal_tcp_offset_m(self) -> float:
        """Upstream's *published* TCP distance, and 0.0 with no tool fitted.

        **Not the effective offset**, and deliberately named so nothing reads it as
        one. Upstream's 0.105 m is measured from the ``L6`` in *their* source package,
        which is a different part from the one this repo's arm uses; the graft then
        seats the tool clear of the arm's own casting and the real distance is that
        seating offset plus this. ``parol6_probe.flange_frame()`` measures the real
        one out of the derived URDF and is the only thing that should be trusted for
        it -- see ``parol6_gripper.seating_offset()``.
        """
        return float(UPSTREAM_TCP_OFFSET_M) if self.has_tool else 0.0

    @property
    def dof_names(self) -> tuple[str, ...]:
        """Every driven DOF, in URDF order. Resolve by name, never by index."""
        return (*ARM_JOINT_NAMES, *JAW_JOINT_NAMES) if self.has_tool else ARM_JOINT_NAMES

    def limit_rad(self, joint_name: str) -> tuple[float, float]:
        return self.joint_limits_rad[joint_name]

    def effort_nm(self, joint_name: str) -> float:
        """Joint torque derived from the published reduction, not guessed flat."""
        return (
            self.reduction_ratios[joint_name]
            * self.motor_holding_torque_nm
            * self.drivetrain_efficiency
        )


def _strip_ros_runtime_elements(robot: ElementTree.Element) -> tuple[int, int]:
    """Drop ``<transmission>`` and ``<gazebo>``. Returns ``(transmissions, gazebo)``.

    ``transmission_interface`` wiring and a Gazebo plugin; Isaac Sim reads neither,
    the same call ``arctos_robot`` makes about upstream's equivalent includes.
    """
    transmissions = robot.findall("transmission")
    gazebo = robot.findall("gazebo")
    for element in (*transmissions, *gazebo):
        robot.remove(element)
    return len(transmissions), len(gazebo)


def _strip_world_link(robot: ElementTree.Element) -> None:
    """Remove the ``world`` link and its fixed joint, leaving ``base_link`` as root.

    A joint from world to a link is consumed as a fixed-base *marker* with its type
    ignored (``CLAUDE.md``, and ``bench_robot.py``'s docstring at length). Keeping it
    would put an extra link in every count and leave the articulation root a guess;
    ``fix_base=True`` at import does the pinning instead.
    """
    world = robot.find(f"./link[@name='{WORLD_LINK_NAME}']")
    joint = robot.find(f"./joint[@name='{WORLD_JOINT_NAME}']")
    if world is None or joint is None:
        raise RuntimeError(
            f"{SOURCE_URDF} has no <link name='{WORLD_LINK_NAME}'> and "
            f"<joint name='{WORLD_JOINT_NAME}'> to strip; upstream's layout changed"
        )
    child = joint.find("child")
    if child is None or child.get("link") != BASE_LINK_NAME:
        raise RuntimeError(
            f"{WORLD_JOINT_NAME} does not attach {BASE_LINK_NAME}; refusing to guess"
        )
    robot.remove(world)
    robot.remove(joint)


def _rename_joints(robot: ElementTree.Element) -> int:
    """``L1..L6`` -> ``joint1..joint6``, so joint and link names stop colliding."""
    renamed = 0
    for old, new in JOINT_RENAMES.items():
        joint = robot.find(f"./joint[@name='{old}']")
        if joint is None:
            raise RuntimeError(f"{SOURCE_URDF} has no <joint name='{old}'>")
        joint.set("name", new)
        renamed += 1
    collisions = sorted(
        {link.get("name") for link in robot.findall("link")}
        & {joint.get("name") for joint in robot.findall("joint")}
    )
    if collisions:
        raise RuntimeError(f"link and joint names still collide: {collisions}")
    return renamed


def _name_materials(robot: ElementTree.Element) -> int:
    """Hoist the inline ``<material name="">`` colours to named definitions.

    Upstream defines the same grey seven times over, once inside each ``<visual>``,
    every one of them with an empty name. Nothing dangles -- so the Arctos's
    black-and-transparent failure cannot happen here -- but an empty name repeated
    seven times is not a material key, and the importer is free to do what it likes
    with it. One named definition per distinct colour, referenced by name, is what
    ``_check_materials_are_defined`` can then actually check.

    Returns the number of distinct definitions created.
    """
    names_by_rgba: dict[str, str] = {}
    for visual in robot.iter("visual"):
        for material in visual.findall("material"):
            color = material.find("color")
            if color is None:
                if not material.get("name"):
                    raise RuntimeError(
                        "a <visual> has an unnamed <material> with no <color>: "
                        "it references nothing and defines nothing"
                    )
                continue
            rgba = color.get("rgba", "")
            name = names_by_rgba.get(rgba)
            if name is None:
                name = f"parol6_material_{len(names_by_rgba)}"
                names_by_rgba[rgba] = name
                definition = ElementTree.Element("material", {"name": name})
                ElementTree.SubElement(definition, "color", {"rgba": rgba})
                robot.append(definition)
            material.set("name", name)
            material.remove(color)
    if not names_by_rgba:
        raise RuntimeError(f"{SOURCE_URDF} authors no <material> colour at all")
    return len(names_by_rgba)


def _check_materials_are_defined(robot: ElementTree.Element) -> int:
    """Every material a ``<visual>`` names must be defined with a colour.

    Ported from ``arctos_robot`` unchanged in intent: a dangling reference is silent
    in USD -- the importer resolves it to ``diffuseColor = (0, 0, 0)`` and
    ``opacity = 0``, and the arm renders as a see-through smear -- so it has to be
    loud here. Returns how many definitions were found.
    """
    defined = {}
    for material in robot.findall("material"):
        color = material.find("color")
        if color is not None:
            defined[material.get("name")] = color.get("rgba", "")

    referenced = {
        material.get("name")
        for visual in robot.iter("visual")
        for material in visual.findall("material")
    }
    dangling = sorted(name for name in referenced if name not in defined)
    if dangling:
        raise RuntimeError(
            f"materials referenced by <visual> but never defined: {dangling}. "
            "The importer resolves these to black and fully transparent."
        )
    for name in sorted(referenced):
        channels = [float(v) for v in defined[name].split()]
        if len(channels) != 4:
            raise RuntimeError(f"material {name!r} has rgba {defined[name]!r}, expected 4 channels")
        if channels[3] <= 0.0:
            raise RuntimeError(f"material {name!r} has alpha {channels[3]}; it would be invisible")
    return len(defined)


def _rewrite_mesh_uris(robot: ElementTree.Element) -> int:
    """Point ``package://`` mesh URIs at the upstream checkout, absolutely.

    The derived URDF lives in its own directory, so a relative path would resolve
    against the wrong root. This file is a gitignored build artifact, so absolute
    paths cost nothing -- the same trade ``bench_robot`` and ``arctos_robot`` make.
    """
    rewritten = 0
    for mesh in robot.iter("mesh"):
        filename = mesh.get("filename", "")
        if filename.startswith(MESH_URI_PREFIX):
            mesh.set("filename", str(SOURCE_MESH_DIR / filename[len(MESH_URI_PREFIX) :]))
            rewritten += 1
    if not rewritten:
        raise RuntimeError(f"No '{MESH_URI_PREFIX}' mesh URIs found in {SOURCE_URDF}")
    return rewritten


def upstream_limits(robot: ElementTree.Element) -> dict[str, tuple[float, float]]:
    """Read the position limits upstream authors, by post-rename joint name."""
    limits = {}
    for name in ARM_JOINT_NAMES:
        joint = robot.find(f"./joint[@name='{name}']")
        if joint is None:
            raise RuntimeError(f"no <joint name='{name}'> to read a limit from")
        limit = joint.find("limit")
        if limit is None:
            raise RuntimeError(f"{name} authors no <limit>")
        limits[name] = (float(limit.get("lower")), float(limit.get("upper")))
    return limits


def _check_limits_match_upstream(robot: ElementTree.Element) -> None:
    """Fail loudly if upstream's published limits have moved under us.

    This is the whole reason the limits are *transcribed* into
    ``UPSTREAM_JOINT_LIMITS_RAD`` rather than merely read: the Arctos branch had to
    invent its limits and says so everywhere, and the honest claim here is
    "upstream publishes these". If upstream changes them, that claim needs
    re-checking rather than quietly following along.
    """
    found = upstream_limits(robot)
    drifted = {
        name: (found[name], UPSTREAM_JOINT_LIMITS_RAD[name])
        for name in ARM_JOINT_NAMES
        if not all(
            math.isclose(a, b, abs_tol=1e-9)
            for a, b in zip(found[name], UPSTREAM_JOINT_LIMITS_RAD[name])
        )
    }
    if drifted:
        raise RuntimeError(
            f"upstream's authored joint limits no longer match "
            f"UPSTREAM_JOINT_LIMITS_RAD: {drifted}. Re-read them and update the "
            "table in this module's docstring before trusting any reach number."
        )


def _bound_arm_joints(robot: ElementTree.Element, config: Parol6UrdfConfig) -> int:
    """Bound every arm joint, and turn the ``continuous`` one into ``revolute``."""
    bounded = 0
    for name in ARM_JOINT_NAMES:
        joint = robot.find(f"./joint[@name='{name}']")
        if joint is None:
            raise RuntimeError(f"{SOURCE_URDF} has no <joint name='{name}'>")
        joint_type = joint.get("type")
        if joint_type not in ("continuous", "revolute"):
            raise RuntimeError(f"{name} is type {joint_type!r}; expected continuous or revolute")
        joint.set("type", "revolute")
        for existing in joint.findall("limit"):
            joint.remove(existing)
        lower, upper = config.limit_rad(name)
        ElementTree.SubElement(
            joint,
            "limit",
            {
                "lower": repr(float(lower)),
                "upper": repr(float(upper)),
                "effort": repr(float(config.effort_nm(name))),
                "velocity": repr(float(config.max_velocity)),
            },
        )
        bounded += 1

    remaining = [j.get("name") for j in robot.iter("joint") if j.get("type") == "continuous"]
    if remaining:
        raise RuntimeError(f"continuous joints survived the conversion: {remaining}")
    return bounded


def measured_total_mass(robot: ElementTree.Element) -> float:
    """Sum of every authored ``<mass value=...>`` in the tree."""
    return sum(float(mass.get("value", 0.0)) for mass in robot.iter("mass"))


def _rescale_masses(robot: ElementTree.Element, config: Parol6UrdfConfig) -> float:
    """Scale mass and inertia by one factor so the arm weighs what it weighs.

    One factor for both keeps the second moments consistent with the masses. Unlike
    the Arctos's, this is **not** an exact correction of a known density error -- see
    repair 4 in the module docstring. It puts the right total on the arm and a
    somewhat wrong distribution of it, which is still much closer than 3.17 kg.
    """
    total = measured_total_mass(robot)
    if total <= 0.0:
        raise RuntimeError(f"{SOURCE_URDF} authors no link mass at all (total {total})")
    factor = config.target_total_mass_kg / total

    for mass in robot.iter("mass"):
        mass.set("value", repr(float(mass.get("value", 0.0)) * factor))
    for inertia in robot.iter("inertia"):
        for moment in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"):
            value = inertia.get(moment)
            if value is None:
                raise RuntimeError(f"an <inertia> in {SOURCE_URDF} is missing {moment}")
            inertia.set(moment, repr(float(value) * factor))
    return factor


def build_parol6_urdf(config: Parol6UrdfConfig | None = None) -> Path:
    """Write the repaired URDF and return its path."""
    config = config or Parol6UrdfConfig()
    source = ensure_parol6_asset()
    tree = ElementTree.parse(source)
    robot = tree.getroot()
    if robot.tag != "robot":
        raise RuntimeError(f"{source} is not a URDF: root element is <{robot.tag}>")

    links = [link.get("name") for link in robot.findall("link")]
    joints = [joint.get("name") for joint in robot.findall("joint")]
    if len(links) != EXPECTED_LINK_COUNT or len(set(links)) != EXPECTED_LINK_COUNT:
        raise RuntimeError(f"expected {EXPECTED_LINK_COUNT} unique links, got {links}")
    if len(joints) != EXPECTED_JOINT_COUNT or len(set(joints)) != EXPECTED_JOINT_COUNT:
        raise RuntimeError(f"expected {EXPECTED_JOINT_COUNT} unique joints, got {joints}")
    for required in (BASE_LINK_NAME, TOOL_LINK_NAME):
        if required not in links:
            raise RuntimeError(f"{source} has no <link name='{required}'>: {links}")

    transmissions, gazebo = _strip_ros_runtime_elements(robot)
    _strip_world_link(robot)
    renamed = _rename_joints(robot)
    _check_limits_match_upstream(robot)
    materials = _name_materials(robot)
    defined = _check_materials_are_defined(robot)
    rewritten = _rewrite_mesh_uris(robot)
    bounded = _bound_arm_joints(robot, config)
    # Before the graft, deliberately: the factor is derived from the arm's own link
    # masses against the vendor's 5.5 kg, and including the gripper's separately
    # published 400 g in that total would rescale a figure that is already correct.
    factor = _rescale_masses(robot, config)
    tool_links, tool_offset = (
        graft_onto(robot, config.gripper) if config.has_tool else (0, 0.0)
    )

    robot.set("name", ROBOT_NAME)

    target = derived_urdf()
    target.parent.mkdir(parents=True, exist_ok=True)
    generated = ElementTree.tostring(robot, encoding="utf-8", xml_declaration=True)
    # Only touch the file when its content actually changes: build_parol6_usd caches
    # the import against this file's mtime, and an unconditional rewrite would
    # re-import 9 MB of mesh on every launch.
    if target.is_file() and target.read_bytes() == generated:
        print(f"[parol6] derived URDF unchanged: {target}", flush=True)
        return target
    target.write_bytes(generated)
    print(
        f"[parol6] derived URDF written: {target} "
        f"({transmissions} transmissions and {gazebo} gazebo elements dropped, "
        f"world link stripped, {renamed} joints renamed, "
        f"{materials} materials named ({defined} defined), "
        f"{rewritten} mesh paths rewritten, {bounded} joints bounded, "
        f"mass x{factor:.4f} -> {config.target_total_mass_kg:.2f} kg, "
        f"tool {config.tool} (+{tool_links} links, "
        f"{config.gripper.total_mass_kg if config.has_tool else 0.0:.3f} kg, "
        f"seated {tool_offset * 1000:.1f} mm off the flange, TCP "
        f"{(tool_offset + UPSTREAM_TCP_OFFSET_M) * 1000 if config.has_tool else 0.0:.1f} mm) "
        f"-> {config.total_mass_kg:.2f} kg total)",
        flush=True,
    )
    return target


def build_parol6_usd(
    config: Parol6UrdfConfig | None = None,
    *,
    joint_stiffness: float = 2000.0,
    joint_damping: float = 100.0,
) -> str:
    """Import the repaired URDF and return the generated USD file path.

    ``fix_base=True`` pins ``base_link``, the URDF root -- the PAROL6 bolts flat to
    the surface it works on, as the Arctos does and as the B601 cannot.

    Gains match the Arctos's 2000/100; this arm is about half its corrected mass
    again, and ``parol6_sim_check`` reports whether they hold.
    """
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

    config = config or Parol6UrdfConfig()
    urdf_path = build_parol6_urdf(config)
    usd_dir = derived_usd_dir()
    # The importer never overwrites: pointed at a directory that already holds a
    # previous import it writes parol6_fixed_1, _2, ... So reuse a cached import
    # when it is newer than the URDF, and otherwise clear the directory first. It
    # names its output after the URDF *file stem*, not the <robot name> attribute --
    # checking ROBOT_NAME here is what made the Arctos cache never hit.
    stem = urdf_path.stem
    cached = usd_dir / stem / f"{stem}.usda"
    if cached.is_file() and cached.stat().st_mtime >= urdf_path.stat().st_mtime:
        print(f"[parol6] reusing cached derived USD: {cached}", flush=True)
        return str(cached)
    if usd_dir.exists():
        shutil.rmtree(usd_dir)
    usd_dir.mkdir(parents=True, exist_ok=True)
    import_config = URDFImporterConfig(
        urdf_path=str(urdf_path),
        usd_path=str(usd_dir),
        merge_fixed_joints=False,
        fix_base=True,
        allow_self_collision=False,
        override_joint_stiffness=joint_stiffness,
        override_joint_damping=joint_damping,
    )
    usd_file_path = URDFImporter(import_config).import_urdf()
    print(f"[parol6] derived USD imported: {usd_file_path}", flush=True)
    meshes = author_face_normals(usd_file_path)
    print(f"[parol6] shading normals authored on {meshes} mesh(es)", flush=True)
    return usd_file_path


if __name__ == "__main__":
    parol6_config = Parol6UrdfConfig()
    path = build_parol6_urdf(parol6_config)
    parsed = ElementTree.parse(path).getroot()
    print(f"[parol6] links:  {[link.get('name') for link in parsed.findall('link')]}")
    print(f"[parol6] joints: {[j.get('name') for j in parsed.findall('joint')]}")
    print(f"[parol6] mass:   {measured_total_mass(parsed):.4f} kg")
    print("[parol6] effort, derived from the published reductions:")
    for joint_name in ARM_JOINT_NAMES:
        print(
            f"           {joint_name}  {parol6_config.reduction_ratios[joint_name]:>10.4f}:1"
            f"  ->  {parol6_config.effort_nm(joint_name):6.2f} N m"
        )
    print(f"[parol6] upstream checkout: {ASSET_CHECKOUT}")
