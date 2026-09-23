"""Derive a usable PAROL6 URDF from upstream's description, and import it to USD.
Everything written here lands under the gitignored ``robots/parol6/derived/``, regenerated on demand."""

from __future__ import annotations

import math
import shutil
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass, field
from pathlib import Path

from parol6.stl_normals import author_face_normals, crease_normals  # noqa: F401  (re-exported)

# Imported, not copied: two copies could let the solver and the scene disagree
# about how far the carriage can go, and silently.
from parol6.rail import DEFAULT_TRAVEL as DEFAULT_RAIL_TRAVEL

from parol6.asset import (
    ASSET_CHECKOUT,
    MESH_URI_PREFIX,
    SOURCE_MESH_DIR,
    SOURCE_TOOL_MESH_DIR,
    SOURCE_URDF,
    ensure_parol6_asset,
)
from parol6.gripper import (  # noqa: F401  (JAW_* re-exported for resolve-by-name)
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
# The **solver** frame: stays the bare flange even with a tool fitted, which enters
# as an offset rather than by moving the frame.
TOOL_LINK_NAME = "L6"
# The controlled point when a tool is fitted -- upstream's own frame, at the
# fingertip plane. ``TOOL_NONE`` leaves it absent and the offset at zero.
TCP_LINK_NAME = "tool_tcp"

TOOL_NONE = "none"
TOOL_SSG48 = "ssg48"
TOOL_CHOICES = (TOOL_NONE, TOOL_SSG48)

# Upstream's joint names, which collide with its link names and are renamed away;
# nothing downstream of build_parol6_urdf() should ever see these again.
UPSTREAM_JOINT_NAMES = tuple(f"L{i}" for i in range(1, 7))
ARM_JOINT_NAMES = tuple(f"joint{i}" for i in range(1, 7))
JOINT_RENAMES = dict(zip(UPSTREAM_JOINT_NAMES, ARM_JOINT_NAMES))

WORLD_LINK_NAME = "world"
WORLD_JOINT_NAME = "base_joint"

# Inserted above base_link so the carriage becomes the URDF root and fix_base
# pins that instead.
RAIL_LINK_NAME = "rail_base"
RAIL_JOINT_NAME = "rail_joint"
# The prismatic axis, in the joint (= prim) frame. This arm is yawed 180 degrees
# to face the counter, so local +Y is world -Y; this sign makes +rail = world +Y.
RAIL_AXIS_LOCAL = (0.0, -1.0, 0.0)
# The carriage plate's material. Matches Parol6RailConfig.aluminium_color, so the
# plate and the beam it rides on are the same metal.
RAIL_MATERIAL_NAME = "parol6_rail_aluminium"
RAIL_MATERIAL_RGBA = "0.72 0.73 0.75 1"

# world + base_link + L1..L6, and base_joint + L1..L6, as fetched.
EXPECTED_LINK_COUNT = 8
EXPECTED_JOINT_COUNT = 7

# The vendor's published figure for the assembled arm; the correction factor is
# computed against the URDF's own measured total at build time, not hardcoded.
TARGET_TOTAL_MASS_KG = 5.5

# PUBLISHED, transcribed from upstream's URDF (taken over the vendor docs' own,
# conflicting table) so a change to it is loud.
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


@dataclass(frozen=True)
class StepperMotor:
    """One BOM line item, transcribed from the vendor's datasheet drawing.
    ``holding_torque_nm`` is a stall figure, not what the joint can deliver."""

    model: str
    holding_torque_nm: float
    current_a: float
    resistance_ohm: float
    inductance_mh: float
    rotor_inertia_g_cm2: float
    body_length_mm: float
    mass_kg: float


# PUBLISHED, from the hardware repo's BOM: three NEMA17 variants, quantities 1/3/2.
# Torques are transcribed from their datasheets, not the BOM's own catalogue figures.
MOTORS: dict[str, StepperMotor] = {
    "17HS08-1004S": StepperMotor("17HS08-1004S", 0.13, 1.00, 3.50, 4.50, 15.0, 20.0, 0.150),
    "17HS16-2004S1": StepperMotor("17HS16-2004S1", 0.45, 2.00, 1.30, 2.60, 54.0, 40.0, 0.350),
    "17HS24-2104S": StepperMotor("17HS24-2104S", 0.65, 2.10, 1.60, 3.00, 82.0, 60.0, 0.500),
}

# **ASSUMED, and the single most important number in this file.** Ships at 1.0, the
# raw stall figure, so the effort table is an upper bound, not a working limit.
ASSUMED_USABLE_TORQUE_FRACTION = 1.0

# **ASSUMED: the only unpublished input in the effort derivation.** Pinned from BOM
# quantities against the published gearbox mechanism per joint.
ASSUMED_MOTOR_ASSIGNMENT: dict[str, str] = {
    "joint1": "17HS16-2004S1",
    "joint2": "17HS24-2104S",
    "joint3": "17HS24-2104S",
    "joint4": "17HS16-2004S1",
    "joint5": "17HS16-2004S1",
    "joint6": "17HS08-1004S",
}

# The *split* (which joint is belt vs. planetary) is PUBLISHED; the *values* are
# ASSUMED, and J3 runs a planetary through a belt so it carries both in series.
BELT_EFFICIENCY = 0.95
# PUBLISHED: the EG17 series datasheet gives 94% efficiency.
PLANETARY_EFFICIENCY = 0.94
DRIVETRAIN_EFFICIENCY: dict[str, float] = {
    "joint1": BELT_EFFICIENCY,
    "joint2": PLANETARY_EFFICIENCY,
    "joint3": PLANETARY_EFFICIENCY * BELT_EFFICIENCY,
    "joint4": BELT_EFFICIENCY,
    "joint5": BELT_EFFICIENCY,
    "joint6": PLANETARY_EFFICIENCY,
}

# PUBLISHED: upstream authors velocity="3" on every joint, corroborated by the
# vendor's own max-speed video.
UPSTREAM_MAX_VELOCITY = 3.0


def derived_urdf() -> Path:
    return DERIVED_URDF


def derived_usd_dir() -> Path:
    return DERIVED_USD_DIR


@dataclass(frozen=True)
class Parol6UrdfConfig:
    """Every number the repair depends on, in one place and unit-testable.
    Kept free of any ``pxr`` or Isaac Sim import so it can be checked on plain Python."""

    target_total_mass_kg: float = TARGET_TOTAL_MASS_KG
    joint_limits_rad: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(UPSTREAM_JOINT_LIMITS_RAD)
    )
    reduction_ratios: dict[str, float] = field(default_factory=lambda: dict(REDUCTION_RATIOS))
    # Which BOM motor sits on which joint. PUBLISHED torques, ASSUMED assignment --
    # see ASSUMED_MOTOR_ASSIGNMENT for what forces it and what would correct it.
    motor_assignment: dict[str, str] = field(
        default_factory=lambda: dict(ASSUMED_MOTOR_ASSIGNMENT)
    )
    # Per joint, not one flat number: the mechanism is published per joint and a
    # belt and a planetary stage are not the same. See DRIVETRAIN_EFFICIENCY.
    drivetrain_efficiency: dict[str, float] = field(
        default_factory=lambda: dict(DRIVETRAIN_EFFICIENCY)
    )
    # ASSUMED: the only free scalar in the effort derivation. Never tune it to make
    # the model agree with the vendor's payload claim -- that makes it a tautology.
    motor_torque_scale: float = 1.0
    # Holding torque -> usable continuous torque. Ships at 1.0, the stall ceiling;
    # 0.5 is the conventional stepper sizing. See ASSUMED_USABLE_TORQUE_FRACTION.
    usable_torque_fraction: float = ASSUMED_USABLE_TORQUE_FRACTION
    max_velocity: float = UPSTREAM_MAX_VELOCITY
    # The SSG-48 is fitted by default. `target_total_mass_kg` stays the **arm's**
    # 5.5 kg; the mass rescale runs before the graft adds the gripper's own 400 g.
    tool: str = TOOL_SSG48
    gripper: Ssg48Config = field(default_factory=Ssg48Config)
    # The rail. `rail_travel` is NOT a second copy of the scene's number -- it is
    # the same constant, imported, because this is the copy the solver obeys.
    rail: bool = True
    rail_travel: float = DEFAULT_RAIL_TRAVEL
    # ASSUMED, both of them: there is no rail in the vendor's product, so these are
    # a plausible actuator rather than a measurement.
    rail_effort: float = 200.0
    rail_max_velocity: float = 0.5
    # The carriage's own mass. Dynamically irrelevant -- fix_base pins this link --
    # but a massless link risks being merged away or rejected by the importer.
    carriage_mass: float = 0.5
    carriage_inertia: float = 0.01
    # Sized to sit under base_link's off-centre casting and clear the counter's
    # front face -- both were wrong until measured off the composed asset.
    carriage_plate_size: tuple[float, float, float] = (0.205, 0.16, 0.012)
    carriage_plate_offset_x: float = -0.0735

    def __post_init__(self) -> None:
        if self.target_total_mass_kg <= 0.0:
            raise ValueError(
                f"target_total_mass_kg must be positive, got {self.target_total_mass_kg}"
            )
        for label, table in (
            ("joint_limits_rad", self.joint_limits_rad),
            ("reduction_ratios", self.reduction_ratios),
            ("motor_assignment", self.motor_assignment),
            ("drivetrain_efficiency", self.drivetrain_efficiency),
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
        for name, model in self.motor_assignment.items():
            if model not in MOTORS:
                raise ValueError(
                    f"{name} is assigned motor {model!r}, which is not in the BOM. "
                    f"Known models: {sorted(MOTORS)}"
                )
        for name, efficiency in self.drivetrain_efficiency.items():
            if not 0.0 < efficiency <= 1.0:
                raise ValueError(
                    f"{name} drivetrain_efficiency must be in (0, 1], got {efficiency}"
                )
        if self.motor_torque_scale <= 0.0:
            raise ValueError(
                f"motor_torque_scale must be positive, got {self.motor_torque_scale}"
            )
        if not 0.0 < self.usable_torque_fraction <= 1.0:
            raise ValueError(
                f"usable_torque_fraction must be in (0, 1], got "
                f"{self.usable_torque_fraction}. 1.0 is the motor's stall torque and "
                "is already optimistic; above it is not a stepper"
            )
        if self.max_velocity <= 0.0:
            raise ValueError(f"max_velocity must be positive, got {self.max_velocity}")
        if self.rail:
            if self.rail_travel <= 0.0:
                raise ValueError(f"rail_travel must be positive, got {self.rail_travel}")
            if self.rail_effort <= 0.0 or self.rail_max_velocity <= 0.0:
                raise ValueError("rail effort and velocity limits must be positive")
            if self.carriage_mass <= 0.0 or self.carriage_inertia <= 0.0:
                raise ValueError(
                    "the carriage needs real mass and inertia; a massless link risks "
                    "being merged away by the importer and it has no mesh to derive from"
                )
        if self.tool not in TOOL_CHOICES:
            raise ValueError(f"tool must be one of {TOOL_CHOICES}, got {self.tool!r}")

    @property
    def has_tool(self) -> bool:
        return self.tool != TOOL_NONE

    @property
    def total_mass_kg(self) -> float:
        """Arm plus tool -- the **robot's** mass, and the vendor-checkable one."""
        tool_mass = self.gripper.total_mass_kg if self.has_tool else 0.0
        return float(self.target_total_mass_kg) + float(tool_mass)

    @property
    def physx_total_mass_kg(self) -> float:
        """What PhysX sums over the links, carriage included.
        Deliberately different from ``total_mass_kg``: the carriage is scene hardware."""
        carriage = float(self.carriage_mass) if self.rail else 0.0
        return self.total_mass_kg + carriage

    @property
    def nominal_tcp_offset_m(self) -> float:
        """Upstream's *published* TCP distance, and 0.0 with no tool fitted.
        **Not the effective offset** -- see ``parol6_probe.flange_frame()`` for the real one."""
        return float(UPSTREAM_TCP_OFFSET_M) if self.has_tool else 0.0

    @property
    def dof_names(self) -> tuple[str, ...]:
        """Every driven DOF, in URDF order. Resolve by name, never by index.
        **Rail first** -- it is upstream of ``joint1`` in the kinematic chain."""
        rail = (RAIL_JOINT_NAME,) if self.rail else ()
        jaws = JAW_JOINT_NAMES if self.has_tool else ()
        return (*rail, *ARM_JOINT_NAMES, *jaws)

    @property
    def chain_joint_names(self) -> tuple[str, ...]:
        """The DOFs between the fixed root and the tool -- what the IK solves.
        With the rail this is 7 against a 6-DOF task, so the arm is **redundant**."""
        rail = (RAIL_JOINT_NAME,) if self.rail else ()
        return (*rail, *ARM_JOINT_NAMES)

    def limit_rad(self, joint_name: str) -> tuple[float, float]:
        return self.joint_limits_rad[joint_name]

    def motor(self, joint_name: str) -> StepperMotor:
        """The BOM motor driving this joint."""
        return MOTORS[self.motor_assignment[joint_name]]

    def effort_nm(self, joint_name: str) -> float:
        """Joint torque from THIS joint's published motor through its own drivetrain.
        Replaces upstream's flat ``effort="300"`` placeholder on all six joints."""
        return self.stall_torque_nm(joint_name) * self.usable_torque_fraction

    def stall_torque_nm(self, joint_name: str) -> float:
        """The joint torque at the motor's HOLDING torque -- an upper bound, not an effort.
        Reported separately because it is the only part of the chain fully published."""
        return (
            self.motor(joint_name).holding_torque_nm
            * self.reduction_ratios[joint_name]
            * self.drivetrain_efficiency[joint_name]
            * self.motor_torque_scale
        )


def _strip_ros_runtime_elements(robot: ElementTree.Element) -> tuple[int, int]:
    """Drop ``<transmission>`` and ``<gazebo>``. Returns ``(transmissions, gazebo)``.
    Isaac Sim reads neither."""
    transmissions = robot.findall("transmission")
    gazebo = robot.findall("gazebo")
    for element in (*transmissions, *gazebo):
        robot.remove(element)
    return len(transmissions), len(gazebo)


def _strip_world_link(robot: ElementTree.Element) -> None:
    """Remove the ``world`` link and its fixed joint, leaving ``base_link`` as root.
    ``fix_base=True`` at import does the pinning instead."""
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


def _rail_link_element(config: Parol6UrdfConfig) -> ElementTree.Element:
    """The new URDF root: the fixed anchor the carriage slides along.
    Inertial only, no visual -- the plate goes on ``base_link`` instead."""
    link = ElementTree.Element("link", {"name": RAIL_LINK_NAME})
    inertial = ElementTree.SubElement(link, "inertial")
    ElementTree.SubElement(inertial, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
    ElementTree.SubElement(inertial, "mass", {"value": str(float(config.carriage_mass))})
    inertia = str(float(config.carriage_inertia))
    ElementTree.SubElement(
        inertial,
        "inertia",
        {"ixx": inertia, "ixy": "0", "ixz": "0", "iyy": inertia, "iyz": "0", "izz": inertia},
    )
    return link


def _rail_joint_element(config: Parol6UrdfConfig) -> ElementTree.Element:
    """The slide, and it has to be here rather than on the composed stage.
    Verify the axis direction against PhysX (``parol6_sim_check --scene``); do not reason it out."""
    joint = ElementTree.Element("joint", {"name": RAIL_JOINT_NAME, "type": "prismatic"})
    ElementTree.SubElement(joint, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
    ElementTree.SubElement(joint, "parent", {"link": RAIL_LINK_NAME})
    ElementTree.SubElement(joint, "child", {"link": BASE_LINK_NAME})
    ElementTree.SubElement(
        joint, "axis", {"xyz": " ".join(str(v) for v in RAIL_AXIS_LOCAL)}
    )
    ElementTree.SubElement(
        joint,
        "limit",
        {
            "lower": str(-float(config.rail_travel)),
            "upper": str(float(config.rail_travel)),
            "effort": str(float(config.rail_effort)),
            "velocity": str(float(config.rail_max_velocity)),
        },
    )
    return joint


def _add_carriage_visual(robot: ElementTree.Element, config: Parol6UrdfConfig) -> None:
    """Draw the carriage plate on ``base_link``, so it rides with the arm.
    Visual only, never a collider: a collider here would fight the beam it rides on."""
    base = robot.find(f"./link[@name='{BASE_LINK_NAME}']")
    if base is None:
        raise RuntimeError(f"no <link name='{BASE_LINK_NAME}'> to carry the carriage plate")
    size_x, size_y, size_z = (float(v) for v in config.carriage_plate_size)
    visual = ElementTree.SubElement(base, "visual", {"name": "carriage_plate"})
    ElementTree.SubElement(
        visual,
        "origin",
        {"xyz": f"{float(config.carriage_plate_offset_x)} 0 {-size_z / 2.0}", "rpy": "0 0 0"},
    )
    geometry = ElementTree.SubElement(visual, "geometry")
    ElementTree.SubElement(geometry, "box", {"size": f"{size_x} {size_y} {size_z}"})
    ElementTree.SubElement(visual, "material", {"name": RAIL_MATERIAL_NAME})


def _insert_rail(robot: ElementTree.Element, config: Parol6UrdfConfig) -> None:
    """Put ``rail_base`` above ``base_link`` and hang the carriage plate off it."""
    if robot.find(f"./link[@name='{BASE_LINK_NAME}']") is None:
        raise RuntimeError(f"no <link name='{BASE_LINK_NAME}'> to mount the rail above")
    if robot.find(f"./link[@name='{RAIL_LINK_NAME}']") is not None:
        raise RuntimeError(f"a {RAIL_LINK_NAME} link already exists")
    # Must be DEFINED at robot level, not just referenced inline: an undefined
    # reference silently renders as a black, fully transparent arm.
    if robot.find(f"./material[@name='{RAIL_MATERIAL_NAME}']") is None:
        definition = ElementTree.Element("material", {"name": RAIL_MATERIAL_NAME})
        ElementTree.SubElement(definition, "color", {"rgba": RAIL_MATERIAL_RGBA})
        robot.append(definition)
    _add_carriage_visual(robot, config)
    # Two insert(0, ...) calls, so the link lands first and the joint second.
    robot.insert(0, _rail_joint_element(config))
    robot.insert(0, _rail_link_element(config))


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
    Upstream repeats each colour inline with an empty name, not a valid material key."""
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
    A dangling reference is silent in USD -- black and fully transparent."""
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


# The install tree's L6.STL is a flange with a tool fused into it, not a bare
# flange; the source tree's L6 is the bare one, and only it is used for these two.
_BARE_FLANGE_MESHES = ("L6.STL", "L6_simplified.stl")


def _rewrite_mesh_uris(robot: ElementTree.Element) -> int:
    """Point ``package://`` mesh URIs at the upstream checkout, absolutely.
    Two directories answer this URI with different content -- see ``_BARE_FLANGE_MESHES``."""
    rewritten = 0
    for mesh in robot.iter("mesh"):
        filename = mesh.get("filename", "")
        if filename.startswith(MESH_URI_PREFIX):
            name = filename[len(MESH_URI_PREFIX) :]
            root = SOURCE_TOOL_MESH_DIR if name in _BARE_FLANGE_MESHES else SOURCE_MESH_DIR
            mesh.set("filename", str(root / name))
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
    Limits are *transcribed* into ``UPSTREAM_JOINT_LIMITS_RAD``, not merely read."""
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
    Right total, somewhat wrong distribution -- still closer than the unscaled 3.17 kg."""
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
    # Before the graft, deliberately: the gripper's own published 400 g must not be
    # folded into the factor derived from the arm's 5.5 kg.
    factor = _rescale_masses(robot, config)
    tool_links, tool_offset = (
        graft_onto(robot, config.gripper) if config.has_tool else (0, 0.0)
    )
    # Last, after the mass rescale on purpose: the carriage is scene hardware, and
    # scaling it would corrupt the factor.
    if config.rail:
        _insert_rail(robot, config)

    robot.set("name", ROBOT_NAME)

    target = derived_urdf()
    target.parent.mkdir(parents=True, exist_ok=True)
    generated = ElementTree.tostring(robot, encoding="utf-8", xml_declaration=True)
    # Only touch the file when its content actually changes -- an unconditional
    # rewrite would re-import 9 MB of mesh on every launch.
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
        f"rail {'+' + RAIL_JOINT_NAME + ' +-' + format(config.rail_travel, '.4f') + ' m' if config.rail else 'none'}, "
        f"tool {config.tool} (+{tool_links} links, "
        f"{config.gripper.total_mass_kg if config.has_tool else 0.0:.3f} kg, "
        f"seated {tool_offset * 1000:.1f} mm off the flange, TCP "
        f"{(tool_offset + UPSTREAM_TCP_OFFSET_M) * 1000 if config.has_tool else 0.0:.1f} mm) "
        f"-> {config.total_mass_kg:.2f} kg total)",
        flush=True,
    )
    return target


def _author_gripper_sdf(usd_file_path: str, urdf_path: Path) -> None:
    """Switch the SSG-48's colliders to a signed distance field, and say so.
    Split out because it runs on both the fresh import and the cached one."""
    from parol6.gripper import SDF_RESOLUTION, author_sdf_collision

    paths = author_sdf_collision(usd_file_path, urdf_path)
    print(
        f"[parol6] gripper collision on SDF at resolution {SDF_RESOLUTION}: "
        f"{len(paths)} mesh(es) -- {', '.join(Path(p).name for p in paths)}",
        flush=True,
    )


def build_parol6_usd(
    config: Parol6UrdfConfig | None = None,
    *,
    joint_stiffness: float = 2000.0,
    joint_damping: float = 100.0,
) -> str:
    """Import the repaired URDF and return the generated USD file path.
    ``fix_base=True`` pins the URDF *root*: ``rail_base`` with the rail, else ``base_link``."""
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

    config = config or Parol6UrdfConfig()
    urdf_path = build_parol6_urdf(config)
    usd_dir = derived_usd_dir()
    # The importer never overwrites, so reuse a cached import when newer than the
    # URDF, otherwise clear the directory first.
    stem = urdf_path.stem
    cached = usd_dir / stem / f"{stem}.usda"
    if cached.is_file() and cached.stat().st_mtime >= urdf_path.stat().st_mtime:
        print(f"[parol6] reusing cached derived USD: {cached}", flush=True)
        # Re-applied on the cached asset too: idempotent, and a stale cache would
        # otherwise keep serving convex-hull jaws silently.
        _author_gripper_sdf(str(cached), urdf_path)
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
    _author_gripper_sdf(usd_file_path, urdf_path)
    return usd_file_path


def main() -> int:
    """Report what this module derived. Run via ``scripts/parol6_robot.py``."""
    parol6_config = Parol6UrdfConfig()
    path = build_parol6_urdf(parol6_config)
    parsed = ElementTree.parse(path).getroot()
    print(f"[parol6] links:  {[link.get('name') for link in parsed.findall('link')]}")
    print(f"[parol6] joints: {[j.get('name') for j in parsed.findall('joint')]}")
    print(f"[parol6] mass:   {measured_total_mass(parsed):.4f} kg")
    print("[parol6] effort, from the BOM's motors through the published reductions:")
    print(f"           {'joint':<8}{'motor':<15}{'hold':>7}{'ratio':>11}{'eff':>7}{'effort':>10}")
    for joint_name in ARM_JOINT_NAMES:
        motor = parol6_config.motor(joint_name)
        print(
            f"           {joint_name:<8}{motor.model:<15}"
            f"{motor.holding_torque_nm:>6.2f}N{parol6_config.reduction_ratios[joint_name]:>10.4f}:1"
            f"{parol6_config.drivetrain_efficiency[joint_name]:>7.2f}"
            f"{parol6_config.effort_nm(joint_name):>8.2f} N m"
        )
    print(
        "           motor torques are PUBLISHED (BOM); the joint->motor assignment "
        "is inferred -- see ASSUMED_MOTOR_ASSIGNMENT"
    )
    print(f"[parol6] upstream checkout: {ASSET_CHECKOUT}")
    return 0


if __name__ == "__main__":  # `python -m parol6.robot`
    raise SystemExit(main())
