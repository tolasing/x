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
**derived from the BOM's own motors** through the published reduction ratios
(6.4 belt, 20 planetary, 18.095 planetary x belt, 4 belt, 4 belt, 10 planetary).

This derivation was wrong once already and the correction is worth recording. The
first version multiplied the published ratios by **one** motor holding torque of
0.50 N m, justified by a comment claiming the BOM called for "six 48 mm 2 A
NEMA17s". It does not. It calls for **three different motors** -- ``17HS08-1004S``
at 0.16 N m, ``17HS16-2004S1`` at 0.45 and ``17HS24-2104S`` at 0.65, in 20/40/60 mm
bodies, quantities 1/3/2 -- and their torques are published. Collapsing them to one
figure did not merely get the table's scale wrong, it got its **shape** wrong,
while this project recorded the opposite ("the shape is published fact; only the
scale is a guess"). The efficiency was flat 0.80 for the same reason, though the
mechanism is published per joint and a belt is not a planetary.

What remains assumed is named as such in ``Parol6UrdfConfig``: which motor sits on
which joint (``ASSUMED_MOTOR_ASSIGNMENT`` -- quantities and mechanism nearly force
it, but nobody publishes it), the two efficiency *values*, and
``motor_torque_scale``. It still makes a falsifiable prediction, which is the
point: J2 at ~10.4 N m against J6 at ~1.28 says the wrist gives out long before
the shoulder, and ``parol6_sim_check.py`` and ``parol6_payload.py`` measure it.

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

from parol6.stl_normals import author_face_normals, crease_normals  # noqa: F401  (re-exported)

# The rail's travel, from the module that also sizes the beam. Two independent
# copies would let the solver and the scene disagree about how far the carriage
# can go, and the failure is silent -- see bench_rail.DEFAULT_RAIL_TRAVEL, where a
# sweep sat at 93.1% reporting an excursion pinned at exactly the stale limit.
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

# The rail, inserted above base_link so the carriage becomes the URDF root and
# fix_base pins that instead. See _rail_joint_element for why it cannot be bolted
# onto the composed stage.
RAIL_LINK_NAME = "rail_base"
RAIL_JOINT_NAME = "rail_joint"
# The prismatic axis, in the joint frame -- which an identity origin makes the
# parent (``rail_base``) frame, i.e. the robot prim's own. **Not the B601's
# ``0 1 0``**: this arm's prim is yawed 180 degrees to face the counter, so local
# +Y is world -Y and this sign is what makes a positive rail command travel along
# world +Y. See _rail_joint_element.
#
# One tuple, read by both the URDF writer and the controller, because they have to
# agree about which way the carriage goes and disagreeing is silent: the arm would
# simply slide the wrong way while every joint position looked healthy.
RAIL_AXIS_LOCAL = (0.0, -1.0, 0.0)
# The carriage plate's material. Matches Parol6RailConfig.aluminium_color, so the
# plate and the beam it rides on are the same metal.
RAIL_MATERIAL_NAME = "parol6_rail_aluminium"
RAIL_MATERIAL_RGBA = "0.72 0.73 0.75 1"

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


@dataclass(frozen=True)
class StepperMotor:
    """One BOM line item, transcribed from the vendor's datasheet drawing.

    ``holding_torque_nm`` is the datasheet's HOLDING TORQUE row: the torque the
    motor resists at standstill, both phases energised at rated current. It is a
    **stall** figure and is not what the joint can deliver -- see
    ``ASSUMED_USABLE_TORQUE_FRACTION``, which is the whole reason that distinction
    is spelled out here.
    """

    model: str
    holding_torque_nm: float
    current_a: float
    resistance_ohm: float
    inductance_mh: float
    rotor_inertia_g_cm2: float
    body_length_mm: float
    mass_kg: float


# PUBLISHED, from the hardware repository's BOM (Motors table):
# github.com/Source-Robotics/PAROL6-Desktop-robot-arm/blob/main/BOM/BOM.md
# Three variants, quantities 1 / 3 / 2, all NEMA 17 frames at different lengths.
# Holding torque and current are the vendor's catalogue figures, cross-checked
# against independent resellers.
#
# **This replaces a single invented 0.50 N m applied to all six joints.** The
# comment that justified it claimed "six 48 mm 2 A NEMA17s ... typically 0.5-0.6
# N m holding"; the BOM calls for 20/40/60 mm bodies at 1.0/2.0/2.1 A and three
# different torques. Using one figure for six joints did not merely get the scale
# wrong, it got the effort table's *shape* wrong -- which is the opposite of what
# this project recorded about it.
# Transcribed from the three StepperOnline datasheets, which is the correction that
# matters: the BOM's catalogue line calls the small motor "16Ncm" and its datasheet
# says **0.13 N m**. The catalogue was wrong, and this is why a datasheet beats a
# parts list. The other two match the BOM at 0.45 and 0.65.
#
# ``mass_kg`` for 17HS16-2004S1 is the only field NOT from a datasheet -- its WEIGHT
# row is blank -- so it stays the reseller figure and is flagged here rather than
# silently blended in with the rest.
MOTORS: dict[str, StepperMotor] = {
    "17HS08-1004S": StepperMotor("17HS08-1004S", 0.13, 1.00, 3.50, 4.50, 15.0, 20.0, 0.150),
    "17HS16-2004S1": StepperMotor("17HS16-2004S1", 0.45, 2.00, 1.30, 2.60, 54.0, 40.0, 0.350),
    "17HS24-2104S": StepperMotor("17HS24-2104S", 0.65, 2.10, 1.60, 3.00, 82.0, 60.0, 0.500),
}

# **ASSUMED, and the single most important number in this file.**
#
# The datasheets publish HOLDING torque and nothing else -- there is no torque-speed
# curve on any of the three, so the figure this project actually wants cannot be
# read off them. Holding torque is what the motor resists at standstill at rated
# current, i.e. the point at which it is about to lose synchronism. A positioning
# drive cannot be operated there: any load that reaches it skips steps and loses
# position, which on an open-loop stepper arm means the pose is simply wrong from
# then on.
#
# Conventional practice is to size a stepper axis at about half its holding torque.
# **This ships at 1.0 -- the raw stall figure -- by the repo owner's explicit
# decision, and the consequence is recorded here rather than argued with.**
#
# At 1.0 the effort table is the published holding torque through the published
# reduction and efficiency, and nothing else: joint2 gets 12.22 N m instead of 6.11,
# joint6 1.22 instead of 0.61. Every number in it is then traceable to a datasheet,
# which is the case for the choice.
#
# The case against, kept because it has already been measured: holding torque is
# what the motor resists at standstill at rated current, i.e. the point at which it
# is about to lose synchronism, and a positioning drive cannot be operated there --
# a load that reaches it skips steps, which on an open-loop stepper arm means the
# pose is simply wrong from then on. At 1.0 the model computed a payload of **8.5 kg
# near the base against a vendor claim of 1 kg**, which is what this fraction was
# introduced to fix. So the effort table is now an upper bound rather than a working
# limit, and `parol6_payload.py`'s figures should be read as ceilings.
#
# Set `usable_torque_fraction=0.5` (or `--usable-torque-fraction 0.5`) to get the
# conventional sizing back; nothing else has to change.
ASSUMED_USABLE_TORQUE_FRACTION = 1.0

# **ASSUMED, and the only unpublished input in the effort derivation.** The BOM
# gives quantities but never says which motor goes on which joint; the docs do not
# either, and the 101-page assembly manual contains no motor text at all -- its
# parts are called out visually.
#
# What pins it is the quantities against the published mechanism. The BOM's
# gearbox rows are 2x EG17-G20 (20:1) and 1x EG17-G10 (10:1), and the docs put the
# two 20:1 boxes on J2/J3 and the 10:1 on J6. So:
#
#   * the two 0.65 N m motors go on J2/J3, the only two 20:1 planetaries and the
#     two axes carrying the whole arm's moment;
#   * the single 0.16 N m motor goes on J6 -- the lightest axis, and the one whose
#     10:1 reduction most makes up for a small motor;
#   * the three 0.45 N m fill J1/J4/J5, which are belt-driven at 6.4 and 4:1.
#
# Correcting this is one edit here and everything downstream re-derives.
ASSUMED_MOTOR_ASSIGNMENT: dict[str, str] = {
    "joint1": "17HS16-2004S1",
    "joint2": "17HS24-2104S",
    "joint3": "17HS24-2104S",
    "joint4": "17HS16-2004S1",
    "joint5": "17HS16-2004S1",
    "joint6": "17HS08-1004S",
}

# The *split* is PUBLISHED -- the vendor's specification page names the mechanism
# on every joint, and the BOM's gearbox quantities corroborate it. The *values*
# are ASSUMED: a toothed belt is taken at 0.95 and a planetary stage at 0.80, and
# J3 runs a planetary through a belt so it carries both in series. Replacing one
# flat 0.80 with this changes the table's shape using published structure.
BELT_EFFICIENCY = 0.95
# PUBLISHED: the EG17 series datasheet gives 94% efficiency (and a 12 N m maximum
# permissible output torque -- joint2's usable 6.1 N m is well under it, though its
# STALL figure of 12.2 N m is not, so the gearbox and the motor run out at the same
# place and neither has headroom over the other). This replaces
# an assumed 0.80 -- the only reason 0.80 was ever here is that the vendor page was
# unreachable at the time.
PLANETARY_EFFICIENCY = 0.94
DRIVETRAIN_EFFICIENCY: dict[str, float] = {
    "joint1": BELT_EFFICIENCY,
    "joint2": PLANETARY_EFFICIENCY,
    "joint3": PLANETARY_EFFICIENCY * BELT_EFFICIENCY,
    "joint4": BELT_EFFICIENCY,
    "joint5": BELT_EFFICIENCY,
    "joint6": PLANETARY_EFFICIENCY,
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
    # ASSUMED, and now the only free scalar in the effort derivation. The motor
    # torques themselves are published, so this is a knob for probing what the
    # whole published table would have to be scaled by to explain an observation
    # -- which is exactly what parol6_payload.py reports. It must never be tuned
    # to make the model agree with the vendor's payload claim; that would convert
    # this branch's one independent check into a tautology.
    motor_torque_scale: float = 1.0
    # Holding torque -> usable continuous torque. See ASSUMED_USABLE_TORQUE_FRACTION.
    # Ships at 1.0, the stall ceiling, by explicit decision: every effort is then
    # traceable to a datasheet, at the cost of the payload figures being upper bounds
    # rather than working limits. 0.5 is the conventional stepper sizing.
    usable_torque_fraction: float = ASSUMED_USABLE_TORQUE_FRACTION
    max_velocity: float = UPSTREAM_MAX_VELOCITY
    # The SSG-48 is fitted by default. `target_total_mass_kg` remains the **arm's**
    # 5.5 kg: the mass rescale runs before the graft, so the gripper's own published
    # 400 g is added on top rather than being scaled by a factor derived for the arm.
    # `total_mass_kg` is what PhysX should then report.
    tool: str = TOOL_SSG48
    gripper: Ssg48Config = field(default_factory=Ssg48Config)
    # The rail. `rail_travel` is NOT a second copy of the scene's number -- it is
    # the same constant, imported, because this is the copy the solver obeys.
    rail: bool = True
    rail_travel: float = DEFAULT_RAIL_TRAVEL
    # ASSUMED, both of them. There is no rail in the vendor's product and no
    # datasheet to derive from, so these are a plausible small linear actuator
    # rather than a measurement, and are named here so nothing quotes them as one.
    # parol6_sim_check reads back what PhysX actually does with them.
    rail_effort: float = 200.0
    rail_max_velocity: float = 0.5
    # The carriage's own mass. Dynamically irrelevant -- fix_base pins this link --
    # but a massless link risks being merged away or rejected by the importer, and
    # unlike every other link here it has no mesh to compute mass properties from.
    # Reported separately by parol6_sim_check so it cannot be mistaken for arm mass.
    carriage_mass: float = 0.5
    carriage_inertia: float = 0.01
    # **Sized against two things at once, and it was wrong on both.**
    #
    # base_link's casting is not centred on the mount: measured off the composed
    # asset it spans local x -0.1775 .. +0.0500, so the plate has to be offset
    # BACKWARDS to sit under it -- centre local -0.064. It was authored at *+*0.064,
    # and base_link is yawed 180 degrees to face the counter, so local +X is world
    # -X: that pushed the plate 149.5 mm INTO the counter, which is what it looked
    # like on screen.
    #
    # And the length has to clear the counter's front face at +0.3405. With the
    # centre corrected to world 0.4485, a 0.24 m plate still reached 21.5 mm inside
    # it. 0.205 spans world 0.346..0.551, clearing the counter by 5.5 mm -- the same
    # clearance Parol6RailConfig gives the beam -- while still covering the casting
    # back to 0.5525. The 21 mm of casting it no longer reaches is the part that
    # overhangs the counter anyway, which is what a real carriage plate would do.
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

        Deliberately a *different* property from ``total_mass_kg``. The carriage is
        scene hardware bolted under the robot, not part of the arm's published
        5.5 kg, and folding it in would quietly turn a figure that can be checked
        against the vendor into one that cannot.
        """
        carriage = float(self.carriage_mass) if self.rail else 0.0
        return self.total_mass_kg + carriage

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
        """Every driven DOF, in URDF order. Resolve by name, never by index.

        **Rail first.** It is upstream of ``joint1`` in the chain, so keeping the
        DOF order the same as the chain order keeps a Jacobian's columns aligned
        with the joint vector the solver returns -- the B601 records the same
        ordering for the same reason.
        """
        rail = (RAIL_JOINT_NAME,) if self.rail else ()
        jaws = JAW_JOINT_NAMES if self.has_tool else ()
        return (*rail, *ARM_JOINT_NAMES, *jaws)

    @property
    def chain_joint_names(self) -> tuple[str, ...]:
        """The DOFs between the fixed root and the tool -- what the IK solves.

        Every driven joint except the jaws, which move the fingers rather than the
        tool frame. With the rail this is 7 against a 6-DOF task, so the arm is
        **redundant** and has a null space; without it the chain is square.
        """
        rail = (RAIL_JOINT_NAME,) if self.rail else ()
        return (*rail, *ARM_JOINT_NAMES)

    def limit_rad(self, joint_name: str) -> tuple[float, float]:
        return self.joint_limits_rad[joint_name]

    def motor(self, joint_name: str) -> StepperMotor:
        """The BOM motor driving this joint."""
        return MOTORS[self.motor_assignment[joint_name]]

    def effort_nm(self, joint_name: str) -> float:
        """Joint torque from THIS joint's published motor through its own drivetrain.

        Upstream authors a flat ``effort="300"`` on all six joints. This project's
        first repair replaced that with the published reduction ratios times a
        single invented motor torque, which fixed the ratios between the joints but
        still assumed one motor. The BOM calls for three different motors, so the
        torque is now per joint on both counts -- motor and drivetrain -- and the
        only thing left of the old assumption is ``motor_torque_scale``.
        """
        return self.stall_torque_nm(joint_name) * self.usable_torque_fraction

    def stall_torque_nm(self, joint_name: str) -> float:
        """The joint torque at the motor's HOLDING torque -- an upper bound, not an effort.

        Reported separately because it is the only part of the chain that is fully
        published, and because the difference between it and ``effort_nm`` is exactly
        the assumption a reader should be suspicious of.
        """
        return (
            self.motor(joint_name).holding_torque_nm
            * self.reduction_ratios[joint_name]
            * self.drivetrain_efficiency[joint_name]
            * self.motor_torque_scale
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


def _rail_link_element(config: Parol6UrdfConfig) -> ElementTree.Element:
    """The new URDF root: the fixed anchor the carriage slides along.

    **Inertial only, no visual, and that differs from the B601 deliberately.**
    ``fix_base=True`` pins the URDF root, so this link does not move -- it sits at
    the rail's centre for the life of the scene. The B601 draws its carriage plate
    here and gets away with it because nothing looks closely; drawing one here
    would leave a plate stranded at mid-rail while the arm slid away from it. The
    plate goes on ``base_link`` instead, where it rides the carriage it represents.

    The mass is not physics, it is importer insurance: a link with no inertial is
    not a massless link, it is one whose mass the importer invents, and one with no
    mesh has nothing to derive from.
    """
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

    ``bench_robot.py``'s docstring records the three variants that were tried and
    measured on the B601 and do not work: a world-to-link joint is consumed as a
    fixed-base *marker* with its type ignored entirely, an intermediate anchor does
    produce a real DOF but ``omni.physx`` pins ``base_link`` as the root regardless
    of authoring order or which prim carries the API, and runtime USD writes never
    reach PhysX at all. The URDF importer has no such heuristic -- it builds the
    articulation straight from ``<parent>``/``<child>`` -- so whatever link is the
    URDF root becomes the base.

    **The axis is ``0 -1 0`` and that is this arm's own problem, not a copy of the
    B601's.** A URDF axis is expressed in the *joint* frame, which an identity
    origin makes the parent frame -- here ``rail_base``, which is the prim frame.
    The B601's prim is unrotated, so its ``0 1 0`` is plainly world +Y. This one is
    yawed 180 degrees to face the counter it stands in front of, which maps local
    +Y onto world -Y. So ``0 -1 0`` is what makes a positive rail command travel
    along world +Y and lets the carriage position be read as a world coordinate.

    Do not reason this one out and ship it; ``parol6_sim_check --scene`` drives the
    joint and reads the direction back off PhysX. The SSG-48's jaws are the standing
    warning -- upstream gave both a single shared axis property, converting them
    naively drove both the same way, and the gripper slid sideways instead of
    closing while reporting entirely healthy joint positions throughout.
    """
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

    ``base_link``'s URDF origin is the underside of the base casting -- the mounting
    plane -- so the plate hangs just below it, exactly where ``Parol6RailConfig``
    puts the static one it replaces. Visual only and never a collider: a collider
    here would sit inside the beam it rides on and fight it every frame.
    """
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
    # The material has to be DEFINED at robot level, not just referenced inline in
    # the visual. _check_materials_are_defined caught this one on the first run and
    # that is the whole reason it exists: the Arctos build dropped upstream's
    # materials.xacro, left ten dangling references, and the importer turned every
    # one into diffuseColor (0,0,0) with opacity 0 -- a black, fully transparent arm
    # you look straight through, with no error at any stage.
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


# The install tree's L6.STL is not a flange. It is 5762 triangles spanning
# z -0.0761..-0.0360 -- 82 x 58 x 40 mm hanging 76 mm straight down the approach
# axis, exactly where a tool goes -- against the source tree's 976-triangle,
# 32 x 32 x 13 mm bare flange with four bolt holes and a central bore. The install
# tree also ships **no gripper meshes at all**, while the source tree ships
# nineteen (ssg48, msg_ai, pneumatic, vacuum). So the install L6 is the flange with
# a tool fused into it, and building on it puts two tools on the wrist.
#
# It was found by an operator looking at the stage tree and saying "that L6 under
# L6 is actually a gripper". Every automated check passed with it: seating_offset()
# measured the casting and pushed the SSG-48 clear of it, so nothing overlapped,
# nothing errored, and the only symptom was a second tool-shaped body in the render
# and a TCP 76 mm further out than upstream publishes.
#
# Only this one file is taken from the other tree. The arm URDF is the install
# tree's, so the install meshes are the right ones for L1..L5 and base_link -- and
# they are not interchangeable: source L2 is the same part rotated 90 degrees
# (extents [0.240, 0.077, 0.193] against [0.077, 0.240, 0.193]), so a wholesale
# switch would twist the forearm.
_BARE_FLANGE_MESHES = ("L6.STL", "L6_simplified.stl")


def _rewrite_mesh_uris(robot: ElementTree.Element) -> int:
    """Point ``package://`` mesh URIs at the upstream checkout, absolutely.

    The derived URDF lives in its own directory, so a relative path would resolve
    against the wrong root. This file is a gitignored build artifact, so absolute
    paths cost nothing -- the same trade ``bench_robot`` and ``arctos_robot`` make.

    Two directories answer ``package://parol6/meshes/`` here with different content
    under the same names. Which is right depends on the file -- see
    ``_BARE_FLANGE_MESHES``.
    """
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
    # Last, and after the mass rescale on purpose: the carriage is scene hardware,
    # not part of the arm's 5.5 kg, and scaling it would corrupt the factor that
    # figure is derived from.
    if config.rail:
        _insert_rail(robot, config)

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

    Split out because it runs on both the fresh import and the cached one. See
    ``parol6_gripper.author_sdf_collision()`` for why a convex hull is the wrong
    approximation for a jaw, and why the edit has to go into the instance payload
    rather than onto the composed stage.
    """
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

    ``fix_base=True`` pins the URDF *root*. With the rail that root is ``rail_base``
    rather than ``base_link``, so the anchor is the rail and the whole robot rides
    the prismatic DOF beneath it; with ``rail=False`` it is ``base_link`` again and
    the arm bolts flat to the surface it works on, as the Arctos does and as the
    B601 cannot.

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
        # Re-applied on the cached asset too. It is idempotent and costs a layer
        # open, and without it a cache written before the gripper went onto SDF
        # would keep serving convex-hull jaws with nothing saying so.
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
