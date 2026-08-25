"""The compliant wipe pad: geometry, the spring, and the contact-state readout.

The pad is a **tool**, not a grasped object, and it mounts on the **side** of the
wrist rather than off the end. Both are forced, and both cost real measurement to
establish -- see CLAUDE.md, "The wipe pad must hang off the side of the wrist".
In short:

* Tool-local **-X** (the reach axis) can only be tipped to 0.679 of vertical at
  wiping height, roughly 47 degrees off. A pad hanging there digs an edge in; it
  cannot lie flat. Tool-local **-Z** reaches a full 1.000, so the pad's contact
  face normal is -Z and the required tool pose is a plain yaw about world Z.
* The arm is a stiff position drive against a rigid anchored counter. Without
  series compliance the normal force is whatever residual command error survives
  contact -- the same pathology already recorded for the gripper at 500 N/m, which
  gave either nothing or a spike. A prismatic joint with a soft drive puts a real
  spring in the load path.

The spring earns its place three times over: ``F = k*q`` off a single measured
joint value is the press indicator the VR operator needs (there is no haptics), it
is the coverage predicate's press gate, and it is the per-episode QA filter. One
number, three jobs.

**The drive target on ``sponge_joint`` is pinned at 0 forever.** It is a passive
spring, never an actuator. Commanding compression would make the joint track the
command instead of the contact, and ``F = k*q`` would stop measuring anything.

Pure Python: ``pxr`` imports are function-local, so the dataclasses and all the
geometry here import and unit-test with no Isaac Sim, exactly as
``kitchen_props.py`` and ``overhang_rail.py`` do.
"""

from __future__ import annotations

import enum
import math
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass

GRAVITY = 9.81

SPONGE_LINK_NAME = "sponge_link"
SPONGE_JOINT_NAME = "sponge_joint"
TOOL_LINK_NAME = "gripper_link"

# Measured off the collision meshes at robots/rebot_b601/upstream/.../meshes:
# gripper_link's own housing spans tool-local z in [-0.0385, +0.0385] and the two
# finger links span [-0.0196, +0.0196]. Anything mounted along -Z must clear
# 0.0385 m; SpongeConfig.mount_standoff is checked against this.
GRIPPER_HOUSING_HALF_HEIGHT_M = 0.0385
MIN_MOUNT_CLEARANCE_M = 0.010


class ContactState(enum.Enum):
    """What the pad is doing, from the one measured joint value.

    Ordered by increasing load. ``AIRBORNE`` and ``BOTTOMED`` are both failures of
    a wipe, for opposite reasons, and the per-episode QA filter counts ticks in
    each: a demo that spent its time airborne wiped nothing, and one that spent it
    bottomed had no compliance left and was dragging the arm's own stiffness
    across the counter.
    """

    AIRBORNE = "airborne"
    LIGHT = "light"
    WIPING = "wiping"
    HARD = "hard"
    BOTTOMED = "bottomed"


@dataclass(frozen=True)
class SpongeConfig:
    """The pad, in the tool's own axes.

    ``length`` lies along tool-local X and ``width`` along local Y, so the contact
    face is the local XY plane and its outward normal is local -Z. At a wipe yaw of
    0 those map to world X and Y respectively.
    """

    # Body. thickness -> local Z (the press axis), length -> local X, width -> local Y.
    length: float = 0.130
    width: float = 0.070
    thickness: float = 0.040
    chamfer: float = 0.006

    # gripper_link origin -> the pad's mounting (upper) face, along local -Z.
    mount_standoff: float = 0.075
    travel: float = 0.025
    stiffness: float = 600.0
    damping: float = 15.0
    max_force: float = 40.0
    mass: float = 0.060

    # Contact-state thresholds, in metres of compression. ``q_target`` is the
    # nominal press and must sit *inside* the WIPING band, not on its edge:
    # putting the boundary at the target makes the operator's indicator flicker
    # between LIGHT and WIPING at exactly the press they are aiming for, which is
    # the one press it most needs to read steadily.
    q_contact_min: float = 0.002
    q_wipe_min: float = 0.006
    q_target: float = 0.010
    q_warn: float = 0.020

    static_friction: float = 0.90
    dynamic_friction: float = 0.80
    restitution: float = 0.0
    contact_offset: float = 0.004
    rest_offset: float = 0.0
    color: tuple[float, float, float] = (0.93, 0.79, 0.28)
    roughness: float = 0.85

    def __post_init__(self) -> None:
        for name in ("length", "width", "thickness", "travel", "stiffness", "damping", "mass", "max_force"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if self.chamfer <= 0.0:
            raise ValueError(f"chamfer must be positive, got {self.chamfer}")
        if self.chamfer >= 0.5 * min(self.length, self.width, self.thickness):
            raise ValueError(
                f"chamfer {self.chamfer} must stay under half the smallest dimension "
                f"{0.5 * min(self.length, self.width, self.thickness)}"
            )
        if not 0.0 < self.q_contact_min < self.q_wipe_min < self.q_warn < self.travel:
            raise ValueError(
                "contact thresholds must satisfy 0 < q_contact_min < q_wipe_min < q_warn < travel, got "
                f"{self.q_contact_min}, {self.q_wipe_min}, {self.q_warn}, {self.travel}"
            )
        if not self.q_wipe_min < self.q_target < self.q_warn:
            raise ValueError(
                f"q_target {self.q_target} must sit strictly inside the WIPING band "
                f"({self.q_wipe_min}, {self.q_warn}) so the indicator does not flicker at the nominal press"
            )
        # The pad must clear the gripper housing it is bolted beside, or PhysX
        # spends every frame resolving the tool against its own wrist.
        clearance = self.mount_standoff - GRIPPER_HOUSING_HALF_HEIGHT_M
        if clearance < MIN_MOUNT_CLEARANCE_M:
            raise ValueError(
                f"mount_standoff {self.mount_standoff} clears the gripper housing by only "
                f"{clearance:.4f} m; needs at least {MIN_MOUNT_CLEARANCE_M} m"
            )
        if self.damping < 2.0 * math.sqrt(self.stiffness * self.mass):
            raise ValueError(
                f"damping {self.damping} is under critical "
                f"{2.0 * math.sqrt(self.stiffness * self.mass):.3f}; an underdamped pad chatters on contact"
            )

    @property
    def half_length(self) -> float:
        return 0.5 * self.length

    @property
    def half_width(self) -> float:
        return 0.5 * self.width

    @property
    def stack_height(self) -> float:
        """gripper_link origin -> contact face, at zero compression."""
        return self.mount_standoff + self.thickness

    @property
    def joint_origin_z(self) -> float:
        """Where the pad's *centre* sits below gripper_link, i.e. the joint origin."""
        return -(self.mount_standoff + 0.5 * self.thickness)

    @property
    def collider_half_extents(self) -> tuple[float, float, float]:
        """Analytic box collider, inset by the chamfer the visual mesh bevels off.

        Deliberately **not** an SDF mesh. A chamfered box is convex, so an SDF buys
        nothing and costs a voxelisation, and PhysX's analytic box gives the stable
        four-point face manifold a flat sliding contact needs. ``apply_mesh_collision``
        in kitchen_props exists for genuinely concave props -- the thali's bowl, the
        mug's handle -- which is a different problem. Do not "fix" this to sdf.
        """
        return (
            self.half_length - self.chamfer,
            self.half_width - self.chamfer,
            0.5 * self.thickness - 0.5 * self.chamfer,
        )


def commanded_tool_height(counter_z: float, config: SpongeConfig, preload: float | None = None) -> float:
    """World Z to command ``gripper_link`` to for a given pad compression."""
    return counter_z + config.stack_height - (config.q_target if preload is None else preload)


def press_force_from_compression(compression: float, config: SpongeConfig) -> float:
    """Normal force at the contact face, in newtons.

    Spring plus the pad's own weight. Below zero compression the pad is off the
    surface and there is no contact force at all -- not a negative one.
    """
    if compression <= 0.0:
        return 0.0
    return config.stiffness * compression + config.mass * GRAVITY


def classify_contact(compression: float, config: SpongeConfig) -> ContactState:
    """Bucket a measured ``sponge_joint`` value into something an operator can read."""
    if compression < config.q_contact_min:
        return ContactState.AIRBORNE
    if compression < config.q_wipe_min:
        return ContactState.LIGHT
    if compression < config.q_warn:
        return ContactState.WIPING
    if compression < config.travel:
        return ContactState.HARD
    return ContactState.BOTTOMED


def contact_frame(
    sponge_position: tuple[float, float, float],
    sponge_rotation,
    config: SpongeConfig,
):
    """Contact-face centre and axes, from the **measured** ``sponge_link`` pose.

    ``sponge_rotation`` is a 3x3 world rotation matrix, row-major, indexable as
    ``R[row][col]``; the pad's centre is ``sponge_position``.

    Returns ``(centre, u, v, n)``: the face centre in world, the world directions
    of the pad's length and width axes, and the outward face normal, which points
    *down* while wiping.

    This is the single bridge between the simulator and the pure-Python coverage
    predicate, and it must be fed the measured pose rather than the commanded
    target. A predicate driven by the command would score a wipe the robot did not
    actually perform, which is the difference between a metric and a decoration.
    """

    def column(index: int) -> tuple[float, float, float]:
        return (
            float(sponge_rotation[0][index]),
            float(sponge_rotation[1][index]),
            float(sponge_rotation[2][index]),
        )

    u = column(0)
    v = column(1)
    up = column(2)
    n = (-up[0], -up[1], -up[2])
    half = 0.5 * config.thickness
    centre = (
        sponge_position[0] + n[0] * half,
        sponge_position[1] + n[1] * half,
        sponge_position[2] + n[2] * half,
    )
    return centre, u, v, n


def sponge_visual_mesh(config: SpongeConfig) -> tuple[list[tuple[float, float, float]], list[int], list[int]]:
    """A chamfered box centred on the pad's origin, watertight and outward-wound.

    The bevel is on the contact face only: the four edges that would otherwise be
    a sharp 90-degree lip catching on the counter. Returns
    ``(points, face_vertex_counts, face_vertex_indices)`` in the layout USD wants,
    matching ``kitchen_props.revolve_profile``'s convention.
    """
    hl, hw = config.half_length, config.half_width
    ht = 0.5 * config.thickness
    c = config.chamfer
    top_z, mid_z, bot_z = ht, -ht + c, -ht
    il, iw = hl - c, hw - c

    points: list[tuple[float, float, float]] = [
        (-hl, -hw, top_z), (hl, -hw, top_z), (hl, hw, top_z), (-hl, hw, top_z),
        (-hl, -hw, mid_z), (hl, -hw, mid_z), (hl, hw, mid_z), (-hl, hw, mid_z),
        (-il, -iw, bot_z), (il, -iw, bot_z), (il, iw, bot_z), (-il, iw, bot_z),
    ]
    counts: list[int] = []
    indices: list[int] = []

    def face(*vertex_ids: int) -> None:
        counts.append(len(vertex_ids))
        indices.extend(vertex_ids)

    face(0, 1, 2, 3)                       # mounting face, normal +Z
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        face(a, a + 4, b + 4, b)           # sides, normal outward
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        face(a + 4, a + 8, b + 8, b + 4)   # chamfer band
    face(11, 10, 9, 8)                     # contact face, normal -Z
    return points, counts, indices


def sponge_link_element(config: SpongeConfig) -> ElementTree.Element:
    """``<link name="sponge_link">`` with explicit inertia.

    A solid-box inertia about the pad's centre. Authored rather than left to the
    importer because the collision geometry is a box primitive, not a mesh it can
    integrate, and because the mass is pinned for the same reason
    ``ThaliConfig.mass`` is: a density would make it whatever the geometry implies.
    """
    link = ElementTree.Element("link", {"name": SPONGE_LINK_NAME})
    inertial = ElementTree.SubElement(link, "inertial")
    ElementTree.SubElement(inertial, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
    ElementTree.SubElement(inertial, "mass", {"value": str(config.mass)})
    factor = config.mass / 12.0
    ixx = factor * (config.width**2 + config.thickness**2)
    iyy = factor * (config.length**2 + config.thickness**2)
    izz = factor * (config.length**2 + config.width**2)
    ElementTree.SubElement(
        inertial,
        "inertia",
        {"ixx": repr(ixx), "ixy": "0", "ixz": "0", "iyy": repr(iyy), "iyz": "0", "izz": repr(izz)},
    )
    for tag in ("visual", "collision"):
        element = ElementTree.SubElement(link, tag)
        ElementTree.SubElement(element, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
        geometry = ElementTree.SubElement(element, "geometry")
        if tag == "visual":
            size = f"{config.length} {config.width} {config.thickness}"
        else:
            half = config.collider_half_extents
            size = f"{2 * half[0]} {2 * half[1]} {2 * half[2]}"
        ElementTree.SubElement(geometry, "box", {"size": size})
    material = ElementTree.SubElement(link.find("visual"), "material", {"name": "wipe_sponge"})
    ElementTree.SubElement(material, "color", {"rgba": f"{config.color[0]} {config.color[1]} {config.color[2]} 1"})
    return link


def sponge_joint_element(config: SpongeConfig) -> ElementTree.Element:
    """The compliant slide: ``gripper_link -> (prismatic +Z) -> sponge_link``.

    ``+q`` is compression, i.e. the pad retracting toward the wrist along local
    +Z. With the drive target pinned at 0 the drive force is ``-k*q``, pushing the
    pad back out along -Z and into the counter. That is the spring.

    Baked into the URDF rather than grafted onto the composed stage, for the same
    reason the rail is: ``gantry_robot``'s docstring records that a joint added
    from outside is either consumed as a fixed-base marker or yields a DOF PhysX
    pins anyway -- and it fails *silently*, which is the expensive kind.
    """
    joint = ElementTree.Element("joint", {"name": SPONGE_JOINT_NAME, "type": "prismatic"})
    ElementTree.SubElement(joint, "origin", {"xyz": f"0 0 {config.joint_origin_z}", "rpy": "0 0 0"})
    ElementTree.SubElement(joint, "parent", {"link": TOOL_LINK_NAME})
    ElementTree.SubElement(joint, "child", {"link": SPONGE_LINK_NAME})
    ElementTree.SubElement(joint, "axis", {"xyz": "0 0 1"})
    ElementTree.SubElement(
        joint,
        "limit",
        {
            "lower": "0.0",
            "upper": str(config.travel),
            "effort": str(config.max_force),
            "velocity": "0.5",
        },
    )
    return joint
