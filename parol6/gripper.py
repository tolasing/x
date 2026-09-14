"""The SSG-48 gripper on the PAROL6 flange, repaired into an actuable description.

Upstream ships this gripper and it is **not** what this repo previously recorded.
``CLAUDE.md`` and ``robots/parol6/SOURCE.md`` both described it as "published
separately under Apache-2.0" with links ``gripper`` + prismatic ``jaw1``/``jaw2``.
Measured against the pinned revision, all three of those are wrong:

===========================  =================================================
recorded                     actually shipped
===========================  =================================================
Apache-2.0, separate repo    **MIT**, the same pinned ``PAROL6-ROS2-MOVEIT``
                             checkout ``parol6_asset`` already fetches
``gripper``/``jaw1``/        ``tool_body`` / ``tool_left_jaw`` /
``jaw2``/``tcp``             ``tool_right_jaw`` / ``tool_tcp``
prismatic jaws at +-0.024    **every joint is** ``type="fixed"``
===========================  =================================================

So this is a repair module in the shape of ``parol6_robot``, not the graft that
file's docstring anticipated. Upstream is explicit about why, and the reason does
not apply here: its header says the jaws are "visualization-only" and fixed because
"a movable joint here would need a live position from ``/joint_states``" that its
ros2_control layer never publishes -- the SSG-48 is driven over a serial gripper bus
through ``rbt.tool_action()``, outside ros2_control entirely. In Isaac Sim there is
no such split: a PhysX drive *is* the actuator, so the jaws have to be real DOFs or
they cannot close at all.

## The four repairs

1. **The two jaw joints become ``prismatic``**, which is what makes them actuable.
   Their axis and travel come from ``jaw_axis_*`` and ``jaw_travel``, xacro
   properties upstream **declares and then never references** -- dead data in a file
   whose joints are fixed, and exactly the numbers needed here.
2. **The jaw axes get opposite signs**, and this one had to be measured. Upstream
   gives both jaws an identity origin and one shared axis property, so converting
   them naively drives both the same way: the gripper would slide sideways instead
   of closing, with no error anywhere. See ``JAW_SIGNS`` for the mesh measurement
   that settles which is which.
3. **Inertials are authored**, because upstream has none at all -- no ``<mass>``,
   no ``<inertia>``, on any of the four links. The vendor's published 400 g is
   distributed across the three solid links by their own **mesh volume**, and the
   inertia tensors are integrated over the meshes rather than approximated. A link
   with no inertial is not a massless link, it is a link whose mass the importer
   invents.
4. **Mesh URIs are resolved here**, against the tool mesh root rather than the
   arm's. Both roots answer to the identical ``package://parol6/meshes/`` prefix and
   each holds only half the files, so this cannot be left to
   ``parol6_robot._rewrite_mesh_uris``: pointing the gripper at the arm's root
   fails by silently missing meshes. See ``parol6_asset.TOOL_MESH_ROOT_TRAP``.

Note what is *not* repaired: the link names. Upstream's ``tool_*`` names collide
with nothing, so unlike the arm's ``L1..L6`` -- which named both a link and a joint
and broke this repo's resolve-by-name rule -- they are kept as published.

## The measured geometry, and why the fingertip gap is the load-bearing number

All four links attach to ``L6`` with an identity origin, so every mesh coordinate is
already in the flange frame and can be read directly:

=========================  ====================================================
quantity                   measured
=========================  ====================================================
body extent along -Z       0 .. -0.0671 m (hangs 67 mm off the flange)
jaw extent along -Z        -0.0543 .. -0.1052 m
``tool_tcp``               -0.105 m, i.e. the fingertip plane -- upstream's own
jaw centroids              left -0.0314 m, right +0.0311 m in Y
**fingertip gap**          **0.0474 m**
=========================  ====================================================

That gap is what pins the sign convention. It matches the vendor's published
**48 mm stroke**, so the meshes are authored **fully open** and each jaw travels
*inward* -- left along +Y, right along -Y -- from 0 to ``jaw_travel``. Get that
backwards and the jaws open through each other to a 96 mm gap while reporting
perfectly healthy joint positions.

``tool_tcp`` at -0.105 m is also the answer to a question this branch has carried as
an assumption: ``parol6_probe.flange_frame()`` reports ``offset = 0.0`` because there
was no tool to measure, and ``parol6_teleop_math.tcp_offset_vector()`` returns the
zero vector for the same reason. With the gripper fitted that offset is upstream's
0.105 m along the approach axis, measured rather than assumed.

## What is assumed here, and it is a short list

* **The jaw drive velocity.** The vendor publishes speed as a 0-255 command mapping
  to 40..80000 ticks/s with no metres-per-second anywhere, so ``jaw_velocity_m_s``
  is this project's number.
* **The mass distribution**, though not the total. 400 g is published; splitting it
  by mesh volume assumes uniform density, which understates the body -- it contains
  a BLDC motor and gearing while the jaws are printed solids. The *total* and the
  centre of mass are what the statics need, and both are close to right; the split
  is stated rather than hidden.
* **The grip force as a joint effort.** The vendor's 5-80 N is a force at the
  fingertip; using 80 N as the prismatic effort limit treats the jaw drive as ideal.

Not assumed, and worth saying because the Arctos branch's equivalent was: the
travel, the axis, the TCP offset and the total mass are all published or measured.
"""

from __future__ import annotations

import copy
import re
import struct
import sys
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from pathlib import Path

import numpy as np


from parol6.asset import (  # noqa: E402
    SOURCE_TOOL_MESH_DIR,
    SSG48_XACRO,
    ensure_parol6_asset,
)

XACRO_NS = "http://www.ros.org/wiki/xacro"
MACRO_NAME = "parol6_tool_ssg48"
MESH_URI_PREFIX = "package://parol6/meshes/"

# Upstream's own names, kept as published -- they collide with nothing.
TOOL_PARENT_LINK = "L6"
TOOL_BODY_LINK = "tool_body"
TOOL_LEFT_JAW_LINK = "tool_left_jaw"
TOOL_RIGHT_JAW_LINK = "tool_right_jaw"
TOOL_TCP_LINK = "tool_tcp"
LEFT_JAW_JOINT = "tool_left_jaw_joint"
RIGHT_JAW_JOINT = "tool_right_jaw_joint"

JAW_JOINT_NAMES = (LEFT_JAW_JOINT, RIGHT_JAW_JOINT)
# Every joint the graft contributes, driven or not. The two fixed ones carry the
# body and the TCP frame; only the jaws are DOFs.
TOOL_JOINT_NAMES = ("tool_body_joint", RIGHT_JAW_JOINT, LEFT_JAW_JOINT, "tool_tcp_joint")
# tool_tcp carries no geometry: it is a frame, and stays massless.
SOLID_TOOL_LINKS = (TOOL_BODY_LINK, TOOL_LEFT_JAW_LINK, TOOL_RIGHT_JAW_LINK)
TOOL_LINK_NAMES = (*SOLID_TOOL_LINKS, TOOL_TCP_LINK)

# **Measured, not chosen.** The jaw meshes are mirrored about the flange's YZ plane
# with centroids at -0.0314 m (left) and +0.0311 m (right), and the fingertip gap is
# 0.0474 m -- the vendor's 48 mm stroke -- so the authored pose is fully OPEN and
# closing moves each jaw toward the centreline. Upstream's single shared jaw_axis
# property cannot express that; these signs are the repair.
JAW_SIGNS = {LEFT_JAW_JOINT: +1.0, RIGHT_JAW_JOINT: -1.0}

# Published by Source Robotics (source-robotics.github.io/SSG48-gripper-docs).
VENDOR_MASS_KG = 0.400
VENDOR_STROKE_M = 0.048
VENDOR_GRIP_FORCE_MIN_N = 5.0
VENDOR_GRIP_FORCE_MAX_N = 80.0

# Measured off ssg48_finger_{left,right}_simplified.stl at the fingertip band.
MEASURED_TIP_GAP_M = 0.0474
# Where the jaw meshes start and stop along the flange's -Z, from the table in this
# module's docstring. The span between them is the band that can actually hold
# something: material inside the jaws but above their root is between the fingers
# and not between the PADS. Constants rather than prose because
# ``parol6_scene.GraspCubeConfig`` sizes a grasp target against them, and a number
# quoted only in a docstring is one the next mesh revision will not re-derive.
MEASURED_JAW_ROOT_Z_M = -0.0543
MEASURED_JAW_TIP_Z_M = -0.1052
MEASURED_JAW_PAD_SPAN_M = MEASURED_JAW_ROOT_Z_M - MEASURED_JAW_TIP_Z_M

# **How deep an object can actually go in, which is NOT the pad span above.**
#
# ``MEASURED_JAW_PAD_SPAN_M`` is the finger mesh's own Z-extent -- how much *finger*
# there is. It says nothing about how far a block can be inserted between the
# fingers, because the gripper BODY hangs into that space. Slicing
# ``ssg48_body_simplified.stl`` inside the slot (|y| <= 23.5 mm):
#
#     x band (mm)      body underside z (mm)    insertion available (mm)
#     +-0 .. 5         -67.05                   38.18   <- the central drive boss
#     +-5 .. 15         -8.00                   97.23
#     +-15 .. 35       -53.80                   51.43
#
# Anything crossing the tool's X centreline meets the boss, so 38.18 mm is the real
# limit for a block like the sponge. The 51.43 mm off-centreline figure is the
# coincidence that made the 50.9 mm pad span *look* like a grip depth.
#
# **Substituting one for the other made every legal sponge ungraspable**, because
# ``SpongeConfig.protrusion`` was ``height - pad_span``, so the insertion it demanded
# was 50.90 mm for ANY height -- 12.72 mm more than exists. Five autonomous grasps
# failed on a pose that could not be reached. Same class as the COM-vs-origin
# Jacobian substitution CLAUDE.md records: two real measurements of two different
# things, swapped.
MEASURED_USABLE_GRIP_DEPTH_M = -MEASURED_JAW_TIP_Z_M - 0.06705
# What to design against. Six millimetres under the boss, so a grasp that arrives a
# little low does not drive the object into it.
SAFE_GRIP_DEPTH_M = 0.0320
# Read out of the xacro and asserted against it, rather than transcribed blind.
UPSTREAM_JAW_TRAVEL_M = 0.024
UPSTREAM_TCP_OFFSET_M = 0.105

# The jaws are authored open, so 0 is open and +travel is closed for both, once
# JAW_SIGNS has put each on its own inward axis.
JAW_OPEN_M = 0.0
JAW_CLOSED_M = UPSTREAM_JAW_TRAVEL_M

VARIANTS = ("finger", "pinch")


@dataclass(frozen=True)
class Ssg48Config:
    """The gripper's parameters, published ones separated from assumed ones."""

    variant: str = "finger"
    # PUBLISHED.
    total_mass_kg: float = VENDOR_MASS_KG
    grip_force_n: float = VENDOR_GRIP_FORCE_MAX_N
    # Seat the gripper on the far face of the parent link's casting instead of at
    # the link origin. None = measure it off whichever mesh the arm actually uses
    # (the right answer, see REPAIR 5); a float forces a specific offset, and 0.0
    # reproduces upstream's identity attachment for an A/B.
    mount_offset_m: float | None = None
    # ASSUMED -- the vendor publishes jaw speed only as a 0-255 command code.
    jaw_velocity_m_s: float = 0.05

    def __post_init__(self) -> None:
        if self.variant not in VARIANTS:
            raise ValueError(f"SSG-48 variant must be one of {VARIANTS}, got {self.variant!r}")
        if not self.total_mass_kg > 0.0:
            raise ValueError(f"gripper total_mass_kg must be positive, got {self.total_mass_kg}")
        if not self.grip_force_n > 0.0:
            raise ValueError(f"gripper grip_force_n must be positive, got {self.grip_force_n}")
        if not self.jaw_velocity_m_s > 0.0:
            raise ValueError(
                f"gripper jaw_velocity_m_s must be positive, got {self.jaw_velocity_m_s}"
            )

    def mesh_name(self, link_name: str) -> str:
        if link_name == TOOL_BODY_LINK:
            return "ssg48_body_simplified"
        if link_name == TOOL_LEFT_JAW_LINK:
            return f"ssg48_{self.variant}_left_simplified"
        if link_name == TOOL_RIGHT_JAW_LINK:
            return f"ssg48_{self.variant}_right_simplified"
        raise ValueError(f"{link_name!r} carries no mesh")


# --------------------------------------------------------------------------------
# Mesh mass properties
# --------------------------------------------------------------------------------


@dataclass(frozen=True)
class MassProperties:
    """Unit-density mass properties of a closed triangle mesh, in its own frame."""

    volume_m3: float
    centroid: tuple[float, float, float]
    # Inertia tensor about the centroid, per unit density (kg/m^3 -> kg m^2).
    inertia: tuple[tuple[float, float, float], ...]


def _read_binary_stl(path: Path) -> np.ndarray:
    """Triangle vertices of a binary STL, shape ``(n, 3, 3)``.

    Both this repo's arms ship STL meshes and neither ships mass properties, so the
    reader is deliberately minimal: an 80-byte header, a triangle count, then 50
    bytes per facet. ASCII STL is rejected rather than silently mis-read, which is
    what parsing its header as a count would do.
    """
    raw = path.read_bytes()
    if raw[:5].lower().lstrip().startswith(b"solid") and b"facet normal" in raw[:512]:
        raise RuntimeError(f"{path} is ASCII STL; this reader handles binary STL only")
    if len(raw) < 84:
        raise RuntimeError(f"{path} is too short to be an STL")
    count = struct.unpack("<I", raw[80:84])[0]
    expected = 84 + 50 * count
    if len(raw) != expected:
        raise RuntimeError(
            f"{path} declares {count} triangles, which needs {expected} bytes, but the "
            f"file is {len(raw)}"
        )
    facets = np.frombuffer(
        raw,
        dtype=np.dtype([("normal", "<3f4"), ("vertices", "<3f4", (3,)), ("attr", "<u2")]),
        count=count,
        offset=84,
    )
    return np.asarray(facets["vertices"], dtype=np.float64)


def mass_properties(path: Path) -> MassProperties:
    """Volume, centroid and inertia of a closed mesh, by tetrahedron decomposition.

    Each triangle ``(a, b, c)`` forms a tetrahedron with the origin. With
    ``D = det[a b c]`` the signed volume is ``D / 6``, the first moment is
    ``D / 24 * (a + b + c)``, and the second-moment matrix integrates to

        integral x (x^T) dV = D / 120 * (a a^T + b b^T + c c^T + s s^T),  s = a + b + c

    which follows from ``integral u^2 = 1/60`` and ``integral u v = 1/120`` over the
    unit simplex. The inertia tensor is then ``trace(M) I - M`` shifted to the
    centroid. Derived rather than recalled, and
    ``tests/test_parol6_gripper.py`` checks it against an analytic cube -- the same
    guard ``crease_normals()`` carries for the same reason.
    """
    tris = _read_binary_stl(path)
    a, b, c = tris[:, 0, :], tris[:, 1, :], tris[:, 2, :]
    det = np.einsum("ij,ij->i", a, np.cross(b, c))
    volume = float(det.sum() / 6.0)
    if volume <= 0.0:
        raise RuntimeError(
            f"{path} encloses a non-positive volume ({volume:.6e} m^3); its facets are "
            "inward-facing or the mesh is not closed, and no mass can be derived"
        )
    first = np.einsum("i,ij->j", det, a + b + c) / 24.0
    centroid = first / volume
    second = np.zeros((3, 3), dtype=np.float64)
    s = a + b + c
    for vertex in (a, b, c, s):
        second += np.einsum("i,ij,ik->jk", det, vertex, vertex)
    second /= 120.0
    inertia_origin = np.trace(second) * np.eye(3) - second
    # Parallel axis, unit density: subtract the point mass at the centroid.
    shift = volume * (float(centroid @ centroid) * np.eye(3) - np.outer(centroid, centroid))
    inertia = inertia_origin - shift
    return MassProperties(
        volume_m3=volume,
        centroid=tuple(float(v) for v in centroid),
        inertia=tuple(tuple(float(v) for v in row) for row in inertia),
    )


def solid_mass_properties(config: Ssg48Config) -> dict[str, tuple[float, MassProperties]]:
    """Per-link ``(mass_kg, properties)``, the vendor total split by mesh volume.

    The vendor's 400 g is fact; the split is not. Uniform density understates the
    body, which holds a BLDC motor and gearing while the jaws are printed solids --
    stated here rather than buried, and the reason the *total* is what gets asserted
    against PhysX downstream. Deliberately not a density override, for the reason
    ``CLAUDE.md`` records against ``CableConfig.segment_mass``: a density silently
    re-derives the mass the moment the geometry changes.
    """
    props = {
        name: mass_properties(SOURCE_TOOL_MESH_DIR / f"{config.mesh_name(name)}.stl")
        for name in SOLID_TOOL_LINKS
    }
    total_volume = sum(prop.volume_m3 for prop in props.values())
    return {
        name: (config.total_mass_kg * prop.volume_m3 / total_volume, prop)
        for name, prop in props.items()
    }


# --------------------------------------------------------------------------------
# Expanding upstream's macro
# --------------------------------------------------------------------------------


def seating_offset(robot: ElementTree.Element, approach: np.ndarray) -> float:
    """How far the parent link's own casting extends along the approach axis.

    **Repair 5, and it exists because upstream's tool and arm descriptions are two
    different revisions.** ``parol6_with_tools.xacro`` attaches every tool link to
    ``L6`` with an *identity* origin, which is correct against the ``L6.STL`` sitting
    beside it in the source package -- a 976-triangle disc occupying z +0.011..+0.024,
    entirely on the far side of the origin from the tool. This repo builds its arm
    from the committed colcon **install** tree instead, whose ``L6.STL`` is a
    different part: 5762 triangles spanning z -0.0761..-0.0360, i.e. straight down
    the approach axis where the gripper goes.

    Grafted at identity, the two solids overlap by **31 mm** -- measured, not
    inferred: over z -0.036..-0.067 both meshes occupy the same x/y. It renders as an
    extra body poking out of the gripper, and it makes the collision geometry at the
    wrist meaningless (PhysX tolerates it only because self-collision is off).

    Measuring the parent's own mesh rather than hardcoding a number is what keeps
    this honest in both directions: on the install-tree arm it returns ~0.0761, and
    on a source-tree rebuild it returns 0.0, which is exactly upstream's identity
    attachment. So the same code is right for either revision.

    Consequence to be clear about: the TCP is then ``offset + 0.105`` from ``L6``,
    not upstream's published 0.105. That published figure is measured from *their*
    ``L6``, and this arm does not have that ``L6``.
    """
    approach = np.asarray(approach, dtype=np.float64)
    approach = approach / np.linalg.norm(approach)
    parent = robot.find(f"./link[@name='{TOOL_PARENT_LINK}']")
    if parent is None:
        raise RuntimeError(f"no <link name='{TOOL_PARENT_LINK}'> to seat the tool against")
    depth = 0.0
    for visual in parent.findall("visual"):
        mesh = visual.find(".//mesh")
        if mesh is None:
            continue
        origin = visual.find("origin")
        shift = np.zeros(3)
        if origin is not None:
            shift = np.array([float(v) for v in origin.get("xyz", "0 0 0").split()])
        vertices = _read_binary_stl(Path(mesh.get("filename"))).reshape(-1, 3) + shift
        depth = max(depth, float((vertices @ approach).max()))
    return max(0.0, depth)


def _macro_element(root: ElementTree.Element) -> ElementTree.Element:
    macro = root.find(f"./{{{XACRO_NS}}}macro[@name='{MACRO_NAME}']")
    if macro is None:
        raise RuntimeError(
            f"{SSG48_XACRO} has no <xacro:macro name='{MACRO_NAME}'>; upstream "
            "restructured the tool description and this module must follow it"
        )
    return macro


def _substitute(text: str, bindings: dict[str, str]) -> str:
    """Replace every ``${name}`` from ``bindings``, iterating to a fixed point.

    **This is a property substituter, not xacro.** It handles exactly the one
    feature upstream's tool macros use -- ``${name}`` against literal
    ``<xacro:property>`` values and the macro's own params -- and raises on anything
    left over, so a future upstream that reaches for ``${expr}`` arithmetic, a
    conditional or a nested macro fails loudly here instead of producing a URDF that
    is quietly missing geometry. The Arctos needed no xacro binary either, for the
    narrower reason that its includes could simply be dropped.
    """
    for _ in range(8):
        replaced = re.sub(r"\$\{(\w+)\}", lambda m: bindings.get(m.group(1), m.group(0)), text)
        if replaced == text:
            break
        text = replaced
    leftover = re.findall(r"\$\{[^}]*\}", text)
    if leftover:
        raise RuntimeError(
            f"unresolved xacro expressions {leftover} in {SSG48_XACRO}; this module "
            "substitutes literal properties only and upstream now needs real xacro"
        )
    return text


def _bindings(macro: ElementTree.Element, config: Ssg48Config) -> dict[str, str]:
    """Macro params plus every declared ``<xacro:property>``, resolved."""
    bindings = {"parent": TOOL_PARENT_LINK, "variant": config.variant}
    for prop in macro.findall(f"./{{{XACRO_NS}}}property"):
        name, value = prop.get("name"), prop.get("value")
        if not name or value is None:
            raise RuntimeError(f"malformed <xacro:property> in {SSG48_XACRO}: {prop.attrib}")
        bindings[name] = value
    for key in ("jaw_axis_x", "jaw_axis_y", "jaw_axis_z", "jaw_travel", "tcp_xyz"):
        if key not in bindings:
            raise RuntimeError(
                f"{SSG48_XACRO} no longer declares {key!r}; repair (1) reads the jaw "
                "axis and travel out of these properties, which upstream declares and "
                "never references"
            )
    for name, value in list(bindings.items()):
        bindings[name] = _substitute(value, bindings)
    return bindings


def _assert_published_numbers(bindings: dict[str, str]) -> None:
    """Fail loudly if upstream's travel or TCP offset moved under us.

    Both are transcribed into module constants that ``parol6_probe`` and
    ``parol6_teleop_math`` build on, so an upstream change has to be noisy -- the
    same guard ``UPSTREAM_JOINT_LIMITS_RAD`` carries for the arm's limits.
    """
    travel = float(bindings["jaw_travel"])
    if abs(travel - UPSTREAM_JAW_TRAVEL_M) > 1e-9:
        raise RuntimeError(
            f"upstream jaw_travel is now {travel}, not {UPSTREAM_JAW_TRAVEL_M}; "
            "JAW_CLOSED_M and every clearance measured from it need re-deriving"
        )
    tcp = [float(v) for v in bindings["tcp_xyz"].split()]
    if abs(tcp[2] + UPSTREAM_TCP_OFFSET_M) > 1e-9 or abs(tcp[0]) > 1e-9 or abs(tcp[1]) > 1e-9:
        raise RuntimeError(
            f"upstream tcp_xyz is now {tcp}, not (0, 0, {-UPSTREAM_TCP_OFFSET_M}); "
            "the TCP offset feeds flange_frame() and tcp_offset_vector()"
        )
    axis = [float(bindings[f"jaw_axis_{c}"]) for c in "xyz"]
    if axis != [0.0, 1.0, 0.0]:
        raise RuntimeError(
            f"upstream jaw_axis is now {axis}, not (0, 1, 0); JAW_SIGNS was measured "
            "against a Y-axis jaw pair and has to be re-measured"
        )
    if abs(2.0 * UPSTREAM_JAW_TRAVEL_M - VENDOR_STROKE_M) > 1e-9:
        raise RuntimeError(
            f"two jaws at {UPSTREAM_JAW_TRAVEL_M} m no longer make the vendor's "
            f"{VENDOR_STROKE_M} m stroke"
        )


def _author_inertial(link: ElementTree.Element, mass: float, props: MassProperties) -> None:
    inertial = ElementTree.SubElement(link, "inertial")
    ElementTree.SubElement(
        inertial,
        "origin",
        {"xyz": " ".join(repr(float(v)) for v in props.centroid), "rpy": "0 0 0"},
    )
    ElementTree.SubElement(inertial, "mass", {"value": repr(float(mass))})
    density = mass / props.volume_m3
    tensor = np.asarray(props.inertia, dtype=np.float64) * density
    ElementTree.SubElement(
        inertial,
        "inertia",
        {
            "ixx": repr(float(tensor[0][0])),
            "ixy": repr(float(tensor[0][1])),
            "ixz": repr(float(tensor[0][2])),
            "iyy": repr(float(tensor[1][1])),
            "iyz": repr(float(tensor[1][2])),
            "izz": repr(float(tensor[2][2])),
        },
    )


def _apply_mount_offset(
    elements: tuple[ElementTree.Element, ...], approach: np.ndarray, offset: float
) -> None:
    """Shift every tool joint's origin along the approach axis by ``offset``.

    All four, not just the body: upstream hangs the jaws and the TCP frame off the
    parent link directly rather than off ``tool_body``, so offsetting only the body
    would leave the jaws behind at the flange and silently break the grip geometry.
    """
    if offset <= 0.0:
        return
    approach = np.asarray(approach, dtype=np.float64)
    approach = approach / np.linalg.norm(approach)
    for element in elements:
        if element.tag != "joint":
            continue
        origin = element.find("origin")
        if origin is None:
            origin = ElementTree.SubElement(element, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
        existing = np.array([float(v) for v in origin.get("xyz", "0 0 0").split()])
        origin.set("xyz", " ".join(repr(float(v)) for v in existing + approach * offset))


def expand_ssg48(config: Ssg48Config | None = None) -> tuple[ElementTree.Element, ...]:
    """Upstream's macro, expanded and repaired, as ``<link>``/``<joint>`` elements.

    Ready to append to the arm's ``<robot>``. Every repair listed in the module
    docstring happens here, so a caller cannot get the unrepaired version by
    accident.
    """
    config = config or Ssg48Config()
    ensure_parol6_asset()
    root = ElementTree.parse(SSG48_XACRO).getroot()
    macro = _macro_element(root)
    bindings = _bindings(macro, config)
    _assert_published_numbers(bindings)

    masses = solid_mass_properties(config)
    elements: list[ElementTree.Element] = []
    for child in macro:
        if child.tag.startswith(f"{{{XACRO_NS}}}"):
            continue
        element = copy.deepcopy(child)
        for node in element.iter():
            for key, value in list(node.attrib.items()):
                node.set(key, _substitute(value, bindings))
        elements.append(element)

    seen_links = {el.get("name") for el in elements if el.tag == "link"}
    if seen_links != set(TOOL_LINK_NAMES):
        raise RuntimeError(
            f"expanded SSG-48 defines links {sorted(seen_links)}, expected "
            f"{sorted(TOOL_LINK_NAMES)}; the names feed resolve-by-name everywhere"
        )

    for element in elements:
        if element.tag == "link":
            name = element.get("name")
            if name in masses:
                mass, props = masses[name]
                _author_inertial(element, mass, props)
            for mesh in element.iter("mesh"):
                filename = mesh.get("filename", "")
                if not filename.startswith(MESH_URI_PREFIX):
                    raise RuntimeError(
                        f"SSG-48 mesh URI {filename!r} does not start with "
                        f"{MESH_URI_PREFIX!r}; the tool mesh root cannot be resolved"
                    )
                # Resolved against the TOOL mesh root, never the arm's -- the two
                # answer to the same prefix and hold different files.
                mesh.set(
                    "filename", str(SOURCE_TOOL_MESH_DIR / filename[len(MESH_URI_PREFIX) :])
                )
        elif element.tag == "joint" and element.get("name") in JAW_JOINT_NAMES:
            _make_jaw_prismatic(element, config)
    return tuple(elements)


def _make_jaw_prismatic(joint: ElementTree.Element, config: Ssg48Config) -> None:
    """Repairs (1) and (2): a real prismatic DOF, on its own inward axis."""
    name = joint.get("name", "")
    sign = JAW_SIGNS[name]
    joint.set("type", "prismatic")
    for existing in (*joint.findall("axis"), *joint.findall("limit")):
        joint.remove(existing)
    ElementTree.SubElement(joint, "axis", {"xyz": f"0 {sign:.0f} 0"})
    ElementTree.SubElement(
        joint,
        "limit",
        {
            "lower": repr(float(JAW_OPEN_M)),
            "upper": repr(float(JAW_CLOSED_M)),
            "effort": repr(float(config.grip_force_n)),
            "velocity": repr(float(config.jaw_velocity_m_s)),
        },
    )


def graft_onto(
    robot: ElementTree.Element, config: Ssg48Config | None = None
) -> tuple[int, float]:
    """Append the repaired gripper to an arm ``<robot>``. Returns ``(links, offset)``.

    Grafted at the *description* level rather than onto a composed stage, which is
    the rule ``bench_robot`` established for the rail and for the same reason: a
    joint authored into a live articulation does not reach PhysX, and ``omni.physx``
    picks its own articulation root regardless.

    The returned offset is the seating distance repair 5 measured -- see
    ``seating_offset()``. It is returned rather than logged so the caller can report
    the *effective* TCP distance, which is this plus upstream's 0.105 m and is not a
    number any constant in this module holds.
    """
    config = config or Ssg48Config()
    if robot.find(f"./link[@name='{TOOL_PARENT_LINK}']") is None:
        raise RuntimeError(
            f"cannot graft the SSG-48: no <link name='{TOOL_PARENT_LINK}'> in this robot"
        )
    for name in TOOL_LINK_NAMES:
        if robot.find(f"./link[@name='{name}']") is not None:
            raise RuntimeError(f"link {name!r} is already present; the gripper is grafted twice")

    elements = expand_ssg48(config)
    # The approach axis, taken from the tool's own TCP joint -- the only element in
    # the description that points along it, so it cannot disagree with the tool.
    tcp_joint = next(
        element
        for element in elements
        if element.tag == "joint" and element.get("name") == "tool_tcp_joint"
    )
    tcp_xyz = np.array(
        [float(v) for v in tcp_joint.find("origin").get("xyz", "0 0 0").split()]
    )
    approach = tcp_xyz / np.linalg.norm(tcp_xyz)
    offset = (
        seating_offset(robot, approach)
        if config.mount_offset_m is None
        else float(config.mount_offset_m)
    )
    _apply_mount_offset(elements, approach, offset)

    added = 0
    for element in elements:
        robot.append(element)
        if element.tag == "link":
            added += 1
    return added, offset


def main() -> int:
    """Report what this module derived. Run via ``scripts/parol6_gripper.py``."""
    gripper_config = Ssg48Config()
    print(f"[ssg48] xacro:   {SSG48_XACRO}")
    print(f"[ssg48] meshes:  {SOURCE_TOOL_MESH_DIR}")
    print(
        f"[ssg48] vendor:  {VENDOR_MASS_KG * 1000:.0f} g, {VENDOR_STROKE_M * 1000:.0f} mm stroke, "
        f"{VENDOR_GRIP_FORCE_MIN_N:.0f}-{VENDOR_GRIP_FORCE_MAX_N:.0f} N grip force"
    )
    print(f"[ssg48] variant: {gripper_config.variant}")
    for link_name, (link_mass, link_props) in solid_mass_properties(gripper_config).items():
        print(
            f"           {link_name:16s} {link_props.volume_m3 * 1e6:8.1f} cm^3  "
            f"{link_mass * 1000:6.1f} g  com "
            f"({link_props.centroid[0]:+.4f},{link_props.centroid[1]:+.4f},"
            f"{link_props.centroid[2]:+.4f})"
        )
    for element in expand_ssg48(gripper_config):
        if element.tag == "joint":
            limit = element.find("limit")
            axis = element.find("axis")
            extra = ""
            if limit is not None and axis is not None:
                extra = (
                    f"  axis {axis.get('xyz')}  "
                    f"{limit.get('lower')}..{limit.get('upper')} m  "
                    f"{limit.get('effort')} N"
                )
            print(f"[ssg48] joint {element.get('name'):24s} {element.get('type'):10s}{extra}")
    return 0

# PhysX's signed-distance-field collision, and what it is for here. A convex hull
# of a gripper finger fills in the very concavity the finger grips with: the pad
# face, the relief behind it and the gap between the two jaws all disappear into
# one solid wedge, so the jaws report contact before they touch and hold an object
# on a surface that is not the one modelled. SDF keeps the mesh's own shape,
# which is the whole reason PhysX added it for robotic grasping.
#
# 256 is PhysX's own default and the resolution Isaac's grasping samples use. It is
# the one knob worth having: the SDF is baked at first physics start and cached, so
# raising it costs load time and memory rather than per-step cost.
SDF_RESOLUTION = 256
# The importer pairs every link with a second, "guide"-purpose instance carrying the
# collision APIs, named after the MESH rather than the link. So the mesh stems are
# what identifies them, and they are read out of the URDF rather than transcribed.
SDF_COLLISION_APPROXIMATION = "sdf"
CONVEX_HULL_APPROXIMATION = "convexHull"


def sdf_collision_mesh_stems(urdf_path: "Path | str") -> tuple[str, ...]:
    """Mesh stems of the gripper's solid links, read out of the derived URDF.

    The three ``SOLID_TOOL_LINKS`` are the ones with geometry to collide with;
    ``tool_tcp`` is a frame and has none. Read rather than hardcoded because the
    importer names its collision prims after the mesh FILE, so a mesh rename
    upstream would otherwise silently stop matching and leave the gripper on convex
    hulls with nothing reporting it.
    """
    robot = ElementTree.parse(str(urdf_path)).getroot()
    stems: list[str] = []
    for link_name in SOLID_TOOL_LINKS:
        link = robot.find(f"./link[@name='{link_name}']")
        if link is None:
            raise RuntimeError(f"{urdf_path} has no <link name='{link_name}'> to collide with")
        mesh = link.find("./collision/geometry/mesh")
        if mesh is None or not mesh.get("filename"):
            raise RuntimeError(
                f"{link_name} has no <collision><geometry><mesh>; SDF collision needs a mesh, "
                "and a gripper link without one cannot grip"
            )
        stems.append(Path(mesh.get("filename")).stem)
    return tuple(stems)


def author_sdf_collision(
    usd_file_path: str,
    urdf_path: "Path | str",
    resolution: int = SDF_RESOLUTION,
) -> tuple[str, ...]:
    """Put the gripper's colliders on a signed distance field. Returns what changed.

    **The importer gives every link a convex hull**, which is the right default for
    the arm's own links and the wrong one for a gripper: a hull of a jaw is a solid
    wedge with the pad relief and the finger gap filled in, so the jaws collide on a
    surface the mesh does not have. Both fingers and the body are switched, which is
    what "the entire gripper" means -- the body is what an object is pressed back
    against once the jaws close on it.

    **Edited in ``payloads/instances.usda``, not on the composed stage, and that is
    forced rather than stylistic.** The importer marks every link's geometry
    ``instanceable = true``, so on a composed stage these prims are instance proxies
    and cannot carry an over at all. It is the same trap ``stl_normals`` records for
    the geometry payload, arriving by a different route.

    Raises if it matches nothing. A silent no-op here looks exactly like success --
    the scene composes, the jaws still collide, and they collide on a hull.
    """
    from pxr import PhysxSchema, Usd, UsdPhysics

    layer_path = Path(usd_file_path).parent / "payloads" / "instances.usda"
    if not layer_path.is_file():
        raise FileNotFoundError(
            f"no instance payload at {layer_path}; the importer's layout changed and "
            "author_sdf_collision() needs to follow it"
        )
    stage = Usd.Stage.Open(str(layer_path))
    if stage is None:
        raise RuntimeError(f"could not open {layer_path} to author SDF collision")

    stems = set(sdf_collision_mesh_stems(urdf_path))
    touched: list[str] = []
    for prim in stage.Traverse():
        if prim.GetName() not in stems or not prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            continue
        collision = UsdPhysics.MeshCollisionAPI(prim)
        collision.CreateApproximationAttr().Set(SDF_COLLISION_APPROXIMATION)
        # The real schema, not a bare token. CLAUDE.md records the Coffee_Mug_A01
        # bug and upstream's own copy of it: an approximation asked for through an
        # unschematized custom attribute is one PhysX never reads, and this project
        # has now found six cases of authored physics silently not arriving.
        sdf = PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(prim)
        sdf.CreateSdfResolutionAttr().Set(int(resolution))
        touched.append(str(prim.GetPath()))

    if len(touched) != len(stems):
        raise RuntimeError(
            f"SDF collision matched {len(touched)} of the gripper's {len(stems)} collision "
            f"meshes {sorted(stems)} in {layer_path}. A partial match means the importer's "
            "naming changed; leaving the rest on convex hulls would be silent"
        )
    stage.GetRootLayer().Save()
    return tuple(touched)


if __name__ == "__main__":  # `python -m parol6.gripper`
    raise SystemExit(main())
