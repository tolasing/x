"""Derive a usable Arctos URDF from upstream's xacro, and import it to USD.

Upstream ``Arctos-Robotics/ROS`` ships a robot description that cannot be used as
delivered. Four defects, all measured against the pinned revision, all repaired
here:

**1. ``arctos.urdf`` is not valid XML.** The flattened file next to the xacro is
two complete ``<?xml?>...</robot>`` documents concatenated, each carrying a stray
extra ``</robot>``, with the 10 links and 9 joints defined **four times** across
its 2006 lines. urdfdom, Pinocchio and the Isaac Sim importer all reject it or
silently consume a fragment. ``tests/test_arctos_robot.py`` asserts that it still
fails to parse, so this decision cannot be quietly undone.

``arctos_urdf.xacro`` **is** clean -- 281 lines, one ``<robot>``, every link and
joint exactly once -- and its only xacro features are three ``<xacro:include>``
elements pulling in materials, transmissions and the Gazebo plugin, none of which
this project wants. Dropping those three elements leaves a valid URDF, so this
module needs no ROS and no ``xacro`` binary: ``xml.etree.ElementTree`` parses the
file directly because ``xmlns:xacro`` is declared on its root.

**2. Every arm joint is ``type="continuous"``.** Upstream publishes no position
limits anywhere -- ``arctos_config/config/joint_limits.yaml`` sets velocity and
acceleration only. This breaks ``PinocchioArmIK`` *structurally*, not merely
numerically: Pinocchio models a continuous joint as ``JointModelRUBZ`` with
``nq=2, nv=1`` (a cos/sin pair), while ``arm_ik.PinocchioArmIK._full_q()`` indexes
``q`` by joint ordinal and ``__init__`` reads finite position limits to clamp
against. Converting to bounded ``revolute`` is what makes ``nq == nv`` and lets the
project's existing solver run against this robot unmodified. That is the reason
for the conversion -- not tidiness.

**3. The masses are about four times too heavy.** Upstream's link masses total
**38.60 kg** (``base_link`` 7.60, ``Link_1_1`` 10.39, ``Link_2_1`` 11.56) for an
arm the vendor sells as **10 kg**: a SolidWorks export at the wrong density. The
inertia tensors are wrong by the same factor, because they were computed from the
same bad density over the same geometry. So a single uniform scale on mass *and*
inertia is exactly the right correction here -- the geometry and the centres of
mass are untouched and stay consistent. Deliberately **not** a density override,
for the reason ``CLAUDE.md`` records against ``CableConfig.segment_mass``: a
density silently re-derives itself the moment the geometry changes.

**4. Its transmissions name joints that do not exist** (``"Revolute 21"``,
``"Slider 28"`` -- with spaces, and matching nothing in the model). We drop
transmissions entirely, so this costs nothing, but it is a fair measure of how
much of upstream's description is machine-generated and unchecked.

Everything written here lands under ``robots/arctos/``, which is gitignored:
generated build artifacts, re-derived on demand, with the upstream checkout never
modified.
"""

from __future__ import annotations

import math
import shutil
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass, field
from pathlib import Path

from arctos_asset import (
    ASSET_CHECKOUT,
    MESH_URI_PREFIX,
    SOURCE_MESH_DIR,
    SOURCE_XACRO,
    ensure_arctos_asset,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

DERIVED_DIR = REPO_ROOT / "robots" / "arctos" / "derived"
DERIVED_URDF = DERIVED_DIR / "urdf" / "arctos_fixed.urdf"
DERIVED_USD_DIR = DERIVED_DIR / "usd"
ROBOT_NAME = "Arctos_Fixed"

XACRO_NAMESPACE = "http://www.ros.org/wiki/xacro"
# The one include that defines part of the model rather than wiring ROS to it.
MATERIALS_INCLUDE = "materials.xacro"

BASE_LINK_NAME = "base_link"
TOOL_LINK_NAME = "Gripper_1"
ARM_JOINT_NAMES = tuple(f"joint{i}" for i in range(1, 7))
JAW_JOINT_NAMES = ("jaw1", "jaw2")

EXPECTED_LINK_COUNT = 10
EXPECTED_JOINT_COUNT = 9

# The vendor's published figure for the assembled arm. The correction factor is
# computed against the URDF's own measured total at build time rather than being
# hardcoded, so re-deriving after any upstream change stays honest.
TARGET_TOTAL_MASS_KG = 10.0

# ASSUMED, NOT MEASURED. Upstream publishes no position limits and there is no
# physical arm here to measure, so these are conservative symmetric ranges chosen
# to keep the solver inside plausible mechanical travel. They are the single
# biggest caveat on every reach number this branch produces, and they are the
# first thing to correct against real hardware -- change them here and everything
# downstream re-derives.
JOINT_LIMITS_DEG: dict[str, float] = {
    "joint1": 180.0,  # base yaw: near-full rotation, limited by cable routing
    "joint2": 120.0,  # shoulder
    "joint3": 120.0,  # elbow
    "joint4": 180.0,  # wrist roll
    "joint5": 110.0,  # wrist pitch
    "joint6": 180.0,  # tool roll
}


def derived_urdf() -> Path:
    return DERIVED_URDF


def derived_usd_dir() -> Path:
    return DERIVED_USD_DIR


@dataclass(frozen=True)
class ArctosUrdfConfig:
    """Every number the repair depends on, in one place and unit-testable.

    Kept free of any ``pxr`` or Isaac Sim import so it can be constructed and
    checked on plain Python, the same rule ``BenchRailConfig`` and ``CableConfig``
    follow.
    """

    target_total_mass_kg: float = TARGET_TOTAL_MASS_KG
    joint_limits_deg: dict[str, float] = field(
        default_factory=lambda: dict(JOINT_LIMITS_DEG)
    )
    # Stepper-driven 3D-printed joints. Effort is a plausible holding torque
    # rather than a measured stall figure; the sim check reports whether the
    # drives actually hold the corrected masses at these values.
    effort: float = 20.0
    max_velocity: float = 1.0

    def __post_init__(self) -> None:
        if self.target_total_mass_kg <= 0.0:
            raise ValueError(
                f"target_total_mass_kg must be positive, got {self.target_total_mass_kg}"
            )
        missing = [name for name in ARM_JOINT_NAMES if name not in self.joint_limits_deg]
        if missing:
            raise ValueError(f"joint_limits_deg is missing {missing}")
        extra = [name for name in self.joint_limits_deg if name not in ARM_JOINT_NAMES]
        if extra:
            raise ValueError(f"joint_limits_deg has unknown joints {extra}")
        for name, degrees in self.joint_limits_deg.items():
            if not 0.0 < degrees <= 360.0:
                raise ValueError(f"{name} limit {degrees} deg is not in (0, 360]")
        if self.effort <= 0.0:
            raise ValueError(f"effort must be positive, got {self.effort}")
        if self.max_velocity <= 0.0:
            raise ValueError(f"max_velocity must be positive, got {self.max_velocity}")

    def limit_rad(self, joint_name: str) -> float:
        return math.radians(self.joint_limits_deg[joint_name])


def _resolve_xacro_includes(robot: ElementTree.Element, source_dir: Path) -> tuple[int, int]:
    """Inline the includes that define the model; drop the ROS-runtime ones.

    Returns ``(inlined, dropped)``.

    Upstream's three ``<xacro:include>`` elements are not equivalent and treating
    them as if they were is a real bug, made once here already:

    * ``materials.xacro`` holds the only **definitions** of the two materials that
      every ``<visual>`` in the model references by name. Drop it and the URDF is
      left with ten bare ``<material name="paint_metallic_blue_2"/>`` references
      pointing at nothing. The importer resolves them to *black and fully
      transparent* -- ``diffuseColor = (0, 0, 0)``, ``opacity = 0`` -- with no
      error anywhere, and the arm renders as a see-through smear you can look
      straight through into its own interior. It reads as a blurry or broken mesh,
      which is a long way from where the fault actually is.
    * ``arctos_urdf.trans`` is ROS ``transmission_interface`` wiring and
      ``arctos_urdf.gazebo`` is a Gazebo plugin. Isaac Sim uses neither, and
      upstream's transmissions name joints that do not exist in the model anyway.

    So inline the first and drop the other two. ``build_arctos_urdf`` then asserts
    that every referenced material really is defined, which is the check that turns
    this class of mistake from a rendering mystery into an exception.
    """
    inlined = 0
    dropped = 0
    for parent in list(robot.iter()):
        for child in list(parent):
            if not (isinstance(child.tag, str) and child.tag.startswith(f"{{{XACRO_NAMESPACE}}}")):
                continue
            parent.remove(child)
            filename = child.get("filename", "")
            if Path(filename).name != MATERIALS_INCLUDE:
                dropped += 1
                continue
            included = source_dir / MATERIALS_INCLUDE
            if not included.is_file():
                raise FileNotFoundError(f"{filename} does not resolve to {included}")
            for material in ElementTree.parse(included).getroot().findall("material"):
                robot.append(material)
                inlined += 1
    return inlined, dropped


def _check_materials_are_defined(robot: ElementTree.Element) -> int:
    """Every material a ``<visual>`` names must be defined with a colour.

    The guard for the failure above: a dangling reference is silent in USD and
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
    paths cost nothing -- the same trade ``bench_robot`` makes.
    """
    rewritten = 0
    for mesh in robot.iter("mesh"):
        filename = mesh.get("filename", "")
        if filename.startswith(MESH_URI_PREFIX):
            mesh.set("filename", str(SOURCE_MESH_DIR / filename[len(MESH_URI_PREFIX) :]))
            rewritten += 1
    if not rewritten:
        raise RuntimeError(f"No '{MESH_URI_PREFIX}' mesh URIs found in {SOURCE_XACRO}")
    return rewritten


def _bound_arm_joints(robot: ElementTree.Element, config: ArctosUrdfConfig) -> int:
    """Turn every ``continuous`` arm joint into a ``revolute`` one with limits."""
    bounded = 0
    for name in ARM_JOINT_NAMES:
        joint = robot.find(f"./joint[@name='{name}']")
        if joint is None:
            raise RuntimeError(f"{SOURCE_XACRO} has no <joint name='{name}'>")
        joint_type = joint.get("type")
        if joint_type not in ("continuous", "revolute"):
            raise RuntimeError(
                f"{name} is type {joint_type!r}; expected continuous or revolute"
            )
        joint.set("type", "revolute")
        for existing in joint.findall("limit"):
            joint.remove(existing)
        limit = config.limit_rad(name)
        ElementTree.SubElement(
            joint,
            "limit",
            {
                "lower": repr(-limit),
                "upper": repr(limit),
                "effort": repr(float(config.effort)),
                "velocity": repr(float(config.max_velocity)),
            },
        )
        bounded += 1

    remaining = [
        j.get("name") for j in robot.iter("joint") if j.get("type") == "continuous"
    ]
    if remaining:
        raise RuntimeError(f"continuous joints survived the conversion: {remaining}")
    return bounded


def measured_total_mass(robot: ElementTree.Element) -> float:
    """Sum of every authored ``<mass value=...>`` in the tree."""
    return sum(float(mass.get("value", 0.0)) for mass in robot.iter("mass"))


def _rescale_masses(robot: ElementTree.Element, config: ArctosUrdfConfig) -> float:
    """Scale mass and inertia by one factor so the arm weighs what it weighs.

    One factor for both is what makes this correct rather than a fudge: a uniform
    density error scales mass and every second moment identically, and leaves the
    geometry and centres of mass -- which are fine -- alone.
    """
    total = measured_total_mass(robot)
    if total <= 0.0:
        raise RuntimeError(f"{SOURCE_XACRO} authors no link mass at all (total {total})")
    factor = config.target_total_mass_kg / total

    for mass in robot.iter("mass"):
        mass.set("value", repr(float(mass.get("value", 0.0)) * factor))
    for inertia in robot.iter("inertia"):
        for moment in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"):
            value = inertia.get(moment)
            if value is None:
                raise RuntimeError(f"an <inertia> in {SOURCE_XACRO} is missing {moment}")
            inertia.set(moment, repr(float(value) * factor))
    return factor


def build_arctos_urdf(config: ArctosUrdfConfig | None = None) -> Path:
    """Write the repaired URDF and return its path."""
    config = config or ArctosUrdfConfig()
    source = ensure_arctos_asset()
    tree = ElementTree.parse(source)
    robot = tree.getroot()
    if robot.tag != "robot":
        raise RuntimeError(f"{source} is not a URDF: root element is <{robot.tag}>")

    inlined, dropped = _resolve_xacro_includes(robot, source.parent)
    survivors = [
        element.tag
        for element in robot.iter()
        if isinstance(element.tag, str) and element.tag.startswith("{")
    ]
    if survivors:
        raise RuntimeError(f"namespaced elements survived stripping: {sorted(set(survivors))}")

    links = [link.get("name") for link in robot.findall("link")]
    joints = [joint.get("name") for joint in robot.findall("joint")]
    if len(links) != EXPECTED_LINK_COUNT or len(set(links)) != EXPECTED_LINK_COUNT:
        raise RuntimeError(f"expected {EXPECTED_LINK_COUNT} unique links, got {links}")
    if len(joints) != EXPECTED_JOINT_COUNT or len(set(joints)) != EXPECTED_JOINT_COUNT:
        raise RuntimeError(f"expected {EXPECTED_JOINT_COUNT} unique joints, got {joints}")
    for required in (BASE_LINK_NAME, TOOL_LINK_NAME):
        if required not in links:
            raise RuntimeError(f"{source} has no <link name='{required}'>: {links}")

    materials = _check_materials_are_defined(robot)
    rewritten = _rewrite_mesh_uris(robot)
    bounded = _bound_arm_joints(robot, config)
    factor = _rescale_masses(robot, config)

    robot.set("name", ROBOT_NAME)

    target = derived_urdf()
    target.parent.mkdir(parents=True, exist_ok=True)
    generated = ElementTree.tostring(robot, encoding="utf-8", xml_declaration=True)
    # Only touch the file when its content actually changes: build_arctos_usd
    # caches the import against this file's mtime, and an unconditional rewrite
    # would re-import 18 MB of mesh on every launch.
    if target.is_file() and target.read_bytes() == generated:
        print(f"[arctos] derived URDF unchanged: {target}", flush=True)
        return target
    target.write_bytes(generated)
    print(
        f"[arctos] derived URDF written: {target} "
        f"({inlined} materials inlined, {dropped} xacro includes dropped, "
        f"{materials} materials defined, {rewritten} mesh paths rewritten, "
        f"{bounded} joints bounded, mass x{factor:.4f} -> "
        f"{config.target_total_mass_kg:.2f} kg)",
        flush=True,
    )
    return target


def crease_normals(points, faces, crease_degrees: float = 40.0):
    """Per-face-vertex shading normals with a crease angle. Pure numpy.

    ``points`` is (V, 3), ``faces`` is (F, 3) of vertex indices. Returns (F, 3, 3):
    one normal per corner of each triangle.

    Smooth where the surface is locally smooth -- a finely tessellated cylinder
    should not show every facet -- and the face's own normal at any edge sharper
    than ``crease_degrees``, which is what keeps a machined part's edges crisp.

    **Weighted by the angle each face subtends at the vertex, not by area**, and
    that is load-bearing rather than a refinement. Area weighting double-counts a
    flat face that happens to be split into two triangles, which is every
    quadrilateral in a CAD export: on a unit cube the top face contributes twice,
    dragging the averaged normal to ``normalize((-1, -1, 2))``, only 35 degrees off
    the face it belongs to -- inside a 40 degree crease angle, so the corner is
    smoothed and the cube renders with rounded edges. Angle weighting gives each
    of the three faces at that corner an equal 90 degrees and the edge stays hard.
    A cube must come out 100% flat-shaded, and ``tests/test_arctos_robot.py``
    asserts exactly that.

    ``crease_degrees`` is measured from the corner's averaged normal to the face's
    own, which is roughly **half** the dihedral angle between adjacent faces -- so
    the default 40 creases at about 80 degrees between faces, and a 60 degree
    dihedral still shades smooth.

    Split out of ``author_face_normals`` with no USD in it so the geometry can be
    checked on plain Python, the rule the rest of this repo's maths follows.
    """
    import numpy as np

    vertices = np.asarray(points, dtype=np.float64)
    triangles = np.asarray(faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"points must be (V, 3), got {vertices.shape}")
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError(f"faces must be (F, 3), got {triangles.shape}")
    if triangles.size and (triangles.min() < 0 or triangles.max() >= len(vertices)):
        raise ValueError("faces index points that do not exist")
    if not 0.0 < crease_degrees < 180.0:
        raise ValueError(f"crease_degrees must be in (0, 180), got {crease_degrees}")
    threshold = float(np.cos(np.radians(crease_degrees)))

    def normalized(vectors, fallback=(0.0, 0.0, 1.0)):
        """Unit vectors, with degenerate ones given a direction instead of NaN."""
        lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
        degenerate = lengths[..., 0] <= 1e-20
        unit = np.divide(vectors, lengths, out=np.zeros_like(vectors), where=~degenerate[..., None])
        unit[degenerate] = fallback
        return unit

    face_normals = normalized(
        np.cross(
            vertices[triangles[:, 1]] - vertices[triangles[:, 0]],
            vertices[triangles[:, 2]] - vertices[triangles[:, 0]],
        )
    )

    smooth = np.zeros_like(vertices)
    for corner in range(3):
        here = triangles[:, corner]
        to_next = normalized(vertices[triangles[:, (corner + 1) % 3]] - vertices[here])
        to_prev = normalized(vertices[triangles[:, (corner + 2) % 3]] - vertices[here])
        angle = np.arccos(np.clip(np.einsum("fx,fx->f", to_next, to_prev), -1.0, 1.0))
        np.add.at(smooth, here, angle[:, None] * face_normals)
    smooth = normalized(smooth)

    # Per corner, keep the smooth normal only where it still agrees with this
    # face; otherwise this corner sits on a crease and takes the face's own.
    per_corner = smooth[triangles]
    agreement = np.einsum("fcx,fx->fc", per_corner, face_normals)
    hard = agreement < threshold
    per_corner[hard] = np.repeat(face_normals[:, None, :], 3, axis=1)[hard]
    return per_corner


def author_face_normals(usd_file_path: str, crease_degrees: float = 40.0) -> int:
    """Give the imported meshes shading normals. Returns how many meshes got them.

    **The STL converter authors none at all.** Measured on the import: every mesh
    comes through with the full triangle count and ``subdivisionScheme = none``, but
    ``normals`` empty. STL only ever stores a per-facet normal and no shared
    vertices; the converter welds the vertices and drops the facets' normals on the
    floor. With nothing authored, Hydra falls back to smooth vertex-averaged
    normals, which smears shading across every hard edge of a machined part -- the
    arm renders soft and waxy, and it reads as a blurry mesh rather than as missing
    data.

    So compute them, with a crease angle rather than flat-shading everything: a
    vertex normal is used where the surface is locally smooth (the finely
    tessellated cylinders, which would otherwise show every facet), and the face's
    own normal at an edge sharper than ``crease_degrees``. That is what a CAD
    viewer does, and it is the most the source data supports -- STL carries no
    smoothing groups to honour.

    Authored ``faceVarying`` because that is the only interpolation that can hold
    two different normals at one shared vertex, which is precisely what a hard edge
    is.

    Edits ``payloads/geometries.usd`` directly rather than the composed stage. The
    file the importer returns is a 1.2 KB stub over payloads: traversing it finds
    no meshes to fix, and writing through it would author overs into the stub
    instead of the layer that actually holds the points.
    """
    import numpy as np
    from pxr import Usd, UsdGeom, Vt

    geometry_layer = Path(usd_file_path).parent / "payloads" / "geometries.usd"
    if not geometry_layer.is_file():
        raise FileNotFoundError(
            f"no geometry payload at {geometry_layer}; the importer's layout changed "
            "and author_face_normals() needs to follow it"
        )
    stage = Usd.Stage.Open(str(geometry_layer))
    if stage is None:
        raise RuntimeError(f"could not open {geometry_layer} to author normals")
    touched = 0

    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        if mesh.GetNormalsAttr().Get():
            continue
        points = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        if not points or not counts or not indices:
            continue
        if set(counts) != {3}:
            raise RuntimeError(
                f"{prim.GetPath()} is not all triangles ({sorted(set(counts))}); "
                "the normal computation below assumes an STL-derived triangle mesh"
            )

        per_corner = crease_normals(
            np.asarray(points, dtype=np.float64),
            np.asarray(indices, dtype=np.int64).reshape(-1, 3),
            crease_degrees,
        )
        mesh.CreateNormalsAttr().Set(
            Vt.Vec3fArray.FromNumpy(per_corner.reshape(-1, 3).astype(np.float32))
        )
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        touched += 1

    if not touched:
        raise RuntimeError(
            f"{geometry_layer} yielded no meshes needing normals; the import is not "
            "what this function was measured against"
        )
    stage.GetRootLayer().Save()
    return touched


def build_arctos_usd(
    config: ArctosUrdfConfig | None = None,
    *,
    joint_stiffness: float = 2000.0,
    joint_damping: float = 100.0,
) -> str:
    """Import the repaired URDF and return the generated USD file path.

    ``fix_base=True`` pins ``base_link``, the URDF root -- this spike stands the
    arm on a fixed plinth rather than the B601's rail, which is a separate
    decision that depends on what the reach probe says.

    Gains are lower than the B601 bench robot's 8000/400 because this arm is a
    quarter of its corrected mass; the sim check reports whether they hold.
    """
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

    config = config or ArctosUrdfConfig()
    urdf_path = build_arctos_urdf(config)
    usd_dir = derived_usd_dir()
    # The importer never overwrites: pointed at a directory that already holds a
    # previous import it writes arctos_fixed_1, _2, ... So reuse a cached import
    # when it is newer than the URDF, and otherwise clear the directory first.
    # The importer names its output directory and file after the URDF file stem,
    # not the <robot name> attribute -- checking ROBOT_NAME here meant the cache
    # never hit and every run re-imported 18 MB of mesh.
    stem = urdf_path.stem
    cached = usd_dir / stem / f"{stem}.usda"
    if cached.is_file() and cached.stat().st_mtime >= urdf_path.stat().st_mtime:
        print(f"[arctos] reusing cached derived USD: {cached}", flush=True)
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
    print(f"[arctos] derived USD imported: {usd_file_path}", flush=True)
    meshes = author_face_normals(usd_file_path)
    print(f"[arctos] shading normals authored on {meshes} mesh(es)", flush=True)
    return usd_file_path


if __name__ == "__main__":
    path = build_arctos_urdf()
    robot = ElementTree.parse(path).getroot()
    print(f"[arctos] links:  {[link.get('name') for link in robot.findall('link')]}")
    print(f"[arctos] joints: {[j.get('name') for j in robot.findall('joint')]}")
    print(f"[arctos] mass:   {measured_total_mass(robot):.4f} kg")
    print(f"[arctos] upstream checkout: {ASSET_CHECKOUT}")
