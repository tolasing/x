"""Derive a bench-rail-mounted B601 by adding the slide axis to its URDF.

The rail has to be part of the robot's *own* kinematic chain, and it has to get
there before the asset becomes USD. Bolting a prismatic joint onto the vendored
``reBot_B601_DM.usda`` from outside does not work, and the reason is worth
recording because it cost a lot of probing to establish:

* The vendored asset applies ``PhysicsArticulationRootAPI`` to ``base_link``.
  It can be removed, but only by removing ``NewtonArticulationRootAPI`` *first*
  -- that schema declares the physics one as a built-in, so deleting the physics
  one alone silently composes straight back in.
* A joint from world to any link of this articulation is consumed as a
  fixed-base *marker*: its joint type is ignored entirely, so a world-to-base
  prismatic joint produces no DOF at all.
* Inserting an intermediate anchor link does produce a real ``rail_joint`` DOF
  whose drive tracks its target exactly -- but ``omni.physx`` still selects
  ``base_link`` as the root link and pins it, so the *anchor* slides and the
  robot stays put. That selection is not influenced by authoring order,
  ``reorder nameChildren``, joint declaration order, or which prim carries
  ``PhysicsArticulationRootAPI``; all four were tried on a stage built from
  scratch and ``link_names[0]`` stayed ``base_link`` every time.

The URDF importer has no such heuristic: it builds the articulation directly
from ``<parent>``/``<child>``, so whatever link is the URDF root becomes the
base. Adding ``rail_base`` above ``base_link`` therefore gives a robot that is
*born* as ``rail_base -> (prismatic) -> base_link -> joint1 -> ...``, with the
rail as a first-class DOF that ``Articulation.set_dof_position_targets()`` can
command like any other joint.

**This is the bench variant: the robot stands upright on the rail.** The gantry
variant this was derived from rolled the rail joint 180 degrees so the arm hung
inverted beneath an overhead beam. Here the joint origin is identity, so
``base_link`` keeps the world's own orientation. Two consequences that the rest
of the project depends on:

* ``vr_teleop_math.controller_pose_to_root()`` becomes an exact no-op, because
  the robot root's world rotation is identity. The inverted mount is the only
  reason that function exists.
* The reach envelope mirrors. The gantry's measured maximum *hang* of 0.912 m
  below the mount becomes 0.912 m **above** the base here, and its 0.368 m of
  travel above the mount becomes the maximum reach **below** the base plane.
  That 0.368 m is the hard ceiling on how far the carriage may sit above the
  tabletop -- see ``bench_rail.BenchRailConfig``.

Everything this module writes lands under ``robots/rebot_b601/`` which is
gitignored: these are generated build artifacts, re-derived on demand, and the
vendored URDF/USD are never modified.
"""

from __future__ import annotations

import shutil
import subprocess
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from pathlib import Path

from bench_rail import DEFAULT_RAIL_TRAVEL
from launch_rebot_b601 import ASSET_CHECKOUT, UPSTREAM_REVISION, ensure_robot_asset

REPO_ROOT = Path(__file__).resolve().parent.parent
URDF_RELATIVE_DIR = Path("urdf") / "reBot_B601_DM"
SOURCE_URDF = ASSET_CHECKOUT / URDF_RELATIVE_DIR / "urdf" / "reBot_B601_DM.urdf"
SOURCE_MESH_DIR = ASSET_CHECKOUT / URDF_RELATIVE_DIR / "meshes"
# The bench robot is a different robot from the gantry variant this branch
# replaced -- same DOF count, but base_link is not inverted, so its cached USD
# must never be confused for the other one. Its own directory, under the same
# gitignored tree.
DERIVED_ROOT = REPO_ROOT / "robots" / "rebot_b601"
DERIVED_DIR = DERIVED_ROOT / "bench"
DERIVED_URDF = DERIVED_DIR / "urdf" / "reBot_B601_Bench.urdf"
DERIVED_USD_DIR = DERIVED_DIR / "usd"
ROBOT_NAME = "reBot_B601_Bench"

MESH_URI_PREFIX = "package://reBot_B601_DM/meshes/"
TOOL_LINK_NAME = "gripper_link"
RAIL_LINK_NAME = "rail_base"
RAIL_JOINT_NAME = "rail_joint"
BASE_LINK_NAME = "base_link"


def derived_dir() -> Path:
    return DERIVED_DIR


def derived_urdf() -> Path:
    return DERIVED_URDF


def derived_usd_dir() -> Path:
    return DERIVED_USD_DIR


@dataclass(frozen=True)
class BenchUrdfConfig:
    """Rail axis parameters baked into the derived URDF."""

    # From bench_rail, not restated: this becomes the URDF joint limit, which is
    # what PinocchioArmIK actually solves against. Two independent copies would
    # let the solver and the scene disagree about how far the carriage can go --
    # and the failure is silent, because the sweep simply never uses the travel
    # it was told about.
    travel: float = DEFAULT_RAIL_TRAVEL
    # The carriage plate doubles as rail_base's visual. It is visual-only: a
    # collider here would sit inside the beam it rides on.
    plate_size: tuple[float, float, float] = (0.12, 0.12, 0.012)
    plate_mass: float = 1.0
    plate_inertia: float = 0.01
    effort: float = 200.0
    max_velocity: float = 0.5


def ensure_source_urdf() -> Path:
    """Fetch the pinned upstream URDF alongside the already-cached USD bundle.

    ``ensure_robot_asset()`` sparse-checks-out only ``usd/reBot_B601_DM``; the
    derived asset needs the URDF and its STL meshes from the same revision.
    """
    ensure_robot_asset()
    if SOURCE_URDF.is_file() and SOURCE_MESH_DIR.is_dir():
        return SOURCE_URDF
    print(f"[bench] fetching upstream URDF into {ASSET_CHECKOUT / URDF_RELATIVE_DIR}", flush=True)
    subprocess.run(
        ["git", "-C", str(ASSET_CHECKOUT), "checkout", UPSTREAM_REVISION, "--", str(URDF_RELATIVE_DIR)],
        check=True,
    )
    if not SOURCE_URDF.is_file():
        raise FileNotFoundError(f"B601 URDF was not found after download: {SOURCE_URDF}")
    if not SOURCE_MESH_DIR.is_dir():
        raise FileNotFoundError(f"B601 URDF meshes were not found after download: {SOURCE_MESH_DIR}")
    return SOURCE_URDF


def _rail_link_element(config: BenchUrdfConfig) -> ElementTree.Element:
    """The carriage: the new URDF root, which fix_base pins to world.

    It needs real authored inertia -- a massless link risks being merged away or
    rejected, and unlike every other link here it has no mesh for the importer
    to compute mass properties from.
    """
    link = ElementTree.Element("link", {"name": RAIL_LINK_NAME})
    inertial = ElementTree.SubElement(link, "inertial")
    ElementTree.SubElement(inertial, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
    ElementTree.SubElement(inertial, "mass", {"value": str(config.plate_mass)})
    inertia = str(config.plate_inertia)
    ElementTree.SubElement(
        inertial,
        "inertia",
        {"ixx": inertia, "ixy": "0", "ixz": "0", "iyy": inertia, "iyz": "0", "izz": inertia},
    )
    visual = ElementTree.SubElement(link, "visual")
    # Sits just *below* the mounting plane, so the plate reads as the carriage
    # the robot is bolted on top of. The gantry variant put it above, because
    # there the robot hung from the underside of an overhead beam.
    ElementTree.SubElement(
        visual, "origin", {"xyz": f"0 0 {-config.plate_size[2] / 2.0}", "rpy": "0 0 0"}
    )
    geometry = ElementTree.SubElement(visual, "geometry")
    ElementTree.SubElement(
        geometry, "box", {"size": " ".join(str(value) for value in config.plate_size)}
    )
    material = ElementTree.SubElement(visual, "material", {"name": "bench_aluminium"})
    ElementTree.SubElement(material, "color", {"rgba": "0.72 0.73 0.75 1"})
    return link


def _rail_joint_element(config: BenchUrdfConfig) -> ElementTree.Element:
    """The slide. No inversion: the robot stands upright on the carriage.

    The gantry variant carried ``rpy="3.14159 0 0"`` here to flip everything
    below it, and had to write its ``<axis>`` as ``0 -1 0`` because a URDF axis
    is expressed in the *joint* frame, which that roll had already turned. With
    an identity origin the joint frame is the parent frame, so ``0 1 0`` is
    plainly world +Y.

    Keeping the origin identity is what makes ``base_link``'s world orientation
    identity, and therefore what makes ``controller_pose_to_root()`` a no-op.
    """
    joint = ElementTree.Element("joint", {"name": RAIL_JOINT_NAME, "type": "prismatic"})
    ElementTree.SubElement(joint, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
    ElementTree.SubElement(joint, "parent", {"link": RAIL_LINK_NAME})
    ElementTree.SubElement(joint, "child", {"link": BASE_LINK_NAME})
    ElementTree.SubElement(joint, "axis", {"xyz": "0 1 0"})
    ElementTree.SubElement(
        joint,
        "limit",
        {
            "lower": str(-float(config.travel)),
            "upper": str(float(config.travel)),
            "effort": str(config.effort),
            "velocity": str(config.max_velocity),
        },
    )
    return joint


def build_bench_urdf(config: BenchUrdfConfig | None = None) -> Path:
    """Write the derived URDF: upstream chain with a rail joint above the base."""
    config = config or BenchUrdfConfig()
    source = ensure_source_urdf()
    tree = ElementTree.parse(source)
    robot = tree.getroot()
    if robot.tag != "robot":
        raise RuntimeError(f"{source} is not a URDF: root element is <{robot.tag}>")
    if robot.find(f"./link[@name='{BASE_LINK_NAME}']") is None:
        raise RuntimeError(f"{source} has no <link name='{BASE_LINK_NAME}'> to mount the rail above")
    if robot.find(f"./link[@name='{RAIL_LINK_NAME}']") is not None:
        raise RuntimeError(f"{source} already defines a {RAIL_LINK_NAME} link")
    if robot.find(f"./link[@name='{TOOL_LINK_NAME}']") is None:
        raise RuntimeError(f"{source} has no <link name='{TOOL_LINK_NAME}'> to solve IK against")

    # The derived URDF lives in its own directory, so package:// mesh URIs are
    # rewritten to absolute paths into the upstream checkout. This file is a
    # gitignored build artifact, so absolute paths cost nothing and remove any
    # question of what a relative path resolves against.
    rewritten = 0
    for mesh in robot.iter("mesh"):
        filename = mesh.get("filename", "")
        if filename.startswith(MESH_URI_PREFIX):
            mesh.set("filename", str(SOURCE_MESH_DIR / filename[len(MESH_URI_PREFIX) :]))
            rewritten += 1
    if not rewritten:
        raise RuntimeError(f"No '{MESH_URI_PREFIX}' mesh URIs found in {source}")

    robot.set("name", ROBOT_NAME)
    robot.insert(0, _rail_joint_element(config))
    robot.insert(0, _rail_link_element(config))

    target = derived_urdf()
    target.parent.mkdir(parents=True, exist_ok=True)
    generated = ElementTree.tostring(robot, encoding="utf-8", xml_declaration=True)
    # Only touch the file when its content actually changes: build_bench_usd
    # caches the import against this file's mtime, and an unconditional rewrite
    # would re-import the whole robot on every launch.
    if target.is_file() and target.read_bytes() == generated:
        print(f"[bench] derived URDF unchanged: {target}", flush=True)
        return target
    target.write_bytes(generated)
    print(
        f"[bench] derived URDF written: {target} "
        f"({RAIL_LINK_NAME} -> {RAIL_JOINT_NAME} -> {BASE_LINK_NAME}, upright, "
        f"travel +/-{config.travel} m, {rewritten} mesh paths rewritten)",
        flush=True,
    )
    return target


def build_bench_usd(
    config: BenchUrdfConfig | None = None,
    *,
    joint_stiffness: float = 8000.0,
    joint_damping: float = 400.0,
) -> str:
    """Import the derived URDF and return the generated USD file path.

    ``fix_base=True`` pins the URDF's root link -- now ``rail_base`` rather than
    ``base_link`` -- so the carriage is the anchored base and the whole robot
    stands on the rail DOF beneath it.

    Deliberately no ``link_density``: that override exists to dodge a Newton
    inertia crash, and this path is PhysX-only, where the asset's authored
    SolidWorks inertias already run fine. The stiffness/damping here are only a
    floor -- ``rebot_vr_teleop`` re-authors per-joint gains at startup.
    """
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

    config = config or BenchUrdfConfig()
    urdf_path = build_bench_urdf(config)
    usd_dir = derived_usd_dir()
    # The importer never overwrites: pointed at a directory that already holds a
    # previous import it writes reBot_B601_Bench_1, _2, ... So reuse a cached
    # import when it is newer than the URDF, and otherwise clear the directory
    # first -- without this every launch both re-imports and leaks a directory.
    cached = usd_dir / ROBOT_NAME / f"{ROBOT_NAME}.usda"
    if cached.is_file() and cached.stat().st_mtime >= urdf_path.stat().st_mtime:
        print(f"[bench] reusing cached derived USD: {cached}", flush=True)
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
    print(f"[bench] derived USD imported: {usd_file_path}", flush=True)
    return usd_file_path
