"""Derive a rail-mounted B601 by adding the gantry axis to its URDF.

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

from launch_rebot_b601 import ASSET_CHECKOUT, UPSTREAM_REVISION, ensure_robot_asset
from wipe_tool import SpongeConfig, sponge_joint_element, sponge_link_element

REPO_ROOT = Path(__file__).resolve().parent.parent
URDF_RELATIVE_DIR = Path("urdf") / "reBot_B601_DM"
SOURCE_URDF = ASSET_CHECKOUT / URDF_RELATIVE_DIR / "urdf" / "reBot_B601_DM.urdf"
SOURCE_MESH_DIR = ASSET_CHECKOUT / URDF_RELATIVE_DIR / "meshes"
# The plain gantry and the gantry-plus-wipe-pad are different robots with
# different DOF counts, so they get different cache directories. Sharing one
# would re-import on every launch that toggled --wipe-task, and worse, would let
# a run pick up the other variant's USD and silently disagree with its own URDF.
DERIVED_ROOT = REPO_ROOT / "robots" / "rebot_b601"
DERIVED_DIR = DERIVED_ROOT / "gantry"
DERIVED_URDF = DERIVED_DIR / "urdf" / "reBot_B601_Gantry.urdf"
DERIVED_USD_DIR = DERIVED_DIR / "usd"


def derived_dir(config: "GantryUrdfConfig | None" = None) -> Path:
    """Cache directory for a given variant. Both stay under the gitignored tree."""
    return DERIVED_ROOT / ("gantry_sponge" if config is not None and config.sponge is not None else "gantry")


def derived_urdf(config: "GantryUrdfConfig | None" = None) -> Path:
    return derived_dir(config) / "urdf" / "reBot_B601_Gantry.urdf"


def derived_usd_dir(config: "GantryUrdfConfig | None" = None) -> Path:
    return derived_dir(config) / "usd"

MESH_URI_PREFIX = "package://reBot_B601_DM/meshes/"
TOOL_LINK_NAME = "gripper_link"
SPONGE_LINK_NAME = "sponge_link"
RAIL_LINK_NAME = "rail_base"
RAIL_JOINT_NAME = "rail_joint"
BASE_LINK_NAME = "base_link"


@dataclass(frozen=True)
class GantryUrdfConfig:
    """Rail axis parameters baked into the derived URDF."""

    travel: float = 1.25
    # The carriage plate doubles as rail_base's visual. It is visual-only: a
    # collider here would sit inside the beam it rides on.
    plate_size: tuple[float, float, float] = (0.12, 0.12, 0.012)
    plate_mass: float = 1.0
    plate_inertia: float = 0.01
    effort: float = 200.0
    max_velocity: float = 0.5
    # None => the URDF is byte-identical to the one the canonical checks load, so
    # --wipe-task can be added without perturbing any existing measurement.
    sponge: SpongeConfig | None = None


def ensure_source_urdf() -> Path:
    """Fetch the pinned upstream URDF alongside the already-cached USD bundle.

    ``ensure_robot_asset()`` sparse-checks-out only ``usd/reBot_B601_DM``; the
    derived asset needs the URDF and its STL meshes from the same revision.
    """
    ensure_robot_asset()
    if SOURCE_URDF.is_file() and SOURCE_MESH_DIR.is_dir():
        return SOURCE_URDF
    print(f"[gantry] fetching upstream URDF into {ASSET_CHECKOUT / URDF_RELATIVE_DIR}", flush=True)
    subprocess.run(
        ["git", "-C", str(ASSET_CHECKOUT), "checkout", UPSTREAM_REVISION, "--", str(URDF_RELATIVE_DIR)],
        check=True,
    )
    if not SOURCE_URDF.is_file():
        raise FileNotFoundError(f"B601 URDF was not found after download: {SOURCE_URDF}")
    if not SOURCE_MESH_DIR.is_dir():
        raise FileNotFoundError(f"B601 URDF meshes were not found after download: {SOURCE_MESH_DIR}")
    return SOURCE_URDF


def _rail_link_element(config: GantryUrdfConfig) -> ElementTree.Element:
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
    # Sits just above the mounting plane so the plate reads as bolted to the
    # underside of the beam rather than intersecting the robot's own base.
    ElementTree.SubElement(
        visual, "origin", {"xyz": f"0 0 {config.plate_size[2] / 2.0}", "rpy": "0 0 0"}
    )
    geometry = ElementTree.SubElement(visual, "geometry")
    ElementTree.SubElement(
        geometry, "box", {"size": " ".join(str(value) for value in config.plate_size)}
    )
    material = ElementTree.SubElement(visual, "material", {"name": "gantry_aluminium"})
    ElementTree.SubElement(material, "color", {"rgba": "0.72 0.73 0.75 1"})
    return link


def _rail_joint_element(config: GantryUrdfConfig) -> ElementTree.Element:
    """The slide, plus the 180-degree inversion of everything below it.

    The flip lives here rather than on the scene prim so ``rail_base`` stays
    world-aligned: the carriage is upright on the beam and the robot hangs from
    it, which is what the hardware would look like and keeps the rail axis a
    plain world axis for the scene code.

    A URDF ``<axis>`` is expressed in the joint frame, which the ``rpy`` below
    has already rolled 180 degrees, so ``0 -1 0`` here is ``+Y`` in the parent
    (and therefore world) frame.
    """
    joint = ElementTree.Element("joint", {"name": RAIL_JOINT_NAME, "type": "prismatic"})
    ElementTree.SubElement(joint, "origin", {"xyz": "0 0 0", "rpy": "3.141592653589793 0 0"})
    ElementTree.SubElement(joint, "parent", {"link": RAIL_LINK_NAME})
    ElementTree.SubElement(joint, "child", {"link": BASE_LINK_NAME})
    ElementTree.SubElement(joint, "axis", {"xyz": "0 -1 0"})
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


def build_gantry_urdf(config: GantryUrdfConfig | None = None) -> Path:
    """Write the derived URDF: upstream chain with a rail joint above the base."""
    config = config or GantryUrdfConfig()
    source = ensure_source_urdf()
    tree = ElementTree.parse(source)
    robot = tree.getroot()
    if robot.tag != "robot":
        raise RuntimeError(f"{source} is not a URDF: root element is <{robot.tag}>")
    if robot.find(f"./link[@name='{BASE_LINK_NAME}']") is None:
        raise RuntimeError(f"{source} has no <link name='{BASE_LINK_NAME}'> to mount the rail above")
    if robot.find(f"./link[@name='{RAIL_LINK_NAME}']") is not None:
        raise RuntimeError(f"{source} already defines a {RAIL_LINK_NAME} link")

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

    robot.set("name", "reBot_B601_Gantry")
    robot.insert(0, _rail_joint_element(config))
    robot.insert(0, _rail_link_element(config))
    if config.sponge is not None:
        # Appended, not inserted: the pad is a leaf below gripper_link, whereas the
        # rail has to sit above base_link to become the URDF root. Baked in here
        # rather than grafted onto the composed stage for the reason this module's
        # docstring records -- a joint added from outside is either consumed as a
        # fixed-base marker or yields a DOF omni.physx pins anyway, and it fails
        # silently.
        if robot.find(f"./link[@name='{TOOL_LINK_NAME}']") is None:
            raise RuntimeError(f"{source} has no <link name='{TOOL_LINK_NAME}'> to mount the wipe pad on")
        if robot.find(f"./link[@name='{SPONGE_LINK_NAME}']") is not None:
            raise RuntimeError(f"{source} already defines a {SPONGE_LINK_NAME} link")
        robot.append(sponge_link_element(config.sponge))
        robot.append(sponge_joint_element(config.sponge))

    target = derived_urdf(config)
    target.parent.mkdir(parents=True, exist_ok=True)
    generated = ElementTree.tostring(robot, encoding="utf-8", xml_declaration=True)
    # Only touch the file when its content actually changes: build_gantry_usd
    # caches the import against this file's mtime, and an unconditional rewrite
    # would re-import the whole robot on every launch.
    if target.is_file() and target.read_bytes() == generated:
        print(f"[gantry] derived URDF unchanged: {target}", flush=True)
        return target
    target.write_bytes(generated)
    print(
        f"[gantry] derived URDF written: {target} "
        f"({RAIL_LINK_NAME} -> {RAIL_JOINT_NAME} -> {BASE_LINK_NAME}, "
        f"travel +/-{config.travel} m, {rewritten} mesh paths rewritten"
        f"{', wipe pad on ' + TOOL_LINK_NAME if config.sponge is not None else ''})",
        flush=True,
    )
    return target


def build_gantry_usd(
    config: GantryUrdfConfig | None = None,
    *,
    joint_stiffness: float = 8000.0,
    joint_damping: float = 400.0,
) -> str:
    """Import the derived URDF and return the generated USD file path.

    ``fix_base=True`` pins the URDF's root link -- now ``rail_base`` rather than
    ``base_link`` -- so the carriage is the anchored base and the whole robot
    hangs off the rail DOF beneath it.

    Deliberately no ``link_density``: that override exists to dodge a Newton
    inertia crash, and this path is PhysX-only, where the asset's authored
    SolidWorks inertias already run fine. The stiffness/damping here are only a
    floor -- ``rebot_vr_teleop`` re-authors per-joint gains at startup.
    """
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

    config = config or GantryUrdfConfig()
    urdf_path = build_gantry_urdf(config)
    usd_dir = derived_usd_dir(config)
    # The importer never overwrites: pointed at a directory that already holds a
    # previous import it writes reBot_B601_Gantry_1, _2, ... So reuse a cached
    # import when it is newer than the URDF, and otherwise clear the directory
    # first -- without this every launch both re-imports and leaks a directory.
    cached = usd_dir / "reBot_B601_Gantry" / "reBot_B601_Gantry.usda"
    if cached.is_file() and cached.stat().st_mtime >= urdf_path.stat().st_mtime:
        print(f"[gantry] reusing cached derived USD: {cached}", flush=True)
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
    print(f"[gantry] derived USD imported: {usd_file_path}", flush=True)
    return usd_file_path
