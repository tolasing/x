"""Checks on the Arctos URDF repair.

Pure Python with no Isaac Sim in the process, the same rule every other module in
``tests/`` follows. The repair is where the bugs will be -- it rewrites masses,
joint types and mesh paths on a file this repo does not own -- so each of the four
upstream defects ``arctos_robot`` fixes has a test that fails if the fix is undone.
"""

from __future__ import annotations

import math
import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from arctos_asset import SOURCE_BROKEN_URDF, SOURCE_MESH_DIR, SOURCE_XACRO  # noqa: E402
from arctos_robot import (  # noqa: E402
    ARM_JOINT_NAMES,
    _check_materials_are_defined,
    BASE_LINK_NAME,
    EXPECTED_JOINT_COUNT,
    EXPECTED_LINK_COUNT,
    JAW_JOINT_NAMES,
    TOOL_LINK_NAME,
    XACRO_NAMESPACE,
    ArctosUrdfConfig,
    build_arctos_urdf,
    crease_normals,
    measured_total_mass,
)

requires_upstream = pytest.mark.skipif(
    not SOURCE_XACRO.is_file(),
    reason="upstream Arctos checkout absent; run scripts/arctos_asset.py first",
)


@pytest.fixture(scope="module")
def derived_root() -> ElementTree.Element:
    return ElementTree.parse(build_arctos_urdf(ArctosUrdfConfig())).getroot()


# --- the config guards its own inputs ---------------------------------------


def test_config_rejects_unknown_joint() -> None:
    limits = dict(ArctosUrdfConfig().joint_limits_deg)
    limits["joint7"] = 90.0
    with pytest.raises(ValueError, match="unknown joints"):
        ArctosUrdfConfig(joint_limits_deg=limits)


def test_config_rejects_missing_joint() -> None:
    limits = dict(ArctosUrdfConfig().joint_limits_deg)
    del limits["joint3"]
    with pytest.raises(ValueError, match="missing"):
        ArctosUrdfConfig(joint_limits_deg=limits)


@pytest.mark.parametrize("degrees", [0.0, -30.0, 400.0])
def test_config_rejects_implausible_limit(degrees: float) -> None:
    limits = dict(ArctosUrdfConfig().joint_limits_deg)
    limits["joint2"] = degrees
    with pytest.raises(ValueError, match="not in"):
        ArctosUrdfConfig(joint_limits_deg=limits)


def test_config_rejects_zero_target_mass() -> None:
    with pytest.raises(ValueError, match="target_total_mass_kg"):
        ArctosUrdfConfig(target_total_mass_kg=0.0)


# --- defect 1: the flattened upstream URDF is not valid XML ------------------


@requires_upstream
def test_upstream_flattened_urdf_still_fails_to_parse() -> None:
    """Regression guard on the decision to build from the xacro instead.

    ``arctos.urdf`` is two concatenated XML documents. If a future upstream ever
    fixes it this test fails loudly and the choice can be revisited deliberately
    -- which is the point. It must never be quietly switched back while broken.
    """
    assert SOURCE_BROKEN_URDF.is_file()
    with pytest.raises(ElementTree.ParseError):
        ElementTree.parse(SOURCE_BROKEN_URDF)


# --- defect 2: xacro includes, and duplicated definitions --------------------


@requires_upstream
def test_no_xacro_elements_survive(derived_root: ElementTree.Element) -> None:
    namespaced = [
        element.tag
        for element in derived_root.iter()
        if isinstance(element.tag, str) and element.tag.startswith("{")
    ]
    assert namespaced == []
    assert XACRO_NAMESPACE not in ElementTree.tostring(derived_root, encoding="unicode")


@requires_upstream
def test_every_link_and_joint_appears_exactly_once(derived_root: ElementTree.Element) -> None:
    links = [link.get("name") for link in derived_root.findall("link")]
    joints = [joint.get("name") for joint in derived_root.findall("joint")]
    assert len(links) == EXPECTED_LINK_COUNT == len(set(links))
    assert len(joints) == EXPECTED_JOINT_COUNT == len(set(joints))
    assert BASE_LINK_NAME in links
    assert TOOL_LINK_NAME in links


@requires_upstream
def test_derived_urdf_reparses_as_one_document() -> None:
    """The specific thing upstream's flattened file gets wrong."""
    text = build_arctos_urdf(ArctosUrdfConfig()).read_text()
    assert text.count("<robot") == 1
    assert text.count("</robot>") == 1
    assert ElementTree.fromstring(text).tag == "robot"


# --- defect 3: continuous joints break PinocchioArmIK's q indexing -----------


@requires_upstream
def test_no_continuous_joints_remain(derived_root: ElementTree.Element) -> None:
    continuous = [j.get("name") for j in derived_root.iter("joint") if j.get("type") == "continuous"]
    assert continuous == []


@requires_upstream
def test_arm_joints_are_revolute_with_finite_symmetric_limits(
    derived_root: ElementTree.Element,
) -> None:
    config = ArctosUrdfConfig()
    for name in ARM_JOINT_NAMES:
        joint = derived_root.find(f"./joint[@name='{name}']")
        assert joint is not None, name
        assert joint.get("type") == "revolute", name
        limits = joint.findall("limit")
        assert len(limits) == 1, f"{name} should carry exactly one <limit>"
        lower = float(limits[0].get("lower"))
        upper = float(limits[0].get("upper"))
        assert math.isfinite(lower) and math.isfinite(upper)
        assert lower == pytest.approx(-config.limit_rad(name))
        assert upper == pytest.approx(config.limit_rad(name))
        assert float(limits[0].get("effort")) == pytest.approx(config.effort)
        assert float(limits[0].get("velocity")) == pytest.approx(config.max_velocity)


@requires_upstream
def test_jaw_joints_keep_their_upstream_prismatic_limits(
    derived_root: ElementTree.Element,
) -> None:
    """The jaws already had limits; the repair must not touch them.

    0.015 m per jaw is 30 mm of total opening, which is the number that decides
    whether this gripper can hold the cable's 45 mm connector boot.
    """
    for name in JAW_JOINT_NAMES:
        joint = derived_root.find(f"./joint[@name='{name}']")
        assert joint is not None, name
        assert joint.get("type") == "prismatic", name
        limit = joint.find("limit")
        assert float(limit.get("lower")) == pytest.approx(0.0)
        assert float(limit.get("upper")) == pytest.approx(0.015)


# --- defect 4: the SolidWorks density error ---------------------------------


@requires_upstream
def test_masses_scale_to_the_configured_total(derived_root: ElementTree.Element) -> None:
    config = ArctosUrdfConfig()
    assert measured_total_mass(derived_root) == pytest.approx(config.target_total_mass_kg)


@requires_upstream
def test_upstream_total_mass_is_the_number_the_docstring_claims() -> None:
    """Pin the 38.60 kg figure the correction factor is derived from."""
    upstream = ElementTree.parse(SOURCE_XACRO).getroot()
    assert measured_total_mass(upstream) == pytest.approx(38.60, abs=0.01)


@requires_upstream
def test_inertia_scales_by_the_same_factor_as_mass(derived_root: ElementTree.Element) -> None:
    """Mass and inertia must move together, or the arm gets the wrong dynamics.

    A uniform density error scales both identically; scaling only mass would leave
    every link with roughly four times the rotational inertia it should have.
    """
    upstream = ElementTree.parse(SOURCE_XACRO).getroot()
    factor = ArctosUrdfConfig().target_total_mass_kg / measured_total_mass(upstream)

    for link in derived_root.findall("link"):
        name = link.get("name")
        source = upstream.find(f"./link[@name='{name}']/inertial/inertia")
        derived = link.find("./inertial/inertia")
        assert source is not None and derived is not None, name
        for moment in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"):
            assert float(derived.get(moment)) == pytest.approx(
                float(source.get(moment)) * factor, abs=1e-12
            ), f"{name}.{moment}"


@requires_upstream
def test_centres_of_mass_are_untouched(derived_root: ElementTree.Element) -> None:
    """The geometry was never wrong -- only the density was."""
    upstream = ElementTree.parse(SOURCE_XACRO).getroot()
    for link in derived_root.findall("link"):
        name = link.get("name")
        source = upstream.find(f"./link[@name='{name}']/inertial/origin")
        derived = link.find("./inertial/origin")
        assert derived.get("xyz") == source.get("xyz"), name


# --- mesh resolution ---------------------------------------------------------


@requires_upstream
def test_every_mesh_uri_is_rewritten_to_an_existing_file(
    derived_root: ElementTree.Element,
) -> None:
    meshes = list(derived_root.iter("mesh"))
    assert meshes, "the derived URDF references no meshes at all"
    for mesh in meshes:
        filename = mesh.get("filename")
        assert not filename.startswith("package://"), filename
        path = Path(filename)
        assert path.is_absolute(), filename
        assert path.is_file(), filename
        assert path.parent == SOURCE_MESH_DIR


@requires_upstream
def test_mesh_scale_is_preserved(derived_root: ElementTree.Element) -> None:
    """Upstream authors its STLs in millimetres; the 0.001 scale must survive."""
    for mesh in derived_root.iter("mesh"):
        assert mesh.get("scale") == "0.001 0.001 0.001"


# --- shading normals ---------------------------------------------------------
#
# The STL converter authors none at all, so Hydra falls back to smooth
# vertex-averaged normals and the arm renders soft and waxy. These cover the
# replacement, which is pure numpy and needs no USD.


def _unit_cube() -> tuple[np.ndarray, np.ndarray]:
    """A cube wound outward, each face split into two coplanar triangles."""
    points = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
         [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
        dtype=float,
    )
    faces = np.array(
        [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
         [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
         [1, 2, 6], [1, 6, 5], [0, 4, 7], [0, 7, 3]],
        dtype=int,
    )
    return points, faces


def _cylinder(segments: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """An open barrel, finely enough tessellated that it should shade smooth."""
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    circle = np.c_[np.cos(angles), np.sin(angles)]
    points = np.vstack([np.c_[circle, np.zeros(segments)], np.c_[circle, np.ones(segments)]])
    faces = []
    for i in range(segments):
        j = (i + 1) % segments
        faces += [[i, j, segments + i], [j, segments + j, segments + i]]
    return points, np.array(faces, dtype=int)


def _flat_shaded(normals: np.ndarray) -> np.ndarray:
    """Per face: do all three corners share one normal (i.e. is it flat-shaded)?"""
    return np.all(
        np.isclose(normals[:, 0], normals[:, 1]) & np.isclose(normals[:, 1], normals[:, 2]),
        axis=1,
    )


def test_normals_are_three_per_face_unit_length_and_finite() -> None:
    points, faces = _unit_cube()
    normals = crease_normals(points, faces)
    assert normals.shape == (len(faces), 3, 3)
    assert np.isfinite(normals).all()
    assert np.allclose(np.linalg.norm(normals, axis=2), 1.0)


def test_a_cube_is_entirely_flat_shaded() -> None:
    """The regression guard on angle weighting.

    Area weighting double-counts a flat face split into two triangles -- every
    quadrilateral in a CAD export -- which pulls the averaged normal to within 35
    degrees of that face and smooths the corner inside a 40 degree crease angle.
    That rendered the cube with rounded edges and was the original bug here.
    """
    points, faces = _unit_cube()
    assert _flat_shaded(crease_normals(points, faces)).all()


def test_cube_corner_normals_are_the_face_normals() -> None:
    points, faces = _unit_cube()
    normals = crease_normals(points, faces)
    for face, corners in zip(faces, normals):
        expected = np.cross(points[face[1]] - points[face[0]], points[face[2]] - points[face[0]])
        expected /= np.linalg.norm(expected)
        assert np.allclose(corners, expected, atol=1e-6)


def test_a_fine_cylinder_barrel_is_entirely_smooth() -> None:
    """The other half of the trade: flat-shading everything would facet this."""
    points, faces = _cylinder()
    assert not _flat_shaded(crease_normals(points, faces)).any()


def test_cylinder_normals_point_radially_outward() -> None:
    points, faces = _cylinder()
    normals = crease_normals(points, faces)
    for face, corners in zip(faces, normals):
        for index, normal in zip(face, corners):
            radial = np.array([points[index][0], points[index][1], 0.0])
            assert np.dot(normal, radial) > 0.9


def test_a_coarse_barrel_creases_but_a_fine_one_does_not() -> None:
    """The crease angle has to actually depend on the geometry.

    Four segments is a square tube -- 90 degree dihedrals, so the averaged normal
    sits 45 degrees off each face, past the default threshold, and every edge is
    hard. Sixty-four segments is a cylinder and every edge is smooth. Note the
    threshold is on the corner-to-face angle, roughly *half* the dihedral, so a
    40 degree setting creases at about 80 degrees between faces.
    """
    assert _flat_shaded(crease_normals(*_cylinder(segments=4))).all()
    assert not _flat_shaded(crease_normals(*_cylinder(segments=64))).any()


def test_crease_angle_is_honoured() -> None:
    points, faces = _cylinder(segments=12)
    assert _flat_shaded(crease_normals(points, faces, crease_degrees=5.0)).all()
    assert not _flat_shaded(crease_normals(points, faces, crease_degrees=175.0)).any()


def test_degenerate_triangles_do_not_produce_nan() -> None:
    """A zero-area facet has no normal of its own, and must not poison its vertices."""
    points = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0]], dtype=float)
    faces = np.array([[0, 1, 2], [0, 1, 3]], dtype=int)  # first is collinear
    normals = crease_normals(points, faces)
    assert np.isfinite(normals).all()
    assert np.allclose(np.linalg.norm(normals, axis=2), 1.0)


@pytest.mark.parametrize("degrees", [0.0, -10.0, 180.0, 200.0])
def test_invalid_crease_angle_is_rejected(degrees: float) -> None:
    points, faces = _unit_cube()
    with pytest.raises(ValueError, match="crease_degrees"):
        crease_normals(points, faces, crease_degrees=degrees)


def test_out_of_range_face_indices_are_rejected() -> None:
    points, _ = _unit_cube()
    with pytest.raises(ValueError, match="points that do not exist"):
        crease_normals(points, np.array([[0, 1, 99]]))


@pytest.mark.parametrize(
    "points, faces",
    [(np.zeros((4, 2)), np.array([[0, 1, 2]])), (np.zeros((4, 3)), np.array([[0, 1, 2, 3]]))],
)
def test_wrong_shapes_are_rejected(points: np.ndarray, faces: np.ndarray) -> None:
    with pytest.raises(ValueError, match="must be"):
        crease_normals(points, faces)


# --- materials ---------------------------------------------------------------
#
# materials.xacro holds the only definitions of the materials every <visual>
# references. Dropping that include as if it were the transmissions/Gazebo ones
# left ten dangling references, which the importer resolved to black and fully
# transparent with no error anywhere. These are the guards.


@requires_upstream
def test_every_referenced_material_is_defined(derived_root: ElementTree.Element) -> None:
    defined = {m.get("name") for m in derived_root.findall("material") if m.find("color") is not None}
    referenced = {
        m.get("name") for visual in derived_root.iter("visual") for m in visual.findall("material")
    }
    assert referenced, "no <visual> references a material at all"
    assert referenced <= defined


@requires_upstream
def test_defined_materials_are_opaque_and_not_black(derived_root: ElementTree.Element) -> None:
    """`opacity = 0` and `diffuseColor = (0,0,0)` is exactly what the bug produced."""
    materials = [m for m in derived_root.findall("material") if m.find("color") is not None]
    assert materials
    for material in materials:
        channels = [float(v) for v in material.find("color").get("rgba").split()]
        assert len(channels) == 4
        assert channels[3] == pytest.approx(1.0)
        assert max(channels[:3]) > 0.0


@requires_upstream
def test_transmissions_and_gazebo_tags_are_not_inlined(derived_root: ElementTree.Element) -> None:
    """Only materials.xacro is wanted; the other two includes are ROS wiring."""
    assert derived_root.findall("transmission") == []
    assert derived_root.findall("gazebo") == []


def test_a_dangling_material_reference_is_rejected() -> None:
    robot = ElementTree.fromstring(
        '<robot name="t"><link name="a"><visual>'
        '<material name="missing"/></visual></link></robot>'
    )
    with pytest.raises(RuntimeError, match="never defined"):
        _check_materials_are_defined(robot)


def test_a_fully_transparent_material_is_rejected() -> None:
    robot = ElementTree.fromstring(
        '<robot name="t"><material name="ghost"><color rgba="0.5 0.5 0.5 0.0"/></material>'
        '<link name="a"><visual><material name="ghost"/></visual></link></robot>'
    )
    with pytest.raises(RuntimeError, match="invisible"):
        _check_materials_are_defined(robot)


def test_a_malformed_rgba_is_rejected() -> None:
    robot = ElementTree.fromstring(
        '<robot name="t"><material name="bad"><color rgba="0.5 0.5 0.5"/></material>'
        '<link name="a"><visual><material name="bad"/></visual></link></robot>'
    )
    with pytest.raises(RuntimeError, match="4 channels"):
        _check_materials_are_defined(robot)
