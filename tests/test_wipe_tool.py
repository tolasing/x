"""Pure-Python cover for the compliant wipe pad.

Mirrors `tests/test_kitchen_props.py`: no Isaac Sim, no `pxr`, and the mesh
helpers are the same divergence-theorem checks the thali lathe is held to.
"""

import math
import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from overhang_rail import COUNTER_TOP_Z  # noqa: E402
from wipe_tool import (  # noqa: E402
    GRIPPER_HOUSING_HALF_HEIGHT_M,
    SPONGE_JOINT_NAME,
    SPONGE_LINK_NAME,
    TOOL_LINK_NAME,
    ContactState,
    SpongeConfig,
    classify_contact,
    commanded_tool_height,
    contact_frame,
    press_force_from_compression,
    sponge_joint_element,
    sponge_link_element,
    sponge_visual_mesh,
)

# Restated from rebot_vr_teleop, which builds a SimulationApp at import time.
GRIPPER_USABLE_OPENING_M = 0.10


def _mesh_edges(counts, indices):
    edges = []
    cursor = 0
    for count in counts:
        face = indices[cursor : cursor + count]
        cursor += count
        edges.extend((face[i], face[(i + 1) % count]) for i in range(count))
    return edges


def _signed_volume(points, counts, indices):
    total = 0.0
    cursor = 0
    for count in counts:
        face = indices[cursor : cursor + count]
        cursor += count
        origin = points[face[0]]
        for corner in range(1, count - 1):
            first, second = points[face[corner]], points[face[corner + 1]]
            cross = (
                first[1] * second[2] - first[2] * second[1],
                first[2] * second[0] - first[0] * second[2],
                first[0] * second[1] - first[1] * second[0],
            )
            total += origin[0] * cross[0] + origin[1] * cross[1] + origin[2] * cross[2]
    return total / 6.0


# --- mesh ---------------------------------------------------------------------


def test_mesh_is_watertight():
    """Every directed edge appears exactly once in each direction."""
    points, counts, indices = sponge_visual_mesh(SpongeConfig())
    edges = _mesh_edges(counts, indices)
    assert len(edges) == len(set(edges)), "a directed edge is repeated"
    for a, b in edges:
        assert (b, a) in set(edges), f"edge {(a, b)} has no opposite twin"


def test_mesh_winds_outward():
    config = SpongeConfig()
    points, counts, indices = sponge_visual_mesh(config)
    volume = _signed_volume(points, counts, indices)
    assert volume > 0.0, "inward winding"
    box = config.length * config.width * config.thickness
    assert 0.85 * box < volume < box, "a chamfered box is a little under the full box"


def test_mesh_has_no_degenerate_or_duplicate_points():
    points, counts, indices = sponge_visual_mesh(SpongeConfig())
    assert len(set(points)) == len(points)
    assert all(count >= 3 for count in counts)
    assert len(indices) == sum(counts)
    assert set(indices) == set(range(len(points)))


def test_mesh_bounds_match_the_config():
    config = SpongeConfig()
    points, _, _ = sponge_visual_mesh(config)
    xs, ys, zs = (sorted(p[i] for p in points) for i in range(3))
    assert xs[0] == pytest.approx(-config.half_length)
    assert xs[-1] == pytest.approx(config.half_length)
    assert ys[0] == pytest.approx(-config.half_width)
    assert ys[-1] == pytest.approx(config.half_width)
    assert zs[0] == pytest.approx(-0.5 * config.thickness)
    assert zs[-1] == pytest.approx(0.5 * config.thickness)


def test_the_chamfer_is_on_the_contact_face_only():
    """The bevel exists to stop a sharp lip catching; the mounting face keeps its corners."""
    config = SpongeConfig()
    points, _, _ = sponge_visual_mesh(config)
    bottom = [p for p in points if p[2] == pytest.approx(-0.5 * config.thickness)]
    top = [p for p in points if p[2] == pytest.approx(0.5 * config.thickness)]
    assert max(abs(p[0]) for p in bottom) == pytest.approx(config.half_length - config.chamfer)
    assert max(abs(p[0]) for p in top) == pytest.approx(config.half_length)


# --- geometry -----------------------------------------------------------------


def test_stack_height_and_joint_origin_are_consistent():
    config = SpongeConfig()
    assert config.stack_height == pytest.approx(config.mount_standoff + config.thickness)
    # The joint sits at the pad's centre, half a thickness above the contact face.
    assert config.joint_origin_z == pytest.approx(-(config.stack_height - 0.5 * config.thickness))


def test_commanded_tool_height_puts_the_face_at_the_counter_under_preload():
    config = SpongeConfig()
    z = commanded_tool_height(COUNTER_TOP_Z, config)
    # Face sits stack_height below the tool; commanding q_target deeper is the preload.
    assert z - config.stack_height == pytest.approx(COUNTER_TOP_Z - config.q_target)
    assert z == pytest.approx(1.0321)


def test_zero_preload_puts_the_face_exactly_on_the_counter():
    config = SpongeConfig()
    z = commanded_tool_height(COUNTER_TOP_Z, config, preload=0.0)
    assert z - config.stack_height == pytest.approx(COUNTER_TOP_Z)


def test_the_pad_clears_the_gripper_housing():
    """Measured: gripper_link's collision mesh spans local z within +-0.0385."""
    config = SpongeConfig()
    assert config.mount_standoff > GRIPPER_HOUSING_HALF_HEIGHT_M
    assert config.mount_standoff - GRIPPER_HOUSING_HALF_HEIGHT_M >= 0.010


def test_the_pad_would_fit_the_gripper_for_a_later_grasped_variant():
    """Phase 2 grasps the pad instead of bolting it on; the width is the jaw span."""
    config = SpongeConfig()
    assert config.width < GRIPPER_USABLE_OPENING_M
    assert GRIPPER_USABLE_OPENING_M - config.width >= 0.02


def test_gripper_opening_matches_the_teleop_module():
    source = (Path(__file__).resolve().parent.parent / "scripts" / "rebot_vr_teleop.py").read_text()
    assert f"GRIPPER_USABLE_OPENING_M = {GRIPPER_USABLE_OPENING_M}" in source


# --- the spring ---------------------------------------------------------------


def test_press_force_is_spring_plus_weight_and_monotonic():
    config = SpongeConfig()
    assert press_force_from_compression(config.q_target, config) == pytest.approx(
        config.stiffness * config.q_target + config.mass * 9.81
    )
    forces = [press_force_from_compression(q, config) for q in (0.002, 0.006, 0.010, 0.018)]
    assert forces == sorted(forces)


def test_no_contact_force_off_the_surface():
    """Not a negative force: the pad is simply not touching."""
    config = SpongeConfig()
    assert press_force_from_compression(0.0, config) == 0.0
    assert press_force_from_compression(-0.005, config) == 0.0


def test_nominal_preload_is_a_sane_wiping_force():
    assert 4.0 < press_force_from_compression(SpongeConfig().q_target, SpongeConfig()) < 10.0


def test_travel_absorbs_the_measured_arm_droop():
    """The arm's steady-state gravity droop is ~10 mm and varies with configuration."""
    assert SpongeConfig().travel >= 2 * 0.010


def test_the_nominal_preload_sits_inside_the_wiping_band_not_on_its_edge():
    """A boundary at q_target makes the press indicator flicker at the target press.

    Caught end-to-end: two identical 10 mm presses reported LIGHT and WIPING,
    differing only by floating-point noise at the threshold.
    """
    config = SpongeConfig()
    assert config.q_wipe_min < config.q_target < config.q_warn
    for delta in (-1e-9, 0.0, 1e-9):
        assert classify_contact(config.q_target + delta, config) is ContactState.WIPING


@pytest.mark.parametrize(
    "compression,expected",
    [
        (0.0, ContactState.AIRBORNE),
        (0.0019, ContactState.AIRBORNE),
        (0.002, ContactState.LIGHT),
        (0.0059, ContactState.LIGHT),
        (0.006, ContactState.WIPING),
        (0.0199, ContactState.WIPING),
        (0.020, ContactState.HARD),
        (0.0249, ContactState.HARD),
        (0.025, ContactState.BOTTOMED),
        (0.030, ContactState.BOTTOMED),
    ],
)
def test_contact_state_boundaries(compression, expected):
    assert classify_contact(compression, SpongeConfig()) is expected


# --- contact frame ------------------------------------------------------------


def test_contact_frame_at_identity_points_the_face_down():
    config = SpongeConfig()
    identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    centre, u, v, n = contact_frame((0.0, 0.0, 1.0), identity, config)
    assert n == pytest.approx((0.0, 0.0, -1.0))
    assert u == pytest.approx((1.0, 0.0, 0.0))
    assert v == pytest.approx((0.0, 1.0, 0.0))
    assert centre == pytest.approx((0.0, 0.0, 1.0 - 0.5 * config.thickness))


def test_contact_frame_follows_a_yaw():
    """At 90 degrees the length axis runs along world Y -- the counter's long axis."""
    config = SpongeConfig()
    yaw90 = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    _, u, v, n = contact_frame((0.0, 0.0, 1.0), yaw90, config)
    assert u == pytest.approx((0.0, 1.0, 0.0))
    assert v == pytest.approx((-1.0, 0.0, 0.0))
    assert n == pytest.approx((0.0, 0.0, -1.0))


def test_contact_frame_offsets_along_the_face_normal_when_tilted():
    """A tilted pad's face centre moves off the axis, which the predicate relies on."""
    config = SpongeConfig()
    angle = math.radians(30.0)
    # Rotation about world X by `angle`.
    rotation = [
        [1.0, 0.0, 0.0],
        [0.0, math.cos(angle), -math.sin(angle)],
        [0.0, math.sin(angle), math.cos(angle)],
    ]
    centre, _, _, n = contact_frame((0.0, 0.0, 1.0), rotation, config)
    assert n[2] == pytest.approx(-math.cos(angle))
    assert centre[1] == pytest.approx(0.5 * config.thickness * math.sin(angle))


# --- config invariants --------------------------------------------------------


@pytest.mark.parametrize(
    "override",
    [
        {"length": 0.0},
        {"thickness": -0.01},
        {"mass": 0.0},
        {"travel": 0.0},
        {"chamfer": 0.0},
        {"chamfer": 0.04},
        {"q_contact_min": 0.0},
        {"q_target": 0.001},
        {"q_target": 0.006},
        {"q_target": 0.020},
        {"q_warn": 0.030},
        {"q_wipe_min": 0.001},
        {"mount_standoff": 0.040},
        {"damping": 1.0},
    ],
)
def test_bad_configs_are_rejected(override):
    with pytest.raises(ValueError):
        SpongeConfig(**override)


def test_a_valid_variation_is_accepted():
    assert replace(SpongeConfig(), length=0.150, stiffness=800.0, damping=20.0)


# --- URDF emitters ------------------------------------------------------------


def test_joint_element_is_a_prismatic_spring_on_the_press_axis():
    config = SpongeConfig()
    joint = sponge_joint_element(config)
    assert joint.get("name") == SPONGE_JOINT_NAME
    assert joint.get("type") == "prismatic"
    assert joint.find("parent").get("link") == TOOL_LINK_NAME
    assert joint.find("child").get("link") == SPONGE_LINK_NAME
    # +q is compression toward the wrist, so the axis is local +Z.
    assert joint.find("axis").get("xyz") == "0 0 1"
    assert float(joint.find("limit").get("lower")) == 0.0
    assert float(joint.find("limit").get("upper")) == pytest.approx(config.travel)
    assert float(joint.find("origin").get("xyz").split()[2]) == pytest.approx(config.joint_origin_z)


def test_joint_hangs_the_pad_below_the_tool():
    assert float(sponge_joint_element(SpongeConfig()).find("origin").get("xyz").split()[2]) < 0.0


def test_link_element_carries_explicit_box_inertia():
    config = SpongeConfig()
    link = sponge_link_element(config)
    assert link.get("name") == SPONGE_LINK_NAME
    inertial = link.find("inertial")
    assert float(inertial.find("mass").get("value")) == pytest.approx(config.mass)
    inertia = inertial.find("inertia")
    factor = config.mass / 12.0
    assert float(inertia.get("ixx")) == pytest.approx(factor * (config.width**2 + config.thickness**2))
    assert float(inertia.get("izz")) == pytest.approx(factor * (config.length**2 + config.width**2))
    for off_diagonal in ("ixy", "ixz", "iyz"):
        assert float(inertia.get(off_diagonal)) == 0.0


def test_collider_is_a_box_inset_by_the_chamfer():
    config = SpongeConfig()
    link = sponge_link_element(config)
    size = [float(v) for v in link.find("collision").find("geometry").find("box").get("size").split()]
    assert size[0] == pytest.approx(2 * (config.half_length - config.chamfer))
    assert size[1] == pytest.approx(2 * (config.half_width - config.chamfer))
    visual = [float(v) for v in link.find("visual").find("geometry").find("box").get("size").split()]
    assert visual[0] == pytest.approx(config.length)
    assert all(c <= v for c, v in zip(size, visual)), "collider must not exceed the visual"
