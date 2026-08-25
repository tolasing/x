import math
import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from kitchen_props import (  # noqa: E402
    COUNTER_FRONT_X,
    EXISTING_PROPS,
    SINK_X_RANGE,
    SINK_Y_RANGE,
    KitchenPropsConfig,
    MugConfig,
    PropPlacement,
    ThaliConfig,
    revolve_profile,
    thali_profile,
    unreachable_placements,
)
from overhang_rail import COUNTER_BACK_X, COUNTER_HALF_LENGTH_Y, OverhangConfig  # noqa: E402

# rebot_vr_teleop cannot be imported here (it builds a SimulationApp at import
# time), so the two gripper numbers this module reasons against are restated.
# They are asserted to still match in test_gripper_numbers_match_the_teleop_module.
GRIPPER_USABLE_OPENING_M = 0.10
GRIPPER_CLOSED_POSITION = 0.002


def _mesh_edges(counts: list[int], indices: list[int]) -> list[tuple[int, int]]:
    """Every directed edge of every face, in winding order."""
    edges: list[tuple[int, int]] = []
    cursor = 0
    for count in counts:
        face = indices[cursor : cursor + count]
        cursor += count
        edges.extend((face[i], face[(i + 1) % count]) for i in range(count))
    return edges


def _signed_volume(points: list[tuple[float, float, float]], counts: list[int], indices: list[int]) -> float:
    """Divergence-theorem volume. Positive iff the winding puts normals outward."""
    total = 0.0
    cursor = 0
    for count in counts:
        face = indices[cursor : cursor + count]
        cursor += count
        origin = points[face[0]]
        for corner in range(1, count - 1):
            first = points[face[corner]]
            second = points[face[corner + 1]]
            cross = (
                first[1] * second[2] - first[2] * second[1],
                first[2] * second[0] - first[0] * second[2],
                first[0] * second[1] - first[1] * second[0],
            )
            total += origin[0] * cross[0] + origin[1] * cross[1] + origin[2] * cross[2]
    return total / 6.0


def _face_areas(points: list[tuple[float, float, float]], counts: list[int], indices: list[int]) -> list[float]:
    areas: list[float] = []
    cursor = 0
    for count in counts:
        face = indices[cursor : cursor + count]
        cursor += count
        origin = points[face[0]]
        area = 0.0
        for corner in range(1, count - 1):
            first = points[face[corner]]
            second = points[face[corner + 1]]
            a = tuple(first[i] - origin[i] for i in range(3))
            b = tuple(second[i] - origin[i] for i in range(3))
            cross = (
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            )
            area += 0.5 * math.sqrt(sum(component**2 for component in cross))
        areas.append(area)
    return areas


# --- profile -----------------------------------------------------------------


def test_profile_starts_and_ends_on_the_axis():
    profile = thali_profile(ThaliConfig())
    assert profile[0][0] == pytest.approx(0.0)
    assert profile[-1][0] == pytest.approx(0.0)
    assert all(radius > 0.0 for radius, _ in profile[1:-1])


def test_profile_spans_the_configured_diameter_and_depth():
    config = ThaliConfig()
    profile = thali_profile(config)
    assert max(radius for radius, _ in profile) == pytest.approx(config.radius)
    assert max(height for _, height in profile) == pytest.approx(config.depth)
    assert min(height for _, height in profile) == pytest.approx(0.0)


def test_profile_encloses_the_rim_lip():
    """The widest outer point and the widest inner point differ by rim_width."""
    config = ThaliConfig()
    profile = thali_profile(config)
    at_rim = sorted(radius for radius, height in profile if height == pytest.approx(config.depth))
    assert len(at_rim) == 2
    assert at_rim[1] - at_rim[0] == pytest.approx(config.rim_width)


def test_profile_floor_sits_one_wall_thickness_above_the_foot():
    config = ThaliConfig()
    profile = thali_profile(config)
    assert profile[-1][1] == pytest.approx(config.wall_thickness)


# --- revolve -----------------------------------------------------------------


def test_revolved_mesh_is_watertight():
    """Every edge shared by exactly two faces, traversed once in each direction.

    This is the property the thali's collider actually depends on: an SDF collider
    is a signed inside/outside field, which an open shell leaves undefined.
    """
    config = ThaliConfig()
    points, counts, indices = revolve_profile(thali_profile(config), config.segments)
    edges = _mesh_edges(counts, indices)
    assert len(set(edges)) == len(edges), "an edge is traversed twice in the same direction"
    for start, end in edges:
        assert (end, start) in set(edges), f"edge {(start, end)} has no opposing twin"


def test_revolved_mesh_has_no_degenerate_faces():
    config = ThaliConfig()
    points, counts, indices = revolve_profile(thali_profile(config), config.segments)
    assert min(_face_areas(points, counts, indices)) > 1e-12


def test_revolved_mesh_winding_points_normals_outward():
    config = ThaliConfig()
    points, counts, indices = revolve_profile(thali_profile(config), config.segments)
    assert _signed_volume(points, counts, indices) > 0.0


def test_revolved_vertex_count_welds_the_poles():
    config = ThaliConfig()
    profile = thali_profile(config)
    points, _, _ = revolve_profile(profile, config.segments)
    assert len(points) == (len(profile) - 2) * config.segments + 2


def test_revolved_bounds_match_the_config():
    config = ThaliConfig()
    points, _, _ = revolve_profile(thali_profile(config), config.segments)
    assert max(abs(point[0]) for point in points) == pytest.approx(config.radius)
    assert max(abs(point[1]) for point in points) == pytest.approx(config.radius, abs=1e-6)
    assert min(point[2] for point in points) == pytest.approx(0.0)
    assert max(point[2] for point in points) == pytest.approx(config.depth)


def test_revolve_rejects_a_profile_that_leaves_the_axis_open():
    with pytest.raises(ValueError, match="axis of revolution"):
        revolve_profile([(0.1, 0.0), (0.2, 0.1), (0.0, 0.2)], 16)


def test_revolve_rejects_an_interior_point_on_the_axis():
    with pytest.raises(ValueError, match="Only the first and last"):
        revolve_profile([(0.0, 0.0), (0.0, 0.05), (0.2, 0.1), (0.0, 0.2)], 16)


def test_revolve_rejects_too_few_segments():
    with pytest.raises(ValueError, match="at least 3 segments"):
        revolve_profile(thali_profile(ThaliConfig()), 2)


# --- gripper reality check ----------------------------------------------------


def test_a_thali_is_too_wide_to_grasp_across_its_diameter():
    """Documented on purpose: a thali is a rim-grasp or push target, never a pick.

    The gripper's usable opening is 0.10 m, measured; the thali is 0.28 m across.
    """
    assert ThaliConfig().diameter > GRIPPER_USABLE_OPENING_M


def test_the_thali_rim_is_thick_enough_for_the_fingers_to_pinch():
    """The fingers stop 0.002 m short of closure, so a thinner lip would slip out."""
    assert ThaliConfig().wall_thickness > GRIPPER_CLOSED_POSITION


def test_gripper_numbers_match_the_teleop_module():
    """rebot_vr_teleop cannot be imported here, so guard the restated constants."""
    source = (Path(__file__).resolve().parent.parent / "scripts" / "rebot_vr_teleop.py").read_text()
    assert f"GRIPPER_USABLE_OPENING_M = {GRIPPER_USABLE_OPENING_M}" in source
    vr_math = (Path(__file__).resolve().parent.parent / "scripts" / "vr_teleop_math.py").read_text()
    assert f"closed_position: float = {GRIPPER_CLOSED_POSITION}" in vr_math


# --- config invariants --------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"diameter": 0.0}, "must be positive"),
        ({"depth": -0.01}, "must be positive"),
        ({"mass": 0.0}, "mass must be positive"),
        ({"foot_diameter": 0.280}, "foot diameter"),
        ({"rim_width": 0.20}, "rim width"),
        ({"wall_thickness": 0.030}, "wall thickness"),
        ({"wall_thickness": 0.076, "depth": 0.30}, "no inner floor"),
        ({"segments": 4}, "at least 8 segments"),
        ({"wall_samples": 1}, "at least 2 profile samples"),
        ({"wall_curve": 0.0}, "curve exponent"),
    ],
)
def test_thali_config_rejects_impossible_geometry(overrides, match):
    with pytest.raises(ValueError, match=match):
        replace(ThaliConfig(), **overrides)


def test_default_thali_config_is_valid():
    ThaliConfig()


# --- placement invariants -----------------------------------------------------


def test_default_placements_are_valid():
    KitchenPropsConfig()


def test_every_default_placement_sits_on_the_counter_and_off_the_sink():
    config = KitchenPropsConfig()
    for placement in list(config.thali_placements) + list(config.mug_placements):
        radius = placement.footprint_radius
        assert placement.x - radius >= COUNTER_BACK_X
        assert placement.x + radius <= COUNTER_FRONT_X
        assert abs(placement.y) + radius <= COUNTER_HALF_LENGTH_Y
        clears_sink = (
            placement.x - radius >= SINK_X_RANGE[1]
            or placement.x + radius <= SINK_X_RANGE[0]
            or placement.y - radius >= SINK_Y_RANGE[1]
            or placement.y + radius <= SINK_Y_RANGE[0]
        )
        assert clears_sink, f"{placement.name} sits over the sink"


def test_default_placements_clear_the_existing_bowl_and_onion():
    config = KitchenPropsConfig()
    for placement in list(config.thali_placements) + list(config.mug_placements):
        for existing in EXISTING_PROPS:
            gap = math.hypot(placement.x - existing.x, placement.y - existing.y)
            assert gap >= placement.footprint_radius + existing.footprint_radius


def test_default_placements_are_within_the_rails_travel():
    """The rail is the only axis with real freedom at mount_z=1.80, so the props
    have to live inside its travel to be reachable at all."""
    config = KitchenPropsConfig()
    assert config.rail_travel == pytest.approx(OverhangConfig().travel)
    assert unreachable_placements(config) == []


# A known-good partner, so each case below varies only the placement under test.
_GOOD_THALI = PropPlacement("ThaliB", 0.02, -0.95, 0.140)
_GOOD_MUG = PropPlacement("MugBrown", 0.02, -1.20, 0.0604)


@pytest.mark.parametrize(
    ("placement", "match"),
    [
        (PropPlacement("A", 0.30, 0.80, 0.140), "overhangs the counter"),
        (PropPlacement("A", 0.02, 1.45, 0.140), "overhangs the counter"),
        (PropPlacement("A", 0.02, -0.30, 0.140), "sink cutout"),
        (PropPlacement("A", 0.02, -0.85, 0.140), "overlaps ThaliB"),
    ],
)
def test_a_bad_thali_placement_is_rejected(placement, match):
    with pytest.raises(ValueError, match=match):
        KitchenPropsConfig(thali_placements=(placement, _GOOD_THALI))


def test_a_prop_on_top_of_the_existing_onion_is_rejected():
    """A mug-sized footprint just north of the onion: close enough to clash with it,
    far enough that the bowl is not what trips first."""
    crowding_onion = PropPlacement("MugRed", 0.1408, 0.55, 0.0604)
    with pytest.raises(ValueError, match="overlaps onion"):
        KitchenPropsConfig(mug_placements=(crowding_onion, _GOOD_MUG))


def test_duplicate_prop_names_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        KitchenPropsConfig(mug_placements=(PropPlacement("ThaliA", 0.02, 1.05, 0.0604), _GOOD_MUG))


def test_a_prop_outside_the_rail_travel_is_flagged_but_not_an_error():
    config = KitchenPropsConfig(rail_travel=0.5)
    assert set(unreachable_placements(config)) == {"ThaliA", "ThaliB", "MugRed", "MugBrown"}


def test_mug_count_must_match_placement_count():
    with pytest.raises(ValueError, match="exactly one placement"):
        KitchenPropsConfig(mugs=(MugConfig(name="Only", tint=(1.0, 0.0, 0.0)),))


def test_the_two_mugs_are_red_and_brown_and_distinguishable():
    red, brown = KitchenPropsConfig().mugs
    assert red.tint[0] > red.tint[1] and red.tint[0] > red.tint[2], "the red mug must be dominated by red"
    assert brown.tint[0] > brown.tint[1] > brown.tint[2], "the brown mug must fall off through green to blue"
    assert red.tint != brown.tint
