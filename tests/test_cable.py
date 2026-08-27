"""Pure-Python cover for the cable.

`build_cable` needs a live USD stage and so is exercised by the headless scene
check, not here. Everything that decides the cable's *geometry* -- where each
segment goes, how long the chain is, whether it fits the jaws -- is pure, in the
same style `kitchen_props.py`'s lathe geometry was.
"""

import math
import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from cable import (  # noqa: E402
    GRIPPER_USABLE_OPENING_M,
    CableConfig,
    CableInfo,
    ConnectorConfig,
    connector_centers,
    quat_from_x_axis,
    segment_centers,
)


def _norm(v):
    return math.sqrt(sum(c * c for c in v))


def _dist(a, b):
    return _norm(tuple(a[i] - b[i] for i in range(3)))


# --- geometry -----------------------------------------------------------


def test_segment_spacing_overlaps_the_caps_by_one_radius():
    config = CableConfig()
    assert config.spacing == pytest.approx(config.segment_full_length - config.radius)
    # Consecutive capsules must overlap, or a bent cable beads apart.
    assert config.spacing < config.segment_full_length


def test_full_length_counts_both_caps():
    config = CableConfig()
    assert config.segment_full_length == pytest.approx(config.segment_length + 2 * config.radius)


def test_cable_length_is_the_chain_end_to_end():
    config = CableConfig()
    expected = (config.segment_count - 1) * config.spacing + config.segment_full_length
    assert config.length == pytest.approx(expected)


def test_segment_centres_are_evenly_spaced_along_the_direction():
    config = CableConfig()
    centers = segment_centers(config, (0.1, -0.25, 1.0), (0.0, 1.0, 0.0))
    assert len(centers) == config.segment_count
    for a, b in zip(centers, centers[1:]):
        assert _dist(a, b) == pytest.approx(config.spacing)
    # Laid along +Y, so X and Z never move.
    assert all(c[0] == pytest.approx(0.1) for c in centers)
    assert all(c[2] == pytest.approx(1.0) for c in centers)


def test_segment_centres_span_the_cable_minus_one_capsule():
    config = CableConfig()
    centers = segment_centers(config, (0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    span = _dist(centers[0], centers[-1])
    assert span == pytest.approx(config.length - config.segment_full_length)


def test_direction_is_normalised_not_scaled():
    config = CableConfig()
    unit = segment_centers(config, (0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    scaled = segment_centers(config, (0.0, 0.0, 0.0), (0.0, 17.0, 0.0))
    for a, b in zip(unit, scaled):
        assert a == pytest.approx(b)


def test_a_zero_direction_is_rejected():
    with pytest.raises(ValueError):
        segment_centers(CableConfig(), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))


def test_a_diagonal_run_still_spaces_correctly():
    config = CableConfig()
    centers = segment_centers(config, (0.0, 0.0, 1.0), (1.0, 1.0, 0.0))
    for a, b in zip(centers, centers[1:]):
        assert _dist(a, b) == pytest.approx(config.spacing)


# --- orientation --------------------------------------------------------


@pytest.mark.parametrize(
    "direction",
    [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 1.0, 0.0), (0.2, -0.7, 0.3)],
)
def test_quat_from_x_axis_is_a_unit_quaternion(direction):
    q = quat_from_x_axis(direction)
    assert _norm(q[1:]) ** 2 + q[0] ** 2 == pytest.approx(1.0)


@pytest.mark.parametrize(
    "direction",
    [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 1.0, 0.0), (0.2, -0.7, 0.3)],
)
def test_quat_from_x_axis_actually_takes_x_onto_the_direction(direction):
    w, x, y, z = quat_from_x_axis(direction)
    # Rotate (1,0,0) by the quaternion.
    rotated = (
        1 - 2 * (y * y + z * z),
        2 * (x * y + w * z),
        2 * (x * z - w * y),
    )
    n = _norm(direction)
    expected = tuple(c / n for c in direction)
    assert rotated == pytest.approx(expected, abs=1e-9)


def test_x_aligned_direction_is_the_identity_rotation():
    assert quat_from_x_axis((1.0, 0.0, 0.0)) == pytest.approx((1.0, 0.0, 0.0, 0.0))


def test_antiparallel_direction_still_flips_x():
    w, x, y, z = quat_from_x_axis((-1.0, 0.0, 0.0))
    rotated_x = 1 - 2 * (y * y + z * z)
    assert rotated_x == pytest.approx(-1.0)


def test_quat_from_zero_direction_is_rejected():
    with pytest.raises(ValueError):
        quat_from_x_axis((0.0, 0.0, 0.0))


# --- connectors ---------------------------------------------------------


def test_connectors_butt_onto_each_end_of_the_chain():
    config = CableConfig()
    start, direction = (0.1, -0.25, 1.0), (0.0, 1.0, 0.0)
    segments = segment_centers(config, start, direction)
    ends = connector_centers(config, start, direction)
    assert len(ends) == 2
    # One before the first segment, one after the last, along the run.
    assert ends[0][1] < segments[0][1]
    assert ends[1][1] > segments[-1][1]
    # Symmetric about the chain's own midpoint.
    mid = 0.5 * (segments[0][1] + segments[-1][1])
    assert ends[0][1] - mid == pytest.approx(-(ends[1][1] - mid))


def test_no_connectors_when_the_config_has_none():
    config = CableConfig(connector=None)
    assert connector_centers(config, (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)) == []


def test_connector_butts_onto_its_segment_along_the_cable():
    """Measured along the run only -- the boot also stands up, see below."""
    config = CableConfig()
    start, direction = (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    segments = segment_centers(config, start, direction)
    ends = connector_centers(config, start, direction)
    along = abs(ends[0][1] - segments[0][1])
    touching = 0.5 * (config.segment_full_length + config.connector.length)
    assert along < touching  # butted in, not dangling


def test_the_connector_stands_on_the_bench_rather_than_lying_on_the_cable_axis():
    """Its centre sits at half its own height, not at the cable's radius.

    This is what puts material in the band the jaws can reach: the hand held
    flat fouls the bench at GRIPPER_BENCH_CLEARANCE_M.
    """
    from cable import GRIPPER_BENCH_CLEARANCE_M

    config = CableConfig()
    surface_z = 1.0
    start = (0.0, 0.0, surface_z + config.radius)
    ends = connector_centers(config, start, (0.0, 1.0, 0.0))
    for end in ends:
        assert end[2] - surface_z == pytest.approx(0.5 * config.connector.height)
    assert config.connector.grasp_height >= GRIPPER_BENCH_CLEARANCE_M
    assert config.connector.grasp_height < config.connector.height


def test_a_connector_that_would_tip_over_is_rejected():
    """80 mm on a 30 x 20 mm footprint was measured tipping before the arm arrived."""
    with pytest.raises(ValueError, match="tip over"):
        ConnectorConfig(length=0.030, width=0.020, height=0.080)


def test_a_grasp_band_under_the_gripper_floor_is_rejected():
    from cable import GRIPPER_BENCH_CLEARANCE_M

    with pytest.raises(ValueError, match="bench clearance"):
        ConnectorConfig(grasp_height=GRIPPER_BENCH_CLEARANCE_M - 0.005)


# --- the gripper fit, which is the whole point of the connector ----------


def test_the_cable_and_its_connector_both_fit_the_jaws():
    config = CableConfig()
    assert config.fits_gripper()
    assert config.diameter < GRIPPER_USABLE_OPENING_M
    assert config.connector.width < GRIPPER_USABLE_OPENING_M


def test_a_connector_wider_than_the_jaws_is_rejected_at_construction():
    with pytest.raises(ValueError, match="usable opening"):
        ConnectorConfig(width=GRIPPER_USABLE_OPENING_M + 0.01)


def test_a_cable_thicker_than_the_jaws_is_rejected_at_construction():
    with pytest.raises(ValueError, match="usable opening"):
        CableConfig(radius=GRIPPER_USABLE_OPENING_M, segment_length=0.5)


def test_fits_gripper_reports_false_for_a_narrower_gripper():
    config = CableConfig()
    assert not config.fits_gripper(usable_opening=config.connector.width * 0.5)


def test_the_usable_opening_matches_the_teleop_module():
    """The measured 0.10 m, not the nominal 0.14 m jaw separation.

    Restated in cable.py because rebot_vr_teleop needs a SimulationApp to
    import. This is the guard against the two copies drifting.
    """
    source = (Path(__file__).resolve().parent.parent / "scripts" / "rebot_vr_teleop.py").read_text()
    assert f"GRIPPER_USABLE_OPENING_M = {GRIPPER_USABLE_OPENING_M}" in source


# --- mass ---------------------------------------------------------------


def test_total_mass_counts_segments_and_both_connectors():
    config = CableConfig()
    expected = config.segment_count * config.segment_mass + 2 * config.connector.mass
    assert config.total_mass == pytest.approx(expected)


def test_total_mass_drops_the_connectors_when_there_are_none():
    config = CableConfig(connector=None)
    assert config.total_mass == pytest.approx(config.segment_count * config.segment_mass)


def test_the_cable_is_heavier_than_real_gauge_on_purpose():
    """Documented divergence: PhysX solves a 900:1 mass ratio badly.

    A real 0.5 m cable of this diameter is 30-40 g. If this ever drifts back
    down toward that, the jaws start jittering on contact.
    """
    config = CableConfig()
    assert config.length == pytest.approx(0.5, abs=0.05)
    assert config.total_mass > 0.060


# --- config validation --------------------------------------------------


@pytest.mark.parametrize(
    "override",
    [
        {"segment_count": 1},
        {"segment_length": 0.0},
        {"radius": 0.0},
        {"segment_mass": -1.0},
        {"cone_angle_limit_deg": 0.0},
        {"cone_angle_limit_deg": 180.0},
        {"joint_damping": -0.1},
        {"joint_stiffness": -0.1},
        {"restitution": 1.5},
        {"contact_offset": 0.001},
    ],
)
def test_bad_configs_are_rejected(override):
    with pytest.raises(ValueError):
        CableConfig(**override)


def test_a_segment_shorter_than_its_radius_is_rejected():
    with pytest.raises(ValueError, match="exceed the radius"):
        CableConfig(segment_length=0.002, radius=0.004)


def test_contact_offset_must_exceed_rest_offset():
    with pytest.raises(ValueError, match="rest_offset"):
        CableConfig(contact_offset=0.0, rest_offset=0.0)


def test_contact_offset_below_physx_minimum_is_rejected():
    """Measured: below it PhysX discards the collider and the cable free-falls."""
    from cable import MIN_CONTACT_OFFSET_M

    with pytest.raises(ValueError, match="usable minimum"):
        CableConfig(contact_offset=MIN_CONTACT_OFFSET_M - 0.001)


def test_the_default_contact_offset_clears_the_physx_minimum():
    from cable import MIN_CONTACT_OFFSET_M

    assert CableConfig().contact_offset >= MIN_CONTACT_OFFSET_M


@pytest.mark.parametrize(
    "override", [{"length": 0.0}, {"width": 0.0}, {"height": -1.0}, {"mass": 0.0}, {"grasp_height": 0.0}]
)
def test_bad_connector_configs_are_rejected(override):
    with pytest.raises(ValueError):
        ConnectorConfig(**override)


def test_a_longer_cable_is_still_valid():
    config = replace(CableConfig(), segment_count=40)
    assert config.segment_count == 40
    assert config.length > CableConfig().length


# --- CableInfo bookkeeping ----------------------------------------------


def _info(config: CableConfig) -> CableInfo:
    bodies = tuple(f"/World/Cable/Segment_{i:02d}" for i in range(config.segment_count))
    connectors = () if config.connector is None else ("/World/Cable/Connector_A", "/World/Cable/Connector_B")
    return CableInfo(
        root_path="/World/Cable",
        body_paths=bodies,
        connector_paths=connectors,
        joint_paths=tuple(f"/World/Cable/Joint_{i:02d}" for i in range(config.segment_count - 1)),
        start=(0.0, 0.0, 1.0),
        direction=(0.0, 1.0, 0.0),
        config=config,
    )


def test_tracked_bodies_covers_every_segment_and_connector():
    config = CableConfig()
    tracked = _info(config).tracked_bodies()
    assert len(tracked) == config.segment_count + 2
    assert len(set(tracked.values())) == len(tracked)
    assert "cable_connector_a" in tracked and "cable_connector_b" in tracked


def test_tracked_bodies_labels_are_stable_and_sortable():
    tracked = _info(CableConfig()).tracked_bodies()
    segments = sorted(k for k in tracked if k.startswith("cable_seg"))
    assert segments[0] == "cable_seg00"
    assert segments == sorted(segments)


def test_all_body_paths_is_segments_then_connectors():
    info = _info(CableConfig())
    assert info.all_body_paths == info.body_paths + info.connector_paths
