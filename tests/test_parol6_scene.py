"""Checks on the PAROL6 work cell's geometry.

Pure Python: ``parol6_scene`` keeps its USD imports function-local precisely so
``Parol6MountConfig`` can be constructed and checked with no ``SimulationApp`` in
the process.

The work zone here is a **half-annulus**, not the Arctos's annulus, and most of what
follows exists to hold that shape in place. A membership test that drops any one of
its four conditions hands out points this arm cannot reach.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from parol6_rail import COUNTER_BACK_X, COUNTER_FRONT_X, Parol6RailConfig  # noqa: E402
from parol6_scene import (  # noqa: E402
    COUNTER_DEPTH,
    DEFAULT_MOUNT_X,
    DEFAULT_MOUNT_Y,
    DEFAULT_MOUNT_Z,
    JOINT1_LIMIT_RAD,
    MEASURED_MOUNT_X,
    MEASURED_MOUNT_Y,
    MAX_RADIAL_REACH_M,
    MIN_HEIGHT_ABOVE_BASE_M,
    WORK_ZONE_AZIMUTH_RAD,
    WORK_ZONE_GRASP_HEIGHT_M,
    WORK_ZONE_KEEP_OUT_M,
    WORK_ZONE_RADIUS_M,
    WORK_ZONE_X,
    WORK_ZONE_Y,
    Parol6MountConfig,
    link_path,
)

# --- the mount ---------------------------------------------------------------


def test_the_mount_is_on_the_rail_not_on_the_work_surface() -> None:
    """The arm stands in FRONT of the counter, not on it.

    ``mount_z`` and ``surface_z`` are separate fields even though the shipped rail
    happens to set them equal -- the mount is level with the counter top, which is
    a choice, not an identity. They were one number while the arm was bolted to the
    surface it worked, and conflating them again is what put a tool floor 101 mm
    through the counter. What makes them independent is checked directly.
    """
    config = Parol6MountConfig()
    rail = Parol6RailConfig()
    assert config.mount_position == (DEFAULT_MOUNT_X, DEFAULT_MOUNT_Y, DEFAULT_MOUNT_Z)
    assert config.mount_position == rail.mount_position
    # Separate fields: moving the rail must not move the work surface with it.
    raised = Parol6MountConfig(mount_z=DEFAULT_MOUNT_Z + 0.05)
    assert raised.surface_z == config.surface_z
    assert raised.mount_z != config.mount_z
    # And the arm stands off the counter entirely, clear of its front face.
    assert config.mount_x > COUNTER_FRONT_X
    assert config.mount_x - config.keep_out_radius > COUNTER_BACK_X


def test_the_mount_faces_the_counter() -> None:
    """A half-annulus about the arm's own +X is useless pointed into the room."""
    config = Parol6MountConfig()
    assert config.mount_yaw == pytest.approx(math.pi)
    # Straight ahead of the arm is toward the counter, i.e. decreasing world x.
    ahead_x, ahead_y = config.to_world(0.20, 0.0)
    assert ahead_x < config.mount_x
    assert ahead_y == pytest.approx(config.mount_y)
    assert config.in_work_zone(ahead_x, ahead_y)


def test_the_mount_rotation_is_a_pure_yaw() -> None:
    """No roll, no pitch: the stick mapping and the height floor both rest on it."""
    rows = Parol6MountConfig().rotation_matrix
    assert rows[2] == (0.0, 0.0, 1.0)
    assert rows[0][2] == 0.0 and rows[1][2] == 0.0


def test_the_default_mount_cannot_cover_the_counter_depth_and_says_so() -> None:
    """The headline limitation, asserted rather than left as prose.

    The Arctos's equivalent test *passes* on that arm. Here the opposite is true at
    every mount, which is why ``Parol6MountConfig`` does not carry the Arctos's
    ``reach_margin_x >= 0`` assertion: it would reject every valid configuration.
    """
    config = Parol6MountConfig()
    assert not config.covers_full_counter_depth
    assert 0.0 < config.counter_depth_covered < COUNTER_DEPTH


def test_no_mount_in_front_of_the_counter_covers_its_depth() -> None:
    """Not a bad default -- the arm. Checked across every standoff that composes."""
    for step in range(0, 21):
        mount_x = COUNTER_FRONT_X + 0.30 * step / 20.0
        config = Parol6MountConfig.__new__(Parol6MountConfig)
        object.__setattr__(config, "mount_x", mount_x)
        object.__setattr__(config, "mount_y", 0.0)
        object.__setattr__(config, "mount_z", DEFAULT_MOUNT_Z)
        object.__setattr__(config, "mount_yaw", math.pi)
        object.__setattr__(config, "surface_z", Parol6RailConfig().counter_top_z)
        object.__setattr__(config, "keep_out_radius", WORK_ZONE_KEEP_OUT_M)
        assert not config.covers_full_counter_depth, mount_x


def test_a_mount_that_cannot_reach_the_counter_at_all_is_rejected() -> None:
    """The check that replaces the Arctos's reach-margin assertion.

    Note what it does NOT assert: that the mount is on the work surface. It
    deliberately is not -- the arm stands in front of the counter, off it.
    """
    with pytest.raises(ValueError, match="off the counter"):
        Parol6MountConfig(mount_x=2.0)


def test_a_mount_far_down_the_counter_length_is_rejected() -> None:
    with pytest.raises(ValueError, match="off the counter"):
        Parol6MountConfig(mount_y=50.0)


def test_mount_below_the_floor_is_rejected() -> None:
    with pytest.raises(ValueError, match="above the floor"):
        Parol6MountConfig(surface_z=-1.0)


@pytest.mark.parametrize("keep_out", [-0.01, WORK_ZONE_RADIUS_M, 1.0])
def test_an_out_of_range_keep_out_is_rejected(keep_out: float) -> None:
    with pytest.raises(ValueError, match="keep_out_radius"):
        Parol6MountConfig(keep_out_radius=keep_out)


# --- the work zone is a half-annulus -----------------------------------------


def test_work_zone_excludes_the_arm_s_own_footprint() -> None:
    config = Parol6MountConfig()
    assert not config.in_work_zone(config.mount_x, config.mount_y)
    assert not config.in_work_zone(config.mount_x + 0.05, config.mount_y)


def test_work_zone_bounding_box_corners_are_not_reachable() -> None:
    """A box test alone hands out its own corners -- and here for two reasons.

    On the Arctos every corner is rejected by the radius. On this arm they split,
    and that split is the argument for keeping both conditions:

        (-0.11, -0.31)  radius 0.310  azimuth -91.8 deg  -> azimuth rejects it
        (-0.11, +0.29)  radius 0.290  azimuth +92.0 deg  -> azimuth rejects it
        (+0.19, -0.31)  radius 0.421  azimuth -46.9 deg  -> radius rejects it
        (+0.19, +0.29)  radius 0.404  azimuth +44.2 deg  -> radius rejects it

    A radius-only test would hand out the two behind the arm; an azimuth-only test
    would hand out the two beyond its reach. Both corners of the failure matter.
    """
    config = Parol6MountConfig()
    rejected_by_radius = 0
    rejected_by_azimuth = 0
    # The measured box is in the ARM's frame, so its corners are built there and
    # carried out through the mount yaw -- not read off world axes.
    for local_x in (WORK_ZONE_X[0] - MEASURED_MOUNT_X, WORK_ZONE_X[1] - MEASURED_MOUNT_X):
        for local_y in (WORK_ZONE_Y[0] - MEASURED_MOUNT_Y, WORK_ZONE_Y[1] - MEASURED_MOUNT_Y):
            x, y = config.to_world(local_x, local_y)
            assert not config.in_work_zone(x, y), (x, y)
            if math.hypot(local_x, local_y) > WORK_ZONE_RADIUS_M:
                rejected_by_radius += 1
            if abs(math.atan2(local_y, local_x)) > WORK_ZONE_AZIMUTH_RAD:
                rejected_by_azimuth += 1
    # Neither condition alone accounts for all four, which is the whole point.
    assert rejected_by_radius > 0 and rejected_by_radius < 4
    assert rejected_by_azimuth > 0 and rejected_by_azimuth < 4


def test_everything_behind_the_arm_is_rejected() -> None:
    """The cut a box-plus-radius test misses, and it is half the annulus.

    ``joint1`` stops at +-97.4 degrees, so the arm cannot turn to face anything
    behind itself. These points sit at a perfectly good radius and are unreachable
    at any orientation -- measured: at azimuth 180 degrees all 24 rolls fail.
    """
    config = Parol6MountConfig()
    good_radius = 0.5 * (WORK_ZONE_KEEP_OUT_M + WORK_ZONE_RADIUS_M)
    for azimuth_deg in (100.0, 135.0, 180.0, -135.0, -100.0):
        azimuth = math.radians(azimuth_deg)
        x, y = config.to_world(good_radius * math.cos(azimuth), good_radius * math.sin(azimuth))
        assert WORK_ZONE_KEEP_OUT_M <= math.hypot(x - config.mount_x, y - config.mount_y)
        assert not config.in_work_zone(x, y), azimuth_deg


def test_the_forward_arc_is_accepted_across_its_whole_span() -> None:
    config = Parol6MountConfig()
    good_radius = 0.5 * (WORK_ZONE_KEEP_OUT_M + WORK_ZONE_RADIUS_M)
    for azimuth_deg in (-75.0, -45.0, 0.0, 45.0, 75.0):
        azimuth = math.radians(azimuth_deg)
        x, y = config.to_world(good_radius * math.cos(azimuth), good_radius * math.sin(azimuth))
        assert config.in_work_zone(x, y), azimuth_deg


def test_the_solving_azimuth_stays_inside_joint1_s_hard_limit() -> None:
    """The measured span must not claim more than the joint physically allows."""
    assert WORK_ZONE_AZIMUTH_RAD < JOINT1_LIMIT_RAD


def test_work_zone_radius_is_within_the_arm_s_reach() -> None:
    assert WORK_ZONE_RADIUS_M < MAX_RADIAL_REACH_M
    assert WORK_ZONE_KEEP_OUT_M < WORK_ZONE_RADIUS_M


def test_the_work_zone_slides_with_the_mount() -> None:
    """Sliding the carriage along the rail carries the whole zone with it."""
    shifted = Parol6MountConfig(mount_y=DEFAULT_MOUNT_Y + 0.30)
    base = Parol6MountConfig()
    assert shifted.work_zone_x == pytest.approx(base.work_zone_x)
    assert shifted.work_zone_y == pytest.approx(
        (base.work_zone_y[0] + 0.30, base.work_zone_y[1] + 0.30)
    )
    assert shifted.work_zone_reaches_the_counter
    # And a point that was reachable moves with it, rather than staying put.
    ahead = base.to_world(0.20, 0.0)
    assert base.in_work_zone(*ahead)
    assert not shifted.in_work_zone(*ahead)
    assert shifted.in_work_zone(ahead[0], ahead[1] + 0.30)


# --- the vertical band -------------------------------------------------------


def test_the_arm_cannot_reach_its_own_base_plane() -> None:
    """Positive, and that is the point. The Arctos manages -0.140, the B601 -0.363.

    Its sign is what rules this arm out of the B601's rail-carriage geometry, where
    the mount sits 57 mm above the work surface and the arm reaches down past it.
    """
    assert MIN_HEIGHT_ABOVE_BASE_M > 0.0


def test_the_shipped_grasp_height_clears_the_kinematic_floor() -> None:
    assert WORK_ZONE_GRASP_HEIGHT_M > MIN_HEIGHT_ABOVE_BASE_M


# --- prim paths --------------------------------------------------------------


def test_link_path_walks_the_importer_nesting() -> None:
    """Read off the composed stage, not reasoned about.

    ``rail_base`` became the URDF root and the importer nests by kinematic parent,
    so every path below it moved down a level. A helper that had hardcoded the old
    nesting would have gone on returning paths that simply do not exist, and
    ``RigidPrim`` on a non-existent path is not a loud failure.
    """
    root = "/World/Parol6/Geometry"
    assert link_path(root, "rail_base") == f"{root}/rail_base"
    assert link_path(root, "base_link") == f"{root}/rail_base/base_link"
    assert link_path(root, "L1") == f"{root}/rail_base/base_link/L1"
    assert link_path(root, "L6") == f"{root}/rail_base/base_link/L1/L2/L3/L4/L5/L6"


def test_link_path_without_the_rail_roots_at_base_link() -> None:
    """The flat-bolted build every pre-rail figure was measured on."""
    root = "/World/Parol6/Geometry"
    assert link_path(root, "base_link", rail=False) == f"{root}/base_link"
    assert link_path(root, "L1", rail=False) == f"{root}/base_link/L1"
    with pytest.raises(ValueError, match="rail_base"):
        link_path(root, "rail_base", rail=False)


def test_link_path_rejects_an_unknown_link() -> None:
    with pytest.raises(ValueError, match="not a link"):
        link_path("/World/Parol6/Geometry", "gripper")
