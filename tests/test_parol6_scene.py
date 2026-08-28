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

from bench_scene import TABLE_DEPTH, TABLE_LENGTH, TABLE_TOP_Z  # noqa: E402
from parol6_scene import (  # noqa: E402
    DEFAULT_MOUNT_X,
    JOINT1_LIMIT_RAD,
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


def test_default_mount_sits_on_the_work_surface() -> None:
    config = Parol6MountConfig()
    assert config.mount_position == (DEFAULT_MOUNT_X, 0.0, TABLE_TOP_Z)


def test_the_default_mount_cannot_cover_the_table_depth_and_says_so() -> None:
    """The headline limitation, asserted rather than left as prose.

    The Arctos's equivalent test is ``test_default_mount_reaches_the_full_table_depth``
    and it *passes* on that arm. Here the opposite is true at every mount, which is
    why ``Parol6MountConfig`` does not carry the Arctos's ``reach_margin_x >= 0``
    assertion: it would reject every valid configuration.
    """
    config = Parol6MountConfig()
    assert not config.covers_full_table_depth
    assert config.max_edge_distance_x > MAX_RADIAL_REACH_M


def test_no_mount_anywhere_on_the_table_covers_its_depth() -> None:
    """Not a bad default -- the arm. Checked across the whole table."""
    half_depth = TABLE_DEPTH / 2.0
    for step in range(-20, 21):
        mount_x = half_depth * step / 20.0
        config = Parol6MountConfig.__new__(Parol6MountConfig)
        object.__setattr__(config, "mount_x", mount_x)
        object.__setattr__(config, "mount_y", 0.0)
        object.__setattr__(config, "surface_z", TABLE_TOP_Z)
        object.__setattr__(config, "keep_out_radius", WORK_ZONE_KEEP_OUT_M)
        assert not config.covers_full_table_depth, mount_x


@pytest.mark.parametrize("mount_x", [-0.5, 0.5])
def test_mount_off_the_table_is_rejected(mount_x: float) -> None:
    with pytest.raises(ValueError, match="off the table"):
        Parol6MountConfig(mount_x=mount_x)


def test_mount_off_the_table_length_is_rejected() -> None:
    with pytest.raises(ValueError, match="off the table"):
        Parol6MountConfig(mount_y=TABLE_LENGTH)


def test_mount_below_the_floor_is_rejected() -> None:
    with pytest.raises(ValueError, match="above the floor"):
        Parol6MountConfig(surface_z=-1.0)


def test_a_mount_that_pushes_the_work_zone_off_the_table_is_rejected() -> None:
    """The check that replaces the Arctos's reach-margin assertion."""
    with pytest.raises(ValueError, match="off the table"):
        Parol6MountConfig(mount_x=0.30)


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
    for x in WORK_ZONE_X:
        for y in WORK_ZONE_Y:
            assert not config.in_work_zone(x, y), (x, y)
            dx, dy = x - config.mount_x, y - config.mount_y
            if math.hypot(dx, dy) > WORK_ZONE_RADIUS_M:
                rejected_by_radius += 1
            if abs(math.atan2(dy, dx)) > WORK_ZONE_AZIMUTH_RAD:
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
        x = config.mount_x + good_radius * math.cos(azimuth)
        y = config.mount_y + good_radius * math.sin(azimuth)
        assert WORK_ZONE_KEEP_OUT_M <= math.hypot(x - config.mount_x, y - config.mount_y)
        assert not config.in_work_zone(x, y), azimuth_deg


def test_the_forward_arc_is_accepted_across_its_whole_span() -> None:
    config = Parol6MountConfig()
    good_radius = 0.5 * (WORK_ZONE_KEEP_OUT_M + WORK_ZONE_RADIUS_M)
    for azimuth_deg in (-75.0, -45.0, 0.0, 45.0, 75.0):
        azimuth = math.radians(azimuth_deg)
        x = config.mount_x + good_radius * math.cos(azimuth)
        y = config.mount_y + good_radius * math.sin(azimuth)
        assert config.in_work_zone(x, y), azimuth_deg


def test_the_solving_azimuth_stays_inside_joint1_s_hard_limit() -> None:
    """The measured span must not claim more than the joint physically allows."""
    assert WORK_ZONE_AZIMUTH_RAD < JOINT1_LIMIT_RAD


def test_work_zone_radius_is_within_the_arm_s_reach() -> None:
    assert WORK_ZONE_RADIUS_M < MAX_RADIAL_REACH_M
    assert WORK_ZONE_KEEP_OUT_M < WORK_ZONE_RADIUS_M


def test_the_work_zone_slides_with_the_mount() -> None:
    shifted = Parol6MountConfig(mount_x=0.0)
    assert shifted.work_zone_x == pytest.approx(
        (WORK_ZONE_X[0] - DEFAULT_MOUNT_X, WORK_ZONE_X[1] - DEFAULT_MOUNT_X)
    )
    assert shifted.work_zone_is_on_the_table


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
    root = "/World/Parol6/Geometry"
    assert link_path(root, "base_link") == f"{root}/base_link"
    assert link_path(root, "L1") == f"{root}/base_link/L1"
    assert link_path(root, "L6") == f"{root}/base_link/L1/L2/L3/L4/L5/L6"


def test_link_path_rejects_an_unknown_link() -> None:
    with pytest.raises(ValueError, match="not a link"):
        link_path("/World/Parol6/Geometry", "gripper")
