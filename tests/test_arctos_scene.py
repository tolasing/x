"""Checks on the Arctos work-cell geometry.

Pure Python, no Isaac Sim in the process -- ``arctos_scene`` keeps its ``pxr``
imports function-local precisely so this can run on a plain interpreter, the same
rule ``bench_rail`` and ``cable`` follow.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from arctos_scene import (  # noqa: E402
    GRIPPER_BENCH_CLEARANCE_LEVEL_M,
    GRIPPER_BENCH_CLEARANCE_TOPDOWN_M,
    MAX_RADIAL_REACH_M,
    MAX_REACH_BELOW_BASE_M,
    TABLE_HALF_DEPTH_X,
    TABLE_HALF_LENGTH_Y,
    WORK_ZONE_RADIUS_M,
    WORK_ZONE_X,
    WORK_ZONE_Y,
    ArctosMountConfig,
    link_path,
)
from bench_scene import TABLE_TOP_Z  # noqa: E402


def test_default_mount_sits_on_the_work_surface() -> None:
    config = ArctosMountConfig()
    assert config.mount_position == (config.mount_x, config.mount_y, TABLE_TOP_Z)


def test_default_mount_reaches_the_full_table_depth() -> None:
    """The measured reason -0.10 was chosen over the more natural back-edge mount."""
    config = ArctosMountConfig()
    assert config.reach_margin_x > 0.0
    assert WORK_ZONE_X[0] <= -TABLE_HALF_DEPTH_X + 0.05
    assert WORK_ZONE_X[1] >= TABLE_HALF_DEPTH_X - 0.05


@pytest.mark.parametrize("mount_x", [-0.40, 0.40])
def test_mount_off_the_table_is_rejected(mount_x: float) -> None:
    with pytest.raises(ValueError, match="off the table"):
        ArctosMountConfig(mount_x=mount_x)


def test_mount_too_far_from_the_far_edge_is_rejected() -> None:
    """A mount the arm cannot work from defeats the point of standing it there."""
    with pytest.raises(ValueError, match="past the arm's"):
        ArctosMountConfig(mount_x=-TABLE_HALF_DEPTH_X)


def test_mount_below_the_floor_is_rejected() -> None:
    with pytest.raises(ValueError, match="surface_z"):
        ArctosMountConfig(surface_z=0.0)


def test_negative_keep_out_is_rejected() -> None:
    with pytest.raises(ValueError, match="keep_out_radius"):
        ArctosMountConfig(keep_out_radius=-0.01)


def test_work_zone_excludes_the_arm_s_own_footprint() -> None:
    config = ArctosMountConfig()
    assert not config.in_work_zone(config.mount_x, config.mount_y)
    assert not config.in_work_zone(config.mount_x + 0.05, config.mount_y)
    assert config.in_work_zone(config.mount_x + 0.30, config.mount_y)


def test_work_zone_excludes_points_off_the_measured_area() -> None:
    config = ArctosMountConfig()
    assert not config.in_work_zone(0.0, TABLE_HALF_LENGTH_Y - 0.1)
    assert config.in_work_zone(0.2, 0.3)


def test_work_zone_bounding_box_corners_are_not_reachable() -> None:
    """The trap the radius test exists for.

    WORK_ZONE_X/Y bound an annulus, not a rectangle. No corner of that box is a
    usable target -- the two far ones (0.679 m) are past the arm's reach outright,
    and the two near ones (0.550 m) are past the radius the sweep actually reached
    at bench height. A box-only membership test hands out all four.
    """
    config = ArctosMountConfig()
    corners = [(x, y) for x in WORK_ZONE_X for y in WORK_ZONE_Y]
    radii = [math.hypot(x - config.mount_x, y - config.mount_y) for x, y in corners]

    assert all(not config.in_work_zone(x, y) for x, y in corners)
    assert all(radius > WORK_ZONE_RADIUS_M for radius in radii)
    assert max(radii) > MAX_RADIAL_REACH_M


def test_work_zone_radius_is_within_the_arm_s_reach() -> None:
    assert WORK_ZONE_RADIUS_M < MAX_RADIAL_REACH_M


def test_work_zone_accepts_points_along_each_axis() -> None:
    """The axes are where the measured extremes actually were."""
    config = ArctosMountConfig()
    assert config.in_work_zone(WORK_ZONE_X[1] - 0.01, config.mount_y)
    assert config.in_work_zone(WORK_ZONE_X[0] + 0.01, config.mount_y)
    assert config.in_work_zone(config.mount_x, WORK_ZONE_Y[0] + 0.01)
    assert config.in_work_zone(config.mount_x, WORK_ZONE_Y[1] - 0.01)


def test_top_down_clearance_is_the_taller_of_the_two() -> None:
    """Top-down brings the whole gripper body down; level presents it edge-on."""
    assert GRIPPER_BENCH_CLEARANCE_TOPDOWN_M > GRIPPER_BENCH_CLEARANCE_LEVEL_M


def test_clearances_are_well_above_the_b601_s() -> None:
    """Guards the sizing consequence: 0.040 m is the B601's number, not this arm's."""
    assert GRIPPER_BENCH_CLEARANCE_LEVEL_M > 0.040
    assert GRIPPER_BENCH_CLEARANCE_TOPDOWN_M > 0.040


def test_reach_below_base_is_small_and_does_not_gate_this_mount() -> None:
    """The arm works above the surface it stands on, so this simply must not bind."""
    assert MAX_REACH_BELOW_BASE_M < 0.2
    assert GRIPPER_BENCH_CLEARANCE_TOPDOWN_M > 0.0


def test_link_path_walks_the_importer_nesting() -> None:
    root = "/World/Arctos/Geometry"
    assert link_path(root, "base_link") == f"{root}/base_link"
    assert link_path(root, "Link_1_1") == f"{root}/base_link/Link_1_1"
    assert link_path(root, "Gripper_1").endswith("/Link_6_1/Gripper_1")
    assert link_path(root, "Gripper_1").startswith(f"{root}/base_link/Link_1_1/")


def test_link_path_rejects_an_unknown_link() -> None:
    with pytest.raises(ValueError, match="not a link"):
        link_path("/World/Arctos/Geometry", "wrist_3_link")
