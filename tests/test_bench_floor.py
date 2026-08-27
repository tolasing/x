"""Pure-Python cover for the catch-plane floor.

`build_floor` needs a live USD stage and so is exercised by the headless scene
check, not here. Everything that decides *where* the floor goes is pure.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from bench_floor import FALL_Z, FloorConfig, fallen_bodies  # noqa: E402
from bench_rail import TABLE_HALF_DEPTH_X, TABLE_HALF_LENGTH_Y, TABLE_TOP_Z, BenchRailConfig  # noqa: E402


def test_the_top_face_lands_exactly_on_the_floor_height():
    config = FloorConfig()
    assert config.center_z + 0.5 * config.thickness == pytest.approx(config.top_z)


def test_the_floor_is_below_the_table_and_the_watchdog():
    config = FloorConfig()
    assert config.top_z < FALL_Z < TABLE_TOP_Z


def test_a_floor_at_table_height_is_rejected():
    with pytest.raises(ValueError, match="tabletop"):
        FloorConfig(top_z=TABLE_TOP_Z)


def test_a_floor_above_the_watchdog_is_rejected():
    with pytest.raises(ValueError, match="watchdog"):
        FloorConfig(top_z=FALL_Z + 0.01)


def test_the_watchdog_sits_between_the_floor_and_the_table():
    """High enough to catch a segment nudged over the edge, low enough that one
    resting on the bench never trips it."""
    assert FloorConfig().top_z < FALL_Z < TABLE_TOP_Z
    assert TABLE_TOP_Z - FALL_Z == pytest.approx(0.05)


def test_the_slab_covers_the_whole_table():
    config = FloorConfig()
    for x in (-TABLE_HALF_DEPTH_X, 0.0, TABLE_HALF_DEPTH_X):
        for y in (-TABLE_HALF_LENGTH_Y, 0.0, TABLE_HALF_LENGTH_Y):
            assert config.covers(x, y)


def test_the_slab_covers_the_whole_rail_travel():
    config = FloorConfig()
    rail = BenchRailConfig()
    assert config.covers(rail.rail_x, -rail.travel)
    assert config.covers(rail.rail_x, rail.travel)


def test_a_point_outside_the_slab_is_not_covered():
    config = FloorConfig()
    assert not config.covers(0.5 * config.size_x + 0.1, 0.0)
    assert not config.covers(0.0, 0.5 * config.size_y + 0.1)


@pytest.mark.parametrize(
    "override",
    [
        {"size_x": 0.0},
        {"size_y": -1.0},
        {"thickness": 0.0},
        {"restitution": 1.5},
        {"restitution": -0.1},
        {"static_friction": -0.1},
        {"dynamic_friction": -0.1},
    ],
)
def test_bad_configs_are_rejected(override):
    with pytest.raises(ValueError):
        FloorConfig(**override)


def test_the_floor_is_visible_by_default():
    """It costs nothing physically and stops cameras looking into void."""
    assert FloorConfig().visible


def test_fallen_bodies_flags_only_what_dropped():
    poses = {
        "cable_seg00": (0.1, 0.0, TABLE_TOP_Z + 0.004),
        "cable_seg01": (0.1, 0.1, 0.5),
        "cable_connector_a": (0.1, -0.3, 0.02),
    }
    assert fallen_bodies(poses, FALL_Z) == ["cable_connector_a", "cable_seg01"]


def test_fallen_bodies_is_empty_for_a_settled_scene():
    poses = {f"cable_seg{i:02d}": (0.1, 0.05 * i, TABLE_TOP_Z + 0.004) for i in range(6)}
    assert fallen_bodies(poses, FALL_Z) == []


def test_fallen_bodies_is_sorted_and_reports_every_faller():
    poses = {"z": (0, 0, 0.0), "a": (0, 0, 0.0), "m": (0, 0, 0.0)}
    assert fallen_bodies(poses, FALL_Z) == ["a", "m", "z"]


def test_a_cable_resting_on_the_bench_never_trips_the_watchdog():
    """The margin that matters: the whole point of retuning FALL_Z."""
    from cable import CableConfig

    resting_z = TABLE_TOP_Z + CableConfig().radius
    assert resting_z > FALL_Z
    assert fallen_bodies({"cable_seg00": (0.1, 0.0, resting_z)}, FALL_Z) == []


def test_the_watchdog_height_matches_the_teleop_module():
    source = (Path(__file__).resolve().parent.parent / "scripts" / "rebot_vr_teleop.py").read_text()
    assert "from bench_floor import" in source
