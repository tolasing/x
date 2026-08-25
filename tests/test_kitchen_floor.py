"""Pure-Python cover for the catch-plane floor.

`build_floor` needs a live USD stage and so is exercised by the headless scene
check, not here. Everything that decides *where* the floor goes is pure.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from kitchen_floor import FALL_Z, FloorConfig, fallen_bodies  # noqa: E402
from kitchen_props import COUNTER_FRONT_X  # noqa: E402
from overhang_rail import COUNTER_BACK_X, COUNTER_HALF_LENGTH_Y, COUNTER_TOP_Z, OverhangConfig  # noqa: E402


def test_the_top_face_lands_exactly_on_the_floor_height():
    config = FloorConfig()
    assert config.center_z + 0.5 * config.thickness == pytest.approx(config.top_z)


def test_the_floor_is_below_the_counter_and_the_watchdog():
    config = FloorConfig()
    assert config.top_z < COUNTER_TOP_Z
    assert config.top_z < FALL_Z


def test_a_floor_at_counter_height_is_rejected():
    """It would catch the props where they stand instead of under them."""
    with pytest.raises(ValueError):
        FloorConfig(top_z=COUNTER_TOP_Z)
    with pytest.raises(ValueError):
        FloorConfig(top_z=COUNTER_TOP_Z + 0.1)


def test_the_watchdog_sits_between_the_floor_and_the_counter():
    """A prop below FALL_Z has left the counter but may not have landed yet."""
    assert FloorConfig().top_z < FALL_Z < COUNTER_TOP_Z


def test_the_slab_covers_the_whole_counter():
    config = FloorConfig()
    for x in (COUNTER_BACK_X, COUNTER_FRONT_X):
        for y in (-COUNTER_HALF_LENGTH_Y, COUNTER_HALF_LENGTH_Y):
            assert config.covers(x, y)


def test_the_slab_covers_the_gantry_posts():
    """The posts stand at post_y = +-1.45 and their feet should sit on it."""
    overhang = OverhangConfig()
    config = FloorConfig()
    assert config.covers(overhang.post_x, overhang.post_y)
    assert config.covers(overhang.post_x, -overhang.post_y)


def test_a_point_outside_the_slab_is_not_covered():
    config = FloorConfig()
    assert not config.covers(0.5 * config.size_x + 0.01, 0.0)
    assert not config.covers(0.0, 0.5 * config.size_y + 0.01)


@pytest.mark.parametrize(
    "override",
    [
        {"size_x": 0.0},
        {"thickness": -0.01},
        {"restitution": 1.5},
        {"restitution": -0.1},
        {"static_friction": -0.1},
    ],
)
def test_bad_configs_are_rejected(override):
    with pytest.raises(ValueError):
        FloorConfig(**override)


def test_the_floor_is_visible_by_default():
    """Camera observations currently see void below the counter; a floor helps."""
    assert FloorConfig().visible is True


# --- watchdog -----------------------------------------------------------------


def test_fallen_bodies_flags_only_what_dropped():
    poses = {
        "ThaliA": (0.02, 0.80, COUNTER_TOP_Z),
        "MugRed": (0.02, 1.05, COUNTER_TOP_Z),
        "MugBrown": (0.02, -1.20, 0.4),
    }
    assert fallen_bodies(poses) == ["MugBrown"]


def test_fallen_bodies_is_empty_for_a_settled_scene():
    assert fallen_bodies({"ThaliA": (0.0, 0.0, COUNTER_TOP_Z)}) == []


def test_fallen_bodies_is_sorted_and_reports_every_faller():
    poses = {"b": (0, 0, 0.1), "a": (0, 0, 0.2), "c": (0, 0, COUNTER_TOP_Z)}
    assert fallen_bodies(poses) == ["a", "b"]


def test_the_watchdog_height_matches_the_teleop_module():
    """_verify_props_at_rest already uses this floor_z; the two must not drift."""
    source = (Path(__file__).resolve().parent.parent / "scripts" / "rebot_vr_teleop.py").read_text()
    assert f"floor_z: float = {FALL_Z}" in source
