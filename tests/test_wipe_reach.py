"""Pure-Python cover for the Stage-0 reachability sweep.

Everything here runs with no Isaac Sim and no pinocchio: `wipe_reach` imports
pinocchio only inside `sweep()`, so the grid algebra, the region predicates and
the target-orientation construction are all testable on plain Python, the same
way `tests/test_kitchen_props.py` covers the thali lathe.
"""

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from kitchen_props import COUNTER_FRONT_X, EXISTING_PROPS, SINK_X_RANGE, SINK_Y_RANGE, KitchenPropsConfig  # noqa: E402
from overhang_rail import COUNTER_BACK_X, COUNTER_HALF_LENGTH_Y, COUNTER_TOP_Z  # noqa: E402
from wipe_reach import (  # noqa: E402
    DEFAULT_YAWS,
    SINGULARITY_FLOOR,
    TOOL_STANDOFF_M,
    ReachGridConfig,
    default_prop_discs,
    is_over_sink,
    is_under_prop,
    wipe_tool_rotation,
    wipeable_cells,
    _serpentine,
)

# Restated from SpongeConfig, which does not exist until Stage 1. Guarded by
# test_tool_standoff_matches_the_sponge_stack once it does.
SPONGE_MOUNT_STANDOFF = 0.075
SPONGE_THICKNESS = 0.040
SPONGE_PRELOAD = 0.010


# --- target orientation -------------------------------------------------------


@pytest.mark.parametrize("yaw_deg", [0, 15, 45, 90, 180, 270, 359])
def test_wipe_tool_rotation_is_a_proper_rotation(yaw_deg):
    rotation = wipe_tool_rotation(math.radians(yaw_deg))
    assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("yaw_deg", [0, 37, 90, 211, 300])
def test_the_pad_face_points_straight_down_at_every_yaw(yaw_deg):
    """The whole point: local -Z is the face normal and must be world-down.

    This is the constraint the first version of the sweep got wrong by aiming the
    tool's -X reach axis at the counter, which is unreachable there at any mount
    height that clears the counter.
    """
    rotation = wipe_tool_rotation(math.radians(yaw_deg))
    face_normal_world = rotation @ np.array([0.0, 0.0, -1.0])
    assert np.allclose(face_normal_world, [0.0, 0.0, -1.0], atol=1e-12)


def test_yaw_zero_puts_the_pad_length_along_world_x():
    """Pad length is tool-local X, width local Y; at yaw 0 they map to world X/Y."""
    rotation = wipe_tool_rotation(0.0)
    assert np.allclose(rotation @ np.array([1.0, 0.0, 0.0]), [1.0, 0.0, 0.0], atol=1e-12)
    assert np.allclose(rotation @ np.array([0.0, 1.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-12)


def test_yaw_ninety_swaps_the_footprint_axes():
    """The yaw that presents the narrow width across the strips beside the sink."""
    rotation = wipe_tool_rotation(math.radians(90.0))
    assert np.allclose(rotation @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-12)
    assert np.allclose(rotation @ np.array([0.0, 1.0, 0.0]), [-1.0, 0.0, 0.0], atol=1e-12)


def test_default_yaws_try_ninety_first_and_cover_the_circle():
    assert DEFAULT_YAWS[0] == pytest.approx(math.radians(90.0))
    degrees = sorted(round(math.degrees(y)) % 360 for y in DEFAULT_YAWS)
    assert degrees == list(range(0, 360, 15))


# --- grid algebra -------------------------------------------------------------


def test_index_and_ij_round_trip():
    config = ReachGridConfig(cell=0.05)
    for index in range(config.nx * config.ny):
        i, j = config.cell_ij(index)
        assert config.cell_index(i, j) == index


def test_cell_centres_are_inside_their_own_cell():
    config = ReachGridConfig(cell=0.05)
    for index in range(0, config.nx * config.ny, 17):
        i, j = config.cell_ij(index)
        x, y = config.cell_center(index)
        assert config.x_min + i * config.cell <= x <= config.x_min + (i + 1) * config.cell
        assert config.y_min + j * config.cell <= y <= config.y_min + (j + 1) * config.cell


def test_cells_tile_the_counter_without_gaps_or_overlap():
    config = ReachGridConfig(cell=0.05)
    centres = {config.cell_center(i) for i in range(config.nx * config.ny)}
    assert len(centres) == config.nx * config.ny
    xs = sorted({round(x, 6) for x, _ in centres})
    assert all(b - a == pytest.approx(config.cell) for a, b in zip(xs, xs[1:]))


def test_out_of_range_cells_raise():
    config = ReachGridConfig(cell=0.05)
    with pytest.raises(IndexError):
        config.cell_ij(config.nx * config.ny)
    with pytest.raises(IndexError):
        config.cell_index(config.nx, 0)


def test_wipe_height_sits_a_sponge_stack_above_the_counter():
    config = ReachGridConfig()
    assert config.wipe_z == pytest.approx(COUNTER_TOP_Z + TOOL_STANDOFF_M)
    assert config.wipe_z > COUNTER_TOP_Z


# --- config invariants --------------------------------------------------------


@pytest.mark.parametrize(
    "override",
    [
        {"cell": 0.0},
        {"cell": -0.01},
        {"cell": 99.0},
        {"yaws": ()},
        {"rail_travel": 0.0},
    ],
)
def test_bad_configs_are_rejected(override):
    with pytest.raises(ValueError):
        ReachGridConfig(**override)


def test_a_mount_at_or_below_the_counter_is_rejected():
    """Mirrors OverhangConfig.__post_init__ -- the arm hangs, so this is nonsense."""
    with pytest.raises(ValueError):
        ReachGridConfig(mount_z=COUNTER_TOP_Z)


def test_inverted_bounds_are_rejected():
    with pytest.raises(ValueError):
        ReachGridConfig(x_min=0.2, x_max=-0.2)


# --- region predicates --------------------------------------------------------


def test_sink_cutout_is_excluded():
    mid_x = 0.5 * (SINK_X_RANGE[0] + SINK_X_RANGE[1])
    mid_y = 0.5 * (SINK_Y_RANGE[0] + SINK_Y_RANGE[1])
    assert is_over_sink(mid_x, mid_y)
    assert not is_over_sink(mid_x, SINK_Y_RANGE[1] + 0.01)
    assert not is_over_sink(SINK_X_RANGE[0] - 0.01, mid_y)


def test_counter_strips_beside_the_sink_are_not_over_it():
    """The 0.077 m back and 0.112 m front strips are real countertop."""
    mid_y = 0.5 * (SINK_Y_RANGE[0] + SINK_Y_RANGE[1])
    back = 0.5 * (COUNTER_BACK_X + SINK_X_RANGE[0])
    front = 0.5 * (SINK_X_RANGE[1] + COUNTER_FRONT_X)
    assert not is_over_sink(back, mid_y)
    assert not is_over_sink(front, mid_y)


def test_prop_footprints_are_excluded():
    props = ((0.02, 0.80, 0.14),)
    assert is_under_prop(0.02, 0.80, props)
    assert is_under_prop(0.02, 0.80 + 0.139, props)
    assert not is_under_prop(0.02, 0.80 + 0.141, props)
    assert is_under_prop(0.02, 0.80 + 0.141, props, clearance=0.01)


def test_default_prop_discs_come_from_the_one_config():
    """No second placement list: KitchenPropsConfig already validated these."""
    config = KitchenPropsConfig()
    discs = default_prop_discs(config)
    expected = {(p.x, p.y, p.footprint_radius) for p in (*config.thali_placements, *config.mug_placements, *EXISTING_PROPS)}
    assert set(discs) == expected
    assert len(discs) == 6


def test_wipeable_cells_drop_the_sink_and_the_props():
    config = ReachGridConfig(cell=0.05)
    props = default_prop_discs()
    cells = wipeable_cells(config, props)
    assert cells
    for index in cells:
        x, y = config.cell_center(index)
        assert not is_over_sink(x, y)
        assert not is_under_prop(x, y, props)
    bare = wipeable_cells(config, ())
    assert cells < bare, "prop footprints must remove cells"


def test_wipeable_cells_are_not_pre_filtered_by_rail_travel():
    """Whether the tool reaches past the rail limits is measured, not assumed."""
    config = ReachGridConfig(cell=0.05, y_min=-COUNTER_HALF_LENGTH_Y, y_max=COUNTER_HALF_LENGTH_Y)
    cells = wipeable_cells(config, ())
    assert any(abs(config.cell_center(i)[1]) > config.rail_travel for i in cells)


# --- sweep ordering -----------------------------------------------------------


def test_serpentine_visits_every_cell_once():
    config = ReachGridConfig(cell=0.05)
    cells = wipeable_cells(config, default_prop_discs())
    order = _serpentine(config, cells)
    assert sorted(order) == sorted(cells)


def test_serpentine_alternates_direction_so_warm_starts_stay_close():
    config = ReachGridConfig(cell=0.05)
    everything = frozenset(range(config.nx * config.ny))
    order = _serpentine(config, everything)
    first_row = [config.cell_ij(i)[0] for i in order[: config.nx]]
    second_row = [config.cell_ij(i)[0] for i in order[config.nx : 2 * config.nx]]
    assert first_row == sorted(first_row)
    assert second_row == sorted(second_row, reverse=True)


# --- restated constants -------------------------------------------------------


def test_singularity_floor_matches_the_teleop_module():
    """rebot_vr_teleop builds a SimulationApp at import, so the constant is restated."""
    source = (Path(__file__).resolve().parent.parent / "scripts" / "rebot_vr_teleop.py").read_text()
    assert "SINGULARITY_FLOOR = 2e-3" in source
    assert SINGULARITY_FLOOR == 2e-3


def test_tool_standoff_matches_the_sponge_stack():
    """TOOL_STANDOFF_M is the sponge stack height minus the nominal preload.

    While `wipe_tool.py` does not exist the arithmetic is checked against the
    restated numbers; once it does, this asserts against the real config so the
    two cannot drift.
    """
    assert TOOL_STANDOFF_M == pytest.approx(SPONGE_MOUNT_STANDOFF + SPONGE_THICKNESS - SPONGE_PRELOAD)
    sponge = Path(__file__).resolve().parent.parent / "scripts" / "wipe_tool.py"
    if not sponge.is_file():
        pytest.skip("wipe_tool.py not written yet (Stage 1)")
    from wipe_tool import SpongeConfig  # noqa: PLC0415

    config = SpongeConfig()
    assert TOOL_STANDOFF_M == pytest.approx(config.mount_standoff + config.thickness - config.q_target)
