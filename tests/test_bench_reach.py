"""Pure-Python cover for the bench reachability sweep.

`sweep()` needs pinocchio and the derived URDF, so it is exercised by running
the module. Everything that decides *what pose is asked for* and *which cells
are worth asking about* is pure, and that is where this sweep's two expensive
mistakes both lived.
"""

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from bench_rail import (  # noqa: E402
    DEFAULT_MOUNT_Z,
    MAX_WORKING_DROP_M,
    TABLE_HALF_DEPTH_X,
    TABLE_HALF_LENGTH_Y,
    TABLE_TOP_Z,
    BenchRailConfig,
)
from bench_reach import (  # noqa: E402
    DEFAULT_YAWS,
    GRIPPER_FINGER_OFFSET_M,
    NOMINAL_CABLE_RADIUS_M,
    NOMINAL_CONNECTOR_GRASP_HEIGHT_M,
    NOMINAL_CONNECTOR_HEIGHT_M,
    SINGULARITY_FLOOR,
    CellReach,
    ReachGridConfig,
    SweepResult,
    is_off_table,
    is_under_rail,
    pinch_tool_rotation,
    workable_cells,
)

DOWN = np.array([0.0, 0.0, -1.0])


# --- the grasp pose, which is the whole finding --------------------------


@pytest.mark.parametrize("yaw_deg", [0, 15, 45, 90, 180, 270, 359])
def test_pinch_rotation_is_a_proper_rotation(yaw_deg):
    rotation = pinch_tool_rotation(math.radians(yaw_deg))
    assert np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    assert float(np.linalg.det(rotation)) == pytest.approx(1.0)


@pytest.mark.parametrize("yaw_deg", [0, 37, 90, 211, 300])
def test_the_hand_is_held_flat_at_every_yaw(yaw_deg):
    """Local -Z straight down. This is the axis measurement says can be vertical
    at bench height, unlike the reach axis."""
    rotation = pinch_tool_rotation(math.radians(yaw_deg))
    assert float((rotation @ np.array([0.0, 0.0, -1.0])) @ DOWN) == pytest.approx(1.0)


@pytest.mark.parametrize("yaw_deg", [0, 37, 90, 211, 300])
def test_the_approach_is_horizontal_at_every_yaw(yaw_deg):
    """The reach axis must stay level: it cannot point down here at all."""
    rotation = pinch_tool_rotation(math.radians(yaw_deg))
    approach = rotation @ np.array([-1.0, 0.0, 0.0])
    assert float(approach @ DOWN) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("yaw_deg", [0, 37, 90, 211, 300])
def test_the_spread_axis_is_horizontal_and_follows_yaw(yaw_deg):
    yaw = math.radians(yaw_deg)
    spread = pinch_tool_rotation(yaw) @ np.array([0.0, 1.0, 0.0])
    assert spread == pytest.approx([math.cos(yaw), math.sin(yaw), 0.0], abs=1e-12)


def test_yaw_zero_spreads_the_jaws_along_world_x():
    """So they close across a cable running along world Y, the table's long axis."""
    spread = pinch_tool_rotation(0.0) @ np.array([0.0, 1.0, 0.0])
    assert spread == pytest.approx([1.0, 0.0, 0.0], abs=1e-12)


def test_the_approach_and_spread_axes_are_perpendicular():
    rotation = pinch_tool_rotation(0.6)
    approach = rotation @ np.array([-1.0, 0.0, 0.0])
    spread = rotation @ np.array([0.0, 1.0, 0.0])
    assert float(approach @ spread) == pytest.approx(0.0, abs=1e-12)


def test_default_yaws_try_zero_first_and_cover_a_half_turn():
    """A half turn is enough: the jaws are symmetric, so yaw and yaw+180 are the
    same grasp. Zero goes first because it solves most often."""
    assert DEFAULT_YAWS[0] == pytest.approx(0.0)
    degrees = sorted(round(math.degrees(y)) for y in DEFAULT_YAWS)
    assert degrees == list(range(0, 180, 15))


# --- the grid ------------------------------------------------------------


def test_index_and_ij_round_trip():
    config = ReachGridConfig()
    for index in (0, 1, config.nx, config.nx * config.ny - 1):
        i, j = config.cell_ij(index)
        assert config.cell_index(i, j) == index


def test_cell_centres_are_inside_their_own_cell():
    config = ReachGridConfig()
    for index in (0, 7, config.nx * config.ny - 1):
        i, j = config.cell_ij(index)
        x, y = config.cell_center(index)
        assert config.x_min + i * config.cell <= x <= config.x_min + (i + 1) * config.cell
        assert config.y_min + j * config.cell <= y <= config.y_min + (j + 1) * config.cell


def test_out_of_range_cells_raise():
    config = ReachGridConfig()
    with pytest.raises(IndexError):
        config.cell_ij(config.nx * config.ny)
    with pytest.raises(IndexError):
        config.cell_index(config.nx, 0)


def test_the_grid_spans_the_measured_table():
    config = ReachGridConfig()
    assert config.x_min == pytest.approx(-TABLE_HALF_DEPTH_X)
    assert config.x_max == pytest.approx(TABLE_HALF_DEPTH_X)
    assert config.y_min == pytest.approx(-TABLE_HALF_LENGTH_Y)
    assert config.y_max == pytest.approx(TABLE_HALF_LENGTH_Y)
    assert config.surface_z == pytest.approx(TABLE_TOP_Z)


def test_the_tool_targets_the_connector_grasp_band():
    config = ReachGridConfig()
    assert config.tool_standoff == pytest.approx(NOMINAL_CONNECTOR_GRASP_HEIGHT_M)
    assert config.pinch_z == pytest.approx(config.surface_z + config.tool_standoff)


def test_the_certified_height_clears_the_gripper_bench_floor():
    """Certifying a height the gripper body cannot occupy would certify nothing."""
    from cable import GRIPPER_BENCH_CLEARANCE_M

    assert ReachGridConfig().tool_standoff >= GRIPPER_BENCH_CLEARANCE_M


def test_the_finger_offset_does_not_enter_the_tool_height():
    """It is horizontal in this pose. Getting this wrong is what put the jaws
    42 mm past the connector in the live grasp test."""
    config = ReachGridConfig()
    assert config.tool_standoff != pytest.approx(GRIPPER_FINGER_OFFSET_M + NOMINAL_CABLE_RADIUS_M)


# --- exclusions ----------------------------------------------------------


def test_the_rail_footprint_is_excluded():
    config = ReachGridConfig()
    assert is_under_rail(config.rail_x, config)
    assert is_under_rail(config.rail_x + 0.5 * config.rail_clearance, config)
    assert not is_under_rail(config.rail_x + 2.0 * config.rail_clearance, config)


def test_the_table_edge_is_excluded():
    config = ReachGridConfig()
    assert is_off_table(TABLE_HALF_DEPTH_X, 0.0, config)
    assert is_off_table(0.0, TABLE_HALF_LENGTH_Y, config)
    assert not is_off_table(0.0, 0.0, config)


def test_workable_cells_drop_the_rail_and_the_edges():
    config = ReachGridConfig(cell=0.05)
    cells = workable_cells(config)
    assert cells
    assert len(cells) < config.nx * config.ny
    for index in cells:
        x, y = config.cell_center(index)
        assert not is_under_rail(x, config)
        assert not is_off_table(x, y, config)


def test_workable_cells_are_not_clipped_to_rail_travel():
    """Whether the arm's own reach covers the table beyond the carriage stops is
    what the sweep measures; pre-filtering would bake in the answer."""
    config = ReachGridConfig(cell=0.05)
    cells = workable_cells(config)
    beyond = [i for i in cells if abs(config.cell_center(i)[1]) > config.rail_travel]
    assert beyond


# --- config validation ---------------------------------------------------


@pytest.mark.parametrize(
    "override",
    [{"cell": 0.0}, {"cell": -1.0}, {"yaws": ()}, {"rail_travel": 0.0}, {"edge_margin": -0.1}],
)
def test_bad_configs_are_rejected(override):
    with pytest.raises(ValueError):
        ReachGridConfig(**override)


def test_a_mount_at_or_below_the_table_is_rejected():
    with pytest.raises(ValueError, match="at or below"):
        ReachGridConfig(mount_z=TABLE_TOP_Z)


def test_a_mount_past_the_measured_working_drop_is_rejected():
    """The cliff: 0.110 m of drop solved 100% of the surface, 0.120 m solved none."""
    with pytest.raises(ValueError, match="downward reach"):
        ReachGridConfig(mount_z=TABLE_TOP_Z + 0.40)


def test_inverted_bounds_are_rejected():
    with pytest.raises(ValueError, match="increasing"):
        ReachGridConfig(x_min=0.2, x_max=-0.2)


def test_a_cell_larger_than_the_grid_is_rejected():
    with pytest.raises(ValueError, match="does not fit"):
        ReachGridConfig(cell=5.0)


# --- one source of truth -------------------------------------------------


def test_the_rail_geometry_comes_from_bench_rail():
    config = ReachGridConfig()
    rail = BenchRailConfig()
    assert config.rail_x == pytest.approx(rail.rail_x)
    assert config.rail_travel == pytest.approx(rail.travel)
    assert config.mount_z == pytest.approx(DEFAULT_MOUNT_Z)


def test_the_default_mount_is_inside_the_measured_working_band():
    assert BenchRailConfig().mount_drop <= MAX_WORKING_DROP_M


def test_the_gripper_numbers_match_the_teleop_module():
    source = (Path(__file__).resolve().parent.parent / "scripts" / "rebot_vr_teleop.py").read_text()
    assert f"GRIPPER_FINGER_OFFSET_M = {GRIPPER_FINGER_OFFSET_M}" in source


def test_the_cable_numbers_match_the_cable_module():
    from cable import CableConfig

    config = CableConfig()
    assert NOMINAL_CABLE_RADIUS_M == pytest.approx(config.radius)
    assert NOMINAL_CONNECTOR_HEIGHT_M == pytest.approx(config.connector.height)
    assert NOMINAL_CONNECTOR_GRASP_HEIGHT_M == pytest.approx(config.connector.grasp_height)


# --- result bookkeeping ---------------------------------------------------


def _result(min_svs):
    config = ReachGridConfig(cell=0.05)
    cells = []
    for index, sv in enumerate(min_svs):
        cell = CellReach(index=index, x=0.0, y=0.0)
        if sv is not None:
            cell.solved = True
            cell.min_sv = sv
        cells.append(cell)
    result = SweepResult(config=config)
    result.cells = cells
    return result


def test_solved_fraction_counts_only_solved_cells():
    assert _result([0.2, None, 0.1, None]).solved_fraction == pytest.approx(0.5)


def test_median_and_worst_ignore_unsolved_cells():
    result = _result([0.30, None, 0.10, 0.20])
    assert result.median_min_sv == pytest.approx(0.20)
    assert result.worst_min_sv == pytest.approx(0.10)


def test_ill_conditioned_flags_cells_under_the_floor():
    result = _result([0.2, SINGULARITY_FLOOR / 2.0])
    assert len(result.ill_conditioned) == 1


def test_an_empty_sweep_reports_zero_rather_than_dividing_by_zero():
    result = _result([])
    assert result.solved_fraction == 0.0
    assert result.median_min_sv == 0.0
    assert result.worst_min_sv == 0.0
    assert result.reachable_bounds() == (0.0, 0.0, 0.0, 0.0)


def test_reachable_mask_is_the_solved_indices():
    assert _result([0.2, None, 0.3]).reachable_mask() == frozenset({0, 2})
