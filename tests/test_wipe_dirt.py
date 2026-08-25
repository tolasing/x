"""Pure-Python cover for the dirt grid and the coverage predicate.

The predicate is the crux of the wiping task -- it is what turns a motion into a
score -- so it is tested gate by gate, including the negative cases that a naive
implementation gets wrong.
"""

import math
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from kitchen_props import SINK_X_RANGE, SINK_Y_RANGE  # noqa: E402
from overhang_rail import COUNTER_TOP_Z  # noqa: E402
from wipe_dirt import (  # noqa: E402
    DEFAULT_HEIGHT_TOLERANCE_M,
    SEED_PATTERNS,
    DirtGrid,
    DirtGridConfig,
    disc_mesh,
    is_over_sink,
    mask_from_reach,
    seedable_cells,
)
from wipe_tool import SpongeConfig  # noqa: E402

PAD = SpongeConfig()
IDENTITY_U = (1.0, 0.0, 0.0)
IDENTITY_V = (0.0, 1.0, 0.0)
DOWN = (0.0, 0.0, -1.0)


def _grid(cell=0.012, **kwargs):
    """A small patch of counter, clear of the sink, with everything seedable."""
    config = DirtGridConfig(cell=cell, x_min=-0.2, x_max=0.2, y_min=0.6, y_max=1.0, **kwargs)
    return DirtGrid(config, seedable_cells(config))


def _wipe(grid, x, y, *, z=None, u=IDENTITY_U, v=IDENTITY_V, n=DOWN, compression=PAD.q_target, prev=None, **kw):
    return grid.clear_under(
        face_center=(x, y, COUNTER_TOP_Z if z is None else z),
        face_center_prev=prev,
        u=u,
        v=v,
        n=n,
        compression=compression,
        half_length=PAD.half_length,
        half_width=PAD.half_width,
        contact_min=PAD.q_contact_min,
        **kw,
    )


def _fine_grid():
    """Fine cells, so a few-millimetre change in footprint is actually resolvable."""
    config = DirtGridConfig(cell=0.002, x_min=-0.1, x_max=0.1, y_min=0.75, y_max=0.85)
    return DirtGrid(config, seedable_cells(config))


def _fill(grid):
    grid._dirty = set(grid.seedable)
    grid._seeded = len(grid._dirty)
    return grid


# --- grid algebra -------------------------------------------------------------


def test_index_round_trip():
    config = DirtGridConfig(cell=0.012)
    for index in range(0, config.size, 331):
        i, j = config.cell_ij(index)
        assert config.cell_index(i, j) == index


def test_locate_matches_cell_center():
    config = DirtGridConfig(cell=0.012)
    for index in range(0, config.size, 517):
        x, y = config.cell_center(index)
        assert config.locate(x, y) == index


def test_locate_is_consistent_with_the_last_cell_that_exists():
    """nx rounds, so the nominal bounds and the covered extent are not the same.

    A point inside the nominal bounds but past the final cell used to index off
    the end of the grid and raise.
    """
    config = DirtGridConfig(cell=0.012, x_min=-0.2, x_max=0.2, y_min=0.6, y_max=1.0)
    assert config.x_covered_max != config.x_max
    assert config.locate(config.x_covered_max - 1e-9, config.y_min + 1e-9) is not None
    assert config.locate(config.x_covered_max + 1e-9, config.y_min + 1e-9) is None
    for x in (config.x_covered_max - 1e-6, config.x_max - 1e-6):
        index = config.locate(x, 0.8)
        if index is not None:
            config.cell_ij(index)


def test_locate_returns_none_off_the_grid():
    config = DirtGridConfig(cell=0.012)
    assert config.locate(config.x_min - 0.1, 0.0) is None
    assert config.locate(0.0, config.y_max + 0.1) is None


def test_full_counter_grid_is_the_expected_size():
    config = DirtGridConfig(cell=0.012)
    assert config.nx == 57
    assert config.ny == 252
    assert config.size == 57 * 252


@pytest.mark.parametrize(
    "override",
    [{"cell": 0.0}, {"cell": -1.0}, {"cell": 99.0}, {"speck_lift": 0.0}, {"max_specks": 0}],
)
def test_bad_configs_are_rejected(override):
    with pytest.raises(ValueError):
        DirtGridConfig(**override)


# --- seedable mask ------------------------------------------------------------


def test_sink_cells_are_not_seedable():
    config = DirtGridConfig(cell=0.012)
    cells = seedable_cells(config)
    for index in cells:
        x, y = config.cell_center(index)
        assert not is_over_sink(x, y, config.sink_clearance)


def test_sink_clearance_widens_the_exclusion():
    mid_y = 0.5 * (SINK_Y_RANGE[0] + SINK_Y_RANGE[1])
    just_outside = SINK_X_RANGE[1] + 0.002
    assert not is_over_sink(just_outside, mid_y)
    assert is_over_sink(just_outside, mid_y, clearance=0.004)


def test_prop_footprints_are_not_seedable():
    config = DirtGridConfig(cell=0.012)
    props = ((0.02, 0.80, 0.14),)
    cells = seedable_cells(config, props)
    for index in cells:
        x, y = config.cell_center(index)
        assert math.hypot(x - 0.02, y - 0.80) > 0.14


def test_unreachable_cells_are_not_seedable():
    """Dirt the arm cannot reach would cap coverage below any threshold, forever."""
    config = DirtGridConfig(cell=0.012, x_min=-0.2, x_max=0.2, y_min=0.6, y_max=1.0)
    everything = seedable_cells(config)
    half = frozenset(sorted(everything)[: len(everything) // 2])
    assert seedable_cells(config, (), reachable=half) == half


def test_mask_from_reach_resamples_a_coarse_mask():
    import wipe_reach

    reach_config = wipe_reach.ReachGridConfig(cell=0.06, x_min=-0.2, x_max=0.2, y_min=0.6, y_max=1.0)
    dirt_config = DirtGridConfig(cell=0.012, x_min=-0.2, x_max=0.2, y_min=0.6, y_max=1.0)
    reachable = frozenset({reach_config.cell_index(0, 0)})
    mask = mask_from_reach(dirt_config, reach_config, reachable)
    assert mask
    for index in mask:
        x, y = dirt_config.cell_center(index)
        assert x < reach_config.x_min + reach_config.cell
        assert y < reach_config.y_min + reach_config.cell


def test_a_grid_with_nothing_seedable_is_rejected():
    config = DirtGridConfig(cell=0.012)
    with pytest.raises(ValueError):
        DirtGrid(config, frozenset())


# --- seeding ------------------------------------------------------------------


@pytest.mark.parametrize("pattern", SEED_PATTERNS)
def test_every_pattern_seeds_inside_the_mask(pattern):
    grid = _grid()
    count = grid.seed(random.Random(3), pattern=pattern, density=0.4)
    assert count > 0
    assert grid.dirty_indices <= grid.seedable


def test_same_seed_gives_the_same_dirt():
    a, b = _grid(), _grid()
    a.seed(random.Random(11), "speckle", 0.3)
    b.seed(random.Random(11), "speckle", 0.3)
    assert a.dirty_indices == b.dirty_indices


def test_different_seeds_differ():
    a, b = _grid(), _grid()
    a.seed(random.Random(1), "speckle", 0.3)
    b.seed(random.Random(2), "speckle", 0.3)
    assert a.dirty_indices != b.dirty_indices


def test_speckle_density_is_roughly_as_requested():
    grid = _grid()
    grid.seed(random.Random(5), "speckle", 0.4)
    ratio = len(grid.dirty_indices) / len(grid.seedable)
    assert 0.33 < ratio < 0.47


def test_max_specks_caps_the_field():
    config = DirtGridConfig(cell=0.012, x_min=-0.2, x_max=0.2, y_min=0.6, y_max=1.0, max_specks=50)
    grid = DirtGrid(config, seedable_cells(config))
    assert grid.seed(random.Random(7), "speckle", 1.0) == 50


@pytest.mark.parametrize("bad", [{"pattern": "sludge"}, {"density": 0.0}, {"density": 1.5}])
def test_bad_seed_arguments_are_rejected(bad):
    with pytest.raises(ValueError):
        _grid().seed(random.Random(0), **{"pattern": "speckle", "density": 0.3, **bad})


# --- coverage bookkeeping -----------------------------------------------------


def test_coverage_is_zero_before_any_wipe_and_one_when_cleared():
    grid = _grid()
    grid.seed(random.Random(9), "speckle", 0.5)
    assert grid.coverage == 0.0
    grid._dirty.clear()
    assert grid.coverage == pytest.approx(1.0)


def test_coverage_with_nothing_seeded_is_zero_not_undefined():
    assert _grid().coverage == 0.0


def test_coverage_rises_monotonically_across_a_stroke():
    grid = _fill(_grid())
    seen = [grid.coverage]
    y = 0.65
    prev = None
    while y < 0.95:
        centre = (0.0, y, COUNTER_TOP_Z)
        _wipe(grid, *centre[:2], prev=prev)
        prev = centre
        y += 0.02
        seen.append(grid.coverage)
    assert seen == sorted(seen)
    assert seen[-1] > seen[0]


# --- the predicate, gate by gate ----------------------------------------------


def test_a_flat_pressed_pad_clears_its_footprint():
    grid = _fill(_grid())
    cleared = _wipe(grid, 0.0, 0.8)
    assert cleared > 0
    for index in grid.dirty_indices:
        x, y = grid.cell_center(index)
        assert abs(x) > PAD.half_length - grid.config.cell or abs(y - 0.8) > PAD.half_width - grid.config.cell


def test_the_cleared_footprint_matches_the_pad_dimensions():
    grid = _fill(_grid())
    before = len(grid.dirty_indices)
    cleared = _wipe(grid, 0.0, 0.8)
    area = PAD.length * PAD.width
    expected = area / (grid.config.cell**2)
    assert 0.8 * expected < cleared < 1.25 * expected
    assert len(grid.dirty_indices) == before - cleared


def test_press_gate_rejects_a_skimming_pad():
    grid = _fill(_grid())
    assert _wipe(grid, 0.0, 0.8, compression=PAD.q_contact_min - 1e-5) == 0
    assert _wipe(grid, 0.0, 0.8, compression=PAD.q_contact_min + 1e-5) > 0


def test_tilt_gate_rejects_an_edge_digging_pad():
    grid = _fill(_grid())
    steep = math.radians(25.0)
    tilted = (0.0, math.sin(steep), -math.cos(steep))
    assert _wipe(grid, 0.0, 0.8, n=tilted) == 0
    shallow = math.radians(5.0)
    assert _wipe(grid, 0.0, 0.8, n=(0.0, math.sin(shallow), -math.cos(shallow))) > 0


def test_height_gate_rejects_a_pad_resting_on_a_thali_rim():
    """The gate that stops a pad on a plate clearing the counter underneath it.

    A thali stands 0.030 m proud. Without this the pad satisfies press, tilt and
    footprint while sitting on the plate, and scores the counter beneath as wiped.
    """
    grid = _fill(_grid())
    assert _wipe(grid, 0.0, 0.8, z=COUNTER_TOP_Z + 0.030) == 0
    assert _wipe(grid, 0.0, 0.8, z=COUNTER_TOP_Z + DEFAULT_HEIGHT_TOLERANCE_M / 2) > 0


def test_height_gate_rejects_a_pad_below_the_counter_too():
    grid = _fill(_grid())
    assert _wipe(grid, 0.0, 0.8, z=COUNTER_TOP_Z - 0.030) == 0


def test_a_tilted_pad_clears_a_smaller_footprint_not_a_larger_one():
    """`hu * hypot(u_x, u_y)` is a projection; projecting the quad would grow it.

    Needs a fine grid: at 15 degrees the half-extent shrinks by only 3.4%, which is
    under one cell at the production 0.012 m and so is invisible there.
    """
    flat = _fill(_fine_grid())
    tilted = _fill(_fine_grid())
    angle = math.radians(15.0)
    flat_count = _wipe(flat, 0.0, 0.8)
    tilt_count = _wipe(
        tilted,
        0.0,
        0.8,
        u=(math.cos(angle), 0.0, math.sin(angle)),
        n=(-math.sin(angle), 0.0, -math.cos(angle)),
    )
    assert 0 < tilt_count < flat_count


# --- the sweep term -----------------------------------------------------------


def test_a_fast_step_leaves_no_stripe():
    """At 0.25 m/s the pad moves 4.2 mm a tick; a naive stamp fails only sometimes."""
    swept = _fill(_grid())
    stamped = _fill(_grid())
    start, end = (0.0, 0.70, COUNTER_TOP_Z), (0.0, 0.75, COUNTER_TOP_Z)
    _wipe(swept, end[0], end[1], prev=start)
    _wipe(stamped, end[0], end[1], prev=None)
    assert len(swept.dirty_indices) < len(stamped.dirty_indices)
    # Everything between the two footprint centres, along the motion, is cleared.
    for index in swept.dirty_indices:
        x, y = swept.cell_center(index)
        inside = abs(x) <= PAD.half_length - swept.config.cell and 0.70 <= y <= 0.75
        assert not inside


def test_a_stationary_step_matches_the_unswept_stamp():
    moving = _fill(_grid())
    still = _fill(_grid())
    centre = (0.0, 0.8, COUNTER_TOP_Z)
    a = _wipe(moving, centre[0], centre[1], prev=centre)
    b = _wipe(still, centre[0], centre[1], prev=None)
    assert a == b


def test_the_sweep_only_grows_the_footprint_along_the_motion():
    """Motion along Y must extend the cleared band in Y only, never widen it in X."""
    grid = _fill(_grid())
    before = set(grid.dirty_indices)
    start = (0.0, 0.80, COUNTER_TOP_Z)
    _wipe(grid, 0.0, 0.86, prev=start)
    cleared = [grid.cell_center(i) for i in before - set(grid.dirty_indices)]
    assert cleared
    x_extent = max(x for x, _ in cleared) - min(x for x, _ in cleared)
    y_extent = max(y for _, y in cleared) - min(y for _, y in cleared)
    assert x_extent <= PAD.length, "the pad must not widen across X"
    assert y_extent > PAD.width, "the swept band must be longer than the pad is wide"


# --- yaw ----------------------------------------------------------------------

def test_a_ninety_degree_yaw_transposes_the_footprint():
    flat = _fill(_grid())
    yawed = _fill(_grid())
    _wipe(flat, 0.0, 0.8)
    _wipe(yawed, 0.0, 0.8, u=(0.0, 1.0, 0.0), v=(-1.0, 0.0, 0.0))
    flat_x = [flat.cell_center(i)[0] for i in flat.seedable if i not in flat.dirty_indices]
    yaw_x = [yawed.cell_center(i)[0] for i in yawed.seedable if i not in yawed.dirty_indices]
    assert max(flat_x) - min(flat_x) > max(yaw_x) - min(yaw_x)


# --- rendering view -----------------------------------------------------------


def test_speck_transforms_stay_inside_their_cells_and_above_the_counter():
    grid = _grid()
    grid.seed(random.Random(4), "speckle", 0.3)
    for (x, y, z), rotation, scale in grid.speck_transforms(random.Random(4)):
        assert z > COUNTER_TOP_Z
        assert z == pytest.approx(COUNTER_TOP_Z + grid.config.speck_lift)
        assert 0.0 <= rotation <= 2.0 * math.pi
        assert 0.0 < scale < 1.4 * grid.config.cell
        assert grid.config.locate(x, y) is not None


def test_specks_sit_below_the_pad_contact_offset_so_they_never_collide():
    """Dirt is visual state; it must not be able to perturb the pad."""
    assert DirtGridConfig().speck_lift < SpongeConfig().contact_offset


def test_disc_mesh_is_a_closed_fan():
    points, counts, indices = disc_mesh(0.006, 10)
    assert len(points) == 10
    assert counts == [10]
    assert indices == list(range(10))
    for x, y, z in points:
        assert math.hypot(x, y) == pytest.approx(0.006)
        assert z == 0.0


@pytest.mark.parametrize("bad", [(0.0, 10), (-1.0, 10), (0.006, 2)])
def test_disc_mesh_rejects_degenerate_input(bad):
    with pytest.raises(ValueError):
        disc_mesh(*bad)
