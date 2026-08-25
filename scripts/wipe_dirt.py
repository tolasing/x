"""Dirt on the countertop, and the predicate that decides when it is wiped off.

The grid **is** the state; the rendered specks are only a view of it. That split
is what lets the visual representation change later -- to a dynamic texture, say --
without touching a line of the coverage math, and it is why all of this is plain
Python that unit-tests with no Isaac Sim.

Two representations were rejected, both for reasons specific to this scene:

* **Crumb rigid bodies.** A wipe naturally pushes debris toward an edge, and this
  scene has *no ground plane anywhere*, so a crumb that leaves the counter falls
  forever. Worse, "removed" would have to mean "fell off or into the sink", which
  scores sweeping mess onto the floor as success and piling it neatly in a corner
  as failure. Small light bodies pinched under a pressed face are also the worst
  case for PhysX -- the same class of failure `--grasp-test` already hits.
* **Dynamic texture writes.** Best-looking option, and the plumbing is a Kit
  runtime path whose failure mode is exactly the one this repo has been bitten by
  twice: authored intent silently not reaching the backend. It also cannot be
  tested without Kit.

Coverage is measured against a **seedable mask**, not the whole countertop. Dirt
the arm provably cannot reach would put a permanent ceiling under any success
threshold; `wipe_reach.py` measures what is reachable and `mask_from_reach()`
resamples it onto this grid.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from kitchen_props import COUNTER_FRONT_X, SINK_X_RANGE, SINK_Y_RANGE
from overhang_rail import COUNTER_BACK_X, COUNTER_HALF_LENGTH_Y, COUNTER_TOP_Z

# A pad face resting on a thali rim sits 0.030 m proud; one contact offset plus a
# millimetre is enough to tell "on the counter" from "on something".
DEFAULT_HEIGHT_TOLERANCE_M = 0.006
# Beyond this the pad is digging an edge in, not wiping.
DEFAULT_MAX_TILT_RAD = math.radians(20.0)

SEED_PATTERNS = ("speckle", "blobs", "streaks", "rings", "mixed")


@dataclass(frozen=True)
class DirtGridConfig:
    """A lattice of dirt cells over the countertop.

    ``cell`` is about a sixth of the pad's short dimension (0.070 m). Finer would
    measure the arm's own few-millimetre tracking noise rather than the wipe.
    """

    cell: float = 0.012
    x_min: float = COUNTER_BACK_X
    x_max: float = COUNTER_FRONT_X
    y_min: float = -COUNTER_HALF_LENGTH_Y
    y_max: float = COUNTER_HALF_LENGTH_Y
    surface_z: float = COUNTER_TOP_Z
    speck_lift: float = 0.0008
    sink_clearance: float = 0.004
    prop_clearance: float = 0.010
    max_specks: int = 6000

    def __post_init__(self) -> None:
        if self.cell <= 0.0:
            raise ValueError(f"cell must be positive, got {self.cell}")
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("grid bounds must be increasing")
        if self.cell > min(self.x_max - self.x_min, self.y_max - self.y_min):
            raise ValueError(f"cell {self.cell} does not fit inside the grid bounds")
        if self.speck_lift <= 0.0:
            raise ValueError("speck_lift must be positive so specks render above the counter")
        if self.max_specks <= 0:
            raise ValueError(f"max_specks must be positive, got {self.max_specks}")

    @property
    def nx(self) -> int:
        return max(1, int(round((self.x_max - self.x_min) / self.cell)))

    @property
    def ny(self) -> int:
        return max(1, int(round((self.y_max - self.y_min) / self.cell)))

    @property
    def size(self) -> int:
        return self.nx * self.ny

    @property
    def x_covered_max(self) -> float:
        """Right edge of the cells that actually exist.

        ``nx`` rounds, so ``nx * cell`` is generally not ``x_max - x_min`` and the
        grid covers slightly less (or more) than the nominal bounds. Every lookup
        must agree on which of the two it means, or a point inside the nominal
        bounds but past the last cell indexes off the end -- which it did.
        """
        return self.x_min + self.nx * self.cell

    @property
    def y_covered_max(self) -> float:
        return self.y_min + self.ny * self.cell

    def cell_index(self, i: int, j: int) -> int:
        if not (0 <= i < self.nx and 0 <= j < self.ny):
            raise IndexError(f"cell ({i}, {j}) outside {self.nx}x{self.ny} grid")
        return j * self.nx + i

    def cell_ij(self, index: int) -> tuple[int, int]:
        if not 0 <= index < self.size:
            raise IndexError(f"cell {index} outside grid of {self.size}")
        return (index % self.nx, index // self.nx)

    def cell_center(self, index: int) -> tuple[float, float]:
        i, j = self.cell_ij(index)
        return (self.x_min + (i + 0.5) * self.cell, self.y_min + (j + 0.5) * self.cell)

    def locate(self, x: float, y: float) -> int | None:
        """Cell containing ``(x, y)``, or None if outside the grid."""
        if not (self.x_min <= x < self.x_covered_max and self.y_min <= y < self.y_covered_max):
            return None
        return self.cell_index(int((x - self.x_min) / self.cell), int((y - self.y_min) / self.cell))


def is_over_sink(x: float, y: float, clearance: float = 0.0) -> bool:
    return (
        SINK_X_RANGE[0] - clearance <= x <= SINK_X_RANGE[1] + clearance
        and SINK_Y_RANGE[0] - clearance <= y <= SINK_Y_RANGE[1] + clearance
    )


def seedable_cells(
    config: DirtGridConfig,
    props: tuple[tuple[float, float, float], ...] = (),
    reachable: frozenset[int] | None = None,
) -> frozenset[int]:
    """Cells that may carry dirt: on the counter, off the sink, off props, reachable."""
    cells = []
    for index in range(config.size):
        x, y = config.cell_center(index)
        if is_over_sink(x, y, config.sink_clearance):
            continue
        if any(math.hypot(x - px, y - py) <= r + config.prop_clearance for px, py, r in props):
            continue
        if reachable is not None and index not in reachable:
            continue
        cells.append(index)
    return frozenset(cells)


def mask_from_reach(config: DirtGridConfig, reach_config, reachable: frozenset[int]) -> frozenset[int]:
    """Resample a coarse `wipe_reach` reachable mask onto this finer dirt grid.

    The reachability sweep runs at ~0.03 m because every cell costs an IK solve;
    dirt runs at 0.012 m. Each dirt cell inherits the verdict of the reach cell
    containing its centre, and a dirt cell whose centre falls outside the reach
    grid entirely is dropped rather than assumed reachable.
    """
    out = []
    for index in range(config.size):
        x, y = config.cell_center(index)
        i = int((x - reach_config.x_min) / reach_config.cell)
        j = int((y - reach_config.y_min) / reach_config.cell)
        if not (0 <= i < reach_config.nx and 0 <= j < reach_config.ny):
            continue
        if reach_config.cell_index(i, j) in reachable:
            out.append(index)
    return frozenset(out)


class DirtGrid:
    """Which cells are dirty, and what a pass of the pad clears."""

    def __init__(self, config: DirtGridConfig, seedable: frozenset[int]) -> None:
        self.config = config
        self.seedable = frozenset(seedable)
        if not self.seedable:
            raise ValueError("no seedable cells: nothing could ever be wiped")
        self._dirty: set[int] = set()
        self._seeded = 0

    # --- state ---------------------------------------------------------------

    @property
    def dirty_indices(self) -> frozenset[int]:
        return frozenset(self._dirty)

    @property
    def seeded_count(self) -> int:
        return self._seeded

    @property
    def coverage(self) -> float:
        """Fraction of the seeded dirt that has been cleared. 0.0 before any wipe."""
        if not self._seeded:
            return 0.0
        return 1.0 - len(self._dirty) / self._seeded

    def cell_center(self, index: int) -> tuple[float, float]:
        return self.config.cell_center(index)

    # --- seeding -------------------------------------------------------------

    def seed(self, rng: random.Random, pattern: str = "mixed", density: float = 0.35) -> int:
        """Lay down a dirt pattern. Returns how many cells were seeded."""
        if pattern not in SEED_PATTERNS:
            raise ValueError(f"unknown pattern {pattern!r}, expected one of {SEED_PATTERNS}")
        if not 0.0 < density <= 1.0:
            raise ValueError(f"density must be in (0, 1], got {density}")
        if pattern == "mixed":
            pattern = rng.choice([p for p in SEED_PATTERNS if p != "mixed"])
        chooser = {
            "speckle": self._seed_speckle,
            "blobs": self._seed_blobs,
            "streaks": self._seed_streaks,
            "rings": self._seed_rings,
        }[pattern]
        cells = chooser(rng, density)
        cells &= self.seedable
        if len(cells) > self.config.max_specks:
            cells = set(rng.sample(sorted(cells), self.config.max_specks))
        self._dirty = set(cells)
        self._seeded = len(self._dirty)
        return self._seeded

    def _seed_speckle(self, rng: random.Random, density: float) -> set[int]:
        return {index for index in self.seedable if rng.random() < density}

    def _seed_blobs(self, rng: random.Random, density: float) -> set[int]:
        count = max(1, int(6 * density) + 1)
        centres = [self.config.cell_center(rng.choice(sorted(self.seedable))) for _ in range(count)]
        radii = [rng.uniform(0.04, 0.14) for _ in centres]
        chosen = set()
        for index in self.seedable:
            x, y = self.config.cell_center(index)
            for (cx, cy), radius in zip(centres, radii):
                distance = math.hypot(x - cx, y - cy)
                if distance < radius and rng.random() < (1.0 - distance / radius):
                    chosen.add(index)
                    break
        return chosen

    def _seed_streaks(self, rng: random.Random, density: float) -> set[int]:
        """A dried smear: a few oriented strokes rather than a uniform field."""
        count = max(1, int(4 * density) + 1)
        chosen = set()
        for _ in range(count):
            x0, y0 = self.config.cell_center(rng.choice(sorted(self.seedable)))
            angle = rng.uniform(0.0, math.pi)
            length = rng.uniform(0.10, 0.40)
            width = rng.uniform(0.015, 0.045)
            steps = max(2, int(length / (0.5 * self.config.cell)))
            for step in range(steps):
                t = step / (steps - 1)
                cx = x0 + math.cos(angle) * length * (t - 0.5)
                cy = y0 + math.sin(angle) * length * (t - 0.5)
                spread = max(1, int(width / self.config.cell))
                for di in range(-spread, spread + 1):
                    for dj in range(-spread, spread + 1):
                        index = self.config.locate(cx + di * self.config.cell, cy + dj * self.config.cell)
                        if index is not None and rng.random() < 0.7:
                            chosen.add(index)
        return chosen

    def _seed_rings(self, rng: random.Random, density: float) -> set[int]:
        """Annuli, i.e. what a wet mug leaves behind."""
        from kitchen_props import KitchenPropsConfig

        anchors = [(p.x, p.y) for p in KitchenPropsConfig().mug_placements]
        anchors += [self.config.cell_center(rng.choice(sorted(self.seedable))) for _ in range(2)]
        chosen = set()
        for cx, cy in anchors:
            outer = rng.uniform(0.045, 0.075)
            inner = outer - rng.uniform(0.008, 0.018)
            for index in self.seedable:
                x, y = self.config.cell_center(index)
                if inner <= math.hypot(x - cx, y - cy) <= outer and rng.random() < 0.85:
                    chosen.add(index)
        return chosen

    # --- the predicate -------------------------------------------------------

    def clear_under(
        self,
        *,
        face_center: tuple[float, float, float],
        face_center_prev: tuple[float, float, float] | None,
        u: tuple[float, float, float],
        v: tuple[float, float, float],
        n: tuple[float, float, float],
        compression: float,
        half_length: float,
        half_width: float,
        contact_min: float,
        max_tilt_rad: float = DEFAULT_MAX_TILT_RAD,
        height_tol: float = DEFAULT_HEIGHT_TOLERANCE_M,
    ) -> int:
        """Clear every dirty cell the pad swept this step. Returns how many.

        Four gates, all on **measured** state, and every one is load-bearing:

        1. ``press_ok`` -- the pad is actually loaded, not skimming.
        2. ``tilt_ok`` -- it is face-flat, not digging an edge in.
        3. ``height_ok`` -- the face is on the *counter*. Without this a pad resting
           on a thali rim, 0.030 m proud, satisfies every other gate and clears the
           counter underneath the plate.
        4. the swept rectangle -- the pad's footprint, inflated by half the motion
           since the previous step and centred on the midpoint. A hand moving at
           0.25 m/s covers 4.2 mm per 60 Hz tick, so a naive stamp is *usually*
           fine and fails intermittently at speed, which is the worst way to be
           wrong.

        Horizontal half-extents use ``hu * hypot(u_x, u_y)``: the *projection* of
        the half-axis, so a tilted face's footprint correctly shrinks. Projecting
        the quad instead would grow it.
        """
        if compression < contact_min:
            return 0
        if -n[2] < math.cos(max_tilt_rad):
            return 0
        if abs(face_center[2] - self.config.surface_z) > height_tol:
            return 0

        u_len = math.hypot(u[0], u[1])
        v_len = math.hypot(v[0], v[1])
        if u_len < 1e-9 or v_len < 1e-9:
            # Degenerate horizontal projection; the tilt gate should already have
            # rejected this, so treat it as no contact rather than dividing by zero.
            return 0
        uh = (u[0] / u_len, u[1] / u_len)
        vh = (v[0] / v_len, v[1] / v_len)
        half_u = half_length * u_len
        half_v = half_width * v_len

        previous = face_center if face_center_prev is None else face_center_prev
        dx = face_center[0] - previous[0]
        dy = face_center[1] - previous[1]
        half_u += abs(dx * uh[0] + dy * uh[1]) / 2.0
        half_v += abs(dx * vh[0] + dy * vh[1]) / 2.0
        mid_x = 0.5 * (face_center[0] + previous[0])
        mid_y = 0.5 * (face_center[1] + previous[1])

        cleared = 0
        for index in self._candidate_cells(mid_x, mid_y, half_u, half_v):
            if index not in self._dirty:
                continue
            x, y = self.config.cell_center(index)
            ex, ey = x - mid_x, y - mid_y
            if abs(ex * uh[0] + ey * uh[1]) <= half_u and abs(ex * vh[0] + ey * vh[1]) <= half_v:
                self._dirty.discard(index)
                cleared += 1
        return cleared

    def _candidate_cells(self, mid_x: float, mid_y: float, half_u: float, half_v: float):
        """Cells inside the swept rectangle's AABB -- about 100 of them, not 14k."""
        config = self.config
        reach = math.hypot(half_u, half_v)
        i0 = max(0, int((mid_x - reach - config.x_min) / config.cell))
        i1 = min(config.nx - 1, int((mid_x + reach - config.x_min) / config.cell))
        j0 = max(0, int((mid_y - reach - config.y_min) / config.cell))
        j1 = min(config.ny - 1, int((mid_y + reach - config.y_min) / config.cell))
        for j in range(j0, j1 + 1):
            for i in range(i0, i1 + 1):
                yield config.cell_index(i, j)

    # --- rendering view ------------------------------------------------------

    def speck_transforms(self, rng: random.Random) -> list[tuple[tuple[float, float, float], float, float]]:
        """Per-cell ``(position, rotation_rad, scale)`` jitter for the instancer.

        The grid is a lattice; drawing one speck dead-centre in each cell would read
        as a checkerboard. Jittering position, rotation and scale inside the cell
        makes the same state look like scattered debris without the state itself
        becoming irregular.
        """
        config = self.config
        out = []
        for index in sorted(self._dirty):
            x, y = config.cell_center(index)
            out.append(
                (
                    (
                        x + rng.uniform(-0.35, 0.35) * config.cell,
                        y + rng.uniform(-0.35, 0.35) * config.cell,
                        config.surface_z + config.speck_lift,
                    ),
                    rng.uniform(0.0, 2.0 * math.pi),
                    rng.uniform(0.6, 1.3) * config.cell,
                )
            )
        return out


def disc_mesh(radius: float, segments: int = 10) -> tuple[list[tuple[float, float, float]], list[int], list[int]]:
    """A flat n-gon speck, as a single face. Pure geometry, no `pxr`."""
    if radius <= 0.0:
        raise ValueError(f"radius must be positive, got {radius}")
    if segments < 3:
        raise ValueError(f"segments must be at least 3, got {segments}")
    points = [
        (radius * math.cos(2.0 * math.pi * k / segments), radius * math.sin(2.0 * math.pi * k / segments), 0.0)
        for k in range(segments)
    ]
    return points, [segments], list(range(segments))
