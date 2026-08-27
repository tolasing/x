"""Stage-0 reachability sweep: can the tool pinch a wire anywhere on the bench?

``BenchRailConfig``'s docstring records the arm's envelope as radii and drops --
how far the tool can get from its own base. That is a weaker claim than cable
work actually needs, which is:

    at every point of the work surface, does an IK solution exist that puts the
    jaws around a wire lying flat on the table, and is it well conditioned?

Orientation constraints shrink a reachable set substantially, so the two numbers
can disagree badly. The kitchen version of this module is the cautionary tale:
demanding a *fixed* tool yaw reported 0% of the counter reachable, while sweeping
yaw reported 100%. This module answers the second question directly, by solving
full-pose IK on a grid over the tabletop and reporting where it succeeds and how
well conditioned the solution is. Its output is both a PASS/FAIL gate and the
**reachable-cell mask**, which is what decides where a cable may be seeded --
seeding one the arm provably cannot reach would make any task metric meaningless.

Two questions, two modes:

* ``--sweep-mount-height`` picks the carriage height. The gantry's equivalent
  sweep is the reason ``mount_z`` was 1.47 rather than a guess.
* the default grid sweep certifies the work surface at one height, and reports
  the mask.

No Isaac Sim. ``PinocchioArmIK`` needs only numpy and pinocchio, so this runs on
plain Python::

    /isaac-sim/python.sh scripts/bench_reach.py
    /isaac-sim/python.sh scripts/bench_reach.py --sweep-mount-height

Frames, verified against the derived URDF rather than assumed:

* The model is rooted at ``rail_base``, which is **fixed** and world-aligned --
  ``rail_joint`` displaces the tool along frame +Y, and frame +Z is world up. So
  ``p_world = p_root + (rail_x, 0, mount_z)``. Unlike the gantry variant there is
  no 180-degree mount flip to account for anywhere: the bench rail joint's origin
  is identity, which is the whole point of the upright mount.
* ``joint6`` rotates about the axis the tool sits on and does not move the tool
  frame at all; it is still solved for, and still contributes a structural
  near-zero that the conditioning number correctly reflects.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from bench_rail import (
    DEFAULT_MOUNT_Z,
    MAX_REACH_BELOW_MOUNT_M,
    TABLE_HALF_DEPTH_X,
    TABLE_HALF_LENGTH_Y,
    TABLE_TOP_Z,
    BenchRailConfig,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_URDF = REPO_ROOT / "robots" / "rebot_b601" / "bench" / "urdf" / "reBot_B601_Bench.urdf"

RAIL_DOF_NAME = "rail_joint"
ARM_DOF_NAMES = tuple(f"joint{i}" for i in range(1, 7))
CHAIN_DOF_NAMES = (RAIL_DOF_NAME, *ARM_DOF_NAMES)

# Measured live on the B601 by commanding the fingers open/closed and reading the
# gripper_left/gripper_right link poses: the finger midpoint sits this far along
# the EEF's local -X from gripper_link's own origin. Restated here rather than
# imported because rebot_vr_teleop needs a SimulationApp; tests/test_bench_reach
# asserts the two still agree, the same way the kitchen sweep did.
#
# Note this offset is **horizontal** in the pose this module solves: the hand is
# held flat and reaches in sideways, so the fingers are displaced across the
# bench rather than down it, and this does NOT enter the tool's target height.
GRIPPER_FINGER_OFFSET_M = 0.042
# Nominal cable radius and connector height, restated from CableConfig and
# ConnectorConfig for the same reason.
NOMINAL_CABLE_RADIUS_M = 0.004
NOMINAL_CONNECTOR_HEIGHT_M = 0.070
NOMINAL_CONNECTOR_GRASP_HEIGHT_M = 0.044

# The floor SINGULARITY_FLOOR guards on the live path (rebot_vr_teleop.py). Any
# cell whose best solution sits under this is unusable, not merely poor.
SINGULARITY_FLOOR = 2e-3

# Yaw is a *free* parameter for a reachability map: a wire can lie in any
# direction on the bench, and the jaws only have to close across whatever
# direction it happens to run. Ordered outward from 0 degrees -- the jaws then
# spread along world X, closing across a cable running along world Y, which is
# the table's long axis and the one the rail carries, so it is the orientation
# most cable runs take here.
DEFAULT_YAWS = tuple(
    math.radians(d) for d in sorted(range(0, 180, 15), key=lambda d: abs(((d + 180) % 360) - 180))
)


def pinch_tool_rotation(yaw: float) -> np.ndarray:
    """World rotation for a **side** pinch: hand held flat, reaching in level.

    **This is not the obvious pose, and the obvious pose does not exist.** The
    natural way to pick a wire off a bench is straight down -- tool-local -X, the
    reach axis the fingers extend along, aimed at the floor. Sampling 400k
    configurations of this derived URDF says the upright B601 cannot do that
    anywhere near its own bench. Best alignment of each tool axis with world
    down, by tool height relative to the mounting plane:

        tool z (rel. mount)   -X (reach axis)   -Z / +-Y
        -0.20 .. -0.10              0.006         1.000
        -0.05 ..  0.00              0.325         1.000
        +0.00 .. +0.10              0.586         1.000
        +0.30 .. +0.60              1.000         1.000

    The reach axis only comes level with vertical when the tool is **0.3 m above
    its own mount**, a third of a metre over a bench the robot is standing on.
    Below that it is 70 degrees off. This is the same ``joint2``/``joint3``
    upper-bound-of-0 coupling the kitchen build hit -- pointing the wrist along
    the reach axis and reaching out draw on the same joint range -- and it
    **survives the mount flip**: the inverted gantry measured 0.679 at wiping
    height and could only reach 1.000 at z >= 1.276, a third of a metre above
    *its* work surface. Same structure, same number, other way up. Predicting
    that the upright mount would reverse it was wrong, and the sweep said so: a
    top-down grid solved **0 of 16** sampled cells at every carriage height tried.

    The fix is the one the wipe pad needed, adapted. There the answer was to
    remount the tool on the side of the wrist so the *free* axis did the work.
    Jaws cannot be remounted, so here the **approach** moves instead: hold the
    hand flat with local -Z down -- an axis that reaches 1.000 at bench height --
    and come in level, with the jaws spreading horizontally across the wire.
    Measured on the same cells: **16 of 16, median min_sv 0.1499**.

    So local +Z maps to world +Z, ``yaw`` aims the finger-spread axis in the
    horizontal plane, and the approach direction (local -X) is horizontal too. At
    ``yaw = 0`` the jaws spread along world X and close across a cable running
    along world Y.
    """
    e_z = np.array([0.0, 0.0, 1.0])
    e_y = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    e_x = np.cross(e_y, e_z)
    return np.column_stack((e_x, e_y, e_z))


@dataclass(frozen=True)
class ReachGridConfig:
    """A lattice over the work surface, and the pose to test at each cell.

    ``cell`` is deliberately coarse: this is a map of where the arm can work, not
    a per-millimetre test, and every cell costs a full IK solve.
    """

    cell: float = 0.03
    x_min: float = -TABLE_HALF_DEPTH_X
    x_max: float = TABLE_HALF_DEPTH_X
    y_min: float = -TABLE_HALF_LENGTH_Y
    y_max: float = TABLE_HALF_LENGTH_Y
    surface_z: float = TABLE_TOP_Z
    # gripper_link's origin height above the surface for a pinch. The hand comes
    # in level, so the finger offset is horizontal and does not enter this: the
    # tool frame simply sits at the height of the thing being grasped, which is
    # the end connector's own centre.
    #
    # Kinematics does not constrain this. Scanned from 4 mm to 100 mm above the
    # table, every height solved 16/16 with median min_sv 0.145..0.176.
    #
    # The **gripper body** does constrain it, and that only showed up in the
    # composed scene: held flat, the hand fouls the bench below about 0.040 m and
    # stops tracking its target entirely by 0.010 m. So this is the connector's
    # own grasp band rather than anything derived from the cable, and a target
    # lower than it is reachable on paper and untouchable in fact -- see
    # cable.GRIPPER_BENCH_CLEARANCE_M.
    tool_standoff: float = NOMINAL_CONNECTOR_GRASP_HEIGHT_M
    yaws: tuple[float, ...] = field(default_factory=lambda: DEFAULT_YAWS)
    mount_z: float = DEFAULT_MOUNT_Z
    rail_x: float = field(default_factory=lambda: BenchRailConfig().rail_x)
    rail_travel: float = field(default_factory=lambda: BenchRailConfig().travel)
    # Keep the sweep off the very edge of the table and out from under the rail
    # hardware. A cable seeded in either place is not a task, it is a fall.
    edge_margin: float = 0.03
    rail_clearance: float = 0.06

    def __post_init__(self) -> None:
        if self.cell <= 0.0:
            raise ValueError(f"cell must be positive, got {self.cell}")
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("grid bounds must be increasing")
        if self.cell > min(self.x_max - self.x_min, self.y_max - self.y_min):
            raise ValueError(f"cell {self.cell} does not fit inside the grid bounds")
        if not self.yaws:
            raise ValueError("at least one yaw must be swept")
        if self.mount_z <= self.surface_z:
            raise ValueError(f"mount_z {self.mount_z} is at or below the table at {self.surface_z}")
        if self.mount_z - self.surface_z >= MAX_REACH_BELOW_MOUNT_M:
            raise ValueError(
                f"mount_z {self.mount_z} puts the table {self.mount_z - self.surface_z:.3f} m below "
                f"the mounting plane, past the arm's {MAX_REACH_BELOW_MOUNT_M} m downward reach"
            )
        if self.rail_travel <= 0.0:
            raise ValueError(f"rail_travel must be positive, got {self.rail_travel}")
        if self.edge_margin < 0.0 or self.rail_clearance < 0.0:
            raise ValueError("margins must be non-negative")

    @property
    def nx(self) -> int:
        return max(1, int(round((self.x_max - self.x_min) / self.cell)))

    @property
    def ny(self) -> int:
        return max(1, int(round((self.y_max - self.y_min) / self.cell)))

    @property
    def pinch_z(self) -> float:
        """World Z to command ``gripper_link`` to for a pinch on the surface."""
        return self.surface_z + self.tool_standoff

    @property
    def mount_drop(self) -> float:
        return self.mount_z - self.surface_z

    def cell_center(self, index: int) -> tuple[float, float]:
        i, j = self.cell_ij(index)
        return (self.x_min + (i + 0.5) * self.cell, self.y_min + (j + 0.5) * self.cell)

    def cell_ij(self, index: int) -> tuple[int, int]:
        if not 0 <= index < self.nx * self.ny:
            raise IndexError(f"cell {index} outside grid of {self.nx * self.ny}")
        return (index % self.nx, index // self.nx)

    def cell_index(self, i: int, j: int) -> int:
        if not (0 <= i < self.nx and 0 <= j < self.ny):
            raise IndexError(f"cell ({i}, {j}) outside {self.nx}x{self.ny} grid")
        return j * self.nx + i


def is_under_rail(x: float, config: ReachGridConfig) -> bool:
    """True where the rail hardware stands, so nothing can be placed there."""
    return abs(x - config.rail_x) <= config.rail_clearance


def is_off_table(x: float, y: float, config: ReachGridConfig) -> bool:
    """True too close to an edge for anything to rest safely."""
    return (
        abs(x) > TABLE_HALF_DEPTH_X - config.edge_margin
        or abs(y) > TABLE_HALF_LENGTH_Y - config.edge_margin
    )


def workable_cells(config: ReachGridConfig) -> frozenset[int]:
    """Cells that are usable work surface, before any reachability question.

    Excludes the rail footprint and an edge margin. Does **not** exclude cells
    outside the rail's travel: whether the arm's own reach covers the ends of the
    table beyond where the carriage can go is exactly what the sweep is here to
    measure, so pre-filtering on it would bake in the assumption instead of
    testing it.
    """
    cells = []
    for index in range(config.nx * config.ny):
        x, y = config.cell_center(index)
        if is_under_rail(x, config) or is_off_table(x, y, config):
            continue
        cells.append(index)
    return frozenset(cells)


@dataclass
class CellReach:
    """The best solution found at one cell, over every yaw tried."""

    index: int
    x: float
    y: float
    solved: bool = False
    yaw: float = 0.0
    ik_error: float = float("inf")
    iterations: int = 0
    min_sv: float = 0.0
    rail: float = 0.0
    q: np.ndarray | None = None


@dataclass
class SweepResult:
    config: ReachGridConfig
    cells: list[CellReach] = field(default_factory=list)

    @property
    def solved(self) -> list[CellReach]:
        return [c for c in self.cells if c.solved]

    @property
    def solved_fraction(self) -> float:
        return len(self.solved) / len(self.cells) if self.cells else 0.0

    @property
    def median_min_sv(self) -> float:
        values = sorted(c.min_sv for c in self.solved)
        return float(np.median(values)) if values else 0.0

    @property
    def worst_min_sv(self) -> float:
        values = [c.min_sv for c in self.solved]
        return min(values) if values else 0.0

    @property
    def ill_conditioned(self) -> list[CellReach]:
        return [c for c in self.solved if c.min_sv < SINGULARITY_FLOOR]

    def reachable_mask(self) -> frozenset[int]:
        return frozenset(c.index for c in self.solved)

    def reachable_bounds(self) -> tuple[float, float, float, float]:
        """``(x_min, x_max, y_min, y_max)`` of the solved cells. Bounds seeding."""
        solved = self.solved
        if not solved:
            return (0.0, 0.0, 0.0, 0.0)
        xs = [c.x for c in solved]
        ys = [c.y for c in solved]
        return (min(xs), max(xs), min(ys), max(ys))


def _serpentine(config: ReachGridConfig, cells: frozenset[int]) -> list[int]:
    """Cells ordered so consecutive entries are adjacent, for warm-starting.

    Sweeping in raster order would jump the full table depth between rows and
    throw away the previous solution, which is both slower and less like the
    continuous motion the arm will actually make.
    """
    ordered: list[int] = []
    for j in range(config.ny):
        row = [config.cell_index(i, j) for i in range(config.nx)]
        if j % 2:
            row.reverse()
        ordered.extend(index for index in row if index in cells)
    return ordered


def sweep(
    config: ReachGridConfig,
    *,
    urdf_path: Path = BENCH_URDF,
    restarts: int = 20,
    seed: int = 0,
    sv_target: float = 0.10,
    verbose: bool = False,
) -> SweepResult:
    """Solve a top-down pinch at every workable cell, over every yaw, multi-start.

    Seeding is the whole game here, and that is a measured claim rather than
    caution. On this arm the solutions can sit at joint values a hand-picked seed
    does not come close to, and ``PinocchioArmIK``'s line search correctly
    refuses to take a step that worsens the error -- so a bad seed does not
    converge slowly, it **terminates immediately**. Hence: warm-start from the
    previous cell first (cheap, and usually enough because the sweep walks a
    serpentine path), then fall back to uniform random restarts inside the joint
    limits.

    Among solutions, keep the **best-conditioned** one rather than the first
    found. On the kitchen sweep taking whichever turned up first was on its own
    enough to drag a cell to min_sv 0.0010, under SINGULARITY_FLOOR, while a 0.15
    solution existed at the same cell.

    ``sv_target`` is an early-out: once a yaw yields a solution at least that
    well conditioned, later yaws are not tried. It trades a little optimality for
    a large constant factor, and it is set to the gate value so the sweep never
    stops short of what it is being asked to certify.
    """
    import pinocchio as pin

    from arm_ik import PinocchioArmIK

    if not urdf_path.is_file():
        raise FileNotFoundError(
            f"derived bench URDF missing: {urdf_path}\n"
            "Run the teleop entrypoint once to build it, or call bench_robot.build_bench_urdf()."
        )
    solver = PinocchioArmIK(str(urdf_path), list(CHAIN_DOF_NAMES))
    lower, upper = solver.controlled_limits
    rng = np.random.default_rng(seed)
    root_offset = np.array([config.rail_x, 0.0, config.mount_z])

    cells = workable_cells(config)
    by_index = {}
    for index in sorted(cells):
        x, y = config.cell_center(index)
        by_index[index] = CellReach(index=index, x=x, y=y)

    previous_q: np.ndarray | None = None
    for index in _serpentine(config, cells):
        cell = by_index[index]
        target_p = np.array([cell.x, cell.y, config.pinch_z]) - root_offset
        # The rail is the axis that carries the table's 2.47 m length, so seed it
        # at the target's own Y rather than asking a 6-DOF arm to walk it there.
        rail_seed = float(np.clip(cell.y, -config.rail_travel, config.rail_travel))
        for yaw in config.yaws:
            target = pin.SE3(pinch_tool_rotation(yaw), target_p)
            seeds = []
            if previous_q is not None:
                warm = previous_q.copy()
                warm[0] = rail_seed
                seeds.append(warm)
            for _ in range(restarts):
                candidate = rng.uniform(lower, upper)
                candidate[0] = rail_seed
                seeds.append(candidate)
            for candidate in seeds:
                q = solver.solve(target, candidate)
                if solver.last_success:
                    min_sv = solver.min_singular_value(q)
                    if min_sv > cell.min_sv:
                        cell.solved = True
                        cell.ik_error = solver.last_error
                        cell.iterations = solver.last_iterations
                        cell.yaw = yaw
                        cell.rail = float(q[0])
                        cell.q = q.copy()
                        cell.min_sv = min_sv
                elif not cell.solved and solver.last_error < cell.ik_error:
                    # Only worth recording while nothing has solved yet: it is what
                    # the failure report leans on to say how close the arm got.
                    cell.ik_error = solver.last_error
                    cell.iterations = solver.last_iterations
                    cell.yaw = yaw
                    cell.rail = float(q[0])
                    cell.min_sv = 0.0
            if cell.solved and cell.min_sv >= sv_target:
                break
        if not cell.solved:
            cell.min_sv = 0.0
        if cell.solved and cell.q is not None:
            previous_q = cell.q
        if verbose:
            state = "ok " if cell.solved else "FAIL"
            print(
                f"[bench_reach] {state} cell={index:5d} x={cell.x:+.3f} y={cell.y:+.3f} "
                f"yaw={math.degrees(cell.yaw):5.1f} err={cell.ik_error:.2e} min_sv={cell.min_sv:.4f} "
                f"rail={cell.rail:+.3f} iters={cell.iterations}",
                flush=True,
            )

    result = SweepResult(config=config)
    result.cells = [by_index[i] for i in sorted(cells)]
    return result


def report(result: SweepResult, *, solved_gate: float = 0.95, min_sv_gate: float = 0.10) -> bool:
    """Print the Stage-0 gate numbers. Returns True when every gate passes."""
    config = result.config
    total = len(result.cells)
    solved = result.solved
    failed = [c for c in result.cells if not c.solved]
    ill = result.ill_conditioned
    rail_needed = [abs(c.rail) for c in solved]

    print(
        f"[bench_reach] grid {config.nx}x{config.ny} cell={config.cell:.3f} m "
        f"mount_z={config.mount_z:.4f} (table {config.mount_drop:.4f} m below it) "
        f"pinch_z={config.pinch_z:.4f} yaws={[round(math.degrees(y)) for y in config.yaws]}",
        flush=True,
    )
    print(
        f"[bench_reach] workable cells={total} solved={len(solved)} "
        f"({result.solved_fraction * 100:.1f}%)",
        flush=True,
    )
    if solved:
        svs = sorted(c.min_sv for c in solved)
        print(
            f"[bench_reach] min_sv median={result.median_min_sv:.4f} "
            f"p05={svs[len(svs) // 20]:.4f} min={svs[0]:.4f} max={svs[-1]:.4f}",
            flush=True,
        )
        print(
            f"[bench_reach] rail excursion max={max(rail_needed):.3f} m "
            f"(travel limit {config.rail_travel:.2f})",
            flush=True,
        )
        x0, x1, y0, y1 = result.reachable_bounds()
        print(
            f"[bench_reach] reachable bounds x[{x0:+.3f},{x1:+.3f}] y[{y0:+.3f},{y1:+.3f}]",
            flush=True,
        )
    if solved:
        from collections import Counter

        used = Counter(round(math.degrees(c.yaw)) for c in solved)
        top = ", ".join(f"{deg}deg x{n}" for deg, n in used.most_common(5))
        print(f"[bench_reach] yaws used: {top}", flush=True)
    if failed:
        xs = sorted({round(c.x, 3) for c in failed})
        ys = sorted(c.y for c in failed)
        print(
            f"[bench_reach] {len(failed)} unreachable; x in {xs[:6]}{'...' if len(xs) > 6 else ''} "
            f"y in [{ys[0]:+.3f}, {ys[-1]:+.3f}]",
            flush=True,
        )

    checks = {
        f"solved >= {solved_gate:.0%}": result.solved_fraction >= solved_gate,
        f"median min_sv >= {min_sv_gate:.2f}": result.median_min_sv >= min_sv_gate,
        f"no cell under SINGULARITY_FLOOR {SINGULARITY_FLOOR:.0e}": not ill,
    }
    for label, ok in checks.items():
        print(f"[bench_reach] {'PASS' if ok else 'FAIL'}: {label}", flush=True)
    passed = all(checks.values())
    print(
        f"[bench_reach] {'PASS' if passed else 'FAIL'}: reachability sweep "
        f"solved={result.solved_fraction:.3f} median_min_sv={result.median_min_sv:.4f} "
        f"ill_conditioned={len(ill)}",
        flush=True,
    )
    return passed


def sweep_mount_heights(
    heights: tuple[float, ...],
    *,
    cell: float,
    restarts: int,
    seed: int,
    sv_target: float,
    y_limit: float | None = None,
) -> list[tuple[float, SweepResult]]:
    """Run the grid sweep at several carriage heights and tabulate the outcome.

    This is the bench equivalent of the gantry's own mount-height table, and it
    exists for the same reason: on that arm the height was the difference between
    100% of the surface reachable and *none* of it, and no amount of reasoning
    from link lengths would have found the edge.
    """
    rows: list[tuple[float, SweepResult]] = []
    limit = y_limit if y_limit is not None else TABLE_HALF_LENGTH_Y
    for mount_z in heights:
        config = ReachGridConfig(
            cell=cell,
            y_min=-limit,
            y_max=limit,
            mount_z=mount_z,
            rail_x=BenchRailConfig().rail_x,
            rail_travel=BenchRailConfig().travel,
        )
        result = sweep(config, restarts=restarts, seed=seed, sv_target=sv_target)
        rows.append((mount_z, result))
        print(
            f"[bench_reach] mount_z={mount_z:.4f} drop={config.mount_drop:.4f} "
            f"solved={result.solved_fraction * 100:5.1f}% "
            f"median_min_sv={result.median_min_sv:.4f} worst={result.worst_min_sv:.4f}",
            flush=True,
        )
    print("[bench_reach] --- mount height sweep ---", flush=True)
    print("[bench_reach] | mount_z | drop | solved | median min_sv | worst min_sv |", flush=True)
    print("[bench_reach] |---|---|---|---|---|", flush=True)
    for mount_z, result in rows:
        drop = mount_z - TABLE_TOP_Z
        print(
            f"[bench_reach] | {mount_z:.4f} | {drop:.3f} | {result.solved_fraction * 100:.1f}% | "
            f"{result.median_min_sv:.4f} | {result.worst_min_sv:.4f} |",
            flush=True,
        )
    best = max(rows, key=lambda row: (row[1].solved_fraction, row[1].median_min_sv))
    print(
        f"[bench_reach] peak: mount_z={best[0]:.4f} solved={best[1].solved_fraction * 100:.1f}% "
        f"median_min_sv={best[1].median_min_sv:.4f}",
        flush=True,
    )
    return rows


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cell", type=float, default=0.03, help="grid cell size in metres (default 0.03)")
    parser.add_argument(
        "--mount-z",
        type=float,
        default=DEFAULT_MOUNT_Z,
        help=f"carriage mounting-plane height (default {DEFAULT_MOUNT_Z:.4f}, the beam resting on the table)",
    )
    parser.add_argument(
        "--sweep-mount-height",
        action="store_true",
        help="sweep carriage height instead of certifying one, and print the table",
    )
    parser.add_argument(
        "--mount-heights",
        type=float,
        nargs="+",
        default=None,
        help="explicit heights for --sweep-mount-height (default: table top + 0.02 .. 0.34)",
    )
    parser.add_argument(
        "--yaws",
        type=float,
        nargs="+",
        default=None,
        help="tool yaws to try, in degrees, in order of preference (default: 0 first, then outward)",
    )
    parser.add_argument("--y-limit", type=float, default=None, help="restrict the sweep to |y| <= this")
    parser.add_argument(
        "--sv-target",
        type=float,
        default=0.10,
        help="stop searching a cell once a solution this well conditioned is found (default 0.10)",
    )
    parser.add_argument("--restarts", type=int, default=20, help="random IK restarts per yaw (default 20)")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for the restarts, so runs reproduce")
    parser.add_argument("--verbose", action="store_true", help="print every cell")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    limit = args.y_limit if args.y_limit is not None else TABLE_HALF_LENGTH_Y

    if args.sweep_mount_height:
        heights = (
            tuple(args.mount_heights)
            if args.mount_heights
            else tuple(round(TABLE_TOP_Z + d, 4) for d in (0.02, 0.06, 0.10, 0.16, 0.22, 0.28, 0.34))
        )
        rows = sweep_mount_heights(
            heights,
            cell=args.cell,
            restarts=args.restarts,
            seed=args.seed,
            sv_target=args.sv_target,
            y_limit=limit,
        )
        return 0 if any(r.solved_fraction > 0.0 for _, r in rows) else 1

    config = ReachGridConfig(
        cell=args.cell,
        y_min=-limit,
        y_max=limit,
        mount_z=args.mount_z,
        rail_x=BenchRailConfig().rail_x,
        rail_travel=BenchRailConfig().travel,
        yaws=tuple(math.radians(y) for y in args.yaws) if args.yaws else DEFAULT_YAWS,
    )
    result = sweep(
        config,
        restarts=args.restarts,
        seed=args.seed,
        sv_target=args.sv_target,
        verbose=args.verbose,
    )
    return 0 if report(result) else 1


if __name__ == "__main__":
    raise SystemExit(main())
