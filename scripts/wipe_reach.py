"""Stage-0 reachability sweep: can the tool hold a wiping pose across the counter?

`OverhangConfig`'s docstring records a mount-height sweep measuring the fraction
of *sampled configurations* whose tool lands within a radius of the base. That is
a weaker claim than the one wiping actually needs, which is:

    at every point of the countertop, does an IK solution exist that puts the
    tool's reach axis straight down at wiping height, and is it well conditioned?

Orientation constraints shrink a reachable set substantially, so the two numbers
can disagree badly. This module answers the second question directly, by solving
full-pose IK on a grid over the counter and reporting where it succeeds and how
well conditioned the solution is. Its output is both a PASS/FAIL gate and the
**reachable-cell mask**, which is what decides where dirt may be seeded -- seeding
dirt the arm provably cannot reach would put a permanent ceiling on coverage and
make the success threshold meaningless.

No Isaac Sim. `PinocchioArmIK` needs only numpy and pinocchio, so this runs on
plain Python::

    /isaac-sim/python.sh scripts/wipe_reach.py --mount-z 1.47

Frames, verified against the derived URDF rather than assumed:

* The model is rooted at ``rail_base``, which is **fixed** and world-aligned --
  ``rail_joint`` displaces the tool along frame +Y, and frame +Z is world up. So
  ``p_world = p_root + (rail_x, 0, mount_z)`` and nothing here needs the 180
  degree mount flip, which lives below the root in ``rail_joint``'s origin.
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

from kitchen_props import COUNTER_FRONT_X, EXISTING_PROPS, SINK_X_RANGE, SINK_Y_RANGE, KitchenPropsConfig
from overhang_rail import COUNTER_BACK_X, COUNTER_HALF_LENGTH_Y, COUNTER_TOP_Z, OverhangConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
GANTRY_URDF = REPO_ROOT / "robots" / "rebot_b601" / "gantry" / "urdf" / "reBot_B601_Gantry.urdf"

RAIL_DOF_NAME = "rail_joint"
ARM_DOF_NAMES = tuple(f"joint{i}" for i in range(1, 7))
CHAIN_DOF_NAMES = (RAIL_DOF_NAME, *ARM_DOF_NAMES)

# Sponge stack: gripper_link origin -> contact face, minus the nominal preload.
# Restated from SpongeConfig's mount_standoff (0.075) + thickness (0.040) -
# q_target (0.010). wipe_tool.py does not exist yet at Stage 0; when it does,
# tests/test_wipe_reach.py asserts these still agree, in the same style as
# test_kitchen_props.test_gripper_numbers_match_the_teleop_module.
TOOL_STANDOFF_M = 0.105

# The floor SINGULARITY_FLOOR guards on the live path (rebot_vr_teleop.py). Any
# cell whose best solution sits under this is unusable, not merely poor.
SINGULARITY_FLOOR = 2e-3

# Yaw is a *free* parameter for wiping: the pad is a rectangle, so any yaw that
# puts it flat is a valid wipe, and only the footprint orientation changes.
# Demanding one specific yaw is what made the first version of this sweep report
# 0% reachable. Ordered outward from 90 degrees -- the pad length then runs along
# world Y, the counter's long axis and the one the rail carries -- because that
# yaw solves everywhere measured, so the first try usually succeeds.
DEFAULT_YAWS = tuple(
    math.radians(d) for d in sorted(range(0, 360, 15), key=lambda d: abs(((d - 90 + 180) % 360) - 180))
)


def wipe_tool_rotation(yaw: float) -> np.ndarray:
    """World rotation putting the sponge's contact face flat on the counter.

    **The face normal is tool-local -Z, not the -X reach axis, and that is a
    measured constraint rather than a style choice.** Sampling 600k configurations
    at wiping height (root z = -0.4379, i.e. world 1.0321) shows how far each
    tool-local axis can be tipped toward world-down there:

        local -X (the reach axis, where a hanging sponge would sit): 0.679
        local -Z / +Z / -Y / +Y:                                     1.000

    0.679 is roughly 47 degrees off vertical -- an edge-digging pose, not a wipe.
    The cause is the same `joint2`/`joint3` upper-bound-of-0 that shapes
    everything else on this arm: pointing the wrist down and reaching down draw
    on the same joint range, so the tool can be straight down (achievable only
    at world z >= 1.276, a third of a metre *above* the counter) or down at the
    counter, but not both. A sponge hanging off the end of the wrist therefore
    cannot wipe this counter at any mount height that also clears it.

    Mounting the pad on the *side* of the wrist -- face normal along tool-local
    -Z -- removes the coupling entirely, because local Z is free: local Y is the
    finger-spread axis (`_run_grasp_test` derives the fingers spreading along
    local +Y), and local X is the reach axis. With the face normal on -Z the
    required tool pose collapses to a plain yaw about world Z.

    So: local +Z maps to world +Z, and ``yaw`` rotates the face in the plane.
    The sponge's length then lies along local X and its width along local Y, so
    at ``yaw = 0`` they run along world X and Y respectively -- the same footprint
    orientation a hanging pad would have had, which keeps the coverage geometry
    unchanged.
    """
    e_z = np.array([0.0, 0.0, 1.0])
    e_x = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    e_y = np.cross(e_z, e_x)
    return np.column_stack((e_x, e_y, e_z))


@dataclass(frozen=True)
class ReachGridConfig:
    """A lattice over the countertop, and the pose to test at each cell.

    ``cell`` is deliberately coarser than the dirt grid's 0.012 m: this is a map
    of where the arm can work, not a per-speck test, and every cell costs a full
    IK solve. The dirt mask is derived by sampling this one, not by re-solving.
    """

    cell: float = 0.03
    x_min: float = COUNTER_BACK_X
    x_max: float = COUNTER_FRONT_X
    y_min: float = -COUNTER_HALF_LENGTH_Y
    y_max: float = COUNTER_HALF_LENGTH_Y
    surface_z: float = COUNTER_TOP_Z
    tool_standoff: float = TOOL_STANDOFF_M
    yaws: tuple[float, ...] = field(default_factory=lambda: DEFAULT_YAWS)
    mount_z: float = 1.47
    rail_x: float = 0.0
    rail_travel: float = 1.25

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
            raise ValueError(f"mount_z {self.mount_z} is at or below the counter at {self.surface_z}")
        if self.rail_travel <= 0.0:
            raise ValueError(f"rail_travel must be positive, got {self.rail_travel}")

    @property
    def nx(self) -> int:
        return max(1, int(round((self.x_max - self.x_min) / self.cell)))

    @property
    def ny(self) -> int:
        return max(1, int(round((self.y_max - self.y_min) / self.cell)))

    @property
    def wipe_z(self) -> float:
        """World Z to command ``gripper_link`` to while wiping."""
        return self.surface_z + self.tool_standoff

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


def is_over_sink(x: float, y: float) -> bool:
    """True where the countertop is cut away for the basin -- nothing to wipe."""
    return SINK_X_RANGE[0] <= x <= SINK_X_RANGE[1] and SINK_Y_RANGE[0] <= y <= SINK_Y_RANGE[1]


def is_under_prop(x: float, y: float, props: tuple[tuple[float, float, float], ...], clearance: float = 0.0) -> bool:
    """True inside any prop's footprint disc, inflated by ``clearance``."""
    return any(math.hypot(x - px, y - py) <= radius + clearance for px, py, radius in props)


def default_prop_discs(config: KitchenPropsConfig | None = None) -> tuple[tuple[float, float, float], ...]:
    """Every prop footprint as ``(x, y, radius)``, from the one place they are declared.

    Reads `KitchenPropsConfig` rather than restating placements: those coordinates
    already pass `_validate_placement`, and a second copy would drift.
    """
    config = config or KitchenPropsConfig()
    placements = (*config.thali_placements, *config.mug_placements, *EXISTING_PROPS)
    return tuple((p.x, p.y, p.footprint_radius) for p in placements)


def wipeable_cells(config: ReachGridConfig, props: tuple[tuple[float, float, float], ...] = ()) -> frozenset[int]:
    """Cells that are countertop worth wiping, before any reachability question.

    Excludes the sink cutout and any prop footprint. Does **not** exclude cells
    outside the rail's travel: whether the tool can reach past the rail limits is
    exactly what the sweep is here to measure, so pre-filtering on it would bake
    in the assumption instead of testing it.
    """
    cells = []
    for index in range(config.nx * config.ny):
        x, y = config.cell_center(index)
        if is_over_sink(x, y) or is_under_prop(x, y, props):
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
    def ill_conditioned(self) -> list[CellReach]:
        return [c for c in self.solved if c.min_sv < SINGULARITY_FLOOR]

    def reachable_mask(self) -> frozenset[int]:
        return frozenset(c.index for c in self.solved)


def _serpentine(config: ReachGridConfig, cells: frozenset[int]) -> list[int]:
    """Cells ordered so consecutive entries are adjacent, for warm-starting.

    Sweeping in raster order would jump the full counter width between rows and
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
    urdf_path: Path = GANTRY_URDF,
    props=None,
    restarts: int = 20,
    seed: int = 0,
    sv_target: float = 0.10,
    verbose: bool = False,
) -> SweepResult:
    """Solve a pad-flat pose at every wipeable cell, over every yaw, multi-start.

    Seeding is the whole game here. This arm's solutions at wiping height sit at
    joint values a hand-picked seed does not come close to (`joint5` near -1.5,
    `joint6` near +2.6), and `PinocchioArmIK`'s line search correctly refuses to
    take a step that worsens the error -- so a bad seed does not converge slowly,
    it terminates immediately. Hence: warm-start from the previous cell first
    (cheap, and usually enough because the sweep walks a serpentine path), then
    fall back to uniform random restarts inside the joint limits.

    ``sv_target`` is an early-out: once a yaw yields a solution at least that
    well conditioned, later yaws are not tried. It trades a little optimality
    for a large constant factor, and it is set to the gate value so the sweep
    never stops short of what it is being asked to certify.
    """
    import pinocchio as pin

    from arm_ik import PinocchioArmIK

    if not urdf_path.is_file():
        raise FileNotFoundError(
            f"derived gantry URDF missing: {urdf_path}\n"
            "Run the teleop entrypoint once to build it, or call gantry_robot.build_gantry_urdf()."
        )
    props = default_prop_discs() if props is None else props
    solver = PinocchioArmIK(str(urdf_path), list(CHAIN_DOF_NAMES))
    lower, upper = solver.controlled_limits
    rng = np.random.default_rng(seed)
    root_offset = np.array([config.rail_x, 0.0, config.mount_z])

    cells = wipeable_cells(config, props)
    by_index = {}
    for index in sorted(cells):
        x, y = config.cell_center(index)
        by_index[index] = CellReach(index=index, x=x, y=y)

    previous_q: np.ndarray | None = None
    for index in _serpentine(config, cells):
        cell = by_index[index]
        target_p = np.array([cell.x, cell.y, config.wipe_z]) - root_offset
        # The rail is the axis that carries the counter's 3 m length, so seed it
        # at the target's own Y rather than asking a 6-DOF arm to walk it there.
        rail_seed = float(np.clip(cell.y, -config.rail_travel, config.rail_travel))
        for yaw in config.yaws:
            target = pin.SE3(wipe_tool_rotation(yaw), target_p)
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
                    # Among solutions, prefer the best-conditioned one rather than
                    # the first found. Yaw and seed are both free, so a cell that
                    # happens to solve in a near-singular pose will usually also
                    # solve in a comfortable one -- and taking whichever turned up
                    # first was enough on its own to drag a cell under
                    # SINGULARITY_FLOOR while a min_sv 0.15 solution existed.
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
                f"[wipe_reach] {state} cell={index:5d} x={cell.x:+.3f} y={cell.y:+.3f} "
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
        f"[wipe_reach] grid {config.nx}x{config.ny} cell={config.cell:.3f} m "
        f"mount_z={config.mount_z:.3f} wipe_z={config.wipe_z:.4f} "
        f"yaws={[round(math.degrees(y)) for y in config.yaws]}",
        flush=True,
    )
    print(f"[wipe_reach] wipeable cells={total} solved={len(solved)} ({result.solved_fraction * 100:.1f}%)", flush=True)
    if solved:
        svs = sorted(c.min_sv for c in solved)
        print(
            f"[wipe_reach] min_sv median={result.median_min_sv:.4f} "
            f"p05={svs[len(svs) // 20]:.4f} min={svs[0]:.4f} max={svs[-1]:.4f}",
            flush=True,
        )
        print(
            f"[wipe_reach] rail excursion max={max(rail_needed):.3f} m "
            f"(travel limit {config.rail_travel:.2f})",
            flush=True,
        )
    if solved:
        from collections import Counter

        used = Counter(round(math.degrees(c.yaw)) for c in solved)
        top = ", ".join(f"{deg}deg x{n}" for deg, n in used.most_common(5))
        print(f"[wipe_reach] yaws used: {top}", flush=True)
    if failed:
        xs = sorted({round(c.x, 3) for c in failed})
        ys = sorted(c.y for c in failed)
        print(
            f"[wipe_reach] {len(failed)} unreachable; x in {xs[:6]}{'...' if len(xs) > 6 else ''} "
            f"y in [{ys[0]:+.3f}, {ys[-1]:+.3f}]",
            flush=True,
        )

    checks = {
        f"solved >= {solved_gate:.0%}": result.solved_fraction >= solved_gate,
        f"median min_sv >= {min_sv_gate:.2f}": result.median_min_sv >= min_sv_gate,
        f"no cell under SINGULARITY_FLOOR {SINGULARITY_FLOOR:.0e}": not ill,
    }
    for label, ok in checks.items():
        print(f"[wipe_reach] {'PASS' if ok else 'FAIL'}: {label}", flush=True)
    passed = all(checks.values())
    print(
        f"[wipe_reach] {'PASS' if passed else 'FAIL'}: reachability sweep "
        f"solved={result.solved_fraction:.3f} median_min_sv={result.median_min_sv:.4f} "
        f"ill_conditioned={len(ill)}",
        flush=True,
    )
    return passed


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cell", type=float, default=0.03, help="grid cell size in metres (default 0.03)")
    parser.add_argument(
        "--mount-z",
        type=float,
        default=1.47,
        help="gantry mount height; 1.47 is the measured conditioning optimum, 1.80 the shipped default",
    )
    parser.add_argument(
        "--yaws",
        type=float,
        nargs="+",
        default=None,
        help="tool yaws to try, in degrees, in order of preference (default: 90 first, then outward)",
    )
    parser.add_argument("--y-limit", type=float, default=None, help="restrict the sweep to |y| <= this")
    parser.add_argument("--no-props", action="store_true", help="sweep the bare counter, ignoring prop footprints")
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
    limit = args.y_limit if args.y_limit is not None else COUNTER_HALF_LENGTH_Y
    config = ReachGridConfig(
        cell=args.cell,
        y_min=-limit,
        y_max=limit,
        mount_z=args.mount_z,
        rail_x=OverhangConfig().rail_x,
        yaws=tuple(math.radians(y) for y in args.yaws) if args.yaws else DEFAULT_YAWS,
    )
    result = sweep(
        config,
        props=() if args.no_props else None,
        restarts=args.restarts,
        seed=args.seed,
        sv_target=args.sv_target,
        verbose=args.verbose,
    )
    return 0 if report(result) else 1


if __name__ == "__main__":
    raise SystemExit(main())
