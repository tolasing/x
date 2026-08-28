"""Stage-B kinematic feasibility for the Arctos, in pure Python.

No ``SimulationApp``: like ``bench_reach.py``, this needs only numpy and
pinocchio, so it runs before Isaac Sim is worth starting and gates whether it is.

It answers three questions, in order of how much they decide:

1. **Does the repaired URDF model cleanly?** ``nq == nv`` is the specific thing
   being checked -- ``arm_ik.PinocchioArmIK`` indexes ``q`` by joint ordinal, and
   the ``continuous`` joints upstream ships would have made ``nq = 2 nv``. If this
   fails, nothing else here means anything.

2. **Can the tool point at the bench?** This is the question that cost this
   project the most on the B601, twice. ``CLAUDE.md`` records that the B601's
   reach axis manages only 0.006..0.586 alignment with world down anywhere near
   its own work surface, and only reaches 1.000 a third of a metre *above* its
   mount -- on both mount orientations, having been predicted otherwise. A
   top-down grid solved 0 of 16 cells at every height tried. So this module
   samples the same quantity on the Arctos, in the same height bands, and prints
   it in the same shape, so the two robots read side by side.

3. **How big is the workspace, and how well conditioned?** Reach envelope from
   the same sample, then a real IK spot-check with ``PinocchioArmIK`` at
   bench-plausible heights, scored against ``bench_reach.SINGULARITY_FLOOR``.

Every number here rests on the **assumed** joint limits in
``arctos_robot.JOINT_LIMITS_DEG``. Upstream publishes none and there is no
physical arm to measure. Say so wherever these numbers are quoted.
"""

from __future__ import annotations

import argparse
import math
import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from arctos_robot import (  # noqa: E402
    ARM_JOINT_NAMES,
    JAW_JOINT_NAMES,
    TOOL_LINK_NAME,
    ArctosUrdfConfig,
    build_arctos_urdf,
)
from arm_ik import PinocchioArmIK  # noqa: E402
from bench_reach import SINGULARITY_FLOOR  # noqa: E402
from bench_scene import TABLE_DEPTH, TABLE_LENGTH  # noqa: E402

WORLD_DOWN = np.array([0.0, 0.0, -1.0])

# The bands CLAUDE.md uses for the B601's own down-axis table, reproduced exactly
# so the two are directly comparable. Heights are relative to the mounting plane
# -- for this fixed-base spike that is base_link's own origin.
HEIGHT_BANDS: tuple[tuple[float, float], ...] = (
    (-0.20, -0.10),
    (-0.05, 0.00),
    (0.00, 0.10),
    (0.30, 0.60),
)

PRINCIPAL_AXES: dict[str, np.ndarray] = {
    "+X": np.array([1.0, 0.0, 0.0]),
    "-X": np.array([-1.0, 0.0, 0.0]),
    "+Y": np.array([0.0, 1.0, 0.0]),
    "-Y": np.array([0.0, -1.0, 0.0]),
    "+Z": np.array([0.0, 0.0, 1.0]),
    "-Z": np.array([0.0, 0.0, -1.0]),
}

# Heights to sweep, measured from base_link. A table-mounted arm is bolted to
# the work surface, so its work band is *above* the base plane -- unlike the
# B601, whose rail carriage puts its mount 57 mm above the table and its work
# 57 mm below the mount. Two negatives are kept to show where the arm stops
# being able to reach below its own base plate at all.
BENCH_WORK_HEIGHTS = (-0.06, -0.02, 0.02, 0.06, 0.10, 0.15, 0.25)

# Alignment above which an axis counts as able to point straight down. 0.99 is
# ~8 degrees off vertical; the B601 manages 0.586 at its best bench-height band,
# so nothing here is close to borderline either way.
DOWN_ALIGNED = 0.99


class GripperFrame:
    """The gripper's own orthonormal axes, measured from the URDF.

    The B601 taught this the hard way: its fingers sit 0.042 m out along tool-local
    -X from ``gripper_link``'s origin, and aiming the tool frame at a connector put
    the jaws 42 mm past it, closing on air (``CLAUDE.md``, "The jaws are not at the
    tool frame"). So rather than assume anything about the Arctos, read it off the
    URDF.

    ``spread`` is exact -- it is the jaw joints' own prismatic axis. ``approach``
    is the direction from the tool frame to the finger midpoint, which carries a
    small (7.7 mm) sideways offset that is *not* part of the approach direction,
    so it is orthogonalised against ``spread`` rather than used raw. ``normal``
    completes the triad and is the axis a flat-hand, level approach points down.
    """

    def __init__(self, approach: np.ndarray, spread: np.ndarray, offset: float) -> None:
        self.spread = spread / np.linalg.norm(spread)
        residual = approach - float(np.dot(approach, self.spread)) * self.spread
        norm = float(np.linalg.norm(residual))
        if norm < 1e-9:
            raise RuntimeError("the finger midpoint lies along the jaw travel axis")
        self.approach = residual / norm
        self.normal = np.cross(self.approach, self.spread)
        self.offset = float(offset)

    @property
    def named_axes(self) -> dict[str, np.ndarray]:
        return {
            "approach": self.approach,
            "spread": self.spread,
            "normal": self.normal,
        }


def gripper_frame(urdf_path: Path) -> GripperFrame:
    """Read the jaw joints and build the gripper's measured axis triad."""
    robot = ElementTree.parse(urdf_path).getroot()
    origins = []
    spreads = []
    for name in JAW_JOINT_NAMES:
        joint = robot.find(f"./joint[@name='{name}']")
        if joint is None:
            raise RuntimeError(f"{urdf_path} has no <joint name='{name}'>")
        origin = joint.find("origin")
        axis = joint.find("axis")
        if origin is None or axis is None:
            raise RuntimeError(f"{name} is missing an <origin> or <axis>")
        origins.append(np.array([float(v) for v in origin.get("xyz", "0 0 0").split()]))
        spreads.append(np.array([float(v) for v in axis.get("xyz", "0 0 0").split()]))

    midpoint = np.mean(origins, axis=0)
    # The two jaws travel in opposite directions along one line; either serves.
    return GripperFrame(midpoint, spreads[0], float(np.linalg.norm(midpoint)))


def axis_label(vector: np.ndarray) -> str:
    """Nearest signed principal-axis label, with how far off it is."""
    name, best = max(
        PRINCIPAL_AXES.items(), key=lambda item: float(np.dot(item[1], vector))
    )
    degrees = math.degrees(math.acos(min(1.0, float(np.dot(best, vector)))))
    return f"{name} ({degrees:.1f} deg off)" if degrees > 0.5 else name


def sample_configurations(ik: PinocchioArmIK, count: int, seed: int) -> np.ndarray:
    lower, upper = ik.controlled_limits
    rng = np.random.default_rng(seed)
    return rng.uniform(lower, upper, size=(count, lower.size))


def survey(ik: PinocchioArmIK, samples: np.ndarray, axes: dict[str, np.ndarray]) -> dict:
    """One FK pass: reach envelope and per-band best down-alignment per axis."""
    axis_names = list(axes)
    axis_matrix = np.column_stack([axes[name] for name in axis_names])

    best = {band: dict.fromkeys(axis_names, -1.0) for band in HEIGHT_BANDS}
    counts = dict.fromkeys(HEIGHT_BANDS, 0)
    max_radius = 0.0
    max_z = -math.inf
    min_z = math.inf

    for row in samples:
        pose = ik.forward(row)
        position = np.asarray(pose.translation, dtype=np.float64)
        rotation = np.asarray(pose.rotation, dtype=np.float64)

        max_radius = max(max_radius, float(math.hypot(position[0], position[1])))
        z = float(position[2])
        max_z = max(max_z, z)
        min_z = min(min_z, z)

        # rotation @ axis is that tool axis in world; dot with world down.
        alignment = WORLD_DOWN @ (rotation @ axis_matrix)
        for band in HEIGHT_BANDS:
            if band[0] <= z < band[1]:
                counts[band] += 1
                row_best = best[band]
                for name, value in zip(axis_names, alignment):
                    if value > row_best[name]:
                        row_best[name] = float(value)

    return {
        "axis_names": axis_names,
        "best": best,
        "counts": counts,
        "max_radius": max_radius,
        "max_z": max_z,
        "min_z": min_z,
    }


def _frame_from(
    local_a: np.ndarray,
    world_a: np.ndarray,
    local_b: np.ndarray,
    world_b: np.ndarray,
) -> np.ndarray:
    """Rotation mapping two orthonormal local axes onto two orthonormal world ones."""
    local = np.column_stack((local_a, local_b, np.cross(local_a, local_b)))
    world = np.column_stack((world_a, world_b, np.cross(world_a, world_b)))
    rotation = world @ local.T
    if abs(np.linalg.det(rotation) - 1.0) > 1e-6:
        raise RuntimeError(f"constructed frame is not a rotation (det {np.linalg.det(rotation)})")
    return rotation


def topdown_rotation(yaw: float, frame: GripperFrame) -> np.ndarray:
    """Approach axis straight down, jaws spreading horizontally at ``yaw``.

    The pose the B601 cannot make anywhere near its own bench. Built from the
    measured gripper axes rather than hardcoded columns, so it stays correct if
    the tool frame ever moves.
    """
    return _frame_from(
        frame.approach,
        WORLD_DOWN,
        frame.spread,
        np.array([math.cos(yaw), math.sin(yaw), 0.0]),
    )


def level_rotation(yaw: float, frame: GripperFrame) -> np.ndarray:
    """Hand held flat, coming in level -- the B601's ``pinch_tool_rotation``.

    The gripper's ``normal`` takes the vertical, so the approach axis stays
    horizontal and the jaws spread horizontally across the workpiece.
    """
    return _frame_from(
        frame.normal,
        WORLD_DOWN,
        frame.spread,
        np.array([math.cos(yaw), math.sin(yaw), 0.0]),
    )


def best_conditioned_grasp(
    solver: PinocchioArmIK,
    frame: GripperFrame,
    rotation_fn,
    local: np.ndarray,
    *,
    yaws: tuple[float, ...] = (0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4),
    restarts: int = 12,
    seed: int = 5,
    target_sv: float = 0.10,
):
    """Best-conditioned IK solution for a grasp at ``local``, over a yaw fan.

    Returns ``(q, min_sv)``, or ``(None, -1.0)`` if nothing solved. ``local`` is
    relative to the mount, because the Pinocchio model is rooted at the fixed
    ``base_link``.

    Two properties matter and neither is the obvious one:

    * **Yaw is free, by default.** A workpiece can sit any way round and the jaws
      only close across it, so the fan tries several and stops early once one is
      well enough conditioned. Callers that need a *specific* heading -- the teleop
      homing pose, whose yaw fixes the initial stick mapping -- pass a single-entry
      ``yaws`` instead, because a fan would return whichever happened to be best
      conditioned and leave the mapping arbitrary.
    * **The best-conditioned solution is kept, not the first.** CLAUDE.md records
      what taking the first cost on the kitchen sweep: it dragged a cell to
      ``min_sv`` 0.0010, under ``SINGULARITY_FLOOR``, while a 0.15 solution existed
      at the same cell.
    """
    import pinocchio as pin

    rng = np.random.default_rng(seed)
    low, high = solver.controlled_limits
    best_q, best_sv = None, -1.0
    for yaw in yaws:
        target = pin.SE3(rotation_fn(yaw, frame), np.asarray(local, dtype=np.float64))
        for attempt in range(restarts):
            seed_q = np.zeros_like(low) if attempt == 0 else rng.uniform(low, high)
            q = solver.solve(target, seed_q)
            if solver.last_success:
                sv = solver.min_singular_value(q)
                if sv > best_sv:
                    best_sv, best_q = sv, q
        if best_sv >= target_sv:
            break
    return best_q, best_sv


def work_band_sweep(
    ik: PinocchioArmIK,
    rotation_fn,
    frame: GripperFrame,
    *,
    radii=(0.15, 0.25, 0.35, 0.45),
    yaws=(0.0, math.pi / 4, math.pi / 2),
    heights=BENCH_WORK_HEIGHTS,
    restarts: int = 12,
    seed: int = 7,
) -> dict:
    """Solve a height x radius grid of grasp poses over the arm's work area.

    Shaped like ``bench_reach.sweep()`` and for the same purpose: a map of where
    the arm can actually work, not a pass/fail. Heights are measured from
    ``base_link``, so for a table-mounted arm they are heights above the surface
    it is bolted to -- which is why they are positive here, unlike the B601's
    rail-mounted geometry where the work surface sits 57 mm *below* the mount.

    Seeding follows ``CLAUDE.md``'s warning that it matters more than it looks:
    the zero pose, then the previous cell's solution as a warm start, then uniform
    random restarts, keeping the **best-conditioned** solution rather than the
    first. Taking whichever turned up first was on its own enough to drag a
    kitchen-sweep cell under ``SINGULARITY_FLOOR``.
    """
    import pinocchio as pin

    lower, upper = ik.controlled_limits
    rng = np.random.default_rng(seed)
    per_height: dict[float, dict] = {}
    warm: np.ndarray | None = None

    for height in heights:
        solved = 0
        total = 0
        min_svs: list[float] = []
        per_radius: dict[float, tuple[int, int]] = {}
        for radius in radii:
            radius_solved = 0
            radius_total = 0
            for yaw in yaws:
                total += 1
                radius_total += 1
                # Place the cell out along the yaw direction, so the wrist is not
                # asked to reach across the robot at every sample.
                position = np.array(
                    [radius * math.cos(yaw), radius * math.sin(yaw), height], dtype=np.float64
                )
                target = pin.SE3(rotation_fn(yaw, frame), position)
                best_sv = -1.0
                best_q = None
                seeds = [np.zeros_like(lower)]
                if warm is not None:
                    seeds.append(warm)
                seeds.extend(rng.uniform(lower, upper) for _ in range(restarts))
                for seed_q in seeds:
                    q = ik.solve(target, seed_q)
                    if ik.last_success:
                        sv = ik.min_singular_value(q)
                        if sv > best_sv:
                            best_sv, best_q = sv, q
                if best_q is not None:
                    solved += 1
                    radius_solved += 1
                    min_svs.append(best_sv)
                    warm = best_q
            per_radius[radius] = (radius_solved, radius_total)
        per_height[height] = {
            "solved": solved,
            "total": total,
            "min_svs": np.array(min_svs) if min_svs else np.array([]),
            "per_radius": per_radius,
        }

    return {"per_height": per_height, "radii": tuple(radii)}


def print_sweep(label: str, sweep: dict) -> None:
    print(f"=== work-area sweep: {label} approach ===")
    radii = sweep["radii"]
    header = "  ".join(f"{r:>7.2f}m" for r in radii)
    print(f"{'tool z (rel. base)':>20}  {header}     solved   median min_sv")
    for height, stats in sweep["per_height"].items():
        cells = "  ".join(
            "{:>8}".format(f"{s}/{t}") for s, t in (stats["per_radius"][r] for r in radii)
        )
        svs = stats["min_svs"]
        median = f"{np.median(svs):.4f}" if svs.size else "--"
        rate = stats["solved"] / stats["total"]
        print(f"{height:>+19.2f}  {cells}   {rate:>6.1%}   {median:>13}")

    every_sv = np.concatenate(
        [s["min_svs"] for s in sweep["per_height"].values() if s["min_svs"].size]
        or [np.array([])]
    )
    if every_sv.size:
        under = int(np.count_nonzero(every_sv < SINGULARITY_FLOOR))
        print(
            f"      overall min_sv median {np.median(every_sv):.4f}  worst {every_sv.min():.4f}  "
            f"under SINGULARITY_FLOOR ({SINGULARITY_FLOOR}): {under}"
        )


def footprint_sweep(
    ik: PinocchioArmIK,
    rotation_fn,
    frame: GripperFrame,
    *,
    mount_x: float,
    mount_y: float = 0.0,
    grasp_height: float = 0.04,
    cell: float = 0.06,
    keep_out: float = 0.12,
    yaws=(0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4),
    restarts: int = 8,
    seed: int = 11,
) -> dict:
    """How much of the work surface can the arm reach, bolted at ``mount_x``?

    The arm stands **on** the surface, so the surface is its own base plane and a
    grasp at ``grasp_height`` is that far *above* it -- the opposite sign to the
    B601, whose rail carriage puts the mount 57 mm above the table and reaches
    down past it.

    ``keep_out`` excludes cells inside the arm's own footprint, where the base
    casting is. A cell there is not a task, it is a collision.

    Yaw is free, as in ``bench_reach``: a workpiece can sit any way round and the
    jaws only have to close across it.
    """
    import pinocchio as pin

    lower, upper = ik.controlled_limits
    rng = np.random.default_rng(seed)

    half_x, half_y = TABLE_DEPTH / 2.0, TABLE_LENGTH / 2.0
    nx = int(round(TABLE_DEPTH / cell))
    ny = int(round(TABLE_LENGTH / cell))

    solved = 0
    total = 0
    min_svs: list[float] = []
    reached_x: list[float] = []
    reached_y: list[float] = []
    warm: np.ndarray | None = None

    for i in range(nx):
        for j in range(ny):
            world_x = -half_x + (i + 0.5) * cell
            world_y = -half_y + (j + 0.5) * cell
            local = np.array([world_x - mount_x, world_y - mount_y, grasp_height])
            if math.hypot(local[0], local[1]) < keep_out:
                continue
            total += 1
            best_sv = -1.0
            best_q = None
            for yaw in yaws:
                target = pin.SE3(rotation_fn(yaw, frame), local)
                seeds = [np.zeros_like(lower)]
                if warm is not None:
                    seeds.append(warm)
                seeds.extend(rng.uniform(lower, upper) for _ in range(restarts))
                for seed_q in seeds:
                    q = ik.solve(target, seed_q)
                    if ik.last_success:
                        sv = ik.min_singular_value(q)
                        if sv > best_sv:
                            best_sv, best_q = sv, q
                if best_sv >= 0.10:
                    break
            if best_q is not None:
                solved += 1
                min_svs.append(best_sv)
                reached_x.append(world_x)
                reached_y.append(world_y)
                warm = best_q

    svs = np.array(min_svs) if min_svs else np.array([])
    return {
        "mount_x": mount_x,
        "grasp_height": grasp_height,
        "solved": solved,
        "total": total,
        "min_svs": svs,
        "x_range": (min(reached_x), max(reached_x)) if reached_x else (0.0, 0.0),
        "y_range": (min(reached_y), max(reached_y)) if reached_y else (0.0, 0.0),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--samples",
        type=int,
        default=400_000,
        help="random configurations to sample (default: 400000, matching the B601 measurement)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--restarts", type=int, default=12, help="IK restarts per spot-check pose")
    parser.add_argument(
        "--footprint",
        action="store_true",
        help="sweep work-surface coverage for a range of mount positions and stop",
    )
    parser.add_argument("--footprint-cell", type=float, default=0.06)
    parser.add_argument("--grasp-height", type=float, default=0.04)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    urdf_path = build_arctos_urdf(ArctosUrdfConfig())
    ik = PinocchioArmIK(str(urdf_path), list(ARM_JOINT_NAMES), ee_frame=TOOL_LINK_NAME)

    print()
    print("=== model ===")
    names = [ik.model.names[i] for i in range(1, ik.model.njoints)]
    print(f"joints (in model order): {names}")
    print(f"nq={ik.model.nq}  nv={ik.model.nv}  njoints={ik.model.njoints - 1}")
    if ik.model.nq != ik.model.nv:
        print(
            f"FAIL: nq {ik.model.nq} != nv {ik.model.nv} -- continuous joints survived, "
            "PinocchioArmIK cannot index this model"
        )
        return 1
    lower, upper = ik.controlled_limits
    if not (np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))):
        print("FAIL: controlled joints have non-finite position limits")
        return 1
    print(f"PASS: nq == nv, all {len(ARM_JOINT_NAMES)} arm joints finitely bounded")
    print("      (limits are ASSUMED -- see arctos_robot.JOINT_LIMITS_DEG)")

    frame = gripper_frame(urdf_path)
    print()
    print("=== gripper geometry (measured from the URDF) ===")
    print(f"approach axis (fingers extend along): {axis_label(frame.approach)}")
    print(f"spread axis   (jaws open across):     {axis_label(frame.spread)}")
    print(f"normal axis   (flat-hand vertical):   {axis_label(frame.normal)}")
    print(f"finger offset from tool frame:        {frame.offset:.4f} m")
    print("      B601 for comparison: -X approach, 0.0420 m offset")

    if args.footprint:
        print()
        print("=== work-surface coverage by mount position (level approach) ===")
        print(
            f"table {TABLE_DEPTH:.4f} x {TABLE_LENGTH:.4f} m, grasp {args.grasp_height:.3f} m "
            f"above the surface the arm is bolted to"
        )
        print(
            f"{'mount x':>9}  {'cells':>13}  {'covered':>8}  {'med min_sv':>11}  "
            f"{'reachable x':>16}  {'reachable y':>16}"
        )
        for mount_x in (-0.30, -0.25, -0.20, -0.15, -0.10, 0.0):
            result = footprint_sweep(
                ik,
                level_rotation,
                frame,
                mount_x=mount_x,
                grasp_height=args.grasp_height,
                cell=args.footprint_cell,
                restarts=max(4, args.restarts // 2),
            )
            rate = result["solved"] / result["total"] if result["total"] else 0.0
            svs = result["min_svs"]
            median = f"{np.median(svs):.4f}" if svs.size else "--"
            span = result["x_range"]
            print(
                f"{mount_x:>+9.2f}  {result['solved']:>5}/{result['total']:<7}  {rate:>7.1%}  "
                f"{median:>11}  {span[0]:+.2f} .. {span[1]:+.2f}  "
                f"{result['y_range'][0]:+.2f} .. {result['y_range'][1]:+.2f}",
                flush=True,
            )
        return 0

    print()
    print(f"=== sampling {args.samples} configurations ===", flush=True)
    axes = {**PRINCIPAL_AXES, **frame.named_axes}
    samples = sample_configurations(ik, args.samples, args.seed)
    result = survey(ik, samples, axes)

    print()
    print("=== reach envelope (relative to base_link) ===")
    print(f"max radial reach:   {result['max_radius']:.4f} m   (vendor claims 0.600 m)")
    print(f"max height above:   {result['max_z']:+.4f} m")
    print(f"max depth below:    {result['min_z']:+.4f} m   (B601: -0.363 m below its mount)")

    print()
    print("=== best alignment of each tool axis with world DOWN, by tool height ===")
    columns = list(PRINCIPAL_AXES) + list(frame.named_axes)
    header = "  ".join(f"{name:>8}" for name in columns)
    print(f"{'tool z (rel. base)':>20}  {header}   samples")
    for band in HEIGHT_BANDS:
        row = result["best"][band]
        cells = "  ".join(
            f"{row[name]:>8.3f}" if result["counts"][band] else f"{'--':>8}" for name in columns
        )
        label = f"{band[0]:+.2f} .. {band[1]:+.2f}"
        print(f"{label:>20}  {cells}   {result['counts'][band]}")
    print("      1.000 means that axis can be aimed straight down at that height")

    # Which grasp is available at bench height? Read it off the table rather than
    # assuming -- assuming is exactly what went wrong twice on the B601.
    bench_bands = [band for band in HEIGHT_BANDS if band[1] <= 0.10]
    approach_best = max(result["best"][band]["approach"] for band in bench_bands)
    normal_best = max(result["best"][band]["normal"] for band in bench_bands)
    print()
    print("=== grasp availability at bench height (tool z <= +0.10) ===")
    print(f"top-down (approach axis down):        best alignment {approach_best:.3f}")
    print(f"level    (flat hand, normal axis down): best alignment {normal_best:.3f}")
    print("      B601 at the same heights: 0.586 top-down, 1.000 level")

    checks = []
    if approach_best > DOWN_ALIGNED:
        checks.append(("top-down", topdown_rotation))
    if normal_best > DOWN_ALIGNED:
        checks.append(("level", level_rotation))
    if not checks:
        print()
        print("FAIL: neither grasp orientation is available at bench height")
        return 1

    for label, rotation_fn in checks:
        print()
        sweep = work_band_sweep(ik, rotation_fn, frame, restarts=args.restarts, seed=args.seed + 7)
        print_sweep(label, sweep)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
