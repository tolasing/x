"""Stage-B kinematic feasibility for the PAROL6, in pure Python.
No ``SimulationApp``: needs only numpy and pinocchio, so it gates whether starting Isaac Sim is even worth it."""

from __future__ import annotations

import argparse
import math
import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import numpy as np


from parol6.arm_ik import PinocchioArmIK  # noqa: E402
from parol6.robot import (  # noqa: E402
    ARM_JOINT_NAMES,
    TOOL_LINK_NAME,
    Parol6UrdfConfig,
    build_parol6_urdf,
)

WORLD_DOWN = np.array([0.0, 0.0, -1.0])

# Below what min_sv a grasp pose is not worth certifying. Bounds a STATIC cell only --
# deliberately not a gate on driving, where a transient dip is a different claim.
SINGULARITY_FLOOR = 2e-3

# The rectangle ``--footprint`` grids when sweeping coverage by mount position.
# These are the B601's packing table, not this arm's counter -- kept fixed since the recorded table was measured on this exact grid.
FOOTPRINT_SWEEP_LENGTH_M = 2.4736
FOOTPRINT_SWEEP_DEPTH_M = 0.7620

# The bands CLAUDE.md uses for the B601's and the Arctos's down-axis tables,
# reproduced exactly so all three are directly comparable.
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

# Heights to sweep, measured from base_link. Two negatives are kept to show where
# it stops being able to reach below its own base plate at all.
BENCH_WORK_HEIGHTS = (-0.06, -0.02, 0.02, 0.06, 0.10, 0.15, 0.25)

# Radii to sweep. Shorter than the Arctos's (0.15..0.45): this arm reaches 400 mm
# against that one's 584, and sweeping past the envelope measures nothing.
BENCH_WORK_RADII = (0.12, 0.20, 0.28, 0.36)

# Azimuths to place work cells at. joint1's +-1.7 rad (97.4 deg) limit means
# anything past that is behind the arm and unreachable at any orientation.
BENCH_WORK_AZIMUTHS = (0.0, math.pi / 4, math.pi / 2)

# Tool rolls to try, independent of the cell's azimuth -- coupling them (as
# ``arctos_probe`` does) made this arm report 0 of 84 top-down cells solved, when 23 of 24 rolls actually solve at each cell.
GRASP_ROLLS = tuple(i * math.pi / 4 for i in range(8))

# Alignment above which an axis counts as able to point straight down. 0.99 is
# ~8 degrees off vertical.
DOWN_ALIGNED = 0.99

# Measured on the derived URDF at 400k samples. Quoted to the bare flange, so
# shorter than the vendor's 0.400 m "with the standard gripper" figure.
MAX_RADIAL_REACH_M = 0.3565
MAX_HEIGHT_ABOVE_BASE_M = 0.4721
# Positive, and that is the headline: the flange never gets *down* to its own base
# plane, let alone below it. The Arctos manages -0.140 m and the B601 -0.363 m.
MIN_HEIGHT_ABOVE_BASE_M = 0.0261

# The joint whose rotation axis defines the flange, and the link it drives.
FLANGE_JOINT_NAME = "joint6"
# The fixed joint a grafted tool hangs its own working frame off. Absent on the bare
# arm, in which case the TCP offset is 0.0 and the tool point is the flange origin.
TCP_JOINT_NAME = "tool_tcp_joint"


class FlangeFrame:
    """The bare flange's orthonormal axes, derived from the URDF.
    ``offset`` is always 0.0 here: with no tool, the tool point is the flange origin."""

    def __init__(self, approach: np.ndarray, spread: np.ndarray, offset: float = 0.0) -> None:
        self.approach = approach / np.linalg.norm(approach)
        residual = spread - float(np.dot(spread, self.approach)) * self.approach
        norm = float(np.linalg.norm(residual))
        if norm < 1e-9:
            raise RuntimeError("the reference axis is parallel to the approach axis")
        self.spread = residual / norm
        self.normal = np.cross(self.approach, self.spread)
        self.offset = float(offset)

    @property
    def named_axes(self) -> dict[str, np.ndarray]:
        return {
            "approach": self.approach,
            "spread": self.spread,
            "normal": self.normal,
        }


def flange_frame(urdf_path: Path) -> FlangeFrame:
    """Derive the flange triad, cross-checking the approach axis two ways.
    Raises if the joint axis and the link's mass distribution disagree about which way the flange faces."""
    robot = ElementTree.parse(urdf_path).getroot()

    joint = robot.find(f"./joint[@name='{FLANGE_JOINT_NAME}']")
    if joint is None:
        raise RuntimeError(f"{urdf_path} has no <joint name='{FLANGE_JOINT_NAME}'>")
    axis_element = joint.find("axis")
    if axis_element is None:
        raise RuntimeError(f"{FLANGE_JOINT_NAME} has no <axis> to read the flange from")
    roll_axis = np.array([float(v) for v in axis_element.get("xyz", "0 0 0").split()])
    if np.linalg.norm(roll_axis) < 1e-9:
        raise RuntimeError(f"{FLANGE_JOINT_NAME} has a degenerate <axis>")
    roll_axis = roll_axis / np.linalg.norm(roll_axis)

    link = robot.find(f"./link[@name='{TOOL_LINK_NAME}']")
    if link is None:
        raise RuntimeError(f"{urdf_path} has no <link name='{TOOL_LINK_NAME}'>")
    origin = link.find("./inertial/origin")
    if origin is None:
        raise RuntimeError(f"{TOOL_LINK_NAME} has no <inertial><origin> to read a direction from")
    com = np.array([float(v) for v in origin.get("xyz", "0 0 0").split()])
    if np.linalg.norm(com) < 1e-9:
        raise RuntimeError(f"{TOOL_LINK_NAME}'s centre of mass is at its origin; no way to orient")

    # Which of the two roll-axis directions the link body actually extends along.
    outward = roll_axis if float(np.dot(com, roll_axis)) > 0.0 else -roll_axis
    agreement = float(np.dot(com / np.linalg.norm(com), outward))
    if agreement < 0.5:
        raise RuntimeError(
            f"{TOOL_LINK_NAME}'s centre of mass is {math.degrees(math.acos(agreement)):.1f} deg "
            f"off {FLANGE_JOINT_NAME}'s rotation axis; the flange direction cannot be derived "
            "from this description and has to be measured another way"
        )

    # Deterministic reference perpendicular. Without jaws this pins the roll of a
    # grasp pose and nothing else; a grafted gripper replaces it with a real one.
    reference = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(reference, outward))) > 0.9:
        reference = np.array([0.0, 1.0, 0.0])
    return FlangeFrame(outward, reference, offset=_tcp_offset(robot, outward))


def _tcp_offset(robot: ElementTree.Element, approach: np.ndarray) -> float:
    """Distance from the flange origin to the tool's own TCP frame, or 0.0 bare.
    Raises if the TCP does not lie along the approach axis, which every grasp-pose builder here assumes."""
    joint = robot.find(f"./joint[@name='{TCP_JOINT_NAME}']")
    if joint is None:
        return 0.0
    origin = joint.find("origin")
    if origin is None:
        raise RuntimeError(f"{TCP_JOINT_NAME} has no <origin> to read the TCP offset from")
    offset = np.array([float(v) for v in origin.get("xyz", "0 0 0").split()])
    distance = float(np.linalg.norm(offset))
    if distance < 1e-9:
        return 0.0
    alignment = float(np.dot(offset / distance, approach))
    if alignment < 0.999:
        raise RuntimeError(
            f"{TCP_JOINT_NAME}'s offset {tuple(offset)} is "
            f"{math.degrees(math.acos(min(1.0, abs(alignment)))):.1f} deg off the flange "
            "approach axis; the grasp-pose builders assume the tool points where the "
            "flange does and this tool does not"
        )
    return distance


def axis_label(vector: np.ndarray) -> str:
    """Nearest signed principal-axis label, with how far off it is."""
    name, best = max(PRINCIPAL_AXES.items(), key=lambda item: float(np.dot(item[1], vector)))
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


def topdown_rotation(roll: float, frame: FlangeFrame) -> np.ndarray:
    """Flange approach axis straight down, reference axis horizontal at ``roll``."""
    return _frame_from(
        frame.approach,
        WORLD_DOWN,
        frame.spread,
        np.array([math.cos(roll), math.sin(roll), 0.0]),
    )


def level_rotation(roll: float, frame: FlangeFrame) -> np.ndarray:
    """Flange held flat, coming in level -- the B601's ``pinch_tool_rotation``.
    The ``normal`` axis takes the vertical, so the approach axis stays horizontal."""
    return _frame_from(
        frame.normal,
        WORLD_DOWN,
        frame.spread,
        np.array([math.cos(roll), math.sin(roll), 0.0]),
    )


def best_conditioned_grasp(
    solver: PinocchioArmIK,
    frame: FlangeFrame,
    rotation_fn,
    local: np.ndarray,
    *,
    rolls: tuple[float, ...] = GRASP_ROLLS,
    restarts: int = 12,
    seed: int = 5,
    target_sv: float = 0.10,
):
    """Best-conditioned IK solution for a grasp at ``local``, over a roll fan.
    Returns ``(q, min_sv)``, or ``(None, -1.0)`` if nothing solved; keeps the best-conditioned solve, not the first, since the first can land under ``SINGULARITY_FLOOR`` while a better one exists."""
    import pinocchio as pin

    rng = np.random.default_rng(seed)
    low, high = solver.controlled_limits
    best_q, best_sv = None, -1.0
    for roll in rolls:
        target = pin.SE3(rotation_fn(roll, frame), np.asarray(local, dtype=np.float64))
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
    frame: FlangeFrame,
    *,
    radii=BENCH_WORK_RADII,
    azimuths=BENCH_WORK_AZIMUTHS,
    rolls=GRASP_ROLLS,
    heights=BENCH_WORK_HEIGHTS,
    restarts: int = 12,
    seed: int = 7,
) -> dict:
    """Solve a height x radius grid of grasp poses over the arm's work area.
    Tool roll is swept independently of the cell's azimuth -- coupling them (the Arctos way) changes the answer from 100% to 0% solved; see ``GRASP_ROLLS``."""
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
            for azimuth in azimuths:
                total += 1
                radius_total += 1
                position = np.array(
                    [radius * math.cos(azimuth), radius * math.sin(azimuth), height],
                    dtype=np.float64,
                )
                best_sv = -1.0
                best_q = None
                for roll in rolls:
                    target = pin.SE3(rotation_fn(roll, frame), position)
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
        [s["min_svs"] for s in sweep["per_height"].values() if s["min_svs"].size] or [np.array([])]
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
    frame: FlangeFrame,
    *,
    mount_x: float,
    mount_y: float = 0.0,
    grasp_height: float = 0.04,
    cell: float = 0.06,
    keep_out: float = 0.10,
    rolls=GRASP_ROLLS,
    restarts: int = 8,
    seed: int = 11,
) -> dict:
    """How much of the work surface can the arm reach, bolted at ``mount_x``?
    ``keep_out`` excludes cells inside the arm's own footprint -- a cell there is a collision, not a task."""
    import pinocchio as pin

    lower, upper = ik.controlled_limits
    rng = np.random.default_rng(seed)

    half_x, half_y = FOOTPRINT_SWEEP_DEPTH_M / 2.0, FOOTPRINT_SWEEP_LENGTH_M / 2.0
    nx = int(round(FOOTPRINT_SWEEP_DEPTH_M / cell))
    ny = int(round(FOOTPRINT_SWEEP_LENGTH_M / cell))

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
            radius = math.hypot(local[0], local[1])
            if radius < keep_out:
                continue
            total += 1
            # Skip cells outside the reach envelope entirely -- most cells in this 2.47 m
            # table land here, and 8 rolls x 9 seeds each would dominate the runtime.
            if radius > MAX_RADIAL_REACH_M:
                continue
            best_sv = -1.0
            best_q = None
            for roll in rolls:
                target = pin.SE3(rotation_fn(roll, frame), local)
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
    parser.add_argument(
        "--footprint-approach",
        choices=("topdown", "level"),
        default="topdown",
        help="grasp orientation for --footprint (default: topdown)",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    urdf_path = build_parol6_urdf(Parol6UrdfConfig())
    ik = PinocchioArmIK(str(urdf_path), list(ARM_JOINT_NAMES), ee_frame=TOOL_LINK_NAME)

    print()
    print("=== model ===")
    names = [ik.model.names[i] for i in range(1, ik.model.njoints)]
    print(f"joints (in model order): {names}")
    print(f"nq={ik.model.nq}  nv={ik.model.nv}  njoints={ik.model.njoints - 1}")
    if ik.model.nq != ik.model.nv:
        print(
            f"FAIL: nq {ik.model.nq} != nv {ik.model.nv} -- a continuous joint survived, "
            "PinocchioArmIK cannot index this model"
        )
        return 1
    lower, upper = ik.controlled_limits
    if not (np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))):
        print("FAIL: controlled joints have non-finite position limits")
        return 1
    print(f"PASS: nq == nv, all {len(ARM_JOINT_NAMES)} arm joints finitely bounded")
    print("      (limits are upstream's PUBLISHED ones, unlike the Arctos's guesses --")
    print("       but upstream publishes them twice and the two disagree; see parol6_robot)")

    frame = flange_frame(urdf_path)
    print()
    print("=== flange geometry (derived from the URDF, cross-checked two ways) ===")
    print(f"approach axis (a tool would point along): {axis_label(frame.approach)}")
    print(f"spread axis   (roll reference only):      {axis_label(frame.spread)}")
    print(f"normal axis   (flat-flange vertical):     {axis_label(frame.normal)}")
    print(f"tool point offset from flange origin:     {frame.offset:.4f} m  (no gripper)")
    print("      Arctos for comparison: -Y approach, 0.0407 m offset; B601: -X, 0.0420 m")

    if args.footprint:
        rotation_fn = topdown_rotation if args.footprint_approach == "topdown" else level_rotation
        print()
        print(
            f"=== work-surface coverage by mount position ({args.footprint_approach} approach) ==="
        )
        print(
            f"sweep grid {FOOTPRINT_SWEEP_DEPTH_M:.4f} x {FOOTPRINT_SWEEP_LENGTH_M:.4f} m, "
            f"grasp {args.grasp_height:.3f} m "
            f"above the surface the arm is bolted to"
        )
        print(
            f"{'mount x':>9}  {'cells':>13}  {'covered':>8}  {'med min_sv':>11}  "
            f"{'reachable x':>16}  {'reachable y':>16}"
        )
        for mount_x in (-0.20, -0.15, -0.10, -0.05, 0.0, 0.05):
            result = footprint_sweep(
                ik,
                rotation_fn,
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
    print(f"max radial reach:   {result['max_radius']:.4f} m   (vendor claims 0.400 m)")
    print(f"max height above:   {result['max_z']:+.4f} m")
    print(f"max depth below:    {result['min_z']:+.4f} m   (Arctos: -0.140, B601: -0.363)")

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

    bench_bands = [band for band in HEIGHT_BANDS if band[1] <= 0.10]
    approach_best = max(result["best"][band]["approach"] for band in bench_bands)
    normal_best = max(result["best"][band]["normal"] for band in bench_bands)
    print()
    print("=== grasp availability at bench height (tool z <= +0.10) ===")
    print(f"top-down (approach axis down):          best alignment {approach_best:.3f}")
    print(f"level    (flat flange, normal axis down): best alignment {normal_best:.3f}")
    print("      B601 at the same heights: 0.586 top-down, 1.000 level")
    print("      Arctos:                   1.000 top-down, 1.000 level")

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
