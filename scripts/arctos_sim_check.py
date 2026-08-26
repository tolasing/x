"""Stage-C smoke test: does the repaired Arctos work as an Isaac Sim articulation?

Headless, and deliberately minimal -- this is the spike's "it composes and it
moves" gate, not a scene. The arm is imported with ``fix_base=True`` onto an
otherwise empty stage: no table, no rail, no cable. Those are Stage-D decisions
that depend on what ``arctos_probe.py`` reported.

Everything here asserts from **measured physics state**, not from the absence of
an exception, because this project has now found four separate cases where
authored physics silently never reached PhysX (a visual-only material binding,
``Coffee_Mug_A01``'s unschematized SDF collider, the double-scaled table collider,
and a discarded sub-minimum contact offset -- see ``CLAUDE.md``). The repaired
joint limits and the 0.259x mass correction are both exactly the kind of authored
change that could compose cleanly and reach nothing, so both are read back off the
live articulation rather than trusted.

    /isaac-sim/python.sh scripts/arctos_sim_check.py --headless --no-render
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="run without a window")
    parser.add_argument("--no-render", action="store_true", help="step physics without rendering")
    parser.add_argument("--settle-steps", type=int, default=120)
    parser.add_argument("--track-steps", type=int, default=180)
    parser.add_argument(
        "--track-tolerance",
        type=float,
        default=0.05,
        help="rad; how close each commanded joint must get to its target",
    )
    parser.add_argument(
        "--hold-tolerance",
        type=float,
        default=0.02,
        help="rad; how far a held joint may sag under gravity",
    )
    parser.add_argument(
        "--approach",
        choices=("level", "top-down"),
        default="top-down",
        help="grasp orientation the work-zone reach check drives to",
    )
    parser.add_argument(
        "--effort",
        type=float,
        default=None,
        help="override the URDF joint effort limit (N m), for sizing experiments",
    )
    parser.add_argument(
        "--scene",
        action="store_true",
        help="build the full work cell (table + floor) and check the arm reaches into it",
    )
    parser.add_argument(
        "--reach-steps",
        type=int,
        default=1500,
        help=(
            "physics steps to settle each commanded work-zone pose. Must be generous: "
            "the URDF's assumed 1.0 rad/s velocity limit means a 4 rad slew needs "
            "several seconds, and measuring early reads a still-moving arm as a failure"
        ),
    )
    parser.add_argument(
        "--grasp-height",
        type=float,
        default=None,
        help="override the work-zone grasp height above the surface (m)",
    )
    parser.add_argument(
        "--clearance-sweep",
        action="store_true",
        help="re-measure the gripper's bench clearance instead of the reach check",
    )
    parser.add_argument(
        "--reach-tolerance",
        type=float,
        default=0.01,
        help="m; how close the tool must actually get to a commanded work-zone point",
    )
    return parser.parse_args()


ARGS = _parse_args()

# simulation_app.close() can tear the process down hard enough to drop buffered
# stdout, which silently swallowed every PASS line on the first run.
sys.stdout.reconfigure(line_buffering=True)

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp(
    {
        "headless": ARGS.headless,
        "renderer": "RaytracedLighting",
        "width": 1280,
        "height": 720,
        "multi_gpu": False,
        "limit_cpu_threads": 8,
    },
    experience="/isaac-sim/apps/isaacsim.exp.full.kit",
)

import math  # noqa: E402
import xml.etree.ElementTree as ElementTree  # noqa: E402

import numpy as np  # noqa: E402
import pinocchio as pin  # noqa: E402

from arctos_probe import gripper_frame, level_rotation, topdown_rotation  # noqa: E402

from arctos_robot import (  # noqa: E402
    ARM_JOINT_NAMES,
    BASE_LINK_NAME,
    TOOL_LINK_NAME,
    JAW_JOINT_NAMES,
    ArctosUrdfConfig,
    build_arctos_urdf,
    build_arctos_usd,
)
from arctos_scene import (  # noqa: E402
    ARCTOS_ROOT,
    GRIPPER_BENCH_CLEARANCE_LEVEL_M,
    GRIPPER_BENCH_CLEARANCE_TOPDOWN_M,
    WORK_ZONE_X,
    WORK_ZONE_Y,
    ArctosMountConfig,
    build_arctos_cell,
)

ROBOT_ROOT = ARCTOS_ROOT
EXPECTED_DOFS = (*ARM_JOINT_NAMES, *JAW_JOINT_NAMES)


def _as_numpy(value) -> np.ndarray:
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value, dtype=np.float64)


def find_articulation_root(stage) -> str:
    """Locate the prim actually carrying ``PhysicsArticulationRootAPI``.

    Not ``base_link``. The URDF importer applies the articulation root to the
    intermediate ``Geometry`` scope that holds the link hierarchy, not to the root
    link -- so ``Articulation("<root>/Geometry/base_link")`` resolves to nothing
    and fails deep inside pxr with ``Path.IsValidPathString(NoneType)``, which
    names neither the prim nor the problem. Searching for the API rather than
    guessing a path is both the fix and the thing that survives the next importer
    layout change.
    """
    from pxr import UsdPhysics

    roots = [
        str(prim.GetPath())
        for prim in stage.Traverse()
        if str(prim.GetPath()).startswith(ROBOT_ROOT)
        and prim.HasAPI(UsdPhysics.ArticulationRootAPI)
    ]
    if not roots:
        raise RuntimeError(f"No prim under {ROBOT_ROOT} carries PhysicsArticulationRootAPI")
    if len(roots) > 1:
        raise RuntimeError(f"More than one articulation root under {ROBOT_ROOT}: {roots}")
    return roots[0]


def find_base_link(stage) -> str:
    """Locate the root link prim, by name rather than by path."""
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if path.startswith(ROBOT_ROOT) and prim.GetName() == BASE_LINK_NAME:
            return path
    raise RuntimeError(f"No {BASE_LINK_NAME!r} prim composed under {ROBOT_ROOT}")


def authored_limits(urdf_path: Path) -> dict[str, tuple[float, float]]:
    robot = ElementTree.parse(urdf_path).getroot()
    limits = {}
    for joint in robot.findall("joint"):
        limit = joint.find("limit")
        if limit is not None:
            limits[joint.get("name")] = (
                float(limit.get("lower")),
                float(limit.get("upper")),
            )
    return limits


def _solve_grasp(solver, gripper, rotation_fn, local, *, restarts: int = 12, seed: int = 5):
    """Best-conditioned IK solution for a grasp at ``local``, over a yaw fan.

    Yaw is free -- a workpiece can sit any way round and the jaws only close
    across it -- and the best-conditioned solution is kept rather than the first,
    for the reason CLAUDE.md records against the kitchen sweep.
    """
    rng = np.random.default_rng(seed)
    low, high = solver.controlled_limits
    best_q, best_sv = None, -1.0
    for yaw in (0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4):
        target = pin.SE3(rotation_fn(yaw, gripper), local)
        for attempt in range(restarts):
            seed_q = np.zeros_like(low) if attempt == 0 else rng.uniform(low, high)
            q = solver.solve(target, seed_q)
            if solver.last_success:
                sv = solver.min_singular_value(q)
                if sv > best_sv:
                    best_sv, best_q = sv, q
        if best_sv >= 0.10:
            break
    return best_q, best_sv


def _clearance_sweep(world, robot, tool, solver, gripper, mount, dof_names, render) -> None:
    """Re-measure where the gripper body stops the arm reaching the surface.

    IK is not the constraint -- every height here solves. The gripper body is.
    This is the experiment behind ``arctos_scene.GRIPPER_BENCH_CLEARANCE_*_M``,
    and the same one CLAUDE.md records for the B601 (whose answer was 0.040 m).
    """
    base = np.array(mount.mount_position, dtype=np.float64)
    probe_x, probe_y = 0.10, 0.0
    print()
    print(f"=== gripper bench clearance at work-zone point ({probe_x:+.2f}, {probe_y:+.2f}) ===")
    for label, rotation_fn in (("top-down", topdown_rotation), ("level", level_rotation)):
        print(f"--- {label} approach")
        print(f"{'commanded':>12}  {'measured':>10}  {'stall':>10}  {'min_sv':>8}")
        for above in (0.14, 0.12, 0.10, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.02):
            world_target = np.array([probe_x, probe_y, mount.surface_z + above])
            best_q, best_sv = _solve_grasp(solver, gripper, rotation_fn, world_target - base)
            if best_q is None:
                print(f"{above:>12.3f}  {'no IK solution':>10}")
                continue
            command = np.zeros(len(dof_names), dtype=np.float32)
            for name, value in zip(ARM_JOINT_NAMES, best_q):
                command[dof_names.index(name)] = value
            robot.set_dof_position_targets(command)
            for _ in range(ARGS.reach_steps):
                world.step(render=render)
            measured = _as_numpy(tool.get_world_poses()[0])[0][2] - mount.surface_z
            print(
                f"{above:>12.3f}  {measured:>10.4f}  {(measured - above) * 1000:>+9.1f}mm  "
                f"{best_sv:>8.4f}",
                flush=True,
            )


def main() -> int:
    from isaacsim.core.api import World
    from isaacsim.core.experimental.prims import Articulation
    from isaacsim.core.simulation_manager import SimulationManager
    from isaacsim.core.utils.stage import add_reference_to_stage
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics

    import omni.usd

    config = (
        ArctosUrdfConfig() if ARGS.effort is None else ArctosUrdfConfig(effort=ARGS.effort)
    )
    urdf_path = build_arctos_urdf(config)
    gripper = gripper_frame(urdf_path)
    usd_path = build_arctos_usd(config)

    if not SimulationManager.switch_physics_engine("physx", verbose=True):
        raise RuntimeError("Could not switch Isaac Sim to PhysX")

    # Create the stage explicitly and author the physics scene into it, the way
    # rebot_vr_teleop._open_scene() does, rather than referencing into whatever
    # default stage the app came up with.
    context = omni.usd.get_context()
    if not context.new_stage():
        raise RuntimeError("Isaac Sim could not create the stage")
    for _ in range(4):
        simulation_app.update()
    stage = context.get_stage()
    if stage is None:
        raise RuntimeError("Stage is unavailable after creation")

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    physics_scene = UsdPhysics.Scene.Define(stage, Sdf.Path("/World/PhysicsScene"))
    physics_scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
    physics_scene.CreateGravityMagnitudeAttr().Set(9.81)

    dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/DomeLight"))
    dome.CreateIntensityAttr().Set(450.0)
    dome.CreateColorAttr().Set(Gf.Vec3f(0.94, 0.96, 1.0))

    mount = ArctosMountConfig()
    cell = None
    if ARGS.scene:
        # Everything physics-related lands before World()/world.reset().
        from bench_floor import FloorConfig, build_floor
        from bench_scene import WorkTableConfig, build_work_table

        build_floor(stage, FloorConfig())
        build_work_table(stage, WorkTableConfig())
        for _ in range(8):
            simulation_app.update()
        cell = build_arctos_cell(stage, usd_path, mount)
    else:
        add_reference_to_stage(usd_path=usd_path, prim_path=ROBOT_ROOT)
    for _ in range(8):
        simulation_app.update()

    articulation_path = find_articulation_root(stage)
    base_link_path = find_base_link(stage)
    print(f"[arctos] articulation root composed at {articulation_path}", flush=True)
    print(f"[arctos] base link composed at {base_link_path}", flush=True)

    # Every tensor view must exist before world.reset() initializes PhysX.
    world = World()
    robot = Articulation(articulation_path)
    render = not ARGS.no_render
    world.reset()
    world.step(render=render)
    if not world.is_playing():
        raise RuntimeError("Physics timeline did not start")

    failures: list[str] = []

    # --- 1. the articulation is the robot we authored -----------------------
    dof_names = list(robot.dof_names)
    print(f"[arctos] dof_names: {dof_names}")
    missing = [name for name in EXPECTED_DOFS if name not in dof_names]
    if missing or len(dof_names) != len(EXPECTED_DOFS):
        failures.append(
            f"FAIL: arctos import -- expected {len(EXPECTED_DOFS)} DOFs {list(EXPECTED_DOFS)}, "
            f"got {len(dof_names)} {dof_names} (missing {missing})"
        )
    else:
        print(f"PASS: arctos import ({len(dof_names)} DOFs, all resolved by name)")

    # Resolve by name, never by index -- the repo convention.
    arm_indices = [dof_names.index(name) for name in ARM_JOINT_NAMES if name in dof_names]

    # --- 2. did the repaired joint limits reach PhysX? ----------------------
    expected_limits = authored_limits(urdf_path)
    measured_limits = robot.get_dof_limits()
    lower = _as_numpy(measured_limits[0] if isinstance(measured_limits, tuple) else measured_limits)
    if lower.ndim == 3:  # (envs, dofs, 2)
        lower_arr, upper_arr = lower[0, :, 0], lower[0, :, 1]
    else:
        upper = _as_numpy(measured_limits[1])
        lower_arr, upper_arr = np.atleast_2d(lower)[0], np.atleast_2d(upper)[0]

    limit_errors = []
    for name in ARM_JOINT_NAMES:
        if name not in dof_names:
            continue
        index = dof_names.index(name)
        want = expected_limits[name]
        got = (float(lower_arr[index]), float(upper_arr[index]))
        if abs(got[0] - want[0]) > 1e-3 or abs(got[1] - want[1]) > 1e-3:
            limit_errors.append(f"{name}: authored {want}, PhysX reports {got}")
    if limit_errors:
        failures.append("FAIL: arctos joint limits did not reach PhysX -- " + "; ".join(limit_errors))
    else:
        print(
            "PASS: arctos joint limits reached PhysX "
            f"(all {len(arm_indices)} arm joints match the derived URDF)"
        )

    # --- 3. did the 0.259x mass correction reach PhysX? ---------------------
    masses = _as_numpy(robot.get_link_masses())
    total_mass = float(masses.sum())
    print(f"[arctos] PhysX link masses sum to {total_mass:.4f} kg")
    if abs(total_mass - config.target_total_mass_kg) > 0.05:
        failures.append(
            f"FAIL: arctos mass correction did not reach PhysX -- authored "
            f"{config.target_total_mass_kg:.2f} kg, PhysX reports {total_mass:.4f} kg "
            f"(upstream's uncorrected total is 38.60 kg)"
        )
    else:
        print(f"PASS: arctos mass correction reached PhysX ({total_mass:.4f} kg)")

    # --- 4. the base is pinned and the arm holds itself up ------------------
    home = np.zeros(len(dof_names), dtype=np.float32)
    robot.set_dof_position_targets(home)
    base_start = _as_numpy(robot.get_world_poses()[0])
    for _ in range(ARGS.settle_steps):
        world.step(render=render)
    base_end = _as_numpy(robot.get_world_poses()[0])
    base_drift = float(np.abs(base_end - base_start).max())
    settled = _as_numpy(robot.get_dof_positions())[0]
    if not np.isfinite(settled).all():
        failures.append(f"FAIL: arctos produced non-finite joint positions: {settled}")
    sag = float(np.abs(settled[arm_indices]).max()) if arm_indices else 0.0
    print(f"[arctos] base drift {base_drift:.6f} m, worst arm joint sag {sag:.4f} rad")
    if base_drift > 1e-4:
        failures.append(f"FAIL: arctos base moved {base_drift:.6f} m -- fix_base did not take")
    elif sag > ARGS.hold_tolerance:
        failures.append(
            f"FAIL: arctos drives sag {sag:.4f} rad holding the home pose "
            f"(tolerance {ARGS.hold_tolerance})"
        )
    else:
        print(
            f"PASS: arctos holds its home pose (base fixed to {base_drift:.6f} m, "
            f"sag {sag:.4f} rad)"
        )

    # --- 5. the drives actually track a commanded pose ----------------------
    target = np.zeros(len(dof_names), dtype=np.float32)
    commanded = {"joint1": 0.6, "joint2": -0.5, "joint3": 0.7, "joint4": -0.4, "joint5": 0.5, "joint6": 0.8}
    for name, value in commanded.items():
        if name in dof_names:
            target[dof_names.index(name)] = value
    robot.set_dof_position_targets(target)
    for _ in range(ARGS.track_steps):
        world.step(render=render)
    reached = _as_numpy(robot.get_dof_positions())[0]
    errors = {
        name: abs(float(reached[dof_names.index(name)]) - value)
        for name, value in commanded.items()
        if name in dof_names
    }
    worst_name = max(errors, key=errors.get)
    worst = errors[worst_name]
    print(
        "[arctos] tracking error per joint: "
        + ", ".join(f"{name} {error:.4f}" for name, error in errors.items())
    )
    if not np.isfinite(reached).all():
        failures.append(f"FAIL: arctos produced non-finite joint positions: {reached}")
    elif worst > ARGS.track_tolerance:
        failures.append(
            f"FAIL: arctos drives -- {worst_name} missed its target by {worst:.4f} rad "
            f"(tolerance {ARGS.track_tolerance})"
        )
    else:
        print(f"PASS: arctos drives track (worst {worst_name} {worst:.4f} rad)")

    # --- 6. work-cell checks -------------------------------------------------
    if cell is not None:
        from isaacsim.core.experimental.prims import RigidPrim

        from arm_ik import PinocchioArmIK

        solver = PinocchioArmIK(str(urdf_path), list(ARM_JOINT_NAMES), ee_frame=TOOL_LINK_NAME)
        tool = RigidPrim(cell.tool_link_path, reset_xform_op_properties=False)
        base = np.array(mount.mount_position, dtype=np.float64)

        if ARGS.clearance_sweep:
            _clearance_sweep(world, robot, tool, solver, gripper, mount, dof_names, render)
            return 0

        # Corners and centre of the measured working zone, at a grasp height over
        # the surface. Solving is only half the claim -- this drives the joints and
        # reads back where the tool physically ended up, which is the part the
        # pure-Pinocchio probe cannot check.
        clearance = (
            GRIPPER_BENCH_CLEARANCE_TOPDOWN_M
            if ARGS.approach == "top-down"
            else GRIPPER_BENCH_CLEARANCE_LEVEL_M
        )
        # Sit a margin above the measured clearance. Below it the pose is
        # reachable on paper and untouchable in fact -- the gripper body fouls the
        # table and the arm simply stops, which is what the first version of this
        # check misread as an IK failure.
        standoff = ARGS.grasp_height if ARGS.grasp_height is not None else clearance + 0.01
        grasp_z = mount.surface_z + standoff
        print(
            f"[arctos] {ARGS.approach} grasp at {standoff:.3f} m above the surface "
            f"(measured clearance {clearance:.3f} m)"
        )
        targets = [
            (0.5 * (WORK_ZONE_X[0] + WORK_ZONE_X[1]), 0.0),
            (WORK_ZONE_X[0] + 0.05, 0.0),
            (WORK_ZONE_X[1] - 0.05, 0.0),
            (mount.mount_x, WORK_ZONE_Y[0] + 0.05),
            (mount.mount_x, WORK_ZONE_Y[1] - 0.05),
        ]
        errors = []
        for world_x, world_y in targets:
            world_target = np.array([world_x, world_y, grasp_z], dtype=np.float64)
            local = world_target - base
            best_q = None
            best_sv = -1.0
            rng = np.random.default_rng(3)
            low, high = solver.controlled_limits
            for yaw in (0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4):
                rotation_fn = level_rotation if ARGS.approach == "level" else topdown_rotation
                target_pose = pin.SE3(rotation_fn(yaw, gripper), local)
                for attempt in range(10):
                    seed = np.zeros_like(low) if attempt == 0 else rng.uniform(low, high)
                    q = solver.solve(target_pose, seed)
                    if solver.last_success:
                        sv = solver.min_singular_value(q)
                        if sv > best_sv:
                            best_sv, best_q = sv, q
                if best_sv >= 0.10:
                    break
            if best_q is None:
                failures.append(
                    f"FAIL: arctos reach -- no IK solution for work-zone point "
                    f"({world_x:+.2f}, {world_y:+.2f})"
                )
                continue

            command = np.zeros(len(dof_names), dtype=np.float32)
            for name, value in zip(ARM_JOINT_NAMES, best_q):
                command[dof_names.index(name)] = value
            robot.set_dof_position_targets(command)
            for _ in range(ARGS.reach_steps):
                world.step(render=render)
            measured = _as_numpy(tool.get_world_poses()[0])[0]
            error = float(np.linalg.norm(measured - world_target))
            errors.append(error)
            # Separate "the solver was wrong" from "the arm could not get there":
            # joint error is how far the drives fell short of the commanded pose,
            # fk error is how far the solver's own FK sits from the target.
            reached_q = _as_numpy(robot.get_dof_positions())[0]
            joint_error = float(
                np.abs(
                    np.array([reached_q[dof_names.index(n)] for n in ARM_JOINT_NAMES]) - best_q
                ).max()
            )
            fk_error = float(np.linalg.norm(solver.forward(best_q).translation - local))
            print(
                f"[arctos] work-zone ({world_x:+.2f}, {world_y:+.2f}) min_sv {best_sv:.4f} "
                f"tool error {error * 1000:6.1f} mm  joint error {joint_error:.4f} rad  "
                f"solver fk error {fk_error * 1000:.2f} mm"
            )

        if errors and max(errors) > ARGS.reach_tolerance:
            failures.append(
                f"FAIL: arctos reach -- worst tool error {max(errors) * 1000:.1f} mm "
                f"(tolerance {ARGS.reach_tolerance * 1000:.0f} mm)"
            )
        elif errors:
            print(
                f"PASS: arctos reaches its work zone "
                f"({len(errors)} points, worst {max(errors) * 1000:.1f} mm)"
            )

    print()
    for failure in failures:
        print(failure)
    if failures:
        print(f"[arctos] {len(failures)} check(s) failed")
        return 1
    print("[arctos] all checks passed")
    return 0


if __name__ == "__main__":
    try:
        code = main()
    finally:
        simulation_app.close()
    raise SystemExit(code)
