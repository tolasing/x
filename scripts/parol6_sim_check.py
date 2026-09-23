"""Stage-C smoke test: does the repaired PAROL6 work as an Isaac Sim articulation?
Every check asserts from measured physics state, not from the absence of an exception."""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Imported before SimulationApp on purpose: parol6_robot's whole import chain is
# pure Python, no Isaac Sim in it.
from parol6.robot import TOOL_CHOICES  # noqa: E402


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
        "--motor-torque-scale",
        type=float,
        default=None,
        metavar="FACTOR",
        help=(
            "scale the whole derived effort table, for sizing experiments. A FACTOR, "
            "not a torque: the BOM's motor holding torques (0.16/0.45/0.65 N m) and the "
            "reduction ratios are both published and neither is overridable, so this is "
            "the one free scalar left in the derivation"
        ),
    )
    parser.add_argument(
        "--usable-torque-fraction",
        type=float,
        default=None,
        metavar="FRACTION",
        help=(
            "holding torque -> usable joint torque. Ships at 1.0, the motor's raw "
            "STALL figure, so every effort is traceable to a datasheet. Pass 0.5 for "
            "the conventional stepper sizing -- half of holding -- which is what a "
            "positioning drive can actually hold without skipping steps. At 1.0 the "
            "effort table is an upper bound and --payload figures read as ceilings"
        ),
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
            "physics steps to settle each commanded pose. Kept generous for the reason "
            "CLAUDE.md records against the Arctos: measuring a still-moving arm reads "
            "exactly like a failed solve. Upstream's 3.0 rad/s makes this arm about "
            "three times quicker than that one, so it is generous rather than tight"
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
        help="re-measure the flange's bench clearance instead of the reach check",
    )
    parser.add_argument(
        "--tool",
        choices=TOOL_CHOICES,
        default=None,
        help="end-of-arm tool (default: the config's, currently ssg48)",
    )
    parser.add_argument(
        "--payload",
        action="store_true",
        help="hang a mass on the flange and measure the sag against the vendor's claim",
    )
    parser.add_argument(
        "--payload-kg",
        type=float,
        default=1.0,
        help="payload mass for --payload (default: 1.0, the vendor's near-base figure)",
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
# stdout, which silently swallowed every PASS line on the Arctos's first run.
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

from parol6.probe import (  # noqa: E402
    GRASP_ROLLS,
    best_conditioned_grasp,
    flange_frame,
    level_rotation,
    topdown_rotation,
)
from parol6.teleop_math import tcp_from_tool, tcp_offset_vector, tool_from_tcp  # noqa: E402
from parol6.gripper import (  # noqa: E402
    JAW_CLOSED_M,
    JAW_JOINT_NAMES,
    JAW_OPEN_M,
    MEASURED_TIP_GAP_M,
    TOOL_LEFT_JAW_LINK,
    TOOL_RIGHT_JAW_LINK,
)
from parol6.robot import (  # noqa: E402
    ARM_JOINT_NAMES,
    RAIL_JOINT_NAME,
    TOOL_LINK_NAME,
    Parol6UrdfConfig,
    build_parol6_urdf,
    build_parol6_usd,
)
from parol6.scene import (  # noqa: E402
    PAROL6_ROOT,
    link_path,
    WORK_ZONE_GRASP_HEIGHT_M,
    Parol6MountConfig,
    build_parol6_cell,
    find_articulation_root,
    find_base_link,
    verify_mount_frame,
)

ROBOT_ROOT = PAROL6_ROOT

# The jaws are a 24 mm travel, so this is a far tighter proportional tolerance than
# the arm's: 1 mm is 4% of the whole stroke.
JAW_TRACK_TOLERANCE_M = 0.001

PAYLOAD_PATH = "/World/Payload"
# Radii to hang the payload at. The vendor's split is "1 kg near the base, 0.5 kg
# across the workspace", so the sweep has to span the working annulus to see it.
PAYLOAD_RADII = (0.12, 0.20, 0.28)


def _quat_to_matrix(quat) -> np.ndarray:
    """Rotation matrix from Isaac's (w, x, y, z) world-pose quaternion."""
    w, x, y, z = (float(v) for v in _as_numpy(quat))
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _as_numpy(value) -> np.ndarray:
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value, dtype=np.float64)


def authored_limits(urdf_path: Path) -> dict[str, tuple[float, float]]:
    robot = ElementTree.parse(urdf_path).getroot()
    limits = {}
    for joint in robot.findall("joint"):
        limit = joint.find("limit")
        if limit is not None:
            limits[joint.get("name")] = (float(limit.get("lower")), float(limit.get("upper")))
    return limits


def authored_efforts(urdf_path: Path) -> dict[str, float]:
    robot = ElementTree.parse(urdf_path).getroot()
    return {
        joint.get("name"): float(joint.find("limit").get("effort"))
        for joint in robot.findall("joint")
        if joint.find("limit") is not None
    }


def _build_payload(stage, tool_link_path: str, mass_kg: float) -> None:
    """Hang a rigid mass off the flange with a fixed joint.
    A separate rigid body, not extra mass on ``L6``: the moment about joint2 depends on where the mass sits."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    half = 0.02
    cube = UsdGeom.Cube.Define(stage, Sdf.Path(PAYLOAD_PATH))
    cube.CreateSizeAttr().Set(2.0 * half)
    UsdGeom.Xformable(cube.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
    mass_api = UsdPhysics.MassAPI.Apply(cube.GetPrim())
    # Explicit, never a density -- CLAUDE.md's rule against CableConfig deriving one.
    mass_api.CreateMassAttr().Set(float(mass_kg))

    joint = UsdPhysics.FixedJoint.Define(stage, Sdf.Path(f"{PAYLOAD_PATH}_joint"))
    joint.CreateBody0Rel().SetTargets([Sdf.Path(tool_link_path)])
    joint.CreateBody1Rel().SetTargets([Sdf.Path(PAYLOAD_PATH)])


def _payload_sweep(world, robot, tool, solver, frame, mount, dof_names, render, urdf_path) -> None:
    """Does the derived effort table reproduce the vendor's published payload split?
    Reported, never asserted: retuning the torque to match would destroy the only independent check here."""
    efforts = authored_efforts(urdf_path)
    base = np.array(mount.root_position, dtype=np.float64)
    print()
    print(f"=== payload sweep: {ARGS.payload_kg:.2f} kg on the flange ===")
    print(
        "vendor publishes 1 kg near the base and 0.5 kg across the workspace; "
        f"joint2 effort here is {efforts.get('joint2', float('nan')):.2f} N m, "
        "derived from the published 20:1 reduction"
    )
    print(f"{'radius':>8}  {'commanded z':>12}  {'measured z':>11}  {'droop':>9}  {'j2 error':>9}")
    for radius in PAYLOAD_RADII:
        # to_world(): a radius laid off along world +X points away from the counter.
        target_x, target_y = mount.to_world(radius, 0.0)
        world_target = np.array(
            [target_x, target_y, mount.surface_z + WORK_ZONE_GRASP_HEIGHT_M]
        )
        best_q, best_sv = best_conditioned_grasp(
            solver, frame, topdown_rotation, world_target - base, restarts=10, seed=3
        )
        if best_q is None:
            print(f"{radius:>8.2f}  {'no IK solution':>12}")
            continue
        command = np.zeros(len(dof_names), dtype=np.float32)
        for name, value in zip(ARM_JOINT_NAMES, best_q):
            command[dof_names.index(name)] = value
        robot.set_dof_position_targets(command)
        for _ in range(ARGS.reach_steps):
            world.step(render=render)
        measured = _as_numpy(tool.get_world_poses()[0])[0]
        reached = _as_numpy(robot.get_dof_positions())[0]
        j2_error = abs(float(reached[dof_names.index("joint2")]) - float(best_q[1]))
        droop = float(world_target[2] - measured[2])
        print(
            f"{radius:>8.2f}  {world_target[2]:>12.4f}  {measured[2]:>11.4f}  "
            f"{droop * 1000:>+8.1f}mm  {j2_error:>8.4f}r   (min_sv {best_sv:.4f})",
            flush=True,
        )


def _clearance_sweep(world, robot, tool, solver, frame, mount, dof_names, render) -> None:
    """Where does the arm stop tracking as the commanded pose approaches the bench?
    Measures the TCP, not the bare flange: the SSG-48's fingertip plane is what would hit the counter."""
    base = np.array(mount.root_position, dtype=np.float64)
    mount_rotation = np.array(mount.rotation_matrix, dtype=np.float64)
    tcp_offset = tcp_offset_vector(frame)
    probe_x, probe_y = mount.to_world(0.20, 0.0)
    print()
    print(f"=== SSG-48 fingertip clearance at work-zone point ({probe_x:+.2f}, {probe_y:+.2f}) ===")
    print(f"NOTE: a TCP floor, {float(np.linalg.norm(tcp_offset)):.4f} m below the flange")
    for label, rotation_fn in (("top-down", topdown_rotation), ("level", level_rotation)):
        print(f"--- {label} approach")
        print(f"{'commanded':>12}  {'measured':>10}  {'stall':>11}  {'min_sv':>8}")
        for above in (0.20, 0.16, 0.14, 0.12, 0.10, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02):
            tcp_world = np.array([probe_x, probe_y, mount.surface_z + above])
            best_q, best_sv, best_roll = None, -1.0, None
            for roll in GRASP_ROLLS:
                world_rotation = rotation_fn(roll, frame)
                flange_world = tool_from_tcp(world_rotation, tcp_world, tcp_offset)

                def local_fn(r, fl, _R=world_rotation):
                    return mount_rotation.T @ _R

                candidate_q, candidate_sv = best_conditioned_grasp(
                    solver, frame, local_fn,
                    mount_rotation.T @ (flange_world - base),
                    rolls=(roll,),
                )
                if candidate_q is not None and candidate_sv > best_sv:
                    best_q, best_sv, best_roll = candidate_q, candidate_sv, world_rotation
            if best_q is None:
                print(f"{above:>12.3f}  {'no IK solution':>10}")
                continue
            command = np.zeros(len(dof_names), dtype=np.float32)
            for name, value in zip(ARM_JOINT_NAMES, best_q):
                command[dof_names.index(name)] = value
            robot.set_dof_position_targets(command)
            for _ in range(ARGS.reach_steps):
                world.step(render=render)
            flange = _as_numpy(tool.get_world_poses()[0])[0]
            rotation = _quat_to_matrix(_as_numpy(tool.get_world_poses()[1])[0])
            measured = float(tcp_from_tool(rotation, flange, tcp_offset)[2]) - mount.surface_z
            print(
                f"{above:>12.3f}  {measured:>10.4f}  {(measured - above) * 1000:>+10.1f}mm  "
                f"{best_sv:>8.4f}",
                flush=True,
            )


def _check_rail(
    world, robot, cell, config, dof_names, render, failures
) -> None:
    """Drive the carriage to both stops and read back where the arm actually went.
    Four independent claims (DOF exists, limits, direction, off-axis drift); any one can fail alone."""
    from isaacsim.core.experimental.prims import RigidPrim

    if cell is None or not config.rail:
        return
    index = dof_names.index(RAIL_JOINT_NAME)
    base = RigidPrim(cell.base_link_path, reset_xform_op_properties=False)
    tool = RigidPrim(cell.tool_link_path, reset_xform_op_properties=False)

    limits = robot.get_dof_limits()
    raw = _as_numpy(limits[0] if isinstance(limits, tuple) else limits)
    if raw.ndim == 3:
        lower, upper = float(raw[0, index, 0]), float(raw[0, index, 1])
    else:
        lower = float(np.atleast_2d(raw)[0][index])
        upper = float(np.atleast_2d(_as_numpy(limits[1]))[0][index])
    print(
        f"[parol6] rail limits off PhysX: {lower:+.4f} .. {upper:+.4f} m "
        f"(URDF {-config.rail_travel:+.4f} .. {config.rail_travel:+.4f})"
    )
    if max(abs(lower + config.rail_travel), abs(upper - config.rail_travel)) > 1e-3:
        failures.append(
            f"FAIL: rail travel did not reach PhysX -- authored "
            f"+-{config.rail_travel:.4f} m, PhysX reports {lower:+.4f}..{upper:+.4f}. "
            "The derived URDF is stale; re-run parol6/robot.py"
        )
        return

    def _drive(position: float):
        command = _as_numpy(robot.get_dof_position_targets())[0].astype(np.float32)
        command[index] = position
        robot.set_dof_position_targets(command)
        for _ in range(ARGS.settle_steps):
            world.step(render=render)
        reached = float(_as_numpy(robot.get_dof_positions())[0][index])
        return (
            reached,
            np.asarray(_as_numpy(base.get_world_poses()[0])[0], dtype=np.float64).copy(),
            np.asarray(_as_numpy(tool.get_world_poses()[0])[0], dtype=np.float64).copy(),
        )

    centre_q, centre_base, centre_tool = _drive(0.0)
    for label, target in (("forward", upper), ("reverse", lower)):
        reached, base_at, tool_at = _drive(target)
        if abs(reached - target) > 5e-3:
            failures.append(
                f"FAIL: rail {label} stopped at {reached:+.4f} m, commanded "
                f"{target:+.4f}; the carriage cannot reach its own travel limit"
            )
            continue
        moved = base_at - centre_base
        along = float(moved[1])
        off_axis = float(np.linalg.norm(moved[[0, 2]]))
        # The tool has to ride the carriage: same displacement, or the arm is
        # hanging off a joint that moves without carrying anything.
        ride = float(np.linalg.norm((tool_at - centre_tool) - moved))
        if abs(along - target) > 5e-3:
            failures.append(
                f"FAIL: rail {label} moved the base {along:+.4f} m along world Y for "
                f"{target:+.4f} m of joint travel. A sign here means RAIL_AXIS_LOCAL "
                "disagrees with the mount's 180 degree yaw"
            )
        elif off_axis > 5e-3:
            failures.append(
                f"FAIL: rail {label} drifted {off_axis:.4f} m off the rail axis; the "
                "joint origin is not aligned with world Y"
            )
        elif ride > 5e-3:
            failures.append(
                f"FAIL: rail {label} moved the base {along:+.4f} m but the tool went "
                f"{ride:.4f} m somewhere else; the arm is not riding the carriage"
            )
        else:
            print(
                f"[parol6] rail {label}: joint {reached:+.4f} -> base {along:+.4f} m "
                f"along world Y, {off_axis * 1000:.2f} mm off-axis, "
                f"{ride * 1000:.2f} mm of tool ride error"
            )
    _drive(0.0)
    if not any("rail" in f for f in failures):
        print(
            f"PASS: parol6 rail is a driven DOF (+-{config.rail_travel:.4f} m, "
            f"world +Y, tool rides the carriage, centre {centre_q:+.4f})"
        )


def _check_jaws(world, robot, articulation_path, dof_names, render, failures) -> None:
    """Drive the jaws to both endpoints and confirm they CLOSE rather than slide.
    Joint positions look identical either way; only link-origin separation (0->2x travel) tells them apart."""
    from isaacsim.core.experimental.prims import RigidPrim

    jaw_indices = [dof_names.index(name) for name in JAW_JOINT_NAMES]
    jaws = [
        RigidPrim(link_path(articulation_path, name), reset_xform_op_properties=False)
        for name in (TOOL_LEFT_JAW_LINK, TOOL_RIGHT_JAW_LINK)
    ]

    def _drive(position: float) -> tuple[np.ndarray, float]:
        command = _as_numpy(robot.get_dof_position_targets())[0].astype(np.float32)
        for index in jaw_indices:
            command[index] = position
        robot.set_dof_position_targets(command)
        for _ in range(ARGS.track_steps):
            world.step(render=render)
        reached = _as_numpy(robot.get_dof_positions())[0]
        left, right = (_as_numpy(jaw.get_world_poses()[0])[0] for jaw in jaws)
        return reached[jaw_indices], float(np.linalg.norm(left - right))

    at_open, span_open = _drive(JAW_OPEN_M)
    at_closed, span_closed = _drive(JAW_CLOSED_M)

    open_error = float(np.abs(at_open - JAW_OPEN_M).max())
    closed_error = float(np.abs(at_closed - JAW_CLOSED_M).max())
    print(
        f"[parol6] jaws: open target {JAW_OPEN_M:.4f} reached {at_open.round(5).tolist()}, "
        f"closed target {JAW_CLOSED_M:.4f} reached {at_closed.round(5).tolist()}"
    )
    print(
        f"[parol6] jaw link origins {span_open * 1000:.2f} mm apart open, "
        f"{span_closed * 1000:.2f} mm closed; fingertip gap "
        f"{MEASURED_TIP_GAP_M * 1000:.1f} mm -> "
        f"{(MEASURED_TIP_GAP_M - 2.0 * JAW_CLOSED_M) * 1000:.1f} mm"
    )

    worst = max(open_error, closed_error)
    if worst > JAW_TRACK_TOLERANCE_M:
        failures.append(
            f"FAIL: parol6 jaws did not reach their endpoints -- worst error "
            f"{worst * 1000:.2f} mm (tolerance {JAW_TRACK_TOLERANCE_M * 1000:.1f} mm); "
            "upstream authors both jaw joints as fixed, so this is repair (1) not "
            "reaching PhysX"
        )
        return
    expected_span = 2.0 * JAW_CLOSED_M
    if abs(span_closed - expected_span) > 2.0 * JAW_TRACK_TOLERANCE_M:
        failures.append(
            f"FAIL: parol6 jaws moved together, not toward each other -- link origins "
            f"{span_closed * 1000:.2f} mm apart when closed, expected "
            f"{expected_span * 1000:.1f} mm. Both jaws are on the same axis sign, so "
            "the gripper slides sideways instead of closing (see JAW_SIGNS)"
        )
        return
    print(
        f"PASS: parol6 jaws close (both endpoints within {worst * 1000:.2f} mm, "
        f"opposed axes confirmed at {span_closed * 1000:.2f} mm origin separation)"
    )


def main() -> int:
    from isaacsim.core.api import World
    from isaacsim.core.experimental.prims import Articulation
    from isaacsim.core.simulation_manager import SimulationManager
    from isaacsim.core.utils.stage import add_reference_to_stage
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics

    import omni.usd

    overrides = {}
    if ARGS.motor_torque_scale is not None:
        overrides["motor_torque_scale"] = ARGS.motor_torque_scale
    if ARGS.usable_torque_fraction is not None:
        overrides["usable_torque_fraction"] = ARGS.usable_torque_fraction
    if ARGS.tool is not None:
        overrides["tool"] = ARGS.tool
    config = Parol6UrdfConfig(**overrides)
    expected_dofs = config.dof_names
    urdf_path = build_parol6_urdf(config)
    frame = flange_frame(urdf_path)
    usd_path = build_parol6_usd(config)

    if not SimulationManager.switch_physics_engine("physx", verbose=True):
        raise RuntimeError("Could not switch Isaac Sim to PhysX")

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

    mount = Parol6MountConfig()
    cell = None
    if ARGS.scene:
        # Everything physics-related lands before World()/world.reset().
        from parol6.kitchen_scene import build_kitchen
        from parol6.rail import build_parol6_rail

        build_kitchen(stage)
        # The rail the arm stands on, in front of the counter. Static hardware
        # only -- the sliding DOF is not built yet; see parol6_rail's docstring.
        build_parol6_rail(stage)
        for _ in range(8):
            simulation_app.update()
        cell = build_parol6_cell(stage, usd_path, mount)
        verify_mount_frame(stage, mount)
    else:
        add_reference_to_stage(usd_path=usd_path, prim_path=ROBOT_ROOT)
    for _ in range(8):
        simulation_app.update()

    articulation_path = find_articulation_root(stage)
    base_link_path = find_base_link(stage)
    print(f"[parol6] articulation root composed at {articulation_path}", flush=True)
    print(f"[parol6] base link composed at {base_link_path}", flush=True)

    if cell is not None and ARGS.payload:
        _build_payload(stage, cell.tool_link_path, ARGS.payload_kg)
        for _ in range(4):
            simulation_app.update()

    # Every tensor view must exist before world.reset() initializes PhysX.
    world = World()
    robot = Articulation(articulation_path)
    render = not ARGS.no_render
    world.reset()
    world.step(render=render)
    if not world.is_playing():
        raise RuntimeError("Physics timeline did not start")

    failures: list[str] = []

    # 1. the articulation is the robot we authored
    dof_names = list(robot.dof_names)
    print(f"[parol6] dof_names: {dof_names}")
    missing = [name for name in expected_dofs if name not in dof_names]
    if missing or len(dof_names) != len(expected_dofs):
        failures.append(
            f"FAIL: parol6 import -- expected {len(expected_dofs)} DOFs {list(expected_dofs)}, "
            f"got {len(dof_names)} {dof_names} (missing {missing})"
        )
    else:
        # Doubles as the read-back for two repairs: the L1..L6 rename, and the jaw
        # joints becoming prismatic instead of fixed.
        print(
            f"PASS: parol6 import ({len(dof_names)} DOFs, all resolved by name; "
            "upstream's L1..L6 joint names were renamed, its fixed jaw joints became "
            "prismatic, and both reached PhysX)"
        )

    arm_indices = [dof_names.index(name) for name in ARM_JOINT_NAMES if name in dof_names]

    # 2. did the joint limits reach PhysX?
    expected_limits = authored_limits(urdf_path)
    measured_limits = robot.get_dof_limits()
    lower = _as_numpy(measured_limits[0] if isinstance(measured_limits, tuple) else measured_limits)
    if lower.ndim == 3:  # (envs, dofs, 2)
        lower_arr, upper_arr = lower[0, :, 0], lower[0, :, 1]
    else:
        upper = _as_numpy(measured_limits[1])
        lower_arr, upper_arr = np.atleast_2d(lower)[0], np.atleast_2d(upper)[0]

    limit_errors = []
    for name in expected_dofs:
        if name not in dof_names:
            continue
        index = dof_names.index(name)
        want = expected_limits[name]
        got = (float(lower_arr[index]), float(upper_arr[index]))
        if abs(got[0] - want[0]) > 1e-3 or abs(got[1] - want[1]) > 1e-3:
            limit_errors.append(f"{name}: authored {want}, PhysX reports {got}")
    if limit_errors:
        failures.append("FAIL: parol6 joint limits did not reach PhysX -- " + "; ".join(limit_errors))
    else:
        print(
            "PASS: parol6 joint limits reached PhysX "
            f"(all {len(expected_dofs)} driven joints match the derived URDF; upstream's "
            "L6 was continuous and its jaw joints had no limits at all)"
        )

    # 3. did the 1.735x mass correction reach PhysX?
    masses = _as_numpy(robot.get_link_masses())
    total_mass = float(masses.sum())
    print(f"[parol6] PhysX link masses sum to {total_mass:.4f} kg")
    # Three terms, reported separately and never summed: folding them together would
    # turn a checkable figure into an unfalsifiable one.
    carriage = config.carriage_mass if config.rail else 0.0
    split = (
        f"{config.target_total_mass_kg:.2f} arm + "
        f"{config.total_mass_kg - config.target_total_mass_kg:.3f} tool"
        + (f" + {carriage:.3f} carriage" if config.rail else "")
    )
    if abs(total_mass - config.physx_total_mass_kg) > 0.05:
        failures.append(
            f"FAIL: parol6 mass correction did not reach PhysX -- authored "
            f"{config.physx_total_mass_kg:.2f} kg ({split}), PhysX "
            f"reports {total_mass:.4f} kg (upstream's uncorrected arm total is 3.17 kg, "
            "and upstream's gripper links carry no mass at all)"
        )
    else:
        print(
            f"PASS: parol6 mass correction reached PhysX ({total_mass:.4f} kg = {split})"
        )

    # 4. the base is pinned and the arm holds itself up
    home = np.zeros(len(dof_names), dtype=np.float32)
    robot.set_dof_position_targets(home)
    base_start = _as_numpy(robot.get_world_poses()[0])
    for _ in range(ARGS.settle_steps):
        world.step(render=render)
    base_end = _as_numpy(robot.get_world_poses()[0])
    base_drift = float(np.abs(base_end - base_start).max())
    settled = _as_numpy(robot.get_dof_positions())[0]
    if not np.isfinite(settled).all():
        failures.append(f"FAIL: parol6 produced non-finite joint positions: {settled}")
    sag = float(np.abs(settled[arm_indices]).max()) if arm_indices else 0.0
    print(f"[parol6] base drift {base_drift:.6f} m, worst arm joint sag {sag:.4f} rad")
    if base_drift > 1e-4:
        failures.append(f"FAIL: parol6 base moved {base_drift:.6f} m -- fix_base did not take")
    elif sag > ARGS.hold_tolerance:
        failures.append(
            f"FAIL: parol6 drives sag {sag:.4f} rad holding the home pose "
            f"(tolerance {ARGS.hold_tolerance})"
        )
    else:
        print(
            f"PASS: parol6 holds its home pose (base fixed to {base_drift:.6f} m, "
            f"sag {sag:.4f} rad)"
        )

    # 5. the drives actually track a commanded pose
    target = np.zeros(len(dof_names), dtype=np.float32)
    # Inside upstream's published limits, which are asymmetric: joint2 is
    # -0.98..1.0 and joint3 -2.0..1.3, so the Arctos's command set would clip.
    commanded = {
        "joint1": 0.6,
        "joint2": -0.5,
        "joint3": 0.7,
        "joint4": -0.4,
        "joint5": 0.5,
        "joint6": 0.8,
    }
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
        "[parol6] tracking error per joint: "
        + ", ".join(f"{name} {error:.4f}" for name, error in errors.items())
    )
    if not np.isfinite(reached).all():
        failures.append(f"FAIL: parol6 produced non-finite joint positions: {reached}")
    elif worst > ARGS.track_tolerance:
        failures.append(
            f"FAIL: parol6 drives -- {worst_name} missed its target by {worst:.4f} rad "
            f"(tolerance {ARGS.track_tolerance})"
        )
    else:
        print(f"PASS: parol6 drives track (worst {worst_name} {worst:.4f} rad)")

    # 5b. do the jaws actually close, and in opposite directions?
    if config.has_tool:
        _check_jaws(world, robot, articulation_path, dof_names, render, failures)

    # 5c. is the rail a real DOF, and does it go the right way?
    _check_rail(world, robot, cell, config, dof_names, render, failures)

    # 6. work-cell checks
    if cell is not None:
        from isaacsim.core.experimental.prims import RigidPrim

        from parol6.arm_ik import PinocchioArmIK

        solver = PinocchioArmIK(str(urdf_path), list(ARM_JOINT_NAMES), ee_frame=TOOL_LINK_NAME)
        tool = RigidPrim(cell.tool_link_path, reset_xform_op_properties=False)
        base = np.array(mount.root_position, dtype=np.float64)

        if ARGS.clearance_sweep:
            _clearance_sweep(world, robot, tool, solver, frame, mount, dof_names, render)
            return 0
        if ARGS.payload:
            _payload_sweep(
                world, robot, tool, solver, frame, mount, dof_names, render, urdf_path
            )
            return 0

        standoff = (
            ARGS.grasp_height if ARGS.grasp_height is not None else WORK_ZONE_GRASP_HEIGHT_M
        )
        grasp_z = mount.surface_z + standoff
        # The grasp height is the TCP's, not the flange's: commanding the flange
        # straight to it drove the jaws through the bench (measured, 278 mm reach error).
        tcp_offset = tcp_offset_vector(frame)
        print(
            f"[parol6] {ARGS.approach} grasp at {standoff:.3f} m above the surface, "
            f"commanded at the {'TCP' if config.has_tool else 'flange'} "
            f"(tool offset {float(np.linalg.norm(tcp_offset)):.4f} m; the flange's own "
            f"floor is {0.0261:.4f} m above the base plane)"
        )
        # Points laid out in polar terms about the mount, not as bounding-box corners:
        # the box's own corners sit inside the base casting, behind the arm.
        targets = [
            mount.to_world(radius * math.cos(azimuth), radius * math.sin(azimuth))
            for radius, azimuth in (
                (0.14, 0.0),
                (0.22, 0.0),
                (0.28, 0.0),
                (0.20, math.radians(-70.0)),
                (0.20, math.radians(70.0)),
            )
        ]
        outside = [(x, y) for x, y in targets if not mount.in_work_zone(x, y)]
        if outside:
            failures.append(
                f"FAIL: parol6 reach -- the check's own targets {outside} are outside "
                "the measured work zone; fix the targets, not the zone"
            )
        mount_rotation = np.array(mount.rotation_matrix, dtype=np.float64)
        errors = []
        for world_x, world_y in targets:
            tcp_target = np.array([world_x, world_y, grasp_z], dtype=np.float64)
            rotation_fn = level_rotation if ARGS.approach == "level" else topdown_rotation
            # One roll at a time: each implies a different flange target, and unlike
            # top-down, a level approach is not roll-invariant.
            best_q, best_sv, world_target = None, -1.0, None
            # The solver is rooted at base_link, which is YAWED to face the counter, so
            # both halves of the pose must be carried into that frame first.
            def local_rotation_fn(roll, flange, _fn=rotation_fn):
                return mount_rotation.T @ _fn(roll, flange)

            for roll in GRASP_ROLLS:
                flange_world = tool_from_tcp(rotation_fn(roll, frame), tcp_target, tcp_offset)
                candidate_q, candidate_sv = best_conditioned_grasp(
                    solver, frame, local_rotation_fn,
                    mount_rotation.T @ (flange_world - base),
                    rolls=(roll,), restarts=10, seed=3,
                )
                if candidate_q is not None and candidate_sv > best_sv:
                    best_q, best_sv, world_target = candidate_q, candidate_sv, flange_world
            local = None if world_target is None else mount_rotation.T @ (world_target - base)
            if best_q is None:
                failures.append(
                    f"FAIL: parol6 reach -- no IK solution for work-zone point "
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
            # Three separate errors, always: any one alone has pointed at the wrong
            # culprit before.
            reached_q = _as_numpy(robot.get_dof_positions())[0]
            joint_error = float(
                np.abs(
                    np.array([reached_q[dof_names.index(n)] for n in ARM_JOINT_NAMES]) - best_q
                ).max()
            )
            # The carriage, reported alongside: the solver holds the rail at neutral 0,
            # so a carriage anywhere else shows up as error the joint/FK columns can't explain.
            rail_at = 0.0
            rail_load = 0.0
            if RAIL_JOINT_NAME in dof_names:
                rail_index = dof_names.index(RAIL_JOINT_NAME)
                rail_at = float(reached_q[rail_index])
                # The force the drive is applying: pinned at its ceiling means something
                # is pushing it, slack means a gain problem -- identical in position alone.
                forces = np.atleast_2d(_as_numpy(robot.get_dof_projected_joint_forces()))[0]
                rail_load = float(forces[rail_index])
            fk_error = float(np.linalg.norm(solver.forward(best_q).translation - local))
            # The TCP is what the grasp cares about; the flange error is what the drives
            # were actually asked for. Report both.
            measured_rotation = _quat_to_matrix(_as_numpy(tool.get_world_poses()[1])[0])
            tcp_error = float(
                np.linalg.norm(
                    tcp_from_tool(measured_rotation, measured, tcp_offset) - tcp_target
                )
            )
            print(
                f"[parol6] work-zone ({world_x:+.2f}, {world_y:+.2f}) min_sv {best_sv:.4f} "
                f"tool error {error * 1000:6.1f} mm  tcp error {tcp_error * 1000:6.1f} mm  "
                f"joint error {joint_error:.4f} rad  solver fk error {fk_error * 1000:.2f} mm"
                f"  rail {rail_at:+.4f} ({rail_load:+.1f} N)"
            )

        if errors and max(errors) > ARGS.reach_tolerance:
            failures.append(
                f"FAIL: parol6 reach -- worst tool error {max(errors) * 1000:.1f} mm "
                f"(tolerance {ARGS.reach_tolerance * 1000:.0f} mm)"
            )
        elif errors:
            print(
                f"PASS: parol6 reaches its work zone "
                f"({len(errors)} points, worst {max(errors) * 1000:.1f} mm)"
            )

    print()
    for failure in failures:
        print(failure)
    if failures:
        print(f"[parol6] {len(failures)} check(s) failed")
        return 1
    print("[parol6] all checks passed")
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except BaseException:
        traceback.print_exc()
        code = 1
    # Flush, then exit WITHOUT calling simulation_app.close(): it does not return, so
    # anything after it -- including the exit code -- is dead code; os._exit skips atexit too.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
