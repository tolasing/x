"""Does XLeRobot work as an Isaac Sim 6.0.1 articulation? ``--as-delivered`` asks it of upstream's own USD.
Every check asserts from measured PhysX state, not from the absence of an exception."""

from __future__ import annotations

import argparse
import math
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="run without a window")
    parser.add_argument("--no-render", action="store_true", help="step physics without rendering")
    parser.add_argument(
        "--as-delivered",
        action="store_true",
        help="check upstream's xlerobot.usd untouched, instead of the derived override layer",
    )
    parser.add_argument("--settle-steps", type=int, default=240)
    parser.add_argument("--track-steps", type=int, default=240)
    parser.add_argument("--track-tolerance", type=float, default=0.05, help="rad")
    parser.add_argument("--hold-tolerance", type=float, default=0.02, help="rad; sag allowed at home")
    parser.add_argument("--base-tolerance", type=float, default=0.005, help="m; base drift allowed at rest")
    parser.add_argument("--mass-tolerance", type=float, default=0.05, help="kg")
    parser.add_argument(
        "--robot-pose",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "YAW"),
        help="where the robot stands (m, m, rad); default: the home's kitchen spot, else the origin",
    )
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--scene-usd", type=Path, default=None, help="any local environment USD")
    where.add_argument(
        "--home-scene",
        nargs="?",
        const="default",
        default=None,
        metavar="DIGEST",
        help="an Imagine.io SimReady home (gated, instant on accepting; CC BY-NC); bare = the default",
    )
    where.add_argument(
        "--kitchen-scene",
        nargs="?",
        const="default",
        default=None,
        metavar="NAME",
        help="an Imagine.io SimReady kitchen (gated, manual approval; CC-BY); bare = the default",
    )
    parser.add_argument(
        "--rooms",
        type=lambda text: tuple(r for r in text.split(",") if r),
        default=(),
        metavar="A,B",
        help="with --home-scene: keep only these room groups (e.g. Kitchen,LivingRoom); walls stay",
    )
    return parser.parse_args()


ARGS = _parse_args()

# simulation_app.close() can tear the process down hard enough to drop buffered stdout.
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

import numpy as np  # noqa: E402

from xlerobot.asset import SOURCE_URDF, ensure_xlerobot_asset  # noqa: E402
from xlerobot.environment import environment_bounds, environment_from_args  # noqa: E402
from xlerobot.scene import (  # noqa: E402
    BASE_JOINTS,
    BASE_LINK,
    HEAD_JOINTS,
    LEFT_ARM,
    RIGHT_ARM,
    ROBOT_PRIM,
    LinkProbe,
    as_numpy,
    base_floor_filters,
    build_stage,
    find_articulation_root,
    urdf_joints,
    yaw_matrix,
)

# Inside every limit, and different per arm, so a left/right swap shows up as error rather than agreement.
ARM_POSE = {
    "right": {"Rotation": 0.3, "Pitch": 0.5, "Elbow": 0.5, "Wrist_Pitch": 0.4, "Wrist_Roll": 0.6},
    "left": {"Rotation_2": -0.3, "Pitch_2": 0.6, "Elbow_2": 0.4, "Wrist_Pitch_2": -0.3, "Wrist_Roll_2": -0.6},
}
HEAD_POSE = {"head_pan_joint": 0.5, "head_tilt_joint": 0.4}
BASE_POSE = {"root_x_axis_joint": 0.3, "root_y_axis_joint": 0.2, "root_z_rotation_joint": 0.5}
# Jaw travel is 0..1.7 rad; driven a little inside each end so the limit cannot do the drive's work.
JAW_ENDS = (0.05, 1.6)
JAW_SPAN_MIN_M = 0.010


def urdf_total_mass(urdf_path: Path) -> float:
    import xml.etree.ElementTree as ElementTree

    robot = ElementTree.parse(urdf_path).getroot()
    return sum(float(mass.get("value")) for mass in robot.iter("mass"))


def main() -> int:
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.experimental.prims import Articulation
    from isaacsim.core.simulation_manager import SimulationManager
    from pxr import Usd, UsdGeom, UsdPhysics

    if ARGS.as_delivered:
        usd_path = ensure_xlerobot_asset()
        label = "as delivered"
    else:
        from xlerobot.robot import build_xlerobot_usd

        usd_path = build_xlerobot_usd()
        label = "derived"
    print(f"[xlerobot] checking {label}: {usd_path}")
    joints = urdf_joints(SOURCE_URDF)
    expected_dofs = list(joints)

    if not SimulationManager.switch_physics_engine("physx", verbose=True):
        raise RuntimeError("Could not switch Isaac Sim to PhysX")
    context = omni.usd.get_context()
    if not context.new_stage():
        raise RuntimeError("Isaac Sim could not create the stage")
    for _ in range(4):
        simulation_app.update()
    stage = context.get_stage()
    environment = environment_from_args(ARGS.scene_usd, ARGS.kitchen_scene, ARGS.home_scene)
    environment_usd = environment.usd
    if ARGS.robot_pose is None:
        ARGS.robot_pose = environment.robot_pose or (0.0, 0.0, 0.0)
    # As delivered the floor is what holds the cart up, so it must not be filtered out.
    build_stage(
        stage,
        usd_path,
        base_skims_ground=not ARGS.as_delivered,
        robot_pose=tuple(ARGS.robot_pose),
        environment_usd=environment_usd,
        floor_prims=environment.floors,
        rooms=ARGS.rooms,
    )
    for _ in range(8):
        simulation_app.update()

    robot_prim = stage.GetPrimAtPath(ROBOT_PRIM)
    variants = robot_prim.GetVariantSets()
    print(
        "[xlerobot] variants: "
        + ", ".join(f"{n}={variants.GetVariantSet(n).GetVariantSelection()}" for n in variants.GetNames())
    )
    errors = stage.GetCompositionErrors() if hasattr(stage, "GetCompositionErrors") else []
    print(f"[xlerobot] composition errors: {len(errors)}")
    for error in errors[:5]:
        print(f"  {error}")
    if environment_usd is not None:
        low, high = environment_bounds(stage)
        print(
            f"[xlerobot] environment spans {np.round(low, 3).tolist()} .. {np.round(high, 3).tolist()} m; "
            f"robot at {list(ARGS.robot_pose)}"
        )
    articulation_path = find_articulation_root(stage)
    print(f"[xlerobot] base_link skims {len(base_floor_filters(stage))} floor collider(s)")
    print(f"[xlerobot] articulation root composed at {articulation_path}")
    anchors = [
        str(prim.GetPath())
        for prim in stage.Traverse()
        if prim.IsA(UsdPhysics.FixedJoint) and not UsdPhysics.Joint(prim).GetBody0Rel().GetTargets()
    ]
    print(f"[xlerobot] world-anchoring fixed joints: {anchors or 'none -- the articulation root floats'}")

    # Every tensor view must exist before world.reset() initializes PhysX.
    world = World()
    robot = Articulation(articulation_path)
    probe = LinkProbe(stage)
    render = not ARGS.no_render
    world.reset()
    world.step(render=render)
    if not world.is_playing():
        raise RuntimeError("Physics timeline did not start")

    failures: list[str] = []
    dof_names = list(robot.dof_names)
    index = {name: dof_names.index(name) for name in dof_names}

    def step(count: int) -> None:
        for _ in range(count):
            world.step(render=render)

    def command(values: dict[str, float]) -> None:
        targets = as_numpy(robot.get_dof_position_targets())[0].astype(np.float32)
        for name, value in values.items():
            targets[index[name]] = value
        robot.set_dof_position_targets(targets)

    def positions() -> np.ndarray:
        return as_numpy(robot.get_dof_positions())[0]

    def track(values: dict[str, float], label: str) -> dict[str, float]:
        command(values)
        step(ARGS.track_steps)
        reached = positions()
        errs = {name: abs(float(reached[index[name]]) - value) for name, value in values.items()}
        print(f"[xlerobot] {label} error: " + ", ".join(f"{n} {e:.4f}" for n, e in errs.items()))
        return errs

    # 1. the articulation is the robot upstream describes
    print(f"[xlerobot] dof_names ({len(dof_names)}): {dof_names}")
    missing = [name for name in expected_dofs if name not in dof_names]
    extra = [name for name in dof_names if name not in expected_dofs]
    if missing or extra:
        failures.append(
            f"FAIL: import -- URDF has {len(expected_dofs)} DOFs, PhysX {len(dof_names)}; "
            f"missing {missing}, unexpected {extra}"
        )
        return _finish(failures)
    print(f"PASS: import ({len(dof_names)} DOFs, every URDF joint present by name)")

    # 2. limits
    lower, upper = (as_numpy(v)[0] for v in robot.get_dof_limits())
    limit_errors = []
    for name, joint in joints.items():
        got = (float(lower[index[name]]), float(upper[index[name]]))
        if math.isinf(joint.lower):
            # Continuous: PhysX reports an unbounded revolute as its own +-float max.
            if got[0] > -1e3 or got[1] < 1e3:
                limit_errors.append(f"{name}: continuous in the URDF, PhysX bounds it to {got}")
        elif abs(got[0] - joint.lower) > 1e-3 or abs(got[1] - joint.upper) > 1e-3:
            limit_errors.append(f"{name}: URDF ({joint.lower}, {joint.upper}), PhysX {got}")
    if limit_errors:
        failures.append("FAIL: limits -- " + "; ".join(limit_errors))
    else:
        print(f"PASS: limits (all {len(joints)} match the URDF)")

    # 3. mass
    masses = as_numpy(robot.get_link_masses())[0]
    link_names = list(robot.link_names)
    authored = 0.0
    for prim in stage.Traverse():
        if str(prim.GetPath()).startswith(ROBOT_PRIM) and prim.HasAPI(UsdPhysics.MassAPI):
            authored += float(UsdPhysics.MassAPI(prim).GetMassAttr().Get() or 0.0)
    total = float(masses.sum())
    heaviest = sorted(zip(link_names, masses), key=lambda pair: -pair[1])[:3]
    print(
        f"[xlerobot] PhysX mass {total:.4f} kg over {len(link_names)} links (authored USD {authored:.4f}, "
        f"URDF {urdf_total_mass(SOURCE_URDF):.4f}); heaviest " + ", ".join(f"{n} {m:.3f}" for n, m in heaviest)
    )
    zero = [n for n, m in zip(link_names, masses) if m <= 0.0]
    if abs(total - authored) > ARGS.mass_tolerance:
        failures.append(f"FAIL: mass -- authored {authored:.4f} kg, PhysX {total:.4f} kg")
    else:
        print(f"PASS: mass ({total:.4f} kg reached PhysX; zero-mass links {zero or 'none'})")

    # 4. the base stays where it was put
    efforts = as_numpy(robot.get_dof_max_efforts())[0]
    stiffness, damping = (as_numpy(v)[0] for v in robot.get_dof_gains())
    for name in (*BASE_JOINTS, *RIGHT_ARM, *HEAD_JOINTS):
        i = index[name]
        print(f"[xlerobot] drive {name:22s} kp {stiffness[i]:12.4f} kd {damping[i]:10.4f} max effort {efforts[i]:.4g}")
    command({name: 0.0 for name in dof_names})
    base_start, _ = probe.link(BASE_LINK)
    step(ARGS.settle_steps)
    base_end, base_rotation = probe.link(BASE_LINK)
    drift = base_end - base_start
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(base_rotation[2, 2])))))
    print(
        f"[xlerobot] base_link start {np.round(base_start, 4).tolist()} end {np.round(base_end, 4).tolist()} "
        f"(drift xy {np.linalg.norm(drift[:2]) * 1000:.1f} mm, z {drift[2] * 1000:+.1f} mm, tilt {tilt:.2f} deg)"
    )
    settled = positions()
    if not (np.isfinite(settled).all() and np.isfinite(base_end).all()):
        failures.append(f"FAIL: base -- non-finite state after settling: {settled}")
    elif float(np.abs(drift).max()) > ARGS.base_tolerance or tilt > 1.0:
        failures.append(
            f"FAIL: base -- base_link moved {np.round(drift, 4).tolist()} m and tilted {tilt:.2f} deg "
            f"standing still for {ARGS.settle_steps} steps"
        )
    else:
        print(f"PASS: base stands ({float(np.abs(drift).max()) * 1000:.2f} mm, {tilt:.2f} deg)")

    # 5. arms and head hold home
    held = [*RIGHT_ARM, *LEFT_ARM, *HEAD_JOINTS]
    sag = {name: abs(float(settled[index[name]])) for name in held}
    worst = max(sag, key=sag.get)
    if sag[worst] > ARGS.hold_tolerance:
        failures.append(f"FAIL: hold -- {worst} sagged {sag[worst]:.4f} rad at home (tolerance {ARGS.hold_tolerance})")
    else:
        print(f"PASS: hold (worst {worst} {sag[worst]:.4f} rad)")

    # 6. both arms track, each by its own names
    for side, pose in ARM_POSE.items():
        tip_before = probe.tip(side, moving=False)
        errs = track(pose, f"{side} arm")
        tip_after = probe.tip(side, moving=False)
        print(
            f"[xlerobot] {side} fixed-jaw tip {np.round(tip_before, 4).tolist()} -> {np.round(tip_after, 4).tolist()}"
        )
        name = max(errs, key=errs.get)
        if errs[name] > ARGS.track_tolerance:
            failures.append(f"FAIL: track -- {side} arm {name} missed by {errs[name]:.4f} rad")
        else:
            print(f"PASS: {side} arm tracks (worst {name} {errs[name]:.4f} rad)")
    command({name: 0.0 for name in (*RIGHT_ARM, *LEFT_ARM)})
    step(ARGS.track_steps)

    # 7. jaws: which end is open is measured, not assumed
    for side, jaw in (("right", "Jaw"), ("left", "Jaw_2")):
        spans = []
        reached = []
        for end in JAW_ENDS:
            errs = track({jaw: end}, f"{side} jaw -> {end}")
            reached.append(errs[jaw])
            spans.append(float(np.linalg.norm(probe.tip(side, True) - probe.tip(side, False))))
        print(
            f"[xlerobot] {side} jaw tip gap {spans[0] * 1000:.1f} mm at {JAW_ENDS[0]} rad, "
            f"{spans[1] * 1000:.1f} mm at {JAW_ENDS[1]} rad"
        )
        if max(reached) > ARGS.track_tolerance:
            failures.append(f"FAIL: jaws -- {jaw} missed an end by {max(reached):.4f} rad")
        elif abs(spans[1] - spans[0]) < JAW_SPAN_MIN_M:
            failures.append(
                f"FAIL: jaws -- {jaw} moved but the tip gap changed only {abs(spans[1] - spans[0]) * 1000:.1f} mm"
            )
        else:
            opened = JAW_ENDS[int(spans[1] > spans[0])]
            print(f"PASS: {side} jaw opens and closes (open at {opened} rad)")
        track({jaw: 0.0}, f"{side} jaw -> 0")

    # 8. head
    errs = track(HEAD_POSE, "head")
    name = max(errs, key=errs.get)
    if errs[name] > ARGS.track_tolerance:
        failures.append(f"FAIL: head -- {name} missed by {errs[name]:.4f} rad")
    else:
        print(f"PASS: head tracks (worst {name} {errs[name]:.4f} rad)")
    track({name: 0.0 for name in HEAD_JOINTS}, "head -> 0")

    # 9. the virtual base drives the robot, and the arms ride along
    base_before, _ = probe.link(BASE_LINK)
    tip_before = probe.tip("right", moving=False)
    errs = track(BASE_POSE, "base drive")
    base_after, rotation_after = probe.link(BASE_LINK)
    tip_after = probe.tip("right", moving=False)
    # Relative to where the robot was placed: the virtual joints act in the placement's frame.
    placed_yaw = ARGS.robot_pose[2]
    yaw = math.remainder(math.atan2(rotation_after[1, 0], rotation_after[0, 0]) - placed_yaw, math.tau)
    moved = yaw_matrix(-placed_yaw) @ (base_after - base_before)
    want = np.array([BASE_POSE["root_x_axis_joint"], BASE_POSE["root_y_axis_joint"]])
    ride = tip_after - (base_after + yaw_matrix(yaw) @ (tip_before - base_before))
    # The force each drive is still applying at rest: near zero means nothing is fighting it.
    forces = as_numpy(robot.get_dof_projected_joint_forces())[0]
    print(
        f"[xlerobot] base moved {np.round(moved, 4).tolist()} m, yaw {yaw:+.4f} rad "
        f"(commanded {want.tolist()} m, {BASE_POSE['root_z_rotation_joint']} rad); "
        f"right tip ride error {np.linalg.norm(ride) * 1000:.1f} mm; holding "
        + ", ".join(f"{n} {forces[index[n]]:+.1f}" for n in BASE_JOINTS)
    )
    name = max(errs, key=errs.get)
    if errs[name] > ARGS.track_tolerance:
        failures.append(f"FAIL: base drive -- {name} missed by {errs[name]:.4f}")
    elif np.linalg.norm(moved[:2] - want) > 0.01 or abs(yaw - BASE_POSE["root_z_rotation_joint"]) > 0.02:
        failures.append(
            f"FAIL: base drive -- the joints reached their targets but base_link moved "
            f"{np.round(moved, 4).tolist()} m and yawed {yaw:+.4f} rad in the placement frame"
        )
    elif np.linalg.norm(ride) > 0.01:
        failures.append(
            f"FAIL: base drive -- the right arm did not ride the base ({np.linalg.norm(ride) * 1000:.1f} mm)"
        )
    else:
        print("PASS: base drive (x, y and yaw move base_link in the world; the arms ride along)")

    # 10. sensors: reported, never asserted
    cameras = [
        str(prim.GetPath())
        for prim in Usd.PrimRange(robot_prim, Usd.TraverseInstanceProxies())
        if prim.IsA(UsdGeom.Camera)
    ]
    print(f"[xlerobot] camera prims: {cameras or 'none -- the Sensor variant is an empty layer'}")
    return _finish(failures)


def _finish(failures: list[str]) -> int:
    print()
    for failure in failures:
        print(failure)
    if failures:
        print(f"[xlerobot] {len(failures)} check(s) failed")
        return 1
    print("[xlerobot] all checks passed")
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except BaseException:
        traceback.print_exc()
        code = 1
    # Flush, then exit WITHOUT simulation_app.close(): it does not return, so the exit code would be lost.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
