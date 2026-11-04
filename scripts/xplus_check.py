"""Does the SO-101 Plus robot do what its spec says? Joint limits, the payload each arm holds, and how it holds it.
Every check asserts from measured PhysX state, not from the absence of an exception."""

from __future__ import annotations

import argparse
import math
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from xplus.arm import GEOMETRIES  # noqa: E402
from xplus.servos import CONFIGS, DEFAULT_CONFIG  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="run without a window")
    parser.add_argument("--no-render", action="store_true", help="step physics without rendering")
    parser.add_argument("--geometry", choices=GEOMETRIES, default="so101", help="SO-101 URDF, or the spec's model")
    parser.add_argument("--config", choices=sorted(CONFIGS), default=DEFAULT_CONFIG, help="servo configuration")
    parser.add_argument("--spring", type=float, default=None, help="J2/J3 springs (fraction); default: the config's")
    parser.add_argument("--payload-only", action="store_true", help="skip the joint-end trials (the slow part)")
    parser.add_argument("--settle-steps", type=int, default=480)
    parser.add_argument("--track-steps", type=int, default=360)
    parser.add_argument("--hold-steps", type=int, default=480, help="steps of the 2 s payload hold (240 Hz)")
    parser.add_argument("--track-tolerance", type=float, default=0.02, help="rad; reaching a limit")
    parser.add_argument("--stop-tolerance", type=float, default=0.01, help="rad; overdriving a limit")
    parser.add_argument("--base-tolerance", type=float, default=0.005, help="m; chassis drift standing still")
    return parser.parse_args()


ARGS = _parse_args()

# simulation_app.close() can tear the process down hard enough to drop buffered stdout.
sys.stdout.reconfigure(line_buffering=True)

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp(
    {"headless": ARGS.headless, "renderer": "RaytracedLighting", "width": 1280, "height": 720, "multi_gpu": False},
    experience="/isaac-sim/apps/isaacsim.exp.full.kit",
)

import numpy as np  # noqa: E402

from xplus.robot import SIDES, build_robot, limit_trial_start, write_robot_usd  # noqa: E402
from xplus.scene import build_stage  # noqa: E402
from xplus.servos import (  # noqa: E402
    ARM_JOINTS,
    KGCM_TO_NM,
    SPEC_JOINT,
    SPEC_RESULTS,
    SPRUNG_JOINTS,
    servo_for,
)
from xplus.sim import RobotSim  # noqa: E402

PHYSICS_DT = 1.0 / 240.0
# Section 1: ">= 500 g continuous at full reach".
REQUIRED_CONTINUOUS_KG = 0.5
# The spec's static sweep (section 7): shoulder in 10 deg steps, elbow 10 deg, wrist 20 deg.
SWEEP_STEPS_DEG = {"shoulder_lift": 10.0, "elbow_flex": 10.0, "wrist_flex": 20.0}
# The dynamic hold brackets each limit this closely; a joint over its torque drops, by design.
HOLD_BRACKET = (0.97, 1.03)
# A servo whose drive torque sits at its clamp is saturated: it is no longer holding, it is sagging.
SATURATED = 0.995
ARM_CHECKED = "right"
OVERDRIVE_RAD = 0.2
OVERDRIVE_LIFT_M = 0.02
# Where no path to an end is clear, the joint must stop within this of where its boxes first meet.
CONTACT_TOLERANCE_RAD = math.radians(3.0)


def sweep_values(lower: float, upper: float, step_deg: float) -> np.ndarray:
    count = int(round(math.degrees(upper - lower) / step_deg)) + 1
    return np.linspace(lower, upper, count)


def main() -> int:
    config = CONFIGS[ARGS.config]
    spring = config.spring if ARGS.spring is None else ARGS.spring
    robot = build_robot(ARGS.geometry, config)
    arm = robot.arm
    usd_path, filtered = write_robot_usd(robot)
    print(f"[xplus] {ARGS.geometry} geometry, config {config.name} ({config.title}), springs {spring:.0%}")
    print("[xplus] servos: " + ", ".join(f"{SPEC_JOINT[j]} {servo_for(config, j).name}" for j in ARM_JOINTS))
    print(f"[xplus] robot: {usd_path}")
    print(f"[xplus] collider pairs filtered as built-in overlaps: {filtered or 'none'}")

    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.simulation_manager import SimulationManager

    if not SimulationManager.switch_physics_engine("physx", verbose=True):
        raise RuntimeError("Could not switch Isaac Sim to PhysX")
    context = omni.usd.get_context()
    if not context.new_stage():
        raise RuntimeError("Isaac Sim could not create the stage")
    for _ in range(4):
        simulation_app.update()
    stage = context.get_stage()
    build_stage(stage, usd_path)
    for _ in range(8):
        simulation_app.update()

    # Every tensor view must exist before world.reset() initializes PhysX.
    world = World(physics_dt=PHYSICS_DT, rendering_dt=PHYSICS_DT * 4)
    sim = RobotSim(world, stage, robot, spring=spring, render=not ARGS.no_render)
    sim.reset()
    failures: list[str] = []

    # 1. the articulation is the robot the model describes
    expected = [joint.name for joint in robot.dofs]
    missing = sorted(set(expected) - set(sim.dof_names))
    extra = sorted(set(sim.dof_names) - set(expected))
    if missing or extra:
        failures.append(f"FAIL: import -- missing DOFs {missing}, unexpected {extra}")
        return _finish(failures)
    print(f"PASS: import ({len(sim.dof_names)} DOFs, each by name)")

    # 2. mass
    total = sim.total_mass()
    groups = {side: sum(sim.link_mass(f"{side}_{name}") for name in arm.links) for side in SIDES}
    base = total - sum(groups.values())
    print(
        f"[xplus] PhysX mass {total:.4f} kg: base, torso and tray {base:.3f}, arms "
        + ", ".join(f"{side} {mass:.3f}" for side, mass in groups.items())
        + f"; with 0.5 kg in each hand {total + 1.0 - 2 * sim.empty_payload:.2f} kg vs section 10.3's ~16.7 kg"
    )
    if abs(total - robot.mass()) > 1e-3:
        failures.append(f"FAIL: mass -- model {robot.mass():.4f} kg, PhysX {total:.4f} kg")
    else:
        print(f"PASS: mass ({total:.4f} kg reached PhysX)")

    # 3. it stands at ready: wheels and casters on the floor, arms and lift holding
    sim.go(robot.ready(), teleport=True)
    start, _ = sim.chassis_pose()
    sim.step(ARGS.settle_steps)
    end, rotation = sim.chassis_pose()
    drift = end - start
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(rotation[2, 2])))))
    errors = sim.errors(robot.ready())
    worst = max(errors, key=errors.get)
    print(
        f"[xplus] chassis drift xy {np.linalg.norm(drift[:2]) * 1000:.2f} mm, z {drift[2] * 1000:+.2f} mm, "
        f"tilt {tilt:.3f} deg; worst joint {worst} {errors[worst]:.4f}"
    )
    if not np.isfinite(sim.positions()).all():
        failures.append("FAIL: stands -- non-finite state at rest")
        return _finish(failures)
    if float(np.abs(drift).max()) > ARGS.base_tolerance or tilt > 1.0 or errors[worst] > ARGS.track_tolerance:
        failures.append(
            f"FAIL: stands -- drift {np.round(drift, 4).tolist()} m, tilt {tilt:.2f} deg, "
            f"{worst} off by {errors[worst]:.4f}"
        )
    else:
        print("PASS: stands at ready")

    # 4. limits: the authored ones reached PhysX, every joint reaches both ends, and a stop stops
    lower, upper = sim.limits()
    wrong = [
        f"{j.name}: model ({j.lower:.4f}, {j.upper:.4f}), PhysX ({lower[j.name]:.4f}, {upper[j.name]:.4f})"
        for j in robot.dofs
        if j.kind != "continuous" and (abs(lower[j.name] - j.lower) > 1e-3 or abs(upper[j.name] - j.upper) > 1e-3)
    ]
    if wrong:
        failures.append("FAIL: limits -- " + "; ".join(wrong))
    else:
        print(f"PASS: limits ({sum(j.kind != 'continuous' for j in robot.dofs)} bounded DOFs match the model)")
    if ARGS.payload_only:
        print("[xplus] joint ends skipped (--payload-only)")
    else:
        failures += joint_ends(sim, robot, lower, upper)

    # 5. payload: the spec's static sweep, read off PhysX's own gravity terms. The base starts level:
    # on sprung casters the joint-end trials leave it tilted 2.3 deg, and the sweep then disagreed with
    # the hand model by 158 mN*m and J2 saturated at 0.97x (measured); placed afresh, they agree to 6.
    left_at, left_rotation = sim.chassis_pose()
    print(
        f"[xplus] before the sweep the chassis sat at ({left_at[0]:+.3f}, {left_at[1]:+.3f}) m, tilted "
        f"{math.degrees(math.acos(min(1.0, float(left_rotation[2, 2])))):.2f} deg; placed level again"
    )
    sim.place(0.0, 0.0)
    sim.step(ARGS.settle_steps // 2)
    names = ("shoulder_lift", "elbow_flex", "wrist_flex")
    grids = [sweep_values(arm.joint(n).lower, arm.joint(n).upper, SWEEP_STEPS_DEG[n]) for n in names]
    poses = [dict(zip(names, (a, b, c))) for a in grids[0] for b in grids[1] for c in grids[2]]
    poses.append(dict(arm.extended))
    arm_torque, per_kg = sim.gravity_sweep(ARM_CHECKED, poses)
    hand = np.array([[arm.holding_torques(p, 0.0)[j] for j in ARM_JOINTS[:5]] for p in poses])
    hand_kg = np.array([[arm.holding_torques(p, 1.0)[j] for j in ARM_JOINTS[:5]] for p in poses]) - hand
    deviation = max(float(np.abs(arm_torque - hand).max()), float(np.abs(per_kg - hand_kg).max()))
    print(f"[xplus] {len(poses)} poses swept; PhysX gravity vs the hand model: worst {deviation * 1000:.3f} mN*m")
    if deviation > 0.01 * float(np.abs(per_kg).max()):
        failures.append(f"FAIL: model -- PhysX's gravity terms differ from the hand model by {deviation:.4f} N*m")

    sprung = np.array([spring if j in SPRUNG_JOINTS else 0.0 for j in ARM_JOINTS[:5]])
    rated = np.array([servo_for(config, j).rated_nm for j in ARM_JOINTS[:5]])
    stall = np.array([servo_for(config, j).stall_nm for j in ARM_JOINTS[:5]])
    results = {}
    for label, capacity in (("continuous", rated), ("brief", stall)):
        limit, pose_index, joint_index = payload_limit(arm_torque, per_kg, sprung, capacity)
        results[label] = (limit, poses[pose_index], ARM_JOINTS[joint_index])
    cont_kg, worst_pose, cont_joint = results["continuous"]
    brief_kg, brief_pose, brief_joint = results["brief"]
    spec = SPEC_RESULTS.get(config.name)
    print(
        f"[xplus] continuous {cont_kg:.3f} kg, limited by {SPEC_JOINT[cont_joint]} at "
        + ", ".join(f"{k} {math.degrees(v):+.1f} deg" for k, v in worst_pose.items())
        + f"; brief {brief_kg:.3f} kg, limited by {SPEC_JOINT[brief_joint]}"
        + (f"  (spec: {spec.continuous_kg} kg {spec.limit}, brief {spec.brief_kg} kg)" if spec else "")
    )
    extension_index = len(poses) - 1
    arm_at_ext = arm_torque[extension_index] / KGCM_TO_NM
    print(
        "[xplus] arm's own weight at full extension, kg*cm (no springs): "
        + ", ".join(f"{SPEC_JOINT[j]} {abs(arm_at_ext[i]):.2f}" for i, j in enumerate(ARM_JOINTS[:5]) if i in (1, 2, 3))
        + "; payload lever: "
        + ", ".join(
            f"{SPEC_JOINT[j]} {abs(per_kg[extension_index][i]) / KGCM_TO_NM:.1f} cm"
            for i, j in enumerate(ARM_JOINTS[:5])
            if i in (1, 2, 3)
        )
    )
    if cont_kg < REQUIRED_CONTINUOUS_KG:
        failures.append(
            f"FAIL: payload -- {cont_kg:.3f} kg continuous, under the {REQUIRED_CONTINUOUS_KG} kg "
            f"requirement ({SPEC_JOINT[cont_joint]})"
        )
    else:
        print(f"PASS: payload ({cont_kg:.3f} kg continuous >= {REQUIRED_CONTINUOUS_KG} kg)")
    if ARGS.geometry == "spec" and spec is not None:
        off = abs(cont_kg - spec.continuous_kg), abs(brief_kg - spec.brief_kg)
        if max(off) > 0.02 or SPEC_JOINT[cont_joint] != spec.limit:
            failures.append(
                f"FAIL: spec -- the spec's own model gives {cont_kg:.3f}/{brief_kg:.3f} kg ({SPEC_JOINT[cont_joint]}), "
                f"the spec says {spec.continuous_kg}/{spec.brief_kg} kg ({spec.limit})"
            )
        else:
            print(
                f"PASS: spec (its own model reproduces {spec.continuous_kg} kg {spec.limit}, brief {spec.brief_kg} kg)"
            )

    # 6. the limits are real: torque-clamped servos hold just under them, and one saturates just over
    for label, clamp in (("continuous", "rated"), ("brief", "stall")):
        limit, pose, joint = results[label]
        saturated = []
        for factor in HOLD_BRACKET:
            outcome = sim.hold(ARM_CHECKED, pose, limit * factor, clamp, ARGS.hold_steps)
            saturated.append([j for j in ARM_JOINTS[:5] if outcome.load[j] > SATURATED])
            print(
                f"[xplus] {label} hold, {clamp} clamps, {limit * factor:.3f} kg ({factor:.2f}x): "
                f"TCP sag {outcome.sag_m * 1000:.1f} mm; torque / clamp: "
                + ", ".join(f"{SPEC_JOINT[j]} {outcome.load[j]:.3f}" for j in ARM_JOINTS[:5])
            )
        if saturated[0]:
            failures.append(f"FAIL: {label} hold -- {saturated[0]} saturated at {HOLD_BRACKET[0]}x the limit")
        elif saturated[1] != [joint]:
            failures.append(
                f"FAIL: {label} hold -- at {HOLD_BRACKET[1]}x {saturated[1] or 'nothing'} saturated, not {joint}"
            )
        else:
            print(
                f"PASS: {label} hold ({HOLD_BRACKET[0]}x holds; "
                f"at {HOLD_BRACKET[1]}x {SPEC_JOINT[joint]} alone saturates)"
            )

    # 7. section 7.1's 500 g hold at the worst pose, rated clamps
    outcome = sim.hold(ARM_CHECKED, worst_pose, REQUIRED_CONTINUOUS_KG, "rated", ARGS.hold_steps)
    rows = []
    for j in ARM_JOINTS[:5]:
        servo = servo_for(config, j)
        rows.append(
            f"{SPEC_JOINT[j]} {servo.name}: drive {abs(outcome.torques[j]) / KGCM_TO_NM:.1f} kg*cm "
            f"({outcome.load[j]:.0%} of rated), error {math.degrees(outcome.errors[j]):.2f} deg"
        )
    print("[xplus] 500 g at the worst pose, springs on:\n  " + "\n  ".join(rows))
    sag_note = f" (spec: {spec.hold_sag_mm} mm)" if spec else ""
    print(f"[xplus] TCP sag holding 500 g: {outcome.sag_m * 1000:.1f} mm{sag_note}")
    over = [j for j in ARM_JOINTS[:5] if outcome.load[j] > SATURATED]
    if over:
        failures.append(f"FAIL: 500 g -- {over} saturated holding 500 g")
    else:
        print(f"PASS: 500 g hold (every joint under its rated torque; TCP sag {outcome.sag_m * 1000:.1f} mm)")

    # 8. the two arms are the same arm
    sim.place(0.0, 0.0)
    sim.step(ARGS.settle_steps // 2)
    right, right_kg = sim.gravity_sweep("right", [worst_pose])
    left, left_kg = sim.gravity_sweep("left", [worst_pose])
    mismatch = float(np.abs(np.concatenate([right - left, right_kg - left_kg])).max())
    if mismatch > 0.01 * float(np.abs(right_kg).max()):
        failures.append(f"FAIL: arms -- left and right gravity terms differ by {mismatch:.4f} N*m at the same pose")
    else:
        print(f"PASS: arms (left equals right to {mismatch * 1000:.3f} mN*m)")
    print(
        f"[xplus] summary {ARGS.geometry} {config.name}: continuous {cont_kg:.2f} kg ({SPEC_JOINT[cont_joint]}), "
        f"brief {brief_kg:.2f} kg ({SPEC_JOINT[brief_joint]}), 500 g sag {outcome.sag_m * 1000:.1f} mm"
    )
    return _finish(failures)


def joint_ends(sim: RobotSim, robot, lower: dict[str, float], upper: dict[str, float]) -> list[str]:
    """Every arm joint and the lift driven to each end, then past it: it must get there and stop there.
    An end no path reaches without the robot's boxes meeting must stop where they meet instead."""
    blocked, geometry_stops = [], []
    for side in SIDES:
        for name in ARM_JOINTS:
            dof = f"{side}_{name}"
            for end_value, beyond in ((lower[dof], -OVERDRIVE_RAD), (upper[dof], OVERDRIVE_RAD)):
                start, contact = limit_trial_start(robot, side, name, end_value)
                moved = {k: v for k, v in start.items() if k.startswith(side) and abs(v - robot.ready()[k]) > 1e-9}
                if moved:
                    print(
                        f"[xplus] {dof} -> {end_value:+.3f} folds into the robot from ready; run from "
                        + ", ".join(f"{k} {v:+.2f}" for k, v in moved.items())
                    )
                sim.go(start, teleport=True)
                sim.step(ARGS.settle_steps // 4)
                reached = sim.track({dof: end_value}, ARGS.track_steps)[dof]
                sim.track({dof: end_value + beyond}, ARGS.track_steps)
                at = sim.positions_by_name()[dof]
                if contact is not None:
                    # No path reaches this end without the boxes meeting: PhysX must stop it there, not let it through.
                    geometry_stops.append(
                        f"{dof} {math.degrees(end_value):+.1f} deg: stopped at {math.degrees(at):+.1f}, "
                        f"the boxes meet at {math.degrees(contact):+.1f}"
                    )
                    if abs(at - contact) > CONTACT_TOLERANCE_RAD:
                        blocked.append(f"{dof}: stopped at {at:+.4f}, but its boxes meet at {contact:+.4f}")
                elif reached > ARGS.track_tolerance or abs(at - end_value) > ARGS.stop_tolerance:
                    blocked.append(
                        f"{dof} -> {end_value:+.3f}: missed by {reached:.4f}, overdriven to {at - end_value:+.4f}"
                    )
    for end_value, beyond in ((lower["torso_lift"], -OVERDRIVE_LIFT_M), (upper["torso_lift"], OVERDRIVE_LIFT_M)):
        sim.go(robot.ready(), teleport=True)
        reached = sim.track({"torso_lift": end_value}, ARGS.track_steps)["torso_lift"]
        sim.track({"torso_lift": end_value + beyond}, ARGS.track_steps)
        at = sim.positions_by_name()["torso_lift"]
        if reached > 0.002 or abs(at - end_value) > 0.002:
            blocked.append(f"torso_lift -> {end_value:.3f} m: at {at:.4f}")
    for stop in geometry_stops:
        print(f"[xplus] stopped by the robot's own boxes short of its limit: {stop}")
    if blocked:
        return ["FAIL: joint ends -- " + "; ".join(blocked)]
    short = f"; {len(geometry_stops)} end(s) stop where the boxes meet, listed above" if geometry_stops else ""
    print(f"PASS: joint ends (every arm joint and the lift reach both ends and stop there when overdriven{short})")
    return []


def payload_limit(arm_torque: np.ndarray, per_kg: np.ndarray, sprung: np.ndarray, capacity: np.ndarray):
    """The heaviest payload every joint can hold at every pose: required torque is
    |(1 - spring) * arm + p * per_kg| <= capacity, solved for p per joint and pose, then minimised."""
    own = (1.0 - sprung) * arm_torque
    with np.errstate(divide="ignore", invalid="ignore"):
        limit = (capacity - own * np.sign(per_kg)) / np.abs(per_kg)
    limit = np.where(np.abs(per_kg) < 1e-6, np.inf, limit)
    # A joint that cannot hold the arm itself at a pose holds no payload there.
    limit = np.where(np.abs(own) > capacity, np.minimum(limit, 0.0), limit)
    pose_index, joint_index = np.unravel_index(int(np.argmin(limit)), limit.shape)
    return max(0.0, float(limit[pose_index, joint_index])), int(pose_index), int(joint_index)


def _finish(failures: list[str]) -> int:
    print()
    for failure in failures:
        print(failure)
    if failures:
        print(f"[xplus] {len(failures)} check(s) failed")
        return 1
    print("[xplus] all checks passed")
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
