"""Does the SO-101 Plus base carry what section 10.2 says? Wheel load, flat drive, an 8 deg ramp and door thresholds,
at section 10.3's ~16.7 kg. Every check asserts from measured PhysX state."""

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
    parser.add_argument("--ramp-deg", type=float, default=8.0, help="section 10.2's steepest 'fine' ramp")
    parser.add_argument("--hand-kg", type=float, default=None, help="payload in each hand; default section 10.3's")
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

from xplus.robot import (  # noqa: E402
    ASSUMED_CASTER_PRELOAD_N,
    ASSUMED_CASTER_X_M,
    LOADED_HAND_KG,
    SIDES,
    TRAY_LOAD_KG,
    WHEEL_LOAD_RATING_KG,
    WHEEL_MASS_KG,
    WHEEL_PEAK_NM,
    WHEEL_RADIUS_M,
    WHEEL_RATED_NM,
    WHEEL_RATED_RPM,
    build_robot,
    write_robot_usd,
)
from xplus.scene import (  # noqa: E402
    RAMP_FOOT_X,
    RAMP_LANE_Y,
    STEP_EDGE_X,
    STEP_LANE_Y,
    STEP_PRIM,
    as_numpy,
    build_stage,
    step_centre,
)
from xplus.sim import RobotSim  # noqa: E402

PHYSICS_DT = 1.0 / 240.0
GRAVITY = 9.81
# Section 10.2's own figures, for comparison.
SPEC_RAMP_LIMIT_KG = {5.0: 36.0, 8.0: 24.5}
SPEC_STEP_LIMIT_KG = {5.0: 18.6, 10.0: 13.6, 15.0: 11.4}
SPEC_CRR = 0.02  # rolling resistance the spec assumes; PhysX has none
RATED_SPEED = WHEEL_RATED_RPM * 2.0 * math.pi / 60.0 * WHEEL_RADIUS_M  # 0.61 m/s
ACCELERATION = 0.5  # m/s^2, section 10.2's acceleration case; every drive ramps its command at this
CLIMB_SPEED = 0.25  # m/s, commanded on the ramp and at a step
STEP_SPEED = 0.15
CLIMB_ALONG_M = 1.0
TRIAL_S = 8.0
# Section 10.3's "Avoid thresholds above ~5 mm": a full robot must climb at least that.
REQUIRED_STEP_MM = 5.0


def main() -> int:
    config = CONFIGS[ARGS.config]
    robot = build_robot(ARGS.geometry, config)
    usd_path, _ = write_robot_usd(robot)
    print(f"[xplus] base check: {ARGS.geometry} geometry, config {config.name}; robot {usd_path}")

    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.experimental.prims import RigidPrim
    from isaacsim.core.simulation_manager import SimulationManager

    if not SimulationManager.switch_physics_engine("physx", verbose=True):
        raise RuntimeError("Could not switch Isaac Sim to PhysX")
    context = omni.usd.get_context()
    if not context.new_stage():
        raise RuntimeError("Isaac Sim could not create the stage")
    for _ in range(4):
        simulation_app.update()
    stage = context.get_stage()
    build_stage(stage, usd_path, terrain_ramp_deg=ARGS.ramp_deg)
    for _ in range(8):
        simulation_app.update()

    # Every physics view exists before world.reset().
    world = World(physics_dt=PHYSICS_DT, rendering_dt=PHYSICS_DT * 4)
    sim = RobotSim(world, stage, robot, spring=config.spring, render=not ARGS.no_render)
    step_box = RigidPrim(STEP_PRIM, reset_xform_op_properties=False)
    sim.reset()
    failures: list[str] = []
    seconds = lambda s: int(round(s / PHYSICS_DT))  # noqa: E731

    def load_up(tray_kg: float) -> float:
        """Tray and hands loaded; returns the robot's whole mass as PhysX has it."""
        sim.set_link_mass("tray", tray_kg)
        for side in SIDES:
            sim.set_payload(side, ARGS.hand_kg)
        return sim.total_mass()

    if ARGS.hand_kg is None:
        ARGS.hand_kg = LOADED_HAND_KG
    full = load_up(TRAY_LOAD_KG)
    print(f"[xplus] loaded: tray {TRAY_LOAD_KG} kg, {ARGS.hand_kg} kg in each hand, {full:.2f} kg in all")

    # 1. wheel load at rest: the floor's push on each drive wheel, from the force its axle carries
    sim.place(0.0, 0.0)
    sim.step(seconds(2.0))
    forces, _ = sim.articulation.get_link_incoming_joint_force()
    forces = as_numpy(forces)[0]
    wheel_n = {}
    for side in SIDES:
        f = forces[sim.link_names.index(f"{side}_wheel")]
        # The joint frame's z is the axle: the load is what it carries across it, plus the wheel itself.
        wheel_n[side] = float(np.hypot(f[0], f[1])) + WHEEL_MASS_KG * GRAVITY
    weight = full * GRAVITY
    casters = weight - sum(wheel_n.values())
    # The axle sits under the loaded CoM, so the model's casters carry their preload and no more.
    expected = (weight - 2.0 * ASSUMED_CASTER_PRELOAD_N) / 2.0 / GRAVITY
    print(
        "[xplus] at rest: "
        + ", ".join(f"{side} wheel {n / GRAVITY:.2f} kg" for side, n in wheel_n.items())
        + f", casters {casters / GRAVITY:.2f} kg ({casters / weight:.0%}) of {full:.2f} kg; "
        f"with the casters at their preload, {expected:.2f} kg a wheel"
    )
    heaviest = max(wheel_n.values()) / GRAVITY
    if casters < -0.02 * weight:
        failures.append(f"FAIL: wheel load -- the wheels carry {sum(wheel_n.values()):.1f} N of a {weight:.1f} N robot")
    elif heaviest > WHEEL_LOAD_RATING_KG:
        failures.append(
            f"FAIL: wheel load -- {heaviest:.2f} kg on one wheel, over the {WHEEL_LOAD_RATING_KG} kg rating"
        )
    else:
        print(f"PASS: wheel load ({heaviest:.2f} kg on the heavier wheel <= {WHEEL_LOAD_RATING_KG} kg)")

    def drive_off(speed: float, torque: float) -> None:
        """Ramp the wheels' speed command up at section 10.2's 0.5 m/s^2, as a speed controller would."""
        steps = int(round(speed / ACCELERATION / 0.05))
        for i in range(1, steps + 1):
            sim.drive_wheels(speed * i / steps / WHEEL_RADIUS_M, torque)
            sim.step(seconds(0.05))

    # 2. flat floor at rated torque: it reaches the DDSM115's rated speed
    sim.place(0.0, 0.0)
    sim.step(seconds(0.5))
    drive_off(RATED_SPEED, WHEEL_RATED_NM)
    sim.step(seconds(1.0))
    start, _ = sim.chassis_pose()
    sim.step(seconds(1.0))
    end, rotation = sim.chassis_pose()
    speed = float(np.linalg.norm((end - start)[:2]))
    drift = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))
    sim.drive_wheels(0.0, WHEEL_PEAK_NM)
    print(f"[xplus] flat: {speed:.3f} m/s at rated torque (rated speed {RATED_SPEED:.3f}), heading {drift:+.2f} deg")
    if abs(speed - RATED_SPEED) > 0.05 * RATED_SPEED:
        failures.append(f"FAIL: flat drive -- {speed:.3f} m/s, not {RATED_SPEED:.3f}")
    else:
        print("PASS: flat drive (rated speed at rated torque)")

    # 3. the ramp at rated torque: climbs loaded, stalls when heavier than the torque can lift
    theta = math.radians(ARGS.ramp_deg)
    force = 2.0 * WHEEL_RATED_NM / WHEEL_RADIUS_M
    physx_limit = force / (GRAVITY * math.sin(theta))  # no rolling resistance in PhysX
    spec_limit = force / (GRAVITY * (math.sin(theta) + SPEC_CRR * math.cos(theta)))
    empty = full - TRAY_LOAD_KG

    def climbs(total_kg: float) -> tuple[bool, float]:
        load_up(total_kg - empty)
        sim.place(RAMP_FOOT_X - 0.35, RAMP_LANE_Y)
        sim.step(seconds(0.5))
        drive_off(CLIMB_SPEED, WHEEL_RATED_NM)
        target = RAMP_FOOT_X + CLIMB_ALONG_M * math.cos(theta)
        for _ in range(seconds(TRIAL_S) // 60):
            sim.step(60)
            if sim.chassis_pose()[0][0] >= target:
                break
        x = sim.chassis_pose()[0][0]
        sim.drive_wheels(0.0, WHEEL_PEAK_NM)
        return x >= target, (x - RAMP_FOOT_X) / math.cos(theta)

    up_full, along_full = climbs(full)
    heavy = 1.2 * physx_limit
    up_heavy, along_heavy = climbs(heavy)
    print(
        f"[xplus] {ARGS.ramp_deg:.0f} deg ramp, rated torque: {full:.1f} kg got {along_full:.2f} m up; "
        f"{heavy:.1f} kg got {along_heavy:.2f} m. Torque limit {physx_limit:.1f} kg without rolling "
        f"resistance, {spec_limit:.1f} kg with the spec's Crr {SPEC_CRR} (section 10.2: "
        f"{SPEC_RAMP_LIMIT_KG.get(ARGS.ramp_deg, float('nan'))} kg)"
    )
    if not up_full:
        failures.append(f"FAIL: ramp -- {full:.1f} kg stalled {along_full:.2f} m up a {ARGS.ramp_deg} deg ramp")
    elif up_heavy:
        failures.append(f"FAIL: ramp -- {heavy:.1f} kg climbed, above the {physx_limit:.1f} kg the torque allows")
    else:
        print(
            f"PASS: ramp ({full:.1f} kg climbs {ARGS.ramp_deg:.0f} deg; "
            f"{heavy:.1f} kg, 1.2x the torque limit, does not)"
        )
    load_up(TRAY_LOAD_KG)

    # 4. door thresholds at peak torque, from a standstill against the step
    def over(height_mm: float) -> bool:
        centre = np.array([step_centre(height_mm / 1000.0)], dtype=np.float32)
        step_box.set_world_poses(positions=centre)
        sim.place(STEP_EDGE_X - 0.30, STEP_LANE_Y)
        sim.step(seconds(0.5))
        drive_off(STEP_SPEED, WHEEL_PEAK_NM)
        target = STEP_EDGE_X + ASSUMED_CASTER_X_M + 0.05  # the rear caster is up too
        made = False
        for _ in range(seconds(TRIAL_S) // 60):
            sim.step(60)
            if sim.chassis_pose()[0][0] >= target:
                made = True
                break
        sim.drive_wheels(0.0, WHEEL_PEAK_NM)
        return made

    low, high = REQUIRED_STEP_MM, 25.0
    climbed_required = over(low)
    if climbed_required:
        while high - low > 0.5:
            middle = (low + high) / 2.0
            low, high = (middle, high) if over(middle) else (low, middle)
    # The spec's limit: wheel torque W * sqrt(2rh - h^2) with all the weight on the two wheels.
    per_wheel = full * GRAVITY / 2.0
    r = WHEEL_RADIUS_M
    lever = WHEEL_PEAK_NM / per_wheel
    spec_mm = (r - math.sqrt(r * r - lever * lever)) * 1000.0
    measured_lever = WHEEL_PEAK_NM / max(wheel_n.values())
    measured_mm = (r - math.sqrt(r * r - measured_lever * measured_lever)) * 1000.0
    print(
        f"[xplus] thresholds at {full:.1f} kg, peak torque: climbs {low:.1f} mm, not {high:.1f} mm. "
        f"All weight on the wheels predicts {spec_mm:.1f} mm (section 10.2's table: 5 mm up to "
        f"{SPEC_STEP_LIMIT_KG[5.0]} kg, 10 mm up to {SPEC_STEP_LIMIT_KG[10.0]} kg); the measured wheel load predicts "
        f"{measured_mm:.1f} mm"
    )
    if not climbed_required:
        failures.append(f"FAIL: threshold -- {full:.1f} kg could not climb {REQUIRED_STEP_MM} mm at peak torque")
    else:
        print(f"PASS: threshold ({full:.1f} kg climbs {REQUIRED_STEP_MM:.0f} mm; its highest is {low:.1f} mm)")
    return _finish(failures)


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
