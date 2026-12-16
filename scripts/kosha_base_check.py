"""Does Kosha's base do what SPEC §5 and §9 say? Every check asserts from measured PhysX state; exit 1 on any FAIL.

    isaacpy scripts/kosha_base_check.py --headless             # ~1 min
    DISPLAY=:1 isaacpy scripts/kosha_base_check.py             # watch it

1. mass, and the floor's push on each drive wheel at rest (the springs' preload, §5.3);
2. flat: the speed cap reached at rated torque (§5.2);
3. ramps: 6 deg at rated torque, 10 deg at rated torque (§5.4);
4. door thresholds: 10 and 20 mm at peak torque (§5.4);
5. tipping: the CoM's margin inside the support polygon, arms stowed, at ready, and reaching 0.60 m forward or
   to one side holding 1.5 kg (§5.4, §9); braking from the 1.2 m/s cap at 2 m/s^2 (§6.4's controlled stop);
6. wheel odometry from quantized encoder counts against ground truth, round a 4 m square at teleop speed, with the
   track calibrated by one spin in place first, as the real robot's is (§7.8, §11.3).
"""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--headless", action="store_true")
parser.add_argument("--only", nargs="*", help="run only these checks: mass flat ramp step tip brake odom")
ARGS = parser.parse_args()

from kosha import app  # noqa: E402

simulation_app = app.start(ARGS.headless)

import numpy as np  # noqa: E402

from kosha import drive  # noqa: E402
from kosha.robot import (  # noqa: E402
    CASTER_X_M,
    CASTER_Y_M,
    SIDES,
    WHEEL_PEAK_NM,
    WHEEL_RADIUS_M,
    WHEEL_RATED_NM,
    WHEEL_Y_M,
    mass_summary,
)
from kosha.scene import RAMP_FOOT_X, RAMP_LANES_Y, STEP_EDGE_X, STEP_LANE_Y, STEP_PRIM, ramp_top_m, step_centre  # noqa: E402
from kosha.sim import EXPECTED_WHEEL_LOAD_N, GRAVITY  # noqa: E402

PHYSICS_DT = 1.0 / 240.0
CHECK_SPEED_M_S = drive.SPEED_CAP_M_S
CLIMB_SPEED_M_S = 0.4
STEP_SPEED_M_S = 0.3
PAYLOAD_KG = 1.5  # PiPER-X's rated payload, in each hand (§3)
BRAKE_DECEL_M_S2 = 2.0  # the controlled stop's ramp (§6.4)
SQUARE_M = 4.0
REQUIRED = {
    "wheel_load_tol": 0.10,  # of EXPECTED_WHEEL_LOAD_N
    "speed_tol": 0.03,  # of the cap
    "tip_margin_m": 0.05,  # CoM inside the support polygon by at least this
    "brake_pitch_deg": 1.5,
    "odom_drift": 0.02,  # end position error per metre travelled
    "odom_yaw_deg": 3.0,
}


def seconds(s: float) -> int:
    return int(round(s / PHYSICS_DT))


def main() -> int:
    from isaacsim.core.experimental.prims import RigidPrim

    world, stage, sim = app.build(
        simulation_app, physics_dt=PHYSICS_DT, rendering_dt=PHYSICS_DT * 4, terrain=True, render=not ARGS.headless
    )
    step_box = RigidPrim(STEP_PRIM, reset_xform_op_properties=False)
    failures = []
    wanted = set(ARGS.only or ["mass", "flat", "ramp", "step", "tip", "brake", "odom"])

    def check(ok: bool, msg: str) -> None:
        print(("PASS: " if ok else "FAIL: ") + msg, flush=True)
        if not ok:
            failures.append(msg)

    def drive_for(
        v_target: float,
        duration: float,
        torque: float,
        accel: float = drive.ACCEL_M_S2,
        w_target: float = 0.0,
        until=None,
    ) -> float:
        """Ramp the body command towards (v, w) at the accel limits for ``duration`` s; returns the command."""
        cmd = drive.DiffDrive(max_speed=drive.SPEED_CAP_M_S, max_turn=2.0, accel=accel, angular_accel=2.0)
        cmd.v = sim.forward_speed()
        for _ in range(seconds(duration)):
            v, w = cmd.step(v_target, w_target, PHYSICS_DT)
            sim.drive_body(v, w, torque)
            sim.step()
            if until is not None and until():
                break
        return cmd.v

    def settle(t: float = 1.5, pose: str = "stow", x: float = 0.0, y: float = 0.0, yaw: float = 0.0) -> None:
        sim.place(x, y, yaw, pose=pose)
        sim.drive_body(0.0, 0.0)
        sim.step(seconds(t))

    # 1. mass and wheel load at rest --------------------------------------------------------------------------
    if "mass" in wanted:
        settle(2.0)
        urdf_kg = mass_summary().total_kg
        check(
            abs(sim.total_mass() - urdf_kg) < 0.01, f"mass in PhysX {sim.total_mass():.2f} kg (URDF {urdf_kg:.2f} kg)"
        )
        loads, springs = sim.wheel_loads(), sim.spring_forces()
        weight = sim.total_mass() * GRAVITY
        for s in SIDES:
            ok = abs(loads[s] - EXPECTED_WHEEL_LOAD_N) <= REQUIRED["wheel_load_tol"] * EXPECTED_WHEEL_LOAD_N
            check(
                ok,
                f"{s} wheel carries {loads[s]:.0f} N at rest (spring {springs[s]:.0f} N; expected "
                f"{EXPECTED_WHEEL_LOAD_N:.0f} N); casters share the rest",
            )
        casters = weight - sum(loads.values())
        check(
            casters > 0.0,
            f"casters carry {casters:.0f} N of {weight:.0f} N "
            f"({100 * sum(loads.values()) / weight:.0f}% on the drive wheels)",
        )
        com = sim.centre_of_mass()
        print(f"       CoM at rest, stowed: x {com[0]:+.3f} y {com[1]:+.3f} z {com[2]:.3f} m (base_link)")

    # 2. flat speed at rated torque ---------------------------------------------------------------------------
    if "flat" in wanted:
        settle(1.0, y=1.5)
        drive_for(CHECK_SPEED_M_S, CHECK_SPEED_M_S / drive.ACCEL_M_S2 + 2.0, WHEEL_RATED_NM)
        speed = sim.forward_speed()
        check(
            abs(speed - CHECK_SPEED_M_S) <= REQUIRED["speed_tol"] * CHECK_SPEED_M_S,
            f"flat, rated torque: {speed:.3f} m/s against the {CHECK_SPEED_M_S} m/s cap",
        )
        rpm = abs(sim.qd()[sim.wheel_idx["left"]]) * 60.0 / (2 * math.pi)
        print(f"       wheel at {rpm:.0f} rpm ({WHEEL_RADIUS_M * 2 * math.pi * 160 / 60:.2f} m/s at the rated 160)")
        drive_for(0.0, 4.0, WHEEL_PEAK_NM)

    # 3. ramps --------------------------------------------------------------------------------------------------
    if "ramp" in wanted:
        for deg, lane_y in RAMP_LANES_Y.items():
            settle(1.0, x=RAMP_FOOT_X - 1.2, y=lane_y)
            top = ramp_top_m(deg)
            nose_up = [0.0]

            def climbed(top=top, nose_up=nose_up) -> bool:
                nose_up[0] = max(nose_up[0], -sim.pitch_roll_deg()[0])
                return sim.base_pose()[0][2] > top - 0.005

            drive_for(CLIMB_SPEED_M_S, 25.0, WHEEL_RATED_NM, until=climbed)
            z = sim.base_pose()[0][2]
            loads = sim.wheel_loads()
            check(
                z > top - 0.01,
                f"{deg:g} deg ramp at rated torque: base rose {z:.3f} m of {top:.3f} m; nose up at most "
                f"{nose_up[0]:.1f} deg, {nose_up[0] - deg:+.1f} over the ramp (beyond 0: front casters off it); "
                f"wheels {loads['left']:.0f}/{loads['right']:.0f} N at the top",
            )
            drive_for(0.0, 3.0, WHEEL_PEAK_NM)

    # 4. thresholds ---------------------------------------------------------------------------------------------
    if "step" in wanted:
        for height in (0.010, 0.020):
            step_box.set_world_poses(np.array([step_centre(height)], dtype=np.float32))
            settle(1.0, x=STEP_EDGE_X - 1.0, y=STEP_LANE_Y)
            drive_for(STEP_SPEED_M_S, 12.0, WHEEL_PEAK_NM, until=lambda: sim.base_pose()[0][0] > STEP_EDGE_X + 0.6)
            p, _ = sim.base_pose()
            check(
                p[0] > STEP_EDGE_X + 0.6 and p[2] > height - 0.003,
                f"{1000 * height:.0f} mm threshold at peak torque: base at x {p[0] - STEP_EDGE_X:+.2f} m past the "
                f"edge, z {1000 * p[2]:.1f} mm",
            )
            drive_for(0.0, 3.0, WHEEL_PEAK_NM)
        step_box.set_world_poses(np.array([step_centre(-0.5)], dtype=np.float32))

    # 5. tipping ------------------------------------------------------------------------------------------------
    if "tip" in wanted:
        support = np.array(
            [
                [CASTER_X_M, CASTER_Y_M],
                [0.0, WHEEL_Y_M],
                [-CASTER_X_M, CASTER_Y_M],
                [-CASTER_X_M, -CASTER_Y_M],
                [0.0, -WHEEL_Y_M],
                [CASTER_X_M, -CASTER_Y_M],
            ]
        )
        # Grasp 0.60 m straight out from the arm base at its own height, approach level: kosha/ik.py's answer.
        reach = np.radians([0.0, 145.7, -70.0, -70.7, 0.0, 0.0])
        reach_left = reach + np.radians([90.0, 0, 0, 0, 0, 0])
        cases = [
            ("stowed", "stow", {}, 0.0),
            ("ready", "ready", {}, 0.0),
            ("ready + 1.5 kg each", "ready", {}, PAYLOAD_KG),
            ("both reaching 0.60 m forward + 1.5 kg each", "ready", {"left": reach, "right": reach}, PAYLOAD_KG),
            ("left arm 0.60 m out to the left + 1.5 kg, right stowed", "stow", {"left": reach_left}, PAYLOAD_KG),
        ]
        gripper_kg = {s: float(sim.link_masses()[sim.link_names.index(f"{s}_gripper_base")]) for s in SIDES}
        for label, pose, override, payload in cases:
            settle(0.5, pose=pose, y=-1.5)
            for s in SIDES:
                sim.set_link_mass(
                    f"{s}_gripper_base", gripper_kg[s] + (payload if pose == "ready" or s in override else 0)
                )
                if s in override:
                    sim.arm_targets(s, override[s])
            sim.apply_targets()
            sim.step(seconds(3.0))
            com = sim.centre_of_mass()
            base, rotation = sim.base_pose()
            local = rotation.T @ (com - base)
            margin = _polygon_margin(local[:2], support)
            reach = max(np.linalg.norm(sim.link_position(f"{s}_gripper_base")[:2] - base[:2]) for s in SIDES)
            check(
                margin >= REQUIRED["tip_margin_m"],
                f"{label}: CoM ({local[0]:+.3f}, {local[1]:+.3f}, {local[2]:.3f}) m, {100 * margin:.1f} cm inside "
                f"the support polygon (hands out to {reach:.2f} m)",
            )
            for s in SIDES:
                sim.set_link_mass(f"{s}_gripper_base", gripper_kg[s])

    if "brake" in wanted:
        settle(1.0, y=1.5, x=-6.0)
        drive_for(CHECK_SPEED_M_S, CHECK_SPEED_M_S / drive.ACCEL_M_S2 + 1.5, WHEEL_PEAK_NM)
        start = sim.base_pose()[0]
        v0 = sim.forward_speed()
        worst_pitch = 0.0
        cmd = drive.DiffDrive(max_speed=drive.SPEED_CAP_M_S, accel=BRAKE_DECEL_M_S2)
        cmd.v = v0
        for _ in range(seconds(v0 / BRAKE_DECEL_M_S2 + 2.0)):
            v, w = cmd.step(0.0, 0.0, PHYSICS_DT)
            sim.drive_body(v, w, WHEEL_PEAK_NM)
            sim.step()
            worst_pitch = max(worst_pitch, abs(sim.pitch_roll_deg()[0]))
        travel = float(np.linalg.norm(sim.base_pose()[0][:2] - start[:2]))
        ideal = v0 * v0 / (2 * BRAKE_DECEL_M_S2)
        check(
            worst_pitch <= REQUIRED["brake_pitch_deg"] and travel < ideal + 0.10,
            f"braking from {v0:.2f} m/s at {BRAKE_DECEL_M_S2} m/s^2: stopped in {travel:.2f} m (ideal {ideal:.2f}), "
            f"worst pitch {worst_pitch:.2f} deg",
        )

    # 6. odometry: calibrate the track with one spin, then round a square -----------------------------------------
    if "odom" in wanted:
        settle(1.0, x=-3.0, y=-1.5)
        a0 = np.array(sim.wheel_angles())
        cmd = drive.DiffDrive()
        turned, last = 0.0, sim.base_yaw()
        spin_s = 2.0 * math.pi / drive.TELEOP_TURN_RAD_S
        for k in range(seconds(spin_s + 2.0)):
            sim.drive_body(*cmd.step(0.0, drive.TELEOP_TURN_RAD_S if k * PHYSICS_DT < spin_s else 0.0, PHYSICS_DT))
            sim.step()
            yaw = sim.base_yaw()
            turned += math.remainder(yaw - last, 2.0 * math.pi)
            last = yaw
        da = np.array(sim.wheel_angles()) - a0
        track = WHEEL_RADIUS_M * (da[1] - da[0]) / turned
        check(
            abs(track - drive.SIM_EFFECTIVE_TRACK_M) <= 0.01 * drive.SIM_EFFECTIVE_TRACK_M,
            f"spinning in place at {drive.TELEOP_TURN_RAD_S} rad/s the base turns {math.degrees(turned):.1f} deg as if "
            f"its track were {track:.4f} m ({100 * (track / drive.TRACK_M - 1):+.1f}% over {drive.TRACK_M} m); "
            f"drive.SIM_EFFECTIVE_TRACK_M is {drive.SIM_EFFECTIVE_TRACK_M}",
        )

        settle(1.0, x=-3.0, y=-1.5)
        odometries = {"geometric": drive.WheelOdometry(), "calibrated": drive.WheelOdometry(track_m=track)}
        p0, r0 = sim.base_pose()
        yaw0 = math.atan2(r0[1, 0], r0[0, 0])
        for odom in odometries.values():
            odom.reset(*sim.encoder_counts(), x=float(p0[0]), y=float(p0[1]), yaw=yaw0)
        corners = [p0[:2] + SQUARE_M * np.array(c) for c in ([1, 0], [1, 1], [0, 1], [0, 0])]
        cmd = drive.DiffDrive()
        travelled, last = 0.0, p0[:2].copy()
        control_every = 4  # 60 Hz control, as teleop

        def step_and_count() -> None:
            sim.step()
            ticks = sim.encoder_counts()
            for odom in odometries.values():
                odom.update(*ticks, PHYSICS_DT)

        for corner in corners:
            for k in range(seconds(40.0)):
                p, r = sim.base_pose()
                yaw = math.atan2(r[1, 0], r[0, 0])
                to_go = corner - p[:2]
                if np.linalg.norm(to_go) < 0.05:
                    break
                if k % control_every == 0:
                    heading = math.atan2(to_go[1], to_go[0])
                    err = math.atan2(math.sin(heading - yaw), math.cos(heading - yaw))
                    v_t = 0.0 if abs(err) > 0.3 else min(drive.TELEOP_SPEED_M_S, 1.2 * float(np.linalg.norm(to_go)))
                    v, w = cmd.step(v_t, 2.5 * err, PHYSICS_DT * control_every)
                    sim.drive_body(v, w, WHEEL_PEAK_NM)
                step_and_count()
                travelled += float(np.linalg.norm(p[:2] - last))
                last = p[:2].copy()
        for _ in range(seconds(2.0)):
            v, w = cmd.step(0.0, 0.0, PHYSICS_DT)
            sim.drive_body(v, w, WHEEL_PEAK_NM)
            step_and_count()
        p, r = sim.base_pose()
        yaw = math.atan2(r[1, 0], r[0, 0])
        for name, odom in odometries.items():
            err = float(np.hypot(odom.state.x - p[0], odom.state.y - p[1]))
            yaw_err = math.degrees(abs(math.atan2(math.sin(odom.state.yaw - yaw), math.cos(odom.state.yaw - yaw))))
            msg = (
                f"wheel odometry, {name} track {odom.track:.4f} m, round a {SQUARE_M:g} m square ({travelled:.1f} m "
                f"at <= {drive.TELEOP_SPEED_M_S} m/s): ends {100 * err:.1f} cm ({100 * err / travelled:.2f}%/m) and "
                f"{yaw_err:.2f} deg off ground truth"
            )
            if name == "calibrated":
                check(err / travelled <= REQUIRED["odom_drift"] and yaw_err <= REQUIRED["odom_yaw_deg"], msg)
            else:
                print(f"       {msg}")

    print(f"[kosha] base check: {'FAIL' if failures else 'PASS'} ({len(failures)} failed)")
    return 1 if failures else 0


def _polygon_margin(point: np.ndarray, polygon: np.ndarray) -> float:
    """Signed distance of ``point`` inside the convex polygon (counter-clockwise vertices); negative is outside."""
    margins = []
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        edge = b - a
        normal = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)  # inward for a CCW polygon
        margins.append(float(normal @ (point - a)))
    return min(margins)


if __name__ == "__main__":
    app.run(main)
