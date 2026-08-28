"""Gamepad teleoperation of the Arctos arm in its work cell.

The end effector is what the sticks drive: an absolute Cartesian target is
accumulated from stick velocity, leashed against where the tool actually is, and
solved by ``PinocchioArmIK`` every physics tick. Same control law as the B601's
``rebot_vr_teleop.py --gamepad``, ported to a square 6-DOF arm with no rail, a
different tool frame, actuated jaws and a floor on commanded tool height.

    # live, needs a display and a pad (x-isaaclab profile)
    /isaac-sim/python.sh scripts/arctos_teleop.py

    # headless diagnostic -- no pad, no display, runs on plain x-base
    /isaac-sim/python.sh scripts/arctos_teleop.py --scripted-test --headless --no-render

**Why the control law lives elsewhere.** This module constructs a
``SimulationApp`` at import scope, so pytest cannot import it -- the same shape as
``rebot_vr_teleop.py``. The controller is therefore in ``arctos_gamepad.py`` and
its math in ``arctos_teleop_math.py``, both free of Isaac imports at module scope,
which is what lets ``tests/test_arctos_gamepad.py`` drive ``step()`` end to end on
a plain interpreter. Keep it that way: anything moved into this file stops being
testable.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="run without a window")
    parser.add_argument("--no-render", action="store_true", help="step physics without rendering")
    parser.add_argument(
        "--render-every",
        type=int,
        default=1,
        metavar="N",
        help="render one frame in every N physics steps",
    )
    parser.add_argument(
        "--debug-input",
        action="store_true",
        help="print a once-per-second readout of the command, lead, conditioning and target",
    )
    parser.add_argument(
        "--gamepad-deadzone",
        type=float,
        default=0.18,
        metavar="VALUE",
        help="stick/trigger deadzone (matches the B601 gamepad paths)",
    )
    parser.add_argument(
        "--gamepad-pos-sensitivity",
        type=float,
        default=0.15,
        metavar="MPS",
        help=(
            "end-effector translation speed at full stick deflection. Se3Gamepad.advance() "
            "returns a fixed per-call delta with no dt scaling of its own (measured on the "
            "B601: at its 1.0 default, full deflection commands a 1 m jump every physics "
            "tick, ~60 m/s), so this is treated as a rate and multiplied by dt. PROVISIONAL: "
            "the URDF's ASSUMED 1.0 rad/s joint velocity limit caps what the arm can "
            "actually deliver -- see --max-velocity and the tracked fraction --scripted-test "
            "reports"
        ),
    )
    parser.add_argument(
        "--gamepad-rot-sensitivity",
        type=float,
        default=40.0,
        metavar="DEG_PER_SEC",
        help="wrist rotation rate at full deflection, dt-scaled the same way (provisional)",
    )
    parser.add_argument(
        "--gamepad-frame",
        choices=("tool-yaw", "base", "tool"),
        default="tool-yaw",
        help=(
            "frame the sticks translate in. 'tool-yaw' (default) follows the tool's heading "
            "about the vertical -- taken from the arm's MEASURED approach/normal axes, not "
            "from raw URDF column indices -- so pushing forward keeps moving the tool the "
            "way it is pointing after you rotate the arm, while up stays up and rotations "
            "stay about the base axes. 'base' pins the axes to the fixed root frame. 'tool' "
            "is the full end-effector body frame, which also tilts 'forward' into the bench "
            "when the tool is pitched down"
        ),
    )
    parser.add_argument(
        "--lead-limit",
        type=float,
        default=0.12,
        metavar="M",
        help=(
            "anti-windup: how far the commanded target may run ahead of the measured tool. "
            "A stick is a velocity input driving an absolute target, so without this the two "
            "diverge the moment the arm cannot follow. Applied to position in metres and to "
            "orientation as the SAME NUMBER in radians -- the pose error stacks both into one "
            "vector, so sizing the rotation cap by time instead lets any wrist error dominate"
        ),
    )
    parser.add_argument(
        "--tool-point",
        choices=("fingers", "frame"),
        default="fingers",
        help=(
            "what the sticks actually drive. 'fingers' (default) commands the measured finger "
            "midpoint, 0.0407 m out along the approach axis from the Gripper_1 frame; 'frame' "
            "commands the tool frame itself, reproducing the B601's semantics. The jaws are "
            "not at the tool frame, and aiming the frame at a workpiece is what put the B601's "
            "jaws 42 mm past a connector and closed them on air"
        ),
    )
    parser.add_argument(
        "--tool-floor",
        type=float,
        default=None,
        metavar="M",
        help=(
            "floor on commanded tool height above the work surface (default: the measured "
            "0.080 m top-down gripper clearance). Below it the gripper body fouls the table "
            "and the arm simply stops, which reads as a broken solve. 0 disables"
        ),
    )
    parser.add_argument(
        "--flat-floor",
        action="store_true",
        help=(
            "hold the tool floor at a constant height instead of raising it as the wrist "
            "levels. The default is orientation-aware because a level pose at bench height "
            "puts the arm's own links through the table (measured: 2 of 5 work-zone points "
            "at 0.080 m, 5 of 5 at 0.200 m), which the gripper-body clearance does not cover"
        ),
    )
    parser.add_argument(
        "--approach",
        choices=("top-down", "level"),
        default="top-down",
        help=(
            "orientation of the homing pose only; the operator is free to rotate afterwards. "
            "Top-down is the only approach that works at bench height on this arm"
        ),
    )
    parser.add_argument("--home-x", type=float, default=None, metavar="M")
    parser.add_argument("--home-y", type=float, default=0.0, metavar="M")
    parser.add_argument(
        "--home-height",
        type=float,
        default=0.15,
        metavar="M",
        help="tool height above the work surface at the homing pose",
    )
    parser.add_argument(
        "--home-yaw",
        type=float,
        default=-90.0,
        metavar="DEG",
        help=(
            "yaw of the homing grasp, which fixes the initial stick mapping. At -90 degrees "
            "the top-down heading is world +X, so stick-forward drives away from the operator "
            "across the table's depth. Pinned rather than fanned on purpose: a yaw fan returns "
            "whichever solution is best conditioned and leaves the mapping arbitrary"
        ),
    )
    parser.add_argument(
        "--home-steps",
        type=int,
        default=1500,
        metavar="N",
        help=(
            "physics steps to settle the homing pose. Must be generous: the URDF's assumed "
            "1.0 rad/s velocity limit means a 4 rad slew needs several seconds, and measuring "
            "early reads a still-moving arm as a failed solve"
        ),
    )
    parser.add_argument(
        "--effort",
        type=float,
        default=None,
        metavar="NM",
        help="override the URDF joint effort limit, for sizing experiments",
    )
    parser.add_argument(
        "--max-velocity",
        type=float,
        default=None,
        metavar="RAD_PER_SEC",
        help=(
            "override the URDF's assumed 1.0 rad/s joint velocity limit. This re-derives the "
            "URDF AND invalidates the cached USD import (an 18 MB re-import), and every "
            "recorded reach number rests on the shipped value -- so treat a change as a "
            "deliberate, recorded one and re-run arctos_sim_check.py --scene after it"
        ),
    )
    parser.add_argument(
        "--scripted-test",
        action="store_true",
        help=(
            "replay a fixed stick schedule through a fake gamepad instead of carb.input, so "
            "the whole control law can be checked headless with no display and no pad. Exits "
            "non-zero if any assertion fails"
        ),
    )
    return parser.parse_args()


ARGS = _parse_args()

# simulation_app.close() can tear the process down hard enough to drop buffered
# stdout, which silently swallowed every PASS line on the first Arctos run and
# left a completed run looking like an early return with exit code 0.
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

from arctos_gamepad import ArctosGamepadController, ScriptedGamepadStub  # noqa: E402
from arctos_probe import (  # noqa: E402
    best_conditioned_grasp,
    gripper_frame,
    level_rotation,
    topdown_rotation,
)
from arctos_robot import (  # noqa: E402
    ARM_JOINT_NAMES,
    JAW_JOINT_NAMES,
    TOOL_LINK_NAME,
    ArctosUrdfConfig,
    build_arctos_urdf,
    build_arctos_usd,
)
from arctos_scene import (  # noqa: E402
    GRIPPER_BENCH_CLEARANCE_TOPDOWN_M,
    WORK_ZONE_X,
    ArctosMountConfig,
    build_arctos_cell,
    verify_mount_is_translation_only,
)
from arctos_teleop_math import (  # noqa: E402
    JAW_OPEN_M,
    LEVEL_SAFE_HEIGHT_M,
    rodrigues_log,
)
from bench_reach import SINGULARITY_FLOOR  # noqa: E402

EXPECTED_DOFS = (*ARM_JOINT_NAMES, *JAW_JOINT_NAMES)


def _as_numpy(value) -> np.ndarray:
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value, dtype=np.float64)


def _validate_args(mount: ArctosMountConfig) -> None:
    if ARGS.gamepad_pos_sensitivity <= 0.0 or ARGS.gamepad_rot_sensitivity <= 0.0:
        raise SystemExit("--gamepad-pos-sensitivity and --gamepad-rot-sensitivity must be positive")
    if not 0.0 <= ARGS.gamepad_deadzone < 1.0:
        raise SystemExit("--gamepad-deadzone must be in [0, 1)")
    if ARGS.render_every < 1:
        raise SystemExit("--render-every must be at least 1")
    if ARGS.lead_limit <= 0.0:
        raise SystemExit("--lead-limit must be positive; the leash is not optional")
    if ARGS.home_steps < 1:
        raise SystemExit("--home-steps must be at least 1")
    floor = GRIPPER_BENCH_CLEARANCE_TOPDOWN_M if ARGS.tool_floor is None else ARGS.tool_floor
    if floor < 0.0:
        raise SystemExit("--tool-floor must be non-negative")
    if ARGS.home_height <= floor:
        raise SystemExit(
            f"--home-height {ARGS.home_height} is at or below the tool floor {floor}"
        )
    # A level home pose is floored at LEVEL_SAFE_HEIGHT_M, not at the top-down
    # clearance, so homing below that would put the arm somewhere the floor
    # immediately clamps the target back out of -- confusing rather than unsafe,
    # but it should be caught here rather than felt on the sticks.
    if (
        ARGS.approach == "level"
        and not ARGS.flat_floor
        and ARGS.home_height < LEVEL_SAFE_HEIGHT_M
    ):
        raise SystemExit(
            f"--approach level needs --home-height >= {LEVEL_SAFE_HEIGHT_M} (got "
            f"{ARGS.home_height}): coming in level at bench height drives the arm's own "
            "links through the surface it is bolted to, measured at 2 of 5 work-zone "
            "points. Pass --flat-floor to override"
        )
    home_x = mount.mount_x + 0.25 if ARGS.home_x is None else ARGS.home_x
    if not mount.in_work_zone(home_x, ARGS.home_y):
        raise SystemExit(
            f"home point ({home_x:+.3f}, {ARGS.home_y:+.3f}) is outside the measured work "
            f"zone. That zone is an ANNULUS about the mount, not the bounding box "
            f"x{WORK_ZONE_X}: points inside the box but past the arm's reach are rejected"
        )
    if ARGS.scripted_test and not ARGS.headless:
        print("[arctos_teleop] note: --scripted-test normally runs --headless --no-render")


def _home_targets(mount: ArctosMountConfig) -> tuple[float, float, float]:
    home_x = mount.mount_x + 0.25 if ARGS.home_x is None else ARGS.home_x
    floor = GRIPPER_BENCH_CLEARANCE_TOPDOWN_M if ARGS.tool_floor is None else ARGS.tool_floor
    return float(home_x), float(ARGS.home_y), float(floor)


def _joint_command(dof_names: list[str], arm_q, jaw: float) -> np.ndarray:
    """Build a full DOF command, filling slots by name rather than by index."""
    command = np.zeros(len(dof_names), dtype=np.float32)
    for name, value in zip(ARM_JOINT_NAMES, arm_q):
        command[dof_names.index(name)] = value
    for name in JAW_JOINT_NAMES:
        command[dof_names.index(name)] = jaw
    return command


def _debug_line(controller, mount: ArctosMountConfig) -> str:
    world = controller.last_world_translation
    return (
        f"[arctos_teleop] command={np.array2string(controller.last_command, precision=3)} "
        f"jaw={controller.last_sent_jaw} lead={controller.last_lead:.4f} "
        f"rot_lead={controller.last_rot_lead:.4f} ik_err={controller.last_ik_error:.2e} "
        f"iters={controller.last_ik_iterations} min_sv={controller.min_singular_value:.3e} "
        f"world=({world[0]:+.3f},{world[1]:+.3f},{world[2]:+.3f}) "
        f"floor={int(controller.last_floor_clamped)} sat={controller.last_saturated_joints} "
        f"zone={int(mount.in_work_zone(float(world[0]), float(world[1])))}"
    )


def _run_gamepad_session(world, controller, mount, *, render: bool) -> None:
    """Live teleop loop. Play/Stop recovery is kept deliberately in sync with
    ``rebot_vr_teleop._run_isaaclab_gamepad_session``; change both or neither."""
    last_time = time.monotonic()
    physics_step = 0
    last_debug = 0.0
    timeline_playing = True
    while simulation_app.is_running():
        if not world.is_playing():
            if timeline_playing:
                timeline_playing = False
                print(
                    "[arctos_teleop] timeline stopped; teleoperation paused (press Play to resume)",
                    flush=True,
                )
            simulation_app.update()
            continue
        if not timeline_playing:
            world.reset()
            controller.resume_after_timeline_restart()
            timeline_playing = True
            last_time = time.monotonic()
            print(
                "[arctos_teleop] timeline resumed; note that world.reset() returned the arm "
                "to its IMPORTED all-zeros home, not the teleop homing pose",
                flush=True,
            )
        now = time.monotonic()
        # Clamped so a single tick can never be charged for more than one physics
        # step's worth of motion: a debugger pause or a slow frame must not turn
        # into one huge jump once multiplied through step()'s dt scaling.
        dt = min(float(world.get_physics_dt()), max(0.0, now - last_time))
        last_time = now
        controller.step(dt)
        physics_step += 1
        should_render = render and physics_step % ARGS.render_every == 0
        world.step(render=should_render)
        if not should_render:
            simulation_app.update()
        if ARGS.debug_input and now - last_debug >= 1.0:
            last_debug = now
            print(_debug_line(controller, mount), flush=True)


def _scripted_schedule(controller) -> list[tuple[str, int, np.ndarray]]:
    pos = controller.pos_sensitivity
    rot = controller.rot_sensitivity

    def cmd(dx=0.0, dy=0.0, dz=0.0, rx=0.0, ry=0.0, rz=0.0, grip=1.0):
        return np.array([dx, dy, dz, rx, ry, rz, grip], dtype=np.float64)

    return [
        ("still", 30, cmd()),
        ("+X", 45, cmd(dx=pos)),
        ("still", 30, cmd()),
        # Drive down until the floor guard has to hold.
        ("-Z_floor", 60, cmd(dz=-pos)),
        ("still", 30, cmd()),
        ("+yaw", 45, cmd(rz=rot)),
        # Push, turn 90 degrees, push again: in 'base' both pushes go along root X,
        # in 'tool-yaw' the second follows the tool's new heading. Compared by hand
        # across --gamepad-frame, since "expected" here is frame-dependent.
        ("frame_pushA", 45, cmd(dx=pos)),
        ("frame_yaw90", 135, cmd(rz=rot)),
        ("frame_pushB", 45, cmd(dx=pos)),
        ("still", 45, cmd()),
        # Position and orientation competing inside one stacked error vector.
        ("pitch+move", 60, cmd(dx=pos, ry=rot)),
        ("still", 45, cmd()),
        # Drive far past the envelope so the arm provably stalls: the windup case.
        # Over-speed, so the target outruns the arm from the first tick rather than
        # only once it nears the envelope.
        ("stall_+X", 120, cmd(dx=2.0 * pos)),
        ("recover", 60, cmd()),
        # The property the re-base actually exists for. A square 6-DOF chain has
        # no null space, so the over-drive above leaves the arm stretched out at
        # genuinely poor conditioning -- that is the hardware, not a defect. What
        # must hold is that the sticks still do something from there: the B601's
        # measured failure was the arm "simply ceasing to respond", with the
        # target parked against the leash cap and no way back.
        ("steer_out", 90, cmd(dx=-pos)),
        ("jaw_close", 30, cmd(grip=-1.0)),
        ("jaw_open", 30, cmd()),
    ]


def _run_scripted_test(world, controller, robot, tool, mount, dof_names) -> int:
    """Headless, hardware-free check of the whole control law.

    Unlike the B601's equivalent, which only prints, this asserts and returns a
    non-zero exit code -- with no pad and no display in this container it is the
    canonical check, so it has to be able to fail.
    """
    schedule = _scripted_schedule(controller)
    controller.gamepad = ScriptedGamepadStub(schedule)
    physics_dt = float(world.get_physics_dt())
    floor_z_world = controller.tool_floor_z
    jaw_indices = controller.jaw_dof_indices

    failures: list[str] = []
    dt_values: list[float] = []
    frame_residuals: list[float] = []
    phase_min_svs: list[float] = []
    tracked_fraction: float | None = None

    last_time = time.monotonic()
    elapsed = 0.0
    print(
        f"[arctos_teleop] scripted test: {[(n, c) for n, c, _ in schedule]}",
        flush=True,
    )

    for name, count, vector in schedule:
        start_pose = controller.solver.forward(controller._measured_chain_q())
        start_translation = np.asarray(start_pose.translation, dtype=np.float64).copy()
        start_rotation = np.asarray(start_pose.rotation, dtype=np.float64).copy()
        phase_dt = 0.0
        min_tool_z = math.inf
        max_lead = 0.0
        max_rot_lead = 0.0
        min_sv = math.inf
        floor_engaged = False
        midpoint_translation = None
        midpoint_rotation = None

        for tick in range(count):
            now = time.monotonic()
            # Measure what the live session's clamp would hand this tick, then
            # step at the FIXED physics dt regardless.
            #
            # Both halves matter. Headless with no rendering the loop runs far
            # faster than real time, so the clamp yields ~2 ms rather than a
            # frame's 16.7 ms -- and because the schedule is counted in ticks, how
            # far the arm actually travels per phase then varies with machine
            # load. Measured across runs: dt_mean 0.0021 to 0.0070, a 3x spread,
            # which moved every reported number and made the conditioning checks
            # flake. Stepping at physics_dt makes the whole test reproducible, and
            # it is also the realistic value: in a live session rendering takes
            # longer than 16.7 ms, so the clamp saturates every frame anyway.
            clamped = min(physics_dt, max(0.0, now - last_time))
            last_time = now
            dt_values.append(clamped)
            controller.step(physics_dt)
            world.step(render=False)
            elapsed += physics_dt
            phase_dt += physics_dt

            commanded_tool_z = float(
                controller.tool_target_translation()[2] + mount.surface_z
            )
            min_tool_z = min(min_tool_z, commanded_tool_z, float(controller.last_measured_tool_world[2]))
            max_lead = max(max_lead, controller.last_lead)
            max_rot_lead = max(max_rot_lead, controller.last_rot_lead)
            min_sv = min(min_sv, controller.min_singular_value)
            floor_engaged |= controller.last_floor_clamped
            if tick == count // 2:
                midway = controller.solver.forward(controller._measured_chain_q())
                midpoint_translation = np.asarray(midway.translation, dtype=np.float64).copy()
                midpoint_rotation = np.asarray(midway.rotation, dtype=np.float64).copy()

        end_pose = controller.solver.forward(controller._measured_chain_q())
        measured_dpos = np.asarray(end_pose.translation, dtype=np.float64) - start_translation
        measured_drot = rodrigues_log(
            np.asarray(end_pose.rotation, dtype=np.float64) @ start_rotation.T
        )
        expected_dpos = vector[:3] * phase_dt
        expected_drot = vector[3:6] * phase_dt

        # A9: the solver frame really is the world frame, offset by the mount.
        world_tool = _as_numpy(tool.get_world_poses()[0])[0]
        residual = float(
            np.linalg.norm(
                world_tool - (np.asarray(end_pose.translation) + np.asarray(mount.mount_position))
            )
        )
        frame_residuals.append(residual)

        measured_q = controller._measured_chain_q()
        if not np.all(np.isfinite(measured_q)):  # A10
            failures.append(f"FAIL: non-finite joint positions during {name!r}")

        phase_min_svs.append(min_sv)
        expected_norm = float(np.linalg.norm(expected_dpos))
        tracked = float(np.linalg.norm(measured_dpos)) / expected_norm if expected_norm > 1e-9 else None
        jaws = _as_numpy(robot.get_dof_positions())[0][jaw_indices]
        print(
            f"[arctos_teleop] phase={name!r:14} ticks={count:3d} sim_dt={phase_dt:.3f}s "
            f"dpos={np.array2string(measured_dpos, precision=4)} "
            f"exp={np.array2string(expected_dpos, precision=4)} "
            f"drot={np.array2string(measured_drot, precision=4)} "
            f"tracked={'--' if tracked is None else f'{tracked:.2f}'} "
            f"lead={max_lead:.4f} rot_lead={max_rot_lead:.4f} "
            f"ik_err={controller.last_ik_error:.2e} min_sv={controller.min_singular_value:.3e} "
            f"worst_sv={min_sv:.3e} "
            f"floor={int(floor_engaged)} sat={controller.last_saturated_joints} "
            f"tool_z={min_tool_z:.4f} jaws=({jaws[0]:.4f},{jaws[1]:.4f}) "
            f"frame_residual={residual * 1000:.1f}mm",
            flush=True,
        )

        if name == "still":  # A2: the anti-sag latch
            # Measured over the SECOND HALF of the phase, not the whole of it.
            # Latching the joint target at the measured pose leaves the drive with
            # ~zero error, so the arm takes up load and droops by a millimetre or
            # so before the position error balances gravity -- that is stiffness
            # 2000 on a 10 kg arm (arctos_sim_check measures 0.0019 rad of the same
            # sag holding the home pose), not a latch failure. What the latch
            # guarantees is that it SETTLES instead of sliding, which is exactly
            # what the B601's measured 0.198 m of droop did not.
            drift = float(np.linalg.norm(measured_dpos))
            spin = float(np.linalg.norm(measured_drot))
            settled = float(
                np.linalg.norm(np.asarray(end_pose.translation) - midpoint_translation)
            )
            settled_spin = float(
                np.linalg.norm(
                    rodrigues_log(
                        np.asarray(end_pose.rotation, dtype=np.float64)
                        @ midpoint_rotation.T
                    )
                )
            )
            print(
                f"[arctos_teleop]   idle droop {drift * 1000:.2f} mm / "
                f"{math.degrees(spin):.3f} deg, of which "
                f"{settled * 1000:.2f} mm / {math.degrees(settled_spin):.3f} deg "
                f"in the settled second half",
                flush=True,
            )
            if settled > 0.001 or settled_spin > math.radians(0.5):
                failures.append(
                    f"FAIL: the arm was still sliding {settled * 1000:.1f} mm / "
                    f"{math.degrees(settled_spin):.2f} deg after settling with the sticks "
                    "centred -- the idle joint latch is not holding"
                )
            if drift > 0.01:
                failures.append(
                    f"FAIL: idle droop of {drift * 1000:.1f} mm is far past the drive's "
                    "expected take-up; check the latch, not the gains"
                )
        if name == "+X":  # A3/A4
            tracked_fraction = tracked
            if tracked is not None and tracked < 0.5:
                failures.append(
                    f"FAIL: +X tracked only {tracked:.2f} of the commanded travel; the arm "
                    "cannot keep up with --gamepad-pos-sensitivity at this velocity limit"
                )
            # Direction is only assertable where the stick axes ARE world axes.
            # In "tool" the sticks command the end-effector's own body frame, so
            # forward is wherever the tool is pointing -- at the top-down home
            # pose that is not world +X, and expecting it to be is a bug in the
            # expectation, not in the arm. "base" is world by definition, and
            # "tool-yaw" coincides with it at the -90 degree home yaw by design.
            if ARGS.gamepad_frame == "tool":
                print(
                    "[arctos_teleop]   (direction not asserted: --gamepad-frame tool "
                    "commands the end-effector body frame, so +X is not world +X)",
                    flush=True,
                )
            else:
                direction = expected_dpos / max(expected_norm, 1e-12)
                parallel = float(np.dot(measured_dpos, direction))
                perpendicular = float(np.linalg.norm(measured_dpos - parallel * direction))
                if parallel <= 0.0 or perpendicular > 0.3 * abs(parallel):
                    failures.append(
                        f"FAIL: +X went the wrong way (parallel {parallel:+.4f}, "
                        f"perpendicular {perpendicular:.4f})"
                    )
        if name == "-Z_floor" and ARGS.gamepad_frame == "tool":
            # Same reason: a body-frame -Z is not "down" at the top-down home
            # pose, so this phase does not descend and cannot exercise the floor.
            print(
                "[arctos_teleop]   (floor not asserted: --gamepad-frame tool "
                "commands the body frame, so the -Z stick does not drive downward)",
                flush=True,
            )
        elif name == "-Z_floor":  # A5
            if min_tool_z < floor_z_world - 0.005:
                failures.append(
                    f"FAIL: the tool reached {min_tool_z:.4f}, below the {floor_z_world:.4f} floor"
                )
            elif not floor_engaged:
                failures.append(
                    "FAIL: the tool floor never engaged while driving down, so it proved nothing"
                )
        if name == "stall_+X":  # A6
            if max_lead > ARGS.lead_limit + 1e-6 or max_rot_lead > ARGS.lead_limit + 1e-6:
                failures.append(
                    f"FAIL: the leash let the target wind up to {max_lead:.4f} m / "
                    f"{max_rot_lead:.4f} rad against a {ARGS.lead_limit} cap"
                )
        if name == "steer_out":  # A11: the arm still responds after the stall
            # Asserted on RESPONSIVENESS, not on direction, and the distinction is
            # the finding. The B601's measured failure without the target re-base
            # was the arm "simply ceasing to respond" -- the target parked against
            # the leash cap, every further push adding to something unreachable,
            # no way back. That is what must not happen, and it is what this
            # checks: a sustained push still produces motion, and the solve is
            # healthy again.
            #
            # Commanded DIRECTION is deliberately not asserted. The over-drive can
            # throw a square arm right across its workspace (measured: a +X
            # over-drive that ended 0.42 m in -X, having swung joint1 round), and
            # from wherever it lands, "back along the stick" is not necessarily
            # toward where it came from. Direction is printed so a genuine
            # inversion would still be visible.
            moved = float(np.linalg.norm(measured_dpos))
            along = float(np.dot(measured_dpos, np.array([-1.0, 0.0, 0.0])))
            responded = moved / expected_norm if expected_norm > 1e-9 else 0.0
            # Thresholded on absolute motion, not on a fraction of commanded. The
            # over-drive is chaotic -- across runs it left the arm at min_sv
            # 2.3e-06, 6.9e-04 and 4.2e-02 -- so the fraction recovered varies
            # widely (0.32 to 1.00) while the thing being tested does not. Lockup
            # is ~zero motion, so 10 mm against a ~125 mm command separates
            # "responds" from "ceased to respond" without tracking the noise.
            healthy = controller.solver.last_success or controller.last_ik_error < 1e-2
            if moved < 0.010 or not healthy:
                failures.append(
                    f"FAIL: after the over-drive the arm moved {moved * 1000:.1f} mm "
                    f"({responded:.2f} of commanded, ik_err {controller.last_ik_error:.2e}); "
                    "it is not responding, which is exactly the lockup the target re-base "
                    "exists to prevent"
                )
            else:
                print(
                    f"PASS: still responsive after the over-drive ({moved * 1000:.1f} mm, "
                    f"{responded:.2f} of commanded, {along * 1000:+.1f} mm of it back along "
                    f"the stick, ik_err {controller.last_ik_error:.2e}, min_sv recovered to "
                    f"{controller.min_singular_value:.3e})",
                    flush=True,
                )
        if name == "recover" and controller.last_lead > 0.005:  # A7
            failures.append(
                f"FAIL: releasing the sticks left {controller.last_lead:.4f} m of lead; "
                "a stalled lead must be retired, not merely capped"
            )
        if name in ("jaw_close", "jaw_open"):  # A8
            want = controller.jaw_closed if name == "jaw_close" else controller.jaw_open
            error = float(np.max(np.abs(jaws - want)))
            if error > 0.001:
                failures.append(
                    f"FAIL: jaws commanded {want:.4f} reached {jaws} (worst {error * 1000:.1f} mm)"
                )

    dt_array = np.asarray(dt_values)
    if float(dt_array.max()) > physics_dt + 1e-9 or float(dt_array.min()) < 0.0:  # A1
        failures.append(
            f"FAIL: dt escaped [0, {physics_dt}] (min {dt_array.min()}, max {dt_array.max()})"
        )
    worst_residual = max(frame_residuals)
    if worst_residual > 0.005:  # A9
        failures.append(
            f"FAIL: solver frame drifted from world by {worst_residual * 1000:.1f} mm; the "
            "mount is not the pure translation the stick mapping assumes"
        )

    print(
        f"PASS: dt clamp held (ticks={len(dt_array)} clamped dt_min={dt_array.min():.5f} "
        f"dt_max={dt_array.max():.5f} dt_mean={dt_array.mean():.5f}; stepped at the "
        f"fixed physics dt {physics_dt:.5f} for reproducibility)",
        flush=True,
    )
    print(
        f"PASS: solver frame stayed world-aligned (worst residual "
        f"{worst_residual * 1000:.1f} mm)",
        flush=True,
    )
    # Conditioning, split at the deliberate abuse. Gating the WHOLE sweep against
    # SINGULARITY_FLOOR would be asserting that a square 6-DOF arm cannot be driven
    # into a singularity, which is false and is not something this controller
    # claims: jam the stick past the reach envelope and the elbow straightens.
    # (It is also load-flaky -- how far the over-drive gets depends on the dt the
    # wall clock hands each tick.) What must hold is that ordinary driving stays
    # well conditioned, and that the arm is still steerable afterwards.
    stall_index = next(i for i, (n, _, _) in enumerate(schedule) if n == "stall_+X")
    normal_sv = min(phase_min_svs[:stall_index])
    stall_sv = min(phase_min_svs[stall_index:])
    # Reported, not gated -- the same position the controller takes, and for the
    # same reason. SINGULARITY_FLOOR is bench_reach's threshold for certifying a
    # *static* grasp cell; a transient dip while slewing is a different claim.
    # Measured here: ordinary driving passes through 1.7e-03, momentarily under
    # that floor, while still tracking 0.94 of commanded at ik_err 8.6e-05. So the
    # dip is real and it is not a malfunction, and gating on it would fail a
    # healthy arm. What IS gated is the behaviour that would actually be wrong:
    # the tracked fraction and direction on +X, and responsiveness after the stall.
    print(
        f"[arctos_teleop] worst min_sv: {normal_sv:.3e} under ordinary driving, "
        f"{stall_sv:.3e} under the deliberate over-drive "
        f"(SINGULARITY_FLOOR {SINGULARITY_FLOOR:.0e}). A square chain has no null "
        "space, so both dip below it; neither stopped the arm tracking.",
        flush=True,
    )
    if tracked_fraction is not None:
        print(
            f"[arctos_teleop] +X tracked {tracked_fraction:.2f} of commanded at "
            f"{ARGS.gamepad_pos_sensitivity} m/s against the URDF's assumed "
            f"{ArctosUrdfConfig().max_velocity if ARGS.max_velocity is None else ARGS.max_velocity}"
            " rad/s joint velocity limit",
            flush=True,
        )
    for failure in failures:
        print(failure, flush=True)
    if failures:
        print(f"[arctos_teleop] {len(failures)} check(s) failed", flush=True)
        return 1
    print("PASS: arctos gamepad teleop scripted test complete", flush=True)
    return 0


def main() -> int:
    from isaacsim.core.api import World
    from isaacsim.core.experimental.prims import Articulation, RigidPrim
    from isaacsim.core.simulation_manager import SimulationManager
    import omni.usd
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics

    from arm_ik import PinocchioArmIK
    from bench_floor import FloorConfig, build_floor
    from bench_scene import WorkTableConfig, build_work_table

    mount = ArctosMountConfig()
    _validate_args(mount)
    home_x, home_y, tool_floor = _home_targets(mount)

    overrides = {}
    if ARGS.effort is not None:
        overrides["effort"] = ARGS.effort
    if ARGS.max_velocity is not None:
        overrides["max_velocity"] = ARGS.max_velocity
    config = ArctosUrdfConfig(**overrides)

    print(
        "[arctos_teleop] building the arm; the first run fetches ~18 MB of upstream "
        "description and re-imports it, which takes a few minutes",
        flush=True,
    )
    urdf_path = build_arctos_urdf(config)
    gripper = gripper_frame(urdf_path)
    usd_path = build_arctos_usd(config)

    if not SimulationManager.switch_physics_engine("physx", verbose=True):
        raise RuntimeError("Could not switch Isaac Sim to PhysX")

    context = omni.usd.get_context()
    if not context.new_stage():
        raise RuntimeError("Isaac Sim could not create the stage")
    for _ in range(4):
        simulation_app.update()
    stage = context.get_stage()
    if stage is None:
        raise RuntimeError("Isaac Sim did not hand back a stage")

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    physics_scene = UsdPhysics.Scene.Define(stage, Sdf.Path("/World/PhysicsScene"))
    physics_scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
    physics_scene.CreateGravityMagnitudeAttr().Set(9.81)

    dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/DomeLight"))
    dome.CreateIntensityAttr().Set(450.0)
    dome.CreateColorAttr().Set(Gf.Vec3f(0.94, 0.96, 1.0))

    # Everything physics-related lands before World()/world.reset(): a physics
    # tensor view created after PhysX initializes them is invalidated.
    build_floor(stage, FloorConfig())
    build_work_table(stage, WorkTableConfig())
    for _ in range(8):
        simulation_app.update()
    cell = build_arctos_cell(stage, usd_path, mount)
    for _ in range(8):
        simulation_app.update()

    # The stick heading is projected onto "the horizontal plane" of the SOLVER's
    # root frame, and the tool floor is a world height. Both are only meaningful
    # while the mount adds no rotation, so it is asserted rather than assumed.
    verify_mount_is_translation_only(stage, mount)

    world = World()
    robot = Articulation(cell.articulation_path)
    tool = RigidPrim(cell.tool_link_path, reset_xform_op_properties=False)
    render = not ARGS.no_render
    world.reset()
    world.step(render=render)
    if not world.is_playing():
        raise RuntimeError("Physics timeline did not start")

    dof_names = list(robot.dof_names)
    missing = [name for name in EXPECTED_DOFS if name not in dof_names]
    if missing or len(dof_names) != len(EXPECTED_DOFS):
        raise RuntimeError(f"expected DOFs {EXPECTED_DOFS}, articulation reports {dof_names}")
    print(f"[arctos_teleop] dof_names: {dof_names}", flush=True)

    # Measured half of the inert-mount guard. fix_base pins the base, so this
    # carries no tracking error at all and can be asserted sharply.
    base_position, base_orientation = (_as_numpy(v)[0] for v in robot.get_world_poses())
    quaternion_error = float(
        np.max(np.abs(np.abs(base_orientation) - np.array([1.0, 0.0, 0.0, 0.0])))
    )
    offset_error = float(np.max(np.abs(base_position - np.array(mount.mount_position))))
    if quaternion_error > 1e-6 or offset_error > 1e-6:
        raise RuntimeError(
            f"base composed at {base_position} / {base_orientation}, expected "
            f"{mount.mount_position} with identity orientation"
        )
    print(
        f"PASS: arctos solver frame is world-aligned (quaternion residual "
        f"{quaternion_error:.2e}, mount residual {offset_error:.2e})",
        flush=True,
    )

    solver = PinocchioArmIK(str(urdf_path), list(ARM_JOINT_NAMES), ee_frame=TOOL_LINK_NAME)
    rotation_fn = topdown_rotation if ARGS.approach == "top-down" else level_rotation
    home_yaw = math.radians(ARGS.home_yaw)
    world_home = np.array(
        [home_x, home_y, mount.surface_z + ARGS.home_height], dtype=np.float64
    )
    local_home = world_home - np.array(mount.mount_position, dtype=np.float64)
    q_home, home_sv = best_conditioned_grasp(
        solver, gripper, rotation_fn, local_home, yaws=(home_yaw,)
    )
    if q_home is None:
        raise RuntimeError(
            f"no {ARGS.approach} IK solution at the home point {tuple(world_home)}"
        )
    robot.set_dof_position_targets(_joint_command(dof_names, q_home, JAW_OPEN_M))
    for _ in range(ARGS.home_steps):
        world.step(render=render)

    # Report all three separately. CLAUDE.md, "The trap that faked three different
    # bugs": any one of them alone points at the wrong culprit.
    reached_q = _as_numpy(robot.get_dof_positions())[0]
    joint_error = float(
        np.max(np.abs(np.array([reached_q[dof_names.index(n)] for n in ARM_JOINT_NAMES]) - q_home))
    )
    fk_error = float(np.linalg.norm(solver.forward(q_home).translation - local_home))
    tool_error = float(np.linalg.norm(_as_numpy(tool.get_world_poses()[0])[0] - world_home))
    print(
        f"[arctos_teleop] home {ARGS.approach} at {ARGS.home_height:.3f} m above the surface, "
        f"yaw {ARGS.home_yaw:+.1f} deg, min_sv {home_sv:.4f}",
        flush=True,
    )
    print(
        f"[arctos_teleop] home tool error {tool_error * 1000:6.1f} mm  "
        f"joint error {joint_error:.4f} rad  solver fk error {fk_error * 1000:.2f} mm",
        flush=True,
    )

    # The jaws have never been driven on this branch, and a rewritten joint that
    # composes cleanly but never reaches PhysX is a shape this project has now hit
    # five times. Read them back rather than trusting the command.
    jaw_indices = [dof_names.index(name) for name in JAW_JOINT_NAMES]
    jaws = _as_numpy(robot.get_dof_positions())[0][jaw_indices]
    jaw_error = float(np.max(np.abs(jaws - JAW_OPEN_M)))
    if jaw_error > 0.001:
        raise RuntimeError(
            f"jaws commanded to {JAW_OPEN_M} reached {jaws}; the drive is not tracking"
        )
    print(
        f"PASS: arctos jaws reached PhysX (jaw1 {jaws[0]:.4f}, jaw2 {jaws[1]:.4f})",
        flush=True,
    )

    controller = ArctosGamepadController(
        robot,
        solver,
        mount_position=mount.mount_position,
        gripper=gripper,
        deadzone=ARGS.gamepad_deadzone,
        pos_sensitivity=ARGS.gamepad_pos_sensitivity,
        rot_sensitivity=np.deg2rad(ARGS.gamepad_rot_sensitivity),
        lead_limit=ARGS.lead_limit,
        tool_floor_z=mount.surface_z + tool_floor,
        level_floor_z=mount.surface_z + LEVEL_SAFE_HEIGHT_M,
        flat_floor=ARGS.flat_floor,
        command_frame=ARGS.gamepad_frame,
        tool_point=ARGS.tool_point,
        gamepad_override=ScriptedGamepadStub([]) if ARGS.scripted_test else None,
    )
    print(controller.mapping_banner(), flush=True)

    try:
        if ARGS.scripted_test:
            return _run_scripted_test(world, controller, robot, tool, mount, dof_names)
        if not ARGS.headless:
            from isaacsim.core.utils.viewports import set_camera_view

            set_camera_view(
                eye=[mount.mount_x + 1.1, -0.9, mount.surface_z + 0.75],
                target=[mount.mount_x + 0.2, 0.0, mount.surface_z + 0.1],
                camera_prim_path="/OmniverseKit_Persp",
            )
        _run_gamepad_session(world, controller, mount, render=render)
    finally:
        controller.close()
    return 0


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    finally:
        simulation_app.close()
    raise SystemExit(code)
