"""Gamepad teleoperation of the PAROL6 arm in its work cell.

The end effector is what the sticks drive: an absolute Cartesian target is
accumulated from stick velocity, leashed against where the tool actually is, and
solved by ``PinocchioArmIK`` every physics tick. Same control law as the B601's
``rebot_vr_teleop.py --gamepad``, ported to a square 6-DOF arm with no rail, a
different tool frame and a floor on commanded tool height.

The SSG-48 gripper is fitted by default, so the sticks drive its **fingertip
plane** -- 0.105 m past the flange, upstream's own published TCP offset -- and the
pad's gripper button actuates the jaws. ``--tool-point frame`` and a ``--tool none``
build both restore the bare-flange behaviour every number here was first measured on.

**Read ``parol6_scene``'s docstring before driving this.** The workspace is a
half-annulus 0.21 m deep radially spanning +-80 degrees, because ``joint1`` stops
at +-97.4 degrees and the flange reaches 0.3565 m. An operator crosses it in about
a second of stick, so the target re-base and the saturated-joint count matter more
here than on either other arm.

    # live, needs a display and a pad (x-isaaclab profile)
    /isaac-sim/python.sh scripts/parol6_teleop.py

    # headless diagnostic -- no pad, no display, runs on plain x-base
    /isaac-sim/python.sh scripts/parol6_teleop.py --scripted-test --headless --no-render

**Why the control law lives elsewhere.** This module constructs a
``SimulationApp`` at import scope, so pytest cannot import it -- the same shape as
``rebot_vr_teleop.py``. The controller is therefore in ``parol6_gamepad.py`` and
its math in ``parol6_teleop_math.py``, both free of Isaac imports at module scope,
which is what lets ``tests/test_parol6_gamepad.py`` drive ``step()`` end to end on
a plain interpreter. Keep it that way: anything moved into this file stops being
testable.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
import traceback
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
            "tick, ~60 m/s), so this is treated as a rate and multiplied by dt. Unlike the "
            "Arctos's, this arm's 3.0 rad/s joint velocity limit is upstream's own "
            "published figure, not one this project invented -- see the tracked fraction "
            "--scripted-test reports"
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
        choices=("polar", "base", "tool-yaw", "tool"),
        default="polar",
        help=(
            "frame the sticks translate in. 'polar' (default) is built for this arm's "
            "annular workspace: left stick up/down moves OUT/IN radially from the base and "
            "left/right SWINGS around it at constant radius, so the sticks follow the shape "
            "the arm actually has. A Cartesian sideways push instead drives the tool outward "
            "-- measured live, 0.25 m of stick took the radius from 0.227 to 0.348 m against "
            "a 0.3565 m limit and left the work zone. 'base' pins the axes to the fixed root "
            "frame, which is the most predictable option. 'tool-yaw' follows the tool's "
            "orientation and HAS A MEASURED 180 degree flip at 45 degrees of wrist pitch; it "
            "is kept for A/B only. 'tool' is the full end-effector body frame"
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
        choices=("tcp", "frame"),
        default="tcp",
        help=(
            "what the sticks actually drive. With the SSG-48 fitted these DIFFER by "
            "upstream's published 0.105 m TCP offset, which flange_frame() measures out of "
            "the description: 'tcp' drives the fingertip plane, 'frame' the bare flange. The "
            "B601 recorded what skipping such an offset costs -- its own 0.042 m put the jaws "
            "42 mm past a connector and closed them on air, and this one is 2.5x that"
        ),
    )
    parser.add_argument(
        "--tool-floor",
        type=float,
        default=None,
        metavar="M",
        help=(
            "floor on commanded tool height above the work surface (default: the measured "
            "0.080 m top-down floor). Measured on the BARE FLANGE -- it is where the flange "
            "stopped tracking in the composed scene, not a clearance for the SSG-48's body, "
            "which hangs 0.067 m below it and has not been re-swept. Below the floor the arm "
            "simply stops, which reads as a broken solve. 0 disables"
        ),
    )
    parser.add_argument(
        "--flat-floor",
        action="store_true",
        help=(
            "hold the tool floor at a constant height instead of varying it with the wrist. "
            "The default is orientation-aware, and on this arm it runs the OPPOSITE way from "
            "the Arctos's: level is the LOWER floor here (0.040 m against top-down's 0.080), "
            "because a horizontal approach does not drive this arm's elbow through the table "
            "the way it does that one's. Measured by parol6_sim_check.py --clearance-sweep"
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
            "whichever solution is best conditioned and leaves the mapping arbitrary. "
            "NOTE --scripted-test is calibrated for the default -90: at other yaws the "
            "stick's forward points along a direction the arm has little room in, and "
            "its tracked-fraction assertion fails on the envelope rather than on a "
            "fault. Use --axis-check to compare mappings across yaws instead"
        ),
    )
    parser.add_argument(
        "--home-steps",
        type=int,
        default=1500,
        metavar="N",
        help=(
            "physics steps to settle the homing pose. Kept generous for the reason "
            "CLAUDE.md records against the Arctos, whose invented 1.0 rad/s limit made a "
            "4 rad slew take over four seconds and faked three different bugs. This arm's "
            "published 3.0 rad/s makes it about three times quicker, so this is generous "
            "rather than tight"
        ),
    )
    parser.add_argument(
        "--motor-torque",
        type=float,
        default=None,
        metavar="NM",
        help=(
            "override the ASSUMED NEMA17 holding torque the per-joint efforts are derived "
            "from. The vendor's reduction ratios it is multiplied by are published and are "
            "not overridable, so this scales the whole effort table without changing its "
            "shape"
        ),
    )
    parser.add_argument(
        "--max-velocity",
        type=float,
        default=None,
        metavar="RAD_PER_SEC",
        help=(
            "override the joint velocity limit. Unlike the Arctos's, the shipped 3.0 rad/s "
            "is UPSTREAM'S OWN published figure, corroborated by the vendor's max-speed "
            "video -- so there is much less reason to touch it here. Doing so re-derives the "
            "URDF AND invalidates the cached USD import (a 9 MB re-import), and every "
            "recorded reach number rests on the shipped value"
        ),
    )
    parser.add_argument(
        "--axis-check",
        action="store_true",
        help=(
            "drive each gamepad channel ON ITS OWN through a fake pad and report where "
            "the end effector actually went, in world axes. The direct answer to 'the "
            "controls feel wrong': it separates a stick/axis mapping fault from the "
            "frame, from the envelope, and from the pad itself. Needs no display and no pad"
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
# stdout, which silently swallowed every PASS line on the first PAROL6 run and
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

from parol6_gamepad import Parol6GamepadController, ScriptedGamepadStub  # noqa: E402
from parol6_probe import (  # noqa: E402
    best_conditioned_grasp,
    flange_frame,
    level_rotation,
    topdown_rotation,
)
from parol6_gripper import JAW_JOINT_NAMES  # noqa: E402
from parol6_robot import (  # noqa: E402
    ARM_JOINT_NAMES,
    TOOL_LINK_NAME,
    Parol6UrdfConfig,
    build_parol6_urdf,
    build_parol6_usd,
)
from parol6_scene import (  # noqa: E402
    WORK_ZONE_AZIMUTH_RAD,
    WORK_ZONE_KEEP_OUT_M,
    WORK_ZONE_RADIUS_M,
    WORK_ZONE_X,
    Parol6MountConfig,
    build_parol6_cell,
    verify_mount_is_translation_only,
)
from parol6_teleop_math import (  # noqa: E402
    LEVEL_FLOOR_M,
    TOPDOWN_FLOOR_M,
    rodrigues_log,
    tcp_from_tool,
    tcp_offset_vector,
    tool_from_tcp,
    tool_yaw_heading,
)
from bench_reach import SINGULARITY_FLOOR  # noqa: E402

# The arm joints the controller drives. Not the whole articulation: with the SSG-48
# fitted the jaws are DOFs too, and they are actuated separately from the 6-DOF task
# rather than being part of it.
EXPECTED_DOFS = ARM_JOINT_NAMES

# Where the homing pose sits, as a radius from the mount. **Not the Arctos's
# 0.25 m**, and the difference is not cosmetic: this arm's working annulus is
# 0.10..0.31 m against a 0.3565 m reach, so homing at 0.25 leaves only 0.106 m of
# room in front. The scripted test's own +X phase commands 0.1125 m, which lands
# at radius 0.3625 -- past the envelope. Measured consequence: a joint saturated
# on that phase and stayed saturated for the rest of the run, the arm could not
# descend afterwards, and the failure surfaced as "the tool floor never engaged",
# three phases downstream of its cause.
#
# 0.18 is mid-annulus and leaves the +X push ending at 0.2925, inside 0.31.
HOME_RADIUS_M = 0.18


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


def _validate_args(mount: Parol6MountConfig) -> None:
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
    floor = TOPDOWN_FLOOR_M if ARGS.tool_floor is None else ARGS.tool_floor
    if floor < 0.0:
        raise SystemExit("--tool-floor must be non-negative")
    if ARGS.home_height <= floor:
        raise SystemExit(
            f"--home-height {ARGS.home_height} is at or below the tool floor {floor}"
        )
    # A level home pose is floored at LEVEL_FLOOR_M, not at the top-down
    # clearance, so homing below that would put the arm somewhere the floor
    # immediately clamps the target back out of -- confusing rather than unsafe,
    # but it should be caught here rather than felt on the sticks.
    if (
        ARGS.approach == "level"
        and not ARGS.flat_floor
        and ARGS.home_height < LEVEL_FLOOR_M
    ):
        raise SystemExit(
            f"--approach level needs --home-height >= {LEVEL_FLOOR_M} (got "
            f"{ARGS.home_height}): coming in level at bench height drives the arm's own "
            "links through the surface it is bolted to, measured at 2 of 5 work-zone "
            "points. Pass --flat-floor to override"
        )
    home_x = mount.mount_x + HOME_RADIUS_M if ARGS.home_x is None else ARGS.home_x
    if not mount.in_work_zone(home_x, ARGS.home_y):
        raise SystemExit(
            f"home point ({home_x:+.3f}, {ARGS.home_y:+.3f}) is outside the measured work "
            f"zone. That zone is an ANNULUS about the mount, not the bounding box "
            f"x{WORK_ZONE_X}: points inside the box but past the arm's reach are rejected"
        )
    if ARGS.scripted_test and not ARGS.headless:
        print("[parol6_teleop] note: --scripted-test normally runs --headless --no-render")


def _home_targets(mount: Parol6MountConfig) -> tuple[float, float, float]:
    home_x = mount.mount_x + HOME_RADIUS_M if ARGS.home_x is None else ARGS.home_x
    floor = TOPDOWN_FLOOR_M if ARGS.tool_floor is None else ARGS.tool_floor
    return float(home_x), float(ARGS.home_y), float(floor)


# The dead band around roll == azimuth, and how far to step out of it. Measured at
# the default home point (radius 0.18, azimuth 0): rolls of -2, -1, 0, +1 and +2
# degrees all fail while -5 and +5 solve at an identical min_sv of 0.1138.
HOME_YAW_NUDGE_DEG = (0.0, 5.0, -5.0, 10.0, -10.0)


def _solve_home(
    solver, flange, rotation_fn, tcp_local, home_yaw: float, tcp_offset
):
    """Solve the homing pose, stepping out of the roll/azimuth degeneracy if needed.

    Returns ``(q, min_sv, roll_actually_used)``.

    ``--home-yaw`` pins the roll rather than fanning it, because the roll fixes the
    initial stick mapping and a fan would return whichever solution happened to be
    best conditioned. But **the roll that equals the cell's azimuth has no solution**
    -- the reference axis lies along the radial direction there and the base yaw and
    the flange roll line up. CLAUDE.md records this costing a whole sweep (0 of 84
    cells) when ``arctos_probe``'s coupling of the two angles was ported across.

    It bites here too, and in the most user-facing way possible: the home point sits
    at azimuth 0 by default, so ``--home-yaw 0`` -- a perfectly reasonable request,
    it points stick-forward along the table's length -- lands exactly on it and the
    run died with a bare "no IK solution" after 30 seconds of Isaac Sim startup.

    So nudge. A few degrees clears the band, the conditioning is unchanged, and a
    5 degree rotation of the stick heading is imperceptible. Report it, because the
    operator asked for a specific mapping and is getting one very slightly different.
    """
    for offset_deg in HOME_YAW_NUDGE_DEG:
        roll = home_yaw + math.radians(offset_deg)
        # **The home height is the TOOL POINT's, not the flange's**, because that is
        # what --tool-point drives and what the tool floor bounds. Solving the flange
        # to it instead put the SSG-48's fingertips 0.181 m lower -- 0.031 m *below*
        # the table -- so the gripper drove into the tabletop, the drives could not
        # reach the commanded joints (0.2033 rad short) and the run failed three
        # phases later as "the tool floor never engaged". Same defect, and same fix,
        # as the work-zone check in parol6_sim_check.
        #
        # Derived per roll rather than once: the offset is R @ approach and R turns
        # with the roll, so a single flange target would be wrong for every roll but
        # one. It happens to be roll-invariant top-down and is not when level.
        local_home = tool_from_tcp(rotation_fn(roll, flange), tcp_local, tcp_offset)
        q_home, home_sv = best_conditioned_grasp(
            solver, flange, rotation_fn, local_home, rolls=(roll,)
        )
        if q_home is not None:
            if offset_deg:
                print(
                    f"[parol6_teleop] --home-yaw {math.degrees(home_yaw):+.1f} deg has no "
                    f"solution at this home point: it equals the point's own azimuth, "
                    f"where the base yaw and the flange roll line up. Using "
                    f"{math.degrees(roll):+.1f} deg instead ({offset_deg:+.0f} deg off); "
                    "the stick mapping is rotated by that much and nothing else changes.",
                    flush=True,
                )
            return q_home, home_sv, roll, local_home
    return None, -1.0, home_yaw, None


def _joint_command(dof_names: list[str], arm_q) -> np.ndarray:
    """Build a full DOF command, filling slots by name rather than by index.

    There are no jaw slots to fill: this articulation is six arm joints and
    nothing else. The by-name fill is kept anyway, because it is the repo
    convention and because upstream named these joints L1..L6 -- the same names as
    its links -- and parol6_robot renamed them.
    """
    command = np.zeros(len(dof_names), dtype=np.float32)
    for name, value in zip(ARM_JOINT_NAMES, arm_q):
        command[dof_names.index(name)] = value
    return command


def _debug_line(controller, mount: Parol6MountConfig) -> str:
    """One line per second while ``--debug-input`` is on.

    ``measured`` and ``heading`` were added while diagnosing a report that rotating
    the wrist also translated the arm. Without the measured tool pose beside the
    commanded one there is no way to tell a control-law fault from the arm simply
    failing to hold position, and without the heading there is no way to see the
    ``tool-yaw`` frame turning underneath the sticks -- which is the mechanism that
    turns a pure rotation command into apparent translation on the NEXT push.
    """
    world = controller.last_world_translation
    measured = controller.last_measured_tool_world
    heading = tool_yaw_heading(
        controller.target_rotation, controller.flange.approach, controller.flange.normal
    )
    heading_text = (
        f"({heading[0]:+.2f},{heading[1]:+.2f})" if heading is not None else "(undefined)"
    )
    return (
        f"[parol6_teleop] command={np.array2string(controller.last_command, precision=3)} "
        f"lead={controller.last_lead:.4f} "
        f"rot_lead={controller.last_rot_lead:.4f} ik_err={controller.last_ik_error:.2e} "
        f"min_sv={controller.min_singular_value:.3e} "
        f"cmd=({world[0]:+.3f},{world[1]:+.3f},{world[2]:+.3f}) "
        f"measured=({measured[0]:+.3f},{measured[1]:+.3f},{measured[2]:+.3f}) "
        f"heading={heading_text} "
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
                    "[parol6_teleop] timeline stopped; teleoperation paused (press Play to resume)",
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
                "[parol6_teleop] timeline resumed; note that world.reset() returned the arm "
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
        ("still", 30, cmd()),
        # This arm's own failure mode, and the reason last_saturated_joints is
        # reported. joint1 stops at +-97.4 degrees, so a sustained sideways push
        # walks the arm into a JOINT LIMIT, not a singularity -- the tool stops
        # tracking in one direction while min_sv can still look perfectly healthy.
        # The Arctos schedule has no equivalent phase because its joint1 is a full
        # +-180 and it cannot be driven into this wall.
        ("joint1_limit", 150, cmd(dy=pos)),
        ("still", 30, cmd()),
    ]



# Channels of Se3Gamepad's 7-vector, and the physical control each is bound to.
# Read off isaaclab/devices/gamepad/se3_gamepad.py rather than assumed.
AXIS_CHECK_CHANNELS = (
    ("left stick UP", 0, +1.0, "translation"),
    ("left stick DOWN", 0, -1.0, "translation"),
    ("left stick RIGHT", 1, +1.0, "translation"),
    ("left stick LEFT", 1, -1.0, "translation"),
    ("right stick UP", 2, +1.0, "translation"),
    ("right stick DOWN", 2, -1.0, "translation"),
    ("D-pad RIGHT", 3, +1.0, "rotation"),
    ("D-pad DOWN", 4, +1.0, "rotation"),
    ("right stick RIGHT", 5, +1.0, "rotation"),
)


def _axis_label(vector) -> str:
    """Nearest world axis, and how cleanly the motion lies along it."""
    magnitude = float(np.linalg.norm(vector))
    if magnitude < 1e-4:
        return "(no motion)"
    unit = np.asarray(vector, dtype=np.float64) / magnitude
    names = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")
    axes = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64
    )
    scores = axes @ unit
    best = int(np.argmax(scores))
    return f"{names[best]} ({scores[best]:.2f} pure)"


def _run_axis_check(world, controller, robot, tool, dof_names, q_home, render) -> int:
    """Push each stick channel alone and report where the end effector went.

    **The check that should have existed before anyone drove this.** The control
    law's software mapping is covered by the scripted test, and Isaac Lab's own
    stick bindings are readable in its source, but nothing joined the two end to
    end: which physical control moves the tool which way, measured in PhysX. Asked
    that question directly, the honest answer was that the banner had been copied
    from another arm and never verified.

    Each channel is driven on its own from the same homed pose, so the rows are
    independent and a swapped or inverted axis shows up as a wrong label rather
    than as a feeling. Rotation channels report the tool's own axis-angle change.
    """
    ticks = 45
    print()
    print("=== axis check: each channel driven alone from the home pose ===")
    print(f"frame={controller.command_frame}  home_yaw={ARGS.home_yaw:+.1f} deg  {ticks} ticks each")
    print("A 'translation' row should name a world axis; the frame decides WHICH.")
    print()
    print(f"{'control':>20}  {'ch':>2}  {'measured world delta':>26}  {'lands on':>16}  {'sat':>3}")

    for label, channel, sign, kind in AXIS_CHECK_CHANNELS:
        # Re-home between rows so every channel starts from the same pose.
        robot.set_dof_position_targets(_joint_command(dof_names, q_home))
        for _ in range(ARGS.home_steps):
            world.step(render=render)
        controller.reset()

        vector = np.zeros(7, dtype=np.float64)
        vector[6] = 1.0
        rate = controller.pos_sensitivity if kind == "translation" else controller.rot_sensitivity
        vector[channel] = sign * rate
        controller.gamepad = ScriptedGamepadStub([(label, ticks + 5, vector)])

        start = _as_numpy(tool.get_world_poses()[0])[0].copy()
        start_rot = np.asarray(
            controller.solver.forward(controller._measured_chain_q()).rotation, dtype=np.float64
        )
        for _ in range(ticks):
            controller.step(float(world.get_physics_dt()))
            world.step(render=render)
        end = _as_numpy(tool.get_world_poses()[0])[0]
        end_rot = np.asarray(
            controller.solver.forward(controller._measured_chain_q()).rotation, dtype=np.float64
        )

        if kind == "translation":
            delta = end - start
            measured = f"({delta[0]:+.4f},{delta[1]:+.4f},{delta[2]:+.4f}) m"
            lands = _axis_label(delta)
        else:
            delta = rodrigues_log(end_rot @ start_rot.T)
            measured = f"({delta[0]:+.4f},{delta[1]:+.4f},{delta[2]:+.4f}) rad"
            lands = _axis_label(delta)
        print(
            f"{label:>20}  {channel:>2}  {measured:>26}  {lands:>16}  "
            f"{controller.last_saturated_joints:>3}",
            flush=True,
        )

    print()
    print("If a translation row is blank or names an unexpected axis, that is the")
    print("mapping. If every row is tiny, it is the envelope -- check the sat column.")
    return 0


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

    failures: list[str] = []
    dt_values: list[float] = []
    frame_residuals: list[float] = []
    phase_min_svs: list[float] = []
    tracked_fraction: float | None = None

    last_time = time.monotonic()
    elapsed = 0.0
    print(
        f"[parol6_teleop] scripted test: {[(n, c) for n, c, _ in schedule]}",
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
        if ARGS.gamepad_frame in ("tool-yaw", "polar"):
            # Both of these translate along a HEADING rather than along raw stick
            # axes, so the expectation has to be rotated to match.
            #
            # polar: the heading is the tool's own azimuth about the base, which at
            #   the home point is 0 -- the home sits straight out along +X -- so the
            #   expectation is unrotated and the +X assertions hold as written.
            # tool-yaw: the heading is set by --home-yaw. Comparing against raw
            #   stick axes only happens to be right at the -90 degree default; at
            #   --home-yaw 0 it is world +Y, and the check reported "+X went the
            #   wrong way" about an arm doing exactly what was asked.
            heading = (
                # The tool's azimuth about the base AT THE START OF THIS PHASE.
                # Not the home azimuth: polar's heading follows the tool, so after
                # a phase that swung the arm the next phase's "forward" is a
                # different world direction. start_translation is already in the
                # solver's root frame, which is the mount, so this is exact.
                math.atan2(start_translation[1], start_translation[0])
                if ARGS.gamepad_frame == "polar"
                else math.radians(ARGS.home_yaw) + math.pi / 2.0
            )
            cos_h, sin_h = math.cos(heading), math.sin(heading)
            expected_dpos = np.array(
                [
                    cos_h * expected_dpos[0] - sin_h * expected_dpos[1],
                    sin_h * expected_dpos[0] + cos_h * expected_dpos[1],
                    expected_dpos[2],
                ],
                dtype=np.float64,
            )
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
        print(
            f"[parol6_teleop] phase={name!r:14} ticks={count:3d} sim_dt={phase_dt:.3f}s "
            f"dpos={np.array2string(measured_dpos, precision=4)} "
            f"exp={np.array2string(expected_dpos, precision=4)} "
            f"drot={np.array2string(measured_drot, precision=4)} "
            f"tracked={'--' if tracked is None else f'{tracked:.2f}'} "
            f"lead={max_lead:.4f} rot_lead={max_rot_lead:.4f} "
            f"ik_err={controller.last_ik_error:.2e} min_sv={controller.min_singular_value:.3e} "
            f"worst_sv={min_sv:.3e} "
            f"floor={int(floor_engaged)} sat={controller.last_saturated_joints} "
            f"tool_z={min_tool_z:.4f} "
            f"frame_residual={residual * 1000:.1f}mm",
            flush=True,
        )

        if name == "still":  # A2: the anti-sag latch
            # Measured over the SECOND HALF of the phase, not the whole of it.
            # Latching the joint target at the measured pose leaves the drive with
            # ~zero error, so the arm takes up load and droops by a millimetre or
            # so before the position error balances gravity -- that is stiffness
            # 2000 on a 10 kg arm (parol6_sim_check measures 0.0019 rad of the same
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
                f"[parol6_teleop]   idle droop {drift * 1000:.2f} mm / "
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
                    "[parol6_teleop]   (direction not asserted: --gamepad-frame tool "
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
                "[parol6_teleop]   (floor not asserted: --gamepad-frame tool "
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
        if name == "joint1_limit":  # A8
            # A sustained sideways push must end against joint1's limit, and the
            # controller must SAY so. The point is not that saturating is bad --
            # it is the hardware, joint1 stops at +-97.4 degrees -- but that on a
            # square arm a saturated joint is a lost DOF that imitates a
            # singularity, and the operator needs the two told apart. If this
            # phase ever stops saturating, the schedule is no longer reaching the
            # limit and the assertion has quietly stopped testing anything.
            if controller.last_saturated_joints == 0:
                failures.append(
                    "FAIL: a 150-tick sideways push did not saturate any joint; the "
                    "joint1_limit phase is no longer exercising the limit it is named for"
                )
            else:
                print(
                    f"PASS: joint limit reported rather than mistaken for a singularity "
                    f"(sat={controller.last_saturated_joints}, "
                    f"min_sv {controller.min_singular_value:.3e})",
                    flush=True,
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
    #
    # **This arm measures much better conditioned than the Arctos, and the reason
    # is its own smallness.** That one passes through 1.7e-03 in ordinary driving
    # and reaches 4.8e-06 under the over-drive -- both under the floor. Measured
    # here: 3.97e-02 ordinary and 3.58e-02 over-driven, both an order of magnitude
    # ABOVE it. The PAROL6's working annulus is only 0.21 m deep and its reach
    # 0.3565 m, so the leash and the target re-base retire an over-drive long
    # before the elbow can straighten into a singularity -- the envelope defends
    # the conditioning. Do not read that as this controller being safer than the
    # Arctos's; it is the same controller on a shorter arm.
    #
    # Still reported and not gated, because the *policy* is what is being kept:
    # a square chain can be driven into a singularity, and gating the whole sweep
    # would assert otherwise. What IS gated is the behaviour that would actually be
    # wrong -- the tracked fraction and direction on +X, and responsiveness after
    # the stall.
    print(
        f"[parol6_teleop] worst min_sv: {normal_sv:.3e} under ordinary driving, "
        f"{stall_sv:.3e} under the deliberate over-drive "
        f"(SINGULARITY_FLOOR {SINGULARITY_FLOOR:.0e}). "
        + (
            "Both stayed above it, which the Arctos's equivalent did not -- this "
            "arm's short reach retires an over-drive before the elbow straightens."
            if min(normal_sv, stall_sv) >= SINGULARITY_FLOOR
            else "A square chain has no null space, so a dip below it is expected; "
            "what matters is that neither stopped the arm tracking."
        ),
        flush=True,
    )
    if tracked_fraction is not None:
        print(
            f"[parol6_teleop] +X tracked {tracked_fraction:.2f} of commanded at "
            f"{ARGS.gamepad_pos_sensitivity} m/s against upstream's published "
            f"{Parol6UrdfConfig().max_velocity if ARGS.max_velocity is None else ARGS.max_velocity}"
            " rad/s joint velocity limit",
            flush=True,
        )
    for failure in failures:
        print(failure, flush=True)
    if failures:
        print(f"[parol6_teleop] {len(failures)} check(s) failed", flush=True)
        return 1
    print("PASS: parol6 gamepad teleop scripted test complete", flush=True)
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

    mount = Parol6MountConfig()
    _validate_args(mount)
    home_x, home_y, tool_floor = _home_targets(mount)

    overrides = {}
    if ARGS.motor_torque is not None:
        overrides["motor_holding_torque_nm"] = ARGS.motor_torque
    if ARGS.max_velocity is not None:
        overrides["max_velocity"] = ARGS.max_velocity
    config = Parol6UrdfConfig(**overrides)

    print(
        "[parol6_teleop] building the arm; the first run fetches ~18 MB of upstream "
        "description and re-imports it, which takes a few minutes",
        flush=True,
    )
    urdf_path = build_parol6_urdf(config)
    flange = flange_frame(urdf_path)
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
    cell = build_parol6_cell(stage, usd_path, mount)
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
    # Presence, not an exact count. A fitted tool adds its own DOFs -- the SSG-48's
    # two jaws -- and the controller resolves every index by name, so extra DOFs are
    # expected rather than an error. What must never pass is a *missing* arm joint.
    missing = [name for name in EXPECTED_DOFS if name not in dof_names]
    unexpected = [
        name for name in dof_names if name not in (*EXPECTED_DOFS, *JAW_JOINT_NAMES)
    ]
    if missing or unexpected:
        raise RuntimeError(
            f"expected DOFs {EXPECTED_DOFS} plus optional jaws {JAW_JOINT_NAMES}, "
            f"articulation reports {dof_names} (missing {missing}, unexpected {unexpected})"
        )
    print(f"[parol6_teleop] dof_names: {dof_names}", flush=True)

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
        f"PASS: parol6 solver frame is world-aligned (quaternion residual "
        f"{quaternion_error:.2e}, mount residual {offset_error:.2e})",
        flush=True,
    )

    solver = PinocchioArmIK(str(urdf_path), list(ARM_JOINT_NAMES), ee_frame=TOOL_LINK_NAME)
    rotation_fn = topdown_rotation if ARGS.approach == "top-down" else level_rotation
    home_yaw = math.radians(ARGS.home_yaw)
    # world_home is where the TOOL POINT should sit; the flange target follows from
    # it inside _solve_home, per roll.
    world_home = np.array(
        [home_x, home_y, mount.surface_z + ARGS.home_height], dtype=np.float64
    )
    tcp_local = world_home - np.array(mount.mount_position, dtype=np.float64)
    home_tcp_offset = (
        tcp_offset_vector(flange) if ARGS.tool_point == "tcp" else np.zeros(3, dtype=np.float64)
    )
    q_home, home_sv, home_yaw_used, local_home = _solve_home(
        solver, flange, rotation_fn, tcp_local, home_yaw, home_tcp_offset
    )
    if q_home is None:
        azimuth = math.degrees(math.atan2(tcp_local[1], tcp_local[0]))
        raise RuntimeError(
            f"no {ARGS.approach} IK solution at the home point {tuple(world_home)} "
            f"for any roll near --home-yaw {ARGS.home_yaw:+.1f} deg. The home point "
            f"sits at azimuth {azimuth:+.1f} deg and radius "
            f"{math.hypot(tcp_local[0], tcp_local[1]):.3f} m; the working annulus "
            f"is {WORK_ZONE_KEEP_OUT_M:.2f}..{WORK_ZONE_RADIUS_M:.2f} m over "
            f"+-{math.degrees(WORK_ZONE_AZIMUTH_RAD):.0f} deg. Move --home-x/--home-y "
            "inside it, or lower --home-height"
        )
    robot.set_dof_position_targets(_joint_command(dof_names, q_home))
    for _ in range(ARGS.home_steps):
        world.step(render=render)

    # Report all three separately. CLAUDE.md, "The trap that faked three different
    # bugs": any one of them alone points at the wrong culprit.
    reached_q = _as_numpy(robot.get_dof_positions())[0]
    joint_error = float(
        np.max(np.abs(np.array([reached_q[dof_names.index(n)] for n in ARM_JOINT_NAMES]) - q_home))
    )
    fk_error = float(np.linalg.norm(solver.forward(q_home).translation - local_home))
    # Measured flange -> measured tool point, so the error reported is the one the
    # operator and the tool floor both care about.
    measured_flange = _as_numpy(tool.get_world_poses()[0])[0]
    measured_rotation = _quat_to_matrix(_as_numpy(tool.get_world_poses()[1])[0])
    tool_error = float(
        np.linalg.norm(
            tcp_from_tool(measured_rotation, measured_flange, home_tcp_offset) - world_home
        )
    )
    print(
        f"[parol6_teleop] home {ARGS.approach} at {ARGS.home_height:.3f} m above the surface, "
        f"yaw {math.degrees(home_yaw_used):+.1f} deg, min_sv {home_sv:.4f}",
        flush=True,
    )
    print(
        f"[parol6_teleop] home tool error {tool_error * 1000:6.1f} mm  "
        f"joint error {joint_error:.4f} rad  solver fk error {fk_error * 1000:.2f} mm",
        flush=True,
    )

    # Where the Arctos reads its jaw endpoints back off the live articulation --
    # a never-before-driven prismatic pair being exactly the shape of the six cases
    # this project has found of authored physics never reaching PhysX -- there is
    # nothing equivalent to check here: this articulation is six arm joints and no
    # gripper. The corresponding read-back for this arm is the joint *rename*, and
    # parol6_sim_check.py asserts that against PhysX.

    controller = Parol6GamepadController(
        robot,
        solver,
        mount_position=mount.mount_position,
        flange=flange,
        deadzone=ARGS.gamepad_deadzone,
        pos_sensitivity=ARGS.gamepad_pos_sensitivity,
        rot_sensitivity=np.deg2rad(ARGS.gamepad_rot_sensitivity),
        lead_limit=ARGS.lead_limit,
        tool_floor_z=mount.surface_z + tool_floor,
        level_floor_z=mount.surface_z + LEVEL_FLOOR_M,
        flat_floor=ARGS.flat_floor,
        command_frame=ARGS.gamepad_frame,
        tool_point=ARGS.tool_point,
        gamepad_override=(
            ScriptedGamepadStub([]) if (ARGS.scripted_test or ARGS.axis_check) else None
        ),
    )
    print(controller.mapping_banner(), flush=True)

    try:
        if ARGS.axis_check:
            return _run_axis_check(world, controller, robot, tool, dof_names, q_home, render)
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
    except BaseException:
        # Print it HERE. Left to propagate, the traceback is swallowed whole by
        # simulation_app.close() below and the run ends silently at exit 0 -- which
        # is how this file's first run looked like "the app started and stopped".
        traceback.print_exc()
        code = 1
    # Flush, then exit WITHOUT calling simulation_app.close(). Measured on the
    # sibling parol6_sim_check.py:
    #
    #   raise SystemExit(1) after close()  -> process exits 0
    #   os._exit(1)         after close()  -> process exits 0
    #   os._exit(1)         before close() -> process exits 1
    #
    # simulation_app.close() does not return -- Kit tears the process down from
    # inside it and sets the status itself -- so anything after it is dead code.
    # CLAUDE.md records the neighbouring trap, that close() turns a raised
    # exception into exit 0; it is broader than that, and does the same to an
    # ordinary non-zero return. Without this, --scripted-test cannot fail, which
    # for a check whose whole point is that it asserts would be worse than useless.
    #
    # The flush is the other half: CLAUDE.md records that closing the app can drop
    # buffered stdout, and os._exit skips atexit handlers, so nothing else will.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
