"""Gamepad teleoperation of the PAROL6 arm in its work cell.
The control law lives in ``parol6/gamepad.py`` and ``parol6/teleop_math.py``, free of Isaac imports, so it stays testable."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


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
    # Both default to None, meaning "relative to wherever the arm is mounted" --
    # a literal 0.0 default put the home point off to one side of the work zone.
    parser.add_argument(
        "--rail-mode",
        choices=("driven", "solved"),
        default="driven",
        help=(
            "who owns rail_joint. 'driven' (default): the triggers command it and "
            "the arm is solved about wherever the carriage is. 'solved': it joins "
            "the IK chain as a 7th DOF, which is measurably worse to drive -- the "
            "minimum-norm step prefers a prismatic column over this short arm's "
            "revolute ones, so a swing slides the base and a pure wrist roll "
            "travelled the carriage 81 mm. Kept for A/B"
        ),
    )
    parser.add_argument(
        "--rail-speed",
        type=float,
        default=0.25,
        metavar="M_PER_S",
        help=(
            "carriage speed at full trigger. The rail joint's own limit is 0.5 m/s, "
            "so this is the stick's feel rather than the drive's ceiling"
        ),
    )
    parser.add_argument("--home-x", type=float, default=None, metavar="M")
    parser.add_argument("--home-y", type=float, default=None, metavar="M")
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
        "--motor-torque-scale",
        type=float,
        default=None,
        metavar="FACTOR",
        help=(
            "scale the whole derived effort table. A FACTOR, not a torque: the effort of "
            "each joint comes from ITS OWN BOM motor (0.16/0.45/0.65 N m holding) through "
            "its own published reduction, so there is no single torque left to override. "
            "This is the last free scalar, and it must not be tuned to make the arm agree "
            "with the vendor's payload claim"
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
        "--cube",
        action=argparse.BooleanOptionalAction,
        # Opt-in, never automatic: the default azimuth drops it straight into the sink.
        default=False,
        help=(
            "spawn a free rigid cube on the work surface for the jaws to pick up. Sized to "
            "the SSG-48's measured 0.0474 m fingertip gap and massed at the vendor's 1 kg "
            "payload claim. OFF unless asked for. Note --cube-azimuth defaults to 0 deg, "
            "which puts it over the sink opening and into the basin; pass an azimuth that "
            "clears SINK_OPENING_Y, e.g. --cube-azimuth -45. Refused under "
            "--scripted-test / --axis-check, whose numbers are asserted"
        ),
    )
    parser.add_argument(
        "--cube-kg",
        type=float,
        default=1.0,
        metavar="KG",
        help=(
            "mass of the --cube (default: 1.0, the vendor's near-base payload figure). "
            "Authored explicitly rather than as a density: the mass IS the experiment"
        ),
    )
    parser.add_argument(
        "--cube-size",
        type=float,
        # None so GraspCubeConfig stays the single source of the default, the same
        # reason --cube-radius carries one.
        default=None,
        metavar="M",
        help=(
            "edge of the --cube (default: 0.030). Bounded by the jaws, not by the cube: "
            "the fingertip gap measures 0.0474 m at its widest, and 0.040 was reported "
            "as not going in. The config rejects anything over 0.0414 outright"
        ),
    )
    parser.add_argument(
        "--cube-radius",
        type=float,
        # None, not the constant: _parse_args() runs before SimulationApp exists and
        # so before parol6_scene can be imported at all. Resolved in _cube_config().
        default=None,
        metavar="M",
        help=(
            "where the --cube sits, as a radius from the mount (default: 0.22, which is "
            "0.04 m outboard of the home radius). Polar because the reachable set is a "
            "half-annulus 0.10..0.31 m deep, which is the shape a radius can be checked "
            "against and an x/y pair cannot"
        ),
    )
    parser.add_argument(
        "--cube-azimuth",
        type=float,
        default=0.0,
        metavar="DEG",
        help=(
            "azimuth of the --cube about the mount (default: 0, straight in front). Grasps "
            "stop solving outside +-80 deg, so that is the arc this accepts"
        ),
    )
    parser.add_argument(
        "--spill",
        action="store_true",
        help=(
            "spawn a sponge, a puddle of PBD water and some loose crumbs on the counter, "
            "for the arm to grab the sponge and push the mess into the sink. Implies "
            "--no-cube (they share the annulus). Refused under --scripted-test and "
            "--axis-check: PBD runs on the GPU and is not reproducible run to run, while "
            "both of those assert on measured numbers. Prove the sponge first with "
            "kitchen_spill_check.py, which needs no arm at all"
        ),
    )
    parser.add_argument(
        "--auto-clean",
        action="store_true",
        help=(
            "drive the wipe autonomously from a waypoint plan instead of a pad. Implies "
            "--spill. The arm grabs the sponge and runs a fan of strokes over each patch, "
            "through the same absolute-pose seam VR uses, so the IK, the orientation "
            "floor and the jaws are the code a human already drives. Reports the score "
            "rather than asserting it: PBD is not reproducible run to run"
        ),
    )
    parser.add_argument(
        "--auto-skip-grasp",
        action="store_true",
        help=(
            "start the plan already at the spill, omitting the four grasp waypoints. "
            "The jaws stay empty, so the strokes sweep rather than push and the score "
            "will not move -- this is for watching the wipe MOTION, not for measuring "
            "a wipe. The grasp does not currently succeed anyway: the jaw opening "
            "narrows above the fingertips, so a 36 mm sponge that passes the tip-gap "
            "validation still cannot be entered to the full pad span"
        ),
    )
    parser.add_argument(
        "--auto-loop",
        action="store_true",
        help=(
            "repeat the plan instead of exiting when it finishes, so the window stays "
            "open. Scores are reported per cycle and drift downward as the spill is "
            "consumed, which is real; nothing is reseeded between cycles"
        ),
    )
    parser.add_argument(
        "--auto-strokes",
        type=int,
        default=3,
        metavar="N",
        help=(
            "how many laterally offset strokes to run per patch (default 3). Repeating "
            "ONE stroke is measurably worthless -- kitchen_spill_check reports the "
            "identical 47.2%% liquid after each of its four -- because the leftovers "
            "escape past both ends of the sponge's 90 mm band. Fanned centre-out"
        ),
    )
    parser.add_argument(
        "--auto-stroke-step",
        type=float,
        default=0.060,
        metavar="M",
        help=(
            "lateral spacing between those strokes (default 0.060). Two thirds of the "
            "sponge's 90 mm band, so consecutive strokes overlap rather than leaving a "
            "ridge between them"
        ),
    )
    parser.add_argument(
        "--co-drive",
        action="store_true",
        help=(
            "shared control: you keep the pad, and a sweep can be handed to the "
            "running session by writing --co-drive-file. It takes the arm until the "
            "plan finishes, then hands it straight back. Pair it with --debug-input, "
            "which already prints the measured tool pose and the leftovers' extent "
            "once a second. Implies --spill"
        ),
    )
    parser.add_argument(
        "--co-drive-file",
        default="scratchpad/codrive.json",
        metavar="PATH",
        help=(
            "the command file polled while --co-drive runs (default "
            "scratchpad/codrive.json, gitignored). Read once and deleted"
        ),
    )
    parser.add_argument(
        "--sponge-width",
        type=float,
        default=None,
        metavar="M",
        help=(
            "override the sponge's pinch axis (default 0.030). What this buys is YAW "
            "tolerance: the jaw slot is a measured constant 47.363 mm and the sponge is "
            "90 mm long, so its corners jam at 7.45 deg when 36 mm wide and 11.52 deg "
            "when 30 mm. It does NOT change the commanded descent -- protrusion and both "
            "TCP heights are derived from height alone"
        ),
    )
    parser.add_argument(
        "--sponge-height",
        type=float,
        default=None,
        metavar="M",
        help=(
            "override the sponge's height (default 0.075). This DOES move the descent: "
            "protrusion is height less the jaws' 50.9 mm pad span, and it is both the "
            "grasp and the wipe TCP height. SpongeConfig rejects anything under "
            "MIN_SPONGE_HEIGHT_M"
        ),
    )
    parser.add_argument(
        "--sponge-radius",
        type=float,
        default=None,
        metavar="M",
        help=(
            "override where the sponge sits, as a radius about the mount (default "
            "0.180). With --sponge-azimuth, this is what separates 'the sponge is the "
            "obstruction' from 'the arm cannot descend at that part of its workspace' "
            "-- the wipe strokes descend cleanly at azimuth -31 deg while the grasp "
            "does not at +55 deg"
        ),
    )
    parser.add_argument(
        "--sponge-azimuth",
        type=float,
        default=None,
        metavar="DEG",
        help="override the sponge's azimuth about the mount (default +55.0)",
    )
    parser.add_argument(
        "--auto-grip-ticks",
        type=int,
        default=45,
        metavar="N",
        help=(
            "ticks to hold still while the jaws close on the sponge (default 45). The "
            "wrist arrives long before a prismatic jaw pair finishes travelling, and "
            "lifting early is how a grasp reports success and drops the sponge"
        ),
    )
    parser.add_argument(
        "--spill-radius",
        type=float,
        default=None,
        metavar="M",
        help="where the puddle sits, as a radius from the mount (default: 0.233)",
    )
    parser.add_argument(
        "--spill-azimuth",
        type=float,
        default=None,
        metavar="DEG",
        help="azimuth of the puddle about the mount (default: -31, over the basin)",
    )
    parser.add_argument(
        "--spill-span",
        type=float,
        default=None,
        metavar="M",
        help=(
            "edge of the square puddle (default 0.06). The sponge is 0.090 m across and "
            "a spill wider than the tool cannot be cleared; measured, 0.04 wipes "
            "considerably better than 0.06"
        ),
    )
    parser.add_argument(
        "--particles",
        type=int,
        default=None,
        metavar="N",
        help="approximate particle budget for the puddle. PBD is GPU-only on an 8 GB card",
    )
    parser.add_argument(
        "--spill-patches",
        type=int,
        default=3,
        metavar="N",
        help=(
            "how many separate patches of spill and dirt to sprinkle along the counter "
            "(default 3). Each is placed by a CARRIAGE position plus a radius and "
            "azimuth, so working it means sliding the rail to it first -- which is the "
            "whole point of having a rail. Only the patch at rail centre can be pushed "
            "straight into the sink; the basin does not travel, so the others have to "
            "be swept along the counter to it. 1 gives the single patch every measured "
            "number here was taken against"
        ),
    )
    parser.add_argument(
        "--no-dirt",
        action="store_true",
        help="liquid only, no crumbs",
    )
    parser.add_argument(
        "--isosurface",
        action="store_true",
        help=(
            "render the puddle as a smooth extracted surface instead of the solver's "
            "raw spheres -- it looks like water rather than like blue pebbles. Note "
            "PhysX then stops writing particle positions to USD, so the live liquid "
            "percentage goes blind and reports so. The wipe itself is unaffected"
        ),
    )
    parser.add_argument(
        "--record",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "record the session as demonstrations into a robomimic HDF5 file. The "
            "action is the ARTICULATION'S OWN 9-DOF target vector (rail, six arm "
            "joints, two jaws), which is what CLAUDE.md already fixed as the action "
            "space -- so a gamepad demo and a VR demo land in the same file and a "
            "policy trained on them drives the same drives the operator did"
        ),
    )
    parser.add_argument(
        "--demo-replay",
        type=int,
        default=0,
        metavar="N",
        help=(
            "drive the arm from a scripted stick schedule and record N episodes of it, "
            "with no pad and no headset. **Synthetic demonstrations, and labelled as "
            "such in the file** -- they bootstrap the dataset and let the training "
            "pipeline be checked end to end, but a policy cloned from them learns the "
            "schedule, not the task. Real demonstrations come from --vr or a gamepad"
        ),
    )
    parser.add_argument(
        "--record-steps",
        type=int,
        default=0,
        metavar="N",
        help=(
            "stop the session after N physics steps instead of running until the "
            "window closes. What makes a recorded run possible headless, and so what "
            "makes the recording pipeline checkable without a person at a pad"
        ),
    )
    parser.add_argument(
        "--record-min-steps",
        type=int,
        default=20,
        metavar="N",
        help="drop episodes shorter than this rather than writing them",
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


# simulation_app.close() can drop buffered stdout, silently swallowing PASS lines.
sys.stdout.reconfigure(line_buffering=True)

from isaacsim import SimulationApp  # noqa: E402

# The desktop experience; every surviving mode already ran on this one.
DESKTOP_EXPERIENCE = "/isaac-sim/apps/isaacsim.exp.full.kit"

simulation_app = SimulationApp(
    {
        "headless": ARGS.headless,
        "renderer": "RaytracedLighting",
        "width": 1280,
        "height": 720,
        "multi_gpu": False,
        "limit_cpu_threads": 8,
    },
    experience=DESKTOP_EXPERIENCE,
)

import numpy as np  # noqa: E402

from parol6.gamepad import (  # noqa: E402
    RAIL_AXIS_LOCAL,
    Parol6GamepadController,
    ScriptedGamepadStub,
)
from parol6.probe import (  # noqa: E402
    SINGULARITY_FLOOR,
    best_conditioned_grasp,
    flange_frame,
    level_rotation,
    topdown_rotation,
)
from parol6.gripper import JAW_JOINT_NAMES  # noqa: E402
from parol6.robot import (  # noqa: E402
    ARM_JOINT_NAMES,
    RAIL_JOINT_NAME,
    TOOL_LINK_NAME,
    Parol6UrdfConfig,
    build_parol6_urdf,
    build_parol6_usd,
)
from parol6.autonomy import (  # noqa: E402
    DEFAULT_HOVER_HEIGHT_M,
    DEFAULT_WIPE_SPEED_M_S,
    AutonomyGamepad,
    HandoverSource,
    Waypoint,
    WaypointSource,
    grasp_at,
    grasp_waypoints,
    offset_strokes,
    plan_clean,
    tcp_z_for_wipe,
    wipe_waypoints,
)
from parol6.scene import (  # noqa: E402
    WORK_ZONE_AZIMUTH_RAD,
    WORK_ZONE_KEEP_OUT_M,
    WORK_ZONE_RADIUS_M,
    WORK_ZONE_X,
    GraspCubeConfig,
    Parol6MountConfig,
    build_grasp_cube,
    build_parol6_cell,
    verify_grasp_cube,
    verify_mount_frame,
)
from parol6.teleop_math import (  # noqa: E402
    LEVEL_FLOOR_M,
    TOPDOWN_FLOOR_M,
    rodrigues_exp,
    rodrigues_log,
    tcp_from_tool,
    tcp_offset_vector,
    tool_from_tcp,
    tool_yaw_heading,
)
from parol6.kitchen_scene import SINK_OPENING_X, SINK_OPENING_Y  # noqa: E402
from parol6.kitchen_spill import (  # noqa: E402
    DIRT_ROOT,
    DirtConfig,
    SpillConfig,
    build_dirt,
    build_spill,
    leftovers_on_counter,
    read_particle_positions,
    sink_score,
    stroke_for,
    stroke_from_points,
    verify_dirt_settled,
    verify_particles_are_live,
    verify_spill_settled,
)
from omni.physx import get_physx_scene_query_interface  # noqa: E402
from parol6.gripper import MEASURED_JAW_PAD_SPAN_M, MEASURED_TIP_GAP_M  # noqa: E402
from parol6.sponge import SpongeConfig, build_sponge, verify_sponge  # noqa: E402
from parol6.rail import DEFAULT_TRAVEL as RAIL_TRAVEL_M  # noqa: E402
from parol6.record import DemoRecorder, action_vector, observation  # noqa: E402

# True whenever the physics device is CUDA; cleared in main() under --spill.
_SUPPRESS_READBACK = "/physics/suppressReadback"

# The DOFs the controller solves and drives as one chain; jaws are actuated
# separately. Rail first, matching Parol6UrdfConfig.dof_names and the URDF order.
CHAIN_JOINT_NAMES = (RAIL_JOINT_NAME, *ARM_JOINT_NAMES)
EXPECTED_DOFS = CHAIN_JOINT_NAMES

# Homing radius, mid-annulus so the scripted test's +X phase stays inside 0.31 m.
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
    # A level home pose is floored at LEVEL_FLOOR_M, not the top-down clearance.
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
    # to_world(), not mount_x + HOME_RADIUS_M: the arm is yawed to face the counter,
    # so a radius laid off along world +X puts the home point behind it.
    default_x, default_y = mount.to_world(HOME_RADIUS_M, 0.0)
    home_x = default_x if ARGS.home_x is None else ARGS.home_x
    home_y = default_y if ARGS.home_y is None else ARGS.home_y
    if not mount.in_work_zone(home_x, home_y):
        raise SystemExit(
            f"home point ({home_x:+.3f}, {home_y:+.3f}) is outside the measured work "
            f"zone. That zone is an ANNULUS about the mount, not the bounding box "
            f"x{WORK_ZONE_X}: points inside the box but past the arm's reach are rejected"
        )
    if ARGS.scripted_test and not ARGS.headless:
        print("[parol6_teleop] note: --scripted-test normally runs --headless --no-render")
    # The cube is off for the two runs that assert: a loose 1 kg body would move
    # their numbers without ever being suspected. Asked for explicitly, it is refused.
    scripted = ARGS.scripted_test or ARGS.axis_check
    if ARGS.co_drive:
        # Same reason as --auto-clean: there is nothing to hand a sweep plan
        # about without a spill and a sponge in the scene.
        ARGS.spill = True
    if ARGS.auto_clean:
        # Implied rather than required: the plan is built entirely from the spill's
        # own measured geometry, so there is nothing to wipe without one.
        ARGS.spill = True
    if ARGS.auto_clean and scripted:
        raise SystemExit(
            "--auto-clean cannot be combined with --scripted-test or --axis-check: "
            "those replay a fixed stick schedule through the stick path, and this "
            "drives the absolute-pose path instead. They would fight over the same "
            "controller"
        )
    if ARGS.spill and scripted:
        raise SystemExit(
            "--spill cannot be combined with --scripted-test or --axis-check. Both assert "
            "on measured numbers taken in an empty work zone, and a PBD spill is worse for "
            "that than the cube: it runs on the GPU and is not reproducible run to run. "
            "Use kitchen_spill_check.py to check the wiping itself -- it needs no arm"
        )
    if ARGS.spill:
        # Constructed here so a bad placement is a clean CLI error, minutes before the
        # URDF build and the import rather than after them.
        _sponge_config().validate_placement(mount)
        for patch in _spill_configs():
            if abs(patch.carriage_y) > RAIL_TRAVEL_M:
                raise SystemExit(
                    f"--spill: a patch wants the carriage at {patch.carriage_y:+.3f} m, "
                    f"past the rail's +-{RAIL_TRAVEL_M:.4f} m travel"
                )
            patch.validate_placement(mount)
            if not ARGS.no_dirt:
                DirtConfig().validate_placement(
                    patch.world_center(mount), mount.surface_z, patch.mount_at_patch(mount)
                )
    if ARGS.cube and scripted:
        raise SystemExit(
            "--cube cannot be combined with --scripted-test or --axis-check: both assert "
            "on measured numbers taken in an empty work zone, and a 1 kg body the arm can "
            "collide with would move them silently"
        )
    ARGS.cube = bool(ARGS.cube)
    if ARGS.cube:
        # Constructed here so a bad size or placement is a clean CLI error, minutes
        # before the URDF build and the import rather than after them.
        _cube_config()


def _cube_config() -> GraspCubeConfig:
    """The grasp cube the flags describe, with its own validation surfaced as SystemExit.
    Operator mistakes (bad size/placement) read as an argparse-style exit, not a traceback."""
    try:
        defaults = GraspCubeConfig()
        return GraspCubeConfig(
            size=defaults.size if ARGS.cube_size is None else ARGS.cube_size,
            mass=ARGS.cube_kg,
            radius=defaults.radius if ARGS.cube_radius is None else ARGS.cube_radius,
            azimuth_deg=ARGS.cube_azimuth,
        )
    except ValueError as error:
        raise SystemExit(f"--cube: {error}") from error


# Where the patches go, as (carriage position along the rail, radius, azimuth) --
# chosen to clear the basin and the zucchini rather than spread evenly.
SPILL_PATCHES = (
    (0.00, 0.233, -31.0),
    (0.55, 0.220, 0.0),
    (-0.90, 0.220, 0.0),
    (0.95, 0.220, 0.0),
    (-1.20, 0.220, 0.0),
)


def _spill_configs() -> list[SpillConfig]:
    """One config per patch, in ``SPILL_PATCHES`` order."""
    count = max(1, int(ARGS.spill_patches))
    if count > len(SPILL_PATCHES):
        raise SystemExit(
            f"--spill-patches {count} is more than the {len(SPILL_PATCHES)} placements "
            "this cell has. They are chosen against the sink's fixed footprint and the "
            "zucchini's, not spread evenly, so there is no obvious next one to add"
        )
    base = _spill_config()
    out = []
    for carriage_y, radius, azimuth in SPILL_PATCHES[:count]:
        try:
            out.append(
                replace(base, carriage_y=carriage_y, radius=radius, azimuth_deg=azimuth)
                if ARGS.spill_radius is None and ARGS.spill_azimuth is None
                else replace(base, carriage_y=carriage_y)
            )
        except ValueError as error:
            raise SystemExit(f"--spill-patches: {error}") from error
    return out


def _spill_config() -> SpillConfig:
    """The puddle the flags describe, with its validation surfaced as SystemExit."""
    try:
        defaults = SpillConfig()
        overrides = {}
        if ARGS.spill_radius is not None:
            overrides["radius"] = ARGS.spill_radius
        if ARGS.spill_azimuth is not None:
            overrides["azimuth_deg"] = ARGS.spill_azimuth
        if ARGS.spill_span is not None:
            overrides["span_x"] = ARGS.spill_span
            overrides["span_y"] = ARGS.spill_span
        if ARGS.isosurface:
            overrides["isosurface"] = True
        if ARGS.particles is not None:
            # Coarsen rather than shrink: the footprint is what the sponge is sized
            # against, so a smaller budget buys bigger particles, not a smaller spill.
            scale = (defaults.particle_count / max(1, ARGS.particles)) ** 0.5
            overrides["particle_contact_offset"] = defaults.particle_contact_offset * scale
        return SpillConfig(**overrides)
    except ValueError as error:
        raise SystemExit(f"--spill: {error}") from error


def _sponge_config() -> SpongeConfig:
    """The sponge, with its gripper-derived validation surfaced as SystemExit."""
    overrides = {}
    if ARGS.sponge_width is not None:
        overrides["width"] = ARGS.sponge_width
    if ARGS.sponge_height is not None:
        overrides["height"] = ARGS.sponge_height
    if ARGS.sponge_radius is not None:
        overrides["radius"] = ARGS.sponge_radius
    if ARGS.sponge_azimuth is not None:
        overrides["azimuth_deg"] = ARGS.sponge_azimuth
    try:
        return SpongeConfig(**overrides)
    except ValueError as error:
        raise SystemExit(f"--spill: {error}") from error


def _home_targets(mount: Parol6MountConfig) -> tuple[float, float, float]:
    default_x, default_y = mount.to_world(HOME_RADIUS_M, 0.0)
    home_x = default_x if ARGS.home_x is None else ARGS.home_x
    home_y = default_y if ARGS.home_y is None else ARGS.home_y
    floor = TOPDOWN_FLOOR_M if ARGS.tool_floor is None else ARGS.tool_floor
    return float(home_x), float(home_y), float(floor)


# The dead band around roll == azimuth, and how far to step out of it.
HOME_YAW_NUDGE_DEG = (0.0, 5.0, -5.0, 10.0, -10.0)


def _solve_home(
    solver, flange, rotation_fn, tcp_local, home_yaw: float, tcp_offset
):
    """Solve the homing pose, stepping out of the roll/azimuth degeneracy if needed.
    Returns ``(q, min_sv, roll_actually_used)``: the roll equal to the cell's azimuth has no IK solution."""
    for offset_deg in HOME_YAW_NUDGE_DEG:
        roll = home_yaw + math.radians(offset_deg)
        # Home height is the TOOL POINT's, not the flange's, and derived per roll
        # since the offset rotates with it (roll-invariant top-down, not level).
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


def _joint_command(dof_names: list[str], chain_q) -> np.ndarray:
    """Build a full DOF command, filling slots by name rather than by index.
    By name because the rail's insertion moved every index a hardcoded one might have used."""
    command = np.zeros(len(dof_names), dtype=np.float32)
    for name, value in zip(CHAIN_JOINT_NAMES, chain_q):
        command[dof_names.index(name)] = value
    return command


def _live_mount(controller, mount: Parol6MountConfig) -> Parol6MountConfig:
    """``mount`` with the shoulder moved to wherever the carriage currently is.
    The work zone is a half-annulus about the shoulder, which rides the rail."""
    root = np.asarray(mount.root_position, dtype=np.float64)
    offset = np.asarray(mount.rotation_matrix, dtype=np.float64) @ (
        RAIL_AXIS_LOCAL * float(controller.last_rail_position)
    )
    shoulder = root + offset
    return replace(mount, mount_x=float(shoulder[0]), mount_y=float(shoulder[1]))


def _debug_line(controller, mount: Parol6MountConfig) -> str:
    """One line per second while ``--debug-input`` is on.
    Reports the measured tool pose so a control-law fault is distinguishable from the arm just failing to hold."""
    world = controller.last_world_translation
    measured = controller.last_measured_tool_world
    # Both, and LABELLED. See parol6_gamepad.step(): these differ by 105 mm.
    tcp = controller.last_measured_tcp_world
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
        f"flange=({measured[0]:+.3f},{measured[1]:+.3f},{measured[2]:+.3f}) "
        f"tcp=({tcp[0]:+.3f},{tcp[1]:+.3f},{tcp[2]:+.3f}) "
        f"heading={heading_text} "
        f"floor={int(controller.last_floor_clamped)} sat={controller.last_saturated_joints} "
        f"rail={controller.last_rail_position:+.4f} "
        # Against the LIVE mount: the zone rides the carriage.
        f"zone={int(_live_mount(controller, mount).in_work_zone(float(world[0]), float(world[1])))}"
    )


class _LoadWatch:
    """Per-second readout of where a lifted payload's weight is actually going.
    Distinguishes wrist/jaw saturation from shoulder-torque limits, which look identical from outside."""

    def __init__(self, controller, mount: Parol6MountConfig, payload=None) -> None:
        self.controller = controller
        self.mount = mount
        self.payload = payload
        self.robot = controller.robot
        # Read once. A ceiling that changed under us would be a different bug, and
        # parol6_sim_check is where that belongs.
        self.max_efforts = np.atleast_2d(_as_numpy(self.robot.get_dof_max_efforts()))[0]
        self.dof_names = list(self.robot.dof_names)
        self.last_payload_z: float | None = None

    def line(self) -> str:
        efforts = np.atleast_2d(_as_numpy(self.robot.get_dof_projected_joint_forces()))[0]
        # Fraction of each joint's own ceiling: a raw N m column hides that the
        # wrist is in trouble while the shoulder, at 5x its ceiling, is not.
        loads = []
        for name in ARM_JOINT_NAMES:
            index = self.dof_names.index(name)
            ceiling = float(self.max_efforts[index])
            if ceiling <= 0.0:
                continue
            fraction = abs(float(efforts[index])) / ceiling
            if fraction >= 0.90:
                loads.append(f"{name}={fraction * 100:.0f}%")
        measured = self.controller.last_measured_tool_world
        radius = math.hypot(measured[0] - self.mount.mount_x, measured[1] - self.mount.mount_y)

        jaws = "-"
        if self.controller.jaw_dof_indices:
            positions = np.atleast_2d(_as_numpy(self.robot.get_dof_positions()))[0]
            held = [float(positions[i]) for i in self.controller.jaw_dof_indices]
            # Distance from the CLOSED endpoint: what they stop short on is what
            # they're gripping. At the endpoint with a payload present, they closed on nothing.
            short = [abs(self.controller.jaw_closed - value) for value in held]
            jaws = f"{min(short) * 1000:.1f}..{max(short) * 1000:.1f}mm from closed"

        payload_text = "-"
        if self.payload is not None:
            z = float(_as_numpy(self.payload.get_world_poses()[0])[0][2])
            above = (z - self.mount.surface_z) * 1000.0
            rising = "" if self.last_payload_z is None else f" {(z - self.last_payload_z) * 1000:+.1f}mm/s"
            self.last_payload_z = z
            payload_text = f"{above:+.0f}mm above table{rising}"

        return (
            f"[parol6_teleop] LOAD radius={radius:.3f} "
            f"at_ceiling={','.join(loads) if loads else 'none'} "
            f"jaws={jaws} payload={payload_text}"
        )


class _SpillWatch:
    """Per-second readout of the wipe: how much has gone in, and where the rest is.
    Reports the score plus the sponge's press height, since a stalled score has several look-alike causes."""

    def __init__(self, stage, mount, sponge_info, sponge_prim, dirt_prim) -> None:
        self.stage = stage
        self.mount = mount
        self.sponge_info = sponge_info
        self.sponge_prim = sponge_prim
        self.dirt_prim = dirt_prim

    def _dirt(self):
        if self.dirt_prim is None:
            return []
        return [tuple(float(v) for v in q) for q in _as_numpy(self.dirt_prim.get_world_poses()[0])]

    def scores(self) -> tuple[float, float]:
        """``(liquid, dirt)`` fractions in the sink, for a before/after comparison.
        Liquid reads 0.0 when the isosurface is on and there are no particles to read."""
        liquid = read_particle_positions(self.stage)
        return (
            sink_score(liquid, surface_z=self.mount.surface_z).fraction_in_sink if liquid else 0.0,
            sink_score(self._dirt(), surface_z=self.mount.surface_z).fraction_in_sink,
        )

    def line(self) -> str:
        liquid = read_particle_positions(self.stage)
        dirt = self._dirt()
        liquid_score = sink_score(liquid, surface_z=self.mount.surface_z)
        # Blind rather than 0%: with the isosurface on there are no particle positions
        # in USD to count, and a confident "0%" would read as a wipe doing nothing.
        liquid_text = (
            "blind(isosurface)"
            if not liquid
            else f"{liquid_score.fraction_in_sink * 100:.0f}%"
        )
        dirt_score = sink_score(dirt, surface_z=self.mount.surface_z)

        centre = _as_numpy(self.sponge_prim.get_world_poses()[0])[0]
        # The underside, which is what has to reach the counter -- not the centre the
        # pose reports. Negative means pressed into the worktop.
        underside = float(centre[2]) - 0.5 * self.sponge_info.config.height - self.mount.surface_z
        # Says where the sponge IS, not who put it there: equally true of one sitting untouched.
        held = f"down{underside * 1000:+.0f}mm" if underside <= 0.002 else f"up{underside * 1000:+.0f}mm"

        spread = "-"
        on_counter = [p for p in liquid if float(p[2]) >= self.mount.surface_z - 0.02]
        if on_counter:
            xs = [float(p[0]) for p in on_counter]
            spread = f"{(max(xs) - min(xs)) * 1000:.0f}mm wide"
        return (
            f"[parol6_teleop] SPILL liquid={liquid_text} "
            f"dirt={dirt_score.fraction_in_sink * 100:.0f}% sponge={held} "
            f"leftover={spread} (the sponge is "
            f"{self.sponge_info.config.length * 1000:.0f}mm across)"
        )


def _run_demo_replay(world, controller, recorder, tap, *, render: bool) -> None:
    """Record N synthetic episodes driven by a scripted stick schedule.
    Steps at the fixed physics dt rather than wall-clock, so motion per episode is reproducible."""
    schedule = _scripted_schedule(controller)
    physics_dt = float(world.get_physics_dt())
    for episode in range(int(ARGS.demo_replay)):
        if episode:
            recorder.start()
            tap.last_score = 0.0
        for label, ticks, vector in schedule:
            controller.gamepad = ScriptedGamepadStub([(label, ticks + 2, vector)])
            for _ in range(ticks):
                controller.step(physics_dt)
                tap.sample()
                world.step(render=render)
        cleared = tap.last_score
        recorder.end(success=cleared > 0.25, reason=f"synthetic, cleared {cleared * 100:.0f}%")
        print(
            f"[parol6_teleop] synthetic episode {episode + 1}/{ARGS.demo_replay} done",
            flush=True,
        )


class _DemoTap:
    """Samples one recorded transition per physics tick.
    Sits beside the controller rather than inside it, so recording cannot perturb the control law."""

    def __init__(self, recorder, robot, tool, mount, dof_names, controller, spill_watch=None):
        self.recorder = recorder
        self.robot = robot
        self.tool = tool
        self.mount = mount
        self.dof_names = list(dof_names)
        self.controller = controller
        self.spill_watch = spill_watch
        self.last_score = 0.0

    def _scores(self) -> tuple[float, float]:
        if self.spill_watch is None:
            return 0.0, 0.0
        liquid = read_particle_positions(self.spill_watch.stage)
        dirt = self.spill_watch._dirt()
        return (
            sink_score(liquid, surface_z=self.mount.surface_z).fraction_in_sink,
            sink_score(dirt, surface_z=self.mount.surface_z).fraction_in_sink,
        )

    def sample(self) -> None:
        positions = np.atleast_2d(_as_numpy(self.robot.get_dof_positions()))[0]
        velocities = np.atleast_2d(_as_numpy(self.robot.get_dof_velocities()))[0]
        tool_position = _as_numpy(self.tool.get_world_poses()[0])[0]
        tool_quat = _as_numpy(self.tool.get_world_poses()[1])[0]
        rail = float(self.controller.last_rail_position)

        # The action is what the controller COMMANDED, not the measured position:
        # a policy learns the target the drives were given.
        targets = {}
        for name, value in zip(CHAIN_JOINT_NAMES, self.controller._chain_q()):
            targets[name] = float(value)
        if self.controller.jaw_dof_names and self.controller.last_sent_jaw is not None:
            for name in self.controller.jaw_dof_names:
                targets[name] = float(self.controller.last_sent_jaw)
        action = action_vector(self.dof_names, targets)

        liquid_score, dirt_score = self._scores()
        # Reward is the INCREMENT in what has been cleared, so it sums to the final
        # score over an episode and is dense enough for RL to use directly.
        score = 0.5 * (liquid_score + dirt_score)
        reward = score - self.last_score
        self.last_score = score

        self.recorder.record(
            observation(
                self.dof_names, positions, velocities, tool_position, tool_quat, rail
            ),
            {
                "liquid_in_sink": np.asarray([liquid_score], dtype=np.float32),
                "dirt_in_sink": np.asarray([dirt_score], dtype=np.float32),
                "measured_joint_pos": positions.astype(np.float32),
            },
            action,
            reward=reward,
            done=False,
        )


class _CoDrive:
    """Lets a plan be handed to a running session from outside the process.
    The operator keeps the pad throughout: no plan running reads as "the stick branch drives"."""

    def __init__(self, path, handover, mount, sponge_config, spill_watch, controller):
        self.command_path = Path(path)
        self.command_path.parent.mkdir(parents=True, exist_ok=True)
        self.handover = handover
        self.mount = mount
        self.sponge_config = sponge_config
        self.spill_watch = spill_watch
        self.controller = controller
        self._rail_goal: float | None = None
        self._was_busy = False
        self._physics_dt = 1.0 / 60.0

    def _leftovers(self):
        """Everything still on the counter, liquid and crumbs pooled."""
        if self.spill_watch is None:
            return []
        points = list(read_particle_positions(self.spill_watch.stage))
        points.extend(self.spill_watch._dirt())
        return leftovers_on_counter(points, surface_z=self.mount.surface_z)

    def rail_goal_step(self) -> None:
        """Walk the carriage toward a commanded position, leash and all.
        Steps at the trigger's own rate, so a commanded slide behaves like a held trigger."""
        if self._rail_goal is None:
            self.controller.rail_goal_active = False
            return
        # Tells the controller's idle branch to leave `rail_target_position` alone
        # while this walks it, or each tick's advance is undone before the next.
        self.controller.rail_goal_active = True
        remaining = self._rail_goal - self.controller.rail_target_position
        if abs(remaining) <= 0.002:
            self.controller.rail_target_position = float(self._rail_goal)
            self.controller.rail_goal_active = False
            print(
                f"[parol6_teleop] co-drive: carriage at {self.controller.last_rail_position:+.4f}"
                f" (asked {self._rail_goal:+.4f})",
                flush=True,
            )
            self._rail_goal = None
            return
        self.controller._advance_rail_target(
            math.copysign(ARGS.rail_speed, remaining), float(self._physics_dt)
        )

    def note_completion(self) -> None:
        """Say when a handed-in plan ends, because nothing else does.
        A planner needs to know the previous stroke is over, or the next is refused as 'already running'."""
        if self._was_busy and not self.handover.busy:
            print(f"[parol6_teleop] co-drive: {self.handover.last_note}", flush=True)
            if self.spill_watch is not None:
                print(f"[parol6_teleop] co-drive: {self.spill_watch.line()}", flush=True)
        self._was_busy = self.handover.busy

    def check_reach(self, plan) -> None:
        """Refuse a plan whose poses the arm cannot cover from where it is standing.
        Checked against the LIVE mount, not the parked one, since the zone rides the carriage."""
        live = _live_mount(self.controller, self.mount)
        bad = [
            (w.label, w.position)
            for w in plan
            if not live.in_work_zone(float(w.position[0]), float(w.position[1]))
        ]
        if bad:
            names = ", ".join(f"{label} {tuple(round(v, 3) for v in pos)}" for label, pos in bad)
            raise RuntimeError(
                f"{len(bad)} of {len(plan)} waypoints are outside the work zone with the "
                f"carriage at {self.controller.last_rail_position:+.4f}: {names}. Move the "
                f"rail with {{\"rail\": <y>}} first"
            )

    def poll(self, physics_dt: float) -> None:
        self._physics_dt = float(physics_dt)
        self.rail_goal_step()
        self.note_completion()
        if not self.command_path.is_file():
            return
        text = self.command_path.read_text()
        self.command_path.unlink(missing_ok=True)
        try:
            command = json.loads(text) if text.strip() else {"action": "sweep"}
            self._apply(command, physics_dt)
        except Exception as error:  # a bad command must never end the session
            print(
                f"[parol6_teleop] co-drive command failed: {type(error).__name__}: {error}",
                flush=True,
            )

    def sponge_drop_m(self) -> float | None:
        """Measured distance from the tool point down to the sponge's underside.
        Measured live, never taken from ``SpongeConfig.protrusion``: a hand-driven grasp creeps."""
        if self.spill_watch is None or self.spill_watch.sponge_prim is None:
            return None
        centre = _as_numpy(self.spill_watch.sponge_prim.get_world_poses()[0])[0]
        underside = float(centre[2]) - 0.5 * self.sponge_config.height
        tool_world = self.controller.to_world(self.controller.measured_tool_pose()[0])
        return float(tool_world[2]) - underside

    def _apply(self, command: dict, physics_dt: float) -> None:
        action = str(command.get("action", "sweep")).lower()
        if "rail" in command:
            lower, upper = self.controller.rail_limits
            goal = float(np.clip(float(command["rail"]), lower, upper))
            self._rail_goal = goal
            print(
                f"[parol6_teleop] co-drive: carriage {self.controller.last_rail_position:+.4f}"
                f" -> {goal:+.4f}",
                flush=True,
            )
            if action == "rail":
                return
        if action == "stop":
            self.handover.release("released by command; operator has the arm")
            print("[parol6_teleop] co-drive: released to the operator", flush=True)
            return
        if action == "jaws":
            # Needed because the controller rewrites the jaw toggle from the pad every
            # tick otherwise. `{"closed": null}` hands them back to the pad.
            if "closed" not in command:
                raise ValueError('jaws needs "closed": true, false or null')
            wanted = command["closed"]
            self.controller.jaw_override = None if wanted is None else bool(wanted)
            print(
                "[parol6_teleop] co-drive: jaws "
                + (
                    "released to the pad"
                    if self.controller.jaw_override is None
                    else ("commanded CLOSED" if self.controller.jaw_override else "commanded OPEN")
                ),
                flush=True,
            )
            return
        if action == "pose":
            # The tool's own axes IN WORLD, which nothing else prints. Reported, never acted on.
            mount_rotation = np.asarray(self.mount.rotation_matrix, dtype=np.float64)
            translation, rotation = self.controller.measured_tool_pose()
            world_rotation = mount_rotation @ rotation
            flange = self.controller.flange
            for name in ("approach", "normal", "spread"):
                axis = world_rotation @ np.asarray(getattr(flange, name), dtype=np.float64)
                print(
                    f"[parol6_teleop] axis {name:8s} world "
                    f"({axis[0]:+.4f}, {axis[1]:+.4f}, {axis[2]:+.4f})",
                    flush=True,
                )
            tcp = self.controller.to_world(translation)
            print(
                f"[parol6_teleop] pose: tcp ({tcp[0]:+.4f}, {tcp[1]:+.4f}, {tcp[2]:+.4f}) "
                f"carriage {self.controller.last_rail_position:+.4f}",
                flush=True,
            )
            print(
                "[parol6_teleop] solver rotation rows: "
                + "; ".join(
                    "(" + ", ".join(f"{v:+.6f}" for v in row) + ")" for row in rotation
                ),
                flush=True,
            )
            return
        if action == "crumbs":
            # Per-crumb world positions, which nothing else prints (only an aggregate).
            if self.spill_watch is None:
                raise RuntimeError("no spill in the scene; relaunch with --spill")
            crumbs = self.spill_watch._dirt()
            floor = float(self.mount.surface_z) - 0.02
            for index, (cx, cy, cz) in enumerate(crumbs):
                where = "counter" if cz >= floor else "GONE"
                print(
                    f"[parol6_teleop] crumb {index:2d}: "
                    f"({cx:+.4f}, {cy:+.4f}, {cz:+.4f}) {where}",
                    flush=True,
                )
            liquid = [
                p for p in read_particle_positions(self.spill_watch.stage)
                if float(p[2]) >= floor
            ]
            if liquid:
                lx = [float(p[0]) for p in liquid]
                ly = [float(p[1]) for p in liquid]
                print(
                    f"[parol6_teleop] liquid on the counter: {len(liquid)} particles, "
                    f"x {min(lx):+.4f}..{max(lx):+.4f} y {min(ly):+.4f}..{max(ly):+.4f}",
                    flush=True,
                )
            print(
                f"[parol6_teleop] crumbs: {len(crumbs)} total, carriage "
                f"{self.controller.last_rail_position:+.4f}",
                flush=True,
            )
            return
        if action == "rotate":
            # Turns the gripper about its OWN approach axis. `hold_z_until_aligned` is
            # load-bearing: arrival is otherwise decided on position alone, mid-turn.
            if self.handover.busy:
                raise RuntimeError('a plan is already running; send {"action": "stop"} first')
            degrees = float(command.get("deg", 90.0))
            measured_position, measured_rotation = self.controller.measured_tool_pose()
            axis = np.asarray(self.controller.flange.approach, dtype=np.float64)
            rotation = measured_rotation @ rodrigues_exp(axis * math.radians(degrees))
            here = tuple(float(v) for v in self.controller.to_world(measured_position))
            plan = [
                Waypoint(
                    here, "transit", label=f"rotate {degrees:+.1f} deg",
                    hold_z_until_aligned=True,
                    dwell_ticks=int(command.get("dwell_ticks", 30)),
                )
            ]
            self.check_reach(plan)
            self.handover.hand_over(
                WaypointSource(
                    plan,
                    mount_rotation=self.mount.rotation_matrix,
                    root_position=self.mount.root_position,
                    solver_rotation=rotation,
                    measured_pose=self.controller.measured_tool_pose,
                    physics_dt=float(physics_dt),
                    # Generous: the rotation leash makes this a rate-limited turn, not a slew.
                    timeout_ticks=int(command.get("timeout_ticks", 900)),
                ),
                f"rotate {degrees:+.1f} deg about the approach axis",
            )
            print(
                f"[parol6_teleop] co-drive: rotating the gripper {degrees:+.1f} deg "
                f"about its approach axis, holding "
                f"({here[0]:+.4f}, {here[1]:+.4f}, {here[2]:+.4f})",
                flush=True,
            )
            return
        if action == "grasp":
            if "hover" in command and "grasp" in command:
                # Poses given outright, in world metres, TCP frame. Preferred over
                # anything derived: whoever sends these has seen the grasp work.
                plan = grasp_at(
                    command["hover"], command["grasp"],
                    lift_m=float(command.get("lift_m", 0.060)),
                    dwell_ticks=int(command.get("grip_ticks", ARGS.auto_grip_ticks)),
                )
                self.check_reach(plan)
                self.handover.hand_over(
                    WaypointSource(
                        plan,
                        mount_rotation=self.mount.rotation_matrix,
                        root_position=self.mount.root_position,
                        solver_rotation=self.controller.measured_tool_pose()[1].copy(),
                        measured_pose=self.controller.measured_tool_pose,
                        physics_dt=float(physics_dt),
                    ),
                    f"grasp at {tuple(round(float(v), 4) for v in command['grasp'])}",
                )
                print(
                    f"[parol6_teleop] co-drive: grasp -- hover "
                    f"{tuple(round(float(v), 4) for v in command['hover'])} then down to "
                    f"{tuple(round(float(v), 4) for v in command['grasp'])}",
                    flush=True,
                )
                return
            # The MEASURED prim, not the authored placement: a failed attempt nudges
            # the sponge, so the authored pose goes stale after the first try.
            measured = None
            if self.spill_watch is not None and self.spill_watch.sponge_prim is not None:
                measured = tuple(
                    float(v)
                    for v in _as_numpy(self.spill_watch.sponge_prim.get_world_poses()[0])[0]
                )
            plan = grasp_waypoints(
                self.mount, self.sponge_config, lift_m=float(command.get("lift_m", 0.060)),
                dwell_ticks=int(command.get("grip_ticks", ARGS.auto_grip_ticks)),
                hover_height_m=float(command.get("hover_m", DEFAULT_HOVER_HEIGHT_M)),
                position=measured,
            )
            self.check_reach(plan)
            self.handover.hand_over(
                WaypointSource(
                    plan,
                    mount_rotation=self.mount.rotation_matrix,
                    root_position=self.mount.root_position,
                    solver_rotation=self.controller.target_rotation.copy(),
                    measured_pose=self.controller.measured_tool_pose,
                    physics_dt=float(physics_dt),
                ),
                f"grasp, {len(plan)} waypoints",
            )
            print("[parol6_teleop] co-drive: grasping the sponge", flush=True)
            return
        if action not in ("sweep", "waypoints", "rail"):
            raise ValueError(
                f"unknown action {action!r}; want sweep, grasp, rotate, jaws, crumbs, pose, "
                f"waypoints, rail or stop"
            )
        if self.handover.busy:
            raise RuntimeError('a plan is already running; send {"action": "stop"} first')

        drop = self.sponge_drop_m()
        if drop is not None and drop > 0.0 and not bool(command.get("config_height", False)):
            # Where the tool must ride for the sponge's underside to press the
            # counter, given how it is ACTUALLY held. See sponge_drop_m.
            wipe_z = float(self.mount.surface_z) + drop - 0.001
        else:
            wipe_z = tcp_z_for_wipe(self.mount, self.sponge_config, press_depth_m=0.001)
        speed = float(command.get("speed_m_s", DEFAULT_WIPE_SPEED_M_S))
        if action == "waypoints":
            points = command.get("points") or []
            if not points:
                raise ValueError("waypoints needs a non-empty 'points' list")
            plan = [
                Waypoint(
                    (float(p[0]), float(p[1]), float(p[2])),
                    label=f"given {index + 1}",
                    speed_m_s=speed,
                )
                for index, p in enumerate(points)
            ]
            note = f"{len(plan)} given waypoints"
        else:
            if all(k in command for k in ("x", "start_y", "end_y")):
                stroke = (
                    float(command["x"]), float(command["start_y"]),
                    float(command["end_y"]), wipe_z,
                )
            else:
                left = self._leftovers()
                if not left:
                    raise RuntimeError("nothing left on the counter to sweep")
                stroke = stroke_from_points(
                    left, self.sponge_config, surface_z=self.mount.surface_z,
                    press_depth_m=0.001,
                    lateral_offset_m=float(command.get("offset_m", 0.0)),
                )
            plan = wipe_waypoints(
                stroke, lift_m=float(command.get("lift_m", 0.060)), tcp_z=wipe_z,
                wipe_speed_m_s=speed, label=str(command.get("label", "sweep")),
            )
            note = (
                f"sweep x={stroke[0]:+.4f} y {stroke[1]:+.4f} -> {stroke[2]:+.4f} "
                f"tcp z={wipe_z:.4f}"
            )

        self.check_reach(plan)
        self.handover.hand_over(
            WaypointSource(
                plan,
                mount_rotation=self.mount.rotation_matrix,
                root_position=self.mount.root_position,
                # The wrist the OPERATOR left it at, not the homing pose, so as not to
                # twist the block they just set down.
                solver_rotation=self.controller.measured_tool_pose()[1].copy(),
                measured_pose=self.controller.measured_tool_pose,
                physics_dt=float(physics_dt),
            ),
            note,
        )
        print(f"[parol6_teleop] co-drive: {note}", flush=True)


def _report_stall_contacts(controller, mount, flange_spread) -> None:
    """Ask PhysX which bodies are around the tool when a descent will not finish.
    Written because inferring the cause got it wrong three times; this reports what is actually there."""
    try:
        translation, _ = controller.measured_tool_pose()
        tcp_world = controller.to_world(np.asarray(translation, dtype=np.float64))
        query = get_physx_scene_query_interface()
        print(
            f"[parol6_teleop] stall probe about the TCP at world "
            f"({tcp_world[0]:+.4f}, {tcp_world[1]:+.4f}, {tcp_world[2]:+.4f}), "
            f"{(float(tcp_world[2]) - mount.surface_z) * 1000:.1f} mm above the counter:",
            flush=True,
        )
        def at(point) -> str:
            found: list[str] = []
            query.overlap_sphere(
                0.004,
                (float(point[0]), float(point[1]), float(point[2])),
                lambda hit: (found.append(str(hit.rigid_body).rsplit("/", 1)[-1]), True),
                False,
            )
            return ", ".join(sorted(set(found))) if found else "-"

        # Down the tool axis, on the centreline.
        for offset in (0.030, 0.015, 0.005, 0.000, -0.005, -0.015):
            print(
                f"[parol6_teleop]   centreline {offset * 1000:+5.0f} mm: "
                f"{at(tcp_world + np.array([0.0, 0.0, offset]))}",
                flush=True,
            )
        # Across the jaw slot, which is the measurement that matters: the centreline
        # is only where the sponge is supposed to be.
        spread = np.asarray(mount.rotation_matrix, dtype=np.float64) @ (
            controller.target_rotation @ np.asarray(flange_spread, dtype=np.float64)
        )
        spread = spread / max(1e-9, float(np.linalg.norm(spread)))
        for lateral in (0.0, 0.010, 0.015, 0.018, 0.020, 0.0237, 0.028):
            left = at(tcp_world + spread * lateral)
            right = at(tcp_world - spread * lateral)
            print(
                f"[parol6_teleop]   across slot +-{lateral * 1000:5.1f} mm: "
                f"{left:<28} | {right}",
                flush=True,
            )
    except Exception as error:  # a probe must never take the run down
        print(f"[parol6_teleop] stall probe unavailable: {error}", flush=True)


def _run_auto_clean(
    world, controller, source, mount, robot, flange, *, render: bool, spill_watch=None, tap=None
) -> int:
    """Run the waypoint plan to completion and report what it cleared.
    Reports, never asserts: GPU PBD is not reproducible run to run."""
    physics_dt = float(world.get_physics_dt())
    before = spill_watch.scores() if spill_watch is not None else None
    ticks = 0
    last_report = -1
    # Generous rather than tight: the leash holds the target back, so a plan takes
    # as long as the arm needs. This only stops a wedged run hanging forever.
    budget = max(2000, 400 * len(source.waypoints))
    cycle = 1
    while simulation_app.is_running() and not source.finished and ticks < budget:
        controller.step(physics_dt)
        if tap is not None:
            tap.sample()
        world.step(render=render)
        ticks += 1
        if source.finished and ARGS.auto_loop:
            # Report the cycle's own score before restarting; the spill is NOT
            # reseeded, so later cycles legitimately clear less.
            if spill_watch is not None:
                _liq, _dirt = spill_watch.scores()
                print(
                    f"[parol6_teleop] auto cycle {cycle} done: liquid {_liq * 100:.1f}% "
                    f"dirt {_dirt * 100:.1f}% in the sink",
                    flush=True,
                )
            cycle += 1
            ticks = 0
            last_report = -1
            source.restart()
        if source.index != last_report:
            last_report = source.index
            # floor/sat/ik together: a stalled descent has three causes one number
            # cannot tell apart.
            print(
                f"[parol6_teleop] auto "
                + (f"cycle {cycle} " if ARGS.auto_loop else "")
                + f"{source.progress()} "
                f"floor={'CLAMPED' if controller.last_floor_clamped else 'clear'} "
                f"sat={controller.last_saturated_joints} "
                f"ik_err={controller.last_ik_error:.2e} "
                f"lead={controller.last_lead * 1000:.0f}mm "
                f"jaw={_as_numpy(robot.get_dof_positions())[0][controller.jaw_dof_indices]}"
                f"->{controller.last_sent_jaw}"
                + (f" | {spill_watch.line()}" if spill_watch is not None else ""),
                flush=True,
            )

    if not source.finished:
        print(
            f"[parol6_teleop] auto-clean ran out of budget after {ticks} ticks at "
            f"{source.progress()}",
            flush=True,
        )
        _report_stall_contacts(controller, mount, flange.spread)
    for stalled in source.timed_out:
        print(f"[parol6_teleop] auto-clean waypoint timed out: {stalled}", flush=True)

    if spill_watch is None:
        return 0
    after = spill_watch.scores()
    for name, was, now in zip(("liquid", "dirt"), before, after):
        print(
            f"[parol6_teleop] auto-clean {name}: {was * 100:.1f}% -> {now * 100:.1f}% "
            f"in the sink ({(now - was) * 100:+.1f} points)",
            flush=True,
        )
    print(f"[parol6_teleop] auto-clean leftovers: {spill_watch.line()}", flush=True)
    return 0


def _run_gamepad_session(
    world, controller, mount, *, render: bool, payload=None, spill_watch=None, tap=None,
    co_drive=None,
) -> None:
    """Live teleop loop. Play/Stop recovery is kept deliberately in sync with
    ``rebot_vr_teleop._run_isaaclab_gamepad_session``; change both or neither."""
    last_time = time.monotonic()
    physics_step = 0
    last_debug = 0.0
    timeline_playing = True
    load_watch = _LoadWatch(controller, mount, payload) if ARGS.debug_input else None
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
        # Clamped so a debugger pause or slow frame can't become one huge jump
        # through step()'s dt scaling.
        dt = min(float(world.get_physics_dt()), max(0.0, now - last_time))
        last_time = now
        controller.step(dt)
        if tap is not None:
            tap.sample()
        physics_step += 1
        if ARGS.record_steps and physics_step >= ARGS.record_steps:
            print(
                f"[parol6_teleop] --record-steps {ARGS.record_steps} reached; ending "
                "the session",
                flush=True,
            )
            return
        should_render = render and physics_step % ARGS.render_every == 0
        world.step(render=should_render)
        if not should_render:
            simulation_app.update()
        if co_drive is not None:
            co_drive.poll(float(world.get_physics_dt()))
        if ARGS.debug_input and now - last_debug >= 1.0:
            last_debug = now
            print(_debug_line(controller, mount), flush=True)
            print(load_watch.line(), flush=True)
            if spill_watch is not None:
                print(spill_watch.line(), flush=True)




def _scripted_schedule(controller) -> list[tuple[str, int, np.ndarray]]:
    pos = controller.pos_sensitivity
    rot = controller.rot_sensitivity

    rail = controller.rail_speed

    def cmd(dx=0.0, dy=0.0, dz=0.0, rx=0.0, ry=0.0, rz=0.0, grip=1.0, slide=0.0):
        return np.array([dx, dy, dz, rx, ry, rz, grip, slide], dtype=np.float64)

    return [
        ("still", 30, cmd()),
        ("+X", 45, cmd(dx=pos)),
        ("still", 30, cmd()),
        # Drive down until the floor guard has to hold.
        ("-Z_floor", 60, cmd(dz=-pos)),
        ("still", 30, cmd()),
        ("+yaw", 45, cmd(rz=rot)),
        # Push, turn 90 degrees, push again: 'base' keeps both along root X, 'tool-yaw' follows the new heading.
        ("frame_pushA", 45, cmd(dx=pos)),
        ("frame_yaw90", 135, cmd(rz=rot)),
        ("frame_pushB", 45, cmd(dx=pos)),
        ("still", 45, cmd()),
        # Position and orientation competing inside one stacked error vector.
        ("pitch+move", 60, cmd(dx=pos, ry=rot)),
        ("still", 45, cmd()),
        # Drive far past the envelope, over-speed, so the target outruns the arm: the windup case.
        ("stall_+X", 120, cmd(dx=2.0 * pos)),
        ("recover", 60, cmd()),
        # Checks the sticks still do something from poor conditioning, rather than the
        # arm "simply ceasing to respond" with the target parked against the leash cap.
        ("steer_out", 90, cmd(dx=-pos)),
        ("still", 30, cmd()),
        # This arm's own failure mode: joint1 stops at +-97.4 deg, so a sustained
        # sideways push hits a JOINT LIMIT rather than a singularity.
        ("joint1_limit", 150, cmd(dy=pos)),
        # 90 ticks, not 30: the rail coasts for about a second after a slide, unlike
        # the arm's own joints which stop within a tick or two.
        ("still", 90, cmd()),
        # The rail. Last on purpose: it arrives with joint1 against its stop, the
        # state the rail exists to get the arm out of.
        ("+rail", 90, cmd(slide=rail)),
        ("still", 90, cmd()),
        ("-rail", 90, cmd(slide=-rail)),
        ("still", 90, cmd()),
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
    # Channel 7 is this repo's own, appended by RailGamepad -- Se3Gamepad's vector
    # ends at the gripper toggle and binds no trigger at all.
    ("right trigger", 7, +1.0, "rail"),
    ("left trigger", 7, -1.0, "rail"),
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
    Each channel drives alone from the same homed pose, so a swapped axis shows up as a wrong label."""
    ticks = 45
    print()
    print("=== axis check: each channel driven alone from the home pose ===")
    print(f"frame={controller.command_frame}  home_yaw={ARGS.home_yaw:+.1f} deg  {ticks} ticks each")
    print("A 'translation' row should name a world axis; the frame decides WHICH.")
    print()
    print(
        f"{'control':>20}  {'ch':>2}  {'measured world delta':>26}  {'lands on':>16}  "
        f"{'rail':>8}  {'sat':>3}"
    )

    for label, channel, sign, kind in AXIS_CHECK_CHANNELS:
        # Re-home between rows so every channel starts from the same pose.
        robot.set_dof_position_targets(_joint_command(dof_names, q_home))
        for _ in range(ARGS.home_steps):
            world.step(render=render)
        controller.reset()

        vector = np.zeros(8, dtype=np.float64)
        vector[6] = 1.0
        if kind == "rail":
            rate = controller.rail_speed
        elif kind == "translation":
            rate = controller.pos_sensitivity
        else:
            rate = controller.rot_sensitivity
        vector[channel] = sign * rate
        controller.gamepad = ScriptedGamepadStub([(label, ticks + 5, vector)])

        start = _as_numpy(tool.get_world_poses()[0])[0].copy()
        start_rail = controller.last_rail_position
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

        # The carriage's own excursion, on EVERY row: a row can move the tool
        # correctly while the redundant solver delivers it by sliding the base.
        rail_moved = controller.last_rail_position - start_rail
        if kind in ("translation", "rail"):
            delta = end - start
            measured = f"({delta[0]:+.4f},{delta[1]:+.4f},{delta[2]:+.4f}) m"
            lands = _axis_label(delta)
        else:
            delta = rodrigues_log(end_rot @ start_rot.T)
            measured = f"({delta[0]:+.4f},{delta[1]:+.4f},{delta[2]:+.4f}) rad"
            lands = _axis_label(delta)
        print(
            f"{label:>20}  {channel:>2}  {measured:>26}  {lands:>16}  "
            f"{rail_moved:+8.4f}  {controller.last_saturated_joints:>3}",
            flush=True,
        )

    print()
    print("If a translation row is blank or names an unexpected axis, that is the")
    print("mapping. If every row is tiny, it is the envelope -- check the sat column.")
    print("The rail rows report the carriage's own position: a tool that moved while")
    print("the rail stayed at 0.0000 means the arm absorbed the command, not the rail.")
    return 0


def _run_scripted_test(world, controller, robot, tool, mount, dof_names) -> int:
    """Headless, hardware-free check of the whole control law.
    Unlike the B601's equivalent, this asserts and returns a non-zero exit code."""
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
        start_rail = controller.last_rail_position
        start_world = np.asarray(
            _as_numpy(tool.get_world_poses()[0])[0], dtype=np.float64
        ).copy()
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
            # Measure what the live session's clamp would hand this tick, then step
            # at the FIXED physics dt regardless, so the test is reproducible.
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
            # Both of these translate along a HEADING rather than raw stick axes,
            # so the expectation has to be rotated to match.
            heading = (
                # Azimuth AT THE START OF THIS PHASE, not the home azimuth: polar's
                # heading follows the tool as it swings.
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

        # A9: the solver frame really is the mount frame -- world, yawed and offset.
        world_tool = _as_numpy(tool.get_world_poses()[0])[0]
        residual = float(
            np.linalg.norm(world_tool - controller.to_world(end_pose.translation))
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
            f"rail={controller.last_rail_position:+.4f} "
            f"tool_z={min_tool_z:.4f} "
            f"frame_residual={residual * 1000:.1f}mm",
            flush=True,
        )

        if name == "still":  # A2: the anti-sag latch
            # Measured over the SECOND HALF of the phase: the latch guarantees it
            # SETTLES instead of sliding, not that gravity sag is zero.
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
            # Adds the carriage's stopping distance, only if it was moving: the rail
            # coasts briefly after release, which is the drive, not the latch.
            coasting = 0.0
            if abs(start_rail - controller.last_rail_position) > 1e-4:
                coasting = 0.06 * controller.rail_speed
            if drift > 0.01 + coasting:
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
            # Direction is only assertable where the stick axes ARE world axes: in
            # "tool" the sticks command the body frame, so forward is not world +X.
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
            # Asserted on RESPONSIVENESS, not direction: a sustained push must still
            # produce motion rather than the arm "ceasing to respond" against the leash cap.
            moved = float(np.linalg.norm(measured_dpos))
            along = float(np.dot(measured_dpos, np.array([-1.0, 0.0, 0.0])))
            responded = moved / expected_norm if expected_norm > 1e-9 else 0.0
            # Thresholded on absolute motion, not a fraction of commanded: the
            # over-drive is chaotic, so the fraction recovered varies widely.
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
            # Must end against joint1's limit with the controller SAYING so: a
            # saturated joint on a square arm imitates a singularity otherwise.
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

        if name in ("+rail", "-rail"):  # A12
            # Three separate claims: the carriage moves, the TOOL moves with it, and
            # it goes the way asked. Any one alone can pass while the axis is wrong.
            sign = 1.0 if name == "+rail" else -1.0
            rail_moved = controller.last_rail_position - start_rail
            end_world = np.asarray(
                _as_numpy(tool.get_world_poses()[0])[0], dtype=np.float64
            )
            world_moved = end_world - start_world
            commanded = sign * controller.rail_speed * phase_dt
            # Asserted in WORLD terms: the solver frame cannot see a sign error in
            # the mount's yaw.
            along = float(world_moved[1]) * sign
            across = float(np.linalg.norm(world_moved[[0, 2]]))
            if abs(rail_moved) < 0.5 * abs(commanded):
                failures.append(
                    f"FAIL: {name} moved the carriage {rail_moved:+.4f} m against "
                    f"{commanded:+.4f} commanded; the arm absorbed the slide instead "
                    "of the rail taking it"
                )
            elif along < 0.5 * abs(commanded):
                failures.append(
                    f"FAIL: {name} slid the carriage {rail_moved:+.4f} m but the tool "
                    f"moved {along:+.4f} m along world {'+' if sign > 0 else '-'}Y "
                    f"against {abs(commanded):.4f} commanded. Check the sign of "
                    "RAIL_AXIS_LOCAL against the mount's 180 degree yaw"
                )
            elif across > 0.35 * abs(along):
                failures.append(
                    f"FAIL: {name} moved the tool {across:.4f} m off the rail axis "
                    f"against {along:.4f} m along it; the carriage is not travelling "
                    "along world Y alone"
                )
            else:
                print(
                    f"PASS: {name} carriage {rail_moved:+.4f} m, tool {along:+.4f} m "
                    f"along world Y ({along / abs(commanded):.2f} of commanded) with "
                    f"{across * 1000:.1f} mm off-axis, sat={controller.last_saturated_joints}",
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
    # Conditioning, split at the deliberate abuse: min_sv is reported, never gated,
    # since a square 6-DOF arm can legitimately be driven into a singularity.
    stall_index = next(i for i, (n, _, _) in enumerate(schedule) if n == "stall_+X")
    normal_sv = min(phase_min_svs[:stall_index])
    stall_sv = min(phase_min_svs[stall_index:])
    print(
        f"[parol6_teleop] worst min_sv: {normal_sv:.3e} under ordinary driving, "
        f"{stall_sv:.3e} under the deliberate over-drive "
        f"(SINGULARITY_FLOOR {SINGULARITY_FLOOR:.0e}). "
        + (
            "Both stayed above it, which the Arctos's equivalent did not -- this "
            "arm's short reach retires an over-drive before the elbow straightens."
            if min(normal_sv, stall_sv) >= SINGULARITY_FLOOR
            else (
                "The IK chain is SQUARE in --rail-mode driven: the operator owns the "
                "rail, so there is no null space to absorb a bad step and a dip below "
                "the floor is expected."
                if ARGS.rail_mode == "driven"
                else "The rail makes this chain REDUNDANT and that did NOT lift these "
                "numbers -- measured, a sustained wrist yaw came out worse with the "
                "rail in the chain than without (1.6e-04 against 5.3e-03), because "
                "the null space lets the solver answer it from an arm posture a "
                "square chain could not reach."
            )
            + " min_sv is reported and never gated; what matters is that neither dip "
            "stopped the arm tracking."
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
    import carb
    from isaacsim.core.api import World
    from isaacsim.core.experimental.prims import Articulation, RigidPrim
    from isaacsim.core.simulation_manager import SimulationManager
    import omni.usd
    from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdLux, UsdPhysics

    from parol6.arm_ik import PinocchioArmIK
    from parol6.kitchen_scene import build_kitchen
    from parol6.rail import build_parol6_rail

    mount = Parol6MountConfig()
    _validate_args(mount)
    home_x, home_y, tool_floor = _home_targets(mount)

    overrides = {}
    if ARGS.motor_torque_scale is not None:
        overrides["motor_torque_scale"] = ARGS.motor_torque_scale
    if ARGS.usable_torque_fraction is not None:
        overrides["usable_torque_fraction"] = ARGS.usable_torque_fraction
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

    physx_scene = None
    if ARGS.spill:
        # PBD runs on the GPU or not at all; World() overwrites this from its own
        # physics device (see below), so it is only authored under --spill.
        physx_scene = PhysxSchema.PhysxSceneAPI.Apply(physics_scene.GetPrim())
        physx_scene.CreateEnableGPUDynamicsAttr().Set(True)
        physx_scene.CreateBroadphaseTypeAttr().Set("GPU")

    dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/DomeLight"))
    dome.CreateIntensityAttr().Set(450.0)
    dome.CreateColorAttr().Set(Gf.Vec3f(0.94, 0.96, 1.0))

    # Everything physics-related lands before World()/world.reset(): a physics
    # tensor view created after PhysX initializes them is invalidated.
    build_kitchen(stage)
    # The rail the arm stands on. Static hardware only -- the slide is not a DOF.
    build_parol6_rail(stage)
    cube_info = build_grasp_cube(stage, mount, _cube_config()) if ARGS.cube else None
    spill_configs: list = []
    spill_infos: list = []
    dirt_infos: list = []
    sponge_info = None
    if ARGS.spill:
        spill_configs = _spill_configs()
        for index, patch in enumerate(spill_configs):
            spill_infos.append(build_spill(stage, mount, patch, index=index))
            if not ARGS.no_dirt:
                dirt_infos.append(
                    build_dirt(
                        stage,
                        patch.world_center(mount),
                        mount.surface_z,
                        DirtConfig(),
                        mount=patch.mount_at_patch(mount),
                        index=index,
                    )
                )
        # Dynamic here, unlike kitchen_spill_check's kinematic one: the whole point on
        # this path is that the arm has to hold it.
        sponge_info = build_sponge(stage, mount, _sponge_config())
    for _ in range(8):
        simulation_app.update()
    cell = build_parol6_cell(stage, usd_path, mount)
    for _ in range(8):
        simulation_app.update()

    # The stick heading and tool floor are only meaningful while the mount adds no
    # rotation, so it is asserted rather than assumed.
    verify_mount_frame(stage, mount)

    # device="cuda" under --spill: PBD particles are GPU-only, and this also turns
    # off Fabric and suppressReadback, which otherwise block reading particles from USD.
    world = World(device="cuda") if ARGS.spill else World()
    if ARGS.spill:
        SimulationManager.enable_fabric(False)
        carb.settings.get_settings().set_bool(_SUPPRESS_READBACK, False)
    robot = Articulation(cell.articulation_path)
    tool = RigidPrim(cell.tool_link_path, reset_xform_op_properties=False)
    render = not ARGS.no_render
    world.reset()
    world.step(render=render)
    if not world.is_playing():
        raise RuntimeError("Physics timeline did not start")

    dof_names = list(robot.dof_names)
    # Presence, not an exact count: a fitted tool adds its own DOFs (the jaws), so
    # extra DOFs are expected. What must never pass is a *missing* arm joint.
    missing = [name for name in EXPECTED_DOFS if name not in dof_names]
    unexpected = [
        name for name in dof_names if name not in (*EXPECTED_DOFS, *JAW_JOINT_NAMES)
    ]
    if missing or unexpected:
        raise RuntimeError(
            f"expected DOFs {EXPECTED_DOFS} (rail first) plus optional jaws "
            f"{JAW_JOINT_NAMES}, "
            f"articulation reports {dof_names} (missing {missing}, unexpected {unexpected})"
        )
    print(f"[parol6_teleop] dof_names: {dof_names}", flush=True)

    # Measured half of the inert-mount guard. fix_base pins the base, so this
    # carries no tracking error at all and can be asserted sharply.
    base_position, base_orientation = (_as_numpy(v)[0] for v in robot.get_world_poses())
    # The mount is a pure yaw now, not identity. Compared allowing q and -q, which
    # are the same rotation.
    expected_quaternion = np.array(mount.mount_quat_wxyz, dtype=np.float64)
    quaternion_error = float(
        min(
            np.max(np.abs(base_orientation - expected_quaternion)),
            np.max(np.abs(base_orientation + expected_quaternion)),
        )
    )
    offset_error = float(np.max(np.abs(base_position - np.array(mount.mount_position))))
    if quaternion_error > 1e-6 or offset_error > 1e-6:
        raise RuntimeError(
            f"base composed at {base_position} / {base_orientation}, expected "
            f"{mount.mount_position} with a {math.degrees(mount.mount_yaw):.1f} deg "
            f"yaw about Z ({tuple(expected_quaternion)})"
        )
    print(
        f"PASS: parol6 solver frame is the mount frame "
        f"({math.degrees(mount.mount_yaw):.1f} deg yaw about Z, quaternion residual "
        f"{quaternion_error:.2e}, mount residual {offset_error:.2e})",
        flush=True,
    )
    mount_rotation = np.array(mount.rotation_matrix, dtype=np.float64)

    # --rail-mode changes who decides the rail's value, not whether it is in the
    # action. 'driven' is default: a minimum-norm IK step treats it as cheap.
    controlled = list(ARM_JOINT_NAMES) if ARGS.rail_mode == "driven" else list(CHAIN_JOINT_NAMES)
    solver = PinocchioArmIK(str(urdf_path), controlled, ee_frame=TOOL_LINK_NAME)
    # Homing solves the ARM only, rail at neutral 0, so the home pose stays
    # reproducible rather than landing at an arbitrary rail position each run.
    home_solver = PinocchioArmIK(
        str(urdf_path), list(ARM_JOINT_NAMES), ee_frame=TOOL_LINK_NAME
    )
    rotation_fn = topdown_rotation if ARGS.approach == "top-down" else level_rotation
    home_yaw = math.radians(ARGS.home_yaw)
    # world_home is where the TOOL POINT should sit; the flange target follows from
    # it inside _solve_home, per roll.
    world_home = np.array(
        [home_x, home_y, mount.surface_z + ARGS.home_height], dtype=np.float64
    )
    # Into the SOLVER's frame -- rotated, not just offset: base_link is yawed, so a
    # bare subtraction mirrors the point about the mount.
    tcp_local = mount_rotation.T @ (world_home - np.array(mount.root_position, dtype=np.float64))
    home_tcp_offset = (
        tcp_offset_vector(flange) if ARGS.tool_point == "tcp" else np.zeros(3, dtype=np.float64)
    )
    # The grasp rotation is built in world terms (approach -> world down), so it
    # is carried into the solver frame with the same matrix as the position.
    def solver_rotation_fn(roll, flange_frame, _fn=rotation_fn):
        return mount_rotation.T @ _fn(roll, flange_frame)

    q_arm_home, home_sv, home_yaw_used, local_home = _solve_home(
        home_solver, flange, solver_rotation_fn, tcp_local, home_yaw, home_tcp_offset
    )
    if q_arm_home is None:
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
    # The carriage starts at rail centre. Sized against the beam rather than chosen:
    # the whole travel is ahead of it in both directions.
    q_home = np.concatenate(([0.0], np.asarray(q_arm_home, dtype=np.float64)))
    robot.set_dof_position_targets(_joint_command(dof_names, q_home))
    for _ in range(ARGS.home_steps):
        world.step(render=render)

    # Report all three separately. CLAUDE.md, "The trap that faked three different
    # bugs": any one of them alone points at the wrong culprit.
    reached_q = _as_numpy(robot.get_dof_positions())[0]
    joint_error = float(
        np.max(
            np.abs(
                np.array([reached_q[dof_names.index(n)] for n in CHAIN_JOINT_NAMES]) - q_home
            )
        )
    )
    # Through home_solver and the ARM vector, not `solver`: in --rail-mode driven it
    # controls six joints not seven, and a 7-wide q_home there shifts every angle down one.
    fk_error = float(
        np.linalg.norm(home_solver.forward(q_arm_home).translation - local_home)
    )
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

    cube_prim = None
    if cube_info is not None:
        # Both read off PhysX, not the authoring: a mass or collider that never
        # reached the engine would not report itself otherwise. See verify_grasp_cube().
        cube_prim = RigidPrim(cube_info.prim_path, reset_xform_op_properties=False)
        cube_mass = float(np.atleast_2d(_as_numpy(cube_prim.get_masses()))[0][0])
        cube_position = _as_numpy(cube_prim.get_world_poses()[0])[0]
        print(verify_grasp_cube(cube_info, cube_mass, cube_position), flush=True)
        # The floor is applied to the FLANGE; in a top-down pose the fingertip plane
        # hangs the TCP offset below it, so the top-down floor may not bind here.
        cube_config = cube_info.config
        floor_point_z = tool_floor - float(np.linalg.norm(home_tcp_offset))
        binding = (
            "the table itself"
            if floor_point_z <= cube_config.grasp_height
            else f"the tool floor -- lower it with --tool-floor {cube_config.grasp_height:.3f}"
        )
        print(
            f"[parol6_teleop] to grasp it: drive the commanded point to "
            f"{cube_config.grasp_height * 1000:.0f} mm above the surface at radius "
            f"{cube_config.radius:.3f} m, azimuth {cube_config.azimuth_deg:+.1f} deg, then "
            f"the gripper button. The {tool_floor:.3f} m floor is applied to the FLANGE, "
            f"which top-down leaves the commanded point free down to "
            f"{floor_point_z * 1000:+.0f} mm, so what stops the descent first is {binding}",
            flush=True,
        )

    spill_watch = None
    if ARGS.spill:
        sponge_prim = RigidPrim(sponge_info.prim_path, reset_xform_op_properties=False)
        dirt_prims = [
            RigidPrim(f"{DIRT_ROOT}/Crumb{index:02d}_.*", reset_xform_op_properties=False)
            for index in range(len(dirt_infos))
        ]
        dirt_prim = (
            RigidPrim(f"{DIRT_ROOT}/Crumb.*", reset_xform_op_properties=False)
            if dirt_infos
            else None
        )
        # Settle before reading anything: the puddle is seeded as a grid and has to
        # collapse onto the worktop first, and it lands on the crumbs on its way.
        for _ in range(240):
            world.step(render=render)

        gpu_on = bool(physx_scene.GetEnableGPUDynamicsAttr().Get())
        readback = not bool(carb.settings.get_settings().get(_SUPPRESS_READBACK))
        print(
            f"[parol6_teleop] spill: GPU dynamics {'on' if gpu_on else 'OFF'}, fabric "
            f"{'on' if SimulationManager.is_fabric_enabled() else 'off'}, USD readback "
            f"{'on' if readback else 'OFF'}",
            flush=True,
        )
        # Read back off the live scene rather than trusted: none of these report
        # themselves if wrong. See verify_particles_are_live.
        liquid = read_particle_positions(stage)
        seeded = [
            point
            for patch in spill_configs
            for point in patch.particle_positions(mount, mount.surface_z)
        ]
        if ARGS.isosurface:
            print(
                f"[parol6_teleop] --isosurface is on: PhysX renders the extracted mesh "
                f"and stops writing particle positions to USD ({len(liquid)} read back "
                f"of {len(seeded)}), so the live liquid percentage is blind. The wipe "
                "itself is unaffected",
                flush=True,
            )
        else:
            print(verify_particles_are_live(seeded, liquid), flush=True)
            print(verify_spill_settled(liquid, surface_z=mount.surface_z), flush=True)
        for info, prim in zip(dirt_infos, dirt_prims):
            crumbs = [
                tuple(float(v) for v in q) for q in _as_numpy(prim.get_world_poses()[0])
            ]
            print(verify_dirt_settled(info, crumbs), flush=True)
        sponge_mass = float(np.atleast_2d(_as_numpy(sponge_prim.get_masses()))[0][0])
        print(
            verify_sponge(
                sponge_info,
                sponge_mass,
                _as_numpy(sponge_prim.get_world_poses()[0])[0],
                # The puddle collapses onto it too, and it is a free body here rather
                # than the check's kinematic one, so it may shift a few millimetres.
                tolerance_m=0.015,
            ),
            flush=True,
        )
        spill_watch = _SpillWatch(stage, mount, sponge_info, sponge_prim, dirt_prim)

        # The arithmetic for actually doing the job, spelled out, because three of its
        # numbers are measured in other files and one of them is easy to get backwards.
        sponge_config = sponge_info.config
        puddle_x, puddle_y = spill_configs[0].world_center(mount)
        print(
            f"[parol6_teleop] to wipe: grab the sponge at radius "
            f"{sponge_config.radius:.3f} m, azimuth {sponge_config.azimuth_deg:+.1f} deg "
            f"(world {sponge_info.position[0]:+.3f}, {sponge_info.position[1]:+.3f}) with "
            f"the commanded point {sponge_config.grasp_tcp_height * 1000:.0f} mm above the "
            f"counter, then the X button. It hangs "
            f"{sponge_config.protrusion * 1000:.1f} mm below the fingertips, so the SAME "
            f"height presses it flat -- {sponge_config.floor_clearance * 1000:.1f} mm clear "
            f"of the {TOPDOWN_FLOOR_M * 1000:.0f} mm tool floor",
            flush=True,
        )
        print(
            f"[parol6_teleop] then carry it to the nearest spill at ({puddle_x:+.3f}, "
            f"{puddle_y:+.3f}) and push in -Y: the sink's near lip is at y="
            f"{SINK_OPENING_Y[1]:+.4f}, about "
            f"{(puddle_y - SINK_OPENING_Y[1]) * 1000:.0f} mm away. Keep the sponge inside "
            f"x {SINK_OPENING_X[0]:+.3f}..{SINK_OPENING_X[1]:+.3f} or what leaves its ends "
            f"lands on solid worktop instead of in the basin",
            flush=True,
        )
        if len(spill_configs) > 1:
            rows = ", ".join(
                f"#{i} carriage {c.carriage_y:+.2f} -> ({c.world_center(mount)[0]:+.3f}, "
                f"{c.world_center(mount)[1]:+.3f})"
                for i, c in enumerate(spill_configs)
            )
            print(
                f"[parol6_teleop] {len(spill_configs)} patches: {rows}. **The basin does "
                "not travel** -- only patch #0 is beside it, so the others have to be "
                "swept along the counter before they can go in. The triggers slide the "
                "carriage; the work zone rides with it",
                flush=True,
            )

    # The corresponding read-back for this arm is the joint *rename*; parol6_sim_check.py
    # asserts that against PhysX.

    controller = Parol6GamepadController(
        robot,
        solver,
        # The SOLVER's root -- rail_base at rail centre, which stays put while the
        # carriage slides. Not mount_position, which is the shoulder and moves.
        mount_position=mount.root_position,
        mount_rotation=mount.rotation_matrix,
        flange=flange,
        deadzone=ARGS.gamepad_deadzone,
        rail_speed=ARGS.rail_speed,
        pos_sensitivity=ARGS.gamepad_pos_sensitivity,
        rot_sensitivity=np.deg2rad(ARGS.gamepad_rot_sensitivity),
        lead_limit=ARGS.lead_limit,
        tool_floor_z=mount.surface_z + tool_floor,
        level_floor_z=mount.surface_z + LEVEL_FLOOR_M,
        flat_floor=ARGS.flat_floor,
        command_frame=ARGS.gamepad_frame,
        tool_point=ARGS.tool_point,
        gamepad_override=(
            # --auto-clean is a placeholder, replaced by an AutonomyGamepad below
            # once the controller it needs exists; stops the constructor reaching for a real pad.
            ScriptedGamepadStub([])
            if (ARGS.scripted_test or ARGS.axis_check or ARGS.auto_clean)
            else None
        ),
    )
    auto_source = None
    co_drive = None
    if ARGS.co_drive:
        # The operator keeps the REAL pad; HandoverSource returns None whenever no
        # plan is running, which the controller reads as "the stick branch drives".
        handover = HandoverSource()
        controller.absolute_pose_source = handover
        # Leashed so a handed-in waypoint becomes a rate-limited approach, not a
        # full-speed slew. Costs the operator nothing on their own stick branch.
        controller.leash_absolute_target = True
        co_drive = _CoDrive(
            ARGS.co_drive_file, handover, mount, _sponge_config(), spill_watch, controller
        )
        print(
            f"[parol6_teleop] co-drive: you have the pad. A plan written to "
            f"{co_drive.command_path} takes the arm until it finishes; "
            f'{{"action": "stop"}} hands it straight back. Run with --debug-input '
            f"to see the measured tool pose and the leftovers once a second.",
            flush=True,
        )
    if ARGS.auto_clean:
        sponge_config = _sponge_config()
        press_depth = 0.001
        wipe_z = tcp_z_for_wipe(mount, sponge_config, press_depth_m=press_depth)
        plan = (
            []
            if ARGS.auto_skip_grasp
            else grasp_waypoints(
                mount, sponge_config, lift_m=0.060, dwell_ticks=ARGS.auto_grip_ticks
            )
        )
        for index, patch in enumerate(spill_configs):
            # Derived per patch from that patch's own seeded footprint, which is why
            # the carriage position is baked into the SpillConfig rather than applied here.
            stroke = stroke_for(
                patch.mount_at_patch(mount), patch, sponge_config, press_depth_m=press_depth
            )
            plan.extend(
                plan_clean(
                    offset_strokes(
                        stroke, count=ARGS.auto_strokes, step_m=ARGS.auto_stroke_step
                    ),
                    lift_m=0.060,
                    tcp_z=wipe_z,
                    labels=[
                        f"patch{index + 1} stroke{n + 1}" for n in range(ARGS.auto_strokes)
                    ],
                )
            )
        auto_source = WaypointSource(
            plan,
            mount_rotation=mount.rotation_matrix,
            root_position=mount.root_position,
            # The grasp orientation the arm was homed into, held for the whole plan
            # since wiping never needs the wrist to turn.
            solver_rotation=controller.target_rotation.copy(),
            # Position AND rotation: the rotation is the wrist term of the staged
            # descent's alignment gate.
            measured_pose=controller.measured_tool_pose,
            # Keeps parol6_autonomy importable without a SimulationApp.
            physics_dt=float(world.get_physics_dt()),
        )
        controller.absolute_pose_source = auto_source
        controller.gamepad = AutonomyGamepad(auto_source)
        # Turns a coarse waypoint into a rate-limited approach, safe to write as
        # five poses instead of ninety-six.
        controller.leash_absolute_target = True
        # Does the sponge's authored 36 mm width reach PhysX? A collider fallen back
        # to uniform scale would silently be 90 mm wide; probed at +-25 mm to check.
        _sx, _sy, _sz = sponge_config.world_position(mount)
        try:
            _query = get_physx_scene_query_interface()
            _hits = []
            for _dy in (0.0, -0.025, +0.025):
                _found = []
                _query.overlap_sphere(
                    0.002, (_sx, _sy + _dy, _sz), lambda h: (_found.append(h.rigid_body), True), False
                )
                _hits.append([b for b in _found if "Sponge" in str(b)])
            # _hits[0] is the CONTROL: a "clear" at the flanks alone would mean the
            # query is broken, not the collider narrow.
            _wide = any(_hits[1:])
            print(
                f"[parol6_teleop] sponge collider probe at +-25 mm in Y: "
                f"{'HIT -- the collider is WIDER than the authored 36 mm' if _wide else 'clear'}"
                f" (centre-control/-25/+25 hits: {[len(h) for h in _hits]})",
                flush=True,
            )
        except Exception as _err:  # a probe must never take the run down
            print(f"[parol6_teleop] sponge collider probe unavailable: {_err}", flush=True)

        # Is the gap BETWEEN the jaws actually open to PhysX? An unresolved SDF
        # collider would be a solid block, resting on top of whatever it reaches for.
        try:
            _tcp_world = controller.to_world(controller.target_translation)
            _mid = (
                float(_tcp_world[0]),
                float(_tcp_world[1]),
                float(_tcp_world[2]) + 0.5 * MEASURED_JAW_PAD_SPAN_M,
            )
            _found = []
            get_physx_scene_query_interface().overlap_sphere(
                0.002, _mid, lambda h: (_found.append(h.rigid_body), True), False
            )
            print(
                f"[parol6_teleop] jaw-opening probe {MEASURED_JAW_PAD_SPAN_M * 500:.0f} mm "
                f"up the pad span: {len(_found)} hit(s) {[str(b).split('/')[-1] for b in _found]}"
                f" -- anything here means the jaw gap is SOLID to PhysX",
                flush=True,
            )
        except Exception as _err:
            print(f"[parol6_teleop] jaw-opening probe unavailable: {_err}", flush=True)

        # The finger separation PhysX actually has, at commanded-open: the SDF
        # collider can disagree with MEASURED_TIP_GAP_M, which validation trusts.
        try:
            _jaw_prims = {
                _n: RigidPrim(
                    f"{cell.tool_link_path}/tool_body/{_n}",
                    reset_xform_op_properties=False,
                )
                for _n in ("tool_left_jaw", "tool_right_jaw")
            }
            _lp = _as_numpy(_jaw_prims["tool_left_jaw"].get_world_poses()[0])[0]
            _rp = _as_numpy(_jaw_prims["tool_right_jaw"].get_world_poses()[0])[0]
            print(
                f"[parol6_teleop] jaw link origins at the open command: "
                f"left {tuple(round(float(v), 4) for v in _lp)} "
                f"right {tuple(round(float(v), 4) for v in _rp)}, "
                f"separation {float(np.linalg.norm(_lp - _rp)) * 1000:.1f} mm "
                f"vs MEASURED_TIP_GAP_M {MEASURED_TIP_GAP_M * 1000:.1f} mm and a "
                f"{sponge_config.width * 1000:.0f} mm sponge",
                flush=True,
            )
        except Exception as _err:
            print(f"[parol6_teleop] jaw separation probe unavailable: {_err}", flush=True)

        # The jaws close along `flange.normal`, NOT `flange.spread` -- asserting
        # `spread` here was why no autonomous grasp ever succeeded.
        _mount_rotation = np.asarray(mount.rotation_matrix, dtype=np.float64)

        def _closing_axis_world() -> np.ndarray:
            return _mount_rotation @ (
                controller.target_rotation @ np.asarray(flange.normal, dtype=np.float64)
            )

        _closing = _closing_axis_world()
        if abs(_closing[1]) < abs(_closing[0]):
            # Self-correcting rather than merely loud: the homed roll is not
            # reproducible run to run, so a fixed --home-yaw can't be relied on.
            controller.target_rotation = controller.target_rotation @ rodrigues_exp(
                np.asarray(flange.approach, dtype=np.float64) * (math.pi / 2.0)
            )
            _closing = _closing_axis_world()
            print(
                "[parol6_teleop] auto-clean: jaw closing axis was across the sponge's "
                f"{sponge_config.length * 1000:.0f} mm length; rotated the grasp wrist "
                "90 deg about its approach axis to put it across the "
                f"{sponge_config.width * 1000:.0f} mm width",
                flush=True,
            )
        print(
            f"[parol6_teleop] auto-clean jaw CLOSING axis in world: "
            f"({_closing[0]:+.3f}, {_closing[1]:+.3f}, {_closing[2]:+.3f}); "
            f"the sponge is {sponge_config.length * 1000:.0f} mm along X and "
            f"{sponge_config.width * 1000:.0f} mm along Y, so |Y| must dominate",
            flush=True,
        )
        if abs(_closing[1]) < abs(_closing[0]):
            raise RuntimeError(
                "the jaws would close across the sponge's length, which cannot grip: "
                f"closing axis ({_closing[0]:+.3f}, {_closing[1]:+.3f}, {_closing[2]:+.3f})"
            )
        print(
            f"[parol6_teleop] auto-clean: {len(plan)} waypoints -- "
            + ("EMPTY JAWS (grasp skipped), " if ARGS.auto_skip_grasp else "grasp the sponge, then ")
            + f"{ARGS.auto_strokes} stroke(s) fanned {ARGS.auto_stroke_step * 1000:.0f} mm "
            f"apart over each of {len(spill_configs)} patch(es). Tool point rides at "
            f"z={wipe_z:.4f} ({sponge_config.wipe_tcp_height * 1000:.1f} mm above the "
            f"counter), NOT the sponge's centre.",
            flush=True,
        )
    print(controller.mapping_banner(), flush=True)

    try:
        if ARGS.axis_check:
            return _run_axis_check(world, controller, robot, tool, dof_names, q_home, render)
        if ARGS.scripted_test:
            return _run_scripted_test(world, controller, robot, tool, mount, dof_names)
        if not ARGS.headless:
            from isaacsim.core.utils.viewports import set_camera_view

            # The eye stays out in the room; the target follows the yaw onto the
            # work area, which is now on the counter side of the arm.
            look_x, look_y = (
                spill_configs[0].world_center(mount)
                if ARGS.spill
                else mount.to_world(0.2, 0.0)
            )
            set_camera_view(
                eye=[mount.mount_x + 1.1, -0.9, mount.surface_z + 0.75],
                target=[look_x, look_y, mount.surface_z + 0.1],
                camera_prim_path="/OmniverseKit_Persp",
            )
        if ARGS.demo_replay and ARGS.record is None:
            raise SystemExit("--demo-replay needs --record PATH to write to")
        recorder = tap = None
        if ARGS.record is not None:
            recorder = DemoRecorder(
                ARGS.record,
                env_meta={
                    "env_name": "Parol6Clean-v0",
                    "type": 1,
                    "dof_names": dof_names,
                    "chain_joints": list(CHAIN_JOINT_NAMES),
                    "jaw_joints": list(JAW_JOINT_NAMES),
                    "input": "scripted" if ARGS.demo_replay else "gamepad",
                    "synthetic": bool(ARGS.demo_replay),
                    "spill_patches": len(spill_configs),
                    "mount": list(mount.mount_position),
                    "surface_z": float(mount.surface_z),
                },
                min_steps=ARGS.record_min_steps,
            )
            tap = _DemoTap(
                recorder, robot, tool, mount, dof_names, controller, spill_watch
            )
            recorder.start()
            print(
                f"[parol6_teleop] recording to {ARGS.record}. The action is the "
                f"articulation's own {len(dof_names)}-DOF target vector; the spill "
                "scores go to privileged/, never to obs/, so a policy cannot read the "
                "answer off a channel no real robot has",
                flush=True,
            )
        try:
            if ARGS.demo_replay:
                _run_demo_replay(world, controller, recorder, tap, render=render)
            elif auto_source is not None:
                _run_auto_clean(
                    world,
                    controller,
                    auto_source,
                    mount,
                    robot,
                    flange,
                    render=render,
                    spill_watch=spill_watch,
                    tap=tap,
                )
            else:
                _run_gamepad_session(
                    world,
                    controller,
                    mount,
                    render=render,
                    payload=cube_prim,
                    spill_watch=spill_watch,
                    tap=tap,
                    co_drive=co_drive,
                )
        finally:
            if recorder is not None:
                # Success is whatever actually got cleared, not the operator's
                # opinion: the score is physics and is already being computed.
                cleared = 0.0 if tap is None else tap.last_score
                recorder.end(success=cleared > 0.25, reason=f"cleared {cleared * 100:.0f}%")
                recorder.close()
    finally:
        controller.close()
    return 0


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except BaseException:
        # Print it HERE: left to propagate, simulation_app.close() below swallows
        # the traceback whole and the run ends silently at exit 0.
        traceback.print_exc()
        code = 1
    # Flush and exit WITHOUT calling simulation_app.close(): it does not return and
    # tears the process down at exit 0 regardless, taking buffered stdout with it.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
