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
import json
import math
import os
import sys
import time
import traceback
from dataclasses import replace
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
    # Both default to None, meaning "relative to wherever the arm is mounted":
    # home_x = mount_x + HOME_RADIUS_M, home_y = mount_y. --home-y used to default
    # to a literal 0.0, which meant "straight in front of the arm" only while the
    # mount happened to sit on the world Y axis; on this counter the mount is at
    # y = +0.66, and that default put the home point 0.66 m off to one side of a
    # work zone 0.31 m deep.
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
        # **Opt-in, never automatic.** It used to be on for any live session, and at
        # this flag's own default azimuth of 0 deg the cube lands at world
        # (0.155, 0.000) -- inside SINK_OPENING_X (-0.2620..0.2289) and
        # SINK_OPENING_Y (-0.6647..0.0551), i.e. squarely over the sink. It drops
        # 185 mm into the basin, verify_grasp_cube reads that as the
        # discarded-collider trap, and every live session died before it started.
        # Nothing in this cell needs the cube -- the task here is the spill.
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
        "--vr",
        action="store_true",
        help=(
            "drive the arm from a Meta Quest over OpenXR instead of a gamepad. The "
            "right grip is the motion clutch, the right trigger the jaws, and the LEFT "
            "thumbstick X the rail (the triggers are taken on this path). A tracked "
            "hand is an absolute pose, so unlike the stick paths the target is NOT "
            "leashed -- the operator can see the gap and move their hand back, which "
            "is the feedback a stick cannot give"
        ),
    )
    parser.add_argument(
        "--cloudxr",
        action="store_true",
        help="source the CloudXR env file before starting, for a Quest over CloudXR",
    )
    parser.add_argument(
        "--cloudxr-env",
        type=Path,
        default=None,
        metavar="PATH",
        help="explicit CloudXR env file (default: ~/.cloudxr/run/cloudxr.env)",
    )
    parser.add_argument(
        "--vr-scripted-test",
        action="store_true",
        help=(
            "replay a synthetic controller-pose sequence through the real VR source "
            "and controller, with no headset and no display. The only way this path "
            "can be checked here at all -- there is no Quest attached to this machine "
            "-- and it exercises the clutch, the mount-rotation conversion, the jaws "
            "and the rail exactly as the live path does. Exits non-zero on failure"
        ),
    )
    # Resolved against XR_EYE_POSITION/XR_LOOK_AT in _validate_args, the way the
    # B601 resolves its own per-scene defaults: the constants are declared beside
    # _configure_xr_view, a long way below this parser.
    parser.add_argument(
        "--vr-emulate",
        action="store_true",
        help=(
            "drive the arm through the REAL TeleopManager with emulated controller "
            "input -- no headset, no CloudXR, no display. Uses the extension's own "
            "debug-tracking mode, so the clutch, trigger and thumbstick travel the "
            "same observer path a Quest uses. This is the only check that covers the "
            "TeleopManager -> snapshot plumbing; --vr-scripted-test bypasses it and "
            "feeds the snapshot directly. Asserts and exits non-zero"
        ),
    )
    parser.add_argument(
        "--xr-eye-position",
        nargs=3,
        type=float,
        default=None,
        metavar=("X", "Y", "Z"),
        help=(
            "where the operator's eyes end up after the live headset calibration. "
            "Defaults to XR_EYE_POSITION, roughly where a person would stand at this "
            "counter. The first thing to nudge if the view is wrong for where you are "
            "physically standing"
        ),
    )
    parser.add_argument(
        "--xr-look-at",
        nargs=3,
        type=float,
        default=None,
        metavar=("X", "Y", "Z"),
        help="world point the yaw-only calibrated XR view faces. Defaults to XR_LOOK_AT",
    )
    parser.add_argument(
        "--xr-render-quality",
        choices=("performance", "balanced", "quality", "off"),
        default="balanced",
        metavar="PRESET",
        help=(
            "XR render preset. **Not the B601's 'quality'.** Paired with a 0.9 scale "
            "that asked for a 4096x3584 swapchain per eye and killed this cell with "
            "ERROR_OUT_OF_DEVICE_MEMORY on the 8 GB dev card -- the bench scene "
            "survived it, the kitchen counter plus a GPU PBD spill plus CloudXR's own "
            "~2 GB does not. 'off' uses the stage's own render settings"
        ),
    )
    parser.add_argument(
        "--xr-resolution-scale",
        type=float,
        default=0.5,
        metavar="SCALE",
        help=(
            "per-eye resolution multiplier (default: 0.5). Pixel cost is quadratic, so "
            "0.5 against the B601's 0.9 is 31%% of the swapchain. Raise it until the "
            "stream looks right or the run OOMs -- the omni.rtx error names the exact "
            "resolution it failed to allocate, which is the number to size against"
        ),
    )
    parser.add_argument(
        "--calibration-timeout",
        type=float,
        default=30.0,
        metavar="SEC",
        help=(
            "wait this long for a valid headset pose, and then for a valid right "
            "controller pose, before giving up with the tracking diagnostics"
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


def _source_cloudxr_env() -> None:
    """Apply the env file ``python -m isaacteleop.cloudxr`` generates.

    **Before ``SimulationApp``, not after.** Isaac Sim reads ``XR_RUNTIME_JSON``
    while the OpenXR extension starts, so an env applied later is simply not seen --
    the same ordering the B601's path documents.
    """
    from vr_teleop_math import parse_export_env

    env_path = ARGS.cloudxr_env or Path("~/.cloudxr").expanduser() / "run" / "cloudxr.env"
    if env_path.is_file():
        for key, value in parse_export_env(env_path.read_text()).items():
            os.environ[key] = value
        print(f"[parol6_teleop] CloudXR env applied from {env_path}", flush=True)
    elif os.environ.get("XR_RUNTIME_JSON") and os.environ.get("NV_CXR_RUNTIME_DIR"):
        # launch_parol6_vr.sh exports these directly, so there is nothing to source.
        print("[parol6_teleop] CloudXR environment already present in the process", flush=True)
    else:
        raise SystemExit(
            f"--cloudxr needs {env_path}, which does not exist. Start CloudXR first "
            "(scripts/launch_parol6_vr.sh does it for you), then rerun"
        )

    # **Validate the runtime, not just the file.** Ported from the B601's path: a
    # stale env from a previous session points XR_RUNTIME_JSON at a runtime that is
    # no longer there, and Isaac Sim then fails deep inside the OpenXR extension
    # with nothing that names CloudXR. Checking here says which of the two is wrong.
    runtime_json = os.environ.get("XR_RUNTIME_JSON", "")
    runtime_dir = os.environ.get("NV_CXR_RUNTIME_DIR", "")
    if not runtime_json or not Path(runtime_json).is_file():
        raise SystemExit(
            f"CloudXR set XR_RUNTIME_JSON to {runtime_json or '<unset>'}, which is not a "
            "file. The env is stale -- restart CloudXR and rerun"
        )
    socket = Path(runtime_dir) / "ipc_cloudxr" if runtime_dir else None
    if socket is None or not socket.exists():
        raise SystemExit(
            f"CloudXR's runtime socket is not at {socket or '<unset>'}. The server is "
            "not up yet -- wait for it to print its runtime, or restart it"
        )


if ARGS.cloudxr:
    _source_cloudxr_env()

# simulation_app.close() can tear the process down hard enough to drop buffered
# stdout, which silently swallowed every PASS line on the first PAROL6 run and
# left a completed run looking like an early return with exit code 0.
sys.stdout.reconfigure(line_buffering=True)

from isaacsim import SimulationApp  # noqa: E402

# **The experience decides whether XR exists at all**, and this was the whole fault.
# The full experience only *registers* `omni.kit.xr.core` and never starts it -- the
# Kit log says `[ext: omni.kit.xr.core-109.0.0] registered` with no matching
# `startup` -- so `_start_stereo_xr()` cannot even import XRCore and the run dies
# with `ModuleNotFoundError: No module named 'omni.kit.xr'`. That reads like a broken
# install and is really the wrong .kit file. `12a653c` ported `_start_stereo_xr` from
# the B601 and left this line, the one directly above it in the reference, behind.
#
# `--vr-scripted-test` joins the XR experience rather than staying on the desktop
# one, exactly as the B601 keeps both of its headless checks there "so nothing
# already verified changes". It returns before the `if ARGS.vr:` block and never
# calls `_start_stereo_xr()`, so it needs no headset and no CloudXR -- which makes it
# the only automated proof that this cell composes under the XR experience at all.
DESKTOP_EXPERIENCE = "/isaac-sim/apps/isaacsim.exp.full.kit"
XR_EXPERIENCE = "/isaac-sim/apps/isaacsim.exp.base.xr.vr.kit"
_WANT_XR = ARGS.vr or ARGS.vr_scripted_test or ARGS.vr_emulate

simulation_app = SimulationApp(
    {
        "headless": ARGS.headless,
        # XR stereo submission is owned by the VR experience. Keep the renderer on
        # its ordinary Vulkan path -- the B601's note is that MinimalRendering suits
        # a desktop loop but can leave the XR compositor unbound.
        "renderer": "RaytracedLighting",
        # Under XR these are per-eye pixels going through the CloudXR encoder, not a
        # desktop window, so they are the reference's smaller pair.
        "width": 960 if _WANT_XR else 1280,
        "height": 540 if _WANT_XR else 720,
        "multi_gpu": False,
        "limit_cpu_threads": 8,
    },
    experience=XR_EXPERIENCE if _WANT_XR else DESKTOP_EXPERIENCE,
)

import numpy as np  # noqa: E402

from parol6_gamepad import (  # noqa: E402
    RAIL_AXIS_LOCAL,
    Parol6GamepadController,
    ScriptedGamepadStub,
)
from parol6_probe import (  # noqa: E402
    best_conditioned_grasp,
    flange_frame,
    level_rotation,
    topdown_rotation,
)
from parol6_gripper import JAW_JOINT_NAMES  # noqa: E402
from parol6_robot import (  # noqa: E402
    ARM_JOINT_NAMES,
    RAIL_JOINT_NAME,
    TOOL_LINK_NAME,
    Parol6UrdfConfig,
    build_parol6_urdf,
    build_parol6_usd,
)
from parol6_autonomy import (  # noqa: E402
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
from parol6_scene import (  # noqa: E402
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
from parol6_teleop_math import (  # noqa: E402
    LEVEL_FLOOR_M,
    TOPDOWN_FLOOR_M,
    rodrigues_log,
    tcp_from_tool,
    tcp_offset_vector,
    tool_from_tcp,
    tool_yaw_heading,
)
from kitchen_scene import SINK_OPENING_X, SINK_OPENING_Y  # noqa: E402
from kitchen_spill import (  # noqa: E402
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
from parol6_gripper import MEASURED_JAW_PAD_SPAN_M, MEASURED_TIP_GAP_M  # noqa: E402
from parol6_sponge import SpongeConfig, build_sponge, verify_sponge  # noqa: E402
from parol6_rail import DEFAULT_TRAVEL as RAIL_TRAVEL_M  # noqa: E402
from parol6_record import DemoRecorder, action_vector, observation  # noqa: E402
from vr_teleop_math import compute_xr_anchor  # noqa: E402
from parol6_vr import (  # noqa: E402
    Parol6HeadSnapshot,
    Parol6VRGamepad,
    Parol6VRSnapshot,
    Parol6VRSource,
)
from bench_reach import SINGULARITY_FLOOR  # noqa: E402

# Isaac sets this to True whenever the physics device is CUDA, which is exactly when a
# PBD puddle can run at all. Cleared in main() under --spill; see the comment there.
_SUPPRESS_READBACK = "/physics/suppressReadback"

# The DOFs the controller solves and drives as one chain: the rail plus the six
# arm joints. Not the whole articulation -- with the SSG-48 fitted the jaws are
# DOFs too, and they move the fingers rather than the tool frame, so they are
# actuated separately from the 6-DOF task rather than being part of it.
#
# **Rail first**, matching Parol6UrdfConfig.dof_names: it is upstream of joint1, so
# keeping this order the same as the URDF's keeps a Jacobian's columns aligned with
# the joint vector the solver returns.
CHAIN_JOINT_NAMES = (RAIL_JOINT_NAME, *ARM_JOINT_NAMES)
EXPECTED_DOFS = CHAIN_JOINT_NAMES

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
    # The cube is on for a live session and off for the two runs that assert. Both
    # of those take their numbers in an empty work zone, and CLAUDE.md records what
    # it cost to make them reproducible in the first place -- a loose 1 kg body the
    # arm can collide with is exactly the kind of thing that would move them without
    # ever being suspected. Asked for explicitly, it is refused rather than ignored.
    if ARGS.vr_scripted_test or ARGS.vr_emulate:
        ARGS.vr = True
    if ARGS.vr_emulate and ARGS.vr_scripted_test:
        raise SystemExit("--vr-emulate and --vr-scripted-test are two different checks; run one")
    if ARGS.vr_emulate and ARGS.cloudxr:
        raise SystemExit("--vr-emulate needs no CloudXR: it emulates the controller, not the runtime")
    if ARGS.vr and (ARGS.scripted_test or ARGS.axis_check):
        raise SystemExit(
            "--vr cannot be combined with --scripted-test or --axis-check: both replay a "
            "STICK schedule through the gamepad channels, which --vr does not use. "
            "--vr-scripted-test is the equivalent for this path"
        )
    if ARGS.cloudxr and not ARGS.vr:
        raise SystemExit("--cloudxr only means anything with --vr")
    if ARGS.vr and ARGS.no_render and not (ARGS.vr_scripted_test or ARGS.vr_emulate):
        raise SystemExit(
            "--vr cannot be combined with --no-render: live XR has to render frames "
            "for the headset. --vr-scripted-test is the headless path"
        )
    ARGS.xr_eye_position = tuple(
        float(v) for v in (ARGS.xr_eye_position or XR_EYE_POSITION)
    )
    ARGS.xr_look_at = tuple(float(v) for v in (ARGS.xr_look_at or XR_LOOK_AT))
    if not np.isfinite(ARGS.xr_eye_position).all() or not np.isfinite(ARGS.xr_look_at).all():
        raise SystemExit("--xr-eye-position and --xr-look-at must be finite")
    if ARGS.xr_eye_position == ARGS.xr_look_at:
        raise SystemExit(
            "--xr-eye-position and --xr-look-at cannot be the same point: the anchor "
            "yaw is taken from the vector between them and would be undefined"
        )
    if ARGS.calibration_timeout <= 0.0:
        raise SystemExit("--calibration-timeout must be positive")
    if not 0.0 < ARGS.xr_resolution_scale <= 1.0:
        raise SystemExit("--xr-resolution-scale must be in (0, 1]")
    # --vr-scripted-test asserts on measured numbers too, so it joins the set that
    # keeps the work zone empty. A loose 1 kg cube the arm can collide with is exactly
    # the kind of thing that moves those numbers without ever being suspected.
    scripted = ARGS.scripted_test or ARGS.axis_check or ARGS.vr_scripted_test or ARGS.vr_emulate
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

    ``GraspCubeConfig`` raises ``ValueError`` for a cube the jaws cannot close on or
    a placement outside the half-annulus. Those are operator mistakes, not bugs, so
    they read better as an argparse-style exit than as a traceback out of main().
    """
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


# Where the patches go, as (carriage position along the rail, radius, azimuth).
#
# Chosen against the fixed geometry rather than spread evenly, and two constraints do
# all the work. The **basin does not travel**: it spans world y -0.6647..+0.0551, so a
# patch may not be seeded over it, which rules out most of the negative side near
# centre. And the **zucchini sits at y +0.449**, so the second patch is pushed out to
# +0.55 to leave it clear rather than seeded on top of it.
#
# Patch 0 is the one at rail centre, unchanged, and is the only one with a short push
# to the sink. The others are a genuine job: slide, sweep along the counter, and only
# then in.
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


def _joint_command(dof_names: list[str], chain_q) -> np.ndarray:
    """Build a full DOF command, filling slots by name rather than by index.

    ``chain_q`` is the rail plus the six arm joints, in ``CHAIN_JOINT_NAMES``
    order. The jaw slots are left at zero and driven separately.

    The by-name fill is not ceremony here: upstream named these joints L1..L6 --
    the same names as its own links -- ``parol6_robot`` renamed them, and the rail
    it inserts lands at DOF **0**, ahead of every arm joint, so any index this
    function might have hardcoded moved when the rail arrived.
    """
    command = np.zeros(len(dof_names), dtype=np.float32)
    for name, value in zip(CHAIN_JOINT_NAMES, chain_q):
        command[dof_names.index(name)] = value
    return command


def _live_mount(controller, mount: Parol6MountConfig) -> Parol6MountConfig:
    """``mount`` with the shoulder moved to wherever the carriage currently is.

    The work zone is a half-annulus **about the shoulder**, and with a driven rail
    the shoulder travels up to 1.37 m either way. A fixed mount would report the
    zone the arm had when it was parked at rail centre, so a tool perfectly in
    reach two metres down the counter would read as out of zone -- and the reverse.

    Derived through the mount's own rotation rather than by adding to ``mount_y``,
    so it stays correct if the rail or the yaw is ever re-aimed. ``root_position``
    is the fixed end of it; only the shoulder moves.
    """
    root = np.asarray(mount.root_position, dtype=np.float64)
    offset = np.asarray(mount.rotation_matrix, dtype=np.float64) @ (
        RAIL_AXIS_LOCAL * float(controller.last_rail_position)
    )
    shoulder = root + offset
    return replace(mount, mount_x=float(shoulder[0]), mount_y=float(shoulder[1]))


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

    Written for a specific measured confusion and it is worth recording why. Driven
    live, this arm lifts 3 kg and gives up around 5 kg **at the same masses whether
    it is extended or tucked in**, which is the one thing a shoulder-torque limit
    cannot do -- ``joint2``'s gravity moment scales directly with reach, so anything
    bound by it has to get worse as the arm extends. Something reach-independent is
    binding instead, and the scripted sweeps could not tell which:

    * the **wrist**, ``joint4``/``joint5`` at 1.60 N m against the shoulder's 8.00.
      Measured saturated at every mass from 2 kg up while ``joint2`` sat idle. What
      it carries is the payload's moment about the tool, set by the 0.181 m TCP
      offset and the wrist's tilt -- neither of which changes with reach.
    * the **jaws**, whose grip is friction against a clamp of roughly 31 N a side
      (2000 N/m against the ~15 mm the cube leaves them short of closing), i.e.
      order 4 kg. Also independent of where the arm is pointing.

    Both produce "it drops the load" and look identical from outside. These are the
    four numbers that separate them: which joints are actually at their ceiling, how
    far the jaws are from closing, whether the payload is still rising, and the
    radius the tool is really at when it happens.
    """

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
        # Reported as a fraction of each joint's own ceiling, because the ceilings
        # differ by 5x across the chain and a raw N m column hides that the 1.60 N m
        # wrist is in trouble while the 8.00 N m shoulder is not.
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
            # Distance from the CLOSED endpoint. The jaws are commanded to close
            # fully, so anything they stop short of that on is the thing they are
            # gripping -- and that gap times the drive stiffness is the clamp force
            # holding it. Jaws at the endpoint with a payload present are jaws that
            # closed on nothing.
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

    The sibling of ``_LoadWatch`` and written for the same kind of confusion. With a
    spill on the counter there are three quite different reasons the numbers can sit
    still, and they look identical from the outside: the sponge is not being pressed
    down far enough to touch the film, the sponge is being pressed but the material is
    escaping around its ends, or the arm never picked the sponge up at all.

    So it reports the score, the sponge's underside height relative to the counter --
    which is the press the operator actually controls -- and how far the leftovers
    have spread. ``kitchen_spill_check.py`` measured the escape route: a rigid flat
    face squeezes roughly half a water film out sideways, and the leftovers run well
    past the sponge's own 90 mm band.
    """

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

        Zero for the liquid when the isosurface is on and there are no particle
        positions to read -- ``line()`` says "blind" for that case and this cannot,
        being a number. Callers differencing two of these get 0.0 either way, which
        is honest: an unmeasurable channel shows no change rather than a false one.
        """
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
        # Says where the sponge IS, not who put it there. "pressed" read as though the
        # operator were pressing it, and it is equally true of a sponge sitting
        # untouched on the counter -- which is what it says at startup, every time.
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

    Steps at the fixed physics dt, for the reason ``--scripted-test`` does: headless
    with no rendering the loop runs far faster than real time, so the live loop's
    wall-clock dt clamp would hand each tick ~2 ms instead of a frame's 16.7 and the
    motion per episode would vary with machine load. Recording that would put the
    variation into the dataset.
    """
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

    Sits beside the controller rather than inside it, so recording cannot perturb
    the control law -- the same separation that keeps ``--scripted-test``'s numbers
    reproducible. Everything it reads is already being read for other reasons.
    """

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

        # The action: what the controller COMMANDED this tick, by name. Not the
        # measured position -- a policy has to learn the target the drives were
        # given, which is what teleoperation actually produced, and the two differ
        # by the tracking error the drives are there to close.
        targets = {}
        for name, value in zip(CHAIN_JOINT_NAMES, self.controller._chain_q()):
            targets[name] = float(value)
        if self.controller.jaw_dof_names and self.controller.last_sent_jaw is not None:
            for name in self.controller.jaw_dof_names:
                targets[name] = float(self.controller.last_sent_jaw)
        action = action_vector(self.dof_names, targets)

        liquid_score, dirt_score = self._scores()
        # Reward is the INCREMENT in what has been cleared, so it sums to the final
        # score over an episode and is dense enough for RL to use directly. It is the
        # same sink_score the check asserts on -- physics, not a shaped guess.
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

    **The operator keeps the pad throughout.** ``HandoverSource`` returns ``None``
    whenever no plan is running, which the controller already reads as "the stick
    branch drives" -- so shared control needs no mode inside the control law.

    One file, read once and deleted. There is deliberately no status file to go
    with it: ``--debug-input`` already prints the measured tool pose every second
    and ``_SpillWatch.line`` already prints the leftovers' extent and the score, so
    anything a planner needs to look at is in the session's own output.
    """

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
        """Everything still on the counter, liquid and crumbs pooled.

        Pooled because a stroke pushes whatever is in front of it; the score keeps
        the two apart, the plan does not need to.
        """
        if self.spill_watch is None:
            return []
        points = list(read_particle_positions(self.spill_watch.stage))
        points.extend(self.spill_watch._dirt())
        return leftovers_on_counter(points, surface_z=self.mount.surface_z)

    def rail_goal_step(self) -> None:
        """Walk the carriage toward a commanded position, leash and all.

        Written rather than setting ``rail_target_position`` outright: that field is
        an accumulating target the drive chases, and jumping it 240 mm hands the
        carriage a lead the leash exists to prevent. Stepping it at the trigger's own
        rate reuses ``_advance_rail_target``, so a commanded slide behaves exactly
        like a held trigger and stops the same way.
        """
        if self._rail_goal is None:
            return
        remaining = self._rail_goal - self.controller.rail_target_position
        if abs(remaining) <= 0.002:
            self.controller.rail_target_position = float(self._rail_goal)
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

        Dropping the status file took the only channel that reported it, and a
        planner sequencing one stroke after another has to know the previous one is
        over -- otherwise the next command is refused as 'already running' and the
        loop silently stops.
        """
        if self._was_busy and not self.handover.busy:
            print(f"[parol6_teleop] co-drive: {self.handover.last_note}", flush=True)
            if self.spill_watch is not None:
                print(f"[parol6_teleop] co-drive: {self.spill_watch.line()}", flush=True)
        self._was_busy = self.handover.busy

    def check_reach(self, plan) -> None:
        """Refuse a plan whose poses the arm cannot cover from where it is standing.

        **Measured the hard way.** A stroke derived from the mess ran from world
        y +0.272 to +0.025 while the carriage sat at +0.339; the far end was 0.370 m
        from the shoulder against a 0.3565 m reach, so joint1 saturated, the descent
        stopped, and the sweep pushed nothing while every number except ``zone``
        looked healthy. The zone rides the carriage, so this has to be checked
        against the LIVE mount, not the parked one.
        """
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

        **Measured, never taken from ``SpongeConfig.protrusion``.** That property
        says 24.1 mm, which is where the sponge sits when the pads seat on its top
        50.9 mm. A hand-driven grasp does not have to seat it there: measured live,
        the gap was 121 mm, and it changed by 11 mm over a minute, so the sponge is
        held by friction and creeping. Commanding the config's height with the real
        gap at 121 mm drives the sponge 97 mm through the worktop, which PhysX
        answers by stalling the arm -- a sweep that moves nothing while the tool
        reports it is exactly where it was asked to be.
        """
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
            # The MEASURED prim, not the authored placement. A failed attempt nudges
            # the sponge, so from the second try onward the authored pose is where it
            # used to be -- and the symptom is a grasp that closes beside it.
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
            raise ValueError(f"unknown action {action!r}; want sweep, grasp, waypoints, rail or stop")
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
                # The wrist the OPERATOR left it at, not the homing pose. They chose
                # it while placing the sponge, and rotating it under them would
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

    **Written because inferring it got the answer wrong three times.** A stalled
    descent was blamed on a narrowing jaw opening (the meshes say the slot is a
    constant 47.363 mm), then on a corner catching from yaw error (a 12 mm sponge in
    the same 47 mm slot stalls identically), then on the workspace location (it
    stalls at both azimuths and at the radius the wipe strokes descend through
    happily). Each story was plausible and each cost a run.

    So this reports what is actually *there*: a ladder of overlap queries down the
    tool's own axis, naming every rigid body found. It is a diagnostic, never a
    gate, and it must not take a run down.
    """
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
        # **Across the jaw slot, which is the measurement that matters.** The
        # centreline is where the sponge is *supposed* to be; what decides whether
        # the fingers can descend is what sits out at their inner faces, +-23.68 mm.
        # The spread axis in world comes from the commanded rotation, so this
        # ladder walks the real slot rather than an assumed world axis.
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

    Structurally ``_run_gamepad_session`` with the loop's exit condition swapped:
    the plan finishing ends the run instead of the operator closing the window. It
    steps at the fixed physics dt for the reason ``_run_demo_replay`` does -- headless
    with no rendering the wall-clock dt clamp hands each tick ~2 ms instead of a
    frame's 16.7, so the motion per stroke would vary with machine load, and here
    that would land in the *score*.

    **Reports, never asserts.** ``AGENTS.md`` already refuses ``--spill`` under the
    scripted paths because GPU PBD is not reproducible run to run; a fixed threshold
    here would flake for the same reason.
    """
    physics_dt = float(world.get_physics_dt())
    before = spill_watch.scores() if spill_watch is not None else None
    ticks = 0
    last_report = -1
    # A generous bound rather than a tight one: the leash deliberately holds the
    # target back, so a plan takes as long as the arm needs. This only stops a
    # wedged run from hanging forever.
    budget = max(2000, 400 * len(source.waypoints))
    cycle = 1
    while simulation_app.is_running() and not source.finished and ticks < budget:
        controller.step(physics_dt)
        if tap is not None:
            tap.sample()
        world.step(render=render)
        ticks += 1
        if source.finished and ARGS.auto_loop:
            # Report the cycle's own score before restarting, so a long run reads as
            # a series of measurements rather than one number at the end. The spill
            # is NOT reseeded, so later cycles legitimately clear less.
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
            # floor/sat/ik together, because a stalled descent has three quite
            # different causes that one error number cannot tell apart: the floor
            # clamped it, a joint ran out, or the solver refused the pose.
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
        # Clamped so a single tick can never be charged for more than one physics
        # step's worth of motion: a debugger pause or a slow frame must not turn
        # into one huge jump once multiplied through step()'s dt scaling.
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
        # **On --vr this is not optional, and its absence is why the arm was dead.**
        # `TeleopManager._on_update` -- the ONLY thing that ever calls the head or
        # controller observers -- is registered against
        # `omni.kit.app.GLOBAL_EVENT_UPDATE`, and `world.step()` does not dispatch
        # that event at any render cadence. At the default --render-every 1,
        # `should_render` is True on every tick, so the old `if not should_render`
        # guard meant `simulation_app.update()` was never reached and the observers
        # never fired for the whole session: a perfect stereo picture attached to an
        # arm that cannot be driven.
        #
        # Measured by A/B on --vr-emulate, same schedule, one line the difference:
        #
        #   world.step() + simulation_app.update()  -> 650 callbacks, arm tracks
        #   world.step() alone                      -> 0 callbacks in every phase
        #
        # Scoped to ARGS.vr so the gamepad and keyboard paths keep their recorded
        # numbers -- they read input through carb, not through this event.
        if not should_render or ARGS.vr:
            simulation_app.update()
        if co_drive is not None:
            co_drive.poll(float(world.get_physics_dt()))
        if ARGS.debug_input and now - last_debug >= 1.0:
            last_debug = now
            print(_debug_line(controller, mount), flush=True)
            print(load_watch.line(), flush=True)
            if spill_watch is not None:
                print(spill_watch.line(), flush=True)


class _SyntheticVRController:
    """A stand-in for one OpenXR controller snapshot, for ``--vr-scripted-test``.

    Shaped to what ``select_valid_grip_pose`` and ``Parol6VRSnapshot.update`` read
    off the real object -- ``grip_pose.pose.position/.orientation`` and ``inputs`` --
    so the synthetic path exercises the SAME snapshot code as the headset, not a
    parallel one. There is no Quest attached to this machine, so a stub that skipped
    the snapshot would be testing nothing worth testing.
    """

    class _Vec:
        def __init__(self, x, y, z, w=None):
            self.x, self.y, self.z = float(x), float(y), float(z)
            if w is not None:
                self.w = float(w)

    class _Pose:
        def __init__(self, position, orientation):
            self.position, self.orientation, self.is_valid = position, orientation, True

    class _PoseWrapper:
        def __init__(self, pose):
            self.pose, self.is_valid = pose, True

    class _Inputs:
        def __init__(self, trigger, squeeze, thumbstick_x):
            self.trigger_value = float(trigger)
            self.squeeze_value = float(squeeze)
            self.thumbstick_x = float(thumbstick_x)
            self.secondary_click = False

    def __init__(self, position, orientation_xyzw, *, trigger=0.0, squeeze=0.0, stick=0.0):
        pose = self._Pose(
            self._Vec(*position), self._Vec(*orientation_xyzw)
        )
        self.grip_pose = self._PoseWrapper(pose)
        self.aim_pose = self._PoseWrapper(pose)
        self.inputs = self._Inputs(trigger, squeeze, stick)


def _vr_schedule() -> list[tuple[str, int, dict]]:
    """A synthetic hand path, in raw OpenXR axes.

    OpenXR is Y-up and -Z-forward; ``openxr_pose_to_base`` converts it. The moves
    below are therefore written as the operator experiences them and the assertions
    are made in world axes after the whole chain -- conversion, mount rotation,
    calibration, IK and PhysX -- which is the only way the 180 degree mount yaw gets
    tested rather than assumed.
    """
    return [
        ("idle_unclutched", 40, dict(d=(0.0, 0.0, 0.0), squeeze=0.0)),
        ("clutch_engage", 20, dict(d=(0.0, 0.0, 0.0), squeeze=1.0)),
        # Hand moves right in OpenXR +X. After the conversion and the mount's 180
        # degree yaw this must come out as world -X... which is toward the counter.
        ("hand_+X", 60, dict(d=(0.10, 0.0, 0.0), squeeze=1.0)),
        ("hold", 40, dict(d=(0.10, 0.0, 0.0), squeeze=1.0)),
        # Hand up. A yaw cannot touch Z, so this must stay world +Z either way --
        # which is exactly why it is the control for the two axes that do flip.
        ("hand_up", 60, dict(d=(0.10, 0.08, 0.0), squeeze=1.0)),
        ("grip_close", 40, dict(d=(0.10, 0.08, 0.0), squeeze=1.0, trigger=1.0)),
        ("grip_open", 40, dict(d=(0.10, 0.08, 0.0), squeeze=1.0, trigger=0.0)),
        # Release: the arm must LATCH, not drift, and the hand may then be moved
        # freely without the arm following. That is the clutch's whole purpose.
        ("clutch_release", 40, dict(d=(0.10, 0.08, 0.0), squeeze=0.0)),
        ("moved_while_out", 60, dict(d=(-0.15, -0.05, 0.0), squeeze=0.0)),
        ("still_out", 40, dict(d=(-0.15, -0.05, 0.0), squeeze=0.0)),
        # Re-engage from the new hand position: the arm must NOT jump, because
        # engaging re-calibrates onto wherever the tool actually is.
        ("re_engage", 60, dict(d=(-0.15, -0.05, 0.0), squeeze=1.0)),
        ("rail_+", 60, dict(d=(-0.15, -0.05, 0.0), squeeze=1.0, stick=1.0)),
        ("rail_still", 90, dict(d=(-0.15, -0.05, 0.0), squeeze=1.0)),
    ]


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
        # 90 ticks, not 30, from here down. **The carriage coasts.** Every earlier
        # still phase follows motion the arm made with its own joints, which stop
        # within a tick or two of the target being latched. The rail is a 0.25 m/s
        # axis carrying the whole arm, and arresting it takes about a second:
        # measured, a 30-tick still after a slide was still moving 4.8 mm through
        # its own second half, which the latch assertion reads -- correctly -- as
        # "not settled". joint1_limit needs the same room even though it commands
        # no slide, because the redundant solver runs the rail there of its own
        # accord to relieve the stop.
        ("still", 90, cmd()),
        # The rail. Last on purpose: it arrives with joint1 against its stop, which
        # is the state the rail exists to get the arm out of, and it is the one
        # phase whose motion the arm cannot deliver on its own.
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


# Where the operator's eyes end up, and what they face. **Derived from the mount,
# not chosen.** The shoulder sits at world (0.375, 0.000, 0.927) and the arm is yawed
# 180 deg, so it faces world -X; its work band is world x 0.17..0.34, y -0.25..+0.25
# on a counter top at z 0.927. Facing -X with +Z up puts the arm's own LEFT at world
# -Y and its REAR at world +X, so a left-rear three-quarter view is
#
#     eye = shoulder + (+0.40 rear, -0.35 left, +0.35 up)
#
# 0.64 m from the shoulder on the diagonal. The first version of these numbers stood
# the operator 0.78 m straight back and 0.62 m up, dead centre in Y, and read as
# "far, top left" from the headset -- too far to work in and, because the seed below
# used to set position only, at whatever heading the operator happened to be facing.
# These are the *defaults* for --xr-eye-position and --xr-look-at; _validate_args
# resolves the flags against them, so the view is tunable without a rebuild.
XR_EYE_POSITION = (0.70, -0.55, 1.30)
XR_LOOK_AT = (0.20, 0.0, 1.00)

# **The seeded anchor is a FLOOR origin, not an eye.** CloudXR reports a
# stage/floor-relative head pose, so the operator's own standing height stacks on
# top of whatever the anchor is set to: seeding the anchor at eye height 1.28 put
# them ~1.5 m higher again, reported from the headset as "right above the bot".
# The calibrated path never has this problem -- compute_xr_anchor() subtracts the
# measured head position -- so this constant only exists for the seed, which by
# definition runs before any head pose is available. Subtracting it keeps
# --xr-eye-position meaning the same thing on both paths.
ASSUMED_STANDING_EYE_M = 1.55


def _start_stereo_xr() -> None:
    """Select and start Kit's stereo VR display. **Must run before TeleopManager.**

    This is the step whose absence produces "the GUI opens on the laptop, not in
    VR, although the headset is connected". ``TeleopManager`` owns tracking and the
    controller callbacks; it does **not** start the XR display. Connect only the
    manager and Kit keeps rendering the ordinary desktop viewport while CloudXR
    receives an empty stream -- the headset is genuinely connected, and there is
    simply nothing being drawn for it.

    Ported from ``rebot_vr_teleop._start_stereo_xr``, including the two ordering
    quirks it records: the profile has to be selected **before** the global enable,
    and XR 109 can reset an early per-profile request, so ``enabled`` is toggled off
    and on with a Kit update in between.
    """
    import carb
    import omni.kit.app

    try:
        from omni.kit.xr.core import XRCore, XRSettings
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError(
            f"Isaac Sim XR Core is unavailable under {XR_EXPERIENCE}. The desktop "
            "experience does not load omni.kit.xr at all, so this usually means the "
            "wrong .kit file was selected rather than a broken install"
        ) from exc

    extension_manager = omni.kit.app.get_app().get_extension_manager()
    required = ("omni.kit.xr.core", "omni.kit.xr.system.openxr")
    missing = [n for n in required if not extension_manager.is_extension_enabled(n)]
    if missing:
        raise RuntimeError(f"Stereo XR extensions are not enabled: {missing}")

    xr_core = XRCore.get_singleton()
    if xr_core is None:
        raise RuntimeError("XR Core did not initialize; refusing to run tracking-only")
    xr_settings = XRSettings.get_singleton()

    deadline = time.monotonic() + 15.0
    profiles: set[str] = set()
    systems: set[str] = set()
    while simulation_app.is_running() and time.monotonic() < deadline:
        profiles = {str(n) for n in xr_core.get_profile_name_list()}
        systems = {str(n) for n in xr_core.get_system_names()}
        if "vr" in profiles and "OpenXR" in systems:
            break
        simulation_app.update()
    if "vr" not in profiles or "OpenXR" not in systems:
        raise RuntimeError(
            "Stereo XR did not register the required profile/system: "
            f"profiles={sorted(profiles)} systems={sorted(systems)}. Is CloudXR "
            "running, and was its environment sourced before Isaac Sim started?"
        )

    xr_settings.set_setting("persistent/activeProfile", "vr")
    xr_settings.set_setting(("profile/persistent/system/display", "vr"), "OpenXR")
    # **These two are a VRAM budget, not a taste setting**, and they are the one
    # place the B601's numbers must not be copied. Its "quality" + 0.9 asked for a
    # 4096x3584 RGBA8 swapchain *per eye*; the bench scene fits that on the 8 GB dev
    # card and this cell does not, because CloudXR's own runtime already holds ~2 GB
    # and --spill puts a PBD fluid on the same GPU. Measured: two identical runs
    # reached "Running XR" and "OpenXR: Connected", then died 72 s in inside
    # CreateRtxHydraEngineWithFlags with
    #
    #   [omni.rtx] Out of GPU memory allocating resource 'XR Shareable Swapchain
    #   Texture - display: hmdRight aov: LdrColor resolution: 4096 x 3584 ...'
    #   VkResult: ERROR_OUT_OF_DEVICE_MEMORY
    #
    # and a crash report tagged gpuOutOfMemory='oom'. Note the failure is a *crash*,
    # not an exception -- Kit dies in the renderer, so nothing here can catch it and
    # the only defence is not asking for the allocation in the first place.
    xr_settings.set_setting(
        ("profile/persistent/renderQuality", "vr"), ARGS.xr_render_quality
    )
    xr_settings.set_setting(("profile/persistent/device/requestQuadviewMode", "vr"), False)
    xr_settings.set_setting(
        ("profile/persistent/render/resolutionMultiplier", "vr"),
        float(ARGS.xr_resolution_scale),
    )
    xr_settings.set_setting("enabled", False)
    simulation_app.update()
    xr_settings.set_setting("enabled", True)

    print(
        "[parol6_teleop] starting stereo XR display (waiting for headset frames); "
        f"renderQuality={ARGS.xr_render_quality} resolutionMultiplier="
        f"{float(ARGS.xr_resolution_scale):.2f}"
        + (
            " -- note --spill puts a PBD fluid on the same GPU as the stereo "
            "swapchains and CloudXR's runtime"
            if ARGS.spill
            else ""
        ),
        flush=True,
    )

    def _waiting() -> bool:
        message = str(carb.settings.get_settings().get("/xr/status/message") or "")
        return message.strip().lower() in {"waiting for connection", "no xr system"}

    display_deadline = time.monotonic() + 15.0
    while simulation_app.is_running() and time.monotonic() < display_deadline:
        if (
            xr_core.get_current_profile_name() == "vr"
            and xr_core.is_xr_enabled()
            and xr_core.is_xr_display_enabled()
            and not _waiting()
        ):
            break
        simulation_app.update()

    profile = xr_core.get_current_profile_name()
    enabled = xr_core.is_xr_enabled()
    display = xr_core.is_xr_display_enabled()
    message = str(carb.settings.get_settings().get("/xr/status/message") or "")
    print(
        f"[parol6_teleop] XR state: profile={profile!r} enabled={enabled} "
        f"display={display} status={message or 'none'}",
        flush=True,
    )
    if profile != "vr" or not enabled or not display or _waiting():
        raise RuntimeError(
            "Stereo XR display is not ready: "
            f"profile={profile!r} enabled={enabled} display={display} "
            f"status={message or 'none'} "
            f"error={carb.settings.get_settings().get('/xr/status/error') or 'none'}"
        )


def _configure_xr_view(manager, head_snapshot, world, *, render: bool) -> None:
    """Put the operator's eyes at a stable viewpoint on the cell.

    Without this the XR anchor sits at the world origin, which for this cell is
    inside the counter. Calibrated from the live headset pose so that wherever the
    operator is physically standing becomes ``--xr-eye-position`` looking at
    ``--xr-look-at``.

    **Seed first, calibrate second, and never die with the operator inside a
    cabinet.** The B601 waits for a head pose before touching the anchor at all,
    which is safe *on its stage* -- a bare table in open space, where
    ``TeleopManager``'s default anchor at the world origin still shows you the room.
    It is not safe here. Measured off a live session:

        [Teleop][Anchor] Created at '/World/XRAnchor', pos=(0.0, 0.0, 0.0), mode=fixed
        [parol6_teleop] OpenXR: Connected
        (no "XR view calibrated" line ever printed)

    The origin of this cell is floor level directly under the counter body, so from
    the instant the stereo display comes up until a head pose arrives the operator
    is inside solid geometry looking at black -- and if the head observer never
    fires, the old code spent the whole calibration timeout there and then raised,
    which reads as "it connects and stays blank". Seeding the anchor at the
    requested eye costs nothing, is strictly better than the origin however the
    runtime reports head pose, and turns a fatal timeout into a usable session on a
    slightly-off view. Same code as the B601, different scene, opposite outcome.
    """
    if manager.xr_anchor is None:
        raise RuntimeError("TeleopManager connected without creating an XR anchor")
    # **Seed the heading as well as the position.** Setting only the position leaves
    # the anchor's rotation at identity, so the operator's world heading is whatever
    # direction they happen to be physically facing -- which is why the seeded view
    # was reported as being off to the "left" even though eye and look_at are both on
    # y=0. A yaw-only rotation about Z, taken straight from the eye->look_at bearing,
    # is defined without needing a head pose at all. The full calibration below still
    # supersedes it the moment one arrives; this is the floor, not the answer.
    # set_anchor_rot takes XYZW -- the B601 reads its yaw back as
    # 2*atan2(q[2], q[3]), which is z and w.
    bearing = np.arctan2(
        ARGS.xr_look_at[1] - ARGS.xr_eye_position[1],
        ARGS.xr_look_at[0] - ARGS.xr_eye_position[0],
    )
    manager.xr_anchor.set_anchor_rot(
        (0.0, 0.0, float(np.sin(bearing / 2.0)), float(np.cos(bearing / 2.0)))
    )
    seed = (
        float(ARGS.xr_eye_position[0]),
        float(ARGS.xr_eye_position[1]),
        float(ARGS.xr_eye_position[2]) - ASSUMED_STANDING_EYE_M,
    )
    manager.set_xr_anchor_pos(seed)
    print(
        f"[parol6_teleop] XR anchor seeded at {tuple(round(v, 3) for v in seed)} "
        f"(eye {ARGS.xr_eye_position} less the assumed {ASSUMED_STANDING_EYE_M} m "
        "standing height, because the runtime's head pose is floor-relative) facing "
        f"{ARGS.xr_look_at} (bearing {np.degrees(bearing):+.1f} deg) so the operator is "
        "never at the world origin, which in this cell is inside the counter; refining "
        "from the live headset pose next",
        flush=True,
    )

    deadline = time.monotonic() + ARGS.calibration_timeout
    while simulation_app.is_running():
        if (
            head_snapshot.raw_position is not None
            and head_snapshot.raw_orientation_xyzw is not None
        ):
            position, orientation = compute_xr_anchor(
                head_snapshot.raw_position,
                head_snapshot.raw_orientation_xyzw,
                ARGS.xr_eye_position,
                ARGS.xr_look_at,
            )
            if manager.xr_anchor is None:
                raise RuntimeError("TeleopManager connected without creating an XR anchor")
            # Rotation first, then translation: the combined transform is what puts
            # the current raw head pose exactly at the requested eye.
            manager.xr_anchor.set_anchor_rot(tuple(float(v) for v in orientation))
            manager.set_xr_anchor_pos(tuple(float(v) for v in position))
            yaw_deg = np.degrees(2.0 * np.arctan2(orientation[2], orientation[3]))
            print(
                f"[parol6_teleop] XR view calibrated: eye={ARGS.xr_eye_position} "
                f"look_at={ARGS.xr_look_at} anchor={tuple(np.round(position, 4))} "
                f"yaw={yaw_deg:+.1f}deg",
                flush=True,
            )
            return
        _pump_teleop_observers(world, render=render)
        if time.monotonic() >= deadline:
            # Not fatal any more -- the seeded anchor above is already a usable
            # viewpoint, and killing a connected headset over a missing head pose
            # throws away a working session for a view that is merely uncalibrated.
            print(
                "[parol6_teleop] WARNING: no valid headset pose after "
                f"{ARGS.calibration_timeout:.0f}s, so the XR view keeps the seeded "
                f"anchor at {ARGS.xr_eye_position} and is NOT calibrated to where you "
                "are standing. Diagnostics: "
                f"callbacks={head_snapshot.callback_count} "
                f"state={head_snapshot.last_tracking_state}",
                flush=True,
            )
            return


def _wait_for_right_controller(snapshot, world, *, render: bool) -> None:
    """Block until the right controller reports a valid grip pose.

    Ported from ``rebot_vr_teleop``'s equivalent, which this path had dropped. Two
    reasons it is not merely cosmetic:

    * it keeps stepping with ``world.step(render=render)`` rather than idling, so XR
      frames go on being submitted while the operator picks the controller up -- a
      stalled stream at exactly this moment reads as a dead session;
    * a headset that streams a picture but never delivers a *grip* pose otherwise
      surfaces as "the arm does not respond to the clutch", with nothing said about
      tracking. ``select_valid_grip_pose`` deliberately never substitutes the aim
      pose, so this is a real and silent state.
    """
    deadline = time.monotonic() + ARGS.calibration_timeout
    while simulation_app.is_running():
        if snapshot.position is not None and snapshot.orientation is not None:
            print(
                "[parol6_teleop] right controller ready; hold right grip to engage "
                "and rebase the tool target",
                flush=True,
            )
            return
        _pump_teleop_observers(world, render=render)
        if time.monotonic() >= deadline:
            # **Warn, never raise.** Killing a connected headset because the operator
            # has not picked the controller up yet throws away a working stereo
            # session, and that is exactly what it did: a live run reached
            # "Running XR" and "OpenXR: Connected", then died here on
            # "Timed out waiting for a valid right controller grip pose". The
            # display and the tracking are separate concerns and only one of them
            # is broken.
            print(
                "[parol6_teleop] WARNING: no valid right controller grip pose after "
                f"{ARGS.calibration_timeout:.0f}s -- the picture is live but the arm "
                "will not respond until one arrives. Diagnostics: "
                f"callbacks={snapshot.callback_count} source={snapshot.pose_source} "
                f"state={snapshot.last_tracking_state}",
                flush=True,
            )
            return


def _run_vr_emulated_test(world, controller, source, snapshot, tool, mount) -> int:
    """Drive the arm through the REAL ``TeleopManager`` with emulated input.

    **This is the check that covers the plumbing ``--vr-scripted-test`` skips.**
    That test calls ``snapshot.update()`` directly, so it proves the conversion, the
    solver and PhysX and says nothing about how a pose gets from the headset into the
    snapshot. The live failure was entirely in that gap: the stereo display ran
    perfectly while both observers reported ``callbacks=0``.

    ``TeleopManager.set_debug_tracking(True)`` is the extension's own emulation mode.
    It subscribes the same ``_on_update`` observer to
    ``omni.kit.app.GLOBAL_EVENT_UPDATE`` and routes through ``_on_update_debug``,
    which calls ``_notify_controller_inputs_observers`` exactly as the live path
    does -- so the thing under test here is the real one.

    Two seams are real and are handled rather than papered over:

    * ``_DebugControllerSnapshot`` carries **only** ``inputs``; debug mode sources
      pose from marker prims and never attaches a ``grip_pose``, so
      ``select_valid_grip_pose`` would return None and nothing would move. The
      observer below therefore takes the *inputs* from the manager (the path under
      test) and supplies the *pose* from the schedule.
    * The extension exposes setters for the trigger, thumbstick and clicks but
      **none for squeeze**, which is this project's motion clutch. It is set on the
      dataclass field directly, which is what a harness may do and shipped code
      may not.
    """
    from isaacsim.replicator.teleop import CoordinateSystem, TeleopManager

    identity_xyzw = (0.0, 0.0, 0.0, 1.0)
    origin = np.array([0.0, 1.2, -0.4], dtype=np.float64)
    state = {"delta": np.zeros(3, dtype=np.float64)}

    manager = TeleopManager()
    manager.set_coordinate_system(CoordinateSystem.ISAAC_SIM)

    def observer(left_ctrl, right_ctrl) -> None:
        left_inputs = getattr(left_ctrl, "inputs", None)
        right_inputs = getattr(right_ctrl, "inputs", None)
        snapshot.update(
            _SyntheticVRController(
                origin,
                identity_xyzw,
                stick=float(getattr(left_inputs, "thumbstick_x", 0.0)),
            ),
            _SyntheticVRController(
                origin + state["delta"],
                identity_xyzw,
                trigger=float(getattr(right_inputs, "trigger_value", 0.0)),
                squeeze=float(getattr(right_inputs, "squeeze_value", 0.0)),
            ),
        )

    manager.add_controller_inputs_observer(observer)
    manager.set_debug_tracking(True)
    if not manager.debug_tracking_enabled:
        raise RuntimeError("TeleopManager refused debug tracking; cannot emulate the controller")
    print(
        "[parol6_teleop] emulating the Quest through TeleopManager debug tracking: "
        "inputs travel the real observer path, pose comes from the schedule",
        flush=True,
    )

    physics_dt = float(world.get_physics_dt())
    failures: list[str] = []
    results: dict[str, dict] = {}

    for label, ticks, spec in _vr_schedule():
        start = _as_numpy(tool.get_world_poses()[0])[0].copy()
        start_rail = controller.last_rail_position
        before_callbacks = snapshot.callback_count
        state["delta"] = np.asarray(spec["d"], dtype=np.float64)
        manager.set_debug_thumbstick("left", x=float(spec.get("stick", 0.0)))
        manager.set_debug_trigger("right", float(spec.get("trigger", 0.0)))
        # No public setter exists for squeeze; see the docstring.
        manager._debug_right_snapshot.inputs.squeeze_value = float(spec.get("squeeze", 0.0))
        for _ in range(ticks):
            controller.step(physics_dt)
            _pump_teleop_observers(world, render=False)
        end = _as_numpy(tool.get_world_poses()[0])[0]
        results[label] = {
            "moved": end - start,
            "rail": controller.last_rail_position - start_rail,
            "callbacks": snapshot.callback_count - before_callbacks,
            "clutch": source.clutch_active,
        }
        print(
            f"[parol6_teleop] emu phase={label:<16} moved=[{results[label]['moved'][0]:+.4f} "
            f"{results[label]['moved'][1]:+.4f} {results[label]['moved'][2]:+.4f}] "
            f"rail={results[label]['rail']:+.4f} callbacks={results[label]['callbacks']:<4} "
            f"clutch={int(source.clutch_active)} ik_err={controller.last_ik_error:.2e}",
            flush=True,
        )

    manager.set_debug_tracking(False)
    manager.remove_controller_inputs_observer(observer)

    def check(condition, message):
        if not condition:
            failures.append(f"FAIL: {message}")

    # 1. **The assertion this whole mode exists for.** The live symptom was
    # callbacks=0 with the display running; anything above zero means the
    # TeleopManager -> observer -> snapshot path is intact.
    total = snapshot.callback_count
    check(
        total > 0,
        "TeleopManager never invoked the controller observer (callbacks=0). The arm "
        "cannot be driven no matter how good the picture is -- this is the live fault",
    )
    check(
        all(r["callbacks"] > 0 for r in results.values()),
        "the observer stopped firing partway through: "
        + ", ".join(f"{k}={v['callbacks']}" for k, v in results.items() if v["callbacks"] == 0),
    )
    # 2. The clutch still gates motion through this path.
    check(
        float(np.linalg.norm(results["idle_unclutched"]["moved"])) < 0.002,
        f"the arm moved {np.linalg.norm(results['idle_unclutched']['moved']) * 1000:.1f} mm "
        "with the clutch OUT",
    )
    # 3. The mount rotation, end to end: OpenXR +X must reach world -Y.
    hand = results["hand_+X"]["moved"]
    check(
        hand[1] < -0.01,
        f"a hand movement along OpenXR +X moved the tool {hand[1]:+.4f} m in world Y; "
        "it must be NEGATIVE",
    )
    # 4. And the control: a yaw about Z cannot change the vertical axis.
    check(
        results["hand_up"]["moved"][2] > 0.01,
        f"raising the hand moved the tool {results['hand_up']['moved'][2]:+.4f} m in world Z",
    )
    # 5. The left thumbstick reaches the rail through the manager's own inputs.
    check(
        abs(results["rail_+"]["rail"]) > 0.05,
        f"the emulated left thumbstick moved the carriage {results['rail_+']['rail']:+.4f} m; "
        "the rail channel is not reaching the controller",
    )

    for line in failures:
        print(line, flush=True)
    if failures:
        print(f"FAIL: parol6 vr-emulate -- {len(failures)} check(s) failed", flush=True)
        return 1
    print(
        f"PASS: parol6 vr-emulate -- TeleopManager delivered {total} controller "
        "callbacks through its real observer path; the clutch gates motion, the 180 "
        "degree mount rotation is applied, and the thumbstick drives the rail",
        flush=True,
    )
    return 0


def _pump_teleop_observers(world, *, render: bool) -> None:
    """Advance the sim AND dispatch Kit's global update event.

    **This is what makes the head and controller observers fire at all.**
    ``TeleopManager._on_update`` is registered with
    ``carb.eventdispatcher ... observe_event(omni.kit.app.GLOBAL_EVENT_UPDATE)``
    and is the only thing that ever calls ``_notify_head_observers`` or
    ``_notify_controller_inputs_observers``. Stepping physics alone does not
    dispatch that event -- ``rebot_vr_teleop`` records the same fact for its
    reduced-render cadence -- so a wait loop built only on ``world.step()`` can
    spin its whole timeout while the observers are never invoked once. Measured
    on a live headset: ``callbacks=0`` for both head and controller after 30 s,
    with the stereo display running perfectly the whole time.
    """
    world.step(render=render)
    simulation_app.update()


def _run_vr_scripted_test(world, controller, source, snapshot, tool, mount) -> int:
    """Replay a synthetic hand path through the real VR source and controller.

    Asserts and exits non-zero. There is no headset on this machine, so this is the
    only check this path has -- and it deliberately runs the *real* snapshot, source,
    conversion, controller and PhysX rather than a parallel stub, because the thing
    most likely to be wrong is the frame handling and a stub would reproduce whatever
    mistake the implementation made.
    """
    origin = np.array([0.0, 1.2, -0.4], dtype=np.float64)
    identity_xyzw = (0.0, 0.0, 0.0, 1.0)
    physics_dt = float(world.get_physics_dt())
    failures: list[str] = []
    results: dict[str, dict] = {}

    for label, ticks, spec in _vr_schedule():
        start = _as_numpy(tool.get_world_poses()[0])[0].copy()
        start_rail = controller.last_rail_position
        delta = np.asarray(spec["d"], dtype=np.float64)
        for _ in range(ticks):
            snapshot.update(
                _SyntheticVRController(
                    origin, identity_xyzw, stick=spec.get("stick", 0.0)
                ),
                _SyntheticVRController(
                    origin + delta,
                    identity_xyzw,
                    trigger=spec.get("trigger", 0.0),
                    squeeze=spec.get("squeeze", 0.0),
                ),
            )
            controller.step(physics_dt)
            world.step(render=False)
        end = _as_numpy(tool.get_world_poses()[0])[0]
        moved = end - start
        results[label] = {
            "moved": moved,
            "rail": controller.last_rail_position - start_rail,
            "clutch": source.clutch_active,
            "jaw": controller.last_sent_jaw,
        }
        print(
            f"[parol6_teleop] vr phase={label:<16} moved=[{moved[0]:+.4f} {moved[1]:+.4f} "
            f"{moved[2]:+.4f}] rail={results[label]['rail']:+.4f} "
            f"clutch={int(source.clutch_active)} ik_err={controller.last_ik_error:.2e} "
            f"min_sv={controller.min_singular_value:.3e} sat={controller.last_saturated_joints}",
            flush=True,
        )

    def check(condition, message):
        if not condition:
            failures.append(f"FAIL: {message}")

    # 1. The clutch. Out means nothing moves, however the hand waves about.
    check(
        float(np.linalg.norm(results["idle_unclutched"]["moved"])) < 0.002,
        f"the arm moved {np.linalg.norm(results['idle_unclutched']['moved']) * 1000:.1f} mm "
        "with the clutch OUT; the grip button is the only thing that may enable motion",
    )
    check(
        float(np.linalg.norm(results["moved_while_out"]["moved"])) < 0.005,
        f"the arm followed the hand {np.linalg.norm(results['moved_while_out']['moved']) * 1000:.1f} mm "
        "while the clutch was released; repositioning the hand must not move the arm",
    )
    check(
        float(np.linalg.norm(results["still_out"]["moved"])) < 0.002,
        "the arm did not settle with the clutch out",
    )

    # 2. **The mount rotation.** This is the assertion this whole path turns on.
    # The hand goes +X in OpenXR; the arm is yawed 180 degrees, so the tool must go
    # world -X. Without controller_pose_to_root it goes +X and everything still
    # "works" -- just backwards, which is the failure the B601's own docstring
    # predicts for a rotated mount.
    # Traced end to end: OpenXR +X -> base -Y (openxr_pose_to_base) -> solver +Y
    # (the 180 degree mount rotation) -> world -Y (back out through the same mount).
    # **Without controller_pose_to_root the middle step is skipped and it arrives at
    # world +Y instead**, so the sign of this one number is the whole test.
    hand = results["hand_+X"]["moved"]
    check(
        hand[1] < -0.01,
        f"a hand movement along OpenXR +X moved the tool {hand[1]:+.4f} m in world Y. "
        "It must be NEGATIVE. OpenXR +X converts to base -Y, and the mount's 180 degree "
        "yaw is what turns that into world -Y; a POSITIVE number means "
        "controller_pose_to_root was skipped and the operator's left/right and "
        "forward/back are both inverted",
    )
    # 3. ...and the control: a yaw cannot touch Z, so up must stay up.
    up = results["hand_up"]["moved"]
    check(
        up[2] > 0.01,
        f"raising the hand moved the tool {up[2]:+.4f} m in world Z; a yaw about Z "
        "cannot change the vertical axis, so this one must NOT flip",
    )

    # 4. The jaws, through the trigger.
    check(results["grip_close"]["jaw"] is not None, "the jaws were never driven")
    if results["grip_close"]["jaw"] is not None:
        check(
            results["grip_close"]["jaw"] > results["grip_open"]["jaw"],
            f"the trigger did not close the jaws (closed={results['grip_close']['jaw']:.4f}, "
            f"open={results['grip_open']['jaw']:.4f}); this jaw travels 0 open to 0.024 "
            "closed, the opposite sense to the B601's",
        )

    # 5. Re-engaging must not jump: the calibration is retaken on the measured pose.
    jump = float(np.linalg.norm(results["re_engage"]["moved"]))
    check(
        jump < 0.08,
        f"re-engaging the clutch jumped the tool {jump * 1000:.0f} mm. The hand moved "
        "while it was out, so engaging must re-calibrate onto where the arm IS rather "
        "than resuming the old offset",
    )

    # 6. The rail, on the left stick.
    check(
        results["rail_+"]["rail"] > 0.02,
        f"the left thumbstick moved the carriage {results['rail_+']['rail']:+.4f} m",
    )
    # The tool has to RIDE the carriage. It is the absolute path's own failure mode:
    # the target is recomputed from the calibration every tick, so without the
    # accumulated rail offset the arm is left behind and fights the slide.
    ride = results["rail_+"]["moved"][1] / max(1e-9, results["rail_+"]["rail"])
    check(
        ride > 0.7,
        f"the carriage moved {results['rail_+']['rail']:+.4f} m but the tool only "
        f"{results['rail_+']['moved'][1]:+.4f} m along it ({ride:.2f} of it). The hand's "
        "target must ride the rail, or the arm is solving against a target the carriage "
        "keeps moving out from under it",
    )
    check(
        abs(results["rail_still"]["rail"]) < 0.02,
        f"the carriage kept travelling {results['rail_still']['rail']:+.4f} m after the "
        "stick was centred; it coasts, but not this far",
    )

    for failure in failures:
        print(failure, flush=True)
    if failures:
        print(f"FAIL: parol6 vr -- {len(failures)} check(s) failed", flush=True)
        return 1
    print(
        "PASS: parol6 vr -- clutch gates motion, the 180 degree mount rotation is "
        "applied (hand OpenXR +X -> tool world -Y while up stays up), the trigger "
        "works the jaws, re-engaging does not jump, and the tool rides the rail",
        flush=True,
    )
    return 0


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

        # The carriage's own excursion, on EVERY row. It used to print only on the
        # rail rows, and that was the blind spot: a row can move the tool exactly
        # where it should while the redundant solver quietly delivers it by sliding
        # the base. The operator sees the robot travel; the tool delta does not.
        # Reported live before it was reported here.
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
            # The whole-phase bound gets the carriage's stopping distance added to
            # it, and ONLY when the carriage was actually moving into this phase.
            # The rail is a 0.25 m/s axis carrying a 6 kg robot: releasing the
            # trigger re-bases its target onto the measured position immediately,
            # but a position drive still needs about three ticks to arrest it, and
            # it coasts ~13 mm doing so. That is the drive, not the latch -- and the
            # settled-half check above, which stays at 1 mm, is the assertion that
            # actually guarantees the latch holds. Measured: 13.29 mm total, of
            # which 0.49 mm in the settled half.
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

        if name in ("+rail", "-rail"):  # A12
            # Three separate claims, and reporting them together is the point --
            # CLAUDE.md's "report FK error, joint error and tool error separately"
            # lesson, applied to the axis this time. The carriage has to move, the
            # TOOL has to move with it, and it has to go the way it was asked.
            # Any one alone can pass while the axis is wrong: the solver is free to
            # answer a slide with arm joints (rail still, tool moves), and a sign
            # error moves both, in perfect agreement, backwards.
            sign = 1.0 if name == "+rail" else -1.0
            rail_moved = controller.last_rail_position - start_rail
            end_world = np.asarray(
                _as_numpy(tool.get_world_poses()[0])[0], dtype=np.float64
            )
            world_moved = end_world - start_world
            commanded = sign * controller.rail_speed * phase_dt
            # World +Y, which is the counter's own length. Asserted in WORLD terms
            # on purpose: the solver frame cannot see a sign error in the mount's
            # yaw, and the operator lives in world.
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

    from arm_ik import PinocchioArmIK
    from kitchen_scene import build_kitchen
    from parol6_rail import build_parol6_rail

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
        # PBD runs on the GPU or not at all. Authored here and read back after
        # World(), which overwrites it from its own physics device -- see below.
        # Only under --spill: every recorded number on this path was taken on the
        # default device and none of them should move because a flag exists.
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

    # The stick heading is projected onto "the horizontal plane" of the SOLVER's
    # root frame, and the tool floor is a world height. Both are only meaningful
    # while the mount adds no rotation, so it is asserted rather than assumed.
    verify_mount_frame(stage, mount)

    # **device="cuda" under --spill, and the two settings that come with it.** PBD
    # particles are GPU-only, and Isaac's World writes the physics device's own
    # broadphase and GPU-dynamics flags over whatever the stage authored -- so the
    # device is what has to be right, not the authoring. Enabling it then turns Fabric
    # on and sets /physics/suppressReadback, and BOTH stop particle positions reaching
    # USD, which is the only way this reads them. Measured on kitchen_spill_check:
    # with either one left alone the puddle simulates perfectly and reads back frozen
    # at its seed, with nothing reporting anything.
    #
    # Left entirely alone without --spill, so the default path and every number
    # recorded on it are untouched.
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
    # Presence, not an exact count. A fitted tool adds its own DOFs -- the SSG-48's
    # two jaws -- and the controller resolves every index by name, so extra DOFs are
    # expected rather than an error. What must never pass is a *missing* arm joint.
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
    # The mount is a pure yaw now, not identity: the arm faces the counter it stands
    # in front of. Compared allowing q and -q, which are the same rotation -- the
    # old form dodged that with an elementwise abs() against identity, which does
    # not generalise to any other angle.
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

    # **The action vector is the articulation's own either way** -- rail_joint plus
    # six arm joints plus the jaws -- which is what a policy trained on these
    # demonstrations predicts. What --rail-mode changes is who decides the rail's
    # value, not whether it is in the action.
    #
    # 'driven' is the default because 'solved' is measurably worse to drive, and the
    # reason is a units mismatch rather than anything about this arm: the minimum-
    # norm IK step minimises ||dq|| over a vector mixing metres and radians, and a
    # prismatic column is magnitude 1 against this short arm's 0.1..0.35, so the
    # carriage is the cheapest way to satisfy anything with a world-Y component.
    # Measured on --axis-check: a swing delivered 96% of itself by sliding the base,
    # and a pure wrist roll travelled the carriage 81 mm.
    controlled = list(ARM_JOINT_NAMES) if ARGS.rail_mode == "driven" else list(CHAIN_JOINT_NAMES)
    solver = PinocchioArmIK(str(urdf_path), controlled, ee_frame=TOOL_LINK_NAME)
    # Homing solves the ARM only, with the rail left at its neutral 0. A redundant
    # chain has a continuum of solutions for one pose, and best_conditioned_grasp
    # draws random restarts across every controlled limit -- so a 7-DOF home solve
    # would put the carriage at an arbitrary point of a 2.74 m rail and a different
    # one every run. Pinning it keeps the home pose reproducible and keeps every
    # home number comparable with the figures measured before the rail existed.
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
    # Into the SOLVER's frame -- rotated, not just offset. base_link is yawed to
    # face the counter, so a bare subtraction gives a point mirrored about the
    # mount, which the solver answers with a plausible pose in the wrong place.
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
    # Through home_solver and the ARM vector that produced it. `solver` controls a
    # different set in --rail-mode driven (six joints, not seven), and handing it the
    # 7-wide q_home there silently zips the rail's 0.0 onto joint1 and shifts every
    # angle down one -- which read as a 26 mm solver FK error against a home pose the
    # arm was in fact reaching to 0.4 mm.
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
        # Both read off PhysX, not off the authoring: a mass that never reached the
        # engine and a collider it silently discarded are the two ways this cube can
        # be wrong, and neither reports itself. See verify_grasp_cube().
        cube_prim = RigidPrim(cube_info.prim_path, reset_xform_op_properties=False)
        cube_mass = float(np.atleast_2d(_as_numpy(cube_prim.get_masses()))[0][0])
        cube_position = _as_numpy(cube_prim.get_world_poses()[0])[0]
        print(verify_grasp_cube(cube_info, cube_mass, cube_position), flush=True)
        # The arithmetic the operator needs to actually pick it up, spelled out
        # because two of its three terms are measured numbers that live in other
        # files. The floor is applied to the FLANGE (parol6_gamepad.step()), and in a
        # top-down pose the fingertip plane hangs the TCP offset below it -- so the
        # 0.080 m top-down floor does not stand between these jaws and the surface.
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
        # All three read back off the live scene rather than trusted. Each one alone is
        # enough to leave the puddle simulating somewhere this cannot see it, and none
        # of them reports itself -- see verify_particles_are_live.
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

    # Where the Arctos reads its jaw endpoints back off the live articulation --
    # a never-before-driven prismatic pair being exactly the shape of the six cases
    # this project has found of authored physics never reaching PhysX -- there is
    # nothing equivalent to check here: this articulation is six arm joints and no
    # gripper. The corresponding read-back for this arm is the joint *rename*, and
    # parol6_sim_check.py asserts that against PhysX.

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
            # --auto-clean is a placeholder here and is replaced by an
            # AutonomyGamepad a few lines below: that one needs the controller
            # (for the measured tool and the homed rotation), so it cannot exist
            # yet. Passing it stops the constructor reaching for a physical pad
            # this path does not use.
            ScriptedGamepadStub([])
            if (ARGS.scripted_test or ARGS.axis_check or ARGS.auto_clean)
            else None
        ),
    )
    vr_snapshot = vr_source = None
    auto_source = None
    co_drive = None
    if ARGS.co_drive:
        # The operator keeps the REAL pad. HandoverSource returns None whenever no
        # plan is running, which the controller already reads as "the stick branch
        # drives" -- so shared control needs no mode inside the control law.
        handover = HandoverSource()
        controller.absolute_pose_source = handover
        # Leashed for the same reason the scripted path is: a handed-in waypoint is
        # coarse, and the leash turns it into a rate-limited approach rather than a
        # full-speed slew. It costs the operator nothing -- their own branch is the
        # stick one, which this flag does not touch.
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
            # The stroke is derived per patch from that patch's own seeded footprint,
            # which is why the carriage position is baked into the SpillConfig rather
            # than applied here.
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
            # The grasp orientation the arm was homed into. Held for the whole plan:
            # wiping never needs the wrist to turn, and a constant rotation keeps the
            # orientation floor constant so a descent cannot be clamped by a rotation
            # the plan did not intend.
            solver_rotation=controller.target_rotation.copy(),
            # Position AND rotation: the rotation is the wrist term of the staged
            # descent's alignment gate.
            measured_pose=controller.measured_tool_pose,
            # The interpolated segments count their ticks in physics steps, and this
            # is the only place that knows the step. Passing it keeps parol6_autonomy
            # importable without a SimulationApp.
            physics_dt=float(world.get_physics_dt()),
        )
        controller.absolute_pose_source = auto_source
        controller.gamepad = AutonomyGamepad(auto_source)
        # See the absolute branch in parol6_gamepad.step(): this turns a coarse
        # waypoint into a rate-limited approach, which is what makes a stroke safe
        # to write as five poses instead of ninety-six.
        controller.leash_absolute_target = True
        # **Does the sponge's authored 36 mm width reach PhysX?** It is a unit Cube
        # with a NON-UNIFORM scale op, and verify_sponge checks only its mass and
        # resting position -- so a collider that fell back to a uniform scale would
        # compose, weigh right, sit right, and silently be 90 mm wide, which the
        # 47.4 mm jaw gap cannot straddle. This project has found five cases of
        # authored physics never reaching PhysX; a scaled primitive collider is
        # exactly that shape. Probed at +-25 mm, outside a 36 mm width and inside a
        # 90 mm one.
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
            # _hits[0] is the CONTROL: a probe at the sponge's own centre must hit,
            # or a "clear" at the flanks means the query is broken, not the collider
            # narrow. Same shape as kitchen_spill_check's --dry-run.
            _wide = any(_hits[1:])
            print(
                f"[parol6_teleop] sponge collider probe at +-25 mm in Y: "
                f"{'HIT -- the collider is WIDER than the authored 36 mm' if _wide else 'clear'}"
                f" (centre-control/-25/+25 hits: {[len(h) for h in _hits]})",
                flush=True,
            )
        except Exception as _err:  # a probe must never take the run down
            print(f"[parol6_teleop] sponge collider probe unavailable: {_err}", flush=True)

        # **Is the gap BETWEEN the jaws actually open to PhysX?** The SSG-48 carries
        # an SDF collider (parol6_gripper.author_sdf_collision, resolution 256), and
        # an SDF represents a mesh's VOLUME -- if the opening between the fingers is
        # not resolved, or the source mesh is not watertight there, the gripper is a
        # solid block to physics and can never straddle anything. It would instead
        # come to rest on top of whatever it is reaching for, which is exactly the
        # symptom. Probed in the middle of the pad span, which is air.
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

        # **The finger separation PhysX actually has**, at the commanded-open jaw
        # value. MEASURED_TIP_GAP_M (0.0474) is a measurement off the *simplified*
        # finger STL and is what SpongeConfig's width is validated against; the
        # collider is an SDF of the real mesh. If the two disagree, a sponge that
        # passes validation still will not fit, and the symptom is the gripper
        # resting on top of it.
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

        # The gripper's spread axis IN WORLD, against the sponge's own axes. The
        # sponge is authored axis-aligned -- length along X, the 0.036 m pinch width
        # along Y -- so the jaws have to spread along world Y or they straddle the
        # 0.090 m face and land on top of it. Measured rather than assumed, which is
        # this project's standing rule about gripper axes.
        _spread_world = np.asarray(mount.rotation_matrix, dtype=np.float64) @ (
            controller.target_rotation @ np.asarray(flange.spread, dtype=np.float64)
        )
        print(
            f"[parol6_teleop] auto-clean gripper spread axis in world: "
            f"({_spread_world[0]:+.3f}, {_spread_world[1]:+.3f}, {_spread_world[2]:+.3f}); "
            f"the sponge is {sponge_config.length * 1000:.0f} mm along X and "
            f"{sponge_config.width * 1000:.0f} mm along Y, so |Y| must dominate",
            flush=True,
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
    if ARGS.vr:
        vr_snapshot = Parol6VRSnapshot()
        vr_source = Parol6VRSource(
            snapshot=vr_snapshot,
            # **The mount's world orientation, and the reason this path needs its own
            # module.** On the B601 bench this is exactly (1,0,0,0) and CLAUDE.md
            # asserts the conversion inert; here it is a 180 degree yaw, so the
            # conversion flips the operator's X and Y. Measured: hand +X -> solver -X.
            mount_quat_wxyz=mount.mount_quat_wxyz,
            measured_pose=controller.measured_tool_pose,
        )
        controller.absolute_pose_source = vr_source
        # The six motion channels stay zero on this path -- the pose source owns the
        # target -- so this only carries the trigger and the left stick.
        controller.gamepad = Parol6VRGamepad(vr_snapshot, rail_speed=ARGS.rail_speed)
        print(
            "[parol6_teleop] VR: right grip = motion clutch, right trigger = SSG-48 "
            "jaws, LEFT thumbstick X = rail. The target is NOT leashed here (a tracked "
            "hand is absolute and the operator can move it back); the lead is reported "
            "only.",
            flush=True,
        )
    else:
        print(controller.mapping_banner(), flush=True)

    try:
        if ARGS.vr_scripted_test:
            return _run_vr_scripted_test(world, controller, vr_source, vr_snapshot, tool, mount)
        if ARGS.vr_emulate:
            return _run_vr_emulated_test(world, controller, vr_source, vr_snapshot, tool, mount)
        if ARGS.vr:
            from isaacsim.replicator.teleop import (
                CoordinateSystem,
                TeleopCommand,
                TeleopManager,
            )

            # **Order matters and this is the whole fix.** The display has to be
            # started BEFORE the manager connects. TeleopManager owns tracking and
            # the controller callbacks and does not start the XR display itself, so
            # connecting only the manager leaves Kit rendering the ordinary desktop
            # viewport while the headset -- genuinely connected -- receives nothing.
            _start_stereo_xr()

            manager = TeleopManager()
            manager.set_coordinate_system(CoordinateSystem.ISAAC_SIM)
            manager.add_controller_inputs_observer(vr_snapshot.update)
            head_snapshot = Parol6HeadSnapshot()
            manager.add_head_observer(head_snapshot.update)
            connected, message = manager.execute_command(TeleopCommand.CONNECT)
            if not connected:
                raise RuntimeError(
                    "OpenXR connection failed. Start CloudXR first, connect the Quest "
                    "client, and pass --cloudxr so the runtime env is applied before "
                    "Isaac Sim starts."
                )
            print(f"[parol6_teleop] OpenXR: {message}", flush=True)
            # Without this the anchor sits at the world origin, which in this cell
            # is inside the counter.
            _configure_xr_view(manager, head_snapshot, world, render=render)
            _wait_for_right_controller(vr_snapshot, world, render=render)
        if ARGS.axis_check:
            return _run_axis_check(world, controller, robot, tool, dof_names, q_home, render)
        if ARGS.scripted_test:
            return _run_scripted_test(world, controller, robot, tool, mount, dof_names)
        if not ARGS.headless and not ARGS.vr:
            # **Not on the XR path.** Once the stereo display is up the operator's
            # eyes come from the XR anchor, and re-aiming Kit's persp camera under
            # it is at best pointless. The B601 reaches its own desktop-camera call
            # only from the keyboard and gamepad sessions, both of which return
            # before _start_stereo_xr(); this branch sits after it, so it needs the
            # guard the reference gets from its control flow.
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
                    "input": (
                        "scripted" if ARGS.demo_replay else ("vr" if ARGS.vr else "gamepad")
                    ),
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
