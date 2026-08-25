"""Meta Quest/OpenXR teleoperation for the reBot B601.

The installed Isaac Sim ``replicator.teleop`` extension owns the OpenXR
session and provides controller snapshots. This entrypoint deliberately keeps
the B601 control path separate from the gamepad script: the right Quest grip
pose drives base-frame XYZ plus orientation (yaw only by default, or full
roll+pitch+yaw with ``--full-orientation``) through a multi-iteration
Levenberg-Marquardt IK solve.

Launch with the XR experience (a headset and CloudXR runtime are required for
CloudXR live mode)::

    /isaac-sim/python.sh scripts/rebot_vr_teleop.py --bare --cloudxr

Use ``--desktop`` only when a local Kit viewport is useful for debugging;
the live path is XR-only by default.

For a scene/IK smoke check without OpenXR hardware::

    /isaac-sim/python.sh scripts/rebot_vr_teleop.py --bare --headless --no-render

For a robot-only VR test (no kitchen scene)::

    /isaac-sim/python.sh scripts/rebot_vr_teleop.py --bare --cloudxr
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from isaacsim import SimulationApp

from arm_ik import PinocchioArmIK
from kitchen_floor import FALL_Z, FloorConfig, build_floor, fallen_bodies
from overhang_rail import OverhangConfig
from wipe_tool import SPONGE_JOINT_NAME, SpongeConfig, classify_contact, press_force_from_compression
from vr_teleop_math import parse_export_env

# Read while building the argument parser, i.e. before SimulationApp exists.
# ``overhang_rail`` keeps its USD imports function-local precisely so this is safe.
OVERHANG_DEFAULTS = OverhangConfig()

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCENE = REPO_ROOT / "assets" / "kitchen_scene.usd"
# Paths for the *authored* B601, used as-is by --bare. The kitchen scene now
# swaps that prim out for the rail-mounted asset derived by gantry_robot.py,
# whose link hierarchy differs (base_link hangs under a rail_base root link), so
# _open_scene rebinds these three globals for that path -- see _use_gantry_paths.
ROBOT_ROOT = "/CounterWithSink/reBot_B601_DM"
ARTICULATION_ROOT = f"{ROBOT_ROOT}/Geometry/base_link"
ARTICULATION_VIEW_PATH = ARTICULATION_ROOT
GANTRY_ROBOT_ROOT = "/CounterWithSink/B601Gantry"
ARM_DOFS = [f"joint{i}" for i in range(1, 7)]
GRIPPER_DOFS = ["gripper_joint1", "gripper_joint2"]
# Smallest EEF-Jacobian singular value the --gamepad controller will command at
# full authority; below this its stick input fades out linearly. This is a
# last-resort brake, not a working limit: with the rail in the chain the arm is
# redundant and min_sv sits at 2.7e-2..1.6e-1 even through a pitch-while-
# translating command, so a floor anywhere near those values just throttles
# normal motion (measured: 2e-2 held pitch tracking down to ~52%). Set an order
# of magnitude below the worst healthy value observed.
SINGULARITY_FLOOR = 2e-3

# The kitchen scene's Counter/Sink are both authored as free dynamic bodies
# (the Counter a floating PhysicsArticulationRootAPI, the Sink a fully free
# PhysicsRigidBodyAPI) with no joint to world and no ground plane anywhere in
# the composition -- see _anchor_fixture_to_world(). An unsuffixed USD
# `references` arc grafts the referenced asset's RootNode children directly
# onto the referencing prim (its own root name is discarded), the same
# behavior ARTICULATION_ROOT above already relies on -- there is no extra
# "/RootNode/" path segment for either fixture.
COUNTER_PATH = "/CounterWithSink/Counter"
SINK_PATH = "/CounterWithSink/Sink"
COUNTER_BODY_PATH = f"{COUNTER_PATH}/Geometry/body_01_obj_00"
SINK_BODY_PATH = f"{SINK_PATH}/Geometry/fixture_sinkBasin_01_obj_00"

# Objects on the counter for --grasp-test. "Fruit" in the original bug
# report refers to this onion -- it is the only food prop in the scene.
GRASP_OBJECT_PATHS = {
    "onion": "/CounterWithSink/sm_food_produce_onion_a01_01",
    "bowl": "/CounterWithSink/sm_kitchenware_bowl_h01_01",
}
# The bodies that actually carry PhysicsRigidBodyAPI. Never point a RigidPrim
# at the outer Xform instead: RigidPrim applies RigidBodyAPI to whatever it is
# given, which would nest a second, collider-less rigid body inside the real
# one (PhysX then reports a negative mass and substitutes a sphere inertia).
GRASP_BODY_PATHS = {
    "onion": f"{GRASP_OBJECT_PATHS['onion']}/Geometry/sm_food_produce_onion_a01_obj_00",
    "bowl": f"{GRASP_OBJECT_PATHS['bowl']}/Geometry/sm_kitchenware_bowl_h01_obj_00",
}
GRIPPER_LINK_PATH = f"{ARTICULATION_ROOT}/link1/link2/link3/link4/link5/link6/gripper_link"
# The B601's finger colliders have no physics material bound at all, so PhysX
# falls back to its default and the fingers slide off anything they hold.
# Real parallel-jaw fingers have rubber/urethane pads; these values are in
# that range (illustrative, not measured against B601 hardware).
GRIPPER_PAD_MATERIAL_PATH = "/CounterWithSink/B601GripperPadPhysicsMaterial"
GRIPPER_PAD_STATIC_FRICTION = 1.2
GRIPPER_PAD_DYNAMIC_FRICTION = 1.1
# Measured live at the home pose by commanding the fingers open/closed and
# reading the gripper_left/gripper_right link poses: fully open (0.07 per
# finger) separates the fingers by 0.1399 m, and their midpoint sits 0.0421 m
# along the EEF's local -X from gripper_link's own origin.
GRIPPER_MAX_OPENING_M = 0.14
GRIPPER_FINGER_OFFSET_M = 0.042
# The finger *pads* sit well inboard of the finger link origins that
# GRIPPER_MAX_OPENING_M is measured between, so the usable gap is much
# smaller than that figure: an object pinned at the finger midpoint forced
# the fully-open fingers apart until it was under ~0.10 m wide. Treat this,
# not GRIPPER_MAX_OPENING_M, as the largest object the gripper can take.
GRIPPER_USABLE_OPENING_M = 0.10
# Measured live by driving the IK to a swept set of targets at countertop
# height: the arm cannot tuck closer than ~0.29 m horizontally from its own
# base at that height (joint2/joint3 are both limited to an upper bound of
# 0, so the "fold in low and close" configurations do not exist). Targets
# inside this radius stall with the EEF ~6 cm high instead of descending.
MIN_REACH_RADIUS_M = 0.30

# Default XR view anchors, front-right-diagonal-looking-down at the robot.
# The bare stage references the B601 asset directly at the world origin, so
# a near-ground-level eye height works there. The kitchen scene's B601 now
# hangs inverted from the overhead gantry (see scripts/overhang_rail.py) with
# its base at world (0.0, 0.0, 1.47) at rail zero, rather than sitting on the
# counter at (0.0, 0.66, 0.93) as it used to -- so the kitchen view is aimed
# between the countertop (z=0.927) and the mounting plane, from in front of
# the counter's forward edge (x=0.341). These defaults are only used when
# --xr-eye-position/--xr-look-at are not passed explicitly.
BARE_XR_EYE_POSITION = (0.70, 0.70, 0.50)
BARE_XR_LOOK_AT = (0.00, 0.00, 0.25)
KITCHEN_XR_EYE_POSITION = (0.90, 0.90, 1.90)
KITCHEN_XR_LOOK_AT = (0.00, 0.00, 1.20)

POSITION_DRIVE_GAINS = {
    "joint1": (300.0, 30.0),
    "joint2": (600.0, 50.0),
    "joint3": (400.0, 35.0),
    "joint4": (100.0, 12.0),
    "joint5": (60.0, 8.0),
    "joint6": (40.0, 5.0),
    # Clamping force is stiffness * (commanded - stalled) position error, so
    # 500 N/m produced only ~17 N on a held object -- enough to touch it, not
    # to carry it. 2000 N/m squeezes at roughly the authored 100 N maxForce
    # cap instead. Damping is raised alongside it to stay overdamped at the
    # higher stiffness (2*sqrt(k*m) for these light fingers) so the fingers
    # do not slam shut and flick the object out.
    "gripper_joint1": (2000.0, 60.0),
    "gripper_joint2": (2000.0, 60.0),
}
# Only present on the gantry asset. Kept out of POSITION_DRIVE_GAINS above so
# --bare, which has no rail, does not look for a joint that isn't there.
RAIL_DRIVE_GAINS = (8000.0, 400.0)
LINEAR_DRIVE_JOINTS = ("gripper_joint1", "gripper_joint2", "rail_joint", "sponge_joint")
# The wipe pad is a passive spring, so its "gains" are the spring constant and
# its damper -- not a tracking controller. Its drive target stays pinned at 0.
SPONGE_DRIVE_GAINS = (SpongeConfig().stiffness, SpongeConfig().damping)
# Measured over 500k sampled configurations of the derived URDF: the pad's
# contact face can be held within 8 degrees of horizontal at most this far
# below the mount. Wiping deeper than this is not merely poorly conditioned,
# it has no solution -- which is why --wipe-task rejects mount heights above
# roughly 1.785 m rather than letting the IK fail mysteriously every tick.
MAX_FACE_DOWN_DROP_M = 0.7527


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument(
        "--bare",
        action="store_true",
        help="Load only the official B601 robot asset into a minimal empty stage (ignore --scene)",
    )
    parser.add_argument(
        "--xr-anchor-position",
        nargs=3,
        type=float,
        default=None,
        metavar=("X", "Y", "Z"),
        help="DEPRECATED: fixed XR anchor position, bypassing live headset camera calibration",
    )
    parser.add_argument(
        "--xr-eye-position",
        nargs=3,
        type=float,
        default=None,
        metavar=("X", "Y", "Z"),
        help=(
            "Desired virtual eye position after live headset calibration. Defaults to "
            f"{BARE_XR_EYE_POSITION} for --bare or {KITCHEN_XR_EYE_POSITION} for the "
            "kitchen scene (world Z is above the counter, looking down at it)"
        ),
    )
    parser.add_argument(
        "--xr-look-at",
        nargs=3,
        type=float,
        default=None,
        metavar=("X", "Y", "Z"),
        help=(
            "World point faced by the yaw-only calibrated XR view. Defaults to "
            f"{BARE_XR_LOOK_AT} for --bare or {KITCHEN_XR_LOOK_AT} for the kitchen scene"
        ),
    )
    parser.add_argument(
        "--desktop",
        action="store_false",
        dest="headless",
        help="Show the local Kit viewport while streaming XR (debugging only)",
    )
    parser.add_argument("--headless", action="store_true", dest="headless", help=argparse.SUPPRESS)
    parser.set_defaults(headless=True)
    parser.add_argument(
        "--keyboard",
        action="store_true",
        help=(
            "Drive the robot from the keyboard in a normal Kit window on this machine "
            "instead of from a headset: same scene, same IK, no CloudXR and no OpenXR. "
            "Intended for setting up and checking a scene without the headset ritual"
        ),
    )
    parser.add_argument(
        "--gamepad",
        action="store_true",
        help=(
            "Drive the robot from a USB/Xbox-style gamepad in a normal Kit window on this "
            "machine, via Isaac Lab's Se3Gamepad + DifferentialIKController end to end "
            "(requires the x-isaaclab Docker profile). No gantry rail or rebase button in "
            "this mode -- Se3Gamepad has no equivalent for either"
        ),
    )
    parser.add_argument(
        "--desktop-lead-limit",
        type=float,
        default=0.12,
        metavar="M",
        help=(
            "How far the commanded target may run ahead of the measured tool on the "
            "--keyboard path before it stops advancing. Anti-windup: a stick is a "
            "velocity input driving an absolute target, so without this the two "
            "diverge whenever the arm cannot follow. Not applied to the headset, whose "
            "tracked hand is an absolute pose the operator can see and move back, nor to "
            "--gamepad: Isaac Lab's DifferentialIKController re-derives its target from "
            "the freshly measured pose every tick, so it cannot wind up in the first place"
        ),
    )
    parser.add_argument(
        "--gamepad-deadzone",
        type=float,
        default=0.18,
        metavar="VALUE",
        help="Gamepad stick/trigger deadzone (matches scripts/rebot_gamepad_teleop.py)",
    )
    parser.add_argument(
        "--gamepad-pos-sensitivity",
        type=float,
        default=0.25,
        metavar="MPS",
        help=(
            "EEF translation speed at full --gamepad stick deflection. Se3Gamepad.advance() "
            "returns a fixed per-call delta with no dt scaling of its own (measured: at its "
            "1.0 default, full deflection commands a full 1 m jump on every physics tick, "
            "~60 m/s), so this project multiplies it by dt itself to recover a real speed"
        ),
    )
    parser.add_argument(
        "--gamepad-rot-sensitivity",
        type=float,
        default=60.0,
        metavar="DEG_PER_SEC",
        help="Wrist rotation rate at full --gamepad right-stick/D-pad deflection, dt-scaled the same way",
    )
    parser.add_argument(
        "--gamepad-frame",
        choices=("tool-yaw", "base", "tool"),
        default="tool-yaw",
        help=(
            "Frame the --gamepad sticks translate in. 'tool-yaw' (default) follows the tool's "
            "heading about the vertical, so pushing forward keeps moving the tool the way it is "
            "pointing after you rotate the arm, while up stays up and rotations stay about the "
            "base axes. 'base' pins the axes to the fixed root frame -- forward is always root +X "
            "however the tool is turned. 'tool' is the full end-effector body frame, rotations "
            "included, which also tilts 'forward' into the surface when the tool is pitched down"
        ),
    )
    parser.add_argument(
        "--gamepad-isaaclab-ik",
        action="store_true",
        help=(
            "Use Isaac Lab's DifferentialIKController for --gamepad arm IK instead of this "
            "project's levenberg_marquardt_ik_step. Measured worse on the inverted gantry: a "
            "pitch-while-translating command collapsed min_sv to 1.5e-5 and the arm did not "
            "recover, because a single damped solve has no joint-limit clamping and this mount "
            "rides joint2/joint3's upper-bound-of-0 caps. Kept for A/B comparison"
        ),
    )
    parser.add_argument(
        "--gamepad-scripted-test",
        action="store_true",
        help=(
            "Diagnostic: replay a fixed stick-deflection schedule through a fake gamepad object "
            "instead of carb.input, so the dt-scaling/sensitivity math in IsaacLabGamepadController "
            "can be checked headless with no display or physical pad. Requires --gamepad; runs with "
            "--headless --no-render and exits after printing measured-vs-expected displacement per phase."
        ),
    )
    parser.add_argument(
        "--keyboard-speed",
        type=float,
        default=0.25,
        metavar="MPS",
        help="Virtual hand translation speed while a --keyboard movement key is held",
    )
    parser.add_argument(
        "--keyboard-yaw-speed",
        type=float,
        default=60.0,
        metavar="DEG_PER_SEC",
        help="Virtual wrist yaw rate while a --keyboard yaw key is held",
    )
    parser.add_argument(
        "--cloudxr",
        action="store_true",
        help="Load the CloudXR environment file before Isaac Sim starts",
    )
    parser.add_argument(
        "--cloudxr-install-dir",
        type=Path,
        default=Path("~/.cloudxr").expanduser(),
        metavar="PATH",
        help="CloudXR install directory used to locate run/cloudxr.env",
    )
    parser.add_argument(
        "--cloudxr-env",
        type=Path,
        default=None,
        metavar="PATH",
        help="Explicit CloudXR env file (default: PATH/run/cloudxr.env)",
    )
    parser.add_argument("--no-render", action="store_true", help="Disable viewport rendering during the check")
    parser.add_argument("--render-every", type=int, default=1, metavar="N")
    parser.add_argument("--control-every", type=int, default=1, metavar="N")
    parser.add_argument("--refresh-every", type=int, default=1, metavar="N")
    parser.add_argument("--position-scale", type=float, default=1.0, metavar="SCALE")
    parser.add_argument(
        "--rotation-scale",
        type=float,
        default=1.0,
        metavar="SCALE",
        help=(
            "Scale the tracked wrist rotation (yaw only by default, calibrated "
            "EEF roll/pitch stay fixed; scales the full rotation angle with "
            "--full-orientation)"
        ),
    )
    parser.add_argument(
        "--full-orientation",
        action="store_true",
        help=(
            "Track the grip's full rotation (roll+pitch+yaw) instead of the default "
            "yaw-only mode. Yaw-only exists to prevent wrist roll/pitch from coupling "
            "into unwanted arm motion; only enable this if you specifically want full "
            "3-DOF wrist orientation control"
        ),
    )
    parser.add_argument("--workspace-radius", type=float, default=0.45, metavar="M")
    parser.add_argument(
        "--rail-speed",
        type=float,
        default=OVERHANG_DEFAULTS.max_speed,
        metavar="MPS",
        help="Full-deflection slide speed of the B601 along the overhead gantry rail",
    )
    parser.add_argument(
        "--rail-deadzone",
        type=float,
        default=OVERHANG_DEFAULTS.deadzone,
        metavar="VALUE",
        help="Left-thumbstick X deadzone below which the rail does not move",
    )
    parser.add_argument(
        "--rail-mount-height",
        type=float,
        default=OVERHANG_DEFAULTS.mount_z,
        metavar="M",
        help=(
            "World Z of the inverted B601's mounting plane on the gantry. Lower brings the "
            "gripper closer to the countertop but shrinks the lateral working cone"
        ),
    )
    parser.add_argument(
        "--rail-travel",
        type=float,
        default=OVERHANG_DEFAULTS.travel,
        metavar="M",
        help="Half-length of the rail's travel either side of the counter's midpoint",
    )
    parser.add_argument(
        "--wipe-task",
        action="store_true",
        help=(
            "mount the compliant wipe pad on the wrist and seed dirt on the counter. "
            "Uses a separate derived robot (an extra sponge_joint DOF), so it is off "
            "by default and the canonical checks load the same robot as before. "
            "Needs --rail-mount-height 1.47: at the shipped 1.80 the pad cannot be "
            "held flat on the counter at all (see scripts/wipe_reach.py)."
        ),
    )
    parser.add_argument(
        "--catch-plane",
        dest="catch_plane",
        action="store_true",
        default=None,
        help="add a static floor at z=0 (default on for the kitchen scene, off for --bare)",
    )
    parser.add_argument(
        "--no-catch-plane",
        dest="catch_plane",
        action="store_false",
        help="leave the scene with no ground plane anywhere, as it ships",
    )
    parser.add_argument(
        "--no-indian-props",
        action="store_true",
        help=(
            "Skip the steel thalis and the red/brown coffee mugs on the countertop. Kept so the "
            "canonical headless numbers can be compared against a run without them"
        ),
    )
    parser.add_argument(
        "--grip-engage",
        type=float,
        default=0.55,
        metavar="VALUE",
        help="Right squeeze value that engages the EEF motion clutch",
    )
    parser.add_argument(
        "--grip-release",
        type=float,
        default=0.45,
        metavar="VALUE",
        help="Right squeeze value that releases the EEF motion clutch",
    )
    parser.add_argument(
        "--translation-deadband",
        type=float,
        default=0.0015,
        metavar="M",
        help="Ignore controller translation shorter than this distance from the clutch origin",
    )
    parser.add_argument(
        "--rotation-deadband-deg",
        type=float,
        default=0.5,
        metavar="DEG",
        help="Ignore tracked wrist rotation changes shorter than this angle",
    )
    parser.add_argument(
        "--stale-timeout",
        type=float,
        default=0.25,
        metavar="SEC",
        help="Hold the current arm pose after this long without a valid right-controller pose",
    )
    parser.add_argument(
        "--calibration-timeout",
        type=float,
        default=30.0,
        metavar="SEC",
        help="Wait this long for the right Quest controller at startup",
    )
    parser.add_argument("--debug-input", action="store_true", help="Print VR pose/input status once per second")
    parser.add_argument(
        "--wrist-test",
        action="store_true",
        help=(
            "Headless-only: after the usual --bare smoke checks, drive the clutch with a "
            "scripted synthetic wrist-yaw sequence (no real OpenXR/CloudXR) and print full "
            "per-step diagnostics, to reproduce/diagnose live-session behavior offline"
        ),
    )
    parser.add_argument(
        "--grasp-test",
        action="store_true",
        help=(
            "Headless-only: scripted grasp-and-lift regression check for the bowl and onion "
            "using a synthetic controller snapshot (no real OpenXR/CloudXR). Requires the "
            "kitchen scene: incompatible with --bare."
        ),
    )
    return parser.parse_args()


ARGS = _parse_args()
if ARGS.xr_eye_position is None:
    ARGS.xr_eye_position = BARE_XR_EYE_POSITION if ARGS.bare else KITCHEN_XR_EYE_POSITION
if ARGS.xr_look_at is None:
    ARGS.xr_look_at = BARE_XR_LOOK_AT if ARGS.bare else KITCHEN_XR_LOOK_AT


def _source_cloudxr_env() -> None:
    """Apply the env file generated by ``python -m isaacteleop.cloudxr``.

    Isaac Sim reads ``XR_RUNTIME_JSON`` while the OpenXR extension is being
    initialized, so this must happen before ``SimulationApp`` is constructed.
    """
    env_path = ARGS.cloudxr_env or ARGS.cloudxr_install_dir / "run" / "cloudxr.env"
    if env_path.is_file():
        values = parse_export_env(env_path.read_text(encoding="utf-8"))
        os.environ.update(values)
        print(f"[rebot_vr] sourced CloudXR environment: {env_path}", flush=True)
    elif os.environ.get("XR_RUNTIME_JSON") and os.environ.get("NV_CXR_RUNTIME_DIR"):
        print("[rebot_vr] CloudXR environment already present in the process", flush=True)
    else:
        raise RuntimeError(
            f"CloudXR env file not found: {env_path}. Start CloudXR first with "
            "/isaac-sim/python.sh -m isaacteleop.cloudxr, then rerun this command."
        )

    runtime_json = os.environ.get("XR_RUNTIME_JSON", "")
    runtime_dir = os.environ.get("NV_CXR_RUNTIME_DIR", "")
    if not runtime_json or not Path(runtime_json).is_file():
        raise RuntimeError(
            "CloudXR environment is missing a valid XR_RUNTIME_JSON; restart CloudXR and "
            "rerun the XR entrypoint."
        )
    if not runtime_dir or not (Path(runtime_dir) / "ipc_cloudxr").exists():
        raise RuntimeError(
            "CloudXR runtime socket is unavailable at "
            f"{Path(runtime_dir) / 'ipc_cloudxr' if runtime_dir else '<unset>'}; "
            "start CloudXR and wait for its runtime before launching Isaac Sim."
        )


DESKTOP_MODE = ARGS.keyboard or ARGS.gamepad

if DESKTOP_MODE and ARGS.cloudxr:
    # Checked here rather than in _validate_args(): sourcing the CloudXR
    # environment happens at import time, so without this an operator who has no
    # CloudXR installed would get "env file not found" instead of being told the
    # two flags are contradictory.
    raise SystemExit(
        "[rebot_vr] ERROR: --keyboard/--gamepad are the no-headset paths; drop --cloudxr "
        "(or drop them to stream to the Quest)"
    )
if ARGS.cloudxr:
    _source_cloudxr_env()


# The desktop modes (--keyboard/--gamepad) are ordinary sessions, so they want a real window and
# the full experience (which is what carries the viewport and panels). The XR
# experience is kept for every other path, including both headless checks, so
# nothing already verified changes. Deliberately not .full.newton.kit: that
# variant disables PhysX, which this script depends on.
DESKTOP_EXPERIENCE = "/isaac-sim/apps/isaacsim.exp.full.kit"
XR_EXPERIENCE = "/isaac-sim/apps/isaacsim.exp.base.xr.vr.kit"

simulation_app = SimulationApp(
    {
        "headless": False if DESKTOP_MODE else ARGS.headless,
        # XR stereo submission is owned by the VR experience.  Keep the
        # renderer on its normal Vulkan path; MinimalRendering is suitable for
        # the desktop gamepad loop but can leave the XR compositor unbound.
        "renderer": "RaytracedLighting",
        "width": 1280 if DESKTOP_MODE else 960,
        "height": 720 if DESKTOP_MODE else 540,
        "multi_gpu": False,
        "limit_cpu_threads": 8,
    },
    experience=DESKTOP_EXPERIENCE if DESKTOP_MODE else XR_EXPERIENCE,
)

import carb  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.usd  # noqa: E402
from gamepad_ik import (  # noqa: E402
    levenberg_marquardt_ik_step,
    quat_error_rotvec,
    quat_from_rotvec,
    quat_mul,
    quat_normalize,
    shift_jacobian_reference_point,
)
from gantry_robot import (  # noqa: E402
    GantryUrdfConfig,
    build_gantry_urdf,
    build_gantry_usd,
    ensure_source_urdf,
)
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
from isaacsim.core.experimental.utils import bounds as bounds_utils  # noqa: E402
from isaacsim.replicator.teleop import CoordinateSystem, TeleopCommand, TeleopManager  # noqa: E402
from kitchen_props import (  # noqa: E402
    MUG_COLLISION_APPROXIMATION,
    KitchenPropsConfig,
    PropsInfo,
    apply_mesh_collision,
    build_indian_props,
)
from launch_rebot_b601 import ensure_robot_asset  # noqa: E402
from overhang_rail import RailInfo, build_gantry  # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade  # noqa: E402
from vr_teleop_math import (  # noqa: E402
    VRCalibration,
    apply_pose_deadbands,
    compute_xr_anchor,
    controller_pose_to_root,
    decoupled_pose_error,
    gripper_from_trigger,
    integrate_rail_target,
    integrate_virtual_hand,
    integrate_virtual_wrist,
    leash_target_to_reach,
    make_calibration,
    openxr_pose_to_base,
    pose_in_root_frame,
    quaternion_from_euler_zyx,
    quaternion_to_rotation,
    root_frame_jacobian,
    select_valid_grip_pose,
    target_from_controller,
    tracking_is_fresh,
    update_clutch_state,
    wxyz_to_xyzw,
)


class PhysXArticulationJacobian:
    """PhysX EEF Jacobian and pose expressed in the fixed B601 root frame."""

    def __init__(self, robot: Articulation, *, rail_dof_name: str | None = None) -> None:
        self.robot = robot
        link_names = list(robot.link_names)
        if "gripper_link" not in link_names:
            raise RuntimeError(f"B601 articulation has no gripper_link: {link_names}")
        self.ee_link_index = int(robot.get_link_indices("gripper_link").numpy().item())
        if self.ee_link_index <= 0:
            raise RuntimeError(f"Invalid gripper_link index: {self.ee_link_index}")
        # Resolve the arm's Jacobian columns by DOF name rather than assuming a
        # leading contiguous block. On the gantry the articulation gains a rail
        # DOF ahead of joint1, so `arm_column_start : arm_column_start + 6`
        # would silently select the rail plus five arm joints.
        self.dof_names = list(robot.dof_names)
        missing = [name for name in ARM_DOFS if name not in self.dof_names]
        if missing:
            raise RuntimeError(f"B601 articulation is missing arm DOFs {missing}: {self.dof_names}")
        # The gantry robot is a 7-DOF arm, not a 6-DOF arm on a separate slide:
        # rail_joint is a driven articulation DOF in the same kinematic chain as
        # joint1..joint6, and it moves the tool. Solving the 6-DOF task with only
        # joint1..joint6 makes the problem square with no null space, so an
        # inverted mount riding joint2/joint3's upper-bound-of-0 caps has nothing
        # left to trade -- measured: a pitch-while-translating command drove
        # min_sv to 1.5e-5 and the arm never recovered. Including the rail makes
        # it 7x6 and redundant, which is what lets the solver satisfy the tool
        # pose without saturating the elbow.
        self.chain_dof_names = list(ARM_DOFS)
        if rail_dof_name is not None:
            if rail_dof_name not in self.dof_names:
                raise RuntimeError(
                    f"Rail DOF {rail_dof_name!r} is not an articulation DOF: {self.dof_names}"
                )
            # Rail first: it is upstream of joint1 in the chain, so keeping the
            # column order the same as the DOF order keeps the Jacobian columns
            # aligned with the joint vector the solver returns.
            self.chain_dof_names = [rail_dof_name] + self.chain_dof_names
        self.rail_dof_name = rail_dof_name
        self.arm_dof_indices = [self.dof_names.index(name) for name in self.chain_dof_names]
        self.jacobian_body_index = -1
        self.arm_column_start = -1
        self.fixed_base: bool | None = None
        self.last_base_position_world = np.zeros(3, dtype=np.float64)
        self.last_base_orientation_world = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.base_prim = RigidPrim(ARTICULATION_ROOT, reset_xform_op_properties=False)
        self.ee_prim = RigidPrim(
            robot.link_paths[0][self.ee_link_index],
            reset_xform_op_properties=False,
        )
        self.last_min_singular_value = 0.0
        # PhysX reports the articulation Jacobian about each link's centre of
        # mass, while this controller targets and measures the link *origin*.
        # On the B601 those differ by 0.114 m along the gripper link, so an
        # uncorrected Jacobian describes a point partway up the wrist -- the arm
        # then reconfigures around a tool frame that is not the tool. Measured:
        # gripper_link sits 0.260 m from the base but the raw Jacobian behaves
        # as though it were 0.146 m.
        # Read lazily on the first evaluate(): every tensor view here is
        # constructed before world.reset(), and querying one before then raises
        # "physics tensor entity is not valid".
        self.ee_com_local: np.ndarray | None = None

    def _read_link_com(self, link_index: int) -> np.ndarray:
        """Local centre-of-mass offset of one link, as (3,) in the link frame."""
        coms = self.robot.get_link_coms()
        positions = coms[0] if isinstance(coms, tuple) else coms
        values = np.asarray(positions.numpy(), dtype=np.float64)
        if values.ndim != 3 or values.shape[2] != 3:
            raise RuntimeError(f"Unexpected link COM shape {values.shape}")
        offset = values[0][link_index]
        if not np.isfinite(offset).all():
            raise RuntimeError(f"Link {link_index} has a non-finite centre of mass: {offset}")
        return offset

    def evaluate(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        base_positions, base_orientations = self.base_prim.get_world_poses()
        ee_positions, ee_orientations = self.ee_prim.get_world_poses()
        base_position_world = np.asarray(base_positions.numpy()[0], dtype=np.float64)
        base_orientation_world = quat_normalize(np.asarray(base_orientations.numpy()[0], dtype=np.float64))
        ee_position_world = np.asarray(ee_positions.numpy()[0], dtype=np.float64)
        ee_orientation_world = quat_normalize(np.asarray(ee_orientations.numpy()[0], dtype=np.float64))

        self.last_base_position_world = base_position_world.copy()
        self.last_base_orientation_world = base_orientation_world.copy()

        jacobians = np.asarray(self.robot.get_jacobian_matrices().numpy(), dtype=np.float64)
        if jacobians.ndim != 4:
            raise RuntimeError(
                "Unexpected PhysX articulation Jacobian shape "
                f"{jacobians.shape} for gripper link index {self.ee_link_index}"
            )
        num_dofs = len(self.robot.dof_names)
        if jacobians.shape[-1] == num_dofs:
            self.fixed_base = True
            self.jacobian_body_index = self.ee_link_index - 1
            self.arm_column_start = 0
        elif jacobians.shape[-1] == num_dofs + 6:
            self.fixed_base = False
            self.jacobian_body_index = self.ee_link_index
            self.arm_column_start = 6
        else:
            raise RuntimeError(
                f"Cannot classify B601 Jacobian shape {jacobians.shape}; num_dofs={num_dofs}"
            )
        if self.jacobian_body_index >= jacobians.shape[1]:
            raise RuntimeError(
                f"gripper_link Jacobian row {self.jacobian_body_index} is outside {jacobians.shape}"
            )
        arm_columns = [self.arm_column_start + index for index in self.arm_dof_indices]
        if max(arm_columns) >= jacobians.shape[-1]:
            raise RuntimeError(
                f"Arm Jacobian columns {arm_columns} are outside {jacobians.shape}; "
                f"dof_names={self.dof_names}"
            )
        # Index the body's (6, N) block first: combining a slice with a fancy
        # index in one subscript would move the selected axis to the front and
        # transpose the Jacobian.
        world_jacobian = jacobians[0, self.jacobian_body_index][:, arm_columns]
        # Re-reference from the EE link's centre of mass to its origin, which is
        # the point the target and the measured pose both refer to. Skipping
        # this is what made the gripper undershoot every command while the rest
        # of the arm swung to compensate.
        if self.ee_com_local is None:
            self.ee_com_local = self._read_link_com(self.ee_link_index)
            print(
                f"[rebot_vr] EEF Jacobian re-referenced from the gripper_link "
                f"centre of mass to its origin; local COM offset={np.round(self.ee_com_local, 5)}",
                flush=True,
            )
        ee_rotation = quaternion_to_rotation(ee_orientation_world)
        self.last_com_offset_world = -(ee_rotation @ self.ee_com_local)
        world_jacobian = shift_jacobian_reference_point(world_jacobian, self.last_com_offset_world)
        base_rotation = quaternion_to_rotation(base_orientation_world)
        jacobian = root_frame_jacobian(world_jacobian, base_rotation)
        position, orientation = pose_in_root_frame(
            base_position_world,
            base_orientation_world,
            ee_position_world,
            ee_orientation_world,
        )
        if jacobian.shape != (6, len(self.chain_dof_names)) or not np.isfinite(jacobian).all():
            raise RuntimeError(f"Invalid B601 PhysX Jacobian: shape={jacobian.shape}")
        singular_values = np.linalg.svd(jacobian, compute_uv=False)
        self.last_min_singular_value = float(singular_values[-1])
        if not np.isfinite(self.last_min_singular_value):
            raise RuntimeError("B601 PhysX Jacobian has a non-finite singular value")
        return position, orientation, jacobian, self.last_min_singular_value


@dataclass
class VRControllerSnapshot:
    """Latest right-controller pose and trigger state from TeleopManager."""

    raw_position: np.ndarray | None = None
    raw_orientation_xyzw: np.ndarray | None = None
    position: np.ndarray | None = None
    orientation: np.ndarray | None = None
    trigger: float = 0.0
    squeeze: float = 0.0
    # Left thumbstick X, driving the overhead gantry rail. Analog rather than a
    # button so the operator gets proportional slide speed, and on the left hand
    # so it is independent of everything the right hand already owns.
    rail_axis: float = 0.0
    last_valid_time: float | None = None
    reset_pressed: bool = False
    _previous_reset: bool = False
    callback_count: int = 0
    right_seen_count: int = 0
    aim_valid_count: int = 0
    grip_valid_count: int = 0
    pose_source: str = "none"
    last_tracking_state: str = "waiting for controller snapshot"

    @staticmethod
    def _read_pose(
        controller: object | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        pose_wrapper = select_valid_grip_pose(controller)
        if pose_wrapper is None:
            return None
        pose = getattr(pose_wrapper, "pose", None)
        if pose is None:
            return None
        position = getattr(pose, "position", None)
        orientation = getattr(pose, "orientation", None)
        if position is None or orientation is None:
            return None
        raw_position = np.array([float(position.x), float(position.y), float(position.z)], dtype=np.float64)
        raw_orientation = np.array(
            [float(orientation.x), float(orientation.y), float(orientation.z), float(orientation.w)],
            dtype=np.float64,
        )
        converted_position, converted_orientation = openxr_pose_to_base(raw_position, raw_orientation)
        return raw_position, raw_orientation, converted_position, converted_orientation

    def update(self, left_controller: object | None, right_controller: object | None) -> None:
        now = time.monotonic()
        self.callback_count += 1
        if right_controller is None:
            self.last_tracking_state = "no right controller snapshot"
        else:
            self.right_seen_count += 1
            aim_pose = getattr(right_controller, "aim_pose", None)
            grip_pose = getattr(right_controller, "grip_pose", None)
            aim_valid = bool(getattr(aim_pose, "is_valid", False))
            grip_valid = bool(getattr(grip_pose, "is_valid", False))
            self.aim_valid_count += int(aim_valid)
            self.grip_valid_count += int(grip_valid)
            self.last_tracking_state = f"right snapshot aim_valid={aim_valid} grip_valid={grip_valid}"
        right_inputs = getattr(right_controller, "inputs", None)
        left_inputs = getattr(left_controller, "inputs", None)
        # Missing input data must fail open: never retain a previously pressed
        # squeeze value, which could leave motion engaged autonomously.
        self.trigger = float(np.clip(getattr(right_inputs, "trigger_value", 0.0), 0.0, 1.0))
        self.squeeze = float(np.clip(getattr(right_inputs, "squeeze_value", 0.0), 0.0, 1.0))
        # Same fail-open rule as squeeze: a missing snapshot must read as a
        # centred stick, never as a retained deflection that keeps the gantry
        # sliding on its own.
        self.rail_axis = float(np.clip(getattr(left_inputs, "thumbstick_x", 0.0), -1.0, 1.0))
        y_pressed = bool(getattr(left_inputs, "secondary_click", False))
        self.reset_pressed = y_pressed and not self._previous_reset
        self._previous_reset = y_pressed
        pose = self._read_pose(right_controller)
        if pose is None:
            self.raw_position = None
            self.raw_orientation_xyzw = None
            self.position = None
            self.orientation = None
            self.pose_source = "none"
            return
        self.pose_source = "grip"
        self.last_tracking_state += f" source={self.pose_source}"
        self.raw_position, self.raw_orientation_xyzw, self.position, self.orientation = pose
        self.last_valid_time = now


@dataclass
class HeadPoseSnapshot:
    """Latest raw OpenXR headset pose for one-time view calibration."""

    raw_position: np.ndarray | None = None
    raw_orientation_xyzw: np.ndarray | None = None
    last_valid_time: float | None = None
    callback_count: int = 0
    last_tracking_state: str = "waiting for headset snapshot"

    def update(self, head: object | None) -> None:
        self.callback_count += 1
        if head is None or not bool(getattr(head, "is_valid", False)):
            self.raw_position = None
            self.raw_orientation_xyzw = None
            self.last_tracking_state = "headset snapshot invalid"
            return
        pose = getattr(head, "pose", None)
        position = getattr(pose, "position", None)
        orientation = getattr(pose, "orientation", None)
        if position is None or orientation is None:
            self.raw_position = None
            self.raw_orientation_xyzw = None
            self.last_tracking_state = "headset pose unavailable"
            return
        raw_position = np.array([float(position.x), float(position.y), float(position.z)], dtype=np.float64)
        raw_orientation = np.array(
            [float(orientation.x), float(orientation.y), float(orientation.z), float(orientation.w)],
            dtype=np.float64,
        )
        if not np.isfinite(raw_position).all() or not np.isfinite(raw_orientation).all():
            self.raw_position = None
            self.raw_orientation_xyzw = None
            self.last_tracking_state = "headset pose non-finite"
            return
        self.raw_position = raw_position
        self.raw_orientation_xyzw = raw_orientation
        self.last_valid_time = time.monotonic()
        self.last_tracking_state = "headset pose valid"


class KeyboardTeleopDriver:
    """Fill a VRControllerSnapshot from the keyboard instead of a headset.

    The controller consumes nothing but a ``VRControllerSnapshot``, so keyboard
    mode is a second producer of that same struct rather than a second control
    path: the IK, motion clutch, gripper, rail and inverted-mount frame handling
    all run byte-identically to the VR session.

    Movement keys drive a *virtual hand* whose pose stands in for a tracked grip
    pose. Its axes are the documented B601 base axes (+X forward, +Y left, +Z up)
    -- ``CartesianVRController`` rotates them onto the inverted gantry mount via
    ``controller_pose_to_root``, so "W moves the gripper forward in the world"
    holds regardless of how the robot is mounted.
    """

    # Every key here was checked against Kit's live hotkey registry in the
    # experience this mode launches. A WASD/QE/R/F/SPACE/TAB layout collides
    # with eight separate GUI actions -- W=move gizmo, S=snap, R=scale,
    # Q=select, E=rotate, F=focus prim, SPACE=play/pause, TAB=quick search --
    # so pressing a movement key also drove the toolbar. These are all
    # registry-clear instead, with the single exception of UP (bound to
    # "select parent"), which _suspend_conflicting_hotkeys handles.
    LINEAR_KEYS = {
        "UP": (0, +1.0),
        "DOWN": (0, -1.0),
        "LEFT": (1, +1.0),
        "RIGHT": (1, -1.0),
        "PAGE_UP": (2, +1.0),
        "PAGE_DOWN": (2, -1.0),
    }
    YAW_KEYS = {"COMMA": +1.0, "PERIOD": -1.0}
    RAIL_KEYS = {"RIGHT_BRACKET": +1.0, "LEFT_BRACKET": -1.0}
    GRIPPER_KEYS = {"C": +1.0, "O": -1.0}
    # Backtick, not SPACE: SPACE is the toolbar's play/pause.
    CLUTCH_KEY = "GRAVE_ACCENT"
    # B, not TAB: TAB opens Kit's quick-search window.
    REBASE_KEY = "B"
    # Seconds to travel the trigger's full open-to-closed range.
    GRIPPER_RAMP_SECONDS = 0.6

    def __init__(
        self,
        snapshot: VRControllerSnapshot,
        *,
        linear_speed: float,
        yaw_speed: float,
        workspace_radius: float,
        key_state: object | None = None,
    ) -> None:
        self.snapshot = snapshot
        self.linear_speed = float(linear_speed)
        self.yaw_speed = float(yaw_speed)
        self.workspace_radius = float(workspace_radius)
        # ``key_state`` is the single seam onto Kit: everything else here is
        # ordinary Python, so scripted key sequences can exercise the clutch
        # latching, hand reset and snapshot writing without a real keyboard.
        self._key_state = key_state if key_state is not None else self._carb_key_state()
        self.position = np.zeros(3, dtype=np.float64)
        self.rpy = np.zeros(3, dtype=np.float64)
        self.trigger = 0.0
        self.clutch_engaged = False
        self._previous_clutch_key = False
        self._previous_rebase_key = False
        self._write_snapshot(time.monotonic())

    def _all_key_names(self) -> tuple[str, ...]:
        return (
            *self.LINEAR_KEYS,
            *self.YAW_KEYS,
            *self.RAIL_KEYS,
            *self.GRIPPER_KEYS,
            self.CLUTCH_KEY,
            self.REBASE_KEY,
        )

    def _suspend_conflicting_hotkeys(self) -> None:
        """Unbind any Kit GUI hotkey sharing a teleop key, for this session only.

        The layout above is already registry-clear, so in practice this only
        catches ``UP`` ("select parent"). It exists because that clearance was
        measured against one experience on one machine, and a teleop key that
        silently also drives the toolbar is exactly the failure this mode is
        meant to avoid.

        ``deregister_hotkey`` is session-scoped. Deliberately *not*
        ``disable_hotkey``, which writes to the user's saved hotkey preferences
        and would outlive the run.
        """
        try:
            from omni.kit.hotkeys.core import get_hotkey_registry
        except ImportError:  # pragma: no cover - experience without the hotkey ext
            return
        registry = get_hotkey_registry()
        if registry is None:
            return
        suspended = []
        for name in self._all_key_names():
            for hotkey in list(registry.get_all_hotkeys_for_key(name)):
                if registry.deregister_hotkey(hotkey):
                    suspended.append(f"{name}={hotkey.action_text or hotkey.id}")
        if suspended:
            print(
                f"[rebot_vr] keyboard: suspended {len(suspended)} conflicting Kit hotkey(s) "
                f"for this session: {', '.join(suspended)}",
                flush=True,
            )

    def _carb_key_state(self) -> object:
        """Poll the app window's keyboard, the pattern used elsewhere here.

        Polling rather than subscribing because this loop already runs every
        frame, and it reads the app window's keyboard rather than the focused
        widget's, so the robot responds without hunting for focus.
        """
        import carb.input
        import omni.appwindow

        self._suspend_conflicting_hotkeys()
        input_iface = carb.input.acquire_input_interface()
        keyboard = omni.appwindow.get_default_app_window().get_keyboard()
        keys = {name: getattr(carb.input.KeyboardInput, name) for name in self._all_key_names()}

        def pressed(name: str) -> bool:
            return input_iface.get_keyboard_value(keyboard, keys[name]) != 0

        return pressed

    def _pressed(self, name: str) -> bool:
        return bool(self._key_state(name))

    def _axis(self, keys: dict) -> float:
        return sum(sign for name, sign in keys.items() if self._pressed(name))

    def reset_hand(self) -> None:
        """Zero the virtual hand, so its pose *is* the delta since engagement.

        Engaging the clutch rebases the calibration onto the measured EEF, so a
        hand left at its previous offset would immediately re-apply that offset.
        Zeroing here also makes the workspace clamp in ``integrate_virtual_hand``
        measure the right thing: displacement since engage, not since launch.
        """
        self.position = np.zeros(3, dtype=np.float64)
        self.rpy = np.zeros(3, dtype=np.float64)

    def poll(self, dt: float) -> None:
        """Sample the keyboard once and update the snapshot in place."""
        linear_axes = np.zeros(3, dtype=np.float64)
        for name, (axis, sign) in self.LINEAR_KEYS.items():
            if self._pressed(name):
                linear_axes[axis] += sign
        self.position = integrate_virtual_hand(
            self.position,
            linear_axes=linear_axes,
            dt=dt,
            linear_speed=self.linear_speed,
            workspace_radius=self.workspace_radius,
        )
        # Keyboard drives yaw only; roll and pitch stay at zero.
        self.rpy = integrate_virtual_wrist(
            self.rpy,
            angular_axes=np.array([0.0, 0.0, self._axis(self.YAW_KEYS)]),
            dt=dt,
            angular_speed=self.yaw_speed,
        )

        # Edge-detected here rather than in VRControllerSnapshot.update(): that
        # method is the OpenXR observer and is never called on this path.
        clutch_key = self._pressed(self.CLUTCH_KEY)
        if clutch_key and not self._previous_clutch_key:
            self.clutch_engaged = not self.clutch_engaged
            if self.clutch_engaged:
                self.reset_hand()
            print(
                f"[rebot_vr] keyboard: motion clutch {'engaged' if self.clutch_engaged else 'released'}",
                flush=True,
            )
        self._previous_clutch_key = clutch_key

        rebase_key = self._pressed(self.REBASE_KEY)
        rebase_pressed = rebase_key and not self._previous_rebase_key
        self._previous_rebase_key = rebase_key
        if rebase_pressed:
            self.reset_hand()

        gripper_axis = self._axis(self.GRIPPER_KEYS)
        if gripper_axis:
            self.trigger = float(
                np.clip(self.trigger + gripper_axis * dt / self.GRIPPER_RAMP_SECONDS, 0.0, 1.0)
            )

        self._write_snapshot(time.monotonic(), rebase_pressed=rebase_pressed)

    def unwind(self, correction: np.ndarray) -> None:
        """Absorb the leash's clamp so the hand cannot wind up again next frame."""
        self.position = self.position + np.asarray(correction, dtype=np.float64)

    def _write_snapshot(self, now: float, *, rebase_pressed: bool = False) -> None:
        snapshot = self.snapshot
        snapshot.position = self.position.copy()
        snapshot.orientation = quaternion_from_euler_zyx(self.rpy[2], self.rpy[1], self.rpy[0])
        # No real OpenXR pose exists here; mirroring the converted values keeps
        # --debug-input's raw-delta column meaningful instead of blank.
        snapshot.raw_position = self.position.copy()
        snapshot.raw_orientation_xyzw = wxyz_to_xyzw(snapshot.orientation)
        snapshot.trigger = self.trigger
        snapshot.squeeze = 1.0 if self.clutch_engaged else 0.0
        snapshot.rail_axis = float(np.clip(self._axis(self.RAIL_KEYS), -1.0, 1.0))
        snapshot.reset_pressed = rebase_pressed
        # Refreshed every frame: tracking_is_fresh() would otherwise time out
        # and drop the clutch after --stale-timeout.
        snapshot.last_valid_time = now
        snapshot.pose_source = "keyboard"
        snapshot.last_tracking_state = "keyboard driver active"

    def resume_after_timeline_restart(self) -> None:
        """Match the controller's own post-Stop reset: drop the clutch and hand."""
        self.clutch_engaged = False
        self._previous_clutch_key = False
        self._previous_rebase_key = False
        self.trigger = 0.0
        self.reset_hand()
        self._write_snapshot(time.monotonic())

    @classmethod
    def mapping_banner(cls, *, has_rail: bool) -> str:
        rail = ", [/]=slide along the rail" if has_rail else ""
        return (
            "[rebot_vr] keyboard mapping: UP/DOWN=base +X/-X, LEFT/RIGHT=base +Y/-Y, "
            f"PGUP/PGDN=base +Z/-Z, ,/.=yaw, `=toggle motion clutch, "
            f"O/C=gripper open/close{rail}, B=rebase target to the measured EEF"
        )


class IsaacLabGamepadController:
    """Drive the B601 arm from Isaac Lab's Se3Gamepad through Pinocchio IK.

    Input is Isaac Lab's `Se3Gamepad`; the arm solve is `PinocchioArmIK`, the
    upstream Seeed project's converged CLIK solver, for the reasons in that
    class's docstring. Isaac Lab's `DifferentialIKController` remains available
    behind `--gamepad-isaaclab-ik` for comparison but is not the default: on
    this inverted mount a pitch-while-translating command drove its min_sv to
    1.5e-5 and the arm never recovered.

    Unlike CartesianVRController this owns no VRControllerSnapshot and no
    clutch, and there is no rebase button -- Se3Gamepad has no equivalent
    control in its fixed axis layout. The gantry rail is NOT dropped, though:
    it is a driven DOF of the same kinematic chain, so it is solved as part of
    the arm rather than bound to LB/RB.

    Se3Gamepad.advance() returns a fixed per-call delta with no dt scaling of
    its own -- measured live: at its pos_sensitivity=1.0 default, full stick
    deflection commands a full 1 m jump on every single physics tick (~60 m/s
    effective), uncontrollable. So pos_sensitivity/rot_sensitivity are treated
    as rates (m/s, rad/s) and multiplied by dt here, the same
    velocity-integration semantics VR/keyboard already rely on.

    The target pose is ACCUMULATED, in the solver model's fixed root frame, and
    leashed: an accumulated target is exactly the thing that runs away when a
    joint saturates. Releasing the sticks re-bases it onto the measured pose,
    matching rebot_gamepad_teleop.py, so a stalled lead is retired rather than
    left driving the arm.
    """

    def __init__(
        self,
        robot: Articulation,
        jacobian: PhysXArticulationJacobian,
        *,
        deadzone: float,
        pos_sensitivity: float,
        rot_sensitivity: float,
        target_lead_limit: float,
        urdf_path: str,
        command_frame: str = "tool-yaw",
        device: str = "cpu",
        gamepad_override: object | None = None,
        use_isaaclab_ik: bool = False,
    ) -> None:
        import torch
        from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg

        dof_names = list(robot.dof_names)
        missing = [name for name in GRIPPER_DOFS if name not in dof_names]
        if missing:
            raise RuntimeError(f"B601 articulation is missing DOFs {missing}: {dof_names}")
        self.robot = robot
        self.jacobian = jacobian
        self.gripper_dof_indices = [dof_names.index(name) for name in GRIPPER_DOFS]
        lower, upper = robot.get_dof_limits()
        self.arm_lower = np.asarray(lower.numpy()[0, jacobian.arm_dof_indices], dtype=np.float64)
        self.arm_upper = np.asarray(upper.numpy()[0, jacobian.arm_dof_indices], dtype=np.float64)
        self.device = device
        self._torch = torch

        # pos_sensitivity/rot_sensitivity are treated as rates (m/s, rad/s),
        # not the raw per-call magnitude Se3Gamepad's own constructor expects
        # -- step() multiplies by dt below to convert. Passing them straight
        # through here would reproduce the same uncontrollable full-speed jump
        # every tick that motivated this comment.
        self.pos_sensitivity = float(pos_sensitivity)
        self.rot_sensitivity = float(rot_sensitivity)

        if gamepad_override is not None:
            # Headless/hardware-free diagnostic path (--gamepad-scripted-test):
            # anything with .advance()/.reset() works here, so a scripted stub
            # can exercise this exact class with no window and no physical pad.
            self.gamepad = gamepad_override
        else:
            import omni.appwindow
            from isaaclab.devices import Se3Gamepad, Se3GamepadCfg

            # Se3Gamepad has no None-handle guard of its own (unlike
            # GamepadInput): reproduce that diagnostic here so a missing pad
            # still fails clearly.
            app_window = omni.appwindow.get_default_app_window()
            if app_window is None or app_window.get_gamepad(0) is None:
                raise RuntimeError(
                    "No gamepad 0 is available to Isaac Sim; check /dev/input and the "
                    "devcontainer evdev mapping (.devcontainer/isaaclab)"
                )
            self.gamepad = Se3Gamepad(
                Se3GamepadCfg(
                    dead_zone=deadzone,
                    pos_sensitivity=self.pos_sensitivity,
                    rot_sensitivity=self.rot_sensitivity,
                    sim_device=device,
                )
            )
        # Absolute pose command, not relative: see the class docstring for the
        # measured reason relative mode cannot track a commanded speed here.
        #
        # lambda_val=0.1, NOT Isaac Lab's 0.01 default: its DLS builds the
        # Tikhonov term as (lambda_val ** 2) * I, so the default damps with
        # 1e-4 -- a hundredth of the 0.01 this project's own
        # levenberg_marquardt_ik_step applies directly as lambda. Measured with
        # the default: min_sv collapsed to 5e-5 and the arm was flung into
        # singularities it could not leave. 0.1 ** 2 == 0.01 restores the
        # damping the B601 was actually tuned against.
        self.ik = DifferentialIKController(
            DifferentialIKControllerCfg(
                command_type="pose",
                use_relative_mode=False,
                ik_method="dls",
                ik_params={"lambda_val": 0.1},
            ),
            num_envs=1,
            device=device,
        )
        self.use_isaaclab_ik = bool(use_isaaclab_ik)
        self.command_frame = str(command_frame)
        self.target_lead_limit = float(target_lead_limit)
        # Deliberately the SAME NUMBER as the position leash, in radians, not
        # the same time-worth of lead. The pose error stacks position(m) and
        # axis_angle(rad) into one vector, so metres and radians compete
        # directly. Sizing this by time instead gave 0.50 rad against 0.12 m --
        # 4.2x the numeric magnitude -- so any wrist error dominated the solve
        # and the arm gave up position to chase orientation.
        self.rot_lead_limit = float(target_lead_limit)

        # The IK chain is every driven DOF between the fixed mount and the
        # tool. On the gantry that includes rail_joint: it is a joint of this
        # arm, not scenery, and excluding it made the 6-DOF task square with no
        # null space on a mount that already rides joint2/joint3's caps.
        self.chain_dof_names = list(jacobian.chain_dof_names)
        self.chain_dof_indices = [dof_names.index(name) for name in self.chain_dof_names]
        self.solver = PinocchioArmIK(urdf_path, self.chain_dof_names)
        self.target = self.solver.forward(self._measured_chain_q())

        self.last_sent_gripper: float | None = None
        self.last_command = torch.zeros(7, dtype=torch.float32)
        self.min_singular_value = 0.0
        self.last_lead = 0.0
        self.last_rot_lead = 0.0
        self.last_ik_error = 0.0
        self.last_ik_iterations = 0
        # Held joint target while the sticks are centred; see step().
        self.arm_target: np.ndarray | None = None
        self.last_command_active = False

    def _measured_chain_q(self) -> np.ndarray:
        positions = self.robot.get_dof_positions().numpy()
        return np.asarray(positions[0, self.chain_dof_indices], dtype=np.float64)

    def step(self, dt: float) -> None:
        self.min_singular_value = self.jacobian.evaluate()[3]
        measured_q = self._measured_chain_q()
        measured_pose = self.solver.forward(measured_q)

        command = self.gamepad.advance()  # (7,): dx,dy,dz,rx,ry,rz,gripper
        self.last_command = command
        # command[:6] carries pos_sensitivity/rot_sensitivity (rates) straight
        # through with no dt scaling of its own (Se3Gamepad.advance() has no
        # concept of dt) -- multiplying by dt here is what turns "meters/radians
        # per second" back into "meters/radians this tick", the same
        # velocity-integration semantics integrate_virtual_hand/wrist apply
        # for VR/keyboard.
        raw_command = command[:6].numpy().astype(np.float64)
        gripper_close = bool(command[6].item() < 0.0)  # -1.0 = close, +1.0 = open

        pin = self.solver._pin
        # Which frame the sticks command in. In "base" the axes are pinned to
        # the fixed root frame, so pushing forward always drives root +X no
        # matter which way the tool is pointing -- correct, but it stops
        # matching what the operator sees the moment the arm is rotated away
        # from its start pose. "tool-yaw" re-expresses the translation in the
        # tool's own heading (its X axis, which points the way the arm reaches:
        # [1,0,0] at neutral, [0,-1,0] with joint1 at +90 deg) projected onto
        # the horizontal plane, so forward stays forward as the arm swings.
        # Rotations stay about the root axes there, because a wrist that
        # redefines its own rotation axes as it turns is far harder to aim.
        # "tool" is the full body frame, including rotations.
        linear_command = raw_command[:3]
        angular_command = raw_command[3:6]
        if self.command_frame == "tool":
            linear_command = measured_pose.rotation @ linear_command
            angular_command = measured_pose.rotation @ angular_command
        elif self.command_frame == "tool-yaw":
            # Derive the heading from whichever of the tool's X/Y axes has more
            # of itself left in the horizontal plane.
            #
            # Using tool X alone is wrong here, and was the "it only works at
            # the home pose" bug: gamepad pitch rotates about root Y, which
            # tilts tool X out of horizontal until at 90 degrees its horizontal
            # length is exactly 0 (measured: 1.000 -> 0.866 -> 0.500 -> 0.000
            # across a 0..90 deg pitch sweep). The heading then became
            # undefined and the axes silently snapped back to base, so pointing
            # the tool up or down broke the mapping. Tool Y is parallel to that
            # pitch axis and stays horizontal through the whole sweep, so it
            # carries the heading when X cannot; X takes over under roll, which
            # is the case that flattens Y instead. Both give the same heading
            # at home, so the handover is seamless.
            rotation_matrix = measured_pose.rotation
            x_axis = rotation_matrix[:, 0]
            y_axis = rotation_matrix[:, 1]
            x_horizontal = float(np.hypot(x_axis[0], x_axis[1]))
            y_horizontal = float(np.hypot(y_axis[0], y_axis[1]))
            heading = None
            if y_horizontal >= x_horizontal and y_horizontal > 1e-6:
                # forward = up x right, so the tool's own +X stays "forward".
                heading = np.array([-y_axis[1], y_axis[0]], dtype=np.float64) / y_horizontal
            elif x_horizontal > 1e-6:
                heading = np.array([x_axis[0], x_axis[1]], dtype=np.float64) / x_horizontal
            if heading is not None:
                cos_yaw, sin_yaw = float(heading[0]), float(heading[1])
                linear_command = np.array(
                    [
                        cos_yaw * linear_command[0] - sin_yaw * linear_command[1],
                        sin_yaw * linear_command[0] + cos_yaw * linear_command[1],
                        linear_command[2],
                    ],
                    dtype=np.float64,
                )
            # Both axes vertical is geometrically impossible for an orthonormal
            # frame, so the fallback to root axes here is unreachable in
            # practice -- kept only so a degenerate matrix cannot divide by 0.

        command_active = bool(np.linalg.norm(raw_command) > 1e-5)
        if command_active:
            # Integrate the stick velocity into the accumulated target, in the
            # solver model's fixed root frame.
            translation = self.target.translation + linear_command * float(dt)
            rotation_step = angular_command * float(dt)
            rotation = self.target.rotation
            if np.linalg.norm(rotation_step) > 1e-9:
                rotation = pin.exp3(rotation_step) @ rotation
            # Leash both channels against where the tool actually is, so a
            # saturated joint cannot bank error the arm never realized.
            lead = translation - measured_pose.translation
            lead_norm = float(np.linalg.norm(lead))
            if lead_norm > self.target_lead_limit:
                translation = measured_pose.translation + lead * (self.target_lead_limit / lead_norm)
            rot_lead_vec = pin.log3(rotation @ measured_pose.rotation.T)
            rot_lead_norm = float(np.linalg.norm(rot_lead_vec))
            if rot_lead_norm > self.rot_lead_limit:
                rotation = (
                    pin.exp3(rot_lead_vec * (self.rot_lead_limit / rot_lead_norm))
                    @ measured_pose.rotation
                )
            self.target = pin.SE3(rotation, translation)
        else:
            # Velocity-style teleop, matching rebot_gamepad_teleop.py's
            # CartesianGamepadController: releasing the sticks stops the arm
            # where it is instead of leaving a stale Cartesian target that
            # keeps driving it. The leash alone is not enough -- it caps how
            # far the target may lead but never retires a lead the arm has
            # already proven it cannot close.
            self.target = measured_pose

        self.last_lead = float(np.linalg.norm(self.target.translation - measured_pose.translation))
        self.last_rot_lead = float(
            np.linalg.norm(pin.log3(self.target.rotation @ measured_pose.rotation.T))
        )

        if command_active:
            self.arm_target = self.solver.solve(self.target, measured_q)
            self.last_ik_error = self.solver.last_error
            self.last_ik_iterations = self.solver.last_iterations
            if not self.solver.last_success:
                # The target is not reachable from here. Re-base it onto the
                # pose the solver could actually deliver, so the next tick
                # starts from something achievable instead of integrating
                # further into an impossible target.
                #
                # Without this the arm locks up: the line search correctly
                # refuses to take a step that makes the error worse, so it
                # returns the measured pose unchanged, while the target keeps
                # accumulating against the leash cap (lead pinned at its limit,
                # ik_err ~1e-1). Every further stick push then adds to a target
                # the arm has already proven it cannot reach, and the operator
                # has no way to steer back out -- measured as the arm simply
                # ceasing to respond. Re-basing keeps the target inside the
                # reachable set, so the sticks always still do something.
                self.target = self.solver.forward(self.arm_target)
            self.robot.set_dof_position_targets(
                self.arm_target, dof_indices=self.chain_dof_indices
            )
        elif self.last_command_active or self.arm_target is None:
            # Freeze the JOINT target once, at the configuration the arm was
            # actually in when the sticks were released, and then stop
            # re-issuing it. Re-deriving it from the measured pose every idle
            # tick leaves the drive with ~zero error, so nothing resists
            # gravity and the arm sags -- measured 0.198 m of Z droop with the
            # sticks centred before this branch existed. Holding one fixed
            # joint target is what makes the drive push back.
            self.arm_target = measured_q.copy()
            self.robot.set_dof_position_targets(
                self.arm_target, dof_indices=self.chain_dof_indices
            )
        if not command_active:
            # The target was just re-based onto the measured pose, so the error
            # really is zero. Leaving the last active solve's value on display
            # made a released stick look like a stuck 1e-1 error.
            self.last_ik_error = 0.0
            self.last_ik_iterations = 0
        self.last_command_active = command_active

        # Binary toggle, no ramp: reuse gripper_from_trigger's open/closed
        # constants at its two discrete endpoints rather than duplicating them.
        gripper_target = gripper_from_trigger(1.0 if gripper_close else 0.0)
        if self.last_sent_gripper is None or abs(self.last_sent_gripper - gripper_target) > 1e-6:
            self.robot.set_dof_position_targets(
                [gripper_target, gripper_target], dof_indices=self.gripper_dof_indices
            )
            self.last_sent_gripper = gripper_target
        # The rail needs no separate handling: it is part of chain_dof_indices,
        # so the IK solves and commands it along with the arm joints.

    def reset(self) -> None:
        self.gamepad.reset()  # zeros its internal buffer and the gripper toggle (-> open)
        self.last_sent_gripper = None
        # Rebase the accumulated target onto wherever the arm actually is, so a
        # restart never replays a stale lead as one jump.
        self.target = self.solver.forward(self._measured_chain_q())
        # Re-latch the hold on the next idle tick rather than keeping a joint
        # target captured before the restart.
        self.arm_target = None
        self.last_command_active = False

    def resume_after_timeline_restart(self) -> None:
        # DifferentialIKController.reset() is a documented no-op -- fine here,
        # since set_command() re-derives its desired pose from the freshly
        # measured pose on the very next step() regardless. Se3Gamepad's
        # _close_gripper toggle is the one piece of real cross-tick state, and
        # reset() below clears it back to open.
        self.reset()

    def close(self) -> None:
        # Se3Gamepad has no public close()/unsubscribe(); only its __del__
        # unsubscribes. Dropping the last reference forces that
        # deterministically, before main()'s own simulation_app.close().
        self.gamepad = None


class CartesianVRController:
    """B601 base-frame PhysX DLS controller driven by a calibrated grip pose."""

    def __init__(
        self,
        robot: Articulation,
        jacobian: PhysXArticulationJacobian,
        *,
        dt: float,
        refresh_every: int,
        control_every: int,
        position_scale: float,
        rotation_scale: float,
        workspace_radius: float,
        stale_timeout: float,
        grip_engage: float,
        grip_release: float,
        translation_deadband: float,
        rotation_deadband: float,
        full_orientation: bool = False,
        rail: RailInfo | None = None,
        rail_speed: float | None = None,
        rail_deadzone: float | None = None,
        target_lead_limit: float | None = None,
    ) -> None:
        # Resolve DOFs by name rather than asserting an exact ordered list. The
        # arm and gripper indices happen to be 0..7 today, but nothing in the
        # asset guarantees that ordering across a re-vendor, and the Jacobian
        # column slice depends on getting it right.
        dof_names = list(robot.dof_names)
        missing = [name for name in ARM_DOFS + GRIPPER_DOFS if name not in dof_names]
        if missing:
            raise RuntimeError(f"B601 articulation is missing DOFs {missing}: {dof_names}")
        self.arm_dof_indices = [dof_names.index(name) for name in ARM_DOFS]
        self.gripper_dof_indices = [dof_names.index(name) for name in GRIPPER_DOFS]
        if rail is not None and rail.dof_name not in dof_names:
            raise RuntimeError(
                f"Gantry rail joint {rail.dof_name!r} is not an articulation DOF: {dof_names}"
            )
        self.rail = rail
        self.rail_dof_index = dof_names.index(rail.dof_name) if rail is not None else None
        self.rail_speed = float(rail_speed if rail_speed is not None else (rail.config.max_speed if rail else 0.0))
        self.rail_deadzone = float(
            rail_deadzone if rail_deadzone is not None else (rail.config.deadzone if rail else 0.0)
        )
        self.robot = robot
        self.jacobian = jacobian
        self.dt = float(dt)
        self.refresh_every = max(1, int(refresh_every))
        self.control_every = max(1, int(control_every))
        self.position_scale = float(position_scale)
        self.rotation_scale = float(rotation_scale)
        self.workspace_radius = float(workspace_radius)
        self.full_orientation = bool(full_orientation)
        # None for the headset (absolute hand tracking needs no leash).
        self.target_lead_limit = None if target_lead_limit is None else float(target_lead_limit)
        self.last_leash_correction = np.zeros(3, dtype=np.float64)
        self.stale_timeout = float(stale_timeout)
        self.grip_engage = float(grip_engage)
        self.grip_release = float(grip_release)
        self.translation_deadband = float(translation_deadband)
        self.rotation_deadband = float(rotation_deadband)
        self.step_count = 0
        position, orientation, current_jacobian, min_singular_value = jacobian.evaluate()
        self.current_position = position.copy()
        self.current_orientation = orientation.copy()
        self.current_jacobian = current_jacobian
        self.min_singular_value = float(min_singular_value)
        self.target_position = position.copy()
        self.target_orientation = orientation.copy()
        self.origin_position = position.copy()
        lower, upper = robot.get_dof_limits()
        self.arm_lower = np.asarray(lower.numpy()[0, self.arm_dof_indices], dtype=np.float64)
        self.arm_upper = np.asarray(upper.numpy()[0, self.arm_dof_indices], dtype=np.float64)
        dof_positions = robot.get_dof_positions().numpy()
        self.measured_arm_position = np.asarray(dof_positions[0, self.arm_dof_indices], dtype=np.float64)
        self.arm_target = self.measured_arm_position.copy()
        self.measured_rail_position = self._read_rail_position(dof_positions)
        self.rail_target = self.measured_rail_position
        self.gripper_target = 0.07
        self.last_sent_gripper: float | None = None
        self.calibration: VRCalibration | None = None
        self.raw_controller_origin: np.ndarray | None = None
        self.accepted_controller_position: np.ndarray | None = None
        self.accepted_controller_orientation: np.ndarray | None = None
        self.clutch_active = False
        self.holding_pose = True
        self.last_raw_delta = np.zeros(3, dtype=np.float64)
        self.last_base_delta = np.zeros(3, dtype=np.float64)
        self.last_yaw_delta = 0.0
        self.last_position_error = np.zeros(3, dtype=np.float64)
        self.last_orientation_error = np.zeros(3, dtype=np.float64)
        self.last_joint_delta = np.zeros(6, dtype=np.float64)
        self.last_error = np.zeros(6, dtype=np.float64)

    def calibrate(
        self,
        controller_position: np.ndarray,
        controller_orientation: np.ndarray,
        raw_controller_position: np.ndarray | None = None,
    ) -> VRCalibration:
        """Rebase controller motion to the measured EEF without a target jump."""
        self.calibration = make_calibration(
            controller_position,
            controller_orientation,
            self.current_position,
            self.current_orientation,
        )
        self.target_position = self.current_position.copy()
        self.target_orientation = self.current_orientation.copy()
        self.raw_controller_origin = (
            None if raw_controller_position is None else np.asarray(raw_controller_position, dtype=np.float64).copy()
        )
        self.accepted_controller_position = np.asarray(controller_position, dtype=np.float64).copy()
        self.accepted_controller_orientation = quat_normalize(controller_orientation).copy()
        self.last_raw_delta.fill(0.0)
        self.last_base_delta.fill(0.0)
        self.last_yaw_delta = 0.0
        self.last_position_error.fill(0.0)
        self.last_orientation_error.fill(0.0)
        self.last_joint_delta.fill(0.0)
        self.last_error.fill(0.0)
        return self.calibration

    def _refresh(self) -> None:
        position, orientation, jacobian, min_singular_value = self.jacobian.evaluate()
        self.current_position = position
        self.current_orientation = orientation
        self.current_jacobian = jacobian
        self.min_singular_value = float(min_singular_value)
        dof_positions = self.robot.get_dof_positions().numpy()
        self.measured_arm_position = np.asarray(dof_positions[0, self.arm_dof_indices], dtype=np.float64)
        self.measured_rail_position = self._read_rail_position(dof_positions)

    def _capture_hold_pose(self) -> None:
        """Latch the measured pose once when motion becomes disengaged."""
        self.target_position = self.current_position.copy()
        self.target_orientation = self.current_orientation.copy()
        self.arm_target = self.measured_arm_position.copy()
        self.holding_pose = True
        self.robot.set_dof_position_targets(self.arm_target, dof_indices=self.arm_dof_indices)

    def _send_fixed_hold_pose(self) -> None:
        """Keep commanding the latched joints without following gravity drift."""
        self.robot.set_dof_position_targets(self.arm_target, dof_indices=self.arm_dof_indices)

    def _update_gripper(self, trigger: float) -> None:
        self.gripper_target = gripper_from_trigger(trigger)
        if self.last_sent_gripper is None or abs(self.last_sent_gripper - self.gripper_target) > 1e-6:
            self.robot.set_dof_position_targets(
                [self.gripper_target, self.gripper_target],
                dof_indices=self.gripper_dof_indices,
            )
            self.last_sent_gripper = self.gripper_target

    def _read_rail_position(self, dof_positions: np.ndarray | None = None) -> float:
        """Read the carriage straight off its articulation DOF."""
        if self.rail_dof_index is None:
            return 0.0
        if dof_positions is None:
            dof_positions = self.robot.get_dof_positions().numpy()
        return float(dof_positions[0, self.rail_dof_index])

    def _update_rail(self, stick_x: float) -> None:
        """Slide the gantry carriage from the left thumbstick's X axis.

        Independent of the EEF motion clutch: this positions the robot's *base*
        along the beam, so it stays available whether or not the operator is
        holding the right grip. Passing ``stick_x=0.0`` freezes the carriage at
        its current commanded position while still re-asserting that target,
        which is how a lost/stale tracking snapshot is handled.
        """
        if self.rail_dof_index is None:
            return
        self.rail_target = integrate_rail_target(
            self.rail_target,
            stick_x,
            dt=self.dt,
            max_speed=self.rail_speed,
            deadzone=self.rail_deadzone,
            lower=self.rail.lower,
            upper=self.rail.upper,
        )
        self.robot.set_dof_position_targets([self.rail_target], dof_indices=[self.rail_dof_index])

    def _controller_pose_in_root(self, snapshot: VRControllerSnapshot) -> tuple[np.ndarray, np.ndarray]:
        """Align the controller's axes with the robot root's current mount rotation.

        A no-op while the root is unrotated (the bare stage, and the kitchen
        scene before the gantry). Once the B601 hangs inverted, root +Z is world
        -Z, so without this the operator raising the controller would drive the
        EEF downward and tracked wrist yaw would come out mirrored.
        """
        return controller_pose_to_root(
            snapshot.position,
            snapshot.orientation,
            self.jacobian.last_base_orientation_world,
        )

    def resume_after_timeline_restart(self) -> None:
        """Re-acquire measured state after the timeline was stopped and replayed.

        Stopping the timeline tears down the physics tensor views and returns
        the stage to its authored state, so every pose cached here is stale.
        Drop the clutch and calibration so the operator has to re-squeeze the
        grip -- that re-engagement rebases against the measured EEF, which is
        what keeps the arm from jumping. The stage-authored fixes (drive
        gains, fixture anchors, contact materials) are USD opinions and
        survive the restart, so none of them need reapplying.
        """
        self.step_count = 0
        self.clutch_active = False
        self.holding_pose = True
        self.calibration = None
        self.raw_controller_origin = None
        self.accepted_controller_position = None
        self.accepted_controller_orientation = None
        self.last_sent_gripper = None
        self.last_raw_delta.fill(0.0)
        self.last_base_delta.fill(0.0)
        self.last_yaw_delta = 0.0
        self.last_position_error.fill(0.0)
        self.last_orientation_error.fill(0.0)
        self.last_joint_delta.fill(0.0)
        self.last_error.fill(0.0)
        self._refresh()
        self.target_position = self.current_position.copy()
        self.target_orientation = self.current_orientation.copy()
        self.origin_position = self.current_position.copy()
        self.arm_target = self.measured_arm_position.copy()
        # Stop returns the rail to its authored zero along with everything else,
        # so re-seed the commanded slide from the measured DOF rather than
        # snapping the carriage back to wherever it was before the restart.
        self.rail_target = self.measured_rail_position

    def _disengage_and_hold(self) -> None:
        was_moving = not self.holding_pose
        self.clutch_active = False
        self.calibration = None
        self.raw_controller_origin = None
        self.accepted_controller_position = None
        self.accepted_controller_orientation = None
        self.last_raw_delta.fill(0.0)
        self.last_base_delta.fill(0.0)
        self.last_yaw_delta = 0.0
        self.last_position_error.fill(0.0)
        self.last_orientation_error.fill(0.0)
        self.last_joint_delta.fill(0.0)
        self.last_error.fill(0.0)
        if was_moving:
            self._capture_hold_pose()
        else:
            self._send_fixed_hold_pose()

    def step(self, snapshot: VRControllerSnapshot, now: float) -> tuple[np.ndarray, np.ndarray]:
        self.step_count += 1
        if self.step_count == 1 or self.step_count % self.refresh_every == 0:
            self._refresh()
        tracked = (
            snapshot.position is not None
            and snapshot.orientation is not None
            and tracking_is_fresh(snapshot.last_valid_time, now, self.stale_timeout)
        )
        if not tracked:
            # Loss of even one valid tracking snapshot opens the clutch. A
            # later valid pose is always rebased before movement resumes. The
            # rail freezes too: a dropped snapshot must never be read as
            # "thumbstick centred and therefore intentionally stopped", nor
            # leave a previous deflection sliding the base autonomously.
            was_active = self.clutch_active
            self._update_rail(0.0)
            self._disengage_and_hold()
            if was_active:
                print("[rebot_vr] tracking lost/stale: motion clutch disengaged; holding pose", flush=True)
            return self.arm_target, np.zeros(6, dtype=np.float64)

        # Trigger input is accepted only alongside a fresh grip pose. A
        # disconnect must hold both the arm and the last gripper target rather
        # than interpreting missing controller inputs as trigger=0.
        self._update_gripper(snapshot.trigger)
        # Base positioning, not EEF control -- deliberately ahead of and
        # independent of the motion clutch, so the operator can reposition the
        # carriage without first engaging the grip.
        self._update_rail(snapshot.rail_axis)

        # Re-express the controller in the root's own axes before any
        # calibration or target math touches it; the inverted gantry mount makes
        # this the difference between "controller up" meaning EEF up and EEF down.
        controller_position, controller_orientation = self._controller_pose_in_root(snapshot)

        requested_active = update_clutch_state(
            self.clutch_active,
            snapshot.squeeze,
            engage_threshold=self.grip_engage,
            release_threshold=self.grip_release,
        )
        if snapshot.reset_pressed:
            self.calibrate(
                controller_position,
                controller_orientation,
                snapshot.raw_position,
            )
            print("[rebot_vr] left Y: target rebased to measured EEF", flush=True)

        if requested_active and not self.clutch_active:
            self.calibrate(
                controller_position,
                controller_orientation,
                snapshot.raw_position,
            )
            self.clutch_active = True
            self.holding_pose = False
            print("[rebot_vr] right grip: motion clutch engaged and rebased", flush=True)
        elif not requested_active and self.clutch_active:
            self._disengage_and_hold()
            print("[rebot_vr] right grip: motion clutch released; holding measured pose", flush=True)
            return self.arm_target, np.zeros(6, dtype=np.float64)

        if (
            not self.clutch_active
            or self.calibration is None
            or self.accepted_controller_position is None
            or self.accepted_controller_orientation is None
        ):
            self._send_fixed_hold_pose()
            self.last_error.fill(0.0)
            return self.arm_target, self.last_error.copy()

        self.last_base_delta = controller_position - self.calibration.controller_position
        if snapshot.raw_position is not None and self.raw_controller_origin is not None:
            self.last_raw_delta = snapshot.raw_position - self.raw_controller_origin
        else:
            self.last_raw_delta.fill(0.0)

        self.accepted_controller_position, self.accepted_controller_orientation = apply_pose_deadbands(
            self.accepted_controller_position,
            self.accepted_controller_orientation,
            controller_position,
            controller_orientation,
            translation_deadband=self.translation_deadband,
            rotation_deadband=self.rotation_deadband,
        )
        self.target_position, self.target_orientation, self.last_yaw_delta = target_from_controller(
            self.calibration,
            self.accepted_controller_position,
            self.accepted_controller_orientation,
            position_scale=self.position_scale,
            rotation_scale=self.rotation_scale,
            workspace_radius=self.workspace_radius,
            rotation_deadband=self.rotation_deadband,
            full_orientation=self.full_orientation,
        )
        # Anti-windup for velocity-style input. The VR path needs none: a
        # tracked hand is an absolute pose the operator can see and move back.
        # A stick integrates blindly, so without this the target runs away the
        # moment the arm stops following and every further nudge compounds it.
        self.last_leash_correction = np.zeros(3, dtype=np.float64)
        if self.target_lead_limit is not None:
            self.target_position, correction_root = leash_target_to_reach(
                self.target_position,
                self.current_position,
                max_lead=self.target_lead_limit,
            )
            if correction_root.any():
                # Hand back in the driver's own (pre-root-conversion) frame so it
                # can unwind by exactly the amount that was clamped off.
                self.last_leash_correction = (
                    quaternion_to_rotation(self.jacobian.last_base_orientation_world) @ correction_root
                )
        error = decoupled_pose_error(
            self.current_position,
            self.current_orientation,
            self.target_position,
            self.target_orientation,
        )
        self.last_position_error = error[:3].copy()
        self.last_orientation_error = error[3:].copy()
        self.last_error = error.copy()
        # Multi-iteration Levenberg-Marquardt (up to 20 damped-least-squares
        # iterations per call, re-linearizing against a running pose estimate
        # between iterations) converges much closer to the target within one
        # call than a single DLS step, which is what a large/fast commanded
        # rotation needs. The per-iteration Tikhonov damping already handles
        # near-singular configurations gracefully, so no separate external
        # singularity-slowdown scalar is needed on top of it.
        solved_joints = levenberg_marquardt_ik_step(
            self.current_jacobian,
            self.current_position,
            self.current_orientation,
            self.target_position,
            self.target_orientation,
            self.measured_arm_position,
            self.arm_lower,
            self.arm_upper,
            damping=0.01,
            max_iters=20,
            convergence_threshold=1e-4,
        )
        self.last_joint_delta = (solved_joints - self.measured_arm_position).copy()
        self.arm_target = solved_joints
        if self.step_count == 1 or self.step_count % self.control_every == 0:
            self.robot.set_dof_position_targets(self.arm_target, dof_indices=self.arm_dof_indices)

        return self.arm_target, error


def _open_scene(scene_path: Path, *, bare: bool = False) -> tuple[object, RailInfo | None, PropsInfo | None]:
    """Open the stage and, for the kitchen scene, build the gantry and the props.

    Returns the stage plus the rail and prop descriptions, both ``None`` for
    ``--bare``: that stage has no counter to hang a gantry over or to stand props
    on, and it is the documented canonical VR path, so it keeps its original
    origin-mounted fixed base and stays empty.
    """
    if bare:
        from isaacsim.core.utils.stage import add_reference_to_stage

        context = omni.usd.get_context()
        print("[rebot_vr] creating bare B601 stage (no kitchen scene)", flush=True)
        if not context.new_stage():
            raise RuntimeError("Isaac Sim could not create the bare B601 stage")
        for _ in range(4):
            if not simulation_app.is_running():
                raise RuntimeError("Isaac Sim stopped while creating the bare B601 stage")
            simulation_app.update()
        asset_path = ensure_robot_asset()
        add_reference_to_stage(usd_path=str(asset_path), prim_path=ROBOT_ROOT)
        stage = context.get_stage()
        if stage is None:
            raise RuntimeError("Bare B601 stage is unavailable after adding the robot reference")
        physics_scene = UsdPhysics.Scene.Define(stage, Sdf.Path("/World/PhysicsScene"))
        physics_scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
        physics_scene.CreateGravityMagnitudeAttr().Set(9.81)
        # The upstream asset is authored as a floating articulation. A bare
        # robot has no counter or world joint to support it, so anchor its root
        # explicitly; otherwise the whole robot falls even while arm joints
        # correctly hold position and appears as autonomous controller drift.
        fixed_base = UsdPhysics.FixedJoint.Define(stage, Sdf.Path("/World/B601FixedBaseJoint"))
        fixed_base.CreateBody1Rel().SetTargets([Sdf.Path(ARTICULATION_ROOT)])
        # The desktop viewport can use its own studio lighting, but the XR
        # compositor renders stage lights. Keep the robot visible in Quest
        # without adding any kitchen geometry.
        dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/B601VRLight"))
        dome.CreateIntensityAttr().Set(450.0)
        dome.CreateColorAttr().Set(Gf.Vec3f(0.94, 0.96, 1.0))
        for _ in range(4):
            simulation_app.update()
        if not stage.GetPrimAtPath(ROBOT_ROOT).IsValid():
            raise RuntimeError(f"Bare B601 asset did not compose at {ROBOT_ROOT}")
        return stage, None, None
    if not scene_path.is_file():
        raise FileNotFoundError(f"Kitchen scene does not exist: {scene_path}")
    context = omni.usd.get_context()
    print(f"[rebot_vr] opening authored scene: {scene_path}", flush=True)
    if not context.open_stage(str(scene_path)):
        raise RuntimeError(f"Isaac Sim could not open kitchen scene: {scene_path}")
    for _ in range(8):
        if not simulation_app.is_running():
            raise RuntimeError("Isaac Sim stopped while loading the kitchen scene")
        simulation_app.update()
    stage = context.get_stage()
    if stage is None or not stage.GetPrimAtPath(ROBOT_ROOT).IsValid():
        raise RuntimeError(f"Authored B601 root is missing from {scene_path}: {ROBOT_ROOT}")
    # The kitchen scene authors its own SphereLight (under
    # ROBOT_ROOT/../default_environment), tuned for the desktop viewport's
    # render/tonemapping settings. As with the bare stage, the XR compositor
    # renders stage lights rather than viewport-only lighting, and this
    # scene's RTX render settings (auto-exposure, tonemapping) are tuned for
    # that desktop path, not necessarily the XR stereo path -- add a
    # supplemental dome light so XR always has a lighting floor regardless.
    supplemental_dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/KitchenVRSupplementalLight"))
    supplemental_dome.CreateIntensityAttr().Set(450.0)
    supplemental_dome.CreateColorAttr().Set(Gf.Vec3f(0.94, 0.96, 1.0))
    rail = _mount_gantry_robot(stage)
    # Before World()/world.reset(), like everything else authored onto this stage:
    # a physics tensor view created after PhysX initializes them is invalidated.
    if ARGS.catch_plane is not False:
        floor_path = build_floor(stage, FloorConfig())
        print(
            f"[rebot_vr] catch plane authored at {floor_path} (static collider, top z=0.0); "
            "this scene otherwise has no ground plane anywhere",
            flush=True,
        )
    props = None
    if not ARGS.no_indian_props:
        props = build_indian_props(stage, KitchenPropsConfig(rail_travel=ARGS.rail_travel))
    for _ in range(4):
        simulation_app.update()
    return stage, rail, props


def _use_gantry_paths(rail: RailInfo) -> None:
    """Rebind the robot prim-path globals onto the derived gantry asset.

    The derived asset has a different hierarchy from the authored one -- its
    articulation root is a ``Geometry`` scope and ``base_link`` sits under a
    ``rail_base`` root link -- so the paths the rest of this module reads have
    to follow it. Globals rather than parameters purely to keep the change
    local; ``--bare`` never calls this and keeps the authored paths.
    """
    global ROBOT_ROOT, ARTICULATION_ROOT, ARTICULATION_VIEW_PATH, GRIPPER_LINK_PATH
    ROBOT_ROOT = rail.robot_root
    ARTICULATION_ROOT = rail.base_link_path
    ARTICULATION_VIEW_PATH = rail.articulation_path
    GRIPPER_LINK_PATH = rail.gripper_link_path


def _mount_gantry_robot(stage: object) -> RailInfo:
    """Replace the counter-mounted B601 with the rail-mounted derived asset.

    The authored robot is deactivated rather than deleted: it is a payload
    belonging to the scene file, and deactivating leaves that file untouched
    while removing the prim from composition (and therefore from physics)
    entirely.

    Everything here must land before World()/world.reset() creates the physics
    tensor views.
    """
    config = OverhangConfig(
        mount_z=ARGS.rail_mount_height,
        travel=ARGS.rail_travel,
        max_speed=ARGS.rail_speed,
        deadzone=ARGS.rail_deadzone,
    )
    authored = stage.GetPrimAtPath(ROBOT_ROOT)
    if not authored or not authored.IsValid():
        raise RuntimeError(f"Authored B601 root is missing: {ROBOT_ROOT}")
    authored.SetActive(False)
    print(f"[rebot_vr] deactivated the counter-mounted B601 at {ROBOT_ROOT}", flush=True)

    from isaacsim.core.utils.stage import add_reference_to_stage

    usd_path = build_gantry_usd(
        GantryUrdfConfig(travel=config.travel, sponge=SpongeConfig() if ARGS.wipe_task else None)
    )
    add_reference_to_stage(usd_path=usd_path, prim_path=GANTRY_ROBOT_ROOT)
    for _ in range(4):
        simulation_app.update()

    rail = build_gantry(stage, GANTRY_ROBOT_ROOT, config)
    _use_gantry_paths(rail)
    for _ in range(4):
        simulation_app.update()
    if not stage.GetPrimAtPath(ARTICULATION_ROOT).IsValid():
        raise RuntimeError(f"Gantry B601 base link did not compose at {ARTICULATION_ROOT}")
    return rail


def _configure_position_drives(
    stage: object, rail: RailInfo | None = None, sponge: SpongeConfig | None = None
) -> None:
    gains = dict(POSITION_DRIVE_GAINS)
    if rail is not None:
        gains[rail.dof_name] = RAIL_DRIVE_GAINS
    if sponge is not None:
        # Added conditionally: this function raises on a missing joint, and
        # sponge_joint does not exist on --bare or without --wipe-task.
        gains[SPONGE_JOINT_NAME] = (sponge.stiffness, sponge.damping)
    for joint_name, (stiffness, damping) in gains.items():
        prim = stage.GetPrimAtPath(f"{ROBOT_ROOT}/Physics/{joint_name}")
        if not prim or not prim.IsValid():
            raise RuntimeError(f"Missing B601 drive joint: {ROBOT_ROOT}/Physics/{joint_name}")
        drive_type = "linear" if joint_name in LINEAR_DRIVE_JOINTS else "angular"
        drive = UsdPhysics.DriveAPI.Get(prim, drive_type)
        if not drive:
            drive = UsdPhysics.DriveAPI.Apply(prim, drive_type)
        drive.CreateStiffnessAttr().Set(float(stiffness))
        drive.CreateDampingAttr().Set(float(damping))
        if sponge is not None and joint_name == SPONGE_JOINT_NAME:
            # Cap the force the spring can exert, and pin the target at rest. The
            # pad is never commanded: F = k*q only measures contact while the
            # target stays at 0, and "just command more compression" would destroy
            # exactly the signal the press indicator and coverage gate read.
            drive.CreateMaxForceAttr().Set(float(sponge.max_force))
            drive.CreateTargetPositionAttr().Set(0.0)


def _fix_counter_collision_offsets(stage: object) -> None:
    """Normalize the counter's degenerate authored contact/rest offsets.

    ``body_01_mesh_00`` (assets/kitchen/counter_a01/payloads/instances.usda)
    authors ``physxCollision:contactOffset``/``restOffset`` as ``-inf`` --
    the PhysX schema's own "auto-select a value" sentinel, so this likely
    already behaves like every other collision mesh in the asset (which has
    no override at all), but it is the only mesh authored this way and is
    worth normalizing defensively. ``body_01_obj_00`` is authored
    ``instanceable=true``, so its nested mesh is an instance proxy and
    cannot be edited directly; de-instance the wrapper first.
    """
    wrapper = stage.GetPrimAtPath(COUNTER_BODY_PATH)
    if not wrapper or not wrapper.IsValid():
        raise RuntimeError(f"Missing counter collision body: {COUNTER_BODY_PATH}")
    if wrapper.IsInstanceable():
        wrapper.SetInstanceable(False)
    mesh_path = f"{COUNTER_BODY_PATH}/body_01_mesh_00"
    mesh = stage.GetPrimAtPath(mesh_path)
    if not mesh or not mesh.IsValid():
        raise RuntimeError(f"Missing counter collision mesh: {mesh_path}")
    physx_collision = PhysxSchema.PhysxCollisionAPI(mesh)
    if not physx_collision:
        physx_collision = PhysxSchema.PhysxCollisionAPI.Apply(mesh)
    physx_collision.CreateContactOffsetAttr().Set(0.005)
    physx_collision.CreateRestOffsetAttr().Set(0.0)
    print(
        f"[rebot_vr] counter collision offsets normalized: {mesh_path} "
        "contactOffset=0.005 restOffset=0.0 (was -inf/-inf)",
        flush=True,
    )


def _deinstance_subtree(stage: object, root_path: str) -> None:
    """Clear instanceable flags throughout a subtree.

    Collision prims inside these vendored assets sit behind instanceable
    references, so they compose as instance proxies -- USD refuses to author
    any opinion (such as a material binding) on those. De-instancing has to
    repeat until no flag is left: clearing one exposes real child prims that
    may themselves be instanceable.
    """
    while True:
        root = stage.GetPrimAtPath(root_path)
        if not root or not root.IsValid():
            return
        for prim in Usd.PrimRange(root):
            if prim.IsInstanceable():
                prim.SetInstanceable(False)
                break
        else:
            return


def _bind_physics_material(stage: object, collider_prim: object, material_prim: object) -> None:
    UsdShade.MaterialBindingAPI.Apply(collider_prim)
    UsdShade.MaterialBindingAPI(collider_prim).Bind(
        UsdShade.Material(material_prim),
        bindingStrength=UsdShade.Tokens.strongerThanDescendants,
        materialPurpose="physics",
    )


def _finalize_kitchen_props(stage: object, props: PropsInfo) -> None:
    """Recolour the two SimReady mugs, and repair the collider they ship broken.

    Both jobs live here because both need the prim de-instanced first:
    ``Coffee_Mug_A01``'s mesh is authored ``instanceable = true`` behind a reference
    to ``/Instances/Mesh_218``, and USD silently refuses to author any opinion on an
    instance proxy.

    *Retint*: the mug ships purple, so "one red and one brown" needs an override
    either way. ``strongerThanDescendants`` is what lets a binding on the prop root
    beat the one authored inside the asset.

    *Collider*: the asset asks for SDF collision but authors
    ``custom token physics:approximation = "sdf"`` and never applies
    ``PhysicsMeshCollisionAPI``/``PhysxSDFMeshCollisionAPI``, so PhysX ignores the
    request, rejects a triangle mesh on a dynamic body and falls back to a convex
    hull -- a mug with no interior and no handle gap, plus two errors at every scene
    open. The scene's own bowl and onion author the same intent correctly, which is
    what marks this as an upstream slip. Re-declaring it properly is the fix.
    """
    for root_path, material_path in props.mug_tint_bindings:
        _deinstance_subtree(stage, root_path)
        prim = stage.GetPrimAtPath(root_path)
        if not prim or not prim.IsValid():
            raise RuntimeError(f"Missing kitchen prop to retint: {root_path}")
        material_prim = stage.GetPrimAtPath(material_path)
        if not material_prim or not material_prim.IsValid():
            raise RuntimeError(f"Missing kitchen prop material: {material_path}")
        UsdShade.MaterialBindingAPI.Apply(prim)
        UsdShade.MaterialBindingAPI(prim).Bind(
            UsdShade.Material(material_prim),
            bindingStrength=UsdShade.Tokens.strongerThanDescendants,
        )
        # Binding onto an instance proxy is a silent no-op, and a retint that did
        # not take looks exactly like one that did until you open the viewport --
        # so resolve it back rather than trusting the Bind() call returned.
        for mesh in Usd.PrimRange(prim):
            if not mesh.IsA(UsdGeom.Mesh):
                continue
            bound = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
            if not bound or bound.GetPath() != Sdf.Path(material_path):
                raise RuntimeError(
                    f"Retint did not take on {mesh.GetPath()}: resolved to "
                    f"{bound.GetPath() if bound else None}, expected {material_path}"
                )

    repaired: list[str] = []
    for name, root_path in props.simready_prop_paths.items():
        _deinstance_subtree(stage, root_path)
        root_prim = stage.GetPrimAtPath(root_path)
        if not root_prim or not root_prim.IsValid():
            raise RuntimeError(f"Missing kitchen prop: {root_path}")
        for prim in Usd.PrimRange(root_prim):
            if not prim.HasAPI(UsdPhysics.CollisionAPI) or not prim.IsA(UsdGeom.Mesh):
                continue
            if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                continue
            apply_mesh_collision(prim, MUG_COLLISION_APPROXIMATION)
            repaired.append(f"{name}/{prim.GetName()}")
    print(
        f"[rebot_vr] retinted {len(props.mug_tint_bindings)} kitchen prop(s) "
        f"({', '.join(path.rsplit('/', 1)[-1] for path, _ in props.mug_tint_bindings)}); "
        f"repaired {len(repaired)} unschematized collider(s) to "
        f"{MUG_COLLISION_APPROXIMATION}: {', '.join(repaired) or 'none'}",
        flush=True,
    )


def _configure_contact_materials(stage: object, props: PropsInfo | None = None) -> None:
    """Give the fingers a real friction material, and bind each graspable
    object's own authored one to its collider.

    Two independent defects, both of which make a closed gripper slide off
    whatever it is holding:

    * the B601's finger colliders bind no physics material whatsoever, so
      PhysX uses its default rather than anything gripper-like;
    * the SimReady props *do* author a physics material (onion 0.45/0.40,
      bowl 0.35/0.30) but bind only their **visual** material to the
      collider, so those authored friction values never reach PhysX either.
    """
    material_prim = UsdShade.Material.Define(stage, Sdf.Path(GRIPPER_PAD_MATERIAL_PATH)).GetPrim()
    pad_material = UsdPhysics.MaterialAPI.Apply(material_prim)
    pad_material.CreateStaticFrictionAttr().Set(GRIPPER_PAD_STATIC_FRICTION)
    pad_material.CreateDynamicFrictionAttr().Set(GRIPPER_PAD_DYNAMIC_FRICTION)
    pad_material.CreateRestitutionAttr().Set(0.0)
    # PhysX averages the two contacting materials by default, which drags the
    # pad friction down toward the held object's own (ceramic bowl 0.35), so
    # the gripper never gets the grip its pads specify. "max" keeps the pad
    # value for anything it touches, which is the point of a gripper pad.
    physx_pad_material = PhysxSchema.PhysxMaterialAPI.Apply(material_prim)
    physx_pad_material.CreateFrictionCombineModeAttr().Set("max")
    physx_pad_material.CreateRestitutionCombineModeAttr().Set("min")

    configured: list[str] = []
    for finger in ("gripper_left", "gripper_right"):
        finger_root = f"{GRIPPER_LINK_PATH}/{finger}"
        _deinstance_subtree(stage, finger_root)
        root_prim = stage.GetPrimAtPath(finger_root)
        if not root_prim or not root_prim.IsValid():
            raise RuntimeError(f"Missing B601 finger link: {finger_root}")
        for prim in Usd.PrimRange(root_prim):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                _bind_physics_material(stage, prim, material_prim)
                configured.append(str(prim.GetPath().name))
    print(
        f"[rebot_vr] gripper pad friction {GRIPPER_PAD_STATIC_FRICTION}/{GRIPPER_PAD_DYNAMIC_FRICTION} "
        f"bound to {len(configured)} finger collider(s)",
        flush=True,
    )

    # The thalis bind their own steel physics material to their colliders at author
    # time, so only the vendored SimReady props need this fix-up. Kept out of
    # GRASP_OBJECT_PATHS itself: that dict also drives --grasp-test, which AGENTS.md
    # records as unfinished and failing, and this is not the place to change it.
    simready_props = dict(GRASP_OBJECT_PATHS)
    if props is not None:
        simready_props.update(props.simready_prop_paths)
    for object_name, object_path in simready_props.items():
        object_prim = stage.GetPrimAtPath(object_path)
        if not object_prim or not object_prim.IsValid():
            continue
        authored = [
            child
            for child in stage.GetPrimAtPath(f"{object_path}/PhysicsMaterials").GetChildren()
            if child.HasAPI(UsdPhysics.MaterialAPI)
        ] if stage.GetPrimAtPath(f"{object_path}/PhysicsMaterials").IsValid() else []
        if not authored:
            print(f"[rebot_vr] {object_name}: no authored physics material to bind", flush=True)
            continue
        _deinstance_subtree(stage, object_path)
        bound = 0
        for prim in Usd.PrimRange(stage.GetPrimAtPath(object_path)):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                _bind_physics_material(stage, prim, authored[0])
                bound += 1
        friction = UsdPhysics.MaterialAPI(authored[0]).GetStaticFrictionAttr().Get()
        print(
            f"[rebot_vr] {object_name}: bound authored physics material "
            f"({authored[0].GetName()}, static friction {friction}) to {bound} collider(s)",
            flush=True,
        )


def _log_counter_sink_bbox_overlap(stage: object) -> None:
    """Diagnostic only: log the Counter/Sink world AABBs and their overlap.

    Never modifies the stage. The Sink's rim is authored flush with the
    countertop (cross-validated against SOURCE.md, the robot mount, and the
    bowl/onion rest height) -- some overlap volume is the sink dropping into
    the counter's own cutout and is expected, not a bug. Kept as a
    permanent log line so a future asset re-vendor that reintroduces real
    interpenetration is caught immediately.
    """
    counter_bbox = bounds_utils.compute_aabb(COUNTER_PATH, include_children=True)
    sink_bbox = bounds_utils.compute_aabb(SINK_PATH, include_children=True)
    overlap_extent = np.maximum(
        0.0,
        np.minimum(counter_bbox[3:], sink_bbox[3:]) - np.maximum(counter_bbox[:3], sink_bbox[:3]),
    )
    overlap_volume = float(np.prod(overlap_extent)) if np.all(overlap_extent > 0.0) else 0.0
    print(
        f"[rebot_vr] counter bbox min={counter_bbox[:3]} max={counter_bbox[3:]} "
        f"sink bbox min={sink_bbox[:3]} max={sink_bbox[3:]} "
        f"overlap_volume={overlap_volume:.6f} m^3",
        flush=True,
    )


def _anchor_fixture_to_world(stage: object, prim_path: str, joint_path: str) -> None:
    """Pin a free dynamic body exactly where it currently sits.

    The Counter and Sink are both authored as unanchored dynamic bodies with
    no joint to world and no ground plane anywhere in the kitchen
    composition -- sufficient by itself to explain visible
    instability/vibration once they settle into mutual contact. A
    UsdPhysics.FixedJoint with body1 set and body0 left unset anchors body1
    to world, but only at the joint's authored local pose; unlike the
    existing bare-stage B601FixedBaseJoint precedent (whose body happens to
    already sit at world origin), these fixtures sit at real nested-offset
    world positions, so the joint's world-side local pose must be snapshot
    from the body's *current* composed transform rather than left at the
    default identity.
    """
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        raise RuntimeError(f"Cannot anchor missing prim: {prim_path}")
    world_transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    world_translation = world_transform.ExtractTranslation()
    world_rotation = world_transform.ExtractRotationQuat()
    fixed_joint = UsdPhysics.FixedJoint.Define(stage, Sdf.Path(joint_path))
    fixed_joint.CreateBody1Rel().SetTargets([Sdf.Path(prim_path)])
    fixed_joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*world_translation))
    fixed_joint.CreateLocalRot0Attr().Set(
        Gf.Quatf(float(world_rotation.GetReal()), Gf.Vec3f(*world_rotation.GetImaginary()))
    )
    print(
        f"[rebot_vr] anchored {prim_path} to world at pos={tuple(world_translation)} via {joint_path}",
        flush=True,
    )


def _verify_fixture_stability(world: object, *, steps: int = 120, tolerance_m: float = 0.001) -> None:
    """Headless regression check: the anchored Counter/Sink must not drift."""
    counter_rigid = RigidPrim(COUNTER_BODY_PATH)
    sink_rigid = RigidPrim(SINK_BODY_PATH)
    counter_before = np.asarray(counter_rigid.get_world_poses()[0].numpy()[0], dtype=np.float64)
    sink_before = np.asarray(sink_rigid.get_world_poses()[0].numpy()[0], dtype=np.float64)
    for _ in range(steps):
        if not simulation_app.is_running():
            raise RuntimeError("Isaac Sim stopped during the counter/sink stability check")
        world.step(render=False)
    counter_after = np.asarray(counter_rigid.get_world_poses()[0].numpy()[0], dtype=np.float64)
    sink_after = np.asarray(sink_rigid.get_world_poses()[0].numpy()[0], dtype=np.float64)
    counter_drift = float(np.linalg.norm(counter_after - counter_before))
    sink_drift = float(np.linalg.norm(sink_after - sink_before))
    if counter_drift > tolerance_m:
        raise RuntimeError(f"Counter drifted {counter_drift:.6f} m over {steps} steps (tolerance {tolerance_m} m)")
    if sink_drift > tolerance_m:
        raise RuntimeError(f"Sink drifted {sink_drift:.6f} m over {steps} steps (tolerance {tolerance_m} m)")
    print(
        f"[rebot_vr] PASS: counter/sink stability check counter_drift={counter_drift:.6f} "
        f"sink_drift={sink_drift:.6f}",
        flush=True,
    )


def _verify_props_at_rest(
    stage: object,
    world: object,
    props: PropsInfo,
    *,
    steps: int = 120,
    tolerance_m: float = 0.001,
    floor_z: float = 0.90,
) -> None:
    """Headless regression check: the Indian props must sit still on the counter.

    Three separate failure modes, each measured rather than inferred:

    * a prop that is not actually a rigid body -- ``Coffee_Mug_A01`` gates its
      physics behind a ``Physics`` variant set whose other variant is ``none``, so
      a composition change could silently leave the mugs collision-free;
    * a prop that falls through or off the counter. There is no ground plane
      anywhere in this scene, so "fell" means "is still falling", which is why the
      check is against an absolute Z floor and not just displacement;
    * a prop that creeps or jitters, which is what a bad collider approximation or
      an unbound physics material looks like.
    """
    tracked: list[tuple[str, object]] = []
    for name, body_path in props.body_paths.items():
        prim = stage.GetPrimAtPath(body_path)
        if not prim or not prim.IsValid():
            raise RuntimeError(f"Kitchen prop body is missing: {body_path}")
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise RuntimeError(f"Kitchen prop {name} is not a rigid body: {body_path}")
        tracked.append((name, RigidPrim(body_path)))

    before = {name: np.asarray(rigid.get_world_poses()[0].numpy()[0], dtype=np.float64) for name, rigid in tracked}
    for _ in range(steps):
        if not simulation_app.is_running():
            raise RuntimeError("Isaac Sim stopped during the kitchen prop rest check")
        world.step(render=False)

    drifts: list[str] = []
    for name, rigid in tracked:
        after = np.asarray(rigid.get_world_poses()[0].numpy()[0], dtype=np.float64)
        drift = float(np.linalg.norm(after - before[name]))
        if after[2] < floor_z:
            raise RuntimeError(
                f"Kitchen prop {name} fell to z={after[2]:.4f} m (below {floor_z} m). This scene has no "
                "ground plane, so it will keep falling -- check its placement against the counter bounds"
            )
        if drift > tolerance_m:
            raise RuntimeError(
                f"Kitchen prop {name} drifted {drift:.6f} m over {steps} steps (tolerance {tolerance_m} m)"
            )
        drifts.append(f"{name}={drift:.6f}")
    print(f"[rebot_vr] PASS: props at rest {' '.join(drifts)}", flush=True)


def _rail_test_snapshot(stick_x: float) -> VRControllerSnapshot:
    """Synthetic snapshot that only deflects the rail thumbstick.

    ``squeeze`` stays 0 so the EEF motion clutch is never engaged -- the point
    is to prove the rail is genuinely independent of it.
    """
    return VRControllerSnapshot(
        raw_position=np.zeros(3, dtype=np.float64),
        raw_orientation_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        position=np.zeros(3, dtype=np.float64),
        orientation=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        rail_axis=float(stick_x),
        pose_source="rail-test",
    )


def _drive_rail(
    controller: CartesianVRController,
    jacobian: PhysXArticulationJacobian,
    world: World,
    stick_x: float,
    steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Hold the rail stick at ``stick_x`` and return the final base/EEF world positions."""
    snapshot = _rail_test_snapshot(stick_x)
    for _ in range(steps):
        if not simulation_app.is_running():
            raise RuntimeError("Isaac Sim stopped during the gantry rail check")
        now = time.monotonic()
        snapshot.last_valid_time = now
        controller.step(snapshot, now)
        world.step(render=False)
    base_position = np.asarray(jacobian.base_prim.get_world_poses()[0].numpy()[0], dtype=np.float64)
    ee_position = np.asarray(jacobian.ee_prim.get_world_poses()[0].numpy()[0], dtype=np.float64)
    return base_position, ee_position


def _verify_overhang_rail(
    controller: CartesianVRController,
    jacobian: PhysXArticulationJacobian,
    world: World,
    rail: RailInfo,
    *,
    steps: int = 240,
    tolerance_m: float = 0.02,
) -> None:
    """Headless regression check for the inverted gantry mount and its slide.

    Everything here is asserted from *measured* physics state rather than from
    the absence of an exception: that the robot composed where the prismatic
    joint expects it (no snap on the first step), that the base really travels
    along the rail axis and only along it, that it stops at both travel limits,
    and that the arm rides along with the carriage.
    """
    axis = rail.axis_index
    other_axes = [index for index in range(3) if index != axis]

    if controller.rail_dof_index is None:
        raise RuntimeError("The gantry rail is not bound to an articulation DOF")

    base_positions, base_orientations = jacobian.base_prim.get_world_poses()
    start_position = np.asarray(base_positions.numpy()[0], dtype=np.float64)
    start_orientation = quat_normalize(np.asarray(base_orientations.numpy()[0], dtype=np.float64))
    mount_error = float(np.linalg.norm(start_position - np.asarray(rail.mount_position, dtype=np.float64)))
    if mount_error > tolerance_m:
        raise RuntimeError(
            f"B601 base settled {mount_error:.4f} m from the authored gantry mount "
            f"{rail.mount_position}: measured {tuple(np.round(start_position, 4))} "
            "(the prismatic joint and the authored transform disagree)"
        )
    # The mount inverts the robot, so its own +Z must point along world -Z.
    base_up_world = quaternion_to_rotation(start_orientation) @ np.array([0.0, 0.0, 1.0])
    if base_up_world[2] > -0.99:
        raise RuntimeError(
            f"B601 is not hanging inverted: base +Z maps to world {tuple(np.round(base_up_world, 4))}"
        )

    forward_base, forward_ee = _drive_rail(controller, jacobian, world, 1.0, steps)
    forward_travel = float(forward_base[axis] - start_position[axis])
    if forward_travel <= 0.05:
        raise RuntimeError(f"Rail did not slide along +{rail.axis}: travel={forward_travel:.4f} m")
    off_axis_drift = float(max(abs(forward_base[index] - start_position[index]) for index in other_axes))
    if off_axis_drift > tolerance_m:
        raise RuntimeError(
            f"Rail carriage drifted {off_axis_drift:.4f} m off the {rail.axis} axis: "
            f"{tuple(np.round(forward_base, 4))}"
        )
    if forward_base[axis] > rail.upper + tolerance_m:
        raise RuntimeError(
            f"Rail overran its upper limit {rail.upper:+.3f} m: {forward_base[axis]:+.4f} m"
        )

    reverse_base, reverse_ee = _drive_rail(controller, jacobian, world, -1.0, 2 * steps)
    if reverse_base[axis] >= forward_base[axis] - 0.05:
        raise RuntimeError(
            f"Rail did not slide back along -{rail.axis}: "
            f"{forward_base[axis]:+.4f} -> {reverse_base[axis]:+.4f} m"
        )
    if reverse_base[axis] < rail.lower - tolerance_m:
        raise RuntimeError(
            f"Rail overran its lower limit {rail.lower:+.3f} m: {reverse_base[axis]:+.4f} m"
        )

    # The arm is bolted to the carriage, so the EEF must travel with it. This is
    # what confirms the whole articulation rides the rail rather than the base
    # sliding out from under a world-anchored arm.
    carriage_travel = float(reverse_base[axis] - forward_base[axis])
    ee_travel = float(reverse_ee[axis] - forward_ee[axis])
    if abs(ee_travel - carriage_travel) > 0.05:
        raise RuntimeError(
            f"EEF did not ride the carriage: base moved {carriage_travel:+.4f} m "
            f"but the EEF moved {ee_travel:+.4f} m"
        )
    print(
        f"[rebot_vr] PASS: gantry rail check mount_error={mount_error:.4f} "
        f"forward={forward_base[axis]:+.4f} reverse={reverse_base[axis]:+.4f} "
        f"limits=[{rail.lower:+.2f}, {rail.upper:+.2f}] "
        f"off_axis_drift={off_axis_drift:.4f} ee_ride_error={abs(ee_travel - carriage_travel):.4f}",
        flush=True,
    )


def _verify_inverted_control_frame(
    controller: CartesianVRController,
    jacobian: PhysXArticulationJacobian,
    world: World,
    *,
    steps: int = 120,
) -> None:
    """Raising the controller must raise the EEF, even on an inverted mount.

    The bare stage's own directional regression asserts this in *base* Z, which
    is unambiguous only while the base is upright. Inverted, base +Z is world
    -Z, so this has to be checked in world terms -- it is the specific failure
    ``vr_teleop_math.controller_pose_to_root`` exists to prevent.
    """
    synthetic = VRControllerSnapshot(
        raw_position=np.zeros(3, dtype=np.float64),
        raw_orientation_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        position=np.zeros(3, dtype=np.float64),
        orientation=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        squeeze=1.0,
        pose_source="inverted-frame-test",
    )
    synthetic.last_valid_time = time.monotonic()
    controller.step(synthetic, synthetic.last_valid_time)
    start_ee_z = float(jacobian.ee_prim.get_world_poses()[0].numpy()[0][2])

    # +1 cm along world up, expressed in the pre-root-conversion controller
    # frame that openxr_pose_to_base produces.
    synthetic.position = np.array([0.0, 0.0, 0.01], dtype=np.float64)
    for _ in range(steps):
        if not simulation_app.is_running():
            raise RuntimeError("Isaac Sim stopped during the inverted control-frame check")
        now = time.monotonic()
        synthetic.last_valid_time = now
        controller.step(synthetic, now)
        world.step(render=False)
    world_z_delta = float(jacobian.ee_prim.get_world_poses()[0].numpy()[0][2]) - start_ee_z
    if world_z_delta <= 1e-4:
        raise RuntimeError(
            "Commanding the controller upward moved the EEF the wrong way on the inverted "
            f"mount: world_z_delta={world_z_delta:.3e}"
        )

    # Hold the SAME target and confirm the arm stays put. This is the
    # regression guard for the solver's joint-limit clamp: before that fix the
    # running pose estimate advanced by motion a saturated joint never made, so
    # the arm kept re-solving against a pose it was not in and walked itself
    # down onto the countertop with the operator touching nothing. Measured 0.0
    # mm of drift after the fix, ~170 mm of collapse before it.
    settled = np.asarray(jacobian.ee_prim.get_world_poses()[0].numpy()[0], dtype=np.float64)
    for _ in range(steps * 3):
        if not simulation_app.is_running():
            raise RuntimeError("Isaac Sim stopped during the static-target drift check")
        now = time.monotonic()
        synthetic.last_valid_time = now
        controller.step(synthetic, now)
        world.step(render=False)
    drift = float(
        np.linalg.norm(
            np.asarray(jacobian.ee_prim.get_world_poses()[0].numpy()[0], dtype=np.float64) - settled
        )
    )
    if drift > 0.005:
        raise RuntimeError(
            f"EEF drifted {drift * 1000:.1f} mm while the commanded target was unchanged"
        )
    print(
        f"[rebot_vr] PASS: inverted control-frame check world_z_delta={world_z_delta:.3e} "
        f"static_target_drift={drift * 1000:.2f} mm",
        flush=True,
    )


def _full_orientation_enabled() -> bool:
    """Whether roll and pitch are tracked as well as yaw (VR/keyboard only).

    Yaw-only is the right default for a headset: it stops an unintended wrist
    tilt from coupling into arm motion. --gamepad never calls this: Isaac Lab's
    Se3Gamepad always drives the full 6-DOF pose delta, so there is no
    yaw-only/full-orientation distinction left to make for that mode.
    """
    return bool(ARGS.full_orientation)


def _wipe_task_mount_is_reachable(mount_z: float) -> bool:
    """Can the pad be held flat on the counter from this mount height?

    Measured by sampling the derived URDF: the pad's face can be held horizontal
    at most 0.7527 m below the mount, and wiping height is COUNTER_TOP_Z plus the
    pad stack less its preload. See scripts/wipe_reach.py and CLAUDE.md.
    """
    from overhang_rail import COUNTER_TOP_Z

    sponge = SpongeConfig()
    required_drop = COUNTER_TOP_Z + sponge.stack_height - sponge.q_target
    return (mount_z - required_drop) <= MAX_FACE_DOWN_DROP_M


def _validate_args() -> None:
    if ARGS.wipe_task:
        if ARGS.bare:
            raise ValueError("--wipe-task needs the kitchen scene: there is no counter to wipe on --bare")
        if not _wipe_task_mount_is_reachable(ARGS.rail_mount_height):
            raise ValueError(
                f"--wipe-task cannot work at --rail-mount-height {ARGS.rail_mount_height}: the pad's face can "
                f"be held flat at most {MAX_FACE_DOWN_DROP_M} m below the mount, and this counter needs more "
                "than that. Pointing the wrist down and reaching down compete for the same joint2/joint3 range. "
                "Use --rail-mount-height 1.47 (the measured optimum); anything above ~1.785 has no solution."
            )
    if ARGS.render_every < 1 or ARGS.control_every < 1 or ARGS.refresh_every < 1:
        raise ValueError("--render-every, --control-every, and --refresh-every must be at least 1")
    if ARGS.position_scale <= 0.0 or ARGS.rotation_scale <= 0.0:
        raise ValueError("--position-scale and --rotation-scale must be positive")
    if ARGS.workspace_radius <= 0.0 or ARGS.stale_timeout <= 0.0 or ARGS.calibration_timeout <= 0.0:
        raise ValueError("--workspace-radius, --stale-timeout, and --calibration-timeout must be positive")
    if not 0.0 <= ARGS.grip_release < ARGS.grip_engage <= 1.0:
        raise ValueError("Grip thresholds must satisfy 0 <= --grip-release < --grip-engage <= 1")
    if ARGS.translation_deadband < 0.0 or ARGS.rotation_deadband_deg < 0.0:
        raise ValueError("--translation-deadband and --rotation-deadband-deg cannot be negative")
    eye_position = np.asarray(ARGS.xr_eye_position, dtype=np.float64)
    look_at = np.asarray(ARGS.xr_look_at, dtype=np.float64)
    if not np.isfinite(eye_position).all() or not np.isfinite(look_at).all():
        raise ValueError("--xr-eye-position and --xr-look-at must be finite")
    if np.linalg.norm((look_at - eye_position)[:2]) < 1e-6:
        raise ValueError("--xr-eye-position and --xr-look-at must differ horizontally")
    if ARGS.xr_anchor_position is not None and not np.isfinite(ARGS.xr_anchor_position).all():
        raise ValueError("--xr-anchor-position must be finite")
    if ARGS.no_render and ARGS.cloudxr:
        raise ValueError("--no-render cannot be combined with --cloudxr; live XR must render frames")
    if not ARGS.headless and ARGS.no_render:
        raise ValueError("--no-render is only valid for the headless smoke check; live XR must render frames")
    if ARGS.grasp_test and ARGS.bare:
        raise ValueError("--grasp-test requires the kitchen scene (remove --bare)")
    if ARGS.keyboard and ARGS.gamepad:
        raise ValueError("--keyboard and --gamepad both drive the same controller; pick one")
    if (ARGS.keyboard or ARGS.gamepad) and ARGS.desktop_lead_limit <= 0.0:
        raise ValueError("--desktop-lead-limit must be positive")
    if ARGS.gamepad:
        # The scripted test drives a fake gamepad object, not carb.input, so it
        # needs neither a live window nor physical hardware -- exempt it from
        # the same --no-render check real --gamepad requires.
        if ARGS.no_render and not ARGS.gamepad_scripted_test:
            raise ValueError("--gamepad needs a visible window; drop --no-render")
        if ARGS.gamepad_pos_sensitivity <= 0.0 or ARGS.gamepad_rot_sensitivity <= 0.0:
            raise ValueError("--gamepad-pos-sensitivity and --gamepad-rot-sensitivity must be positive")
        if not 0.0 <= ARGS.gamepad_deadzone < 1.0:
            raise ValueError("--gamepad-deadzone must be in [0, 1)")
    elif ARGS.gamepad_scripted_test:
        raise ValueError("--gamepad-scripted-test requires --gamepad")
    if ARGS.keyboard:
        if ARGS.cloudxr:
            raise ValueError(
                "--keyboard is the no-headset path; drop --cloudxr (or drop --keyboard to stream to the Quest)"
            )
        if ARGS.no_render:
            raise ValueError("--keyboard needs a visible window; drop --no-render")
        if ARGS.keyboard_speed <= 0.0 or ARGS.keyboard_yaw_speed <= 0.0:
            raise ValueError("--keyboard-speed and --keyboard-yaw-speed must be positive")
    if not ARGS.bare:
        if ARGS.refresh_every > 1:
            # The root-frame EEF pose and Jacobian are both derived from the
            # base pose read inside jacobian.evaluate(). On a fixed base a stale
            # read is harmless; on the sliding gantry it is real tracking error
            # for every skipped step.
            raise ValueError("--refresh-every must be 1 on the gantry: a stale base pose mistracks a moving rail")
        # Surfaces a bad --rail-* combination now, with the same message the
        # gantry itself would raise, instead of part-way through opening the scene.
        OverhangConfig(
            mount_z=ARGS.rail_mount_height,
            travel=ARGS.rail_travel,
            max_speed=ARGS.rail_speed,
            deadzone=ARGS.rail_deadzone,
        )


def _configure_xr_view(
    manager: TeleopManager,
    head_snapshot: HeadPoseSnapshot,
    world: World,
    *,
    render: bool,
) -> None:
    """Place the tracked eyes at a stable front-right robot viewpoint."""
    if ARGS.xr_anchor_position is not None:
        anchor_position = tuple(float(value) for value in ARGS.xr_anchor_position)
        manager.set_xr_anchor_pos(anchor_position)
        print(
            "[rebot_vr] WARNING: --xr-anchor-position is deprecated; using its old "
            f"fixed-position/identity-rotation behavior at {anchor_position}",
            flush=True,
        )
        return

    deadline = time.monotonic() + ARGS.calibration_timeout
    while simulation_app.is_running():
        if head_snapshot.raw_position is not None and head_snapshot.raw_orientation_xyzw is not None:
            anchor_position, anchor_orientation = compute_xr_anchor(
                head_snapshot.raw_position,
                head_snapshot.raw_orientation_xyzw,
                ARGS.xr_eye_position,
                ARGS.xr_look_at,
            )
            if manager.xr_anchor is None:
                raise RuntimeError("TeleopManager connected without creating an XR anchor")
            # Rotation first, then translation: the final combined transform
            # places the current raw head pose exactly at the requested eye.
            manager.xr_anchor.set_anchor_rot(tuple(float(value) for value in anchor_orientation))
            manager.set_xr_anchor_pos(tuple(float(value) for value in anchor_position))
            yaw_deg = np.degrees(2.0 * np.arctan2(anchor_orientation[2], anchor_orientation[3]))
            print(
                "[rebot_vr] XR view calibrated from live headset: "
                f"eye={tuple(float(v) for v in ARGS.xr_eye_position)} "
                f"look_at={tuple(float(v) for v in ARGS.xr_look_at)} "
                f"anchor={tuple(np.round(anchor_position, 4))} yaw={yaw_deg:+.1f}deg",
                flush=True,
            )
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(
                "Timed out waiting for a valid headset pose for XR view calibration: "
                f"callbacks={head_snapshot.callback_count} state={head_snapshot.last_tracking_state}"
            )
        world.step(render=render)


def _start_stereo_xr() -> None:
    """Select and start Kit's stereo VR display before teleop connects.

    TeleopManager owns tracking and controller callbacks, but it does not
    start the XR display itself.  Starting only the manager leaves the normal
    desktop viewport running while CloudXR receives an empty/black stream.
    """
    try:
        from omni.kit.xr.core import XRCore, XRSettings
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError("Isaac Sim XR Core is unavailable; use the XR VR experience") from exc

    extension_manager = omni.kit.app.get_app().get_extension_manager()
    required = ("omni.kit.xr.core", "omni.kit.xr.system.openxr")
    missing = [name for name in required if not extension_manager.is_extension_enabled(name)]
    if missing:
        raise RuntimeError(f"Stereo XR extensions are not enabled: {missing}")

    xr_core = XRCore.get_singleton()
    if xr_core is None:
        raise RuntimeError("XR Core did not initialize; refusing to start tracking-only teleoperation")
    xr_settings = XRSettings.get_singleton()

    registration_deadline = time.monotonic() + 15.0
    profile_names: set[str] = set()
    system_names: set[str] = set()
    while simulation_app.is_running() and time.monotonic() < registration_deadline:
        profile_names = {str(name) for name in xr_core.get_profile_name_list()}
        system_names = {str(name) for name in xr_core.get_system_names()}
        if "vr" in profile_names and "OpenXR" in system_names:
            break
        simulation_app.update()
    if "vr" not in profile_names or "OpenXR" not in system_names:
        raise RuntimeError(
            "Stereo XR did not register the required profile/system: "
            f"profiles={sorted(profile_names)} systems={sorted(system_names)}"
        )

    # XR 109 can reset an early per-profile enable request.  Select the
    # profile first, then toggle the global setting after one Kit update.
    xr_settings.set_setting("persistent/activeProfile", "vr")
    xr_settings.set_setting(("profile/persistent/system/display", "vr"), "OpenXR")
    # Near-native resolution/quality by explicit choice: a 0.25 multiplier
    # (1/16th the pixel count) paired with the "performance" preset was
    # producing a visibly blurry stream. Valid renderQuality values are
    # "performance" | "balanced" | "quality" | "off" (use the stage's own
    # render settings) -- "quality" matches the near-native resolution
    # target instead of undercutting it. This increases GPU render and
    # encoder load; if the stream stutters or drops further, that's the
    # tradeoff to revisit (lower resolutionMultiplier back down, or "balanced").
    xr_settings.set_setting(("profile/persistent/renderQuality", "vr"), "quality")
    xr_settings.set_setting(("profile/persistent/device/requestQuadviewMode", "vr"), False)
    xr_settings.set_setting(("profile/persistent/render/resolutionMultiplier", "vr"), 0.9)
    xr_settings.set_setting("enabled", False)
    simulation_app.update()
    xr_settings.set_setting("enabled", True)

    print("[rebot_vr] starting stereo XR display (waiting for headset frames)", flush=True)
    display_deadline = time.monotonic() + 15.0
    while simulation_app.is_running() and time.monotonic() < display_deadline:
        status_message = str(carb.settings.get_settings().get("/xr/status/message") or "")
        waiting_for_client = status_message.strip().lower() in {"waiting for connection", "no xr system"}
        if (
            xr_core.get_current_profile_name() == "vr"
            and xr_core.is_xr_enabled()
            and xr_core.is_xr_display_enabled()
            and not waiting_for_client
        ):
            break
        simulation_app.update()

    profile_name = xr_core.get_current_profile_name()
    xr_enabled = xr_core.is_xr_enabled()
    display_enabled = xr_core.is_xr_display_enabled()
    status_message = str(carb.settings.get_settings().get("/xr/status/message") or "")
    waiting_for_client = status_message.strip().lower() in {"waiting for connection", "no xr system"}
    print(
        "[rebot_vr] XR state: "
        f"profile={profile_name!r} enabled={xr_enabled} display={display_enabled} "
        f"status={status_message or 'none'}",
        flush=True,
    )
    if profile_name != "vr" or not xr_enabled or not display_enabled or waiting_for_client:
        xr_error = carb.settings.get_settings().get("/xr/status/error")
        raise RuntimeError(
            "Stereo XR display is not ready: "
            f"profile={profile_name!r} enabled={xr_enabled} display={display_enabled} "
            f"status={status_message or 'none'} error={xr_error or 'none'}"
        )


def _wrist_test_snapshot(yaw_deg: float, *, reset_pressed: bool = False) -> VRControllerSnapshot:
    """Build a synthetic right-controller snapshot for a pure base-Z yaw command.

    Position is held at the calibration origin throughout, isolating
    rotation-only effects. No real OpenXR/CloudXR pose is involved.
    """
    orientation = quat_from_rotvec([0.0, 0.0, float(np.radians(yaw_deg))])
    return VRControllerSnapshot(
        raw_position=np.zeros(3, dtype=np.float64),
        raw_orientation_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        position=np.zeros(3, dtype=np.float64),
        orientation=orientation,
        squeeze=1.0,
        reset_pressed=reset_pressed,
        pose_source="wrist-test",
    )


def _run_wrist_test(
    controller: CartesianVRController,
    jacobian: PhysXArticulationJacobian,
    world: World,
) -> None:
    """Headless-only: drive the clutch with scripted synthetic wrist rotations.

    Mimics the right Quest grip pose end to end (no OpenXR/CloudXR involved)
    so the "point wrist right" live-session behavior can be reproduced and
    inspected step by step, at full per-physics-step resolution, without a
    headset. ``--debug-input`` only prints once per second, which cannot
    distinguish a genuinely discontinuous per-frame signal from a large but
    smooth, continuous swing sampled coarsely -- this prints every step.
    """
    dt = float(world.get_physics_dt())
    steps_per_second = max(1, round(1.0 / dt)) if dt > 0.0 else 60

    previous_orientation: list[np.ndarray | None] = [None]

    def log_step(label: str, step_index: int, yaw_deg: float) -> None:
        measured_position, measured_orientation, _, _ = jacobian.evaluate()
        actual_joints = np.asarray(controller.robot.get_dof_positions().numpy()[0, :6], dtype=np.float64)
        # Linearized prediction from the Jacobian/dq actually applied this
        # step, versus the orientation change actually observed. If these
        # disagree (direction or magnitude), the Jacobian/DOF mapping itself
        # is suspect for rotation; if they agree, the arm is moving exactly
        # as the solve intends and any remaining lag is a convergence-rate
        # question, not a correctness bug.
        predicted_step = controller.current_jacobian @ controller.last_joint_delta
        if previous_orientation[0] is not None:
            actual_rot_step = quat_error_rotvec(measured_orientation, previous_orientation[0])
        else:
            actual_rot_step = np.zeros(3, dtype=np.float64)
        previous_orientation[0] = measured_orientation.copy()
        print(
            f"[wrist_test] {label} step={step_index} cmd_yaw_deg={yaw_deg:+.2f} "
            f"target_b={np.array2string(controller.target_position, precision=4)} "
            f"measured_b={np.array2string(measured_position, precision=4)} "
            f"measured_orient_b={np.array2string(measured_orientation, precision=4)} "
            f"pos_err_b={np.array2string(controller.last_position_error, precision=4)} "
            f"rot_err_b={np.array2string(controller.last_orientation_error, precision=4)} "
            f"rot_delta_deg={np.degrees(controller.last_yaw_delta):+.2f} "
            f"min_sv={controller.min_singular_value:.3e} "
            f"ik_err={np.linalg.norm(controller.last_error):.3e} "
            f"dq_norm={np.linalg.norm(controller.last_joint_delta):.3e} "
            f"predicted_rot_step={np.array2string(predicted_step[3:], precision=5)} "
            f"actual_rot_step={np.array2string(actual_rot_step, precision=5)} "
            f"arm_target={np.array2string(controller.arm_target, precision=4)} "
            f"actual_joints={np.array2string(actual_joints, precision=4)}",
            flush=True,
        )

    print(
        f"[wrist_test] arm_lower={np.array2string(controller.arm_lower, precision=4)} "
        f"arm_upper={np.array2string(controller.arm_upper, precision=4)}",
        flush=True,
    )

    # Engage the clutch at a clean zero-yaw origin.
    synthetic = _wrist_test_snapshot(0.0)
    synthetic.last_valid_time = time.monotonic()
    controller.step(synthetic, synthetic.last_valid_time)
    initial_position, _, _, _ = jacobian.evaluate()
    print(
        f"[wrist_test] engaged; initial measured EEF position={np.array2string(initial_position, precision=4)}",
        flush=True,
    )

    # Sequence A: clean pure-yaw ramp, 0 -> 90 degrees over ~2 seconds. Tests
    # whether a smooth, continuous, position-held yaw command alone keeps
    # the measured EEF Z essentially constant.
    ramp_steps = int(round(2.0 * steps_per_second))
    for i in range(1, ramp_steps + 1):
        yaw_deg = 90.0 * (i / ramp_steps)
        synthetic = _wrist_test_snapshot(yaw_deg)
        synthetic.last_valid_time = time.monotonic()
        controller.step(synthetic, synthetic.last_valid_time)
        world.step(render=False)
        log_step("A", i, yaw_deg)
    ramp_end_position, _, _, _ = jacobian.evaluate()
    ramp_z_drift = float(ramp_end_position[2] - initial_position[2])
    print(f"[wrist_test] sequence A complete; z_drift={ramp_z_drift:+.4e}", flush=True)

    # Sequence A-hold: keep the target fixed at 90 degrees for another ~2
    # seconds. Real wrist motion rotates then holds, unlike a perpetually
    # advancing ramp -- this checks whether the error actually converges to
    # zero once the target stops moving, which the ramp alone cannot show.
    hold_steps = int(round(2.0 * steps_per_second))
    for i in range(1, hold_steps + 1):
        synthetic = _wrist_test_snapshot(90.0)
        synthetic.last_valid_time = time.monotonic()
        controller.step(synthetic, synthetic.last_valid_time)
        world.step(render=False)
        log_step("A-hold", i, 90.0)
    hold_end_position, _, _, _ = jacobian.evaluate()
    hold_z_drift = float(hold_end_position[2] - ramp_end_position[2])
    print(
        f"[wrist_test] sequence A-hold complete; z_drift_during_hold={hold_z_drift:+.4e} "
        f"final_rot_err_norm={np.linalg.norm(controller.last_orientation_error):.3e}",
        flush=True,
    )

    # Rebase to a clean zero-yaw baseline (same mechanism as the real
    # left-Y rebase) before sequence B, so B's numbers are directly
    # comparable to a fresh live session.
    synthetic = _wrist_test_snapshot(0.0, reset_pressed=True)
    synthetic.last_valid_time = time.monotonic()
    controller.step(synthetic, synthetic.last_valid_time)
    baseline_position, _, _, _ = jacobian.evaluate()

    # Sequence B: replay the yaw-delta swing pattern from the live session's
    # 1-second-apart debug log, stepped smoothly between waypoints (that is
    # what actually happened between two consecutive prints). Tests whether
    # a genuinely large/fast -- but still continuous -- commanded yaw swing
    # is what drives the EEF down, even though each instant is a clean signal.
    waypoints_deg = [
        0.0, -13.0, 0.0, 7.0, 22.0, -10.0, -4.0, -17.0, 3.0, 16.0,
        -62.0, 27.0, 38.0, 33.0, 16.0, 55.0, 72.0,
    ]
    transition_steps = max(1, int(round(0.3 * steps_per_second)))
    step_counter = 0
    for start_deg, end_deg in zip(waypoints_deg[:-1], waypoints_deg[1:]):
        for i in range(1, transition_steps + 1):
            step_counter += 1
            yaw_deg = start_deg + (end_deg - start_deg) * (i / transition_steps)
            synthetic = _wrist_test_snapshot(yaw_deg)
            synthetic.last_valid_time = time.monotonic()
            controller.step(synthetic, synthetic.last_valid_time)
            world.step(render=False)
            log_step("B", step_counter, yaw_deg)
    swing_end_position, _, _, _ = jacobian.evaluate()
    swing_z_drift = float(swing_end_position[2] - baseline_position[2])
    print(f"[wrist_test] sequence B complete; z_drift={swing_z_drift:+.4e}", flush=True)


def _wrap_to_pi(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def _converge_snapshot_to_target(
    controller: CartesianVRController,
    world: object,
    snapshot: VRControllerSnapshot,
    *,
    controller_position: np.ndarray,
    controller_orientation: np.ndarray,
    max_steps: int,
    # The arm is position-drive compliant, so it holds a steady-state offset
    # from the commanded pose under gravity (~1 cm / ~8 deg measured at
    # countertop height). These tolerances accept that droop; they are well
    # inside the clearance a ~7 cm object leaves in a 14 cm gripper.
    position_tolerance: float = 0.02,
    orientation_tolerance: float = 0.25,
    settle_steps: int = 5,
) -> None:
    """Drive the synthetic snapshot to a controller-frame pose and step
    physics until the controller's own tracked pose error stays small for
    several consecutive steps. Mirrors the existing --bare +1cm directional
    check's synthetic-snapshot idiom rather than inventing a new mechanism.
    """
    snapshot.position = np.asarray(controller_position, dtype=np.float64).copy()
    snapshot.orientation = quat_normalize(np.asarray(controller_orientation, dtype=np.float64))
    converged_for = 0
    position_error = orientation_error = float("inf")
    for step_index in range(max_steps):
        if not simulation_app.is_running():
            raise RuntimeError("Isaac Sim stopped during the grasp test")
        now = time.monotonic()
        snapshot.last_valid_time = now
        controller.step(snapshot, now)
        world.step(render=False)
        position_error = float(np.linalg.norm(controller.last_position_error))
        orientation_error = float(np.linalg.norm(controller.last_orientation_error))
        if ARGS.debug_input and step_index % 25 == 0:
            print(
                f"[rebot_vr] grasp test step={step_index} pos_err={position_error:.4f} "
                f"rot_err={orientation_error:.4f} min_sv={controller.min_singular_value:.3e}",
                flush=True,
            )
        if position_error < position_tolerance and orientation_error < orientation_tolerance:
            converged_for += 1
        else:
            converged_for = 0
        if converged_for >= settle_steps:
            return
    raise RuntimeError(
        f"Grasp test target did not converge within {max_steps} steps "
        f"(position_error={position_error:.4f} orientation_error={orientation_error:.4f})"
    )


def _close_gripper_and_settle(
    controller: CartesianVRController,
    world: object,
    robot: Articulation,
    snapshot: VRControllerSnapshot,
    *,
    max_steps: int = 180,
    settle_steps: int = 5,
    position_epsilon: float = 1e-4,
    # The position drive ramps from rest, so the first few steps move the
    # fingers less than position_epsilon and would otherwise register as
    # "settled" before the gripper has closed at all.
    min_steps: int = 30,
    damped_body: object | None = None,
) -> None:
    """Command full trigger squeeze and step until the finger joints settle.

    Settling (rather than reaching the commanded position) is the right
    stop condition: closing on a real object stalls the fingers against
    contact well before they reach the commanded closed target.

    ``damped_body`` has its velocity zeroed each step. A weightless object
    waiting between the open fingers is otherwise pushed clear by the first
    finger that touches it, long before the second one can trap it; zeroing
    velocity (rather than forcing its pose, which shoves the fingers open
    instead) lets contact still seat the object without it drifting away.
    """
    snapshot.trigger = 1.0
    previous = np.asarray(robot.get_dof_positions().numpy()[0, 6:8], dtype=np.float64)
    settled_for = 0
    for step_index in range(max_steps):
        if not simulation_app.is_running():
            raise RuntimeError("Isaac Sim stopped during the grasp test gripper-close loop")
        if damped_body is not None:
            damped_body.set_velocities(
                linear_velocities=np.zeros((1, 3), dtype=np.float32),
                angular_velocities=np.zeros((1, 3), dtype=np.float32),
            )
        now = time.monotonic()
        snapshot.last_valid_time = now
        controller.step(snapshot, now)
        world.step(render=False)
        current = np.asarray(robot.get_dof_positions().numpy()[0, 6:8], dtype=np.float64)
        if float(np.linalg.norm(current - previous)) < position_epsilon:
            settled_for += 1
        else:
            settled_for = 0
        previous = current
        if step_index + 1 >= min_steps and settled_for >= settle_steps:
            print(f"[rebot_vr] grasp test gripper settled at {np.array2string(current, precision=4)}", flush=True)
            return
    print(f"[rebot_vr] grasp test gripper close ended at {np.array2string(previous, precision=4)}", flush=True)


def _run_grasp_test(controller: CartesianVRController, world: object, robot: Articulation) -> None:
    """Scripted grasp-and-lift regression check for the bowl and onion.

    Holds the calibrated home EEF orientation throughout and approaches
    horizontally along the gripper's own fixed reach axis. The fingers are
    rigidly perpendicular to that axis (measured live: they spread along the
    EEF's local Y, and the finger midpoint sits GRIPPER_FINGER_OFFSET_M
    along local -X from gripper_link), so simply placing that midpoint at
    the object's center makes the fingers straddle it -- no wrist rotation
    required. Commanding a yaw to match an object's own authored pinch axis
    was tried first and abandoned: it demanded ~95 degrees of wrist rotation
    that this arm cannot reach at countertop height, stalling the IK at a
    stable ~32-degree orientation error.

    All object geometry read here is in WORLD coordinates, but this
    controller's poses/targets are in B601 ROOT coordinates -- object
    positions are converted with pose_in_root_frame() before use.
    """
    stage = omni.usd.get_context().get_stage()
    snapshot = VRControllerSnapshot(
        raw_position=np.zeros(3, dtype=np.float64),
        raw_orientation_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
        position=np.zeros(3, dtype=np.float64),
        orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        squeeze=1.0,
        pose_source="grasp-test",
    )
    snapshot.last_valid_time = time.monotonic()
    # First step engages the clutch and calibrates at this zero reference,
    # matching the proven --bare "+1cm" precedent -- rebases without a jump.
    controller.step(snapshot, snapshot.last_valid_time)
    world.step(render=False)
    home_rotation = quaternion_to_rotation(controller.current_orientation)
    reach_axis = home_rotation @ np.array([-1.0, 0.0, 0.0])
    spread_axis = home_rotation @ np.array([0.0, 1.0, 0.0])
    home_orientation = controller.current_orientation.copy()

    base_positions, base_orientations = controller.jacobian.base_prim.get_world_poses()
    base_position_world = np.asarray(base_positions.numpy()[0], dtype=np.float64)
    base_orientation_world = quat_normalize(np.asarray(base_orientations.numpy()[0], dtype=np.float64))
    identity_orientation = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def to_root(position_world: np.ndarray) -> np.ndarray:
        position_root, _ = pose_in_root_frame(
            base_position_world, base_orientation_world, position_world, identity_orientation
        )
        return position_root

    def finger_midpoint_root() -> np.ndarray:
        return controller.current_position + reach_axis * GRIPPER_FINGER_OFFSET_M

    def to_world(position_root: np.ndarray) -> np.ndarray:
        return base_position_world + quaternion_to_rotation(base_orientation_world) @ position_root

    for object_name, object_path in GRASP_OBJECT_PATHS.items():
        object_prim = stage.GetPrimAtPath(object_path)
        if not object_prim or not object_prim.IsValid():
            raise RuntimeError(
                f"Grasp test object missing: {object_path} "
                "(requires network access to the SimReady S3 bucket at scene-open time)"
            )
        object_rigid = RigidPrim(GRASP_BODY_PATHS[object_name])
        object_bbox = bounds_utils.compute_aabb(object_path, include_children=True)
        extent = np.asarray(object_bbox[3:], dtype=np.float64) - np.asarray(object_bbox[:3], dtype=np.float64)
        # Present the object's narrowest horizontal axis to the fingers. The
        # onion is 0.099 m across one way and 0.071 m the other -- only the
        # latter fits the ~0.10 m usable opening, which is exactly why the
        # asset's own Grasp_Point pair runs along its narrow axis.
        narrow_axis_is_y = float(extent[1]) <= float(extent[0])
        span = float(min(extent[0], extent[1]))
        yaw_to_narrow = 0.0 if narrow_axis_is_y else np.pi / 2.0
        rim_grip = span > GRIPPER_USABLE_OPENING_M - 0.01
        if rim_grip:
            print(
                f"[rebot_vr] grasp test {object_name}: narrowest width {span:.3f} m still exceeds the "
                f"{GRIPPER_USABLE_OPENING_M:.3f} m usable opening -- gripping its rim wall instead",
                flush=True,
            )

        # Open the fingers, then place the object where they can close on it.
        # This deliberately isolates grip-and-hold from the arm's separate
        # reach limitation (MIN_REACH_RADIUS_M): the props sit closer to the
        # base than the arm can descend to at countertop height, so driving
        # the arm to them is a different, unsolved problem. What this check
        # verifies is the part the gripper fixes are responsible for -- that
        # a closed gripper actually holds an object against gravity instead
        # of letting it slide out.
        snapshot.trigger = 0.0
        for _ in range(45):
            now = time.monotonic()
            snapshot.last_valid_time = now
            controller.step(snapshot, now)
            world.step(render=False)

        pose_before = object_rigid.get_world_poses()
        orientation_world = quat_mul(
            quat_from_rotvec([0.0, 0.0, yaw_to_narrow]),
            np.asarray(pose_before[1].numpy()[0], dtype=np.float64),
        )
        body_offset = np.asarray(pose_before[0].numpy()[0], dtype=np.float64) - np.array(
            [
                (object_bbox[0] + object_bbox[3]) / 2.0,
                (object_bbox[1] + object_bbox[4]) / 2.0,
                (object_bbox[2] + object_bbox[5]) / 2.0,
            ],
            dtype=np.float64,
        )
        target_center_root = finger_midpoint_root()
        if rim_grip:
            # Offset so one finger lands inside the bowl and one outside,
            # straddling the rim wall rather than the whole diameter.
            target_center_root = target_center_root - spread_axis * (span / 2.0)
        placement_world = to_world(target_center_root) + body_offset
        # Float the object while the fingers travel toward it, so it does not
        # simply fall out of the open gripper before contact. Gravity is
        # restored before anything is measured, so the grip -- not this
        # scaffolding -- is what has to hold it.
        object_rigid.set_enabled_gravities([False])
        object_rigid.set_world_poses(
            positions=placement_world.reshape(1, 3), orientations=orientation_world.reshape(1, 4)
        )
        object_rigid.set_velocities(
            linear_velocities=np.zeros((1, 3), dtype=np.float32),
            angular_velocities=np.zeros((1, 3), dtype=np.float32),
        )
        world.step(render=False)
        position_before = np.asarray(object_rigid.get_world_poses()[0].numpy()[0], dtype=np.float64)

        _close_gripper_and_settle(controller, world, robot, snapshot, damped_body=object_rigid)
        object_rigid.set_enabled_gravities([True])
        # Let the object settle into the closed grip under its own weight
        # before measuring, so a grip that cannot hold it fails here rather
        # than appearing to succeed.
        for _ in range(45):
            now = time.monotonic()
            snapshot.last_valid_time = now
            controller.step(snapshot, now)
            world.step(render=False)
        grip_position = np.asarray(object_rigid.get_world_poses()[0].numpy()[0], dtype=np.float64)
        settle_drop = float(position_before[2] - grip_position[2])

        calibration = controller.calibration
        lift_point = controller.current_position + np.array([0.0, 0.0, 0.10])
        controller_position = calibration.controller_position + (lift_point - calibration.eef_position)
        _converge_snapshot_to_target(
            controller,
            world,
            snapshot,
            controller_position=controller_position,
            controller_orientation=home_orientation,
            max_steps=200,
        )
        # Hold the lifted pose briefly: a marginal grip slips during the hold
        # rather than during the lift itself.
        for _ in range(60):
            now = time.monotonic()
            snapshot.last_valid_time = now
            controller.step(snapshot, now)
            world.step(render=False)

        position_after = np.asarray(object_rigid.get_world_poses()[0].numpy()[0], dtype=np.float64)
        lift = float(position_after[2] - grip_position[2])
        slip = float(np.linalg.norm(position_after - grip_position - np.array([0.0, 0.0, lift])))
        if settle_drop > 0.03:
            raise RuntimeError(
                f"Grasp test failed for {object_name}: fell {settle_drop:.4f} m out of the closed gripper "
                "before the lift even started -- the grip did not hold it"
            )
        if lift < 0.05:
            raise RuntimeError(
                f"Grasp test failed for {object_name}: rose only {lift:.4f} m of the commanded 0.10 m "
                f"(placed at {np.array2string(position_before, precision=3)}) -- the grip slipped"
            )
        if slip > 0.05:
            raise RuntimeError(
                f"Grasp test failed for {object_name}: slid {slip:.4f} m sideways within the gripper "
                "(tolerance 0.05 m)"
            )
        print(
            f"[rebot_vr] PASS: grasp test {object_name} held and lifted {lift:.4f} m "
            f"(lateral slip {slip:.4f} m, mass {float(object_rigid.get_masses().numpy()[0][0]):.3f} kg)",
            flush=True,
        )

        snapshot.trigger = 0.0
        now = time.monotonic()
        snapshot.last_valid_time = now
        controller.step(snapshot, now)
        world.step(render=False)


def _run_teleop_loop(
    world: World,
    controller: CartesianVRController,
    snapshot: VRControllerSnapshot,
    rail: RailInfo | None,
    *,
    render: bool,
    driver: KeyboardTeleopDriver | None,
) -> None:
    """The live teleoperation loop, shared by the XR and keyboard sessions.

    Both sessions differ only in where the snapshot comes from: OpenXR fills it
    asynchronously through TeleopManager's observer, while ``driver`` polls it
    synchronously here. Everything else -- timeline Stop/Play recovery, render
    cadence, diagnostics -- is identical, and the Stop/Play handling in
    particular is subtle enough that a second copy would drift out of sync.
    """
    last_time = time.monotonic()
    physics_step = 0
    last_debug = 0.0
    # The timeline's Stop button tears down the physics tensor views, so
    # articulation reads/writes must halt the moment it is pressed -- but the
    # session itself stays open, keeping the XR stream and the Kit window alive
    # so Play can resume teleoperation instead of forcing a relaunch.
    timeline_playing = True
    resume_hint = "press ` to re-engage" if driver is not None else "squeeze the right grip to re-engage"
    while simulation_app.is_running():
        if not world.is_playing():
            if timeline_playing:
                timeline_playing = False
                print(
                    "[rebot_vr] timeline stopped; teleoperation paused (press Play to resume)",
                    flush=True,
                )
            simulation_app.update()
            continue
        if not timeline_playing:
            # Stop resets the stage, so re-initialize physics and re-read the
            # arm before commanding anything at all.
            world.reset()
            controller.resume_after_timeline_restart()
            snapshot.last_valid_time = None
            if driver is not None:
                driver.resume_after_timeline_restart()
            timeline_playing = True
            last_time = time.monotonic()
            print(
                f"[rebot_vr] timeline resumed; holding the measured pose -- {resume_hint}",
                flush=True,
            )
        now = time.monotonic()
        controller.dt = min(float(world.get_physics_dt()), max(0.0, now - last_time))
        last_time = now
        if driver is not None:
            driver.poll(controller.dt)
        controller.step(snapshot, now)
        if driver is not None and controller.last_leash_correction.any():
            driver.unwind(controller.last_leash_correction)
        physics_step += 1
        should_render = render and physics_step % ARGS.render_every == 0
        world.step(render=should_render)
        if not should_render:
            # Physics-only World.step does not dispatch Kit's global update
            # event, so keep OpenXR snapshots (and keyboard input) flowing when
            # a reduced render cadence is requested. The default cadence renders
            # once per step and does not take this extra path.
            simulation_app.update()
        if ARGS.debug_input and now - last_debug >= 1.0:
            last_debug = now
            fresh = tracking_is_fresh(snapshot.last_valid_time, now, ARGS.stale_timeout)
            rail_debug = (
                ""
                if rail is None
                else (
                    f"rail_stick={snapshot.rail_axis:+.2f} "
                    f"rail_target={controller.rail_target:+.3f} "
                    f"rail_measured={controller.measured_rail_position:+.3f} "
                )
            )
            print(
                f"[rebot_vr] tracked={fresh} squeeze={snapshot.squeeze:.2f} "
                f"{rail_debug}"
                f"clutch={controller.clutch_active} trigger={snapshot.trigger:.2f} "
                f"source={snapshot.pose_source} raw_oxr_delta="
                f"{np.array2string(controller.last_raw_delta, precision=3)} base_delta="
                f"{np.array2string(controller.last_base_delta, precision=3)} "
                f"raw_orient_xyzw={np.array2string(snapshot.raw_orientation_xyzw, precision=4) if snapshot.raw_orientation_xyzw is not None else None} "
                f"rot_delta_deg={np.degrees(controller.last_yaw_delta):+.1f} "
                f"target_b={np.array2string(controller.target_position, precision=3)} "
                f"pos_err_b={np.array2string(controller.last_position_error, precision=3)} "
                f"rot_err_b={np.array2string(controller.last_orientation_error, precision=3)} "
                f"min_sv={controller.min_singular_value:.3e} "
                f"gripper={controller.gripper_target:.3f} "
                f"ik_err={np.linalg.norm(controller.last_error):.3e}",
                flush=True,
            )


def _set_desktop_camera_view() -> None:
    """Frame the desktop viewport the same way for every desktop mode.

    The XR eye/look-at defaults are already aimed at the robot for whichever
    scene is loaded, so they double as the desktop camera framing.
    """
    from isaacsim.core.utils.viewports import set_camera_view

    set_camera_view(
        eye=[float(value) for value in ARGS.xr_eye_position],
        target=[float(value) for value in ARGS.xr_look_at],
        camera_prim_path="/OmniverseKit_Persp",
    )


def _run_desktop_session(
    world: World,
    controller: CartesianVRController,
    snapshot: VRControllerSnapshot,
    rail: RailInfo | None,
    *,
    render: bool,
) -> None:
    """Drive the scene from this machine's keyboard, in a Kit window."""
    _set_desktop_camera_view()
    driver = KeyboardTeleopDriver(
        snapshot,
        linear_speed=ARGS.keyboard_speed,
        yaw_speed=np.deg2rad(ARGS.keyboard_yaw_speed),
        workspace_radius=ARGS.workspace_radius,
    )
    banner = KeyboardTeleopDriver.mapping_banner(has_rail=rail is not None)
    print(banner, flush=True)
    print("[rebot_vr] keyboard session ready; click the viewport, then press ` (backtick) to engage", flush=True)
    try:
        _run_teleop_loop(world, controller, snapshot, rail, render=render, driver=driver)
    finally:
        close = getattr(driver, "close", None)
        if close is not None:
            close()


def _run_isaaclab_gamepad_session(
    world: World,
    controller: IsaacLabGamepadController,
    *,
    render: bool,
) -> None:
    """Isaac Lab Se3Gamepad + DifferentialIKController loop (--gamepad only).

    Forked from _run_teleop_loop, not shared with it: this path has no
    VRControllerSnapshot, no driver.poll()/.unwind(), no leash, no rail, no
    clutch, so the state shapes no longer match closely enough to justify one
    function. The Play/Stop timeline recovery below is intentionally identical
    to _run_teleop_loop's -- keep the two in sync if either changes.
    """
    last_time = time.monotonic()
    physics_step = 0
    last_debug = 0.0
    timeline_playing = True
    while simulation_app.is_running():
        if not world.is_playing():
            if timeline_playing:
                timeline_playing = False
                print(
                    "[rebot_vr] timeline stopped; teleoperation paused (press Play to resume)",
                    flush=True,
                )
            simulation_app.update()
            continue
        if not timeline_playing:
            world.reset()
            controller.resume_after_timeline_restart()
            timeline_playing = True
            last_time = time.monotonic()
            print("[rebot_vr] timeline resumed; teleop resumes with the sticks", flush=True)
        now = time.monotonic()
        # Clamped the same way _run_teleop_loop clamps controller.dt: a single
        # tick can never be charged for more than one physics step's worth of
        # motion, so a debugger pause or a slow frame can't turn into one huge
        # jump once multiplied through in IsaacLabGamepadController.step().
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
            print(
                f"[rebot_vr] gamepad command={np.array2string(controller.last_command.numpy(), precision=3)} "
                f"gripper={controller.last_sent_gripper} lead={controller.last_lead:.4f} "
                f"rot_lead={controller.last_rot_lead:.4f} ik_err={controller.last_ik_error:.2e} "
                f"min_sv={controller.min_singular_value:.3e}",
                flush=True,
            )


class _ScriptedGamepadStub:
    """Fake Se3Gamepad for --gamepad-scripted-test: replays a fixed schedule.

    The real Se3Gamepad needs a live Kit app window and physical hardware, so
    it cannot be driven from a headless script. IsaacLabGamepadController only
    ever calls .advance()/.reset() on whatever sits in self.gamepad, so
    swapping this in (via gamepad_override) exercises the exact same
    DifferentialIKController/PhysX code path with a scripted, deterministic
    command sequence instead of a human hand -- letting the dt-scaling and
    sensitivity math be checked with no display and no pad in the loop.
    """

    def __init__(self, schedule: list[tuple[str, int, np.ndarray]]) -> None:
        self.schedule = schedule
        self.phase_index = 0
        self.tick_in_phase = 0

    def advance(self):
        import torch

        if self.phase_index >= len(self.schedule):
            command = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        else:
            _, count, vector = self.schedule[self.phase_index]
            command = vector
            self.tick_in_phase += 1
            if self.tick_in_phase >= count:
                self.phase_index += 1
                self.tick_in_phase = 0
        return torch.tensor(command, dtype=torch.float32)

    def reset(self) -> None:
        self.phase_index = 0
        self.tick_in_phase = 0


def _run_isaaclab_gamepad_scripted_test(world: World, controller: IsaacLabGamepadController) -> None:
    """Headless, hardware-free check of the gamepad rate math (--gamepad-scripted-test).

    Replays fixed stick deflections through the real DifferentialIKController/
    PhysX loop with real physics dt, and compares measured EEF displacement
    against sensitivity * elapsed_sim_time -- the same quantity a human would
    judge by feel, but numeric and reproducible without a display or pad.
    """
    pos_rate = controller.pos_sensitivity
    rot_rate = controller.rot_sensitivity
    schedule = [
        ("still", 30, np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)),
        ("+X", 90, np.array([pos_rate, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)),
        ("still", 30, np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)),
        ("+yaw", 90, np.array([0.0, 0.0, 0.0, 0.0, 0.0, rot_rate, 1.0], dtype=np.float32)),
        ("still", 30, np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)),
        # The reported frame bug: push +X, yaw the arm 90 degrees, then push
        # +X again. In "base" both pushes move along root X. In "tool-yaw" the
        # second push follows the tool's new heading instead, which is what the
        # operator sees. Compared by hand across --gamepad-frame, since
        # "expected" here is frame-dependent.
        ("frame_pushA", 60, np.array([pos_rate, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)),
        ("frame_yaw90", 120, np.array([0.0, 0.0, 0.0, 0.0, 0.0, rot_rate, 1.0], dtype=np.float32)),
        ("frame_pushB", 60, np.array([pos_rate, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)),
        ("still", 60, np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)),
        # Sustained rotation, then rotation mixed with translation: the
        # reported "when I turn the robot it just gets worse" case, and the one
        # that exposes position/orientation competing inside the single stacked
        # DLS error vector.
        ("spin_yaw", 180, np.array([0.0, 0.0, 0.0, 0.0, 0.0, rot_rate, 1.0], dtype=np.float32)),
        ("still", 60, np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)),
        ("pitch+move", 180, np.array([pos_rate, 0.0, 0.0, 0.0, rot_rate, 0.0, 1.0], dtype=np.float32)),
        ("still", 60, np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)),
        # Drive far past the workspace so the arm provably stalls: this is the
        # windup case the leash exists for, and the phase that reproduced the
        # "error just increases and it becomes uncontrollable" report.
        ("stall_+X", 240, np.array([pos_rate, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)),
        # Sticks released after the stall: lead must fall back to ~0, not stay
        # pinned at the leash cap the way it did before.
        ("recover", 120, np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)),
    ]
    controller.gamepad = _ScriptedGamepadStub(schedule)
    print(f"[rebot_vr] scripted gamepad test starting: {[(name, count) for name, count, _ in schedule]}", flush=True)

    last_time = time.monotonic()
    dt_values: list[float] = []
    phase_start_position = None
    phase_start_orientation = None
    phase_start_sim_time = 0.0
    elapsed_sim_time = 0.0
    phase_index = 0
    tick_in_phase = 0

    while phase_index < len(schedule):
        now = time.monotonic()
        dt = min(float(world.get_physics_dt()), max(0.0, now - last_time))
        last_time = now
        dt_values.append(dt)

        if tick_in_phase == 0:
            # Measure in the SOLVER's frame (fixed rail_base), the same frame
            # the commands are expressed in. Reading jacobian.evaluate() here
            # instead reports base_link-relative pose, which is inverted 180
            # degrees about X and rides the rail -- so Y/Z and yaw come out
            # sign-flipped against the command and rail motion vanishes.
            start_pose = controller.solver.forward(controller._measured_chain_q())
            phase_start_position = start_pose.translation.copy()
            phase_start_orientation = start_pose.rotation.copy()
            phase_start_sim_time = elapsed_sim_time

        controller.step(dt)
        elapsed_sim_time += dt
        world.step(render=False)
        tick_in_phase += 1

        name, count, vector = schedule[phase_index]
        if tick_in_phase >= count:
            end_pose = controller.solver.forward(controller._measured_chain_q())
            end_min_sv = controller.min_singular_value
            phase_dt_total = elapsed_sim_time - phase_start_sim_time
            measured_dpos = end_pose.translation - phase_start_position
            measured_drot = controller.solver._pin.log3(
                end_pose.rotation @ phase_start_orientation.T
            )
            expected_dpos = vector[:3].astype(np.float64) * phase_dt_total
            expected_drot = vector[3:6].astype(np.float64) * phase_dt_total
            print(
                f"[rebot_vr] phase={name!r} ticks={count} sim_dt_total={phase_dt_total:.4f}s "
                f"measured_dpos={np.array2string(measured_dpos, precision=4)} "
                f"expected_dpos={np.array2string(expected_dpos, precision=4)} "
                f"measured_drot={np.array2string(measured_drot, precision=4)} "
                f"expected_drot={np.array2string(expected_drot, precision=4)} "
                f"lead={controller.last_lead:.4f} rot_lead={controller.last_rot_lead:.4f} "
                f"ik_err={controller.last_ik_error:.2e} ik_iters={controller.last_ik_iterations} "
                f"min_sv={end_min_sv:.3e}",
                flush=True,
            )
            phase_index += 1
            tick_in_phase = 0

    dt_arr = np.asarray(dt_values)
    print(
        f"[rebot_vr] PASS: scripted gamepad test complete; ticks={len(dt_arr)} "
        f"dt_min={dt_arr.min():.5f} dt_max={dt_arr.max():.5f} dt_mean={dt_arr.mean():.5f}",
        flush=True,
    )


def main() -> None:
    manager: TeleopManager | None = None
    controller_observer = None
    head_observer = None
    try:
        _validate_args()
        ensure_robot_asset()
        from isaacsim.core.simulation_manager import SimulationManager

        if not SimulationManager.switch_physics_engine("physx", verbose=True):
            raise RuntimeError("Could not switch Isaac Sim to PhysX")
        stage, rail, props = _open_scene(ARGS.scene, bare=ARGS.bare)
        _configure_position_drives(stage, rail, SpongeConfig() if ARGS.wipe_task else None)
        if not ARGS.bare:
            _fix_counter_collision_offsets(stage)
            _configure_contact_materials(stage, props)
            if props is not None:
                _finalize_kitchen_props(stage, props)
            _log_counter_sink_bbox_overlap(stage)
            _anchor_fixture_to_world(stage, COUNTER_BODY_PATH, "/CounterWithSink/CounterFixedBaseJoint")
            _anchor_fixture_to_world(stage, SINK_BODY_PATH, "/CounterWithSink/SinkFixedBaseJoint")
        print(f"[rebot_vr] validated B601 root {ROBOT_ROOT}", flush=True)

        world = World()
        robot = Articulation(ARTICULATION_VIEW_PATH)
        # Register the articulation, root, and EEF tensor views before reset;
        # adding a new view after PhysX tensor initialization invalidates the
        # existing simulation view in Isaac Sim 6.
        # --gamepad solves the tool pose with the rail in the chain (7 DOF,
        # redundant). Decided here, before world.reset(): every tensor view must
        # exist before PhysX initializes them. VR/--keyboard keep the 6-DOF arm
        # chain and drive the rail as their own separate axis off LB/RB.
        jacobian = PhysXArticulationJacobian(
            robot,
            rail_dof_name=rail.dof_name if (ARGS.gamepad and rail is not None) else None,
        )
        render = not ARGS.no_render
        world.reset()
        world.step(render=render)
        if not world.is_playing():
            raise RuntimeError("Physics timeline did not start; check the selected physics backend")
        initial_jacobian = jacobian.evaluate()[2]
        print(
            f"[rebot_vr] PhysX Jacobian shape: {initial_jacobian.shape}; "
            f"gripper_link_index={jacobian.ee_link_index} "
            f"fixed_base={jacobian.fixed_base} arm_column_start={jacobian.arm_column_start} "
            f"arm_dof_indices={jacobian.arm_dof_indices} dof_names={jacobian.dof_names} "
            f"min_sv={jacobian.last_min_singular_value:.3e}",
            flush=True,
        )

        if ARGS.gamepad:
            # Isaac Lab's Se3Gamepad + DifferentialIKController own gamepad
            # input and IK end to end for this mode -- no CartesianVRController,
            # no VRControllerSnapshot, no XR setup.
            gamepad_controller = IsaacLabGamepadController(
                robot,
                jacobian,
                deadzone=ARGS.gamepad_deadzone,
                pos_sensitivity=ARGS.gamepad_pos_sensitivity,
                rot_sensitivity=np.deg2rad(ARGS.gamepad_rot_sensitivity),
                target_lead_limit=ARGS.desktop_lead_limit,
                # The IK model comes from the same URDF the simulated robot was
                # imported from, so the rail and the 180 degree inversion are
                # already baked into it -- no separate frame correction needed.
                urdf_path=str(
                    build_gantry_urdf(GantryUrdfConfig(travel=ARGS.rail_travel))
                    if rail is not None
                    else ensure_source_urdf()
                ),
                command_frame=ARGS.gamepad_frame,
                gamepad_override=_ScriptedGamepadStub([]) if ARGS.gamepad_scripted_test else None,
                use_isaaclab_ik=ARGS.gamepad_isaaclab_ik,
            )
            if ARGS.gamepad_scripted_test:
                try:
                    _run_isaaclab_gamepad_scripted_test(world, gamepad_controller)
                finally:
                    gamepad_controller.close()
                return
            _set_desktop_camera_view()
            print(
                "[rebot_vr] Se3Gamepad mapping (fixed axes): left stick=X/Y, "
                "right stick U/D=Z, right stick L/R=yaw, D-pad U/D=pitch, "
                "D-pad L/R=roll, X=toggle gripper open/close. "
                f"Translation frame={ARGS.gamepad_frame}; the rail is solved as part of the "
                "arm (no LB/RB axis, no START rebase -- release the sticks to rebase)",
                flush=True,
            )
            print("[rebot_vr] gamepad session ready; move a stick to move the gripper", flush=True)
            try:
                _run_isaaclab_gamepad_session(world, gamepad_controller, render=render)
            finally:
                gamepad_controller.close()
            return

        controller = CartesianVRController(
            robot,
            jacobian,
            dt=float(world.get_physics_dt()),
            refresh_every=ARGS.refresh_every,
            control_every=ARGS.control_every,
            position_scale=ARGS.position_scale,
            rotation_scale=ARGS.rotation_scale,
            workspace_radius=ARGS.workspace_radius,
            stale_timeout=ARGS.stale_timeout,
            grip_engage=ARGS.grip_engage,
            grip_release=ARGS.grip_release,
            translation_deadband=ARGS.translation_deadband,
            rotation_deadband=np.deg2rad(ARGS.rotation_deadband_deg),
            full_orientation=_full_orientation_enabled(),
            rail=rail,
            rail_speed=ARGS.rail_speed,
            rail_deadzone=ARGS.rail_deadzone,
            target_lead_limit=ARGS.desktop_lead_limit if ARGS.keyboard else None,
        )
        scene_label = "bare B601" if ARGS.bare else "kitchen"
        orientation_label = "full roll+pitch+yaw" if _full_orientation_enabled() else "yaw-only"
        print(
            f"[rebot_vr] PHYSX {scene_label} scene ready; "
            f"B601 base-frame XYZ+{orientation_label} VR IK active",
            flush=True,
        )

        snapshot = VRControllerSnapshot()
        head_snapshot = HeadPoseSnapshot()
        # ``headless`` controls only the local Kit window.  The default is a
        # live XR session rendered without a desktop viewport; the explicit
        # ``--no-render`` flag is the non-XR scene/Jacobian smoke path.
        if ARGS.no_render:
            latched_hold_target = controller.arm_target.copy()
            for _ in range(30):
                controller.step(snapshot, time.monotonic())
                world.step(render=False)
            hold_target_delta = float(np.linalg.norm(controller.arm_target - latched_hold_target))
            measured_joint_error = float(np.linalg.norm(controller.measured_arm_position - latched_hold_target))
            if hold_target_delta > 1e-12:
                raise RuntimeError(
                    "Released-clutch hold target drifted during smoke check: "
                    f"target_delta={hold_target_delta:.3e}"
                )

            # Bare-stage directional regression: engage at an arbitrary grip
            # origin, move that converted pose +1 cm along base Z, and verify
            # both the linearized PhysX-Jacobian command and measured EEF move
            # upward. Orientation remains at the calibrated value.
            directional_message = ""
            if ARGS.bare:
                synthetic = VRControllerSnapshot(
                    raw_position=np.zeros(3, dtype=np.float64),
                    raw_orientation_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
                    position=np.zeros(3, dtype=np.float64),
                    orientation=np.array([1.0, 0.0, 0.0, 0.0]),
                    squeeze=1.0,
                    pose_source="grip-smoke",
                )
                synthetic.last_valid_time = time.monotonic()
                controller.step(synthetic, synthetic.last_valid_time)
                initial_eef_position = controller.current_position.copy()
                initial_base_positions, _ = jacobian.base_prim.get_world_poses()
                initial_base_position = np.asarray(initial_base_positions.numpy()[0], dtype=np.float64)
                synthetic.position = np.array([0.0, 0.0, 0.01], dtype=np.float64)
                synthetic.raw_position = np.array([0.0, 0.01, 0.0], dtype=np.float64)
                synthetic.last_valid_time = time.monotonic()
                controller.step(synthetic, synthetic.last_valid_time)
                predicted_cartesian_step = controller.current_jacobian @ controller.last_joint_delta
                if predicted_cartesian_step[2] <= 0.0:
                    raise RuntimeError(
                        "PhysX IK predicted the wrong base-Z direction: "
                        f"Jdq={np.array2string(predicted_cartesian_step, precision=4)}"
                    )
                for _ in range(120):
                    now = time.monotonic()
                    synthetic.last_valid_time = now
                    controller.step(synthetic, now)
                    world.step(render=False)
                measured_position, _, _, _ = jacobian.evaluate()
                measured_z_delta = float(measured_position[2] - initial_eef_position[2])
                final_base_positions, _ = jacobian.base_prim.get_world_poses()
                final_base_position = np.asarray(final_base_positions.numpy()[0], dtype=np.float64)
                base_position_delta = float(np.linalg.norm(final_base_position - initial_base_position))
                if measured_z_delta <= 1e-4:
                    raise RuntimeError(
                        "Bare B601 failed the +Z motion check: "
                        f"measured_z_delta={measured_z_delta:.3e}"
                    )
                if base_position_delta > 1e-4:
                    raise RuntimeError(
                        "Bare B601 fixed base drifted during smoke check: "
                        f"base_position_delta={base_position_delta:.3e}"
                    )
                directional_message = (
                    f" predicted_z_step={predicted_cartesian_step[2]:.3e}"
                    f" measured_z_delta={measured_z_delta:.3e}"
                    f" base_position_delta={base_position_delta:.3e}"
                )
            if not ARGS.bare:
                _verify_fixture_stability(world)
                if props is not None:
                    _verify_props_at_rest(stage, world, props)
                if rail is not None:
                    _verify_overhang_rail(controller, jacobian, world, rail)
                    _verify_inverted_control_frame(controller, jacobian, world)
            print(
                "[rebot_vr] PASS: headless scene/PhysX-Jacobian/IK check complete; "
                f"fixed_hold_target_delta={hold_target_delta:.3e} "
                f"measured_joint_error={measured_joint_error:.3e}"
                f"{directional_message}",
                flush=True,
            )
            if ARGS.wrist_test:
                if not ARGS.bare:
                    raise RuntimeError("--wrist-test requires --bare")
                _run_wrist_test(controller, jacobian, world)
            if ARGS.grasp_test:
                _run_grasp_test(controller, world, robot)
                print("[rebot_vr] PASS: grasp test (bowl + onion)", flush=True)
            return

        if ARGS.keyboard:
            # Returns before any XR/CloudXR setup: the desktop modes are
            # ordinary sessions and must not need a headset or runtime present.
            _run_desktop_session(world, controller, snapshot, rail, render=render)
            return

        _start_stereo_xr()
        manager = TeleopManager()
        manager.set_coordinate_system(CoordinateSystem.ISAAC_SIM)
        controller_observer = snapshot.update
        head_observer = head_snapshot.update
        manager.add_controller_inputs_observer(controller_observer)
        manager.add_head_observer(head_observer)
        connected, connect_message = manager.execute_command(TeleopCommand.CONNECT)
        if not connected:
            raise RuntimeError(
                "OpenXR connection failed. Launch with isaac-sim.xr.vr.sh on an XR-capable host "
                "and verify the Meta Quest OpenXR runtime is active."
            )
        print(f"[rebot_vr] OpenXR: {connect_message}", flush=True)
        _configure_xr_view(manager, head_snapshot, world, render=render)

        rail_mapping = "" if rail is None else ", left stick X=slide along the gantry rail"
        print(
            f"[rebot_vr] Quest mapping: right grip pose=base XYZ+{orientation_label} EEF, "
            f"hold right grip button=motion clutch, right trigger=gripper, left Y=rebase target"
            f"{rail_mapping}",
            flush=True,
        )
        calibration_deadline = time.monotonic() + ARGS.calibration_timeout
        while simulation_app.is_running():
            if snapshot.position is not None and snapshot.orientation is not None:
                print(
                    "[rebot_vr] right controller ready; hold right grip to engage and rebase EEF motion",
                    flush=True,
                )
                break
            if time.monotonic() >= calibration_deadline:
                print(
                    "[rebot_vr] tracking diagnostics: "
                    f"callbacks={snapshot.callback_count} "
                    f"right_snapshots={snapshot.right_seen_count} "
                    f"aim_valid={snapshot.aim_valid_count} "
                    f"grip_valid={snapshot.grip_valid_count} "
                    f"source={snapshot.pose_source} "
                    f"state={snapshot.last_tracking_state}",
                    flush=True,
                )
                raise RuntimeError(
                    "Timed out waiting for a valid right Quest controller pose; "
                    "check headset tracking and OpenXR runtime."
                )
            # Keep submitting XR frames while waiting for the operator to
            # move the right controller into the calibration pose.
            world.step(render=render)

        _run_teleop_loop(world, controller, snapshot, rail, render=render, driver=None)
    except Exception as exc:
        print(f"[rebot_vr] ERROR: {exc}", flush=True)
        raise
    finally:
        if manager is not None:
            try:
                if controller_observer is not None:
                    manager.remove_controller_inputs_observer(controller_observer)
                if head_observer is not None:
                    manager.remove_head_observer(head_observer)
                manager.destroy()
            except Exception as exc:  # pragma: no cover - Kit shutdown path
                print(f"[rebot_vr] cleanup warning: {exc}", flush=True)
        simulation_app.close()


if __name__ == "__main__":
    main()
