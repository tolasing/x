"""Drive the XLeRobot in Isaac Sim from a Quest (XLeVR, or Isaac Sim's XR from the robot's head) or the keyboard,
with XLeRobot's own control laws. ``--vr-check``, ``--xr-check`` and ``--keyboard-check`` prove them headlessly."""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--vr", action="store_true", help="serve XLeVR and drive the robot from a headset")
    mode.add_argument("--vr-check", action="store_true", help="assert the VR path end to end; exits non-zero")
    mode.add_argument(
        "--xr",
        action="store_true",
        help="see from the robot's head in the headset, over Isaac Sim's XR (CloudXR); start it with "
        "scripts/launch_xlerobot_xr.sh",
    )
    mode.add_argument(
        "--xr-check", action="store_true", help="assert the XR path with no headset or runtime; exits non-zero"
    )
    mode.add_argument("--keyboard", action="store_true", help="drive the robot from the keyboard, in the window")
    mode.add_argument(
        "--keyboard-check", action="store_true", help="assert every keyboard axis headlessly; exits non-zero"
    )
    parser.add_argument("--headless", action="store_true", help="run without a window")
    parser.add_argument("--no-render", action="store_true", help="step physics without rendering")
    parser.add_argument(
        "--https-port", type=int, default=8443, help="XLeVR's web page (the websocket is fixed at 8442)"
    )
    parser.add_argument(
        "--xr-view",
        choices=("behind", "head"),
        default="behind",
        help="with --xr: a chase view behind and above the robot, or the robot's own head camera",
    )
    parser.add_argument(
        "--xr-quality",
        choices=("performance", "balanced", "quality"),
        default="performance",
        help="with --xr: Isaac Sim's XR render preset (omni.kit.xr.core's xr.rendersettings.*)",
    )
    # Measured headless in the kitchen on the RTX 5050 8 GB, Quest 3S profile (2048x1792 per eye),
    # performance preset: x1.0 renders in 91 ms (9.5 Hz loop), x0.5 in 32 ms (23 Hz), x0.35 in 21 ms (31 Hz).
    parser.add_argument(
        "--xr-resolution",
        type=float,
        default=0.5,
        metavar="SCALE",
        help="with --xr: Isaac Sim's XR render resolution multiplier; lower is sharper motion, blurrier image",
    )
    parser.add_argument("--settle-ticks", type=int, default=120, help="ticks each check phase settles for")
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
sys.stdout.reconfigure(line_buffering=True)

from isaacsim import SimulationApp  # noqa: E402

# --xr needs Isaac Sim's own VR experience: it starts omni.kit.xr, where the desktop one only registers it.
simulation_app = SimulationApp(
    {"headless": ARGS.headless, "renderer": "RaytracedLighting", "width": 1280, "height": 720},
    experience=f"/isaac-sim/apps/isaacsim.exp.{'base.xr.vr' if ARGS.xr else 'full'}.kit",
)

if ARGS.xr or ARGS.xr_check:
    from isaacsim.core.utils.extensions import enable_extension

    from xlerobot.xr import TELEOP_EXTENSION

    enable_extension(TELEOP_EXTENSION)

import math  # noqa: E402
import signal  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from xlerobot.environment import environment_from_args  # noqa: E402
from xlerobot.keyboard_control import KeyboardControl  # noqa: E402
from xlerobot.robot import build_xlerobot_usd  # noqa: E402
from xlerobot.scene import (  # noqa: E402
    BASE_LINK,
    LEFT_ARM,
    RIGHT_ARM,
    LinkProbe,
    as_numpy,
    base_floor_filters,
    build_stage,
    find_articulation_root,
    yaw_matrix,
)
from xlerobot.vr import WEBSOCKET_PORT, XLeVRServer, lan_ip  # noqa: E402
from xlerobot.vr_control import (  # noqa: E402
    FLEX_GAIN,
    FLEX_OFFSET_DEG,
    INITIAL_EE,
    ROLL_GAIN,
    ROLL_OFFSET_DEG,
    VR_SCALE,
    VR_SHOULDER,
    WARMUP_TICKS,
    XLeVRControl,
)
from xlerobot.xr import (  # noqa: E402
    ASSUMED_PRESSED_VALUE,
    BUTTON_NAMES,
    CLIENT_SETTINGS,
    CLIENT_URL,
    FLOOR_SPACE_MIN_EYE_HEIGHT_M,
    KIT_XR_YAW_OFFSET_RAD,
    OXR_TO_ISS,
    VIEW_OFFSETS_M,
    ControllerState,
    Recentre,
    RecentreGesture,
    RobotEye,
    XLeVRFeed,
    XrSession,
    anchor_pose,
    head_pose,
    page_message,
)


class Robot:
    """The articulation, addressed by joint name, with every target clamped to PhysX's limits."""

    def __init__(self, world, articulation):
        self.world = world
        self.articulation = articulation
        self.names = list(articulation.dof_names)
        self.index = {name: i for i, name in enumerate(self.names)}
        lower, upper = (as_numpy(v)[0] for v in articulation.get_dof_limits())
        self.lower, self.upper = lower, upper

    def command(self, targets: dict[str, float]) -> None:
        vector = as_numpy(self.articulation.get_dof_position_targets())[0]
        for name, value in targets.items():
            vector[self.index[name]] = value
        self.articulation.set_dof_position_targets(np.clip(vector, self.lower, self.upper).astype(np.float32))

    def q(self, name: str) -> float:
        return float(as_numpy(self.articulation.get_dof_positions())[0][self.index[name]])


def neutral_hand(side: str) -> np.ndarray:
    """The hand position XLeVR must report for upstream's mapping to land on its own INITIAL_EE."""
    shoulder = VR_SHOULDER[side]
    reach, height = INITIAL_EE
    return np.array([shoulder[0], shoulder[1] + height / VR_SCALE[1], shoulder[2] + reach / VR_SCALE[2]])


def run_vr(robot: Robot, render: bool) -> int:
    server = XLeVRServer(https_port=ARGS.https_port)
    server.start()
    print(f"[xlerobot] XLeVR is up. In the Quest browser open {server.url}", flush=True)
    print(
        f"[xlerobot] accept the certificate; if the page stays disconnected, open "
        f"https://{server.ip}:{WEBSOCKET_PORT} once and accept it there too",
        flush=True,
    )
    control = XLeVRControl()
    dt = robot.world.get_physics_dt()
    while simulation_app.is_running():
        goals = server.goals()
        robot.command(control.step(goals["left"], goals["right"], dt))
        robot.world.step(render=render)
    return 0


def _transport_check(server: XLeVRServer, failures: list[str]) -> None:
    """The page is served, and a message in vr_app.js's own format comes back out as a goal."""
    import asyncio
    import ssl
    import urllib.request

    import websockets

    insecure = ssl.create_default_context()
    insecure.check_hostname = False
    insecure.verify_mode = ssl.CERT_NONE
    with urllib.request.urlopen(f"https://127.0.0.1:{ARGS.https_port}/", context=insecure, timeout=5) as page:
        body = page.read().decode()
    if "vr_app.js" not in body:
        failures.append("FAIL: transport -- the HTTPS server did not serve XLeVR's index.html")
        return
    print(f"PASS: transport page (https://127.0.0.1:{ARGS.https_port}/ serves XLeVR's index.html)")

    hand = {"x": 0.1, "y": 0.9, "z": -0.7}
    message = {
        "rightController": {
            "position": hand,
            "rotation": {"x": 0.0, "y": 0.0, "z": 0.0},
            "quaternion": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
            "gripActive": False,
            "trigger": 1,
            "thumbstick": {"x": 0.0, "y": 0.0},
            "buttons": {},
        }
    }

    async def send() -> None:
        async with websockets.connect(f"wss://127.0.0.1:{WEBSOCKET_PORT}", ssl=insecure) as socket:
            await socket.send(json.dumps(message))
            await asyncio.sleep(0.5)

    asyncio.run(send())
    goal = server.goals()["right"]
    got = None if goal is None else getattr(goal, "target_position", None)
    if got is None or not np.allclose(got, [hand["x"], hand["y"], hand["z"]]):
        failures.append(f"FAIL: transport -- sent the right hand at {hand}, XLeVR handed back {got}")
    else:
        print(
            f"PASS: transport websocket (wss://127.0.0.1:{WEBSOCKET_PORT} -> right goal at {np.round(got, 3).tolist()})"
        )


def _tilt(snapshot: dict) -> float:
    q = snapshot["q"]
    return q["Wrist_Pitch"] - q["Pitch"] + q["Elbow"]


def _snapshot(robot: Robot, probe: LinkProbe) -> dict:
    """Tips in base_link's frame and base motion in the placement's frame, so every expectation
    reads the same wherever the robot stands and however it is turned."""
    base, rotation = probe.link(BASE_LINK)
    placement = yaw_matrix(ARGS.robot_pose[2])
    return {
        "q": {name: robot.q(name) for name in robot.names},
        "right_tip": rotation.T @ (probe.tip("right", moving=False) - base),
        "left_tip": rotation.T @ (probe.tip("left", moving=False) - base),
        "right_gap": float(np.linalg.norm(probe.tip("right", True) - probe.tip("right", False))),
        "base": placement.T @ base,
        "yaw": math.atan2(rotation[1, 0], rotation[0, 0]) - ARGS.robot_pose[2],
    }


def _judge(label: str, before: dict, after: dict, check, allowed, robot: Robot, failures: list[str], kind: str):
    """One axis: did it move what it should, and nothing else? Judged in joint space, so the base
    phases (which move everything in the world) are held to the same rule as the arm phases."""
    ok, measured = check(before, after)
    moved = {
        name: after["q"][name] - before["q"][name]
        for name in robot.names
        if name not in allowed and abs(after["q"][name] - before["q"][name]) > 2e-3
    }
    print(f"[xlerobot] {label:26s} {measured}" + (f"; also moved {moved}" if moved else ""))
    if not ok:
        failures.append(f"FAIL: {kind} axis -- {label}: {measured}")
    elif moved:
        failures.append(f"FAIL: {kind} axis -- {label} also moved {sorted(moved)}")
    else:
        print(f"PASS: {label}")


def _verdict(failures: list[str], kind: str) -> int:
    print()
    for failure in failures:
        print(failure)
    print(f"[xlerobot] {len(failures)} check(s) failed" if failures else f"[xlerobot] all {kind} checks passed")
    return 1 if failures else 0


def run_vr_check(robot: Robot, probe: LinkProbe, render: bool) -> int:
    """Each input axis, alone, moves what upstream's mapping says it moves, and nothing else.
    Measured off PhysX after the drives settle, never off the commanded targets."""
    failures: list[str] = []
    server = XLeVRServer(https_port=ARGS.https_port)
    server.start()
    _transport_check(server, failures)
    server.stop()

    ControlGoal = server.ControlGoal
    control = XLeVRControl()
    dt = robot.world.get_physics_dt()

    def goal(side, offset=(0.0, 0.0, 0.0), flex=0.0, roll=0.0, trigger=0.0, stick=(0.0, 0.0)):
        # Neutral wrist reads back as zero pitch and zero roll through upstream's offsets.
        return ControlGoal(
            arm=side,
            target_position=neutral_hand(side) + np.asarray(offset),
            wrist_flex_deg=-FLEX_OFFSET_DEG + flex,
            wrist_roll_deg=ROLL_OFFSET_DEG + roll,
            metadata={"trigger": trigger, "thumbstick": {"x": stick[0], "y": stick[1]}},
        )

    def hold(left, right, ticks):
        for _ in range(ticks):
            robot.command(control.step(left, right, dt))
            robot.world.step(render=render)

    def snapshot():
        return _snapshot(robot, probe)

    hold(goal("left"), goal("right"), WARMUP_TICKS + ARGS.settle_ticks)
    print(
        f"[xlerobot] neutral hands: right {neutral_hand('right').round(4).tolist()}, "
        f"left {neutral_hand('left').round(4).tolist()} (WebXR frame)"
    )

    # (label, left goal, right goal, ticks, check(before, after) -> (ok, measured), joints allowed to move)
    step = 0.05
    flex_deg = roll_deg = 20.0
    phases = [
        (
            "right hand up 5 cm",
            goal("left"),
            goal("right", (0, step, 0)),
            ARGS.settle_ticks,
            lambda b, a: (
                a["right_tip"][2] - b["right_tip"][2] > 0.01,
                f"tip z {1000 * (a['right_tip'][2] - b['right_tip'][2]):+.1f} mm",
            ),
            RIGHT_ARM,
        ),
        # Back, not forward: upstream's INITIAL_EE is the zero pose, 3 mm inside full extension,
        # so a forward push from it has nowhere to go (measured: +3.0 mm for 5 cm of hand).
        (
            "right hand back 5 cm",
            goal("left"),
            goal("right", (0, 0, step)),
            ARGS.settle_ticks,
            lambda b, a: (
                a["right_tip"][0] - b["right_tip"][0] < -0.01,
                f"tip x {1000 * (a['right_tip'][0] - b['right_tip'][0]):+.1f} mm",
            ),
            RIGHT_ARM,
        ),
        (
            "right hand right 5 cm",
            goal("left"),
            goal("right", (step, 0, 0)),
            ARGS.settle_ticks,
            lambda b, a: (
                a["right_tip"][1] - b["right_tip"][1] < -0.01,
                f"tip y {1000 * (a['right_tip'][1] - b['right_tip'][1]):+.1f} mm",
            ),
            RIGHT_ARM,
        ),
        # Flex tilts the whole gripper, and upstream lifts the wrist by TIP_LENGTH_M * sin(pitch) to
        # hold the TIP's height, so Pitch and Elbow move too. Measured on the URDF, the gripper's
        # downward tilt is Wrist_Pitch - Pitch + Elbow: that is what must change by the flex.
        (
            "right wrist flex +20 deg",
            goal("left"),
            goal("right", flex=flex_deg),
            ARGS.settle_ticks,
            lambda b, a: (
                abs(_tilt(a) - _tilt(b) - flex_deg * FLEX_GAIN) < 0.02,
                f"gripper tilt {_tilt(a) - _tilt(b):+.4f} rad, "
                f"tip z {1000 * (a['right_tip'][2] - b['right_tip'][2]):+.1f} mm",
            ),
            ("Pitch", "Elbow", "Wrist_Pitch"),
        ),
        (
            "right wrist roll +20 deg",
            goal("left"),
            goal("right", roll=roll_deg),
            ARGS.settle_ticks,
            lambda b, a: (
                abs(a["q"]["Wrist_Roll"] - b["q"]["Wrist_Roll"] + roll_deg * ROLL_GAIN) < 0.02,
                f"Wrist_Roll {a['q']['Wrist_Roll'] - b['q']['Wrist_Roll']:+.4f} rad",
            ),
            ("Wrist_Roll",),
        ),
        (
            "right trigger squeezed",
            goal("left"),
            goal("right", trigger=1.0),
            ARGS.settle_ticks,
            lambda b, a: (
                a["right_gap"] < b["right_gap"] - 0.02,
                f"jaw gap {1000 * b['right_gap']:.1f} -> {1000 * a['right_gap']:.1f} mm",
            ),
            ("Jaw",),
        ),
        (
            "left hand up 5 cm",
            goal("left", (0, step, 0)),
            goal("right"),
            ARGS.settle_ticks,
            lambda b, a: (
                a["left_tip"][2] - b["left_tip"][2] > 0.01,
                f"tip z {1000 * (a['left_tip'][2] - b['left_tip'][2]):+.1f} mm",
            ),
            LEFT_ARM,
        ),
        (
            "left hand left 5 cm",
            goal("left", (-step, 0, 0)),
            goal("right"),
            ARGS.settle_ticks,
            lambda b, a: (
                a["left_tip"][1] - b["left_tip"][1] > 0.01,
                f"tip y {1000 * (a['left_tip'][1] - b['left_tip'][1]):+.1f} mm",
            ),
            LEFT_ARM,
        ),
        (
            "left stick forward 1 s",
            goal("left", stick=(0.0, -1.0)),
            goal("right"),
            int(round(1.0 / dt)),
            lambda b, a: (a["base"][0] - b["base"][0] > 0.05, f"base x {1000 * (a['base'][0] - b['base'][0]):+.1f} mm"),
            ("root_x_axis_joint", "root_y_axis_joint"),
        ),
        (
            "left stick right 1 s",
            goal("left", stick=(1.0, 0.0)),
            goal("right"),
            int(round(1.0 / dt)),
            lambda b, a: (a["yaw"] - b["yaw"] < -0.2, f"base yaw {a['yaw'] - b['yaw']:+.4f} rad"),
            ("root_z_rotation_joint",),
        ),
        (
            "right stick right",
            goal("left"),
            goal("right", stick=(1.0, 0.0)),
            ARGS.settle_ticks,
            lambda b, a: (
                a["q"]["head_pan_joint"] - b["q"]["head_pan_joint"] < -0.1,
                f"head_pan {a['q']['head_pan_joint'] - b['q']['head_pan_joint']:+.4f} rad",
            ),
            ("head_pan_joint",),
        ),
    ]
    for label, left, right, ticks, check, allowed in phases:
        hold(goal("left"), goal("right"), ARGS.settle_ticks)
        before = snapshot()
        hold(left, right, ticks)
        _judge(label, before, snapshot(), check, allowed, robot, failures, "vr")
    return _verdict(failures, "vr")


# Kit updates between attempts to join CloudXR while no headset is connected: a few seconds.
XR_CONNECT_RETRY_UPDATES = 120
# How often --xr prints its loop rate: each tick is one physics step and one stereo render.
XR_RATE_REPORT_S = 10.0
# How often --xr prints where the hands are in the recentred frame.
XR_HANDS_REPORT_S = 2.0


def run_xr(robot: Robot, eye: RobotEye) -> int:
    """Isaac Sim's XR in the headset, the view on the robot's head camera, upstream's law on the arms."""
    session = XrSession()
    eye.measure()
    print(
        f"[xlerobot] waiting for the Quest. In its browser open {CLIENT_URL}: Server IP {lan_ip()}, Port empty "
        f"(48322), open the page's 'accept cert' link once; set {CLIENT_SETTINGS}; Connect. Stand where you want "
        f"to be and look ahead: the first head pose centres you on the {ARGS.xr_view} view; squeezing both "
        f"grips together, or kill -USR1 {os.getpid()}, recentres.",
        flush=True,
    )
    # OpenXR has no system until a headset client joins CloudXR (xrGetSystem: -35, FORM_FACTOR_UNAVAILABLE),
    # and Isaac Sim's teleop docs connect only after it has. So keep Kit running and retry until it does.
    last_status = [None]

    def on_status(status: str) -> None:
        if status != last_status[0]:
            print(f"[xlerobot] XR status: {status}", flush=True)
            last_status[0] = status

    while True:
        if not simulation_app.is_running():
            return 0
        ok, message = session.connect(on_status)
        if ok:
            break
        for _ in range(XR_CONNECT_RETRY_UPDATES):
            simulation_app.update()
    print(f"[xlerobot] XR connect: {message}", flush=True)
    session.start_display(ARGS.xr_quality, ARGS.xr_resolution)
    print(
        f"[xlerobot] XR display requested at {ARGS.xr_quality}, resolution x{ARGS.xr_resolution} "
        "(the XR panel's Start, if the headset stays dark)",
        flush=True,
    )
    control = XLeVRControl()
    dt = robot.world.get_physics_dt()
    recentre: Recentre | None = None
    feed: XLeVRFeed | None = None
    gesture = RecentreGesture()
    hands_reported = 0.0
    controllers_seen: set[str] = set()
    buttons_held: dict[str, set[str]] = {"left": set(), "right": set()}
    view_offset = np.asarray(VIEW_OFFSETS_M[ARGS.xr_view])
    # `kill -USR1 <pid>` recentres too, for whoever runs the sim while someone else wears the headset.
    recentre_requested = threading.Event()
    signal.signal(signal.SIGUSR1, lambda *_: recentre_requested.set())
    loop_start, loop_ticks = time.monotonic(), 0
    while simulation_app.is_running():
        loop_ticks += 1
        if time.monotonic() - loop_start >= XR_RATE_REPORT_S:
            print(f"[xlerobot] XR loop {loop_ticks / (time.monotonic() - loop_start):.1f} Hz", flush=True)
            loop_start, loop_ticks = time.monotonic(), 0
        if not robot.world.is_playing():
            # The headset's stop/reset stops the timeline; keep Kit updating so it can resume.
            simulation_app.update()
            continue
        seen = {side for side, state in session.controllers.items() if state is not None}
        if seen != controllers_seen:
            print(f"[xlerobot] controllers tracked: {sorted(seen) or 'none'}", flush=True)
            controllers_seen = seen
        for side, state in session.controllers.items():
            # Every button as isaacteleop delivers it, logged on change: which ones reach the sim at all.
            held = set() if state is None else {name for name in BUTTON_NAMES if getattr(state, name)}
            held |= set() if state is None or state.trigger <= ASSUMED_PRESSED_VALUE else {"trigger"}
            held |= set() if state is None or state.squeeze <= ASSUMED_PRESSED_VALUE else {"squeeze"}
            if held != buttons_held[side]:
                print(f"[xlerobot] {side} buttons: {sorted(held) or 'none'}", flush=True)
                buttons_held[side] = held
        squeezed = gesture.update(session.controllers)
        remote = recentre_requested.is_set()
        recentre_requested.clear()
        if session.head is not None and (recentre is None or squeezed or remote):
            recentre = Recentre.from_head(*session.head)
            if feed is not None:
                feed.close()
            feed = XLeVRFeed()
            print(
                f"[xlerobot] centred: your eyes {recentre.head[1]:.2f} m above the floor are now the "
                f"{ARGS.xr_view} view, {eye.world()[2] + view_offset[2]:.2f} m up",
                flush=True,
            )
            if recentre.head[1] < FLOOR_SPACE_MIN_EYE_HEIGHT_M:
                print(
                    "[xlerobot] WARNING: that head height is no height above a floor. Set the client's Reference "
                    "Space to local-floor and reconnect, or the hands map far below the robot's shoulders",
                    flush=True,
                )
        message = page_message(session.controllers, recentre) if recentre is not None else {}
        if message and time.monotonic() - hands_reported >= XR_HANDS_REPORT_S:
            # Where the hands are in the recentred frame (x right, y up, z back), to check the mapping by eye.
            hands = {
                key[: -len("Controller")]: tuple(round(v, 2) for v in value["position"].values())
                for key, value in message.items()
            }
            print(f"[xlerobot] hands (m, x right, y up, z back): {hands}", flush=True)
            hands_reported = time.monotonic()
        goals = feed.push(message) if feed else {"left": None, "right": None}
        robot.command(control.step(goals["left"], goals["right"], dt))
        robot.world.step(render=True)
        if recentre is not None:
            session.place(*anchor_pose(*eye.base(), eye.offset + view_offset, recentre))
    return 0


# Where the --xr-check operator stands in the Quest's STAGE space: off the play area's centre, turned
# 40 deg and looking 15 deg down, so a recentre that ignored any of it would send the hands elsewhere.
CHECK_OPERATOR_HEAD = (0.7, 1.62, -0.4)
CHECK_OPERATOR_YAW_DEG = 40.0
CHECK_OPERATOR_PITCH_DEG = -15.0
# Hand moves off the neutral hand (local-floor x right, y up, z back), well past the arm's reach.
XR_CHECK_SWEEPS_M = [
    (0.0, 0.4, 0.0),
    (0.0, -0.4, 0.0),
    (0.0, 0.0, -0.4),
    (0.0, 0.0, 0.4),
    (0.4, 0.0, 0.0),
    (-0.4, 0.0, 0.0),
    (0.3, 0.3, -0.3),
    (-0.3, -0.3, 0.3),
]


def run_xr_check(robot: Robot, probe: LinkProbe, eye: RobotEye, render: bool) -> int:
    """The --xr path with no headset and no CloudXR: Quest controllers and head as isaacteleop's own
    snapshot types, through the recentre, XLeVR's own processing, upstream's law and PhysX; and the
    view through Isaac Sim's own XrAnchorManager. Every hand pose is --vr-check's, held by an operator
    standing off-centre and turned, so the recentre is what makes them land."""
    from isaacsim.replicator.teleop.xr_anchor_manager import AnchorRotationMode, XrAnchorManager
    from isaacteleop.schema import (
        ControllerInputState,
        ControllerPose,
        ControllerSnapshot,
        HeadPoseT,
        Point,
        Pose,
        Quaternion,
    )
    from scipy.spatial.transform import Rotation

    failures: list[str] = []
    turn = Rotation.from_rotvec([0.0, math.radians(CHECK_OPERATOR_YAW_DEG), 0.0])
    head_rotation = turn * Rotation.from_rotvec([math.radians(CHECK_OPERATOR_PITCH_DEG), 0.0, 0.0])
    head = HeadPoseT(Pose(Point(*CHECK_OPERATOR_HEAD), Quaternion(*head_rotation.as_quat())), True)
    recentre = Recentre.from_head(*head_pose(head))
    floor = np.array([CHECK_OPERATOR_HEAD[0], 0.0, CHECK_OPERATOR_HEAD[2]])

    def quest(side, offset=(0.0, 0.0, 0.0), wrist=(0.0, 0.0, 0.0), trigger=0.0, stick=(0.0, 0.0), squeeze=0.0):
        """The Quest controller, as isaacteleop reports it: --vr-check's local-floor hand, moved onto
        the operator's spot in STAGE space. ``stick`` is OpenXR's, forward +y."""
        position = turn.apply(neutral_hand(side) + np.asarray(offset)) + floor
        rotation = turn * Rotation.from_euler("XYZ", wrist, degrees=True)
        pose = Pose(Point(*(float(v) for v in position)), Quaternion(*(float(v) for v in rotation.as_quat())))
        inputs = ControllerInputState(
            False, False, False, float(stick[0]), float(stick[1]), float(squeeze), float(trigger)
        )
        held = ControllerPose(pose, True)
        return ControllerState.from_snapshot(ControllerSnapshot(held, held, inputs))

    def browser(side, offset=(0.0, 0.0, 0.0), wrist=(0.0, 0.0, 0.0), trigger=0.0, stick=(0.0, 0.0)):
        """The same hand as the Quest's browser sends it to XLeVR: local-floor, WebXR's stick sign."""
        quaternion = Rotation.from_euler("XYZ", wrist, degrees=True).as_quat()
        return {
            "position": dict(zip("xyz", (float(v) for v in neutral_hand(side) + np.asarray(offset)))),
            "quaternion": dict(zip("xyzw", (float(v) for v in quaternion))),
            "gripActive": False,
            "trigger": 1 if trigger > 0.5 else 0,
            "thumbstick": {"x": stick[0], "y": -stick[1]},
        }

    # 0. The recentre gesture: both grips together fire it once; one grip alone never does.
    gesture = RecentreGesture()
    squeezes = [("right",), ("left",), (), ("left", "right"), ("left", "right"), ("right",), ("left", "right")]
    fired = [
        gesture.update({s: quest(s, squeeze=1.0 if s in held else 0.0) for s in ("left", "right")}) for held in squeezes
    ]
    expected = [False, False, False, True, False, False, True]
    if fired != expected:
        failures.append(f"FAIL: xr recentre gesture -- grips {squeezes} fired {fired}, expected {expected}")
    else:
        print("PASS: recentre gesture fires once per squeeze of both grips, never for one")

    # 1. The same hands, through the XR path and through the browser path, give upstream the same goals.
    frames = [
        {"left": {}, "right": {}},
        {"left": {}, "right": {"offset": (0.0, 0.05, 0.0), "wrist": (20.0, -10.0, 30.0)}},
        {"left": {}, "right": {"offset": (0.02, 0.0, 0.05), "wrist": (-15.0, 5.0, -25.0), "trigger": 1.0}},
        {"left": {"stick": (0.6, 0.8), "wrist": (0.0, 30.0, 0.0)}, "right": {}},
    ]
    via_xr, via_browser = XLeVRFeed(), XLeVRFeed()
    position_gap = angle_gap = input_gap = 0.0
    for hands in frames:
        xr_goals = via_xr.push(page_message({s: quest(s, **kw) for s, kw in hands.items()}, recentre))
        browser_goals = via_browser.push({f"{s}Controller": browser(s, **kw) for s, kw in hands.items()})
        for side in hands:
            a, b = xr_goals[side], browser_goals[side]
            position_gap = max(position_gap, float(np.max(np.abs(a.target_position - b.target_position))))
            angle_gap = max(
                angle_gap, abs(a.wrist_roll_deg - b.wrist_roll_deg), abs(a.wrist_flex_deg - b.wrist_flex_deg)
            )
            sticks = (a.metadata["thumbstick"], b.metadata["thumbstick"])
            input_gap = max(
                input_gap,
                abs(a.metadata["trigger"] - b.metadata["trigger"]),
                abs(sticks[0]["x"] - sticks[1]["x"]),
                abs(sticks[0]["y"] - sticks[1]["y"]),
            )
    via_xr.close()
    via_browser.close()
    measured = f"position {position_gap:.1e} m, wrist {angle_gap:.1e} deg, trigger/sticks {input_gap:.1e}"
    # isaacteleop's Point, Quaternion and inputs are float32: ~1e-7 is their rounding, not a disagreement.
    if position_gap > 1e-6 or angle_gap > 1e-4 or input_gap > 1e-6:
        failures.append(f"FAIL: xr goals -- the XR path and the browser path disagree: {measured}")
    else:
        print(f"PASS: xr goals equal the browser's for {len(frames)} frames ({measured})")

    control = XLeVRControl()
    dt = robot.world.get_physics_dt()
    feed = XLeVRFeed()

    def hold(left, right, ticks):
        for _ in range(ticks):
            goals = feed.push(page_message({"left": quest("left", **left), "right": quest("right", **right)}, recentre))
            robot.command(control.step(goals["left"], goals["right"], dt))
            robot.world.step(render=render)

    hold({}, {}, WARMUP_TICKS + ARGS.settle_ticks)
    eye.measure()
    anchor = XrAnchorManager()
    anchor.setup()
    anchor.set_rotation_mode(AnchorRotationMode.FIXED)
    head_forward = head_rotation.apply([0.0, 0.0, -1.0])

    # 2. The view: Isaac Sim's own anchor matrix puts the operator's head on each view point (the head
    #    camera, and the chase view behind it), facing robot-forward.
    def check_anchor(label: str) -> None:
        base_position, base_yaw = eye.base()
        for view, offset in VIEW_OFFSETS_M.items():
            in_base = eye.offset + np.asarray(offset)
            position, orientation = anchor_pose(base_position, base_yaw, in_base, recentre)
            anchor.set_anchor_rot(orientation)
            anchor.set_anchor_pos(tuple(position))
            matrix = np.asarray(anchor.get_world_matrix(), dtype=np.float64)
            # get_world_matrix() models the render as anchor @ OXR_TO_ISS; the render turns a quarter more.
            render = matrix[:3, :3] @ OXR_TO_ISS.T @ yaw_matrix(KIT_XR_YAW_OFFSET_RAD) @ OXR_TO_ISS
            seen = render @ np.asarray(CHECK_OPERATOR_HEAD) + matrix[:3, 3]
            target = np.asarray(base_position) + yaw_matrix(base_yaw) @ in_base
            gap = float(np.linalg.norm(seen - target))
            look = render @ head_forward
            yaw_gap = math.degrees((math.atan2(look[1], look[0]) - base_yaw + math.pi) % (2.0 * math.pi) - math.pi)
            measured = f"eye {1000 * gap:.2f} mm off the view point, facing {yaw_gap:+.3f} deg off robot-forward"
            print(f"[xlerobot] view {view:6s} {label:22s} {measured}; view {target[2]:.3f} m up")
            if gap > 1e-3 or abs(yaw_gap) > 0.1:
                failures.append(f"FAIL: xr view -- {view} {label}: {measured}")
            else:
                print(f"PASS: view {view} {label}")

    check_anchor("at the start")

    # 3. The arms and base, driven by the operator's hands and sticks, through the XR path into PhysX.
    step = 0.05
    phases = [
        (
            "right hand up 5 cm",
            {},
            {"offset": (0.0, step, 0.0)},
            ARGS.settle_ticks,
            lambda b, a: (
                a["right_tip"][2] - b["right_tip"][2] > 0.01,
                f"tip z {1000 * (a['right_tip'][2] - b['right_tip'][2]):+.1f} mm",
            ),
            RIGHT_ARM,
        ),
        (
            "right hand back 5 cm",
            {},
            {"offset": (0.0, 0.0, step)},
            ARGS.settle_ticks,
            lambda b, a: (
                a["right_tip"][0] - b["right_tip"][0] < -0.01,
                f"tip x {1000 * (a['right_tip'][0] - b['right_tip'][0]):+.1f} mm",
            ),
            RIGHT_ARM,
        ),
        (
            "right hand right 5 cm",
            {},
            {"offset": (step, 0.0, 0.0)},
            ARGS.settle_ticks,
            lambda b, a: (
                a["right_tip"][1] - b["right_tip"][1] < -0.01,
                f"tip y {1000 * (a['right_tip'][1] - b['right_tip'][1]):+.1f} mm",
            ),
            RIGHT_ARM,
        ),
        (
            "right trigger squeezed",
            {},
            {"trigger": 1.0},
            ARGS.settle_ticks,
            lambda b, a: (
                a["right_gap"] < b["right_gap"] - 0.02,
                f"jaw gap {1000 * b['right_gap']:.1f} -> {1000 * a['right_gap']:.1f} mm",
            ),
            ("Jaw",),
        ),
        (
            "left stick forward 1 s",
            {"stick": (0.0, 1.0)},
            {},
            int(round(1.0 / dt)),
            lambda b, a: (a["base"][0] - b["base"][0] > 0.05, f"base x {1000 * (a['base'][0] - b['base'][0]):+.1f} mm"),
            ("root_x_axis_joint", "root_y_axis_joint"),
        ),
        (
            "left stick right 1 s",
            {"stick": (1.0, 0.0)},
            {},
            int(round(1.0 / dt)),
            lambda b, a: (a["yaw"] - b["yaw"] < -0.2, f"base yaw {a['yaw'] - b['yaw']:+.4f} rad"),
            ("root_z_rotation_joint",),
        ),
    ]
    for label, left, right, ticks, check, allowed in phases:
        hold({}, {}, ARGS.settle_ticks)
        before = _snapshot(robot, probe)
        hold(left, right, ticks)
        _judge(label, before, _snapshot(robot, probe), check, allowed, robot, failures, "xr")

    # 4. Big hand sweeps, as a person in a headset makes them: the arms go wherever upstream's law sends
    #    them, and the base (which carries the view) must not move.
    hold({}, {}, ARGS.settle_ticks)
    base_before, yaw_before = eye.base()
    worst = 0.0
    for offset in XR_CHECK_SWEEPS_M:
        for side in ("right", "left"):
            hold({"offset": offset} if side == "left" else {}, {"offset": offset} if side == "right" else {}, 30)
            base, yaw = eye.base()
            drift = float(np.linalg.norm(base[:2] - base_before[:2])) if np.all(np.isfinite(base)) else math.inf
            worst = max(worst, drift, abs(yaw - yaw_before) if math.isfinite(yaw) else math.inf)
            if not math.isfinite(drift) or drift > 0.01:
                print(f"[xlerobot] sweep {side} hand {offset}: base at {base}, yaw {yaw:.4f}")
    hold({}, {}, ARGS.settle_ticks)
    measured = f"worst base drift {1000 * worst:.1f} mm/mrad over {2 * len(XR_CHECK_SWEEPS_M)} sweeps"
    if worst > 0.01:
        failures.append(f"FAIL: xr sweeps -- big hand moves shook the base: {measured}")
    else:
        print(f"PASS: big hand sweeps leave the base still ({measured})")
    feed.close()

    check_anchor("after driving and a turn")
    anchor.cleanup()
    return _verdict(failures, "xr")


KEYBOARD_HELP = """keyboard (click the viewport first so it has focus):
  base   W/S forward/back   A/D turn left/right
  right  8/U up/down   9/I reach out/in   7/Y pan   0/O wrist pitch   -/P wrist roll   V jaw
  left   J/M up/down   K/, reach out/in   H/N pan   L/. wrist pitch   ;// wrist roll   B jaw
  head   R/T pan   F/G tilt          X reset everything"""


class _Keys:
    """Isaac Sim's own keyboard events, kept as the set of held keys plus the presses since last asked."""

    def __init__(self) -> None:
        import carb.input
        import omni.appwindow

        self._types = carb.input.KeyboardEventType
        self.held: set[str] = set()
        self._pressed: set[str] = set()
        interface = carb.input.acquire_input_interface()
        keyboard = omni.appwindow.get_default_app_window().get_keyboard()
        self._subscription = interface.subscribe_to_keyboard_events(keyboard, self._on_event)

    def _on_event(self, event, *_args) -> bool:
        name = event.input.name
        if event.type == self._types.KEY_PRESS:
            if name not in self.held:
                self._pressed.add(name)
            self.held.add(name)
        elif event.type == self._types.KEY_RELEASE:
            self.held.discard(name)
        return True

    def take_pressed(self) -> set[str]:
        pressed, self._pressed = self._pressed, set()
        return pressed


def run_keyboard(robot: Robot, render: bool) -> int:
    keys = _Keys()
    control = KeyboardControl()
    dt = robot.world.get_physics_dt()
    print(KEYBOARD_HELP, flush=True)
    while simulation_app.is_running():
        robot.command(control.step(set(keys.held), keys.take_pressed(), dt))
        robot.world.step(render=render)
    return 0


def run_keyboard_check(robot: Robot, probe: LinkProbe, render: bool) -> int:
    """Each key, held alone for a second, moves what upstream's binding says it moves, and nothing else.
    Keyboard targets integrate, so each phase is measured as held-then-settled against settled."""
    failures: list[str] = []
    control = KeyboardControl()
    dt = robot.world.get_physics_dt()
    second = int(round(1.0 / dt))

    def drive(held: set[str], ticks: int) -> None:
        pressed = set(held)
        for _ in range(ticks):
            robot.command(control.step(held, pressed, dt))
            pressed = set()
            robot.world.step(render=render)

    def delta(key, a, b, index=None):
        return (a[key][index] - b[key][index]) if index is not None else (a["q"][key] - b["q"][key])

    phases = [
        (
            "8: right arm up",
            {"KEY_8"},
            lambda b, a: (delta("right_tip", a, b, 2) > 0.02, f"tip z {1000 * delta('right_tip', a, b, 2):+.1f} mm"),
            RIGHT_ARM,
        ),
        (
            "I: right arm in",
            {"I"},
            lambda b, a: (delta("right_tip", a, b, 0) < -0.02, f"tip x {1000 * delta('right_tip', a, b, 0):+.1f} mm"),
            RIGHT_ARM,
        ),
        (
            "7: right arm pan",
            {"KEY_7"},
            lambda b, a: (delta("Rotation", a, b) > 0.15, f"Rotation {delta('Rotation', a, b):+.4f} rad"),
            ("Rotation",),
        ),
        (
            "0: right wrist pitch",
            {"KEY_0"},
            lambda b, a: (_tilt(a) - _tilt(b) > 0.3, f"gripper tilt {_tilt(a) - _tilt(b):+.4f} rad"),
            RIGHT_ARM,
        ),
        (
            "-: right wrist roll",
            {"MINUS"},
            lambda b, a: (delta("Wrist_Roll", a, b) > 0.45, f"Wrist_Roll {delta('Wrist_Roll', a, b):+.4f} rad"),
            ("Wrist_Roll",),
        ),
        (
            "V: right jaw toggle",
            {"V"},
            lambda b, a: (
                abs(a["right_gap"] - b["right_gap"]) > 0.02,
                f"jaw gap {1000 * b['right_gap']:.1f} -> {1000 * a['right_gap']:.1f} mm",
            ),
            ("Jaw",),
        ),
        (
            "J: left arm up",
            {"J"},
            lambda b, a: (delta("left_tip", a, b, 2) > 0.02, f"tip z {1000 * delta('left_tip', a, b, 2):+.1f} mm"),
            LEFT_ARM,
        ),
        (
            "W: base forward",
            {"W"},
            lambda b, a: (delta("base", a, b, 0) > 0.05, f"base x {1000 * delta('base', a, b, 0):+.1f} mm"),
            ("root_x_axis_joint", "root_y_axis_joint"),
        ),
        (
            "A: base turn left",
            {"A"},
            lambda b, a: (a["yaw"] - b["yaw"] > 0.2, f"base yaw {a['yaw'] - b['yaw']:+.4f} rad"),
            ("root_z_rotation_joint",),
        ),
        (
            "R: head pan",
            {"R"},
            lambda b, a: (delta("head_pan_joint", a, b) > 0.2, f"head_pan {delta('head_pan_joint', a, b):+.4f} rad"),
            ("head_pan_joint",),
        ),
    ]
    drive(set(), ARGS.settle_ticks)
    print(f"[xlerobot] start: Wrist_Roll {robot.q('Wrist_Roll'):+.4f} rad (upstream's keyboard demo starts at 1.57)")
    for label, held, check, allowed in phases:
        before = _snapshot(robot, probe)
        drive(held, second)
        drive(set(), ARGS.settle_ticks)
        _judge(label, before, _snapshot(robot, probe), check, allowed, robot, failures, "keyboard")
    drive({"X"}, 1)
    drive(set(), 2 * ARGS.settle_ticks)
    reset = {name: robot.q(name) for name in ("Rotation", "Wrist_Roll", "head_pan_joint")}
    if abs(reset["Rotation"]) > 0.02 or abs(reset["Wrist_Roll"] - 1.57) > 0.02 or abs(reset["head_pan_joint"]) > 0.02:
        failures.append(f"FAIL: keyboard axis -- X did not reset: {reset}")
    else:
        print(f"PASS: X resets ({ {k: round(v, 4) for k, v in reset.items()} })")
    return _verdict(failures, "keyboard")


def _frame_robot() -> None:
    """Point the viewport over the robot's shoulder, the way an operator watching the monitor wants it."""
    from isaacsim.core.rendering_manager import ViewportManager

    x, y, yaw = ARGS.robot_pose
    heading = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    base = np.array([x, y, 0.0])
    eye = base - 1.6 * heading + np.array([0.0, 0.0, 1.7])
    target = base + 0.6 * heading + np.array([0.0, 0.0, 0.8])
    ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=eye.tolist(), target=target.tolist())


def main() -> int:
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.experimental.prims import Articulation
    from isaacsim.core.simulation_manager import SimulationManager

    usd_path = build_xlerobot_usd()
    if not SimulationManager.switch_physics_engine("physx", verbose=True):
        raise RuntimeError("Could not switch Isaac Sim to PhysX")
    context = omni.usd.get_context()
    if not context.new_stage():
        raise RuntimeError("Isaac Sim could not create the stage")
    for _ in range(4):
        simulation_app.update()
    stage = context.get_stage()
    environment = environment_from_args(ARGS.scene_usd, ARGS.kitchen_scene, ARGS.home_scene)
    if ARGS.robot_pose is None:
        ARGS.robot_pose = environment.robot_pose or (0.0, 0.0, 0.0)
    build_stage(
        stage,
        usd_path,
        robot_pose=tuple(ARGS.robot_pose),
        environment_usd=environment.usd,
        floor_prims=environment.floors,
        rooms=ARGS.rooms,
    )
    print(f"[xlerobot] base_link skims {len(base_floor_filters(stage))} floor collider(s)", flush=True)
    if not ARGS.headless:
        _frame_robot()
    for _ in range(8):
        simulation_app.update()

    # Every tensor view, the probe's included, must exist before world.reset().
    world = World()
    articulation = Articulation(find_articulation_root(stage))
    probe = LinkProbe(stage) if ARGS.vr_check or ARGS.keyboard_check or ARGS.xr_check else None
    eye = RobotEye(stage) if ARGS.xr or ARGS.xr_check else None
    world.reset()
    world.step(render=not ARGS.no_render)
    robot = Robot(world, articulation)
    if ARGS.xr:
        return run_xr(robot, eye)
    if ARGS.xr_check:
        return run_xr_check(robot, probe, eye, render=not ARGS.no_render)
    if ARGS.vr_check:
        return run_vr_check(robot, probe, render=not ARGS.no_render)
    if ARGS.keyboard_check:
        return run_keyboard_check(robot, probe, render=not ARGS.no_render)
    if ARGS.keyboard:
        return run_keyboard(robot, render=not ARGS.no_render)
    return run_vr(robot, render=not ARGS.no_render)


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
