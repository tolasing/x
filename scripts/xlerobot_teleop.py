"""Drive the XLeRobot in Isaac Sim from a Quest (XLeVR) or the keyboard, with XLeRobot's own control laws.
``--vr-check`` and ``--keyboard-check`` prove every input axis headlessly."""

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
    mode.add_argument("--keyboard", action="store_true", help="drive the robot from the keyboard, in the window")
    mode.add_argument(
        "--keyboard-check", action="store_true", help="assert every keyboard axis headlessly; exits non-zero"
    )
    parser.add_argument("--headless", action="store_true", help="run without a window")
    parser.add_argument("--no-render", action="store_true", help="step physics without rendering")
    parser.add_argument(
        "--https-port", type=int, default=8443, help="XLeVR's web page (the websocket is fixed at 8442)"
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

simulation_app = SimulationApp(
    {"headless": ARGS.headless, "renderer": "RaytracedLighting", "width": 1280, "height": 720},
    experience="/isaac-sim/apps/isaacsim.exp.full.kit",
)

import math  # noqa: E402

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
from xlerobot.vr import WEBSOCKET_PORT, XLeVRServer  # noqa: E402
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
    probe = LinkProbe(stage) if ARGS.vr_check or ARGS.keyboard_check else None
    world.reset()
    world.step(render=not ARGS.no_render)
    robot = Robot(world, articulation)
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
