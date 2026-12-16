"""Drive Kosha from a Quest over CloudXR: each hand moves its arm, the sticks drive the base, the view rides along.

    isaacpy scripts/kosha_xr_teleop.py --check               # no headset: asserts the mapping on PhysX; exit 1 on FAIL
    isaacpy scripts/kosha_xr_teleop.py --feasibility         # no headset: a scripted operator with every sensor on
                                                             # records one episode; reports Hz and peak VRAM
    scripts/launch_kosha_xr.sh --world warehouse --record    # CloudXR over the USB cable, then this, headless

On a GPU over 8 GB, add `--camera-res 1280x800` (the real cameras' size) and `--xr-resolution 1.0` (the full stereo
render): the defaults are what fits the 8 GB RTX 5050 (SPEC §11.4). Run --feasibility with them first.

In the headset:
- look ahead and **squeeze both grips together** to recentre (`kill -USR1 <pid>` does it too);
- each hand moves the grasp point on its side; turning the hand turns the gripper; the trigger closes it;
- left stick forward/back drives, right stick left/right turns (kosha/drive.py TELEOP_*: 0.8 m/s, 1 rad/s);
- Y parks both arms at stow, or brings them back to ready and takes the hands again;
- with --record: A starts an episode, B saves it, X throws it away (datasets/kosha/, SPEC §11).
The view is the head camera's (`--view head`) or 1 m behind and above it (`--view chase`, the default, easier on
the stomach while driving). Either way it is placed off the base every tick, so it drives with the robot.
The XR glue is kosha/xr.py (XLeRobot's, on Isaac Sim 6.2's own XR); the arms' IK is kosha/ik.py.
"""

from __future__ import annotations

import argparse
import math
import os
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kosha.scene import WORLDS  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--check", action="store_true", help="assert the hand/stick/button mapping with no headset")
mode.add_argument("--feasibility", action="store_true", help="scripted operator, sensors on, one episode; Hz, VRAM")
parser.add_argument("--record", action="store_true", help="live: sensors on; A/B/X start/save/discard episodes")
parser.add_argument("--world", default="grid", choices=["grid", *WORLDS])
parser.add_argument("--view", default="chase", choices=["chase", "head"])
parser.add_argument("--window", action="store_true", help="open the Kit window (default: headless)")
parser.add_argument("--seconds", type=float, default=40.0, help="--feasibility: how long the scripted run lasts")
parser.add_argument(
    "--cameras", default="front,left,right,rear", help="with --record or --feasibility: the cameras to render, or none"
)
parser.add_argument("--no-lidar", action="store_true", help="with --record or --feasibility: no lidar")
parser.add_argument(
    "--camera-res",
    default="640x400",
    choices=["640x400", "1280x800"],
    help="with --record or --feasibility: the cameras' render size; 1280x800 is the real one's, for a GPU over 8 GB",
)
parser.add_argument(
    "--xr-resolution",
    type=float,
    default=0.5,  # XLeRobot measured x0.5 usable on the 8 GB RTX 5050
    help="live: the XR render's resolution multiplier (default 0.5, for 8 GB; 1.0 is the headset's full size)",
)
ARGS = parser.parse_args()

from kosha import app  # noqa: E402

LIVE_EXPERIENCE = "/isaac-sim/apps/isaacsim.exp.base.xr.vr.kit"  # starts omni.kit.xr; the full one only registers it
TELEOP_EXTENSION = "isaacsim.replicator.teleop"
LIVE = not (ARGS.check or ARGS.feasibility)
simulation_app = app.start(not ARGS.window, experience=LIVE_EXPERIENCE if LIVE else app.FULL_EXPERIENCE)
print("[kosha_xr] Kit is up", flush=True)
if LIVE:
    from isaacsim.core.utils.extensions import enable_extension

    enable_extension(TELEOP_EXTENSION)

import numpy as np  # noqa: E402
import pinocchio as pin  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from kosha.drive import (  # noqa: E402
    SIM_EFFECTIVE_TRACK_M,
    TELEOP_SPEED_M_S,
    TELEOP_TURN_RAD_S,
    DiffDrive,
    WheelOdometry,
    stick_to_unit,
)
from kosha.ik import ArmIK  # noqa: E402
from kosha.robot import FINGER_OPEN_M, POSES, SENSOR_FRAMES, SIDES, URDF_PATH  # noqa: E402
from kosha.xr import (  # noqa: E402
    KIT_XR_YAW_OFFSET_RAD,
    OXR_TO_ISS,
    ControllerState,
    HandFollow,
    Recentre,
    RecentreGesture,
    XrSession,
    anchor_pose,
    yaw_matrix,
)

PHYSICS_DT = 1.0 / 240.0  # the IMUs log at the physics rate: >= 200 Hz as the real ones (SPEC §11.1)
CONTROL_DT = 1.0 / 60.0  # one control tick per XR frame
SUBSTEPS = round(CONTROL_DT / PHYSICS_DT)
CAMERA_EVERY = 2  # control ticks: 30 Hz
LIDAR_EVERY = 6  # 10 Hz
RENDER_QUALITY = "performance"  # omni.kit.xr.core preset
EYE_FRAME = "cam_front_link"
VIEWS = {"head": (0.0, 0.0, 0.0), "chase": (-1.0, 0.0, 0.25)}  # off EYE_FRAME, in base_link's axes
POSITION_SCALE = 1.0  # grasp travel per hand travel
TRACK_ROTATION = True
# The grasp pose (arm base frame) the hands' pose at the recentre maps to: approach (+z of the grasp frame) straight
# ahead, fingers as at the zero pose. Measured with kosha/ik.py, PiPER-X reaches it within 0.1 mm and still does
# 8 cm out along every axis and with a 25 deg roll; (0.35, 0, 0.12) is already past joint4's -89 deg.
GRIP_AT_RECENTRE = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
GRIP_POS_AT_RECENTRE = np.array([0.40, 0.0, 0.20])
RECENTRE_RAMP_S = 1.5  # after a recentre, ease the gripper onto that pose over this long
PRESSED = 0.5  # trigger / grip counts as pressed past this
FINGER_CLOSED_M = 0.0
MAX_JUMP_M = 0.15  # a hand that jumps this far in one tick lost tracking: hold the arm
FLOOR_MIN_EYE_M = 0.5  # below this the client is in "local", not "local-floor", space
CONNECT_RETRY_UPDATES = 120
REPORT_S = 2.0
FEASIBILITY = {"min_hz": 30.0}
# --feasibility's peak VRAM must leave this much of the GPU free for CloudXR's stereo encoder, which it does not run.
# The stream is unmeasured (SPEC §11.4). On the 8 GB RTX 5050 (8151 MiB) this is the 7.0 GB budget measured against.
ASSUMED_CLOUDXR_HEADROOM_MIB = 1150.0
CHECK = {
    "head_stage": (0.4, 1.70, -0.3),  # the operator's head in STAGE space, off the play-area centre
    "head_yaw_deg": 35.0,  # and turned, so the recentre has something to undo
    "hand_from_head": (0.2, -0.45, -0.35),  # right hand off the head (x right, y up, z back); left mirrors x
    "move_m": 0.08,
    "turn_deg": 25.0,
    "settle_s": 1.5,
    "max_err_m": 0.012,
    "drive_s": 3.0,
    "turn_s": 2.0,
    "drive_tol": 0.05,  # of the commanded distance or turn
    "arm_shake_m": 0.015,  # grasp drift in the arm base frame while the base drives
}


def log(msg: str) -> None:
    print(f"[kosha_xr] {msg}", flush=True)


class Buttons:
    """Rising edges of A/B (right) and X/Y (left)."""

    NAMES = {
        "A": ("right", "primary"),
        "B": ("right", "secondary"),
        "X": ("left", "primary"),
        "Y": ("left", "secondary"),
    }

    def __init__(self) -> None:
        self._held = dict.fromkeys(self.NAMES, False)

    def update(self, controllers: dict[str, ControllerState | None]) -> set[str]:
        fired = set()
        for name, (side, field) in self.NAMES.items():
            state = controllers.get(side)
            held = state is not None and bool(getattr(state, field))
            if held and not self._held[name]:
                fired.add(name)
            self._held[name] = held
        return fired


class Teleop:
    """Kosha under the operator: IK per arm, fingers, the diff drive from the sticks, park/unpark, and the clock."""

    def __init__(self, world, sim, sensors=None, recorder=None) -> None:
        self.world, self.sim, self.sensors, self.recorder = world, sim, sensors, recorder
        self.arms = {s: ArmIK(s) for s in SIDES}
        self.eye_in_base = np.array(SENSOR_FRAMES[EYE_FRAME][:3])
        self.drive = DiffDrive()
        self.odometry = WheelOdometry(track_m=SIM_EFFECTIVE_TRACK_M)  # the sim's calibrated track (drive.py)
        self.ticks = 0
        self.physics_steps = 0
        self.cmd = (0.0, 0.0)
        world.add_physics_callback("kosha_clock", self._on_physics_step)
        self.reset()

    @property
    def t(self) -> float:
        return self.physics_steps * PHYSICS_DT

    def reset(self) -> None:
        """Arms at ready, fingers open, base stopped. Again after every Stop -> Play."""
        self.sim.on_play()
        self.parked = False
        self.q_cmd = {s: np.array(POSES["ready"]) for s in SIDES}
        self.fingers = dict.fromkeys(SIDES, FINGER_OPEN_M)
        self.drive.stop()
        self.cmd = (0.0, 0.0)
        self._apply()

    def _apply(self) -> None:
        for s in SIDES:
            self.sim.arm_targets(s, np.asarray(POSES["stow"]) if self.parked else self.q_cmd[s])
            self.sim.finger_targets(s, self.fingers[s])
        self.sim.apply_targets()

    def q_arm(self, s: str) -> np.ndarray:
        return self.sim.q()[self.sim.arm_idx[s]]

    def grasp(self, s: str) -> pin.SE3:
        """The grasp pose now, in the arm base frame (FK of PhysX's joints)."""
        return self.arms[s].fk(self.q_arm(s))

    def command(self, targets: dict, triggers: dict) -> dict[str, float]:
        errors = {}
        for s in SIDES:
            if targets.get(s) is not None and not self.parked:
                position, rotation = targets[s]
                solution = self.arms[s].solve(pin.SE3(rotation, position), self.q_cmd[s])
                self.q_cmd[s] = np.clip(solution.q, self.arms[s].lower, self.arms[s].upper)
                errors[s] = solution.error
            if triggers.get(s) is not None:
                self.fingers[s] = FINGER_CLOSED_M if triggers[s] > PRESSED else FINGER_OPEN_M
        self._apply()
        return errors

    def park(self, parked: bool) -> None:
        self.parked = parked
        if not parked:
            self.q_cmd = {s: np.array(POSES["ready"]) for s in SIDES}
        self._apply()

    def sticks(self, controllers: dict) -> None:
        left, right = controllers.get("left"), controllers.get("right")
        forward = left.thumbstick_y if left is not None else 0.0
        turn = right.thumbstick_x if right is not None else 0.0
        self.cmd = self.drive.from_sticks(forward, turn, CONTROL_DT)
        self.sim.drive_body(*self.cmd)

    def base(self) -> tuple[np.ndarray, float]:
        position, rotation = self.sim.base_pose()
        return position, math.atan2(rotation[1, 0], rotation[0, 0])

    # -- the clock and the recording -----------------------------------------------------------------------------
    def tick(self, render: bool) -> None:
        """One control tick: SUBSTEPS physics steps (one Kit update when rendering), then the episode's samples."""
        if render:
            self.world.step(render=True)
        else:
            for _ in range(SUBSTEPS):
                self.world.step(render=False)
        self.ticks += 1
        self.odometry.update(*self.sim.encoder_counts(), CONTROL_DT)
        if self.recorder is not None and self.recorder.active:
            self._record(render)

    def _on_physics_step(self, _dt: float) -> None:
        """Every physics step: the sim clock, and the IMUs at the physics rate while an episode records."""
        self.physics_steps += 1
        if self.recorder is not None and self.recorder.active and self.sensors is not None:
            for name, frame in (("livox", "lidar_link"), ("base", "imu_link")):
                if name in self.sensors.imus:
                    self.recorder.imu(name, self.t, self.sensors.imu(name), frame)
            if self.sensors.lidar is not None:
                self.sensors.lidar.collect(self.t)

    def _record(self, render: bool) -> None:
        t, sim = self.t, self.sim
        position, rotation = sim.base_pose()
        linear, angular = sim.base_velocity()
        self.recorder.control(
            t,
            joint_names=sim.dof_names,
            q=sim.q(),
            qd=sim.qd(),
            ticks=sim.encoder_counts(),
            odom=self.odometry.state,
            cmd=self.cmd,
            gt=(position, rotation, linear, angular),
        )
        if self.sensors is None:
            return
        if self.sensors.lidar is not None and self.ticks % LIDAR_EVERY == 0:
            points, times = self.sensors.lidar.take()
            if len(times):  # stamped at its first return, as livox_ros_driver2 stamps a frame
                self.recorder.lidar(float(times.min()), points, "lidar_link", times)
        if render and self.ticks % CAMERA_EVERY == 0:
            for name, camera in self.sensors.cameras.items():
                self.recorder.camera(name, t, camera.image(), camera.depth_m() if camera.depth is not None else None)

    def start_episode(self, meta: dict) -> Path:
        """Odometry starts at zero, as on the robot; bag_check.py compares it with ground truth from the start."""
        self.odometry.reset(*self.sim.encoder_counts())
        if self.sensors is not None and self.sensors.lidar is not None:
            self.sensors.lidar.take()  # drop returns from before the episode
        on = self.sensors
        sensors = {
            "lidar": on is not None and on.lidar is not None,
            "imus": sorted(on.imus) if on is not None else [],
            "cameras": list(on.cameras) if on is not None else [],
        }
        return self.recorder.start(self.t, {**meta, "sensors": sensors, "odometry": self.odometry.calibration()})


def followers_for(teleop: Teleop, controllers: dict, recentre: Recentre) -> dict[str, HandFollow]:
    out = {}
    for s, state in controllers.items():
        if state is None:
            continue
        p, r = recentre.to_local(state.position, state.orientation)
        g = teleop.arms[s].fk(teleop.q_cmd[s])
        out[s] = HandFollow(
            p,
            r,
            g.translation,
            g.rotation,
            POSITION_SCALE,
            TRACK_ROTATION,
            MAX_JUMP_M,
            reference_rotation=GRIP_AT_RECENTRE,
            reference_position=GRIP_POS_AT_RECENTRE,
            ramp_ticks=int(RECENTRE_RAMP_S / CONTROL_DT),
        )
    return out


def step_hands(teleop: Teleop, followers: dict, controllers: dict, recentre: Recentre | None) -> dict[str, float]:
    targets, triggers = {}, {}
    for s, state in controllers.items():
        if state is None:
            continue
        triggers[s] = state.trigger
        if recentre is None or teleop.parked:
            continue
        if s not in followers:  # a controller that came into view after the recentre starts from where it is
            followers.update(followers_for(teleop, {s: state}, recentre))
        targets[s] = followers[s].update(*recentre.to_local(state.position, state.orientation))
    return teleop.command(targets, triggers)


def handle_buttons(teleop: Teleop, fired: set[str], followers: dict, meta: dict) -> None:
    if "Y" in fired:
        teleop.park(not teleop.parked)
        followers.clear()  # unparked: the hands are taken again from where they are
        log("arms parked at stow" if teleop.parked else "arms back at ready; following the hands again")
    recorder = teleop.recorder
    if recorder is None:
        return
    if "A" in fired and not recorder.active:
        log(f"episode started: {teleop.start_episode(meta)}")
    elif "B" in fired and recorder.active:
        log(f"episode saved: {recorder.save(teleop.t)} ({recorder.counts})")
    elif "X" in fired and recorder.active:
        log(f"episode discarded: {recorder.discard()}")


# --------------------------------------------------------------------------------------------- live, in the headset
def run_live(teleop: Teleop) -> int:
    session = XrSession()
    view = np.asarray(VIEWS[ARGS.view])
    log(
        "waiting for the Quest (CloudXR client). Then look ahead and squeeze both grips to recentre; "
        f"kill -USR1 {os.getpid()} recentres from here."
    )
    last = [None]

    def on_status(status: str) -> None:
        if status != last[0]:
            log(f"XR status: {status}")
            last[0] = status

    message = ""
    while simulation_app.is_running():
        ok, message = session.connect(on_status)
        if ok:
            break
        for _ in range(CONNECT_RETRY_UPDATES):
            simulation_app.update()
    log(f"XR connect: {message}")
    session.start_display(RENDER_QUALITY, ARGS.xr_resolution)
    log(f"XR display requested: {RENDER_QUALITY}, resolution x{ARGS.xr_resolution}, view {ARGS.view}")

    gesture, buttons = RecentreGesture(PRESSED), Buttons()
    requested = threading.Event()
    signal.signal(signal.SIGUSR1, lambda *_: requested.set())
    recentre, followers, seen = None, {}, set()
    t_report, t_rate, ticks = 0.0, time.monotonic(), 0
    stopped = False
    meta = {"world": ARGS.world, "mode": "live", "view": ARGS.view}
    while simulation_app.is_running():
        ticks += 1
        if not teleop.world.is_playing():  # e.g. the client's Stop / Reset
            stopped = True
            simulation_app.update()
            continue
        if stopped:  # Play again: PhysX rebuilt the articulation from the USD, without our targets
            if not teleop.sim.articulation.is_physics_tensor_entity_valid():
                simulation_app.update()
                continue
            if teleop.recorder is not None and teleop.recorder.active:
                log(f"timeline stopped mid-episode; discarded {teleop.recorder.discard()}")
            teleop.reset()
            recentre, followers, stopped = None, {}, False
            log("timeline playing again: arms at ready; recentring on the next head pose")
        controllers = session.controllers
        now_seen = {s for s, c in controllers.items() if c is not None}
        if now_seen != seen:
            log(f"controllers tracked: {sorted(now_seen) or 'none'}")
            seen = now_seen
        squeezed, remote = gesture.update(controllers), requested.is_set()
        requested.clear()
        if session.head is not None and (recentre is None or squeezed or remote):
            recentre = Recentre.from_head(*session.head)
            followers = followers_for(teleop, controllers, recentre)
            why = "both grips" if squeezed else "USR1" if remote else "first head pose"
            log(f"recentred ({why}): eyes {recentre.head[1]:.2f} m above the floor; following {sorted(followers)}")
            if recentre.head[1] < FLOOR_MIN_EYE_M:
                log("WARNING: that is no height above a floor: set the client's Reference Space to local-floor")
        handle_buttons(teleop, buttons.update(controllers), followers, meta)
        errors = step_hands(teleop, followers, controllers, recentre)
        teleop.sticks(controllers)
        teleop.tick(render=True)
        if recentre is not None:
            session.place(*anchor_pose(*teleop.base(), teleop.eye_in_base + view, recentre))
        now = time.monotonic()
        if recentre is not None and now - t_report >= REPORT_S:
            t_report = now
            rate = ticks / max(now - t_rate, 1e-6)
            t_rate, ticks = now, 0
            v, w = teleop.cmd
            parts = [f"{rate:.1f} Hz", f"base v {v:+.2f} m/s w {w:+.2f} rad/s"]
            for s in SIDES:
                c = controllers.get(s)
                parts.append(
                    f"{s}: "
                    + (
                        "no controller"
                        if c is None
                        else f"trigger {c.trigger:.2f}, ik err {1000 * errors.get(s, float('nan')):.1f} mm"
                    )
                )
            if teleop.recorder is not None:
                parts.append("REC" if teleop.recorder.active else "not recording")
            log(" | ".join(parts))
    return 0


# --------------------------------------------------------------------------------------- --check, no headset needed
def run_check(teleop: Teleop) -> int:
    from kosha.recorder import Recorder

    C = CHECK
    failures = []

    def check(ok: bool, msg: str) -> None:
        print(("PASS: " if ok else "FAIL: ") + msg, flush=True)
        if not ok:
            failures.append(msg)

    head = np.array(C["head_stage"], float)
    turn = Rotation.from_rotvec([0.0, math.radians(C["head_yaw_deg"]), 0.0])  # the operator's facing, in STAGE
    hand_rot0 = Rotation.from_euler("xyz", [-30.0, 10.0, 5.0], degrees=True)  # some wrist pose, in the facing frame
    local = {"right": np.array(C["hand_from_head"]), "left": np.array(C["hand_from_head"]) * [-1, 1, 1]}
    hands = {s: (head + turn.apply(v), turn * hand_rot0) for s, v in local.items()}
    pad = {s: {"thumbstick_x": 0.0, "thumbstick_y": 0.0, "primary": False, "secondary": False} for s in SIDES}

    def quest(trigger=0.0, squeeze=0.0) -> dict[str, ControllerState]:
        return {
            s: ControllerState(tuple(p), tuple(r.as_quat()), trigger, squeeze, **pad[s]) for s, (p, r) in hands.items()
        }

    def run(seconds: float, followers, recentre, controllers=None, buttons=None) -> None:
        for _ in range(round(seconds / CONTROL_DT)):
            c = controllers or quest()
            if buttons is not None:
                handle_buttons(teleop, buttons.update(c), followers, {"mode": "check"})
            step_hands(teleop, followers, c, recentre)
            teleop.sticks(c)
            teleop.tick(render=False)

    # 1. The gesture: both grips together fire once; one grip alone never does.
    g = RecentreGesture(PRESSED)
    one = {"left": quest(squeeze=1.0)["left"], "right": quest()["right"]}
    fired = [g.update(one), g.update(quest(squeeze=1.0)), g.update(quest(squeeze=1.0)), g.update(quest())]
    check(fired == [False, True, False, False], f"recentre gesture: one grip, both, both held, released -> {fired}")

    recentre = Recentre.from_head(head, turn.as_quat())

    def view_check(label: str) -> None:
        """The head at the recentre lands on the view point, facing robot-forward (the render's model:
        anchor + Rz(anchor_yaw + KIT_XR_YAW_OFFSET_RAD) @ OXR_TO_ISS @ p)."""
        base_pos, base_yaw = teleop.base()
        for name, offset in VIEWS.items():
            eye_target = base_pos + yaw_matrix(base_yaw) @ (teleop.eye_in_base + np.asarray(offset))
            pos, q = anchor_pose(base_pos, base_yaw, teleop.eye_in_base + np.asarray(offset), recentre)
            render = yaw_matrix(2.0 * math.atan2(q[2], q[3]) + KIT_XR_YAW_OFFSET_RAD) @ OXR_TO_ISS
            eye = pos + render @ head
            facing = render @ turn.apply([0.0, 0.0, -1.0])
            off_mm = 1000 * float(np.linalg.norm(eye - eye_target))
            off_deg = abs(
                math.degrees(
                    math.atan2(
                        math.sin(math.atan2(facing[1], facing[0]) - base_yaw),
                        math.cos(math.atan2(facing[1], facing[0]) - base_yaw),
                    )
                )
            )
            check(
                off_mm < 1.0 and off_deg < 0.1,
                f"view {name} ({label}, base yaw {math.degrees(base_yaw):.1f} "
                f"deg): head {off_mm:.2f} mm off its point, facing {off_deg:.3f} deg off robot-forward",
            )

    # 2. The view, with the robot where it starts.
    view_check("at the start")

    # 3. The arms, through PhysX: the recentre ramps the gripper onto its pose, then each hand alone moves and turns.
    followers = followers_for(teleop, quest(), recentre)
    run(RECENTRE_RAMP_S + C["settle_s"], followers, recentre)
    for s in SIDES:
        cmd, now = teleop.arms[s].fk(teleop.q_cmd[s]), teleop.grasp(s)
        off = math.degrees(float(np.linalg.norm(pin.log3(cmd.rotation @ GRIP_AT_RECENTRE.T))))
        miss = 1000 * float(np.linalg.norm(cmd.translation - GRIP_POS_AT_RECENTRE))
        sag = 1000 * float(np.linalg.norm(now.translation - cmd.translation))
        check(
            off < 1.0 and miss < 3.0,
            f"{s} gripper after the recentre: commanded {off:.2f} deg and {miss:.1f} mm "
            f"off GRIP_*_AT_RECENTRE (PhysX {sag:.1f} mm from the command)",
        )
    move, tol = C["move_m"], C["max_err_m"]
    cases = [
        ("right", [move, 0, 0], [0, -move, 0]),
        ("up", [0, move, 0], [0, 0, move]),
        ("forward", [0, 0, -move], [move, 0, 0]),
    ]  # (hand x right / y up / z back) -> robot x fwd y left z up
    for side in SIDES:
        other = [s for s in SIDES if s != side][0]
        for label, d_local, expect in cases:
            before = {s: teleop.grasp(s).translation.copy() for s in SIDES}
            p, r = hands[side]
            hands[side] = (p + turn.apply(d_local), r)
            run(C["settle_s"], followers, recentre)
            moved = {s: teleop.grasp(s).translation - before[s] for s in SIDES}
            err = float(np.linalg.norm(moved[side] - np.asarray(expect, float)))
            still = float(np.linalg.norm(moved[other]))
            check(
                err <= tol and still <= tol,
                f"{side} hand {label} {move} m -> {side} grasp moved "
                f"{np.round(moved[side], 4).tolist()} (want {expect}, err {1000 * err:.1f} mm); {other} grasp "
                f"{1000 * still:.1f} mm",
            )
            hands[side] = (p, r)
            run(C["settle_s"], followers, recentre)
        before = teleop.grasp(side).rotation.copy()
        p, r = hands[side]
        roll = Rotation.from_rotvec([0.0, 0.0, -math.radians(C["turn_deg"])])  # about the facing frame's forward
        hands[side] = (p, turn * roll * hand_rot0)
        run(C["settle_s"], followers, recentre)
        delta = teleop.grasp(side).rotation @ before.T
        want = Rotation.from_rotvec([math.radians(C["turn_deg"]), 0.0, 0.0]).as_matrix()
        err_deg = math.degrees(float(np.linalg.norm(pin.log3(delta @ want.T))))
        check(
            err_deg <= 3.0,
            f"{side} hand roll {C['turn_deg']} deg -> grasp turned {err_deg:.2f} deg off a roll about robot +x",
        )
        hands[side] = (p, r)
        run(C["settle_s"], followers, recentre)

    # 4. The trigger closes both fingers of each gripper (the importer drops the mimic; both are driven).
    run(C["settle_s"], followers, recentre, quest(trigger=1.0))
    q = teleop.sim.q()
    fingers = {s: [float(q[i]) for i in teleop.sim.finger_idx[s]] for s in SIDES}
    check(
        all(abs(v - FINGER_CLOSED_M) < 0.004 for f in fingers.values() for v in f),
        f"trigger -> fingers {fingers} m (want {FINGER_CLOSED_M}, both fingers)",
    )
    run(C["settle_s"], followers, recentre)

    # 5. The sticks drive the base by what the drive commands; the arms hold still in their own frames meanwhile.
    def drive_case(label: str, stick: tuple[str, str], value: float, seconds: float) -> None:
        side, axis = stick
        p0, yaw0 = teleop.base()
        grasp0 = {s: teleop.grasp(s).translation.copy() for s in SIDES}
        commanded_s = commanded_yaw = 0.0
        shake = 0.0
        for k in range(round((seconds + 2.0) / CONTROL_DT)):
            pad[side][axis] = value if k * CONTROL_DT < seconds else 0.0
            c = quest()
            step_hands(teleop, followers, c, recentre)
            teleop.sticks(c)
            teleop.tick(render=False)
            commanded_s += teleop.cmd[0] * CONTROL_DT
            commanded_yaw += teleop.cmd[1] * CONTROL_DT
            shake = max(shake, *(float(np.linalg.norm(teleop.grasp(s).translation - grasp0[s])) for s in SIDES))
        pad[side][axis] = 0.0
        p1, yaw1 = teleop.base()
        travel = float((p1 - p0)[:2] @ np.array([math.cos(yaw0), math.sin(yaw0)]))
        turned = math.atan2(math.sin(yaw1 - yaw0), math.cos(yaw1 - yaw0))
        if axis == "thumbstick_y":
            ok = abs(travel - commanded_s) <= C["drive_tol"] * abs(commanded_s) and abs(math.degrees(turned)) < 2.0
            what = f"base went {travel:.3f} m (commanded {commanded_s:.3f}), turned {math.degrees(turned):.2f} deg"
        else:
            ok = (
                abs(turned - commanded_yaw) <= C["drive_tol"] * abs(commanded_yaw)
                and float(np.linalg.norm((p1 - p0)[:2])) < 0.05
            )
            what = (
                f"base turned {math.degrees(turned):.1f} deg (commanded {math.degrees(commanded_yaw):.1f}), "
                f"moved {100 * float(np.linalg.norm((p1 - p0)[:2])):.1f} cm"
            )
        check(ok, f"{label}: {what}")
        check(shake <= C["arm_shake_m"], f"{label}: grasp points held within {1000 * shake:.1f} mm in the arm frames")

    drive_case("left stick forward", ("left", "thumbstick_y"), 1.0, C["drive_s"])
    want_v = stick_to_unit(1.0) * TELEOP_SPEED_M_S
    print(f"       (stick full forward asks {want_v} m/s; right stick full right asks -{TELEOP_TURN_RAD_S} rad/s)")
    drive_case("right stick right", ("right", "thumbstick_x"), 1.0, C["turn_s"])
    view_check("after driving and turning")

    # 6. Y parks the arms at stow and brings them back; the hands then take over again.
    buttons = Buttons()

    def press(side: str, field: str) -> None:
        pad[side][field] = True
        run(CONTROL_DT, followers, recentre, buttons=buttons)
        pad[side][field] = False
        run(CONTROL_DT, followers, recentre, buttons=buttons)

    press("left", "secondary")
    run(2.0, followers, recentre, buttons=buttons)
    stow_err = max(float(np.max(np.abs(teleop.q_arm(s) - np.asarray(POSES["stow"])))) for s in SIDES)
    check(
        teleop.parked and math.degrees(stow_err) < 3.0, f"Y parks both arms: {math.degrees(stow_err):.2f} deg off stow"
    )
    press("left", "secondary")
    run(RECENTRE_RAMP_S + C["settle_s"], followers, recentre, buttons=buttons)
    miss = max(
        1000 * float(np.linalg.norm(teleop.arms[s].fk(teleop.q_cmd[s]).translation - GRIP_POS_AT_RECENTRE))
        for s in SIDES
    )
    check(
        not teleop.parked and miss < 3.0,
        f"Y again: arms back under the hands, commanded {miss:.1f} mm off GRIP_POS_AT_RECENTRE",
    )

    # 7. A starts an episode, B saves it, X throws one away (no cameras or lidar here: the joints, odometry, tf).
    with tempfile.TemporaryDirectory() as tmp:
        teleop.recorder = Recorder({}, {}, URDF_PATH.read_text(), Path(tmp))
        press("right", "primary")
        run(1.0, followers, recentre, buttons=buttons)
        press("right", "secondary")
        saved = sorted(Path(tmp).glob("episode_*"))
        counts = teleop.recorder.counts
        check(
            len(saved) == 1
            and (saved[0] / "calibration.yaml").is_file()
            and counts["/joint_states"] >= 55
            and counts["/odom"] == counts["/gt/odom"] == counts["/joint_states"],
            f"A then B saves one episode: {[p.name for p in saved]}, /joint_states {counts['/joint_states']}, "
            f"/odom {counts['/odom']}, /gt/odom {counts['/gt/odom']}",
        )
        time.sleep(1.1)  # episode folders are named by the second
        press("right", "primary")
        run(0.5, followers, recentre, buttons=buttons)
        press("left", "primary")
        check(
            len(sorted(Path(tmp).glob("episode_*"))) == 1 and not teleop.recorder.active,
            "A then X discards the episode",
        )
        teleop.recorder = None

    print(f"[kosha_xr] check: {'FAIL' if failures else 'PASS'} ({len(failures)} failed)")
    return 1 if failures else 0


# ------------------------------------------------------------------- --feasibility: a scripted operator, sensors on
def run_feasibility(teleop: Teleop) -> int:
    """Two hands circling and a stick script driving a square of turns, with every sensor recording, rendered at
    the XR tick. Pass: the control loop holds FEASIBILITY['min_hz'] wall-clock, and VRAM peaks at least
    ASSUMED_CLOUDXR_HEADROOM_MIB under the GPU's total (room for CloudXR's encoder, which does not run here)."""
    import torch

    head = np.array(CHECK["head_stage"], float)
    recentre = Recentre.from_head(head, (0.0, 0.0, 0.0, 1.0))
    base_hands = {
        s: head + np.array(CHECK["hand_from_head"]) * ([1, 1, 1] if s == "right" else [-1, 1, 1]) for s in SIDES
    }

    def hands_at(t: float) -> dict[str, ControllerState]:
        out = {}
        for i, s in enumerate(SIDES):
            phase = 2 * math.pi * t / 4.0 + i * math.pi
            p = base_hands[s] + 0.06 * np.array([math.cos(phase), math.sin(phase), 0.0])
            leg = int(t // 5.0) % 2  # 5 s straight, 5 s turning
            stick = {"thumbstick_y": 0.7 if leg == 0 else 0.0, "thumbstick_x": 0.8 if leg == 1 else 0.0}
            pads = {"left": {"thumbstick_y": stick["thumbstick_y"]}, "right": {"thumbstick_x": stick["thumbstick_x"]}}
            out[s] = ControllerState(tuple(p), (0.0, 0.0, 0.0, 1.0), 1.0 if (t % 6.0) > 4.0 else 0.0, 0.0, **pads[s])
        return out

    followers = followers_for(teleop, hands_at(0.0), recentre)
    used = []
    total = torch.cuda.mem_get_info()[1]
    path = teleop.start_episode({"world": ARGS.world, "mode": "feasibility"})
    log(f"recording {path}")
    ticks = round(ARGS.seconds / CONTROL_DT)
    warmup = round(3.0 / CONTROL_DT)
    t_start = None
    for k in range(ticks):
        if k == warmup:
            t_start = time.monotonic()
        c = hands_at(k * CONTROL_DT)
        step_hands(teleop, followers, c, recentre)
        teleop.sticks(c)
        teleop.tick(render=True)
        if k % 30 == 0:
            used.append((total - torch.cuda.mem_get_info()[0]) / 2**20)
    hz = (ticks - warmup) / (time.monotonic() - t_start)
    saved = teleop.recorder.save(teleop.t)
    peak = max(used)
    max_vram = total / 2**20 - ASSUMED_CLOUDXR_HEADROOM_MIB
    ok = hz >= FEASIBILITY["min_hz"] and peak <= max_vram
    print(
        f"{'PASS' if ok else 'FAIL'}: {hz:.1f} Hz control (want >= {FEASIBILITY['min_hz']:g}), peak VRAM "
        f"{peak:.0f} MiB of {total / 2**20:.0f} (want <= {max_vram:.0f}), world {ARGS.world}, "
        f"cameras {list(teleop.sensors.cameras)} at {ARGS.camera_res}, lidar {'on' if teleop.sensors.lidar else 'off'}"
    )
    print(f"[kosha_xr] episode {saved}: {teleop.recorder.counts}, dropped {teleop.recorder.dropped}")
    print(f"[kosha_xr] feasibility: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main() -> int:
    from kosha.recorder import Recorder
    from kosha.sensors import CAMERAS, Sensors, camera_specs

    sensors = {}
    want_sensors = ARGS.feasibility or (LIVE and ARGS.record)
    specs = camera_specs(tuple(int(v) for v in ARGS.camera_res.split("x")))

    def make_sensors(_stage) -> None:
        if want_sensors:
            names = [] if ARGS.cameras == "none" else ARGS.cameras.split(",")
            unknown = sorted(set(names) - set(CAMERAS))
            if unknown:
                raise SystemExit(f"--cameras: no camera {unknown}; there are {list(CAMERAS)}")
            sensors["all"] = Sensors(lidar=not ARGS.no_lidar, cameras=names, specs=specs)

    world, _stage, sim = app.build(
        simulation_app,
        physics_dt=PHYSICS_DT,
        rendering_dt=CONTROL_DT,
        world=ARGS.world,
        render=not ARGS.check,
        before_reset=make_sensors,
    )
    recorder = None
    if want_sensors:
        static = {}
        for frame, (x, y, z, roll, pitch, yaw) in SENSOR_FRAMES.items():
            static[frame] = ("base_link", (x, y, z), Rotation.from_euler("xyz", [roll, pitch, yaw]).as_quat())
        recorder = Recorder(specs, static, URDF_PATH.read_text())
    teleop = Teleop(world, sim, sensors.get("all"), recorder)
    sim.place(0.0, 0.0, pose="ready")
    teleop.reset()
    for _ in range(round(1.0 / CONTROL_DT)):  # settle at ready
        teleop.tick(render=not ARGS.check)
    log(
        f"{len(sim.dof_names)} DOFs, world {ARGS.world}, physics {1 / PHYSICS_DT:.0f} Hz, "
        f"control {1 / CONTROL_DT:.0f} Hz"
    )
    if ARGS.check:
        return run_check(teleop)
    if ARGS.feasibility:
        return run_feasibility(teleop)
    return run_live(teleop)


if __name__ == "__main__":
    app.run(main)
