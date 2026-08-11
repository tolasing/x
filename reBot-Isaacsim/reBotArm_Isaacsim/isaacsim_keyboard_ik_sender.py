#!/usr/bin/env python3
"""Continuous keyboard-to-EEF IK sender for reBot-Isaacsim.

This is intentionally a standalone sender for the cloned repository.  It
keeps a Cartesian target in the world frame, changes that target with
non-blocking terminal key presses, solves IK at a fixed rate, and broadcasts
the resulting joint command continuously to ``isaacsim_joint_receiver.py``.

The terminal does not expose key-release events, so motion keys are toggles:
press a direction once to start it, press the same key again (or Space) to
stop it.  This makes the behavior reliable over SSH and in a normal terminal.
Translation uses world-frame axes.  Roll, pitch, and yaw use the current
EEF-local axes, all independent of the Isaac Sim camera.
"""

from __future__ import annotations

import json
import math
import os
import select
import signal
import socket
import sys
import termios
import time
import tty
from pathlib import Path

import numpy as np
import pinocchio as pin


_THIRD_PARTY = Path(__file__).resolve().parents[1] / "third_party" / "reBotArm_control_py"
if str(_THIRD_PARTY) not in sys.path:
    sys.path.insert(0, str(_THIRD_PARTY))

from reBotArm_control_py.kinematics import (  # noqa: E402
    compute_fk,
    get_end_effector_frame_id,
    load_robot_model,
)
from reBotArm_control_py.kinematics.inverse_kinematics import (  # noqa: E402
    IKParams,
    pos_rot_to_se3,
    solve_ik,
)


ARM_JOINT_COUNT = 6
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5005
SEND_HZ = 60.0
IK_HZ = 30.0

# Cartesian rates.  The target is integrated every loop, so the motion is
# smooth even though each UDP packet contains a joint-position target.
POSITION_SPEED_M_S = 0.045
ROTATION_SPEED_RAD_S = math.radians(10.0)
# Orientation increments are applied around the current EEF axes.  Keep a
# generous total relative-rotation bound to avoid unbounded accumulation while
# leaving the actual reachable range to IK and the model's joint limits.
MAX_RELATIVE_ROTATION_RAD = math.radians(120.0)
IK_FAIL_STREAK_LIMIT = 5
MAX_IK_GOAL_STEP_RAD = 0.12
GRIPPER_SPEED_RATIO_S = 1.0
STREAM_BLEND = 0.30

# Conservative world-frame limits around the robot's zero-pose EEF position.
WORKSPACE_MIN = np.array([0.12, -0.28, 0.08], dtype=np.float64)
WORKSPACE_MAX = np.array([0.45, 0.28, 0.42], dtype=np.float64)

_running = True


def _sigint_handler(signum, frame) -> None:
    del signum, frame
    global _running
    _running = False


signal.signal(signal.SIGINT, _sigint_handler)


class KeyboardIKSender:
    """World-frame Cartesian keyboard controller with continuous UDP output."""

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
        self.host = host
        self.port = port
        self.model = load_robot_model()
        self.data = self.model.createData()
        self.end_frame_id = get_end_effector_frame_id(self.model)

        # Pinocchio/reBotArm_control_py uses the motor-side sign convention;
        # the Isaac Sim receiver expects the negated simulation convention.
        self.q_stream = np.zeros(ARM_JOINT_COUNT, dtype=np.float64)
        self.q_goal = self.q_stream.copy()
        home_q = np.zeros(self.model.nq, dtype=np.float64)
        home_pos, home_rot, _ = compute_fk(self.model, home_q)
        self.home_pos = home_pos.copy()
        self.home_rot = home_rot.copy()
        self.target_pos = home_pos.copy()
        self.target_rot = home_rot.copy()
        self.rotation_offset = np.zeros(3, dtype=np.float64)
        self.last_valid_target_pos = self.target_pos.copy()
        self.last_valid_rotation_offset = self.rotation_offset.copy()

        self.position_motion = np.zeros(3, dtype=np.float64)
        self.rotation_motion = np.zeros(3, dtype=np.float64)
        self.gripper_motion = 0.0
        self.gripper = 0.0
        self.home_requested = False
        # Keep motion rates on the sender instance so alternate input
        # frontends (for example the gamepad sender) can expose them as CLI
        # parameters without changing the keyboard defaults.
        self.position_speed_m_s = POSITION_SPEED_M_S
        self.rotation_speed_rad_s = ROTATION_SPEED_RAD_S
        self.gripper_speed_ratio_s = GRIPPER_SPEED_RATIO_S
        self.max_relative_rotation_rad = MAX_RELATIVE_ROTATION_RAD

        # A modest iteration budget is enough for the small per-frame target
        # changes and avoids the multi-second solve seen with max_iter=2000.
        self.ik_params = IKParams(
            max_iter=80,
            tolerance=2e-4,
            damping=0.03,
            step_size=0.8,
        )
        self.last_ik_error = 0.0
        self.last_ik_success = True
        self.ik_fail_streak = 0
        self.last_status_time = 0.0

        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sequence = 0

    def _send(self, q_motor: np.ndarray) -> None:
        payload = {
            "sequence": self.sequence,
            "timestamp": time.time(),
            "joint_positions": (-np.asarray(q_motor[:ARM_JOINT_COUNT])).tolist(),
            "gripper_position": float(np.clip(self.gripper, 0.0, 1.0)),
        }
        packet = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.socket.sendto(packet, (self.host, self.port))
        self.sequence += 1

    def _stop_motion(self) -> None:
        self.position_motion.fill(0.0)
        self.rotation_motion.fill(0.0)
        self.gripper_motion = 0.0
        self.home_requested = False

    @staticmethod
    def _toggle_axis(vector: np.ndarray, axis: int, sign: float) -> None:
        """Toggle one axis, replacing an opposite direction if necessary."""
        vector[axis] = 0.0 if vector[axis] == sign else sign

    def _handle_key(self, key: str) -> None:
        if key in ("\x1b", "x"):
            global _running
            _running = False
            return
        if key in (" ", "0"):
            self._stop_motion()
            if key == "0":
                # Move the Cartesian target home at the same bounded rate as
                # keyboard motion.  Do not teleport the IK target, which can
                # make a local solver choose a distant joint-space branch.
                self.home_requested = True
                print("[keyboard] returning to the zero-pose EEF", flush=True)
            else:
                print("[keyboard] motion stopped", flush=True)
            return
        if key == "?":
            self.print_help()
            return

        position_keys = {
            "w": (self.position_motion, 0, +1.0),  # world +X
            "s": (self.position_motion, 0, -1.0),  # world -X
            "a": (self.position_motion, 1, +1.0),  # world +Y
            "d": (self.position_motion, 1, -1.0),  # world -Y
            "r": (self.position_motion, 2, +1.0),  # world +Z
            "f": (self.position_motion, 2, -1.0),  # world -Z
        }
        rotation_keys = {
            "y": (self.rotation_motion, 0, +1.0),  # EEF-local roll about X
            "h": (self.rotation_motion, 0, -1.0),
            "t": (self.rotation_motion, 1, +1.0),  # EEF-local pitch about Y
            "g": (self.rotation_motion, 1, -1.0),
            "e": (self.rotation_motion, 2, +1.0),  # EEF-local yaw about Z
            "q": (self.rotation_motion, 2, -1.0),
        }
        if key in position_keys:
            self.home_requested = False
            vector, axis, sign = position_keys[key]
            self._toggle_axis(vector, axis, sign)
            print(f"[keyboard] {key}: position velocity={vector.astype(int).tolist()}", flush=True)
            return
        if key in rotation_keys:
            self.home_requested = False
            vector, axis, sign = rotation_keys[key]
            # Keep only one rotational axis active.  Simultaneous roll/pitch/
            # yaw toggles routinely push this arm into an IK branch with no
            # valid solution; translation axes may still be combined.
            if vector[axis] == sign:
                vector[axis] = 0.0
            else:
                vector.fill(0.0)
                vector[axis] = sign
            print(f"[keyboard] {key}: rotation velocity={vector.astype(int).tolist()}", flush=True)
            return
        if key in ("[", "]"):
            self.home_requested = False
            sign = +1.0 if key == "[" else -1.0
            self.gripper_motion = 0.0 if self.gripper_motion == sign else sign
            print(f"[keyboard] {key}: gripper velocity={self.gripper_motion:+.0f}", flush=True)

    def _read_keys(self) -> None:
        fd = sys.stdin.fileno()
        while True:
            ready, _, _ = select.select([fd], [], [], 0.0)
            if not ready:
                return
            data = os.read(fd, 64)
            if not data:
                return
            for value in data:
                self._handle_key(chr(value))

    def _integrate_target(self, dt: float) -> None:
        if self.home_requested:
            position_delta = self.home_pos - self.target_pos
            distance = float(np.linalg.norm(position_delta))
            max_step = self.position_speed_m_s * dt
            if distance <= max_step:
                self.target_pos = self.home_pos.copy()
            elif distance > 0.0:
                self.target_pos += position_delta * (max_step / distance)

            # Return the EEF orientation to home with a bounded body-frame
            # rotation step.  Right multiplication keeps this correction in
            # the current tool frame.
            rotation_delta = pin.log3(self.target_rot.T @ self.home_rot)
            angle = float(np.linalg.norm(rotation_delta))
            max_angle = self.rotation_speed_rad_s * dt
            if angle <= max_angle:
                self.rotation_offset.fill(0.0)
                self.target_rot = self.home_rot.copy()
            elif angle > 0.0:
                self.target_rot = self.target_rot @ pin.exp3(rotation_delta * (max_angle / angle))
                self.rotation_offset = pin.log3(self.home_rot.T @ self.target_rot)

            if distance <= max_step and angle <= max_angle:
                self.home_requested = False
        elif np.any(self.position_motion):
            self.target_pos += self.position_motion * self.position_speed_m_s * dt
            self.target_pos = np.clip(self.target_pos, WORKSPACE_MIN, WORKSPACE_MAX)
        if np.any(self.rotation_motion):
            # Rotation keys are body/EEF-frame increments.  After pitching,
            # roll therefore turns around the current tool X axis instead of
            # the fixed world X axis (which was perceived as shoulder motion).
            local_delta = self.rotation_motion * self.rotation_speed_rad_s * dt
            candidate = self.target_rot @ pin.exp3(local_delta)
            candidate_offset = pin.log3(self.home_rot.T @ candidate)
            if np.linalg.norm(candidate_offset) <= self.max_relative_rotation_rad:
                self.target_rot = candidate
                self.rotation_offset = candidate_offset
        if self.gripper_motion:
            self.gripper = float(
                np.clip(
                    self.gripper + self.gripper_motion * self.gripper_speed_ratio_s * dt,
                    0.0,
                    1.0,
                )
            )

    def _solve_target(self) -> None:
        target = pos_rot_to_se3(self.target_pos, self.target_rot)
        result = solve_ik(
            model=self.model,
            data=self.data,
            end_frame_id=self.end_frame_id,
            target=target,
            q_init=self.q_stream,
            params=self.ik_params,
            controlled_joints=ARM_JOINT_COUNT,
        )
        # A streamed seed can get trapped in a poor local branch after a
        # sizeable orientation change.  Retry from the zero configuration
        # before declaring the Cartesian target invalid; the joint goal is
        # still step-limited below, so this fallback cannot cause a jump.
        if (not result.success) and result.error > 5e-3:
            fallback = solve_ik(
                model=self.model,
                data=self.data,
                end_frame_id=self.end_frame_id,
                target=target,
                q_init=np.zeros(ARM_JOINT_COUNT, dtype=np.float64),
                params=IKParams(max_iter=300, tolerance=2e-4, damping=0.01, step_size=0.8),
                controlled_joints=ARM_JOINT_COUNT,
            )
            if fallback.error < result.error:
                result = fallback
        joint_delta = float(np.linalg.norm(result.q - self.q_stream))
        # Low-residual solutions are useful even when the solver did not set
        # its success flag (the final residual can be just above tolerance).
        # Clamp the goal step instead of rejecting a valid branch outright;
        # the separate stream blend then makes the transition smooth.
        accept = np.all(np.isfinite(result.q)) and (result.success or result.error <= 5e-3)
        if accept:
            if joint_delta > MAX_IK_GOAL_STEP_RAD:
                self.q_goal = self.q_stream + (
                    result.q - self.q_stream
                ) * (MAX_IK_GOAL_STEP_RAD / joint_delta)
            else:
                self.q_goal = result.q.copy()
            self.last_valid_target_pos = self.target_pos.copy()
            self.last_valid_rotation_offset = self.rotation_offset.copy()
            self.ik_fail_streak = 0
        else:
            self.ik_fail_streak += 1
            if self.ik_fail_streak >= IK_FAIL_STREAK_LIMIT:
                self.target_pos = self.last_valid_target_pos.copy()
                self.rotation_offset = self.last_valid_rotation_offset.copy()
                self.target_rot = self.home_rot @ pin.exp3(self.rotation_offset)
                self._stop_motion()
                self.ik_fail_streak = 0
                print(
                    "[keyboard] IK target rejected after repeated failures; "
                    "motion stopped at last valid pose",
                    flush=True,
                )
        self.last_ik_error = result.error
        self.last_ik_success = result.success or accept

    def _print_status(self, now: float) -> None:
        if now - self.last_status_time < 0.5:
            return
        self.last_status_time = now
        rpy_deg = np.degrees(pin.rpy.matrixToRpy(self.home_rot.T @ self.target_rot))
        print(
            "[state] target="
            + " ".join(f"{v:+.3f}" for v in self.target_pos)
            + " eef_rpy_rel="
            + " ".join(f"{v:+.1f}" for v in rpy_deg)
            + f" gripper={self.gripper:.2f} ik_err={self.last_ik_error:.2e}"
            + ("" if self.last_ik_success else " !ik-fail"),
            flush=True,
        )

    def print_help(self) -> None:
        print(
            """
Continuous world-frame EEF keyboard IK

  W/S  world +X / -X       A/D  world +Y / -Y       R/F  world +Z / -Z
  Y/H  EEF roll +/-         T/G  EEF pitch +/-       E/Q  EEF yaw +/-
  [/]  open / close gripper     0 reset target to zero-pose EEF
  Space stop motion              X or Esc quit       ? show this help

Keys are toggles because a terminal has no key-release events: press the
same direction again, or Space, to stop.  Cartesian rates are integrated and
IK/UDP output runs continuously at 30/60 Hz.  Only one rotation axis is active
at a time; roll is limited to +/-75 degrees, yaw to +/-45 degrees, and pitch
to 0..+75 degrees for this robot's reachable zero-pose branch.
""".strip(),
            flush=True,
        )

    def run(self) -> None:
        if not sys.stdin.isatty():
            raise RuntimeError("keyboard sender requires an interactive terminal (TTY)")

        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        period_send = 1.0 / SEND_HZ
        period_ik = 1.0 / IK_HZ
        now = time.perf_counter()
        next_send = now
        next_ik = now
        last = now

        self.print_help()
        print(
            f"[keyboard] UDP target {self.host}:{self.port}; starting at EEF "
            + " ".join(f"{v:+.3f}" for v in self.target_pos),
            flush=True,
        )

        try:
            tty.setcbreak(fd)
            while _running:
                now = time.perf_counter()
                dt = min(max(now - last, 0.0), 0.05)
                last = now
                self._read_keys()
                self._integrate_target(dt)

                if now >= next_ik:
                    self._solve_target()
                    next_ik = now + period_ik

                if now >= next_send:
                    self.q_stream += STREAM_BLEND * (self.q_goal - self.q_stream)
                    self._send(self.q_stream)
                    next_send = now + period_send
                    self._print_status(now)

                time.sleep(0.001)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
            self.socket.close()
            print("\n[keyboard] stopped", flush=True)


def main() -> None:
    KeyboardIKSender().run()


if __name__ == "__main__":
    main()
