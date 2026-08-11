#!/usr/bin/env python3
"""Continuous gamepad-to-EEF IK sender for reBot-Isaacsim.

This is the gamepad counterpart of ``isaacsim_keyboard_ik_sender.py``.  It
keeps the same world-frame translation, EEF-local orientation, bounded IK,
and JSON/UDP protocol; only the input source is different.  It deliberately
does not import Isaac Sim, so it can run in a normal terminal while an
Isaac-Sim joint receiver listens on UDP port 5005.

The Linux joystick API is used directly, avoiding an extra pygame/evdev
dependency.  The default mapping is the conventional Xbox layout:

  left stick      world +X/-X and +Y/-Y
  LT/RT           world -Z/+Z
  right stick     EEF-local pitch/yaw
  LB/RB           EEF-local roll -/+
  A/B             close/open gripper
  Start           return the target to the zero-pose EEF
  Back            quit

Use ``--probe`` first to verify the device and live input values without
loading the robot model or sending UDP packets.
"""

from __future__ import annotations

import argparse
import errno
import fcntl
import glob
import math
import os
import signal
import struct
import time

import numpy as np

import isaacsim_keyboard_ik_sender as keyboard_sender


JS_EVENT_BUTTON = 0x01
JS_EVENT_AXIS = 0x02
JS_EVENT_INIT = 0x80
JS_EVENT_STRUCT = struct.Struct("IhBB")
JSIOCGAXES = 0x80016A11
JSIOCGBUTTONS = 0x80016A12

# Faster gamepad defaults than the keyboard sender.  Override with the CLI
# flags when a particular task needs finer positioning.
GAMEPAD_POSITION_SPEED_M_S = 0.10
GAMEPAD_ROTATION_SPEED_DEG_S = 25.0
GAMEPAD_GRIPPER_SPEED_RATIO_S = 2.0


def _js_iocgname(length: int = 128) -> int:
    # _IOC(_IOC_READ, 'j', 0x13, length), from linux/joystick.h.
    return 0x80000000 | (int(length) << 16) | (ord("j") << 8) | 0x13


def _ioctl_byte(fd: int, request: int) -> int:
    value = bytearray(1)
    fcntl.ioctl(fd, request, value, True)
    return int(value[0])


class LinuxJoystick:
    """Small non-blocking reader for ``/dev/input/js*``."""

    def __init__(self, device: str | None = None) -> None:
        self.device = self._select_device(device)
        try:
            self.fd = os.open(self.device, os.O_RDONLY | os.O_NONBLOCK)
        except OSError as exc:
            raise RuntimeError(f"Could not open gamepad {self.device}: {exc}") from exc

        try:
            self.name = self._read_name()
            self.axis_count = _ioctl_byte(self.fd, JSIOCGAXES)
            self.button_count = _ioctl_byte(self.fd, JSIOCGBUTTONS)
        except Exception:
            os.close(self.fd)
            raise

        self.axes = np.zeros(max(self.axis_count, 1), dtype=np.float64)
        self.buttons = np.zeros(max(self.button_count, 1), dtype=np.float64)
        self._buffer = bytearray()

    @staticmethod
    def available_devices() -> list[str]:
        return sorted(glob.glob("/dev/input/js*"))

    @classmethod
    def _select_device(cls, requested: str | None) -> str:
        if requested:
            if not os.path.exists(requested):
                available = ", ".join(cls.available_devices()) or "none"
                raise RuntimeError(f"Gamepad device does not exist: {requested} (available: {available})")
            return requested
        available = cls.available_devices()
        if not available:
            raise RuntimeError(
                "No Linux joystick device found under /dev/input/js*. "
                "Connect the gamepad or pass --device /dev/input/js0."
            )
        return available[0]

    def _read_name(self) -> str:
        value = bytearray(128)
        fcntl.ioctl(self.fd, _js_iocgname(len(value)), value, True)
        return bytes(value).split(b"\0", 1)[0].decode("utf-8", errors="replace") or self.device

    def poll(self) -> None:
        """Consume all pending joystick events and update current state."""
        while True:
            try:
                chunk = os.read(self.fd, JS_EVENT_STRUCT.size * 64)
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    break
                raise RuntimeError(f"Gamepad read failed for {self.device}: {exc}") from exc
            if not chunk:
                break
            self._buffer.extend(chunk)
            while len(self._buffer) >= JS_EVENT_STRUCT.size:
                event = JS_EVENT_STRUCT.unpack(self._buffer[: JS_EVENT_STRUCT.size])
                del self._buffer[: JS_EVENT_STRUCT.size]
                _timestamp, raw_value, event_type, number = event
                event_type &= ~JS_EVENT_INIT
                if event_type == JS_EVENT_AXIS and number < len(self.axes):
                    self.axes[number] = float(raw_value) / 32767.0
                elif event_type == JS_EVENT_BUTTON and number < len(self.buttons):
                    self.buttons[number] = 1.0 if raw_value else 0.0

    def axis(self, index: int) -> float:
        return float(self.axes[index]) if 0 <= index < len(self.axes) else 0.0

    def button(self, index: int) -> bool:
        return bool(self.buttons[index] > 0.5) if 0 <= index < len(self.buttons) else False

    def close(self) -> None:
        if getattr(self, "fd", -1) >= 0:
            os.close(self.fd)
            self.fd = -1


def _shape_axis(value: float, deadzone: float) -> float:
    value = float(np.clip(value, -1.0, 1.0))
    magnitude = abs(value)
    if magnitude <= deadzone:
        return 0.0
    return float(np.sign(value) * (magnitude - deadzone) / (1.0 - deadzone))


def _trigger_axis(value: float, deadzone: float) -> float:
    """Convert the usual Linux centered trigger axis to [0, 1]."""
    return _shape_axis((float(value) + 1.0) * 0.5, deadzone) if value > -0.98 else 0.0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", help="Linux joystick device (default: first /dev/input/js*)")
    parser.add_argument("--host", default=keyboard_sender.DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=keyboard_sender.DEFAULT_PORT)
    parser.add_argument("--deadzone", type=float, default=0.18)
    parser.add_argument(
        "--position-speed",
        type=float,
        default=GAMEPAD_POSITION_SPEED_M_S,
        metavar="M_S",
        help=f"Cartesian translation speed at full stick (default: {GAMEPAD_POSITION_SPEED_M_S:g} m/s)",
    )
    parser.add_argument(
        "--rotation-speed-deg",
        type=float,
        default=GAMEPAD_ROTATION_SPEED_DEG_S,
        metavar="DEG_S",
        help=f"EEF-local rotation speed at full stick/button (default: {GAMEPAD_ROTATION_SPEED_DEG_S:g} deg/s)",
    )
    parser.add_argument(
        "--gripper-speed",
        type=float,
        default=GAMEPAD_GRIPPER_SPEED_RATIO_S,
        metavar="RATIO_S",
        help=f"Gripper ratio speed while A/B is held (default: {GAMEPAD_GRIPPER_SPEED_RATIO_S:g}/s)",
    )
    parser.add_argument(
        "--max-rotation-deg",
        type=float,
        default=math.degrees(keyboard_sender.MAX_RELATIVE_ROTATION_RAD),
        metavar="DEG",
        help=(
            "Maximum accumulated EEF-local rotation from the home pose "
            f"(default: {math.degrees(keyboard_sender.MAX_RELATIVE_ROTATION_RAD):g} deg)"
        ),
    )
    parser.add_argument("--debug-input", action="store_true", help="Print raw mapped gamepad values once per second")
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Only read and print gamepad values; do not load IK or send UDP",
    )
    parser.add_argument("--seconds", type=float, default=0.0, help="Stop after this many seconds (0 means run forever)")
    return parser.parse_args()


class GamepadIKSender(keyboard_sender.KeyboardIKSender):
    """The keyboard sender's IK/UDP pipeline driven by a Linux gamepad."""

    def __init__(
        self,
        joystick: LinuxJoystick,
        *,
        host: str,
        port: int,
        deadzone: float,
        position_speed: float,
        rotation_speed_deg: float,
        gripper_speed: float,
        max_rotation_deg: float,
        debug: bool,
    ) -> None:
        super().__init__(host=host, port=port)
        self.joystick = joystick
        self.deadzone = float(deadzone)
        self.position_speed_m_s = float(position_speed)
        self.rotation_speed_rad_s = math.radians(float(rotation_speed_deg))
        self.gripper_speed_ratio_s = float(gripper_speed)
        self.max_relative_rotation_rad = math.radians(float(max_rotation_deg))
        self.debug = bool(debug)
        self._previous_start = False
        self._previous_back = False
        self._last_debug_time = 0.0

    def _update_input(self) -> None:
        self.joystick.poll()
        # Linux xpad/js0 order is LX, LY, LT, RX, RY, RT (HAT axes follow).
        # This differs from the compact SDL/GLFW order, which is why the
        # indices are deliberately explicit here.
        left_x = _shape_axis(self.joystick.axis(0), self.deadzone)
        left_y = _shape_axis(self.joystick.axis(1), self.deadzone)
        right_x = _shape_axis(self.joystick.axis(3), self.deadzone)
        right_y = _shape_axis(self.joystick.axis(4), self.deadzone)
        left_trigger = _trigger_axis(self.joystick.axis(2), self.deadzone)
        right_trigger = _trigger_axis(self.joystick.axis(5), self.deadzone)

        # Joystick Y grows downwards; +up is the keyboard's +X direction.
        self.position_motion[:] = (-left_y, left_x, right_trigger - left_trigger)
        # Right stick up is positive local pitch; right is positive local yaw.
        self.rotation_motion[:] = (
            float(self.joystick.button(5)) - float(self.joystick.button(4)),
            -right_y,
            right_x,
        )
        self.gripper_motion = (
            -1.0
            if self.joystick.button(0)  # A: close
            else 1.0
            if self.joystick.button(1)  # B: open
            else 0.0
        )

        start = self.joystick.button(7)
        back = self.joystick.button(6)
        if start and not self._previous_start:
            self._stop_motion()
            self.home_requested = True
            print("[gamepad] returning to the zero-pose EEF", flush=True)
        if back and not self._previous_back:
            keyboard_sender._running = False
        self._previous_start = start
        self._previous_back = back

        if self.debug:
            now = time.monotonic()
            if now - self._last_debug_time >= 1.0:
                self._last_debug_time = now
                print(
                    "[gamepad] input "
                    f"LX={left_x:+.2f} LY={-left_y:+.2f} "
                    f"RX={right_x:+.2f} RY={-right_y:+.2f} "
                    f"LT={left_trigger:.2f} RT={right_trigger:.2f} "
                    f"LB={int(self.joystick.button(4))} RB={int(self.joystick.button(5))} "
                    f"A={int(self.joystick.button(0))} B={int(self.joystick.button(1))}",
                    flush=True,
                )

    @staticmethod
    def print_help() -> None:
        print(
            """
Continuous world-frame EEF gamepad IK

  Left stick       world +X/-X and +Y/-Y
  LT/RT            world -Z/+Z
  Right stick      EEF-local pitch/yaw
  LB/RB            EEF-local roll -/+
  A/B              close/open gripper
  Start            return target to zero-pose EEF
  Back             quit

Translation is camera-independent world-frame motion.  Orientation uses the
current EEF axes, matching the keyboard sender.  Motion is continuous while
an axis/button is held; release it to stop.
""".strip(),
            flush=True,
        )

    def run(self, *, seconds: float = 0.0) -> None:
        period_send = 1.0 / keyboard_sender.SEND_HZ
        period_ik = 1.0 / keyboard_sender.IK_HZ
        now = time.perf_counter()
        next_send = now
        next_ik = now
        last = now
        started = now
        self.print_help()
        print(
            f"[gamepad] {self.joystick.name!r} ({self.joystick.device}, "
            f"axes={self.joystick.axis_count}, buttons={self.joystick.button_count}) "
            f"UDP target {self.host}:{self.port}",
            flush=True,
        )
        print(
            f"[gamepad] rates translation={self.position_speed_m_s:g} m/s "
            f"rotation={math.degrees(self.rotation_speed_rad_s):g} deg/s "
            f"gripper={self.gripper_speed_ratio_s:g}/s "
            f"max_rotation={math.degrees(self.max_relative_rotation_rad):g} deg",
            flush=True,
        )
        try:
            while keyboard_sender._running and (seconds <= 0.0 or now - started < seconds):
                now = time.perf_counter()
                dt = min(max(now - last, 0.0), 0.05)
                last = now
                self._update_input()
                self._integrate_target(dt)
                if now >= next_ik:
                    self._solve_target()
                    next_ik = now + period_ik
                if now >= next_send:
                    self.q_stream += keyboard_sender.STREAM_BLEND * (self.q_goal - self.q_stream)
                    self._send(self.q_stream)
                    next_send = now + period_send
                    self._print_status(now)
                time.sleep(0.001)
        finally:
            self.socket.close()
            self.joystick.close()
            print("\n[gamepad] stopped", flush=True)


def _probe(joystick: LinuxJoystick, seconds: float, debug: bool) -> None:
    print(
        f"[gamepad] connected: {joystick.name!r} device={joystick.device} "
        f"axes={joystick.axis_count} buttons={joystick.button_count}",
        flush=True,
    )
    print("[gamepad] move a stick or press a button; Ctrl+C to stop", flush=True)
    started = time.monotonic()
    last_print = 0.0
    print_interval = 0.10 if debug else 0.25
    while seconds <= 0.0 or time.monotonic() - started < seconds:
        joystick.poll()
        now = time.monotonic()
        if now - last_print >= print_interval:
            last_print = now
            axes = " ".join(f"{value:+.2f}" for value in joystick.axes[:8])
            buttons = "".join("1" if value > 0.5 else "0" for value in joystick.buttons[:16])
            print(f"[gamepad] axes=[{axes}] buttons={buttons}", flush=True)
        time.sleep(0.01)


def main() -> None:
    args = _parse_args()
    if not 0.0 <= args.deadzone < 1.0:
        raise ValueError("--deadzone must be in [0, 1)")
    if args.seconds < 0.0:
        raise ValueError("--seconds must be non-negative")
    if args.position_speed <= 0.0:
        raise ValueError("--position-speed must be positive")
    if args.rotation_speed_deg <= 0.0:
        raise ValueError("--rotation-speed-deg must be positive")
    if args.gripper_speed <= 0.0:
        raise ValueError("--gripper-speed must be positive")
    if args.max_rotation_deg <= 0.0 or args.max_rotation_deg > 360.0:
        raise ValueError("--max-rotation-deg must be in (0, 360]")
    joystick = LinuxJoystick(args.device)
    if args.probe:
        try:
            _probe(joystick, args.seconds, args.debug_input)
        finally:
            joystick.close()
        return
    sender = GamepadIKSender(
        joystick,
        host=args.host,
        port=args.port,
        deadzone=args.deadzone,
        position_speed=args.position_speed,
        rotation_speed_deg=args.rotation_speed_deg,
        gripper_speed=args.gripper_speed,
        max_rotation_deg=args.max_rotation_deg,
        debug=args.debug_input,
    )
    signal.signal(signal.SIGINT, lambda _signum, _frame: setattr(keyboard_sender, "_running", False))
    sender.run(seconds=args.seconds)


if __name__ == "__main__":
    main()
