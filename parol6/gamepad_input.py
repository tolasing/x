"""Shared carb.input gamepad adapter for the reBot teleoperation entrypoints.

Extracted verbatim from ``rebot_gamepad_teleop.py`` so the VR/gantry entrypoint
can drive its own controller from the same device handling rather than growing a
second copy. The only behavioural change is that ``debug_input`` is now a
constructor argument instead of a read of the owning script's module-level
``ARGS``, which is what previously made this class impossible to import.

``carb``/``omni.appwindow`` are imported inside the constructor, not at module
scope, so this module can be imported before ``SimulationApp`` exists -- the
teleop entrypoints build their argument parsers before starting Kit.
"""

from __future__ import annotations

import time
from pathlib import Path

from parol6.gamepad_ik import GamepadCommand


class GamepadInput:
    """Small carb.input adapter with signed axis and button state."""

    _AXES = (
        "LEFT_STICK_UP",
        "LEFT_STICK_DOWN",
        "LEFT_STICK_LEFT",
        "LEFT_STICK_RIGHT",
        "RIGHT_STICK_UP",
        "RIGHT_STICK_DOWN",
        "RIGHT_STICK_LEFT",
        "RIGHT_STICK_RIGHT",
        "LEFT_TRIGGER",
        "RIGHT_TRIGGER",
        "LEFT_SHOULDER",
        "RIGHT_SHOULDER",
        # Roll: the right stick's two axes are already spoken for by pitch and
        # yaw, so a 3-DOF wrist needs one more pair somewhere.
        "DPAD_LEFT",
        "DPAD_RIGHT",
    )

    def _enum(self, *names: str) -> object:
        """Resolve input names across carb.input API versions."""
        for name in names:
            value = getattr(self._carb_input.GamepadInput, name, None)
            if value is not None:
                return value
        raise RuntimeError(f"carb.input has none of the expected gamepad inputs: {', '.join(names)}")

    def __init__(self, *, debug_input: bool = False, log_prefix: str = "[gamepad]") -> None:
        import carb.input
        import omni.appwindow

        self._carb_input = carb.input
        self.debug_input = bool(debug_input)
        self.log_prefix = str(log_prefix)
        self._input = carb.input.acquire_input_interface()
        app_window = omni.appwindow.get_default_app_window()
        if app_window is None:
            raise RuntimeError("Isaac Sim has no app window; run without --headless to use a gamepad")
        self._gamepad = app_window.get_gamepad(0)
        if self._gamepad is None:
            input_nodes = sorted(str(path) for path in Path("/dev/input").glob("event*"))
            if not input_nodes:
                hint = "the container has no /dev/input nodes; recreate it with the evdev mapping in .devcontainer/x"
            else:
                hint = "input nodes exist but Kit did not enumerate a gamepad; verify the host controller is paired"
            raise RuntimeError(f"No gamepad 0 is available to Isaac Sim ({hint})")
        if self.debug_input:
            print(
                f"{self.log_prefix} gamepad device: "
                f"{self._input.get_gamepad_name(self._gamepad)!r} "
                f"guid={self._input.get_gamepad_guid(self._gamepad)!r}",
                flush=True,
            )
        self._inputs = {name: self._enum(name) for name in self._AXES}
        self._inputs.update(
            {
                "A": self._enum("A"),
                "B": self._enum("B"),
                # Kit 108 names the Back/Start buttons MENU1/MENU2.
                "START": self._enum("START", "MENU2"),
            }
        )
        self._state = {gamepad_input: 0.0 for gamepad_input in self._inputs.values()}
        self._last_debug_at = 0.0
        self._subscription = self._input.subscribe_to_gamepad_events(self._gamepad, self._on_event)

    def _on_event(self, event: object, *_args: object, **_kwargs: object) -> None:
        if event.input in self._state:
            self._state[event.input] = float(event.value)

    def _value(self, name: str) -> float:
        return self._state[self._inputs[name]]

    def _poll(self) -> None:
        """Refresh values directly from Kit's device state.

        Some GLFW gamepad backends enumerate correctly but do not deliver
        buffered callbacks consistently. Polling also handles axes that are
        already non-zero when the subscription is created.
        """
        for gamepad_input in self._state:
            self._state[gamepad_input] = float(self._input.get_gamepad_value(self._gamepad, gamepad_input))

    def command(self) -> GamepadCommand:
        self._poll()
        command = GamepadCommand(
            left_up=self._value("LEFT_STICK_UP"),
            left_down=self._value("LEFT_STICK_DOWN"),
            left_left=self._value("LEFT_STICK_LEFT"),
            left_right=self._value("LEFT_STICK_RIGHT"),
            right_up=self._value("RIGHT_STICK_UP"),
            right_down=self._value("RIGHT_STICK_DOWN"),
            right_left=self._value("RIGHT_STICK_LEFT"),
            right_right=self._value("RIGHT_STICK_RIGHT"),
            left_trigger=self._value("LEFT_TRIGGER"),
            right_trigger=self._value("RIGHT_TRIGGER"),
            left_shoulder=self._value("LEFT_SHOULDER"),
            right_shoulder=self._value("RIGHT_SHOULDER"),
            dpad_left=self._value("DPAD_LEFT"),
            dpad_right=self._value("DPAD_RIGHT"),
            open_pressed=self._value("B") > 0.5,
            close_pressed=self._value("A") > 0.5,
            reset_pressed=self._value("START") > 0.5,
        )
        if self.debug_input:
            now = time.monotonic()
            if now - self._last_debug_at >= 1.0:
                self._last_debug_at = now
                print(
                    f"{self.log_prefix} input "
                    f"LX={self._value('LEFT_STICK_RIGHT') - self._value('LEFT_STICK_LEFT'):+.2f} "
                    f"LY={self._value('LEFT_STICK_UP') - self._value('LEFT_STICK_DOWN'):+.2f} "
                    f"RX={self._value('RIGHT_STICK_RIGHT') - self._value('RIGHT_STICK_LEFT'):+.2f} "
                    f"RY={self._value('RIGHT_STICK_DOWN') - self._value('RIGHT_STICK_UP'):+.2f} "
                    f"LT={self._value('LEFT_TRIGGER'):.2f} RT={self._value('RIGHT_TRIGGER'):.2f} "
                    f"A={self._value('A'):.0f} B={self._value('B'):.0f}",
                    flush=True,
                )
        return command

    def close(self) -> None:
        if self._subscription is not None:
            self._input.unsubscribe_to_gamepad_events(self._gamepad, self._subscription)
            self._subscription = None

