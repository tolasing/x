"""XLeRobot's own keyboard control law, ported from its ManiSkill demo onto joint names.
Pure math, no Isaac Sim: the set of held keys in, a joint-target dict out."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from xlerobot.scene import BASE_JOINTS, HEAD_JOINTS, LEFT_ARM, RIGHT_ARM
from xlerobot.vr_control import (
    ASSUMED_UPSTREAM_CONTROL_HZ,
    INITIAL_EE,
    JAW_TRIGGER_RELEASED_RAD,
    JAW_TRIGGER_SQUEEZED_RAD,
    LOWER_ARM_M,
    TIP_LENGTH_M,
    UPPER_ARM_M,
    inverse_kinematics,
)

# Every binding and step below is upstream's, from simulation/Maniskill/examples/
# demo_ctrl_action_ee_keyboard.py at the pinned commit (lines noted). Upstream adds its steps once
# per frame at ManiSkill's control rate; here they are rates, so speed does not depend on the tick.
EE_STEP_M = 0.005  # line 303
JOINT_STEP_RAD = 0.01  # line 302
PITCH_STEP_RAD = 0.02  # line 296
BASE_SPEED_M_S = 0.1  # lines 388-390
INITIAL_WRIST_ROLL_RAD = 1.57  # lines 280, 283: the keyboard demo starts both grippers rolled 90 deg

# key -> (what it moves, sign). Right arm is upstream's "arm1" (lines 409-446), left its "arm2"
# (lines 450-485); base lines 387-398; head lines 507-518. Names are carb's KeyboardInput names.
ARM_KEYS = {
    "right": {
        "KEY_8": ("height", +1),
        "U": ("height", -1),
        "KEY_9": ("reach", +1),
        "I": ("reach", -1),
        "KEY_7": ("pan", +1),
        "Y": ("pan", -1),
        "KEY_0": ("pitch", +1),
        "O": ("pitch", -1),
        "MINUS": ("roll", +1),
        "P": ("roll", -1),
    },
    "left": {
        "J": ("height", +1),
        "M": ("height", -1),
        "K": ("reach", +1),
        "COMMA": ("reach", -1),
        "H": ("pan", +1),
        "N": ("pan", -1),
        "L": ("pitch", +1),
        "PERIOD": ("pitch", -1),
        "SEMICOLON": ("roll", +1),
        "SLASH": ("roll", -1),
    },
}
BASE_KEYS = {"W": ("forward", +1), "S": ("forward", -1), "A": ("yaw", +1), "D": ("yaw", -1)}
HEAD_KEYS = {"R": ("pan", +1), "T": ("pan", -1), "F": ("tilt", +1), "G": ("tilt", -1)}
# Upstream toggles while V/B is HELD, so one press flips the jaw back and forth every frame; here
# a toggle fires once per press. X resets, as upstream's (line 354).
JAW_TOGGLE_KEYS = {"V": "right", "B": "left"}
RESET_KEY = "X"

RATES = {  # per second: upstream's per-frame step times its control rate
    "height": EE_STEP_M,
    "reach": EE_STEP_M,
    "pan": JOINT_STEP_RAD,
    "pitch": PITCH_STEP_RAD,
    "roll": JOINT_STEP_RAD * 3,  # line 444
    "yaw": JOINT_STEP_RAD * 2,  # line 396
    "head": JOINT_STEP_RAD * 2,  # line 509
}

# The arm plane's reachable annulus. Upstream lets ee_pos grow without bound while a key is held,
# so holding "reach" past full extension winds up and the arm then ignores the opposite key for as
# long; clamping the state to what inverse_kinematics can reach keeps every key live.
REACH_MAX_M = UPPER_ARM_M + LOWER_ARM_M
REACH_MIN_M = abs(UPPER_ARM_M - LOWER_ARM_M)


@dataclass
class _Arm:
    joints: tuple[str, ...]
    ee: list[float] = field(default_factory=lambda: list(INITIAL_EE))
    pan: float = 0.0
    pitch: float = 0.0
    roll: float = INITIAL_WRIST_ROLL_RAD
    jaw: float = 0.0


class KeyboardControl:
    """Holds the targets; ``step(held, pressed, dt)`` integrates the held keys and fires the pressed ones."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.arms = {"right": _Arm(RIGHT_ARM), "left": _Arm(LEFT_ARM)}
        self.base = [0.0, 0.0, 0.0]
        self.head = [0.0, 0.0]

    def step(self, held: set[str], pressed: set[str], dt: float) -> dict[str, float]:
        if RESET_KEY in pressed:
            self.reset()
        for key, side in JAW_TOGGLE_KEYS.items():
            if key in pressed:
                arm = self.arms[side]
                # Upstream's own threshold, line 490: below 0.4 rad counts as closed.
                arm.jaw = JAW_TRIGGER_RELEASED_RAD if arm.jaw < 0.4 else JAW_TRIGGER_SQUEEZED_RAD
        rate = ASSUMED_UPSTREAM_CONTROL_HZ * dt
        for side, keys in ARM_KEYS.items():
            arm = self.arms[side]
            for key, (axis, sign) in keys.items():
                if key not in held:
                    continue
                delta = sign * RATES[axis] * rate
                if axis == "height":
                    arm.ee[1] += delta
                elif axis == "reach":
                    arm.ee[0] += delta
                else:
                    setattr(arm, axis, getattr(arm, axis) + delta)
            radius = math.hypot(*arm.ee)
            if radius > REACH_MAX_M or 0.0 < radius < REACH_MIN_M:
                scale = min(max(radius, REACH_MIN_M), REACH_MAX_M) / radius
                arm.ee = [arm.ee[0] * scale, arm.ee[1] * scale]
        for key, (axis, sign) in BASE_KEYS.items():
            if key not in held:
                continue
            if axis == "yaw":
                self.base[2] += sign * RATES["yaw"] * rate
            else:
                # Forward is base_link's +X, along the base's current heading.
                step = sign * BASE_SPEED_M_S * dt
                self.base[0] += step * math.cos(self.base[2])
                self.base[1] += step * math.sin(self.base[2])
        for key, (axis, sign) in HEAD_KEYS.items():
            if key in held:
                self.head[0 if axis == "pan" else 1] += sign * RATES["head"] * rate
        return self.targets()

    def targets(self) -> dict[str, float]:
        out = dict(zip(BASE_JOINTS, self.base))
        out.update(zip(HEAD_JOINTS, self.head))
        for arm in self.arms.values():
            pitch, elbow = inverse_kinematics(arm.ee[0], arm.ee[1] + TIP_LENGTH_M * math.sin(arm.pitch))
            rotation, pitch_name, elbow_name, wrist_pitch, wrist_roll, jaw = arm.joints
            out.update(
                {
                    rotation: arm.pan,
                    pitch_name: pitch,
                    elbow_name: elbow,
                    wrist_pitch: pitch - elbow + arm.pitch,
                    wrist_roll: arm.roll,
                    jaw: arm.jaw,
                }
            )
        return out
