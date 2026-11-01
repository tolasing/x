"""XLeRobot's own VR control law, ported from its ManiSkill demo onto joint names.
Pure math, no Isaac Sim: XLeVR goals in, a joint-target dict out."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from xlerobot.scene import BASE_JOINTS, HEAD_JOINTS, LEFT_ARM, RIGHT_ARM

# Every constant below is upstream's, from simulation/Maniskill/examples/demo_ctrl_action_ee_VR.py
# at the pinned commit; the line it came from is noted. That script drives this exact URDF in
# radians, which is why it is the reference and not software/examples/8_xlerobot_teleop_vr.py,
# whose numbers are calibrated motor degrees for the real servos.

UPPER_ARM_M = 0.1159  # l1, line 138
LOWER_ARM_M = 0.1350  # l2, line 138
PITCH_OFFSET_RAD = -math.atan2(0.028, 0.11257)  # line 152
ELBOW_OFFSET_RAD = -math.atan2(0.0052, 0.1349) + PITCH_OFFSET_RAD  # line 153
PITCH_CLAMP_RAD = (-0.1, 3.45)  # line 190
ELBOW_CLAMP_RAD = (-0.2, math.pi)  # line 191
TIP_LENGTH_M = 0.108  # line 337

# Where each hand's "shoulder" sits in the WebXR frame (x right, y up, -z forward), and how hand
# travel is scaled into the arm's plane. Lines 254-256, 454-456, 501-503.
VR_SCALE = (0.5, 1.0, -0.6)
VR_SHOULDER = {"right": (0.1, 0.96, -0.4), "left": (-0.1, 0.96, -0.4)}
PAN_DEADZONE = 0.05  # lines 466, 513

# The arm's starting point in its own plane: reach, height. Lines 324-325.
INITIAL_EE = (0.247, -0.023)

# Wrist: degrees from XLeVR, radians out. Lines 471-474, 518-521.
FLEX_OFFSET_DEG, FLEX_GAIN = 60.0, 0.02
ROLL_OFFSET_DEG, ROLL_GAIN = 90.0, 0.02

# Trigger -> Jaw, lines 476-479 and 523-526. Upstream comments 0.1 as "Open"; the sim check measures a
# 10.3 mm tip gap at 0.05 rad and 112.8 mm at 1.6 rad, so squeezing the trigger CLOSES the jaw.
# 2.5 lies past the URDF's 1.7 rad limit: the caller clamps every target to the joint limits.
TRIGGER_THRESHOLD = 0.5
JAW_TRIGGER_SQUEEZED_RAD = 0.1
JAW_TRIGGER_RELEASED_RAD = 2.5

THUMB_DEADZONE = 0.1  # lines 485, 532
# Left thumbstick drives the base: forward speed is a velocity in upstream (its base controller
# is PDBaseForwardVelController, m/s), lines 487-490.
BASE_FORWARD_SPEED_M_S = 0.1
BASE_YAW_STEP_RAD = 0.02
# ASSUMED: ManiSkill's default control rate, at which upstream adds BASE_YAW_STEP_RAD per frame.
# Converted to a rate so turning speed does not depend on this loop's tick.
ASSUMED_UPSTREAM_CONTROL_HZ = 20.0
BASE_YAW_LIMIT_RAD = 2.0 * math.pi
# Right thumbstick drives the head, as absolute targets that spring back. Lines 534-538.
HEAD_STICK_GAIN = 0.15

# Upstream ignores the first 50 frames so the operator can settle. Line 380.
WARMUP_TICKS = 50


def inverse_kinematics(reach: float, height: float) -> tuple[float, float]:
    """Upstream's planar 2-link solve: (reach, height) in the arm's plane -> (Pitch, Elbow).
    Targets outside the annulus are pulled onto it rather than refused, as upstream does."""
    r = math.hypot(reach, height)
    r_max, r_min = UPPER_ARM_M + LOWER_ARM_M, abs(UPPER_ARM_M - LOWER_ARM_M)
    if r > r_max:
        reach, height, r = reach * r_max / r, height * r_max / r, r_max
    elif 0.0 < r < r_min:
        reach, height, r = reach * r_min / r, height * r_min / r, r_min
    cos_elbow = -(r * r - UPPER_ARM_M**2 - LOWER_ARM_M**2) / (2.0 * UPPER_ARM_M * LOWER_ARM_M)
    theta2 = math.pi - math.acos(max(-1.0, min(1.0, cos_elbow)))
    theta1 = math.atan2(height, reach) + math.atan2(
        LOWER_ARM_M * math.sin(theta2), UPPER_ARM_M + LOWER_ARM_M * math.cos(theta2)
    )
    pitch = min(max(theta1 - PITCH_OFFSET_RAD, PITCH_CLAMP_RAD[0]), PITCH_CLAMP_RAD[1])
    elbow = min(max(theta2 - ELBOW_OFFSET_RAD, ELBOW_CLAMP_RAD[0]), ELBOW_CLAMP_RAD[1])
    return pitch, elbow


@dataclass
class _Arm:
    joints: tuple[str, ...]
    ee: list[float] = field(default_factory=lambda: list(INITIAL_EE))
    pitch: float = 0.0
    pan: float = 0.0
    roll: float = 0.0
    jaw: float = 0.0


class XLeVRControl:
    """Holds the targets between goals, so a frame with no goal leaves every joint where it was.
    ``step()`` takes XLeVR ControlGoals (or anything shaped like one) and returns targets by name."""

    def __init__(self) -> None:
        self.arms = {"right": _Arm(RIGHT_ARM), "left": _Arm(LEFT_ARM)}
        self.base = [0.0, 0.0, 0.0]  # x, y, yaw targets for the virtual base joints
        self.head = [0.0, 0.0]
        self.ticks = 0

    def step(self, left_goal, right_goal, dt: float) -> dict[str, float]:
        self.ticks += 1
        if self.ticks > WARMUP_TICKS:
            for side, goal in (("left", left_goal), ("right", right_goal)):
                if goal is not None and getattr(goal, "target_position", None) is not None:
                    self._arm_goal(side, goal, dt)
        return self.targets()

    def _arm_goal(self, side: str, goal, dt: float) -> None:
        arm = self.arms[side]
        shoulder = VR_SHOULDER[side]
        x, y, z = ((float(goal.target_position[i]) - shoulder[i]) * VR_SCALE[i] for i in range(3))
        arm.ee = [math.hypot(x, z), y]
        if abs(x) > PAN_DEADZONE or abs(z) > PAN_DEADZONE:
            arm.pan = math.atan2(x, z)
        if goal.wrist_flex_deg is not None:
            arm.pitch = (goal.wrist_flex_deg + FLEX_OFFSET_DEG) * FLEX_GAIN
        if goal.wrist_roll_deg is not None:
            arm.roll = -(goal.wrist_roll_deg - ROLL_OFFSET_DEG) * ROLL_GAIN
        metadata = goal.metadata or {}
        squeezed = float(metadata.get("trigger", 0.0)) > TRIGGER_THRESHOLD
        arm.jaw = JAW_TRIGGER_SQUEEZED_RAD if squeezed else JAW_TRIGGER_RELEASED_RAD

        stick = metadata.get("thumbstick") or {}
        sx, sy = float(stick.get("x", 0.0)), float(stick.get("y", 0.0))
        active = abs(sx) > THUMB_DEADZONE or abs(sy) > THUMB_DEADZONE
        if side == "left" and active:
            yaw_rate = BASE_YAW_STEP_RAD * ASSUMED_UPSTREAM_CONTROL_HZ
            self.base[2] = max(-BASE_YAW_LIMIT_RAD, min(BASE_YAW_LIMIT_RAD, self.base[2] - sx * yaw_rate * dt))
            # The base moves along its own heading: forward is base_link's +X.
            speed = -sy * BASE_FORWARD_SPEED_M_S
            self.base[0] += speed * dt * math.cos(self.base[2])
            self.base[1] += speed * dt * math.sin(self.base[2])
        elif side == "right":
            self.head = [-sx * HEAD_STICK_GAIN, sy * HEAD_STICK_GAIN] if active else [0.0, 0.0]

    def targets(self) -> dict[str, float]:
        out = dict(zip(BASE_JOINTS, self.base))
        out.update(zip(HEAD_JOINTS, self.head))
        for arm in self.arms.values():
            reach, height = arm.ee[0], arm.ee[1] + TIP_LENGTH_M * math.sin(arm.pitch)
            pitch, elbow = inverse_kinematics(reach, height)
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
