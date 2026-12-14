"""The differential drive: thumbsticks -> (v, w) with a deadzone, speed caps and acceleration limits -> wheel speeds;
and wheel odometry from encoder counts, quantized as the ZLAC8015D reports them. Pure Python (SPEC §5.2, §11)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from kosha.robot import ENCODER_COUNTS_PER_REV, WHEEL_RADIUS_M, WHEEL_Y_M

TRACK_M = 2.0 * WHEEL_Y_M
SPEED_CAP_M_S = 1.2  # software cap on the real robot (§5.2)
TELEOP_SPEED_M_S = 0.8  # teleop cap, also for comfort in the headset (§5.2)
TELEOP_TURN_RAD_S = 1.0
ACCEL_M_S2 = 0.5  # (§5.2)
ANGULAR_ACCEL_RAD_S2 = 2.0
STICK_DEADZONE = 0.12


def stick_to_unit(value: float, deadzone: float = STICK_DEADZONE) -> float:
    """A stick axis past its deadzone, rescaled to [-1, 1] and squared (fine control near the centre)."""
    magnitude = abs(value)
    if magnitude <= deadzone:
        return 0.0
    scaled = min((magnitude - deadzone) / (1.0 - deadzone), 1.0)
    return math.copysign(scaled * scaled, value)


def wheel_speeds(v: float, w: float) -> tuple[float, float]:
    """(left, right) wheel speeds [rad/s] for body speed v [m/s] and yaw rate w [rad/s]. Left is at +y."""
    half = TRACK_M / 2.0
    return (v - w * half) / WHEEL_RADIUS_M, (v + w * half) / WHEEL_RADIUS_M


class DiffDrive:
    """The commanded (v, w), ramped at the acceleration limits; call step() once per control tick."""

    def __init__(
        self,
        max_speed: float = TELEOP_SPEED_M_S,
        max_turn: float = TELEOP_TURN_RAD_S,
        accel: float = ACCEL_M_S2,
        angular_accel: float = ANGULAR_ACCEL_RAD_S2,
    ) -> None:
        self.max_speed, self.max_turn = min(max_speed, SPEED_CAP_M_S), max_turn
        self.accel, self.angular_accel = accel, angular_accel
        self.v = self.w = 0.0

    def step(self, v_target: float, w_target: float, dt: float) -> tuple[float, float]:
        v_target = max(-self.max_speed, min(self.max_speed, v_target))
        w_target = max(-self.max_turn, min(self.max_turn, w_target))
        self.v += max(-self.accel * dt, min(self.accel * dt, v_target - self.v))
        self.w += max(-self.angular_accel * dt, min(self.angular_accel * dt, w_target - self.w))
        return self.v, self.w

    def from_sticks(self, forward: float, turn: float, dt: float) -> tuple[float, float]:
        """Left stick y forward (+1 = ahead), right stick x turn (+1 = right, so a negative yaw rate)."""
        return self.step(stick_to_unit(forward) * self.max_speed, -stick_to_unit(turn) * self.max_turn, dt)

    def stop(self) -> None:
        self.v = self.w = 0.0


def counts(angle_rad: float, counts_per_rev: int = ENCODER_COUNTS_PER_REV) -> int:
    """The encoder count a wheel at ``angle_rad`` (unwrapped) reports."""
    return math.floor(angle_rad / (2.0 * math.pi) * counts_per_rev)


@dataclass
class OdometryState:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    v: float = 0.0
    w: float = 0.0


class WheelOdometry:
    """Dead reckoning from the two encoder counts, as the real driver will: midpoint integration of each count
    delta. Velocities are the deltas over the update interval."""

    def __init__(self, counts_per_rev: int = ENCODER_COUNTS_PER_REV) -> None:
        self.per_count = 2.0 * math.pi * WHEEL_RADIUS_M / counts_per_rev
        self.state = OdometryState()
        self._last: tuple[int, int] | None = None

    def reset(self, left_counts: int, right_counts: int, x: float = 0.0, y: float = 0.0, yaw: float = 0.0) -> None:
        self.state = OdometryState(x, y, yaw)
        self._last = (left_counts, right_counts)

    def update(self, left_counts: int, right_counts: int, dt: float) -> OdometryState:
        if self._last is None:
            self.reset(left_counts, right_counts)
            return self.state
        dl = (left_counts - self._last[0]) * self.per_count
        dr = (right_counts - self._last[1]) * self.per_count
        self._last = (left_counts, right_counts)
        ds, dyaw = (dl + dr) / 2.0, (dr - dl) / TRACK_M
        s = self.state
        mid = s.yaw + dyaw / 2.0
        s.x += ds * math.cos(mid)
        s.y += ds * math.sin(mid)
        s.yaw = math.atan2(math.sin(s.yaw + dyaw), math.cos(s.yaw + dyaw))
        s.v, s.w = (ds / dt, dyaw / dt) if dt > 0 else (0.0, 0.0)
        return s
