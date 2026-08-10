"""Pure math and input shaping for the reBot Cartesian gamepad controller.

The Isaac Sim entrypoint owns USD/physics and gamepad subscriptions.  Keeping
these operations side-effect free makes the safety limits and DLS solve easy
to test without starting Kit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def apply_deadzone(value: float, deadzone: float = 0.12) -> float:
    """Apply a normalized, continuous stick deadzone."""
    value = float(value)
    magnitude = abs(value)
    if magnitude <= deadzone:
        return 0.0
    return float(np.sign(value) * (magnitude - deadzone) / (1.0 - deadzone))


def quat_normalize(quaternion: np.ndarray) -> np.ndarray:
    """Normalize a wxyz quaternion and reject degenerate inputs."""
    quaternion = np.asarray(quaternion, dtype=np.float64)
    norm = np.linalg.norm(quaternion)
    if norm <= 1e-12 or not np.isfinite(norm):
        raise ValueError("Quaternion must have a finite, non-zero norm")
    return quaternion / norm


def quat_mul(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Multiply two wxyz quaternions."""
    w1, x1, y1, z1 = quat_normalize(first)
    w2, x2, y2, z2 = quat_normalize(second)
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_from_rotvec(rotation_vector: np.ndarray) -> np.ndarray:
    """Convert a world-frame rotation vector to a wxyz quaternion."""
    rotation_vector = np.asarray(rotation_vector, dtype=np.float64)
    angle = np.linalg.norm(rotation_vector)
    if angle <= 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    half_angle = 0.5 * angle
    return np.concatenate(([np.cos(half_angle)], rotation_vector / angle * np.sin(half_angle)))


def quat_error_rotvec(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Return the shortest world-frame rotation vector from current to target."""
    target = quat_normalize(target)
    current = quat_normalize(current)
    inverse_current = np.array([current[0], -current[1], -current[2], -current[3]])
    error = quat_mul(target, inverse_current)
    if error[0] < 0.0:
        error = -error
    vector_norm = np.linalg.norm(error[1:])
    if vector_norm <= 1e-12:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * np.arctan2(vector_norm, np.clip(error[0], -1.0, 1.0))
    return error[1:] / vector_norm * angle


def damped_least_squares_step(
    jacobian: np.ndarray,
    twist_error: np.ndarray,
    *,
    damping: float = 0.08,
    gain: float = 0.8,
    max_step: float = 0.04,
) -> np.ndarray:
    """Map a Cartesian pose error to a bounded joint step.

    ``jacobian`` is a world-frame ``(6, N)`` geometric Jacobian with linear
    rows first and angular rows second.  The damped solve remains finite near
    singular configurations and the per-joint bound prevents abrupt gamepad
    commands from destabilizing the contact simulation.
    """
    jacobian = np.asarray(jacobian, dtype=np.float64)
    twist_error = np.asarray(twist_error, dtype=np.float64)
    if jacobian.ndim != 2 or jacobian.shape[0] != 6:
        raise ValueError(f"Expected Jacobian shape (6, N), got {jacobian.shape}")
    if twist_error.shape != (6,):
        raise ValueError(f"Expected Cartesian error shape (6,), got {twist_error.shape}")
    if not np.isfinite(jacobian).all() or not np.isfinite(twist_error).all():
        raise ValueError("Jacobian and Cartesian error must be finite")
    if damping <= 0.0 or gain <= 0.0 or max_step <= 0.0:
        raise ValueError("damping, gain, and max_step must be positive")

    gram = jacobian @ jacobian.T + float(damping) ** 2 * np.eye(6)
    dq = jacobian.T @ np.linalg.solve(gram, float(gain) * twist_error)
    return np.clip(dq, -float(max_step), float(max_step))


@dataclass
class GamepadCommand:
    """Normalized command state consumed by the Isaac Sim controller."""

    left_up: float = 0.0
    left_down: float = 0.0
    left_left: float = 0.0
    left_right: float = 0.0
    right_up: float = 0.0
    right_down: float = 0.0
    right_left: float = 0.0
    right_right: float = 0.0
    left_trigger: float = 0.0
    right_trigger: float = 0.0
    left_shoulder: float = 0.0
    right_shoulder: float = 0.0
    open_pressed: bool = False
    close_pressed: bool = False
    reset_pressed: bool = False

    def twist(self, *, translation_speed: float, rotation_speed: float, deadzone: float = 0.12) -> np.ndarray:
        """Return a bounded Cartesian velocity in the fixed B601-base frame.

        The Isaac Sim entrypoint rotates this command through the robot base
        orientation before applying it to the world-frame Cartesian target.
        Keeping the raw command in base coordinates makes the gamepad
        directions independent of both the viewport camera and the kitchen
        scene's placement of the robot.
        """
        def axis(positive: float, negative: float) -> float:
            return apply_deadzone(float(positive) - float(negative), deadzone)

        return np.array(
            [
                translation_speed * axis(self.left_up, self.left_down),
                translation_speed * axis(self.left_right, self.left_left),
                translation_speed * axis(self.right_trigger, self.left_trigger),
                rotation_speed * axis(self.right_shoulder, self.left_shoulder),
                rotation_speed * axis(self.right_down, self.right_up),
                rotation_speed * axis(self.right_right, self.right_left),
            ],
            dtype=np.float64,
        )
