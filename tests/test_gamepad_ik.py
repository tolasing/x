import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from gamepad_ik import (  # noqa: E402
    GamepadCommand,
    apply_deadzone,
    damped_least_squares_step,
    quat_error_rotvec,
    quat_from_rotvec,
    quat_mul,
)


def test_deadzone_is_zero_and_continuous_after_threshold():
    assert apply_deadzone(0.1, 0.12) == 0.0
    assert np.isclose(apply_deadzone(1.0, 0.12), 1.0)
    assert np.isclose(apply_deadzone(-0.56, 0.12), -(0.56 - 0.12) / 0.88)


def test_quaternion_rotation_round_trip():
    rotation_vector = np.array([0.2, -0.1, 0.3])
    quaternion = quat_from_rotvec(rotation_vector)
    assert np.allclose(quat_error_rotvec(quaternion, [1.0, 0.0, 0.0, 0.0]), rotation_vector)
    assert np.allclose(quat_mul(quaternion, [1.0, 0.0, 0.0, 0.0]), quaternion)


def test_damped_solver_returns_bounded_finite_joint_step():
    jacobian = np.zeros((6, 6), dtype=np.float64)
    jacobian[:3, :3] = np.eye(3)
    jacobian[3:, 3:] = np.eye(3)
    delta = damped_least_squares_step(jacobian, np.ones(6), damping=0.01, max_step=0.04)
    assert delta.shape == (6,)
    assert np.isfinite(delta).all()
    assert np.allclose(delta, 0.04)


def test_gamepad_command_maps_translation_and_rotation_axes():
    command = GamepadCommand(left_up=1.0, right_trigger=1.0, right_right=1.0)
    twist = command.twist(translation_speed=0.1, rotation_speed=0.5)
    assert np.allclose(twist, [0.1, 0.0, 0.1, 0.0, 0.0, 0.5])
