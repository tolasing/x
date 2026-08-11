import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from gamepad_ik import (  # noqa: E402
    GamepadCommand,
    apply_deadzone,
    damped_least_squares_step,
    local_frame_jacobian,
    quat_error_rotvec,
    quat_from_rotvec,
    quat_mul,
    quat_to_rotvec,
    se3_error_local,
)
from vr_teleop_math import (  # noqa: E402
    gripper_from_trigger,
    make_calibration,
    quaternion_to_rotation,
    target_from_controller,
    tracking_is_fresh,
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


def test_local_jacobian_rotates_world_rows_into_end_effector_frame():
    angle = np.pi / 2.0
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]]
    )
    world = np.zeros((6, 1))
    world[:3, 0] = [1.0, 0.0, 0.0]
    world[3:, 0] = [0.0, 1.0, 0.0]
    local = local_frame_jacobian(world, rotation)
    assert np.allclose(local[:3, 0], [0.0, -1.0, 0.0])
    assert np.allclose(local[3:, 0], [1.0, 0.0, 0.0])


def test_se3_error_local_matches_body_translation_and_rotation():
    current = quat_from_rotvec([0.0, 0.0, np.pi / 2.0])
    target = quat_mul(current, quat_from_rotvec([0.0, 0.2, 0.0]))
    error = se3_error_local([0.0, 0.0, 0.0], current, [0.1, 0.0, 0.0], target)
    assert np.allclose(error[:3], [0.0, -0.1, 0.0], atol=1e-8)
    assert np.allclose(error[3:], [0.0, 0.2, 0.0], atol=1e-8)


def test_gamepad_command_maps_translation_and_rotation_axes():
    command = GamepadCommand(left_up=1.0, right_trigger=1.0, right_right=1.0)
    twist = command.twist(translation_speed=0.1, rotation_speed=0.5)
    assert np.allclose(twist, [0.1, 0.0, 0.1, 0.0, 0.0, 0.5])


def test_vr_calibration_maps_translation_in_fixed_base_frame():
    calibration = make_calibration(
        controller_position=[1.0, 2.0, 3.0],
        controller_orientation=[1.0, 0.0, 0.0, 0.0],
        eef_position=[0.2, 0.3, 0.4],
        eef_orientation=[1.0, 0.0, 0.0, 0.0],
        base_rotation=quaternion_to_rotation(quat_from_rotvec([0.0, 0.0, np.pi / 2.0])),
    )
    target, orientation = target_from_controller(
        calibration,
        controller_position=[1.0, 3.0, 3.0],
        controller_orientation=[1.0, 0.0, 0.0, 0.0],
        workspace_radius=2.0,
    )
    # The one-unit world Y displacement is one unit in the rotated base frame
    # and maps back to the same fixed world displacement.
    assert np.allclose(target, [0.2, 1.3, 0.4])
    assert np.allclose(orientation, [1.0, 0.0, 0.0, 0.0])


def test_vr_orientation_is_composed_in_calibrated_eef_local_frame():
    calibration = make_calibration(
        controller_position=[0.0, 0.0, 0.0],
        controller_orientation=[1.0, 0.0, 0.0, 0.0],
        eef_position=[0.0, 0.0, 0.0],
        eef_orientation=quat_from_rotvec([0.0, 0.0, np.pi / 2.0]),
        base_rotation=np.eye(3),
    )
    _, orientation = target_from_controller(
        calibration,
        [0.0, 0.0, 0.0],
        quat_from_rotvec([0.2, 0.0, 0.0]),
    )
    assert np.allclose(
        quat_to_rotvec(orientation),
        quat_to_rotvec(quat_mul(calibration.eef_orientation, quat_from_rotvec([0.2, 0.0, 0.0]))),
    )


def test_vr_trigger_and_stale_tracking_safety():
    assert np.isclose(gripper_from_trigger(0.0), 0.045)
    assert np.isclose(gripper_from_trigger(1.0), 0.008)
    assert np.isclose(gripper_from_trigger(0.5), 0.0265)
    assert tracking_is_fresh(10.0, 10.05, 0.1)
    assert not tracking_is_fresh(10.0, 10.11, 0.1)
    assert not tracking_is_fresh(None, 10.0, 0.1)
