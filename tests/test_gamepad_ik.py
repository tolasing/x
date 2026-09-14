import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from gamepad_ik import (  # noqa: E402
    GamepadCommand,
    apply_deadzone,
    damped_least_squares_step,
    levenberg_marquardt_ik_step,
    local_frame_jacobian,
    quat_error_rotvec,
    quat_from_rotvec,
    quat_mul,
    se3_error_local,
    shift_jacobian_reference_point,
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


def test_lm_ik_step_converges_close_to_target_within_max_iters():
    jacobian = np.zeros((6, 6), dtype=np.float64)
    jacobian[:3, :3] = np.eye(3)
    jacobian[3:, 3:] = np.eye(3)
    target_position = np.array([0.05, -0.02, 0.03])
    target_orientation = quat_from_rotvec([0.0, 0.0, 0.1])
    q = levenberg_marquardt_ik_step(
        jacobian,
        current_position=np.zeros(3),
        current_orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        target_position=target_position,
        target_orientation=target_orientation,
        current_joints=np.zeros(6),
        joint_lower=np.full(6, -2.0),
        joint_upper=np.full(6, 2.0),
        damping=0.01,
        max_iters=20,
        convergence_threshold=1e-4,
    )
    assert q.shape == (6,)
    assert np.isfinite(q).all()
    # Identity-block Jacobian: the solved joints map directly back to the
    # achieved position/orientation, so this also checks real convergence.
    assert np.allclose(q[:3], target_position, atol=1e-3)
    assert np.allclose(q[3:], [0.0, 0.0, 0.1], atol=1e-3)


def test_lm_ik_step_clamps_to_joint_limits():
    jacobian = np.zeros((6, 6), dtype=np.float64)
    jacobian[:3, :3] = np.eye(3)
    jacobian[3:, 3:] = np.eye(3)
    q = levenberg_marquardt_ik_step(
        jacobian,
        current_position=np.zeros(3),
        current_orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        target_position=np.array([10.0, 0.0, 0.0]),
        target_orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        current_joints=np.zeros(6),
        joint_lower=np.full(6, -0.5),
        joint_upper=np.full(6, 0.5),
        max_iters=20,
    )
    assert np.isfinite(q).all()
    assert np.all(q <= 0.5 + 1e-9)
    assert np.all(q >= -0.5 - 1e-9)
    assert np.isclose(q[0], 0.5)


def test_lm_ik_step_leaves_joints_unchanged_when_already_at_target():
    jacobian = np.zeros((6, 6), dtype=np.float64)
    jacobian[:3, :3] = np.eye(3)
    jacobian[3:, 3:] = np.eye(3)
    current_position = np.array([0.2, 0.1, 0.05])
    current_orientation = quat_from_rotvec([0.1, -0.2, 0.3])
    current_joints = np.array([0.4, -0.1, 0.3, -0.5, 0.2, 0.05])
    q = levenberg_marquardt_ik_step(
        jacobian,
        current_position=current_position,
        current_orientation=current_orientation,
        target_position=current_position,
        target_orientation=current_orientation,
        current_joints=current_joints,
        joint_lower=np.full(6, -2.0),
        joint_upper=np.full(6, 2.0),
        convergence_threshold=1e-4,
    )
    assert np.allclose(q, current_joints)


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


def test_lm_ik_step_accepts_a_jacobian_with_more_joints_than_task_dimensions():
    # The Tikhonov term is added to `jacobian @ jacobian.T`, which is 6x6 no
    # matter how many joints there are. Sizing it from the joint count instead
    # only ever worked because every caller passed a 6-column arm Jacobian, and
    # a redundant arm (or a mis-sliced one) would have raised or solved wrongly.
    jacobian = np.zeros((6, 7), dtype=np.float64)
    jacobian[:3, :3] = np.eye(3)
    jacobian[3:, 3:6] = np.eye(3)
    jacobian[0, 6] = 1.0
    solved = levenberg_marquardt_ik_step(
        jacobian,
        current_position=np.zeros(3),
        current_orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        target_position=np.array([0.05, -0.02, 0.03]),
        target_orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        current_joints=np.zeros(7),
        joint_lower=np.full(7, -1.0),
        joint_upper=np.full(7, 1.0),
    )
    assert solved.shape == (7,)
    assert np.isfinite(solved).all()
    reached = jacobian @ solved
    assert np.allclose(reached[:3], [0.05, -0.02, 0.03], atol=1e-3)


def test_shift_jacobian_reference_point_adds_the_lever_arm_term():
    # A column that is pure rotation about Z with no linear velocity at the
    # reference point must gain v = omega x r once the reference point moves.
    jacobian = np.zeros((6, 1))
    jacobian[3:, 0] = [0.0, 0.0, 1.0]
    shifted = shift_jacobian_reference_point(jacobian, [1.0, 0.0, 0.0])
    assert np.allclose(shifted[:3, 0], [0.0, 1.0, 0.0])
    # Angular rows are untouched: every point on a rigid body shares omega.
    assert np.allclose(shifted[3:, 0], [0.0, 0.0, 1.0])
    # A zero offset is an exact no-op.
    assert np.allclose(shift_jacobian_reference_point(jacobian, np.zeros(3)), jacobian)


def test_shift_jacobian_reference_point_matches_the_measured_b601_offset():
    # The real case: gripper_link's COM sits 0.114 m inboard of the link origin,
    # so the raw PhysX Jacobian behaves as a point 0.146 m from the base instead
    # of the true 0.260 m. Rotating about base Z at 0.06 rad, that is the
    # difference between 0.00876 m and the measured 0.0156 m of tool motion.
    jacobian = np.zeros((6, 1))
    jacobian[:3, 0] = [0.0, -0.146, 0.0]
    jacobian[3:, 0] = [0.0, 0.0, -1.0]
    shifted = shift_jacobian_reference_point(jacobian, [0.114, 0.0, 0.0])
    assert np.isclose(shifted[1, 0], -0.260, atol=1e-6)
    assert np.isclose(shifted[1, 0] * 0.06, -0.0156, atol=1e-4)


def test_lm_ik_does_not_credit_itself_with_motion_a_clamped_joint_never_made():
    # Two joints driving the SAME axis, with the first frozen at its limits.
    # The free joint must supply the whole 0.1 m. Crediting the raw solve would
    # let the solver believe the frozen joint contributed half, stop early, and
    # leave the free joint at 0.05 -- half the commanded motion, which is the
    # shape of the B601's real complaint (joint2/joint3 both cap at 0).
    jacobian = np.zeros((6, 2))
    jacobian[0, 0] = 1.0
    jacobian[0, 1] = 1.0
    solved = levenberg_marquardt_ik_step(
        jacobian,
        current_position=np.zeros(3),
        current_orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        target_position=np.array([0.1, 0.0, 0.0]),
        target_orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        current_joints=np.zeros(2),
        joint_lower=np.array([0.0, -10.0]),
        joint_upper=np.array([0.0, 10.0]),
        max_iters=60,
        convergence_threshold=1e-6,
    )
    assert np.isclose(solved[0], 0.0)
    assert np.isclose(solved[1], 0.1, atol=1e-3), f"free joint stopped short at {solved[1]:.4f}"

