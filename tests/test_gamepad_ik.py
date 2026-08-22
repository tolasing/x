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
from overhang_rail import MOUNT_FLIP_QUAT_WXYZ, OverhangConfig  # noqa: E402
from vr_teleop_math import (  # noqa: E402
    OPENXR_TO_BASE_ROTATION,
    apply_pose_deadbands,
    compute_xr_anchor,
    controller_pose_to_root,
    decoupled_pose_error,
    euler_zyx_from_quaternion,
    franka_full_orientation_target,
    franka_yaw_target_orientation,
    gamepad_virtual_hand_axes,
    gripper_from_trigger,
    integrate_rail_target,
    integrate_virtual_hand,
    integrate_virtual_wrist,
    leash_target_to_reach,
    make_calibration,
    openxr_pose_to_base,
    parse_export_env,
    pose_in_root_frame,
    quaternion_from_euler_zyx,
    quaternion_to_rotation,
    root_frame_jacobian,
    select_valid_grip_pose,
    target_from_controller,
    tracking_is_fresh,
    update_clutch_state,
    xyzw_to_wxyz,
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


def test_vr_calibration_maps_translation_in_fixed_base_frame():
    calibration = make_calibration(
        controller_position=[1.0, 2.0, 3.0],
        controller_orientation=[1.0, 0.0, 0.0, 0.0],
        eef_position=[0.2, 0.3, 0.4],
        eef_orientation=[1.0, 0.0, 0.0, 0.0],
    )
    target, orientation, yaw_delta = target_from_controller(
        calibration,
        controller_position=[2.0, 2.0, 3.0],
        controller_orientation=[1.0, 0.0, 0.0, 0.0],
        workspace_radius=2.0,
    )
    # The target remains in B601 base coordinates. Camera, XR-anchor, and
    # robot-world rotations are not involved in the command path.
    assert np.allclose(target, [1.2, 0.3, 0.4])
    assert np.allclose(orientation, [1.0, 0.0, 0.0, 0.0])
    assert yaw_delta == 0.0


def test_openxr_displacements_map_to_documented_b601_axis_signs():
    identity_xyzw = [0.0, 0.0, 0.0, 1.0]
    forward, _ = openxr_pose_to_base([0.0, 0.0, -1.0], identity_xyzw)
    left, _ = openxr_pose_to_base([-1.0, 0.0, 0.0], identity_xyzw)
    up, _ = openxr_pose_to_base([0.0, 1.0, 0.0], identity_xyzw)
    assert np.allclose(forward, [1.0, 0.0, 0.0])
    assert np.allclose(left, [0.0, 1.0, 0.0])
    assert np.allclose(up, [0.0, 0.0, 1.0])


def test_vr_uses_valid_grip_pose_and_never_falls_back_to_aim():
    class Pose:
        def __init__(self, valid):
            self.is_valid = valid

    class Controller:
        aim_pose = Pose(True)
        grip_pose = Pose(True)

    controller = Controller()
    assert select_valid_grip_pose(controller) is controller.grip_pose
    controller.grip_pose.is_valid = False
    assert select_valid_grip_pose(controller) is None


def test_xr_head_calibration_places_eye_exactly_and_faces_front_right_view_at_robot():
    raw_head_position = np.array([0.15, 1.62, -0.10])
    raw_head_orientation = np.array([0.0, 0.0, 0.0, 1.0])
    desired_eye = np.array([0.70, 0.70, 0.50])
    look_at = np.array([0.00, 0.00, 0.25])
    anchor_position, anchor_orientation = compute_xr_anchor(
        raw_head_position,
        raw_head_orientation,
        desired_eye,
        look_at,
    )
    anchor_rotation = quaternion_to_rotation(xyzw_to_wxyz(anchor_orientation))
    actual_eye = anchor_position + anchor_rotation @ OPENXR_TO_BASE_ROTATION @ raw_head_position
    actual_forward = (
        anchor_rotation
        @ OPENXR_TO_BASE_ROTATION
        @ quaternion_to_rotation(xyzw_to_wxyz(raw_head_orientation))
        @ np.array([0.0, 0.0, -1.0])
    )
    expected_forward_xy = (look_at - desired_eye)[:2]
    assert np.allclose(actual_eye, desired_eye, atol=1e-10)
    assert np.allclose(
        actual_forward[:2] / np.linalg.norm(actual_forward[:2]),
        expected_forward_xy / np.linalg.norm(expected_forward_xy),
        atol=1e-10,
    )
    # The anchor quaternion is yaw-only: no world roll or pitch can be added.
    assert np.allclose(anchor_orientation[:2], [0.0, 0.0], atol=1e-12)


def test_franka_yaw_calibration_has_no_jump_and_preserves_roll_pitch():
    initial_eef = quaternion_from_euler_zyx(0.4, -0.25, 0.3)
    initial_grip = quaternion_from_euler_zyx(-0.7, 0.2, -0.1)
    calibration = make_calibration(
        controller_position=[0.0, 0.0, 0.0],
        controller_orientation=initial_grip,
        eef_position=[0.0, 0.0, 0.0],
        eef_orientation=initial_eef,
    )
    orientation, yaw_delta = franka_yaw_target_orientation(calibration, initial_grip)
    assert np.allclose(orientation, initial_eef)
    assert yaw_delta == 0.0


def test_franka_mode_discards_controller_roll_and_pitch_but_keeps_yaw():
    initial_eef = quaternion_from_euler_zyx(0.45, -0.30, 0.25)
    initial_grip = quaternion_from_euler_zyx(-0.65, 0.35, -0.20)
    calibration = make_calibration(
        controller_position=[0.0, 0.0, 0.0],
        controller_orientation=initial_grip,
        eef_position=[0.0, 0.0, 0.0],
        eef_orientation=initial_eef,
    )

    def controller_after(world_delta_rotvec):
        return quat_mul(quat_from_rotvec(world_delta_rotvec), initial_grip)

    # Pure world-frame controller roll/pitch since calibration must not
    # move yaw or the target orientation; pure world-frame yaw must shift
    # the target yaw by exactly that amount while holding roll/pitch fixed.
    roll_target, roll_yaw_delta = franka_yaw_target_orientation(
        calibration, controller_after([0.35, 0.0, 0.0])
    )
    pitch_target, pitch_yaw_delta = franka_yaw_target_orientation(
        calibration, controller_after([0.0, 0.35, 0.0])
    )
    yaw_target, yaw_delta = franka_yaw_target_orientation(
        calibration, controller_after([0.0, 0.0, 0.2])
    )
    assert np.allclose(roll_target, calibration.eef_orientation)
    assert np.allclose(pitch_target, calibration.eef_orientation)
    assert np.isclose(roll_yaw_delta, 0.0)
    assert np.isclose(pitch_yaw_delta, 0.0)
    target_yaw, target_pitch, target_roll = euler_zyx_from_quaternion(yaw_target)
    initial_yaw, initial_pitch, initial_roll = euler_zyx_from_quaternion(calibration.eef_orientation)
    assert np.isclose(yaw_delta, 0.2)
    assert np.isclose(target_yaw, initial_yaw + 0.2)
    assert np.isclose(target_pitch, initial_pitch)
    assert np.isclose(target_roll, initial_roll)


def test_franka_mode_yaw_not_contaminated_by_incidental_roll_at_steep_calibrated_pitch():
    # Regression test for a real bug: yaw used to be extracted by decomposing
    # the absolute aligned/EEF orientations into ZYX Euler angles and
    # subtracting, which only isolates a clean yaw when the calibrated EEF
    # pitch is zero. A real wrist gesture always carries a little incidental
    # roll; at a steep calibrated EEF pitch (e.g. a gripper reaching down at
    # an angle) that incidental roll used to leak into the extracted yaw and
    # get amplified several-fold (10 degrees of intended yaw plus 5 degrees
    # of incidental roll at an 80 degree calibrated pitch used to extract as
    # ~36 degrees of "yaw"), driving the arm through a large, unintended
    # rotation instead of a clean wrist turn.
    initial_eef = quaternion_from_euler_zyx(0.0, np.radians(80.0), 0.0)
    initial_grip = quaternion_from_euler_zyx(0.3, -0.2, 0.1)
    calibration = make_calibration(
        controller_position=[0.0, 0.0, 0.0],
        controller_orientation=initial_grip,
        eef_position=[0.0, 0.0, 0.0],
        eef_orientation=initial_eef,
    )
    intended_yaw = np.radians(10.0)
    incidental_roll = np.radians(5.0)
    delta = quat_mul(quat_from_rotvec([0.0, 0.0, intended_yaw]), quat_from_rotvec([incidental_roll, 0.0, 0.0]))
    controller_orientation = quat_mul(delta, initial_grip)
    _, yaw_delta = franka_yaw_target_orientation(calibration, controller_orientation)
    assert np.isclose(yaw_delta, intended_yaw, atol=1e-9)


def test_full_orientation_target_applies_the_whole_controller_delta():
    initial_eef = quaternion_from_euler_zyx(0.45, -0.30, 0.25)
    initial_grip = quaternion_from_euler_zyx(-0.65, 0.35, -0.20)
    calibration = make_calibration(
        controller_position=[0.0, 0.0, 0.0],
        controller_orientation=initial_grip,
        eef_position=[0.0, 0.0, 0.0],
        eef_orientation=initial_eef,
    )
    # A combined roll+pitch+yaw delta since calibration, unlike the yaw-only
    # tests above, should show up in full on the target -- that is the whole
    # point of full-orientation mode.
    world_delta = quat_mul(
        quat_mul(quat_from_rotvec([0.0, 0.0, 0.2]), quat_from_rotvec([0.0, -0.15, 0.0])),
        quat_from_rotvec([0.1, 0.0, 0.0]),
    )
    controller_orientation = quat_mul(world_delta, initial_grip)
    target_orientation, applied_angle = franka_full_orientation_target(calibration, controller_orientation)
    expected_target = quat_mul(world_delta, initial_eef)
    assert np.allclose(target_orientation, expected_target)
    assert applied_angle > 0.0
    assert not np.allclose(target_orientation, initial_eef)


def test_full_orientation_target_zero_delta_leaves_target_unchanged():
    initial_eef = quaternion_from_euler_zyx(0.1, -0.2, 0.3)
    initial_grip = quaternion_from_euler_zyx(-0.4, 0.5, -0.1)
    calibration = make_calibration(
        controller_position=[0.0, 0.0, 0.0],
        controller_orientation=initial_grip,
        eef_position=[0.0, 0.0, 0.0],
        eef_orientation=initial_eef,
    )
    target_orientation, applied_angle = franka_full_orientation_target(calibration, initial_grip)
    assert np.allclose(target_orientation, initial_eef)
    assert applied_angle == 0.0


def test_full_orientation_target_respects_deadband_and_scale():
    initial_eef = np.array([1.0, 0.0, 0.0, 0.0])
    initial_grip = np.array([1.0, 0.0, 0.0, 0.0])
    calibration = make_calibration(
        controller_position=[0.0, 0.0, 0.0],
        controller_orientation=initial_grip,
        eef_position=[0.0, 0.0, 0.0],
        eef_orientation=initial_eef,
    )
    small_delta = quat_from_rotvec([0.0, np.radians(0.2), 0.0])
    controller_orientation = quat_mul(small_delta, initial_grip)
    _, below_deadband = franka_full_orientation_target(
        calibration, controller_orientation, rotation_deadband=np.radians(0.5)
    )
    assert below_deadband == 0.0

    big_delta = quat_from_rotvec([0.0, 0.0, np.radians(20.0)])
    controller_orientation = quat_mul(big_delta, initial_grip)
    _, scaled = franka_full_orientation_target(calibration, controller_orientation, rotation_scale=0.5)
    assert np.isclose(scaled, np.radians(10.0))


def test_target_from_controller_full_orientation_flag_tracks_roll_and_pitch():
    initial_eef = quaternion_from_euler_zyx(0.2, 0.1, -0.1)
    initial_grip = quaternion_from_euler_zyx(-0.3, 0.2, 0.05)
    calibration = make_calibration(
        controller_position=[0.0, 0.0, 0.0],
        controller_orientation=initial_grip,
        eef_position=[0.2, 0.0, 0.3],
        eef_orientation=initial_eef,
    )
    roll_only_delta = quat_from_rotvec([np.radians(15.0), 0.0, 0.0])
    controller_orientation = quat_mul(roll_only_delta, initial_grip)

    _, yaw_only_orientation, yaw_only_delta = target_from_controller(
        calibration, [0.0, 0.0, 0.0], controller_orientation
    )
    assert np.allclose(yaw_only_orientation, initial_eef)
    assert yaw_only_delta == 0.0

    _, full_orientation, full_delta = target_from_controller(
        calibration, [0.0, 0.0, 0.0], controller_orientation, full_orientation=True
    )
    assert not np.allclose(full_orientation, initial_eef)
    assert full_delta > 0.0


def test_root_frame_pose_and_jacobian_rotate_world_quantities_once():
    base_orientation = quat_from_rotvec([0.0, 0.0, np.pi / 2.0])
    base_rotation = quaternion_to_rotation(base_orientation)
    position_b, orientation_b = pose_in_root_frame(
        [1.0, 2.0, 0.0],
        base_orientation,
        [1.0, 3.0, 0.0],
        base_orientation,
    )
    assert np.allclose(position_b, [1.0, 0.0, 0.0])
    assert np.allclose(orientation_b, [1.0, 0.0, 0.0, 0.0])

    world_jacobian = np.zeros((6, 1))
    world_jacobian[:3, 0] = [0.0, 1.0, 0.0]
    world_jacobian[3:, 0] = [-1.0, 0.0, 0.0]
    jacobian_b = root_frame_jacobian(world_jacobian, base_rotation)
    assert np.allclose(jacobian_b[:3, 0], [1.0, 0.0, 0.0])
    assert np.allclose(jacobian_b[3:, 0], [0.0, 1.0, 0.0])


def test_decoupled_position_error_is_independent_of_orientation_error():
    current_position = np.array([0.1, -0.2, 0.3])
    target_position = np.array([0.1, -0.2, 0.31])
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    position_only = decoupled_pose_error(current_position, identity, target_position, identity)
    with_yaw = decoupled_pose_error(
        current_position,
        identity,
        target_position,
        quat_from_rotvec([0.0, 0.0, 1.2]),
    )
    assert np.allclose(position_only[:3], [0.0, 0.0, 0.01])
    assert np.allclose(with_yaw[:3], position_only[:3])
    assert np.linalg.norm(with_yaw[3:]) > 1.0


def test_base_frame_dls_predicts_positive_z_for_positive_z_error():
    jacobian = np.eye(6)
    error = decoupled_pose_error(
        np.zeros(3),
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.01],
        [1.0, 0.0, 0.0, 0.0],
    )
    delta = damped_least_squares_step(jacobian, error, damping=0.01, gain=1.0, max_step=0.035)
    assert (jacobian @ delta)[2] > 0.0


def test_vr_pose_deadbands_hold_the_calibrated_target():
    calibration = make_calibration(
        controller_position=[0.0, 0.0, 0.0],
        controller_orientation=[1.0, 0.0, 0.0, 0.0],
        eef_position=[0.2, 0.3, 0.4],
        eef_orientation=[1.0, 0.0, 0.0, 0.0],
    )
    target, orientation, yaw_delta = target_from_controller(
        calibration,
        [0.001, 0.0, 0.0],
        quat_from_rotvec([0.0, 0.0, np.deg2rad(0.25)]),
        translation_deadband=0.0015,
        rotation_deadband=np.deg2rad(0.5),
    )
    assert np.allclose(target, calibration.eef_position)
    assert np.allclose(orientation, calibration.eef_orientation)
    assert yaw_delta == 0.0

    # Jitter is also suppressed after the controller has moved far away from
    # its calibration origin.
    accepted_position = np.array([0.20, -0.10, 0.30])
    accepted_orientation = quat_from_rotvec([0.4, -0.2, 0.1])
    filtered_position, filtered_orientation = apply_pose_deadbands(
        accepted_position,
        accepted_orientation,
        accepted_position + [0.001, 0.0, 0.0],
        quat_mul(accepted_orientation, quat_from_rotvec([0.0, np.deg2rad(0.25), 0.0])),
        translation_deadband=0.0015,
        rotation_deadband=np.deg2rad(0.5),
    )
    assert np.allclose(filtered_position, accepted_position)
    assert np.allclose(filtered_orientation, accepted_orientation)


def test_vr_clutch_hysteresis_and_tracking_loss_safety():
    assert update_clutch_state(False, 0.54) is False
    assert update_clutch_state(False, 0.55) is True
    assert update_clutch_state(True, 0.50) is True
    assert update_clutch_state(True, 0.45) is False
    # Stale tracking opens the clutch even if squeeze would otherwise engage.
    assert not tracking_is_fresh(10.0, 10.30, 0.25)
    assert update_clutch_state(True, 1.0, tracking_valid=False) is False


def test_vr_reengagement_rebase_has_no_target_jump():
    controller_position = np.array([0.4, -0.2, 1.1])
    controller_orientation = quat_from_rotvec([0.2, -0.1, 0.3])
    measured_eef_position = np.array([0.25, 0.05, 0.31])
    measured_eef_orientation = quat_from_rotvec([-0.3, 0.1, 0.2])
    calibration = make_calibration(
        controller_position,
        controller_orientation,
        measured_eef_position,
        measured_eef_orientation,
    )
    target, orientation, yaw_delta = target_from_controller(
        calibration,
        controller_position,
        controller_orientation,
    )
    assert np.allclose(target, measured_eef_position)
    assert np.allclose(orientation, measured_eef_orientation)
    assert yaw_delta == 0.0


def test_vr_trigger_and_stale_tracking_safety():
    assert np.isclose(gripper_from_trigger(0.0), 0.07)
    assert np.isclose(gripper_from_trigger(1.0), 0.002)
    assert np.isclose(gripper_from_trigger(0.5), 0.036)
    assert tracking_is_fresh(10.0, 10.05, 0.1)
    assert not tracking_is_fresh(10.0, 10.11, 0.1)
    assert not tracking_is_fresh(None, 10.0, 0.1)


def test_cloudxr_export_env_parser_handles_shell_quoted_values():
    values = parse_export_env(
        "# generated by Isaac Teleop\n"
        "export XR_RUNTIME_JSON='/tmp/cloud xr/openxr_cloudxr.json'\n"
        "export NV_CXR_RUNTIME_DIR=/tmp/cloudxr/run\n"
    )
    assert values == {
        "XR_RUNTIME_JSON": "/tmp/cloud xr/openxr_cloudxr.json",
        "NV_CXR_RUNTIME_DIR": "/tmp/cloudxr/run",
    }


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


def test_controller_pose_to_root_is_a_no_op_for_an_unrotated_mount():
    position = np.array([0.1, -0.2, 0.3])
    orientation = quat_from_rotvec([0.0, 0.0, 0.4])
    mapped_position, mapped_orientation = controller_pose_to_root(
        position, orientation, [1.0, 0.0, 0.0, 0.0]
    )
    assert np.allclose(mapped_position, position)
    assert np.allclose(mapped_orientation, orientation)


def test_controller_pose_to_root_keeps_up_meaning_up_on_an_inverted_mount():
    # The gantry hangs the B601 upside down, so the root's own +Z points at
    # world -Z. Physical "up" must still command the EEF upward in world terms,
    # which in root coordinates means a *negative* Z component.
    up_in_root, _ = controller_pose_to_root(
        [0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0], MOUNT_FLIP_QUAT_WXYZ
    )
    assert np.allclose(up_in_root, [0.0, 0.0, -1.0])
    # +X (physical forward) survives a 180-degree flip about X; +Y mirrors.
    forward_in_root, _ = controller_pose_to_root(
        [1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], MOUNT_FLIP_QUAT_WXYZ
    )
    left_in_root, _ = controller_pose_to_root(
        [0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0], MOUNT_FLIP_QUAT_WXYZ
    )
    assert np.allclose(forward_in_root, [1.0, 0.0, 0.0])
    assert np.allclose(left_in_root, [0.0, -1.0, 0.0])


def test_inverted_mount_calibration_moves_the_eef_up_for_an_upward_controller():
    # End to end through the real calibration path: convert both the calibration
    # snapshot and the moved pose, and confirm the resulting root-frame target
    # is one that raises the EEF in world terms.
    calibration_position, calibration_orientation = controller_pose_to_root(
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], MOUNT_FLIP_QUAT_WXYZ
    )
    calibration = make_calibration(
        controller_position=calibration_position,
        controller_orientation=calibration_orientation,
        eef_position=[0.3, 0.0, 0.2],
        eef_orientation=[1.0, 0.0, 0.0, 0.0],
    )
    moved_position, moved_orientation = controller_pose_to_root(
        [0.0, 0.0, 0.05], [1.0, 0.0, 0.0, 0.0], MOUNT_FLIP_QUAT_WXYZ
    )
    target, _, _ = target_from_controller(calibration, moved_position, moved_orientation)
    # Root -Z is world +Z under the flip, so the target must descend in root Z.
    assert np.isclose(target[2], 0.15)


def test_rail_target_integrates_velocity_and_respects_deadzone_and_limits():
    assert integrate_rail_target(0.0, 0.1, dt=0.1, max_speed=1.0, deadzone=0.15, lower=-1.0, upper=1.0) == 0.0
    # apply_deadzone rescales the live region, so 0.575 of full deflection is
    # half speed rather than 0.575 of it.
    assert np.isclose(
        integrate_rail_target(0.0, 0.575, dt=0.1, max_speed=1.0, deadzone=0.15, lower=-1.0, upper=1.0),
        0.05,
    )
    assert np.isclose(
        integrate_rail_target(0.2, -1.0, dt=0.1, max_speed=1.0, deadzone=0.15, lower=-1.0, upper=1.0),
        0.1,
    )
    # Clamps at both travel limits instead of accumulating past them.
    assert integrate_rail_target(0.98, 1.0, dt=1.0, max_speed=1.0, deadzone=0.15, lower=-1.0, upper=1.0) == 1.0
    assert integrate_rail_target(-0.98, -1.0, dt=1.0, max_speed=1.0, deadzone=0.15, lower=-1.0, upper=1.0) == -1.0


def test_rail_target_holds_position_when_the_stick_is_centred():
    held = 0.42
    for _ in range(20):
        held = integrate_rail_target(held, 0.0, dt=0.016, max_speed=0.25, deadzone=0.15, lower=-1.25, upper=1.25)
    assert held == 0.42


def test_overhang_config_rejects_geometry_that_would_not_physically_work():
    # Default configuration must satisfy its own invariants.
    config = OverhangConfig()
    assert config.beam_z > config.mount_z
    assert config.post_height > config.beam_z
    assert np.isclose(config.bracket_length, config.rail_x - config.post_x)

    with pytest.raises(ValueError, match="clearance to the posts"):
        OverhangConfig(travel=1.45)
    with pytest.raises(ValueError, match="below the countertop"):
        OverhangConfig(mount_z=0.9)
    with pytest.raises(ValueError, match="inside the counter"):
        OverhangConfig(post_x=0.0)
    with pytest.raises(ValueError, match="slide speed must be positive"):
        OverhangConfig(max_speed=0.0)


def _hand(position=(0.0, 0.0, 0.0), **kwargs):
    defaults = {"linear_axes": np.zeros(3), "dt": 0.1, "linear_speed": 1.0, "workspace_radius": 0.45}
    defaults.update(kwargs)
    return integrate_virtual_hand(np.asarray(position, dtype=float), **defaults)


def _wrist(rpy=(0.0, 0.0, 0.0), **kwargs):
    defaults = {"angular_axes": np.zeros(3), "dt": 0.1, "angular_speed": 1.0}
    defaults.update(kwargs)
    return integrate_virtual_wrist(np.asarray(rpy, dtype=float), **defaults)


def test_virtual_hand_integrates_held_axes_along_documented_base_axes():
    # W/S is base X, A/D is base Y, R/F is base Z -- the same axes the OpenXR
    # path produces, so the keyboard driver needs no separate frame handling.
    forward = _hand(linear_axes=[1.0, 0.0, 0.0])
    left = _hand(linear_axes=[0.0, 1.0, 0.0])
    up = _hand(linear_axes=[0.0, 0.0, 1.0])
    assert np.allclose(forward, [0.1, 0.0, 0.0])
    assert np.allclose(left, [0.0, 0.1, 0.0])
    assert np.allclose(up, [0.0, 0.0, 0.1])
    # Opposed keys held together cancel rather than fighting.
    both = _hand(linear_axes=[1.0 - 1.0, 0.0, 0.0])
    assert np.allclose(both, np.zeros(3))


def test_virtual_hand_holds_position_when_no_key_is_held():
    held = np.array([0.2, -0.1, 0.05])
    for _ in range(50):
        held = _hand(position=held)
    assert np.allclose(held, [0.2, -0.1, 0.05])


def test_virtual_hand_clamps_to_the_workspace_radius_without_winding_up():
    # Without the clamp the hand keeps integrating past the bound that
    # target_from_controller enforces, and the operator has to unwind that
    # invisible slack before the arm moves again.
    position = np.zeros(3)
    for _ in range(200):
        position = _hand(position=position, linear_axes=[1.0, 0.0, 0.0], workspace_radius=0.45)
    assert np.isclose(position[0], 0.45)
    # One step back off the limit must move immediately, not after a delay.
    backed_off = _hand(position=position, linear_axes=[-1.0, 0.0, 0.0], workspace_radius=0.45)
    assert np.isclose(backed_off[0], 0.35)


def test_virtual_wrist_accumulates_without_wrapping():
    # Angles are consumed as a delta from the calibrated pose, so they must stay
    # continuous rather than wrapping into [-pi, pi].
    rpy = np.zeros(3)
    for _ in range(100):
        rpy = _wrist(rpy=rpy, angular_axes=[0.0, 0.0, 1.0], dt=0.1, angular_speed=1.0)
    assert np.isclose(rpy[2], 10.0)
    assert np.allclose(rpy[:2], 0.0)
    assert np.isclose(_wrist(rpy=rpy, angular_axes=[0.0, 0.0, -1.0])[2], 9.9)


def test_virtual_wrist_drives_all_three_axes_independently():
    # The gamepad needs roll and pitch as well as yaw: a gantry tool that cannot
    # angle itself at the work is most of what "cannot control the EEF" meant.
    roll = _wrist(angular_axes=[1.0, 0.0, 0.0])
    pitch = _wrist(angular_axes=[0.0, 1.0, 0.0])
    assert np.allclose(roll, [0.1, 0.0, 0.0])
    assert np.allclose(pitch, [0.0, 0.1, 0.0])
    assert np.allclose(_wrist(rpy=[0.3, -0.2, 0.5]), [0.3, -0.2, 0.5])


def test_virtual_hand_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="dt cannot be negative"):
        _hand(dt=-0.1)
    with pytest.raises(ValueError, match="must be positive"):
        _hand(linear_speed=0.0)
    with pytest.raises(ValueError, match="workspace_radius must be positive"):
        _hand(workspace_radius=0.0)
    with pytest.raises(ValueError, match="shape"):
        _hand(position=(0.0, 0.0))
    with pytest.raises(ValueError, match="must be positive"):
        _wrist(angular_speed=0.0)


def test_gamepad_axes_match_the_existing_script_layout():
    # Left stick is base X/Y, triggers are base Z, right stick X is yaw --
    # the same layout scripts/rebot_gamepad_teleop.py already uses, so the two
    # entrypoints feel identical in the hand.
    forward, _ = gamepad_virtual_hand_axes(GamepadCommand(left_up=1.0))
    assert np.allclose(forward, [1.0, 0.0, 0.0])
    back, _ = gamepad_virtual_hand_axes(GamepadCommand(left_down=1.0))
    assert np.allclose(back, [-1.0, 0.0, 0.0])
    # Stick right is base +Y, inherited from the existing script even though the
    # documented convention calls +Y physically left.
    right, _ = gamepad_virtual_hand_axes(GamepadCommand(left_right=1.0))
    assert np.allclose(right, [0.0, 1.0, 0.0])
    up, _ = gamepad_virtual_hand_axes(GamepadCommand(right_trigger=1.0))
    assert np.allclose(up, [0.0, 0.0, 1.0])
    down, _ = gamepad_virtual_hand_axes(GamepadCommand(left_trigger=1.0))
    assert np.allclose(down, [0.0, 0.0, -1.0])
    _, yaw = gamepad_virtual_hand_axes(GamepadCommand(right_right=1.0))
    assert np.isclose(yaw[2], 1.0)
    _, yaw_back = gamepad_virtual_hand_axes(GamepadCommand(right_left=1.0))
    assert np.isclose(yaw_back[2], -1.0)


def test_gamepad_maps_all_three_rotation_axes():
    # Right stick alone cannot cover a 3-DOF wrist, so roll goes to the D-pad.
    _, pitch = gamepad_virtual_hand_axes(GamepadCommand(right_down=1.0))
    _, roll = gamepad_virtual_hand_axes(GamepadCommand(dpad_right=1.0))
    assert np.allclose(pitch, [0.0, 1.0, 0.0])
    assert np.allclose(roll, [1.0, 0.0, 0.0])
    _, none = gamepad_virtual_hand_axes(GamepadCommand())
    assert np.allclose(none, np.zeros(3))


def test_gamepad_axes_apply_the_deadzone_and_cancel_opposed_inputs():
    drift, _ = gamepad_virtual_hand_axes(GamepadCommand(left_up=0.1), deadzone=0.18)
    assert np.allclose(drift, np.zeros(3))
    # Opposed inputs cancel before the deadzone is applied, so a stick pushed
    # both ways (or both triggers held) is a hold, not a fight.
    both, _ = gamepad_virtual_hand_axes(GamepadCommand(right_trigger=1.0, left_trigger=1.0))
    assert np.allclose(both, np.zeros(3))


def test_gamepad_centred_sticks_hold_the_virtual_hand_still():
    # This is what makes "release to hold pose" work without a clutch button.
    linear_axes, angular_axes = gamepad_virtual_hand_axes(GamepadCommand())
    assert np.allclose(linear_axes, np.zeros(3))
    assert np.allclose(angular_axes, np.zeros(3))
    held = np.array([0.1, -0.2, 0.05])
    for _ in range(50):
        held = integrate_virtual_hand(
            held, linear_axes=linear_axes, dt=0.016, linear_speed=0.25, workspace_radius=0.45,
        )
    assert np.allclose(held, [0.1, -0.2, 0.05])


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


def test_leash_is_inert_while_the_arm_keeps_up():
    target = np.array([0.30, 0.0, 0.20])
    measured = np.array([0.26, 0.0, 0.19])
    leashed, correction = leash_target_to_reach(target, measured, max_lead=0.12)
    assert np.allclose(leashed, target)
    assert np.allclose(correction, np.zeros(3))


def test_leash_stops_a_velocity_target_running_away_from_the_arm():
    # Reproduces the measured failure: repeated stick input integrates an
    # absolute target that the arm cannot follow, so it walks off to the
    # workspace clamp while the arm sits at a singularity. The leash holds the
    # lead at max_lead no matter how long the operator keeps pushing.
    measured = np.array([0.26, 0.0, 0.19])
    target = measured.copy()
    for _ in range(400):
        target = target + np.array([0.004, 0.0, 0.0])          # stick held
        target, correction = leash_target_to_reach(target, measured, max_lead=0.12)
        target = target + correction * 0.0                      # driver unwinds separately
    assert np.isclose(np.linalg.norm(target - measured), 0.12, atol=1e-9)
    # Without the leash this same loop reaches 1.6 m of lead.
    assert np.linalg.norm(target - measured) < 0.13


def test_leash_correction_is_what_the_driver_must_unwind():
    measured = np.zeros(3)
    target = np.array([0.5, 0.0, 0.0])
    leashed, correction = leash_target_to_reach(target, measured, max_lead=0.12)
    assert np.allclose(leashed, [0.12, 0.0, 0.0])
    # Applying the correction to the original target reproduces the leashed one,
    # which is exactly how the driver keeps its virtual hand from winding up.
    assert np.allclose(target + correction, leashed)


def test_leash_rejects_a_non_positive_limit():
    with pytest.raises(ValueError, match="max_lead must be positive"):
        leash_target_to_reach(np.zeros(3), np.zeros(3), max_lead=0.0)
