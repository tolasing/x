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


def quat_to_rotvec(quaternion: np.ndarray) -> np.ndarray:
    """Convert a normalized wxyz quaternion to its shortest rotation vector."""
    quaternion = quat_normalize(quaternion)
    if quaternion[0] < 0.0:
        quaternion = -quaternion
    vector_norm = np.linalg.norm(quaternion[1:])
    if vector_norm <= 1e-12:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * np.arctan2(vector_norm, np.clip(quaternion[0], -1.0, 1.0))
    return quaternion[1:] / vector_norm * angle


def _skew(vector: np.ndarray) -> np.ndarray:
    """Return the 3x3 skew matrix for a 3-vector."""
    x, y, z = np.asarray(vector, dtype=np.float64)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def shift_jacobian_reference_point(jacobian: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Move a geometric Jacobian's reference point by ``offset``.

    PhysX reports an articulation Jacobian about each link's **centre of mass**,
    while this project targets and measures the link **origin**. On the B601 the
    gripper_link COM sits 0.114 m inboard of the link origin, so an uncorrected
    Jacobian describes a point partway up the wrist: commands land short and the
    arm reconfigures around a tool frame that is not the tool.

    With ``r = p_new - p_old``, rigid-body kinematics give
    ``v_new = v_old + omega x r``, and ``omega x r = -skew(r) omega``, so the
    linear block picks up ``-skew(r)`` times the angular block. The angular block
    is unchanged: every point on a rigid body shares its angular velocity.
    """
    jacobian = np.asarray(jacobian, dtype=np.float64)
    if jacobian.ndim != 2 or jacobian.shape[0] != 6:
        raise ValueError(f"Expected Jacobian shape (6, N), got {jacobian.shape}")
    offset = np.asarray(offset, dtype=np.float64)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("Reference-point offset must be a finite vector with shape (3,)")
    shifted = jacobian.copy()
    shifted[:3] = jacobian[:3] - _skew(offset) @ jacobian[3:]
    return shifted


def local_frame_jacobian(world_jacobian: np.ndarray, current_rotation: np.ndarray) -> np.ndarray:
    """Express a world geometric Jacobian in the current end-effector frame.

    This is the ``pin.ReferenceFrame.LOCAL`` convention used by
    ``vectorBH6/reBotArm_control_py``: both the linear and angular rows are
    rotated by ``R_current.T`` while the joint columns are unchanged.
    """
    world_jacobian = np.asarray(world_jacobian, dtype=np.float64)
    current_rotation = np.asarray(current_rotation, dtype=np.float64)
    if world_jacobian.ndim != 2 or world_jacobian.shape[0] != 6:
        raise ValueError(f"Expected Jacobian shape (6, N), got {world_jacobian.shape}")
    if current_rotation.shape != (3, 3):
        raise ValueError(f"Expected rotation shape (3, 3), got {current_rotation.shape}")
    if not np.isfinite(world_jacobian).all() or not np.isfinite(current_rotation).all():
        raise ValueError("Jacobian and rotation must be finite")
    rotation_transpose = current_rotation.T
    return np.vstack((rotation_transpose @ world_jacobian[:3], rotation_transpose @ world_jacobian[3:]))


def se3_error_local(
    current_position: np.ndarray,
    current_orientation: np.ndarray,
    target_position: np.ndarray,
    target_orientation: np.ndarray,
) -> np.ndarray:
    """Return ``log6(T_current.inverse() * T_target)`` as ``[rho, phi]``.

    The result matches the LOCAL error used by the linked reBotArm controller.
    ``rho`` includes the inverse SO(3) left-Jacobian term, which matters when
    the target orientation is not close to identity.
    """
    current_position = np.asarray(current_position, dtype=np.float64)
    target_position = np.asarray(target_position, dtype=np.float64)
    if current_position.shape != (3,) or target_position.shape != (3,):
        raise ValueError("Positions must have shape (3,)")
    current_orientation = quat_normalize(current_orientation)
    target_orientation = quat_normalize(target_orientation)
    current_rotation = _quaternion_to_rotation(current_orientation)
    relative_orientation = quat_mul(
        np.array(
            [
                current_orientation[0],
                -current_orientation[1],
                -current_orientation[2],
                -current_orientation[3],
            ],
            dtype=np.float64,
        ),
        target_orientation,
    )
    phi = quat_to_rotvec(relative_orientation)
    theta = float(np.linalg.norm(phi))
    skew_phi = _skew(phi)
    skew_phi_sq = skew_phi @ skew_phi
    if theta < 1e-5:
        coefficient = 1.0 / 12.0 + theta * theta / 720.0
    else:
        half_theta = 0.5 * theta
        coefficient = (
            1.0 - half_theta * np.cos(half_theta) / np.sin(half_theta)
        ) / (theta * theta)
    inverse_left_jacobian = np.eye(3) - 0.5 * skew_phi + coefficient * skew_phi_sq
    translation_local = current_rotation.T @ (target_position - current_position)
    rho = inverse_left_jacobian @ translation_local
    return np.concatenate((rho, phi))


def _quaternion_to_rotation(quaternion: np.ndarray) -> np.ndarray:
    """Convert a wxyz quaternion to a 3x3 rotation matrix."""
    w, x, y, z = quat_normalize(quaternion)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def damped_least_squares_step(
    jacobian: np.ndarray,
    twist_error: np.ndarray,
    *,
    damping: float = 0.08,
    gain: float = 0.8,
    max_step: float = 0.04,
    adaptive_damping: bool = False,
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

    if adaptive_damping:
        # Same Levenberg-Marquardt scaling as the linked reBotArm solver:
        # lambda = damping * max(1, ||error|| * 10).
        regularization = float(damping) * max(1.0, float(np.linalg.norm(twist_error)) * 10.0)
    else:
        regularization = float(damping) ** 2
    gram = jacobian @ jacobian.T + regularization * np.eye(6)
    dq = jacobian.T @ np.linalg.solve(gram, float(gain) * twist_error)
    return np.clip(dq, -float(max_step), float(max_step))


def levenberg_marquardt_ik_step(
    jacobian: np.ndarray,
    current_position: np.ndarray,
    current_orientation: np.ndarray,
    target_position: np.ndarray,
    target_orientation: np.ndarray,
    current_joints: np.ndarray,
    joint_lower: np.ndarray,
    joint_upper: np.ndarray,
    *,
    damping: float = 0.01,
    max_iters: int = 20,
    convergence_threshold: float = 1e-4,
) -> np.ndarray:
    """Multi-iteration Levenberg-Marquardt IK: converge within one call.

    Runs up to ``max_iters`` damped least-squares iterations against a single
    Jacobian read, re-linearizing against a running pose estimate between
    iterations (``position``/``orientation`` updated from ``jacobian @ dq``,
    not re-read from physics) instead of taking one single-step DLS solve per
    caller step. Ported from NVIDIA's ``isaacsim.replicator.teleop``
    ``LMIKController`` algorithm (same per-iteration damped least-squares
    structure and joint-limit clamping), adapted to this project's wxyz
    quaternion convention and kept Isaac-Sim-free so it stays testable on a
    plain Python runtime like the rest of this module.

    ``jacobian`` must already be sliced to just the controlled arm joints in
    a consistent world/root frame -- NVIDIA's bundled controllers assume a
    fixed-base robot (Jacobian columns 0..N are the arm) and don't handle a
    floating-base articulation's extra six free-root columns, which this
    project's B601 has; the caller is expected to have already produced a
    correctly-sliced Jacobian the same way position/orientation error is
    already computed elsewhere in this module.

    Returns the final **absolute** joint positions (already clamped to
    ``[joint_lower, joint_upper]``), not a delta.
    """
    jacobian = np.asarray(jacobian, dtype=np.float64)
    if jacobian.ndim != 2 or jacobian.shape[0] != 6:
        raise ValueError(f"Expected Jacobian shape (6, N), got {jacobian.shape}")
    n = jacobian.shape[1]
    joint_lower = np.asarray(joint_lower, dtype=np.float64)
    joint_upper = np.asarray(joint_upper, dtype=np.float64)
    if joint_lower.shape != (n,) or joint_upper.shape != (n,):
        raise ValueError(f"Expected joint limits shape ({n},)")
    if damping <= 0.0:
        raise ValueError("damping must be positive")

    q = np.asarray(current_joints, dtype=np.float64).copy()
    position = np.asarray(current_position, dtype=np.float64).copy()
    orientation = quat_normalize(current_orientation)
    target_position = np.asarray(target_position, dtype=np.float64)
    target_orientation = quat_normalize(target_orientation)
    regularization = float(damping) ** 2
    # ``jacobian @ jacobian.T`` is always 6x6 regardless of the joint count, so
    # the Tikhonov term must be 6x6 too. Sizing it from ``n`` only happened to
    # work while every caller passed a 6-column arm Jacobian.
    eye_6 = np.eye(6)

    for _ in range(max(1, int(max_iters))):
        error = np.concatenate(
            (target_position - position, quat_error_rotvec(target_orientation, orientation))
        )
        if float(np.linalg.norm(error)) < float(convergence_threshold):
            break
        gram = jacobian @ jacobian.T + regularization * eye_6
        dq = jacobian.T @ np.linalg.solve(gram, error)
        clamped = np.clip(q + dq, joint_lower, joint_upper)
        # Advance the running pose estimate by the delta that was actually
        # applied, not the raw solve. When a joint saturates, `dq` contains
        # motion that never happened, and using it lets the estimate drift away
        # from the real arm -- every later iteration then solves against a pose
        # the robot is not in. The B601's joint2/joint3 are both capped at an
        # upper bound of 0, so an inverted mount rides those limits constantly.
        applied = clamped - q
        q = clamped
        step = jacobian @ applied
        position = position + step[:3]
        orientation = quat_normalize(quat_mul(quat_from_rotvec(step[3:]), orientation))

    return q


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
    dpad_left: float = 0.0
    dpad_right: float = 0.0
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
