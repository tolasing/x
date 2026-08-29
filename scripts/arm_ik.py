"""Converged full-pose IK against the derived gantry URDF, via Pinocchio.

Split out of ``rebot_vr_teleop.py`` so it can be used without a
``SimulationApp``: the solver needs only ``numpy`` and ``pinocchio``, and the
reachability sweep in ``wipe_reach.py`` runs on plain Python. That follows the
same rule ``vr_teleop_math.py`` and ``gamepad_ik.py`` already keep -- pure math
lives in its own module and is unit-tested with no Isaac Sim in the process.

``pinocchio`` is imported inside ``__init__`` rather than at module scope, for
the same reason ``overhang_rail`` keeps its ``pxr`` imports function-local: the
module itself must stay importable anywhere, including from a test collector.
"""

from __future__ import annotations

import numpy as np


class PinocchioArmIK:
    """Converged full-pose IK against the robot's own URDF, via Pinocchio.

    This is the solver the upstream Seeed project uses for end-effector control
    (`reBotArm_control_py.kinematics.solve_ik`, driven by its
    `isaacsim_ik_sender.py`), ported to run in-process here instead of over its
    UDP link. It differs from a differential Jacobian step in the ways that
    actually mattered on this robot:

    * **Backtracking line search.** A step is only accepted if it *reduces* the
      pose error, halving up to four times otherwise. A single damped solve --
      Isaac Lab's `DifferentialIKController.compute()` and this project's
      `levenberg_marquardt_ik_step` alike -- applies its step unconditionally,
      so on a hard configuration it can and did make the error worse every
      tick. That is the failure mode this fixes.
    * **Iterates to a tolerance** rather than a fixed small budget.
    * **Adaptive damping**, `lam = damping * max(1, err * 10)`.
    * **Clamps to joint limits every iteration**, so a saturated joint2/joint3
      never has motion credited to it.

    It also removes two whole classes of bug by construction. FK and the
    Jacobian both come from one model rooted at the *fixed* ``rail_base``, so
    the rail is a real, consistent DOF -- unlike the PhysX path, whose measured
    pose is relative to ``base_link`` and therefore cannot see rail motion at
    all while its Jacobian claims the rail moves the tool. And Pinocchio
    reports the ``gripper_link`` *frame*, not its centre of mass, so the 0.114 m
    COM correction `shift_jacobian_reference_point()` exists for is unnecessary
    here.
    """

    def __init__(
        self,
        urdf_path: str,
        controlled_dof_names: list[str],
        *,
        ee_frame: str = "gripper_link",
        max_iter: int = 60,
        tolerance: float = 1e-4,
        step_size: float = 0.5,
        damping: float = 1e-6,
    ) -> None:
        import pinocchio as pin

        self._pin = pin
        self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()
        if not self.model.existFrame(ee_frame):
            raise RuntimeError(f"{urdf_path} has no frame {ee_frame!r}")
        self.ee_frame_id = self.model.getFrameId(ee_frame)
        # Resolve by name, never by index: the URDF's joint order happens to
        # match the articulation's today, but nothing guarantees that.
        model_joint_names = [self.model.names[i] for i in range(1, self.model.njoints)]
        missing = [name for name in controlled_dof_names if name not in model_joint_names]
        if missing:
            raise RuntimeError(f"{urdf_path} is missing controlled joints {missing}: {model_joint_names}")
        self.controlled_dof_names = list(controlled_dof_names)
        self.q_indices = [model_joint_names.index(name) for name in controlled_dof_names]
        # Uncontrolled joints held somewhere other than neutral. See set_fixed_joint.
        self._fixed: dict[int, float] = {}
        self.max_iter = int(max_iter)
        self.tolerance = float(tolerance)
        self.step_size = float(step_size)
        self.damping = float(damping)
        self.lower = np.array(
            [float(v) if np.isfinite(v) else 0.0 for v in self.model.lowerPositionLimit],
            dtype=np.float64,
        )
        self.upper = np.array(
            [float(v) if np.isfinite(v) else 0.0 for v in self.model.upperPositionLimit],
            dtype=np.float64,
        )
        self.last_error = 0.0
        self.last_iterations = 0
        self.last_success = True

    def set_fixed_joint(self, name: str, value: float) -> None:
        """Hold an UNCONTROLLED joint at ``value`` for FK, the Jacobian and solves.

        Without this, every joint outside ``controlled_dof_names`` sits at the
        model's neutral configuration -- which is fine for a gripper finger, and
        wrong for anything that moves the tool. A rail driven by the operator rather
        than by the solver is exactly that: the arm has to be solved about wherever
        the carriage actually is, or the solver answers for a robot standing
        somewhere else, silently and by however far the carriage has travelled.
        """
        model_joint_names = [self.model.names[i] for i in range(1, self.model.njoints)]
        if name not in model_joint_names:
            raise RuntimeError(f"no joint {name!r} in this model: {model_joint_names}")
        index = model_joint_names.index(name)
        if index in self.q_indices:
            raise RuntimeError(
                f"{name!r} is a CONTROLLED joint of this solver; fixing it as well "
                "would have the solve and the caller disagree about who owns it"
            )
        self._fixed[index] = float(value)

    def _full_q(self, controlled_q: np.ndarray) -> np.ndarray:
        q = self._pin.neutral(self.model)
        for slot, value in self._fixed.items():
            q[slot] = value
        for slot, value in zip(self.q_indices, controlled_q):
            q[slot] = value
        return q

    def full_configuration(self, controlled_q: np.ndarray) -> np.ndarray:
        """``controlled_q`` widened to the model's own joint order.

        Public because ``self.model``/``self.data`` are, and a caller doing its own
        Pinocchio work against them -- statics, inertia, a Jacobian in a different
        reference frame -- needs the configuration vector in model order to do it.
        ``parol6_payload`` is the first such caller. Without this the alternative is
        reaching into ``_full_q``, or rebuilding a second model of the same URDF.
        """
        return self._full_q(controlled_q)

    def forward(self, controlled_q: np.ndarray):
        """Tool pose as a pin.SE3 in the model root (fixed rail_base) frame."""
        q = self._full_q(controlled_q)
        self._pin.forwardKinematics(self.model, self.data, q)
        self._pin.updateFramePlacements(self.model, self.data)
        return self.data.oMf[self.ee_frame_id].copy()

    def _error(self, q: np.ndarray, target) -> tuple[float, np.ndarray]:
        self._pin.forwardKinematics(self.model, self.data, q)
        self._pin.updateFramePlacements(self.model, self.data)
        err = self._pin.log6(self.data.oMf[self.ee_frame_id].inverse() * target).vector
        return float(np.linalg.norm(err)), err

    def solve(self, target, seed_controlled_q: np.ndarray) -> np.ndarray:
        """Joint angles reaching ``target``, warm-started from the measured pose."""
        pin = self._pin
        q = np.clip(self._full_q(seed_controlled_q), self.lower, self.upper)
        prev_err, err = self._error(q, target)
        iterations = 0
        for iterations in range(1, self.max_iter + 1):
            if prev_err < self.tolerance:
                iterations -= 1
                break
            pin.computeJointJacobians(self.model, self.data, q)
            # **Controlled columns only.** getFrameJacobian returns the whole
            # model's 6 x nv, and stepping all of it moves joints this solver was
            # never asked to control -- then the return statement below drops them,
            # so the caller gets a configuration whose FK is NOT the pose the solve
            # converged on. Silent, and the size of whatever the uncontrolled joints
            # contributed.
            #
            # It was harmless until it wasn't: every joint outside the controlled
            # set used to be a gripper finger, which is downstream of the tool frame
            # and contributes a structural zero column, so the extra freedom did
            # nothing. The rail is the first one that actually moves the tool, and
            # it turned a solved work-zone cell into a 360 mm reach error while
            # reporting last_error 7.7e-05 and success. frame_jacobian() has always
            # sliced these same columns; this is solve() agreeing with it.
            full_jacobian = pin.getFrameJacobian(
                self.model, self.data, self.ee_frame_id, pin.LOCAL
            )
            jacobian = np.asarray(full_jacobian, dtype=np.float64)[:, self.q_indices]
            lam = self.damping * max(1.0, prev_err * 10.0)
            jjt = jacobian @ jacobian.T
            jjt[np.arange(6), np.arange(6)] += lam
            dq = np.zeros(self.model.nv, dtype=np.float64)
            dq[self.q_indices] = self.step_size * jacobian.T @ np.linalg.solve(jjt, err)
            # Backtracking line search: only keep a step that actually reduced
            # the error. This is the property a single damped solve lacks.
            alpha = 1.0
            for _ in range(4):
                candidate = np.clip(pin.integrate(self.model, q, alpha * dq), self.lower, self.upper)
                new_err, new_err_vec = self._error(candidate, target)
                if new_err < prev_err:
                    q, err, prev_err = candidate, new_err_vec, new_err
                    break
                alpha *= 0.5
            else:
                # Every halving still made it worse: this pose cannot be
                # improved along this gradient, so stop rather than take a step
                # that degrades it.
                break
        self.last_error = prev_err
        self.last_iterations = iterations
        self.last_success = prev_err < self.tolerance
        return np.array([q[slot] for slot in self.q_indices], dtype=np.float64)

    def frame_jacobian(self, controlled_q: np.ndarray) -> np.ndarray:
        """6xN tool Jacobian over the controlled joints only, at ``controlled_q``.

        ``LOCAL`` versus ``LOCAL_WORLD_ALIGNED`` differ by a block-diagonal
        rotation, which is orthogonal, so the singular values below are the same
        either way. The gripper columns are dropped because they do not move the
        tool frame and would contribute two structural zeros.
        """
        pin = self._pin
        q = self._full_q(controlled_q)
        pin.computeJointJacobians(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        full = pin.getFrameJacobian(self.model, self.data, self.ee_frame_id, pin.LOCAL)
        return np.asarray(full, dtype=np.float64)[:, self.q_indices]

    def min_singular_value(self, controlled_q: np.ndarray) -> float:
        """Smallest singular value of ``frame_jacobian`` -- the conditioning number.

        This is the same quantity ``PhysXArticulationJacobian.evaluate()`` reports
        as ``min_sv`` on the live path, so the two are directly comparable.
        """
        return float(np.linalg.svd(self.frame_jacobian(controlled_q), compute_uv=False).min())

    @property
    def controlled_limits(self) -> tuple[np.ndarray, np.ndarray]:
        """Position limits of the controlled joints only, as ``(lower, upper)``.

        ``self.lower``/``self.upper`` span the whole model, gripper included.
        Callers that draw random seeds need just the controlled slice, and
        slicing it here keeps ``q_indices`` private to this class.
        """
        index = np.asarray(self.q_indices, dtype=int)
        return self.lower[index].copy(), self.upper[index].copy()
