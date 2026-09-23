"""Converged full-pose IK against a derived URDF, via Pinocchio.
``pinocchio`` is imported inside ``__init__``, not at module scope, so this stays importable from a plain test collector with no Isaac Sim in the process."""

from __future__ import annotations

import numpy as np


class PinocchioArmIK:
    """Converged full-pose IK against the robot's own URDF, via Pinocchio.
    Backtracking line search only accepts a step that reduces pose error -- unlike a single damped solve, which can make a hard configuration worse every tick."""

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
        Without this, an operator-driven rail (or anything else outside ``controlled_dof_names``) silently solves as if still at neutral."""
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
        Public because ``self.model``/``self.data`` are too, for a caller (``parol6_payload``) doing its own Pinocchio work against them."""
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
            # Controlled columns only: stepping the full 6xnv Jacobian would silently move
            # uncontrolled joints too -- harmless for gripper fingers, but it cost the rail a 360 mm reach error while still reporting success.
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
                # Every halving still made it worse: stop rather than take a step
                # that degrades this pose further.
                break
        self.last_error = prev_err
        self.last_iterations = iterations
        self.last_success = prev_err < self.tolerance
        return np.array([q[slot] for slot in self.q_indices], dtype=np.float64)

    def frame_jacobian(self, controlled_q: np.ndarray) -> np.ndarray:
        """6xN tool Jacobian over the controlled joints only, at ``controlled_q``.
        ``LOCAL`` vs ``LOCAL_WORLD_ALIGNED`` differ by an orthogonal rotation, so the singular values used below are the same either way."""
        pin = self._pin
        q = self._full_q(controlled_q)
        pin.computeJointJacobians(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        full = pin.getFrameJacobian(self.model, self.data, self.ee_frame_id, pin.LOCAL)
        return np.asarray(full, dtype=np.float64)[:, self.q_indices]

    def min_singular_value(self, controlled_q: np.ndarray) -> float:
        """Smallest singular value of ``frame_jacobian`` -- the conditioning number.
        Same quantity ``PhysXArticulationJacobian.evaluate()`` reports as ``min_sv`` on the live path, so the two are directly comparable."""
        return float(np.linalg.svd(self.frame_jacobian(controlled_q), compute_uv=False).min())

    @property
    def controlled_limits(self) -> tuple[np.ndarray, np.ndarray]:
        """Position limits of the controlled joints only, as ``(lower, upper)``.
        ``self.lower``/``self.upper`` span the whole model; slicing here keeps ``q_indices`` private to this class."""
        index = np.asarray(self.q_indices, dtype=int)
        return self.lower[index].copy(), self.upper[index].copy()
