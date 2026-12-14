"""One PiPER-X arm's kinematics with Pinocchio: forward kinematics and a damped least-squares CLIK, both in the
arm's own base frame (`{side}_base_link`), to the grasp frame (`{side}_grasp`). Pure Python plus pinocchio.

The model is the whole Kosha URDF reduced to one arm's six joints, so the frames are the ones Isaac imports.
Teleop calls solve() every control tick, warm-started from the last answer, so a few iterations converge.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pinocchio as pin

from kosha.robot import ARM_JOINTS, URDF_PATH

MAX_ITER = 50
TOLERANCE = 1e-4  # |log6 error|
STEP = 0.5
DAMPING = 1e-3
ROTATION_WEIGHT = 0.3  # m per rad: how much a radian of wrist error counts against a metre of position


@dataclass(frozen=True)
class IKSolution:
    q: np.ndarray
    success: bool
    error: float  # position error of the answer [m]
    iterations: int


class ArmIK:
    def __init__(self, side: str, urdf: Path = URDF_PATH) -> None:
        full = pin.buildModelFromUrdf(str(urdf))
        self.joint_names = [f"{side}_{j}" for j in ARM_JOINTS]
        lock = [full.getJointId(n) for n in full.names[1:] if n not in self.joint_names]
        self.full = full
        self.model = pin.buildReducedModel(full, lock, pin.neutral(full))
        self.data = self.model.createData()
        if list(self.model.names[1:]) != self.joint_names:
            raise RuntimeError(f"reduced model joints {list(self.model.names[1:])}, expected {self.joint_names}")
        self.base = self.model.getFrameId(f"{side}_base_link")
        self.ee = self.model.getFrameId(f"{side}_grasp")
        self.lower = self.model.lowerPositionLimit.copy()
        self.upper = self.model.upperPositionLimit.copy()
        self._weights = np.array([1.0, 1.0, 1.0, ROTATION_WEIGHT, ROTATION_WEIGHT, ROTATION_WEIGHT])

    def _base_world(self) -> pin.SE3:
        pin.framesForwardKinematics(self.model, self.data, pin.neutral(self.model))
        return self.data.oMf[self.base].copy()

    def fk(self, q: np.ndarray) -> pin.SE3:
        """The grasp pose in the arm base frame."""
        pin.framesForwardKinematics(self.model, self.data, np.asarray(q, float))
        return self.data.oMf[self.base].actInv(self.data.oMf[self.ee])

    def solve(self, target: pin.SE3, q_seed: np.ndarray, max_iter: int = MAX_ITER) -> IKSolution:
        """Joints that put the grasp frame at ``target`` (arm base frame), within the joint limits."""
        q = np.clip(np.asarray(q_seed, float).copy(), self.lower, self.upper)
        o_target = self._base_world() * target
        w = self._weights
        for i in range(max_iter):
            pin.framesForwardKinematics(self.model, self.data, q)
            current = self.data.oMf[self.ee]
            error_frame = current.actInv(o_target)
            err = pin.log6(error_frame).vector
            if np.linalg.norm(w * err) < TOLERANCE:
                return IKSolution(q, True, float(np.linalg.norm(error_frame.translation)), i)
            jac = pin.computeFrameJacobian(self.model, self.data, q, self.ee, pin.LOCAL)
            jac = pin.Jlog6(error_frame.inverse()) @ jac
            wj = w[:, None] * jac
            dq = wj.T @ np.linalg.solve(wj @ wj.T + DAMPING * np.eye(6), w * err)
            q = np.clip(pin.integrate(self.model, q, STEP * dq), self.lower, self.upper)
        pin.framesForwardKinematics(self.model, self.data, q)
        miss = self.data.oMf[self.ee].actInv(o_target)
        return IKSolution(q, False, float(np.linalg.norm(miss.translation)), max_iter)

    def offset(self, body: str, frame: str) -> pin.SE3:
        """frame in body's frame, from the full model at its neutral pose (both must be rigidly attached)."""
        return urdf_offset(self.full, body, frame)


def urdf_offset(model_or_urdf, body: str, frame: str) -> pin.SE3:
    model = model_or_urdf if isinstance(model_or_urdf, pin.Model) else pin.buildModelFromUrdf(str(model_or_urdf))
    data = model.createData()
    pin.framesForwardKinematics(model, data, pin.neutral(model))
    return data.oMf[model.getFrameId(body)].actInv(data.oMf[model.getFrameId(frame)])
