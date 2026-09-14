"""Can the PAROL6 hold 1 kg? Static joint torque against the derived effort table.

No ``SimulationApp``: like ``parol6/probe.py`` this needs only numpy and pinocchio,
which is the point -- **the answer to the payload question lives here, not in
PhysX.** ``parol6_sim_check.py --scene --payload`` corroborates these numbers
against the actual drives; it does not produce them.

## Why hanging a mass in the simulator does not answer the question

The only thing in the model that limits payload is the effort table. Hanging 1 kg
on the flange and finding the drives hold it proves only that the effort table is
self-consistent with itself, which is circular, and no amount of simulator fidelity
makes it less so.

So the question is **inverted** here. "Can it hold 1 kg at radius r" is a statics
question, and the required torque is a fact of the geometry rather than an
assumption. What this module reports is the **motor holding torque the vendor's
claim implies**, which a datasheet can refute and a simulator cannot.

That output got considerably sharper when the effort table stopped resting on one
invented motor torque. It used to be ``motor_holding_torque_nm = 0.50`` times a flat
``drivetrain_efficiency = 0.80`` on all six joints, so "this pose implies 0.55 N m"
could only be compared against a figure this project had made up. Each joint now
carries **its own BOM motor** -- ``17HS08-1004S`` at 0.16 N m, ``17HS16-2004S1`` at
0.45, ``17HS24-2104S`` at 0.65, all published -- through its own published
reduction, so the same result reads as a **fraction of a named part's datasheet
rating**. Over 1.0 means the vendor's claim needs more than the motor they specify.
See ``JointLoad.implied_motor_fraction``.

What is still assumed and must stay labelled: which motor sits on which joint
(``parol6_robot.ASSUMED_MOTOR_ASSIGNMENT`` -- nobody publishes it), the two
efficiency values, and ``motor_torque_scale``.

Consequently ``motor_torque_scale`` must **never** be retuned to make these tables
agree with the vendor. That would convert the branch's one independent check into a
tautology. ``parol6_sim_check._payload_sweep``'s docstring already says this about
its own output; it applies with more force here, where the comparison is sharp
enough to be tempting.

## The two torque columns are reported separately, and must stay that way

* The **payload** term is exact. It is mass times a lever arm read off the
  kinematics, and it involves no part of the model that this project guessed.
* The **arm** term rests on the mass *distribution*, which ``CLAUDE.md`` flags as
  "right total, somewhat wrong distribution": the 1.735x mass correction is a
  single uniform scale, while the missing 2.33 kg is almost certainly six
  unmodelled steppers lumped at the joints rather than spread through the
  geometry. Right total, approximately-placed.

Adding the two into one number would launder the second uncertainty into the first.
At the annulus rim the arm's own weight is the *larger* term, so this matters.

## The lever arm is the whole reason the wrist joints are interesting

A payload at the flange **origin** has no moment arm about any wrist axis, so
``joint4/5/6`` read ~0.00 N m and the three smallest ceilings in the table are
never tested. That is not a result, it is an artefact of where the mass was put --
the same class of error as ``CLAUDE.md``'s "the jaws are not at the tool frame",
which cost this project a scripted grasp closing on air.

A real 1 kg is a gripper plus a part hanging ~0.10 m past the flange, and 1 kg at
0.10 m is 0.98 N m against ``joint5``'s entire **1.60 N m** ceiling. So
``PayloadConfig.standoff_m`` defaults to the SSG-48-class 0.10 m, and every table
here can be run at ``--standoff 0`` for the A/B. Expect the wrist, not the
shoulder, to bind.

The Jacobian point-shift that puts the load at the payload's own centre of mass is
``gamepad_ik.shift_jacobian_reference_point()``, reused unchanged -- it exists for
the B601's 0.114 m COM offset and this is the identical operation.

## Azimuth is deliberately not swept, and that is a claim, not an omission

Gravity is along world -Z and ``joint1`` rotates about world Z, so swinging the arm
in azimuth moves every link about the gravity axis and changes no gravity torque
anywhere. ``joint1``'s own static load is exactly zero for the same reason. Sweeping
it would produce identical rows and imply the arm had been tested more broadly than
it was. ``tests/test_parol6_payload.py`` asserts the invariance instead, so the
claim is checked rather than assumed.

    /isaac-sim/python.sh scripts/parol6_payload.py
    /isaac-sim/python.sh scripts/parol6_payload.py --standoff 0    # A/B the lever arm
    /isaac-sim/python.sh scripts/parol6_payload.py --mass 0.5
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from parol6.arm_ik import PinocchioArmIK  # noqa: E402
from parol6.gamepad_ik import shift_jacobian_reference_point  # noqa: E402
from parol6.probe import (  # noqa: E402
    GRASP_ROLLS,
    FlangeFrame,
    best_conditioned_grasp,
    flange_frame,
    level_rotation,
    topdown_rotation,
)
from parol6.robot import (  # noqa: E402
    ARM_JOINT_NAMES,
    REDUCTION_RATIOS,
    TOOL_LINK_NAME,
    Parol6UrdfConfig,
    build_parol6_urdf,
)

GRAVITY_M_S2 = 9.81

# What the vendor publishes, and the only reason this module exists. Quoted for
# comparison, never used as a target -- see the module docstring.
VENDOR_NEAR_BASE_KG = 1.0
VENDOR_WORKSPACE_KG = 0.5

# The SSG-48 (Apache-2.0) is the gripper CLAUDE.md records as ready to graft onto
# L6. Jaw travel +-0.024 m on a body of that class puts a grasped part roughly here.
# ASSUMED, and the one number in this module that a grafted gripper would replace
# with a measurement -- parol6_probe.flange_frame() reports offset 0.0 today
# precisely because there is no tool to measure.
DEFAULT_STANDOFF_M = 0.10

# Radii and heights relative to base_link, which for a flat-bolted arm is the work
# surface. Spans the working annulus (keep-out 0.10 to WORK_ZONE_RADIUS_M 0.31) and
# runs one cell past it, because the rim is where the shoulder budget is spent.
SWEEP_RADII = (0.12, 0.18, 0.24, 0.30, 0.34)
# The low end is the measured top-down tracking floor; the high end is well inside
# MAX_HEIGHT_ABOVE_BASE_M 0.4721.
SWEEP_HEIGHTS = (0.08, 0.10, 0.20, 0.30)

PAYLOAD_PATH = "/World/Payload"
PAYLOAD_JOINT_PATH = "/World/Payload_joint"


@dataclass(frozen=True)
class PayloadConfig:
    """A mass hung off the flange, and where it hangs.

    ``__post_init__`` rejects the two shapes that would make the whole exercise
    meaningless, by name, the way ``ConnectorConfig`` rejects its own two measured
    failure modes. There is deliberately **no** zero-mass config: the payload-free
    baseline is the *absence* of a payload, which ``joint_torques`` returns for free
    as its ``arm_nm`` column and which ``parol6_sim_check`` gets by not building the
    body at all. A zero-mass rigid body is not a baseline, it is a body PhysX has to
    invent an inertia for.
    """

    mass_kg: float = VENDOR_NEAR_BASE_KG
    standoff_m: float = DEFAULT_STANDOFF_M
    half_extent_m: float = 0.02

    def __post_init__(self) -> None:
        if not math.isfinite(self.mass_kg) or self.mass_kg <= 0.0:
            raise ValueError(
                f"payload mass_kg must be positive, got {self.mass_kg}; for the "
                "payload-free baseline do not build a payload at all -- a zero-mass "
                "rigid body makes PhysX derive an inertia instead of measuring one"
            )
        if not math.isfinite(self.standoff_m) or self.standoff_m < 0.0:
            raise ValueError(
                f"payload standoff_m must be >= 0, got {self.standoff_m}; 0 is the "
                "deliberate A/B that puts the mass at the flange origin and leaves "
                "the wrist joints unloaded"
            )
        if not math.isfinite(self.half_extent_m) or self.half_extent_m <= 0.0:
            raise ValueError(f"payload half_extent_m must be positive, got {self.half_extent_m}")

    @property
    def weight_n(self) -> float:
        return float(self.mass_kg) * GRAVITY_M_S2


@dataclass(frozen=True)
class JointLoad:
    """One joint's static load at one pose.

    ``arm_nm`` and ``payload_per_kg_nm`` are kept apart rather than summed because
    they carry different amounts of uncertainty -- see the module docstring.
    """

    name: str
    arm_nm: float
    payload_per_kg_nm: float
    mass_kg: float
    ceiling_nm: float
    # This joint's own BOM motor holding torque -- PUBLISHED, and what makes
    # implied_motor_fraction meaningful.
    motor_holding_nm: float
    motor_model: str
    reduction: float
    efficiency: float

    @property
    def payload_nm(self) -> float:
        return self.payload_per_kg_nm * self.mass_kg

    @property
    def total_nm(self) -> float:
        return self.arm_nm + self.payload_nm

    @property
    def fraction(self) -> float:
        """Share of the joint's torque budget this pose spends."""
        return abs(self.total_nm) / self.ceiling_nm

    @property
    def implied_motor_nm(self) -> float:
        """Motor holding torque this pose demands, through the published reduction.

        The falsifiable output of this module: a hardware spec, not a sim result.
        """
        return abs(self.total_nm) / (self.reduction * self.efficiency)

    @property
    def implied_motor_fraction(self) -> float:
        """...as a share of what THIS joint's BOM motor actually holds.

        The sharper form of ``implied_motor_nm``, and the reason this module was
        rewritten. While the effort table came from one invented motor torque, an
        absolute N m was the only comparable output -- there was nothing published
        to compare it against. Now each joint carries its own BOM motor, so a value
        over 1.0 says this pose demands more than the datasheet holds, for a named
        part, which a datasheet can refute and a simulator cannot.
        """
        return self.implied_motor_nm / self.motor_holding_nm

    @property
    def max_payload_kg(self) -> float:
        """Largest payload this joint alone admits here, ``inf`` if it is unloaded.

        Solves ``|arm + m * k| <= ceiling`` for the largest ``m >= 0``, where ``k``
        is ``payload_per_kg_nm``. The sign of ``k`` matters: a payload can unload a
        joint as easily as load it, and taking ``(ceiling - arm) / k`` unconditionally
        would return a negative bound on those joints and silently dominate the
        minimum over the chain.
        """
        k = self.payload_per_kg_nm
        if abs(k) < 1e-12:
            return math.inf
        bound = (math.copysign(self.ceiling_nm, k) - self.arm_nm) / k
        return max(0.0, bound)


@dataclass(frozen=True)
class PoseLoad:
    """Every arm joint's static load at one solved pose."""

    radius_m: float
    height_m: float
    roll_rad: float
    min_sv: float
    joints: tuple[JointLoad, ...]

    @property
    def binding(self) -> JointLoad:
        """The joint spending the largest share of its budget."""
        return max(self.joints, key=lambda load: load.fraction)

    @property
    def max_payload_kg(self) -> float:
        return min(load.max_payload_kg for load in self.joints)

    @property
    def holds(self) -> bool:
        return self.binding.fraction <= 1.0

    def named(self, name: str) -> JointLoad:
        for load in self.joints:
            if load.name == name:
                return load
        raise KeyError(f"{name!r} is not an arm joint of this pose")


@dataclass(frozen=True)
class CellLoad:
    """One radius/height cell, resolved over the roll fan.

    **The margin is taken at the worst roll, not the best-conditioned one, and that
    inverts this repo's usual rule deliberately.** ``best_conditioned_grasp`` keeps
    the best-conditioned solution because a *reachability* claim only has to show
    that a usable pose exists. A payload claim is the opposite kind of statement: it
    has to hold for whichever pose the arm actually ends up in, and roll about the
    approach axis is physically free on a bare flange -- ``GRASP_ROLLS`` is a fan
    over the whole circle for exactly that reason. So an operator can land on any of
    them, and quoting the best would overstate the capability by the entire spread.

    Measured, that spread is not small: with a horizontal approach the roll decides
    how the payload's moment divides between ``joint4`` and ``joint5``, whose
    ceilings are the two smallest in the table at 1.60 N m.
    """

    radius_m: float
    height_m: float
    worst: PoseLoad
    best: PoseLoad
    rolls_solved: int

    @property
    def spread(self) -> float:
        """Budget the roll choice is worth here, worst minus best."""
        return self.worst.binding.fraction - self.best.binding.fraction


def payload_offset_local(frame: FlangeFrame, config: PayloadConfig) -> np.ndarray:
    """Flange-local vector from the ``L6`` origin to the payload's centre of mass.

    Along the flange's own approach axis, which ``flange_frame()`` derived two
    independent ways. Structurally the same thing ``parol6_teleop_math``'s
    ``tcp_offset_vector()`` computes for the controlled tool point -- and kept
    separate from it on purpose: that one returns the zero vector because there is
    no tool, while this one is a *hypothetical* tool's mass and must not silently
    inherit a 0.0 that belongs to a different question.
    """
    approach = np.asarray(frame.approach, dtype=np.float64)
    return approach * float(config.standoff_m)


def joint_torques(
    solver: PinocchioArmIK,
    controlled_q: np.ndarray,
    frame: FlangeFrame,
    config: PayloadConfig,
    *,
    urdf_config: Parol6UrdfConfig | None = None,
) -> tuple[JointLoad, ...]:
    """Static torque per arm joint at ``controlled_q``, arm and payload separated.

    The arm term is Pinocchio's own ``g(q)``. The payload term is
    ``J(p)^T`` times its weight, where ``p`` is the payload's centre of mass rather
    than the flange origin -- the point shift being
    ``gamepad_ik.shift_jacobian_reference_point()``, reused rather than re-derived.

    Sign convention follows ``pin.computeStaticTorque``: static torque is
    ``g(q) - J^T f_ext``, so with ``f_ext`` the downward weight the payload term
    comes out with the same sign as ``g(q)``, and both are the torque the actuator
    must *supply*.
    """
    import pinocchio as pin

    urdf_config = urdf_config or Parol6UrdfConfig()
    model, data = solver.model, solver.data
    q = solver.full_configuration(np.asarray(controlled_q, dtype=np.float64))

    tau_arm = np.asarray(pin.computeGeneralizedGravity(model, data, q), dtype=np.float64).copy()

    pin.computeJointJacobians(model, data, q)
    pin.updateFramePlacements(model, data)
    placement = data.oMf[solver.ee_frame_id]
    jacobian = np.asarray(
        pin.getFrameJacobian(
            model, data, solver.ee_frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        ),
        dtype=np.float64,
    )
    # The offset is flange-local; the Jacobian is world-aligned, so rotate it.
    offset_world = np.asarray(placement.rotation, dtype=np.float64) @ payload_offset_local(
        frame, config
    )
    shifted = shift_jacobian_reference_point(jacobian, offset_world)
    # -J^T f_ext with f_ext = (0, 0, -m g), i.e. the torque balancing the weight.
    per_kg = shifted[:3].T @ np.array([0.0, 0.0, GRAVITY_M_S2])

    index = np.asarray(solver.q_indices, dtype=int)
    return tuple(
        JointLoad(
            name=name,
            arm_nm=float(tau_arm[slot]),
            payload_per_kg_nm=float(per_kg[slot]),
            mass_kg=float(config.mass_kg),
            ceiling_nm=float(urdf_config.effort_nm(name)),
            motor_holding_nm=float(urdf_config.motor(name).holding_torque_nm),
            motor_model=urdf_config.motor(name).model,
            reduction=float(urdf_config.reduction_ratios[name]),
            efficiency=float(urdf_config.drivetrain_efficiency[name]),
        )
        for name, slot in zip(solver.controlled_dof_names, index)
    )


def margin_sweep(
    solver: PinocchioArmIK,
    frame: FlangeFrame,
    config: PayloadConfig,
    rotation_fn,
    *,
    radii: tuple[float, ...] = SWEEP_RADII,
    heights: tuple[float, ...] = SWEEP_HEIGHTS,
    rolls: tuple[float, ...] = GRASP_ROLLS,
    restarts: int = 8,
    seed: int = 3,
    urdf_config: Parol6UrdfConfig | None = None,
) -> tuple[CellLoad, ...]:
    """Solve a radius x height grid and report each cell's worst static load.

    Each roll in the fan is solved **separately** -- ``best_conditioned_grasp`` is
    called with a single-entry ``rolls`` -- rather than letting it fan internally and
    return one solution. It returns the best-conditioned roll, which is the wrong end
    of the distribution for a margin; see ``CellLoad``.

    Azimuth is not a dimension of this grid, and that is deliberate: see the module
    docstring. Cells where no roll solves are omitted rather than reported as
    zero-load, which is what they would otherwise look like.
    """
    rows: list[CellLoad] = []
    for height in heights:
        for radius in radii:
            local = np.array([radius, 0.0, height], dtype=np.float64)
            poses: list[PoseLoad] = []
            for roll in rolls:
                solved_q, solved_sv = best_conditioned_grasp(
                    solver,
                    frame,
                    rotation_fn,
                    local,
                    rolls=(roll,),
                    restarts=restarts,
                    seed=seed,
                )
                if solved_q is None:
                    continue
                poses.append(
                    PoseLoad(
                        radius_m=float(radius),
                        height_m=float(height),
                        roll_rad=float(roll),
                        min_sv=float(solved_sv),
                        joints=joint_torques(
                            solver, solved_q, frame, config, urdf_config=urdf_config
                        ),
                    )
                )
            if not poses:
                continue
            rows.append(
                CellLoad(
                    radius_m=float(radius),
                    height_m=float(height),
                    worst=max(poses, key=lambda pose: pose.binding.fraction),
                    best=min(poses, key=lambda pose: pose.binding.fraction),
                    rolls_solved=len(poses),
                )
            )
    return tuple(rows)


# --------------------------------------------------------------------------------
# USD authoring, for parol6_sim_check's --payload. pxr stays function-local so this
# module is importable by pytest with no SimulationApp, the same rule parol6_scene
# and cable both keep.
# --------------------------------------------------------------------------------


@dataclass(frozen=True)
class PayloadInfo:
    """What ``verify_payload_physics`` needs to re-read what was authored."""

    body_path: str
    joint_path: str
    tool_link_path: str
    offset_local: tuple[float, float, float]
    expected_world: tuple[float, float, float]
    config: PayloadConfig = field(repr=False, default_factory=PayloadConfig)


def build_payload(
    stage: object,
    tool_link_path: str,
    frame: FlangeFrame,
    config: PayloadConfig | None = None,
) -> PayloadInfo:
    """Hang a rigid mass off the flange with a fixed joint, at the flange.

    Must be called **before** ``World()``/``world.reset()``, like everything else
    physical on this stage: a physics tensor view created after PhysX initializes
    them is invalidated.

    A separate rigid body on a fixed joint rather than extra mass on ``L6``: the
    whole point is the moment the payload applies, and that depends on where the
    mass is. Piling it onto the link would put it at the link's own centre of mass.

    Three things here were wrong in the first implementation and each one alone was
    enough to make the measurement meaningless:

    * **The body is placed at the composed flange pose**, not at the world origin.
      The flange sits ~1.1 m away on the bench, so an origin-authored body is 1.1 m
      of constraint violation at ``t = 0`` and the joint yanks the arm off its mount
      before anything is measured.
    * **The joint's local frames are authored.** ``localPos0`` defaults to zero,
      which asks PhysX to make the payload's origin coincide with the *flange
      origin* -- so even a correctly-placed body ends up with no lever arm and the
      wrist joints read zero load. That is the measurement, not a detail.
    * **``collisionEnabled`` is authored false explicitly.** It defaults to false,
      but this project does not rely on unstated defaults for physics that has to
      reach PhysX -- and a payload overlapping the flange casting is exactly the
      case where PhysX would otherwise shove the two apart.
    """
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    config = config or PayloadConfig()

    tool_prim = stage.GetPrimAtPath(Sdf.Path(tool_link_path))
    if not tool_prim or not tool_prim.IsValid():
        raise RuntimeError(f"payload cannot attach: {tool_link_path} did not compose")
    transform = UsdGeom.Xformable(tool_prim).ComputeLocalToWorldTransform(0.0)
    rotation = np.array(
        [[float(transform[row][col]) for col in range(3)] for row in range(3)], dtype=np.float64
    ).T
    origin = np.array([float(transform[3][col]) for col in range(3)], dtype=np.float64)
    offset_local = payload_offset_local(frame, config)
    world = origin + rotation @ offset_local

    half = float(config.half_extent_m)
    cube = UsdGeom.Cube.Define(stage, Sdf.Path(PAYLOAD_PATH))
    cube.CreateSizeAttr().Set(2.0 * half)
    cube.CreateExtentAttr().Set([Gf.Vec3f(-half, -half, -half), Gf.Vec3f(half, half, half)])
    UsdGeom.Xformable(cube.GetPrim()).AddTranslateOp().Set(
        Gf.Vec3d(float(world[0]), float(world[1]), float(world[2]))
    )
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
    mass_api = UsdPhysics.MassAPI.Apply(cube.GetPrim())
    # Explicit, never a density -- CLAUDE.md's rule against CableConfig deriving one.
    # Here it is doubly load-bearing: the mass *is* the independent variable.
    mass_api.CreateMassAttr().Set(float(config.mass_kg))

    joint = UsdPhysics.FixedJoint.Define(stage, Sdf.Path(PAYLOAD_JOINT_PATH))
    joint.CreateBody0Rel().SetTargets([Sdf.Path(tool_link_path)])
    joint.CreateBody1Rel().SetTargets([Sdf.Path(PAYLOAD_PATH)])
    joint.CreateLocalPos0Attr().Set(
        Gf.Vec3f(float(offset_local[0]), float(offset_local[1]), float(offset_local[2]))
    )
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    joint.CreateCollisionEnabledAttr().Set(False)

    return PayloadInfo(
        body_path=PAYLOAD_PATH,
        joint_path=PAYLOAD_JOINT_PATH,
        tool_link_path=tool_link_path,
        offset_local=tuple(float(v) for v in offset_local),
        expected_world=tuple(float(v) for v in world),
        config=config,
    )


def verify_payload_physics(stage: object, info: PayloadInfo, *, tolerance: float = 1e-3) -> None:
    """Re-read what ``build_payload`` authored and confirm PhysX will see it.

    This project has now found six cases of authored physics or appearance silently
    never reaching the runtime, and until this function existed the payload was the
    only physical body on the branch with no read-back at all -- while being the one
    whose whole purpose is to be measured. A body that failed to attach looks
    exactly like a body that attached and turned out light.

    The ``localPos0`` check is the specific guard against the defect this replaced:
    a joint with a defaulted local frame composes cleanly, reports as a fixed joint
    with both bodies targeted, and applies no moment to the wrist.
    """
    from pxr import Sdf, UsdGeom, UsdPhysics

    body = stage.GetPrimAtPath(Sdf.Path(info.body_path))
    if not body or not body.IsValid():
        raise RuntimeError(f"payload body did not compose: {info.body_path}")
    if not body.HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError(f"payload body {info.body_path} is not a rigid body")
    if not body.HasAPI(UsdPhysics.CollisionAPI):
        raise RuntimeError(f"payload body {info.body_path} has no collider")
    if body.HasAPI(UsdPhysics.ArticulationRootAPI):
        raise RuntimeError(
            f"payload body {info.body_path} carries PhysicsArticulationRootAPI; a "
            "second articulation beside the robot's own invites omni.physx into the "
            "root fight bench_robot.py's docstring records"
        )
    mass_attr = UsdPhysics.MassAPI(body).GetMassAttr()
    if not mass_attr or not mass_attr.HasAuthoredValue():
        raise RuntimeError(f"payload body {info.body_path} has no authored mass")
    mass = float(mass_attr.Get())
    if abs(mass - info.config.mass_kg) > 1e-9:
        raise RuntimeError(
            f"payload mass authored as {mass} kg, expected {info.config.mass_kg} kg"
        )

    joint_prim = stage.GetPrimAtPath(Sdf.Path(info.joint_path))
    if not joint_prim or not joint_prim.IsValid():
        raise RuntimeError(f"payload joint did not compose: {info.joint_path}")
    joint = UsdPhysics.FixedJoint(joint_prim)
    body0 = [str(path) for path in joint.GetBody0Rel().GetTargets()]
    body1 = [str(path) for path in joint.GetBody1Rel().GetTargets()]
    if body0 != [info.tool_link_path] or body1 != [info.body_path]:
        raise RuntimeError(
            f"payload joint targets {body0} -> {body1}, expected "
            f"[{info.tool_link_path!r}] -> [{info.body_path!r}]"
        )
    if not joint.GetLocalPos0Attr().HasAuthoredValue():
        raise RuntimeError(
            f"payload joint {info.joint_path} has no authored localPos0, so it "
            "constrains the payload to the flange origin and applies no wrist moment"
        )
    authored_offset = np.array(
        [float(v) for v in joint.GetLocalPos0Attr().Get()], dtype=np.float64
    )
    if float(np.abs(authored_offset - np.array(info.offset_local)).max()) > 1e-6:
        raise RuntimeError(
            f"payload joint localPos0 {tuple(authored_offset)} does not match the "
            f"intended flange offset {info.offset_local}"
        )
    collision = joint.GetCollisionEnabledAttr()
    if not collision.HasAuthoredValue() or bool(collision.Get()):
        raise RuntimeError(
            f"payload joint {info.joint_path} must author collisionEnabled = False; "
            "the payload overlaps the flange casting and PhysX would push them apart"
        )

    placement = UsdGeom.Xformable(body).ComputeLocalToWorldTransform(0.0)
    composed = np.array([float(placement[3][col]) for col in range(3)], dtype=np.float64)
    drift = float(np.abs(composed - np.array(info.expected_world)).max())
    if drift > tolerance:
        raise RuntimeError(
            f"payload composed at {tuple(composed)}, {drift:.4f} m from the flange "
            f"offset {info.expected_world}; an unplaced payload yanks the arm at t=0"
        )


# --------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------


def _print_pose_table(label: str, rows: tuple[CellLoad, ...]) -> None:
    """Static torque per joint at each cell's worst roll: arm term + payload term."""
    print()
    print(f"=== {label} ===")
    if not rows:
        print("    no cell solved")
        return
    names = [load.name for load in rows[0].worst.joints]
    print(
        f"{'radius':>7} {'height':>7} {'roll':>6} {'min_sv':>7}  "
        + " ".join(f"{name:>13}" for name in names)
    )
    print(
        f"{'':>7} {'':>7} {'':>6} {'':>7}  "
        + " ".join(f"{'arm  pay/ceil':>13}" for _ in names)
    )
    for row in rows:
        pose = row.worst
        cells = [
            f"{load.arm_nm:+5.2f}{load.payload_nm:+5.2f}/{load.ceiling_nm:4.2f}"
            for load in pose.joints
        ]
        flag = "" if pose.holds else "  <- OVER"
        print(
            f"{row.radius_m:>7.2f} {row.height_m:>7.2f} "
            f"{math.degrees(pose.roll_rad):>5.0f}d {pose.min_sv:>7.4f}  "
            + " ".join(f"{cell:>13}" for cell in cells)
            + flag
        )


def _print_budget_table(label: str, rows: tuple[CellLoad, ...], config: PayloadConfig) -> None:
    """Budget spent, the motor torque that implies, and the payload ceiling."""
    print()
    print(f"=== {label} ===")
    if not rows:
        print("    no cell solved")
        return
    print(
        f"{'radius':>7} {'height':>7} {'rolls':>6}  {'binds':>7} {'used':>7} "
        f"{'roll spread':>11}  {'implied motor':>26}  {'max payload':>20}"
    )
    for row in rows:
        binding = row.worst.binding
        limiter = min(row.worst.joints, key=lambda load: load.max_payload_kg)
        print(
            f"{row.radius_m:>7.2f} {row.height_m:>7.2f} {row.rolls_solved:>6d}  "
            f"{binding.name:>7} {binding.fraction * 100:>6.1f}% "
            f"{row.spread * 100:>10.1f}%  {binding.implied_motor_nm:>8.3f} N m "
            f"= {binding.implied_motor_fraction * 100:>5.0f}% of {binding.motor_model[:11]}  "
            f"{row.worst.max_payload_kg:>8.2f} kg ({limiter.name:>7})"
        )
    holds = [row for row in rows if row.worst.holds]
    ceilings = [row.worst.max_payload_kg for row in rows]
    print(
        f"    {len(holds)} of {len(rows)} cells hold {config.mass_kg:.2f} kg at every "
        f"roll; max payload over the grid {min(ceilings):.2f}..{max(ceilings):.2f} kg"
    )
    print(
        f"    vendor claims {VENDOR_NEAR_BASE_KG:.1f} kg near the base and "
        f"{VENDOR_WORKSPACE_KG:.1f} kg across the workspace; computed here at "
        f"{config.mass_kg:.2f} kg on a {config.standoff_m * 1000:.0f} mm standoff"
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mass", type=float, default=VENDOR_NEAR_BASE_KG, help="payload kg")
    parser.add_argument(
        "--standoff",
        type=float,
        default=DEFAULT_STANDOFF_M,
        help="metres past the flange the mass hangs (0 puts it at the flange origin)",
    )
    parser.add_argument(
        "--approach",
        choices=("top-down", "level", "both"),
        default="both",
        help="grasp orientation the poses are solved in",
    )
    parser.add_argument("--restarts", type=int, default=12, help="IK restarts per roll")
    parser.add_argument("--seed", type=int, default=3, help="IK restart seed")
    parser.add_argument(
        "--motor-torque-scale",
        type=float,
        default=None,
        metavar="FACTOR",
        help=(
            "scale the whole derived effort table. A FACTOR, not a torque: each joint's "
            "effort now comes from its own BOM motor, so there is no single torque to "
            "override. Never tune this to make the tables below agree with the vendor"
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    urdf_config = (
        Parol6UrdfConfig()
        if args.motor_torque_scale is None
        else Parol6UrdfConfig(motor_torque_scale=args.motor_torque_scale)
    )
    urdf_path = build_parol6_urdf(urdf_config)
    frame = flange_frame(urdf_path)
    solver = PinocchioArmIK(str(urdf_path), list(ARM_JOINT_NAMES), ee_frame=TOOL_LINK_NAME)
    config = PayloadConfig(mass_kg=args.mass, standoff_m=args.standoff)

    print()
    print("=== the effort table this is measured against ===")
    print(
        "    each joint's own BOM motor x its published reduction x its drivetrain. "
        "Motor torques and reductions are PUBLISHED; the joint->motor assignment, the "
        "efficiency values and the scale are not"
    )
    for name in ARM_JOINT_NAMES:
        motor = urdf_config.motor(name)
        print(
            f"      {name}  {motor.model:<14} {motor.holding_torque_nm:.2f} N m x "
            f"{REDUCTION_RATIOS[name]:>10.4f}:1 x "
            f"{urdf_config.drivetrain_efficiency[name]:.2f}  ->  "
            f"{urdf_config.effort_nm(name):6.2f} N m"
        )
    print(
        f"    payload: {config.mass_kg:.2f} kg at {config.standoff_m * 1000:.0f} mm past the "
        f"flange, along its derived approach axis"
    )

    rotations = {"top-down": topdown_rotation, "level": level_rotation}
    chosen = rotations if args.approach == "both" else {args.approach: rotations[args.approach]}
    for label, rotation_fn in chosen.items():
        rows = margin_sweep(
            solver,
            frame,
            config,
            rotation_fn,
            restarts=args.restarts,
            seed=args.seed,
            urdf_config=urdf_config,
        )
        _print_pose_table(f"{label}: static torque, arm term + payload term / ceiling", rows)
        _print_budget_table(
            f"{label}: budget, implied motor torque and max payload", rows, config
        )

    print()
    print("What this cannot tell you, and it is where the real claim gets decided:")
    print("  * stepper torque falls with speed -- 0.50 N m is a *holding* figure and")
    print("    there is no motor curve anywhere in the URDF;")
    print("  * the mass distribution is approximate (right total, steppers lumped at")
    print("    the joints), so the arm term carries more error than the payload term;")
    print("  * it is a 3D-printed arm with belts, and deflection and backlash under")
    print("    1 kg are a stiffness question the URDF holds no data for at all.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
