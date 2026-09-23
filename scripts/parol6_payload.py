"""Can the PAROL6 hold 1 kg? Static joint torque against the derived effort table, computed with Pinocchio rather than by hanging a mass in PhysX.
``motor_torque_scale`` must never be retuned to make these tables agree with the vendor -- that would turn the branch's one independent check into a tautology."""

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

# ASSUMED: no tool is grafted, so flange_frame() reports offset 0.0 -- this stands
# in for where a real SSG-48 grasp would put the mass.
DEFAULT_STANDOFF_M = 0.10

# Relative to base_link. Spans the working annulus and runs one cell past it,
# because the rim is where the shoulder budget is spent.
SWEEP_RADII = (0.12, 0.18, 0.24, 0.30, 0.34)
# The low end is the measured top-down tracking floor; the high end is well inside
# MAX_HEIGHT_ABOVE_BASE_M 0.4721.
SWEEP_HEIGHTS = (0.08, 0.10, 0.20, 0.30)

PAYLOAD_PATH = "/World/Payload"
PAYLOAD_JOINT_PATH = "/World/Payload_joint"


@dataclass(frozen=True)
class PayloadConfig:
    """A mass hung off the flange, and where it hangs.
    Deliberately no zero-mass config -- the payload-free baseline is the absence of a payload, not a zero-mass rigid body PhysX would have to invent an inertia for."""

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
    ``arm_nm`` and ``payload_per_kg_nm`` are kept separate -- they carry different amounts of uncertainty."""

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
        The falsifiable output of this module: a hardware spec, not a sim result."""
        return abs(self.total_nm) / (self.reduction * self.efficiency)

    @property
    def implied_motor_fraction(self) -> float:
        """...as a share of what THIS joint's BOM motor actually holds.
        A value over 1.0 says this pose demands more than the datasheet holds, for a named part -- refutable by a datasheet, not by a simulator."""
        return self.implied_motor_nm / self.motor_holding_nm

    @property
    def max_payload_kg(self) -> float:
        """Largest payload this joint alone admits here, ``inf`` if it is unloaded.
        Solves ``|arm + m * k| <= ceiling`` for the largest ``m >= 0``; signed because a payload can unload a joint as easily as load it."""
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
    Margin is taken at the WORST roll, not the best-conditioned one -- a payload claim must hold for whatever pose the operator lands on, not just the best one."""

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
    Kept separate from ``tcp_offset_vector()``: that returns zero because there is no tool, and this must not silently inherit a zero that belongs to a different question."""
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
    Sign follows ``pin.computeStaticTorque``: ``g(q) - J^T f_ext``, so both terms come out as the torque the actuator must supply."""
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
    Each roll is solved separately rather than fanned internally, since the best-conditioned roll is the wrong end of the distribution for a margin."""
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


# USD authoring for parol6_sim_check's --payload; pxr stays function-local so this
# module stays importable by pytest with no SimulationApp.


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
    Must author the joint's local frames explicitly -- a defaulted ``localPos0`` puts the payload at the flange origin with no lever arm, silently zeroing the wrist load."""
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
    Guards specifically against a defaulted ``localPos0``: such a joint composes cleanly and reports fine while applying no moment to the wrist."""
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


# Report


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
