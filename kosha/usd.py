"""kosha.urdf -> kosha.usda: Isaac Lab's URDF importer (Isaac Sim 6.2's importer 3.0), then Kosha's physics authored
into the same file and read back. Needs a running Kit app (isaacpy scripts/kosha_build.py, or any script that calls
build_usd() after launching the app).

The importer writes one flat USD (run_asset_transformer off): links nest under /kosha/Geometry, joints sit under
/kosha/Physics, each URDF <collision> becomes `<name>_1` beside its visual `<name>`. It leaves every drive at zero
gains and infinite force and drops <mimic>; this module authors:
- the wheels' velocity drives and the suspension springs (SPEC §5);
- every arm joint's PD drive and both fingers' (SPEC §3);
- frictionless casters, rubber tyres;
- a convex decomposition of each finger, whose single hull would fill the gap between its jaw and the carriage;
- the articulation's solver settings and self-collision.
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path

from kosha import robot as R

ROOT = "/kosha"
BASE = f"{ROOT}/Geometry/base_link"
JOINTS = f"{ROOT}/Physics"
DEG_PER_RAD = 180.0 / math.pi
SOLVER_ITERATIONS = (32, 4)  # position, velocity: the sprung wheels and the arms' long chains
FINGER_DECOMPOSITION = {"max_hulls": 16, "hull_vertices": 32, "voxels": 500000, "error_pct": 1.0}
FRICTIONLESS = (0.0, 0.0)


def drives() -> dict[str, dict]:
    """Every driven joint: kind (angular/linear), stiffness, damping, max force, target position.
    Angular gains here are per radian; _author converts them to USD's per-degree units."""
    out = {}
    for side in R.SIDES:
        out[f"{side}_wheel_joint"] = {
            "kind": "angular",
            "stiffness": 0.0,
            "damping": R.ASSUMED_WHEEL_SPEED_GAIN,
            "max_force": R.WHEEL_PEAK_NM,
            "target": 0.0,
            "max_velocity_deg": R.WHEEL_MAX_RPM * 360.0 / 60.0,
        }
        out[f"{side}_suspension"] = {
            "kind": "linear",
            "stiffness": R.SUSPENSION_K_N_PER_M,
            "damping": R.ASSUMED_SUSPENSION_DAMPING_N_S_PER_M,
            "max_force": 1.0e4,
            # the spring's rest point sits below the floor: at q = 0 it pushes the preload
            "target": -R.SUSPENSION_PRELOAD_N / R.SUSPENSION_K_N_PER_M,
        }
        for joint, (kp, kd, effort) in R.ASSUMED_ARM_GAINS.items():
            out[f"{side}_{joint}"] = {
                "kind": "angular",
                "stiffness": kp,
                "damping": kd,
                "max_force": effort,
                "target": 0.0,
            }
        for joint in R.FINGER_JOINTS:
            kp, kd, effort = R.FINGER_GAINS
            out[f"{side}_{joint}"] = {
                "kind": "linear",
                "stiffness": kp,
                "damping": kd,
                "max_force": effort,
                "target": 0.0,
            }
    return out


def _usd_gain(spec: dict, key: str) -> float:
    return spec[key] / DEG_PER_RAD if spec["kind"] == "angular" else spec[key]


def _usd_target(spec: dict) -> float:
    return spec["target"] * DEG_PER_RAD if spec["kind"] == "angular" else spec["target"]


def build_usd() -> Path:
    """Convert, author, verify. Returns the USD path (also written to robot.USD_MARKER)."""
    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

    urdf = R.write_urdf()
    # The importer won't overwrite: with an old kosha/ there it writes kosha_1/. The folder is generated.
    shutil.rmtree(R.USD_DIR, ignore_errors=True)
    gains = UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)
    cfg = UrdfConverterCfg(
        asset_path=str(urdf),
        usd_dir=str(R.USD_DIR),
        fix_base=False,
        merge_fixed_joints=False,  # keep the grasp and sensor frames, and each arm's base as its own body
        self_collision=True,
        force_usd_conversion=True,
        run_asset_transformer=False,  # one flat file, so the physics below can be authored into it
        run_multi_physics_conversion=False,
        joint_drive=UrdfConverterCfg.JointDriveCfg(gains=gains, target_type="position"),
    )
    usd = Path(UrdfConverter(cfg).usd_path)
    _author(usd)
    verify(usd)
    R.USD_MARKER.write_text(f"{usd}\n")
    return usd


def _material(stage, path: str, friction: tuple[float, float], combine: str):
    from pxr import PhysxSchema, UsdPhysics, UsdShade

    material = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr().Set(friction[0])
    api.CreateDynamicFrictionAttr().Set(friction[1])
    api.CreateRestitutionAttr().Set(0.0)
    physx = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
    physx.CreateFrictionCombineModeAttr().Set(combine)
    return material


def _bind(prim, material) -> None:
    from pxr import UsdShade

    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")


def collider(stage, link_prim, name: str):
    prim = stage.GetPrimAtPath(f"{link_prim}/{name}_1")
    if not prim.IsValid():
        raise RuntimeError(f"no collider {name}_1 under {link_prim}")
    return prim


def link_path(stage, name: str) -> str:
    """The prim of URDF link `name` (links nest by parent, so search)."""
    if name == "base_link":
        return BASE
    for prim in stage.Traverse():
        if prim.GetName() == name and str(prim.GetPath()).startswith(BASE):
            return str(prim.GetPath())
    raise RuntimeError(f"no link {name} in the USD")


def _author(usd: Path) -> None:
    from pxr import PhysxSchema, Usd, UsdPhysics

    stage = Usd.Stage.Open(str(usd))
    base = stage.GetPrimAtPath(BASE)
    if not base.HasAPI(UsdPhysics.ArticulationRootAPI):
        raise RuntimeError(f"{BASE} is not the articulation root")
    art = PhysxSchema.PhysxArticulationAPI.Apply(base)
    art.CreateSolverPositionIterationCountAttr().Set(SOLVER_ITERATIONS[0])
    art.CreateSolverVelocityIterationCountAttr().Set(SOLVER_ITERATIONS[1])
    art.CreateSleepThresholdAttr().Set(0.0)
    art.CreateStabilizationThresholdAttr().Set(0.0)
    art.CreateEnabledSelfCollisionsAttr().Set(True)

    for name, spec in drives().items():
        prim = stage.GetPrimAtPath(f"{JOINTS}/{name}")
        if not prim.IsValid():
            raise RuntimeError(f"no joint {name} in the USD")
        drive = UsdPhysics.DriveAPI.Apply(prim, spec["kind"])
        drive.CreateTypeAttr().Set("force")
        drive.CreateStiffnessAttr().Set(_usd_gain(spec, "stiffness"))
        drive.CreateDampingAttr().Set(_usd_gain(spec, "damping"))
        drive.CreateMaxForceAttr().Set(spec["max_force"])
        drive.CreateTargetPositionAttr().Set(_usd_target(spec))
        drive.CreateTargetVelocityAttr().Set(0.0)
        if "max_velocity_deg" in spec:
            PhysxSchema.PhysxJointAPI.Apply(prim).CreateMaxJointVelocityAttr().Set(spec["max_velocity_deg"])

    looks = f"{ROOT}/PhysicsMaterials"
    frictionless = _material(stage, f"{looks}/caster", FRICTIONLESS, "min")
    rubber = _material(stage, f"{looks}/tyre", R.ASSUMED_RUBBER_FRICTION, "average")
    for corner in ("fl", "fr", "rl", "rr"):
        _bind(collider(stage, BASE, f"caster_{corner}"), frictionless)
    for side in R.SIDES:
        _bind(collider(stage, link_path(stage, f"{side}_wheel"), f"{side}_tyre"), rubber)
        for finger in ("gripper_link1", "gripper_link2"):
            prim = collider(stage, link_path(stage, f"{side}_{finger}"), finger)
            UsdPhysics.MeshCollisionAPI(prim).CreateApproximationAttr().Set("convexDecomposition")
            api = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)
            api.CreateMaxConvexHullsAttr().Set(FINGER_DECOMPOSITION["max_hulls"])
            api.CreateHullVertexLimitAttr().Set(FINGER_DECOMPOSITION["hull_vertices"])
            api.CreateVoxelResolutionAttr().Set(FINGER_DECOMPOSITION["voxels"])
            api.CreateErrorPercentageAttr().Set(FINGER_DECOMPOSITION["error_pct"])
            api.CreateShrinkWrapAttr().Set(True)
    stage.GetRootLayer().Save()


def verify(usd: Path) -> None:
    """Every authored value read back off a fresh open of the file; raises on any mismatch."""
    from pxr import PhysxSchema, Usd, UsdPhysics, UsdShade

    stage = Usd.Stage.Open(str(usd))
    problems = []

    def close(a, b, name):
        if not math.isclose(float(a), float(b), rel_tol=1e-5, abs_tol=1e-9):
            problems.append(f"{name}: {a} != {b}")

    for name, spec in drives().items():
        drive = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(f"{JOINTS}/{name}"), spec["kind"])
        close(drive.GetStiffnessAttr().Get(), _usd_gain(spec, "stiffness"), f"{name} stiffness")
        close(drive.GetDampingAttr().Get(), _usd_gain(spec, "damping"), f"{name} damping")
        close(drive.GetMaxForceAttr().Get(), spec["max_force"], f"{name} maxForce")
        close(drive.GetTargetPositionAttr().Get(), _usd_target(spec), f"{name} target")
    for side in R.SIDES:
        joint = UsdPhysics.PrismaticJoint(stage.GetPrimAtPath(f"{JOINTS}/{side}_suspension"))
        close(joint.GetLowerLimitAttr().Get(), R.SUSPENSION_TRAVEL_M[0], f"{side} suspension lower")
        close(joint.GetUpperLimitAttr().Get(), R.SUSPENSION_TRAVEL_M[1], f"{side} suspension upper")
        tyre = collider(stage, link_path(stage, f"{side}_wheel"), f"{side}_tyre")
        bound = UsdShade.MaterialBindingAPI(tyre).GetDirectBinding("physics").GetMaterial().GetPrim()
        close(bound.GetAttribute("physics:staticFriction").Get(), R.ASSUMED_RUBBER_FRICTION[0], f"{side} tyre")
    caster = UsdShade.MaterialBindingAPI(collider(stage, BASE, "caster_fl")).GetDirectBinding("physics")
    close(caster.GetMaterial().GetPrim().GetAttribute("physics:dynamicFriction").Get(), 0.0, "caster friction")
    art = PhysxSchema.PhysxArticulationAPI(stage.GetPrimAtPath(BASE))
    close(art.GetSolverPositionIterationCountAttr().Get(), SOLVER_ITERATIONS[0], "solver iterations")
    if not art.GetEnabledSelfCollisionsAttr().Get():
        problems.append("self-collision off")
    total = sum(
        float(UsdPhysics.MassAPI(p).GetMassAttr().Get() or 0.0)
        for p in stage.Traverse()
        if p.HasAPI(UsdPhysics.MassAPI)
    )
    close(round(total, 3), round(R.mass_summary().total_kg, 3), "total mass")
    if problems:
        raise RuntimeError("kosha.usda does not hold what was authored:\n  " + "\n  ".join(problems))
    print(f"[kosha] verified {usd}: {len(drives())} drives, materials, {total:.2f} kg")


def usd_path() -> str:
    if not R.USD_MARKER.is_file():
        raise SystemExit(f"{R.USD_MARKER} missing: run `isaacpy -m kosha.robot --usd` first")
    return R.USD_MARKER.read_text().strip()
