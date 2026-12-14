"""The stage: Isaac Sim's default blue grid (vendored), a light and Kosha; for the base check, two ramps and a
kinematic step; for driving, one of NVIDIA's indoor worlds. Pure Python plus pxr inside functions."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from kosha.piper_x import REPO_ROOT

WORLD_ROBOT = "/World/kosha"
GROUND_PRIM = "/World/defaultGroundPlane"
# Isaac Sim's own Isaac/Environments/Grid/default_environment.usd, vendored byte-identical (assets/Grid/SOURCE.md).
GRID_USD = REPO_ROOT / "assets" / "Grid" / "default_environment.usd"
GRID_COLLIDER = f"{GROUND_PRIM}/GroundPlane/CollisionPlane"
ASSUMED_FLOOR_FRICTION = (0.8, 0.7)  # a hard floor

# NVIDIA's indoor worlds for driving and recording, from the Isaac Sim 6.2 asset server. The version folder pins
# them; the ETag and size are what the server returned on 2026-12-14 (re-check them when bumping the version).
ASSET_ROOT = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/Environments"
WORLDS = {
    "warehouse": ("Simple_Warehouse/full_warehouse.usd", "c83ab9aee052bfabddad301d51c098c5", 7083696),
    "office": ("Office/office.usd", "5653f721610b9f706be94121759bb8f3", 330741),
    "hospital": ("Hospital/hospital.usd", "01fe0380633de14fcfd90ce1567daf10", 152695),
}
WORLD_PRIM = "/World/Environment"

# The base check's terrain, off to the side so the default view shows only the robot. Two ramp lanes (SPEC §5.4:
# 6 deg, the steepest ramp it must climb at rated torque, and 10 deg) and a kinematic step for door thresholds.
RAMP_PRIM = "/World/Terrain/Ramp{deg:g}"
STEP_PRIM = "/World/Terrain/Step"
RAMP_LANES_Y = {6.0: -4.0, 10.0: -7.0}
STEP_LANE_Y = 4.0
RAMP_FOOT_X = 1.5
STEP_EDGE_X = 1.5
RAMP_LENGTH_M = 3.0
RAMP_WIDTH_M = 1.5
STEP_SIZE_M = (1.5, 1.5, 0.2)


def build_stage(stage, robot_usd: str | Path, *, terrain: bool = False, world: str = "grid") -> None:
    """Physics scene, the floor, a dome light and the robot at the origin. Everything physical is authored here,
    before World() exists."""
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    scene = UsdPhysics.Scene.Define(stage, Sdf.Path("/World/PhysicsScene"))
    scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
    scene.CreateGravityMagnitudeAttr().Set(9.81)

    floor = UsdShade.Material.Define(stage, "/World/PhysicsMaterials/floor")
    api = UsdPhysics.MaterialAPI.Apply(floor.GetPrim())
    api.CreateStaticFrictionAttr().Set(ASSUMED_FLOOR_FRICTION[0])
    api.CreateDynamicFrictionAttr().Set(ASSUMED_FLOOR_FRICTION[1])
    api.CreateRestitutionAttr().Set(0.0)

    if not GRID_USD.is_file():
        raise FileNotFoundError(f"{GRID_USD} is missing; it is tracked in git, so restore it")
    ground = stage.DefinePrim(Sdf.Path(GROUND_PRIM), "Xform")
    ground.GetReferences().AddReference(str(GRID_USD))
    collider = stage.GetPrimAtPath(GRID_COLLIDER)
    if not collider.IsValid() or not collider.HasAPI(UsdPhysics.CollisionAPI):
        raise RuntimeError(f"{GRID_USD} no longer carries a collider at {GRID_COLLIDER}")
    UsdShade.MaterialBindingAPI.Apply(collider).Bind(floor, UsdShade.Tokens.weakerThanDescendants, "physics")

    if world != "grid":
        rel, _, _ = WORLDS[world]
        env = stage.DefinePrim(Sdf.Path(WORLD_PRIM), "Xform")
        env.GetReferences().AddReference(f"{ASSET_ROOT}/{rel}")
        # The worlds bring their own floor at z = 0; the grid stays under it as the collider of record.
        UsdGeom.Imageable(ground).MakeInvisible()

    dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/DomeLight"))
    dome.CreateIntensityAttr().Set(800.0)

    robot = stage.DefinePrim(Sdf.Path(WORLD_ROBOT), "Xform")
    robot.GetReferences().AddReference(str(robot_usd))

    if terrain:
        _add_terrain(stage, floor)


def _box(stage, floor, path: str, centre, size, angle_y_deg: float = 0.0):
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr().Set(1.0)
    cube.CreateDisplayColorAttr().Set([Gf.Vec3f(0.45, 0.47, 0.5)])
    xform = UsdGeom.Xformable(cube.GetPrim())
    xform.AddTranslateOp().Set(Gf.Vec3d(*centre))
    xform.AddRotateYOp().Set(angle_y_deg)
    xform.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(floor, UsdShade.Tokens.weakerThanDescendants, "physics")
    return cube.GetPrim()


def _add_terrain(stage, floor) -> None:
    from pxr import UsdPhysics

    for deg, lane_y in RAMP_LANES_Y.items():
        # The top face starts at the floor at RAMP_FOOT_X and rises towards +x. USD's rotateY turns +x towards -z,
        # so climbing towards +x is a negative angle. A flat landing continues from the top.
        theta = math.radians(deg)
        thickness = 0.2
        top_mid = np.array(
            [RAMP_FOOT_X + RAMP_LENGTH_M / 2 * math.cos(theta), lane_y, RAMP_LENGTH_M / 2 * math.sin(theta)]
        )
        normal = np.array([-math.sin(theta), 0.0, math.cos(theta)])
        centre = top_mid - normal * thickness / 2
        _box(
            stage,
            floor,
            RAMP_PRIM.format(deg=deg),
            tuple(float(v) for v in centre),
            (RAMP_LENGTH_M, RAMP_WIDTH_M, thickness),
            -deg,
        )
        top = RAMP_LENGTH_M * math.sin(theta)
        end_x = RAMP_FOOT_X + RAMP_LENGTH_M * math.cos(theta)
        _box(
            stage,
            floor,
            RAMP_PRIM.format(deg=deg) + "Landing",
            (end_x + 1.0, lane_y, top / 2),
            (2.0, RAMP_WIDTH_M, top),
        )

    # Kinematic, so the check sets its height per trial by moving it: its top sits at z = height.
    step = _box(stage, floor, STEP_PRIM, step_centre(0.0), STEP_SIZE_M)
    UsdPhysics.RigidBodyAPI.Apply(step).CreateKinematicEnabledAttr().Set(True)


def ramp_top_m(deg: float) -> float:
    return RAMP_LENGTH_M * math.sin(math.radians(deg))


def step_centre(height: float) -> tuple[float, float, float]:
    return (STEP_EDGE_X + STEP_SIZE_M[0] / 2, STEP_LANE_Y, height - STEP_SIZE_M[2] / 2)


def find_articulation_root(stage, root: str = WORLD_ROBOT) -> str:
    """The one prim under ``root`` carrying ``PhysicsArticulationRootAPI``."""
    from pxr import UsdPhysics

    roots = [
        str(prim.GetPath())
        for prim in stage.Traverse()
        if str(prim.GetPath()).startswith(root) and prim.HasAPI(UsdPhysics.ArticulationRootAPI)
    ]
    if len(roots) != 1:
        raise RuntimeError(f"expected one articulation root under {root}, found {roots}")
    return roots[0]


def as_numpy(value) -> np.ndarray:
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value, dtype=np.float64)


def quat_wxyz_to_matrix(quat) -> np.ndarray:
    w, x, y, z = (float(v) for v in as_numpy(quat))
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def yaw_of(rotation: np.ndarray) -> float:
    return math.atan2(rotation[1, 0], rotation[0, 0])
