"""The stage: Isaac Sim's default blue grid, a light and the robot; for the base check, a ramp and a step.
Pure Python plus pxr inside functions; nothing here starts Isaac Sim."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from xplus.so101 import REPO_ROOT

WORLD_ROBOT = "/World/xplus"
GROUND_PRIM = "/World/defaultGroundPlane"
# Isaac Sim's own Isaac/Environments/Grid/default_environment.usd, the file add_default_ground_plane
# loads; vendored byte-identical (assets/Grid/SOURCE.md), so the grid needs no network.
GRID_USD = REPO_ROOT / "assets" / "Grid" / "default_environment.usd"
GRID_COLLIDER = f"{GROUND_PRIM}/GroundPlane/CollisionPlane"
# ASSUMED: a hard floor; rubber on it grips at about this (the tyres' own material is in robot.py).
ASSUMED_FLOOR_FRICTION = (0.8, 0.7)

# The base check's terrain, well off to the side so the default view shows only the robot.
RAMP_PRIM = "/World/Terrain/Ramp"
STEP_PRIM = "/World/Terrain/Step"
RAMP_LANE_Y = -4.0
STEP_LANE_Y = 4.0
RAMP_FOOT_X = 1.0
STEP_EDGE_X = 1.0
RAMP_LENGTH_M = 2.5
STEP_SIZE_M = (1.2, 1.2, 0.2)


def build_stage(stage, robot_usd: Path, *, terrain_ramp_deg: float | None = None) -> None:
    """Physics scene, the grid, a dome light and the robot at the origin. ``terrain_ramp_deg`` adds
    the ramp and a kinematic step box; both are authored here, before World() exists."""
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    scene = UsdPhysics.Scene.Define(stage, Sdf.Path("/World/PhysicsScene"))
    scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
    scene.CreateGravityMagnitudeAttr().Set(9.81)

    if not GRID_USD.is_file():
        raise FileNotFoundError(f"{GRID_USD} is missing; it is tracked in git, so restore it")
    ground = stage.DefinePrim(Sdf.Path(GROUND_PRIM), "Xform")
    ground.GetReferences().AddReference(str(GRID_USD))
    collider = stage.GetPrimAtPath(GRID_COLLIDER)
    if not collider.IsValid() or not collider.HasAPI(UsdPhysics.CollisionAPI):
        raise RuntimeError(f"{GRID_USD} no longer carries a collider at {GRID_COLLIDER}")
    floor = UsdShade.Material.Define(stage, "/World/PhysicsMaterials/floor")
    api = UsdPhysics.MaterialAPI.Apply(floor.GetPrim())
    api.CreateStaticFrictionAttr().Set(ASSUMED_FLOOR_FRICTION[0])
    api.CreateDynamicFrictionAttr().Set(ASSUMED_FLOOR_FRICTION[1])
    api.CreateRestitutionAttr().Set(0.0)
    UsdShade.MaterialBindingAPI.Apply(collider).Bind(floor, UsdShade.Tokens.weakerThanDescendants, "physics")

    dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/DomeLight"))
    dome.CreateIntensityAttr().Set(600.0)

    robot = stage.DefinePrim(Sdf.Path(WORLD_ROBOT), "Xform")
    robot.GetReferences().AddReference(str(robot_usd))

    if terrain_ramp_deg is not None:
        _add_terrain(stage, floor, terrain_ramp_deg)


def _add_terrain(stage, floor, ramp_deg: float) -> None:
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    def box(path: str, centre, size, angle_y_deg: float = 0.0):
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

    # The ramp's top face starts at the floor at RAMP_FOOT_X and rises towards +x. USD's rotateY
    # turns +x towards -z, so climbing towards +x is a negative angle.
    theta = math.radians(ramp_deg)
    thickness = 0.2
    top_mid = np.array(
        [RAMP_FOOT_X + RAMP_LENGTH_M / 2 * math.cos(theta), RAMP_LANE_Y, RAMP_LENGTH_M / 2 * math.sin(theta)]
    )
    normal = np.array([-math.sin(theta), 0.0, math.cos(theta)])
    centre = top_mid - normal * thickness / 2
    box(RAMP_PRIM, tuple(float(v) for v in centre), (RAMP_LENGTH_M, 1.2, thickness), -ramp_deg)

    # The step is kinematic so the check can set its height per trial by moving it: its top sits at
    # z = height, the rest of it below the floor.
    step = box(STEP_PRIM, step_centre(0.0), STEP_SIZE_M)
    body = UsdPhysics.RigidBodyAPI.Apply(step)
    body.CreateKinematicEnabledAttr().Set(True)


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


def quat_to_matrix(quat) -> np.ndarray:
    """Rotation matrix from Isaac's (w, x, y, z) world-pose quaternion."""
    w, x, y, z = (float(v) for v in as_numpy(quat))
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
