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

# A hotel lobby, built here: NVIDIA has no hotel world, so walls and floor are drawn and the furniture is NVIDIA's
# ArchVis props, referenced by URL like the worlds above. Each prop is Z-up in centimetres with no physics; it is
# scaled to metres and every mesh gets a convex-hull collider, so the robot bumps into it. ETag and size are what the
# server returned on 2026-12-16; the build checks each prop's size against HOTEL_PROP_SIZE_M.
ARCHVIS_ROOT = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/ArchVis"
HOTEL_PROPS = {  # name: (path under ARCHVIS_ROOT, ETag, bytes)
    "reception": ("Commercial/Reception/Curved_Full.usd", "55978e66b40ecd1971ee653320704805", 380366),
    "sofa": ("Residential/Furniture/Sofas/Moline.usd", "ad073c71ce7166d1b354d1dabb732ee6", 1013428),
    "armchair": ("Residential/Furniture/Chairs/Armchair.usd", "34a85317def44bd7bccbb60016549007", 966984),
    "coffee_table": ("Residential/Furniture/CoffeeTables/Midtown.usd", "c891e580b1d481d60fdc443935d2b3bd", 101521),
    "end_table": ("Residential/Furniture/EndTables/Ellendale.usd", "3fd4af4c7ba76ea00402f9292cc49bd4", 114811),
    "bench": ("Commercial/Seating/WillowBench.usd", "8886d5b63b031e929e9f6b359182fb9b", 1070455),
    "yucca": ("Residential/Plants/YuccaCane.usd", "9b8a1e2276110deff8ff804089317f73", 11613874),
    "plant_pot": ("Residential/Plants/PlantPot.usd", "ff5de004e2588b7da9111127ceb27c62", 1454119),
    "table_plant": ("Residential/Plants/Plant_02.usd", "c22d5767c3b1ae62c5eb930e5647abb4", 566151),
    "rug": ("Residential/Decor/Rugs/Rug_01.usd", "0230365063d040b1ca4264861b72b1d9", 156506),
    "painting": ("Residential/Decor/Pictures/Painting_02.usd", "e786ddac6116705c3a7e41f1c849a0e5", 116134),
    "wide_picture": ("Residential/Decor/Pictures/FramedPicture_Wide01.usd", "f9edd6359944e96049ca98992d71b967", 35572),
}
HOTEL_PROP_SIZE_M = {  # each prop's bounding box in its own frame (x, y, z), measured on 2026-12-16
    "reception": (2.13, 0.84, 1.41),
    "sofa": (2.59, 0.99, 0.97),
    "armchair": (1.12, 0.96, 0.86),
    "coffee_table": (1.01, 0.94, 0.36),
    "end_table": (0.53, 0.49, 0.69),
    "bench": (1.40, 0.46, 0.46),
    "yucca": (1.51, 1.70, 3.80),
    "plant_pot": (0.66, 0.66, 0.53),
    "table_plant": (0.45, 0.41, 0.51),
    "rug": (4.50, 3.00, 0.0),
    "painting": (0.45, 0.03, 0.52),
    "wide_picture": (0.99, 0.03, 0.45),
}
HOTEL_NO_COLLIDER = {"table_plant", "rug", "painting", "wide_picture"}  # flat, on a table or on a wall
# Where they stand (sim-only, a guess at a small lobby). The robot starts at the origin facing +x, at the entrance;
# the desk is 8 m ahead. Facing, measured from each prop's backrest or counter: the armchair faces its +x, the sofa
# its +y, the desk's guests and the pictures stand on its -y; yaw turns that about +z.
HOTEL_ROOM_M = ((-5.0, 11.0), (-7.0, 7.0), 4.5)  # inner x span, y span, wall height
HOTEL_LAYOUT = [  # (prop, x, y, z, yaw_deg)
    ("reception", 8.0, 0.0, 0.0, -90.0),  # guests' side towards the entrance
    ("wide_picture", 10.96, 0.0, 1.9, -90.0),  # on the wood panel behind the desk
    ("yucca", 9.9, 4.6, 0.0, 0.0),
    ("yucca", 9.9, -4.6, 0.0, 180.0),
    ("rug", 2.5, 4.2, 0.0, 0.0),  # the lounge, on the left
    ("sofa", 2.5, 6.1, 0.0, 180.0),  # facing the lobby
    ("coffee_table", 2.5, 4.2, 0.0, 0.0),
    ("table_plant", 2.5, 4.2, 0.36, 0.0),
    ("armchair", 0.7, 4.2, 0.0, 0.0),
    ("armchair", 4.3, 4.2, 0.0, 180.0),
    ("end_table", 0.8, 6.3, 0.0, 0.0),
    ("end_table", 4.2, 6.3, 0.0, 0.0),
    ("painting", 2.5, 6.99, 1.9, 0.0),  # above the sofa
    ("bench", 1.5, -6.5, 0.0, 0.0),  # waiting, on the right
    ("bench", 3.5, -6.5, 0.0, 0.0),
    ("plant_pot", -4.4, 2.6, 0.0, 0.0),  # either side of the doors
    ("plant_pot", -4.4, -2.6, 0.0, 0.0),
    ("plant_pot", 5.0, -6.4, 0.0, 0.0),
]
HOTEL_PILLARS = [(5.5, 3.0), (5.5, -3.0)]  # 0.6 m square columns
HOTEL_LIFTS_X = (7.4, 9.2)  # two lift doors in the right-hand wall
HOTEL_COLOURS = {  # UsdPreviewSurface (r, g, b), roughness
    "floor": ((0.58, 0.50, 0.41), 0.25),  # polished stone, warm
    "wall": ((0.93, 0.91, 0.87), 0.8),
    "panel": ((0.42, 0.27, 0.16), 0.5),  # wood
    "pillar": ((0.86, 0.84, 0.80), 0.4),
    "steel": ((0.62, 0.63, 0.65), 0.3),
    "glass": ((0.20, 0.27, 0.30), 0.1),
}
WORLD_NAMES = ("grid", *WORLDS, "hotel")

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

    if world == "hotel":
        _add_hotel(stage)
        UsdGeom.Imageable(ground).MakeInvisible()
    elif world != "grid":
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


def _add_hotel(stage, archvis_root: str = ARCHVIS_ROOT) -> None:
    """The lobby of HOTEL_LAYOUT under WORLD_PRIM: floor and walls drawn, NVIDIA's props referenced. The grid stays
    the floor's collider; the walls, pillars and props collide. Raises if a prop's size is not what was measured."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    UsdGeom.Xform.Define(stage, WORLD_PRIM)
    looks = {}
    for name, (rgb, rough) in HOTEL_COLOURS.items():
        mat = UsdShade.Material.Define(stage, f"{WORLD_PRIM}/Looks/{name}")
        shader = UsdShade.Shader.Define(stage, f"{WORLD_PRIM}/Looks/{name}/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        looks[name] = mat

    def slab(name: str, centre, size, look: str, collide: bool = True) -> None:
        cube = UsdGeom.Cube.Define(stage, f"{WORLD_PRIM}/{name}")
        cube.CreateSizeAttr().Set(1.0)
        xform = UsdGeom.Xformable(cube.GetPrim())
        xform.AddTranslateOp().Set(Gf.Vec3d(*centre))
        xform.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(looks[look])
        if collide:
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

    (x0, x1), (y0, y1), height = HOTEL_ROOM_M
    cx, cy, t = (x0 + x1) / 2, (y0 + y1) / 2, 0.2
    slab("Floor", (cx, cy, -0.005), (x1 - x0, y1 - y0, 0.01), "floor", collide=False)  # the grid is the collider
    slab("WallBack", (x1 + t / 2, cy, height / 2), (t, y1 - y0 + 2 * t, height), "wall")
    slab("WallEntrance", (x0 - t / 2, cy, height / 2), (t, y1 - y0 + 2 * t, height), "wall")
    slab("WallLeft", (cx, y1 + t / 2, height / 2), (x1 - x0, t, height), "wall")
    slab("WallRight", (cx, y0 - t / 2, height / 2), (x1 - x0, t, height), "wall")
    slab("Panel", (x1 - 0.02, cy, height / 2), (0.04, 6.0, height), "panel", collide=False)
    slab("Doors", (x0 + 0.02, cy, 1.25), (0.04, 3.0, 2.5), "glass", collide=False)
    for i, x in enumerate(HOTEL_LIFTS_X):
        slab(f"Lift{i}", (x, y0 + 0.02, 1.15), (1.1, 0.04, 2.3), "steel", collide=False)
    for i, (x, y) in enumerate(HOTEL_PILLARS):
        slab(f"Pillar{i}", (x, y, height / 2), (0.6, 0.6, height), "pillar")

    counts: dict[str, int] = {}
    for prop, x, y, z, yaw in HOTEL_LAYOUT:
        rel, size_m = HOTEL_PROPS[prop][0], HOTEL_PROP_SIZE_M[prop]
        counts[prop] = counts.get(prop, 0) + 1
        # Our placement on a parent; the asset's own root transform (Curved_Full scales itself by 1.21) stays below.
        prim = UsdGeom.Xform.Define(stage, f"{WORLD_PRIM}/Props/{prop}_{counts[prop]}")
        prim.AddTranslateOp().Set(Gf.Vec3d(x, y, z))
        prim.AddRotateZOp().Set(yaw)
        prim.AddScaleOp().Set(Gf.Vec3f(0.01, 0.01, 0.01))  # centimetres -> metres
        asset = stage.DefinePrim(prim.GetPath().AppendChild("asset"), "Xform")
        asset.GetReferences().AddReference(f"{archvis_root}/{rel}")
        meshes = [
            part
            for part in Usd.PrimRange(asset)
            if part.IsA(UsdGeom.Mesh) and UsdGeom.Mesh(part).GetPointsAttr().Get()  # YuccaCane has an empty one
        ]
        # Measured from the points in the prop's own frame (yaw undone), not from authored extents, which are stale
        # in Curved_Full: a unit mismatch or a changed asset fails here.
        lo, hi = _points_range(meshes, prim.GetPrim())
        local = (hi - lo) * 0.01
        if any(abs(a - b) > 0.05 + 0.05 * b for a, b in zip(local, size_m)):
            measured = tuple(round(float(v), 2) for v in local)
            raise RuntimeError(f"hotel prop {prop} ({rel}) measures {measured} m, not {size_m}")
        if prop not in HOTEL_NO_COLLIDER:
            for part in meshes:
                UsdPhysics.CollisionAPI.Apply(part)
                UsdPhysics.MeshCollisionAPI.Apply(part).CreateApproximationAttr().Set("convexHull")


def _points_range(meshes, frame) -> tuple[np.ndarray, np.ndarray]:
    """Min and max corner of the meshes' points in ``frame``'s own space (before its transform)."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    to_frame = np.array(cache.GetLocalToWorldTransform(frame).GetInverse())
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for mesh in meshes:
        points = np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get(), dtype=np.float64)
        m = np.array(cache.GetLocalToWorldTransform(mesh)) @ to_frame  # USD matrices act on row vectors
        p = np.c_[points, np.ones(len(points))] @ m
        lo, hi = np.minimum(lo, p[:, :3].min(0)), np.maximum(hi, p[:, :3].max(0))
    return lo, hi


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
