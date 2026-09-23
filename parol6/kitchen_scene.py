"""The kitchen counter and sink the PAROL6 stands on.
Brought across from the `gamepad` branch with the B601 replaced by a zucchini sized to fit the SSG-48's 47.4 mm jaw gap."""

from __future__ import annotations

import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
KITCHEN_DIR = REPO_ROOT / "assets" / "kitchen"
SCENE_USDA = KITCHEN_DIR / "counter_with_sink.usda"

SIMREADY_ROOT = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/"
    "SimReady/Residential/Kitchen"
)
# (cache subdirectory, upstream directory, root asset, textures actually
# referenced by that asset's own materials.usda)
_BUNDLES = (
    (
        "counter_a01",
        f"{SIMREADY_ROOT}/Counters/Counter_A01",
        "sm_fixture_counter_a01_01.usd",
        (
            "t_counter_a01_alb.png", "t_counter_a01_nor.png", "t_counter_a01_orm.png",
            "t_metal_chrome_a01_tile_alb.png", "t_metal_chrome_a01_tile_nor.png",
            "t_metal_chrome_a01_tile_orm.png", "t_metal_glossy_a01_tile_alb.png",
            "t_metal_glossy_a01_tile_nor.png", "t_metal_glossy_a01_tile_orm.png",
            "t_metal_paintedGlossy_white_a01_tile_alb.png",
            "t_metal_paintedGlossy_white_a01_tile_nor.png",
            "t_metal_paintedGlossy_white_a01_tile_orm.png",
            "t_plastic_glossy_white_a01_tile_alb.png",
            "t_plastic_glossy_white_a01_tile_nor.png",
            "t_plastic_glossy_white_a01_tile_orm.png",
        ),
    ),
    (
        "sink_basin_a01",
        f"{SIMREADY_ROOT}/Fixtures/Sink_Basin_A01",
        "sm_fixture_sink_basin_a01_01.usd",
        (
            "t_metal_aluminiumBrushed_e01_tile_alb.png",
            "t_metal_aluminiumBrushed_e01_tile_nor.png",
            "t_metal_aluminiumBrushed_e01_tile_orm.png",
            "t_metal_aluminiumClean_a01_tile_alb.png",
            "t_metal_aluminiumClean_a01_tile_nor.png",
            "t_metal_aluminiumClean_a01_tile_orm.png",
            "t_metal_steelStainless_a01_tile_alb.png",
            "t_metal_steelStainless_a01_tile_nor.png",
            "t_metal_steelStainless_a01_tile_orm.png",
        ),
    ),
)
# The payload chain each bundle composes from; textures are ``../Textures/<name>.png`` (capital T -- lowercase 404s).
_PAYLOADS = (
    "payloads/base.usda", "payloads/instances.usda", "payloads/materials.usda",
    "payloads/robot.usda", "payloads/geometries.usd",
    "payloads/Physics/physics.usda", "payloads/Physics/physx.usda",
)

KITCHEN_ROOT = "/World/CounterWithSink"
COUNTER_BODY_PATH = f"{KITCHEN_ROOT}/Counter/Geometry/body_01_obj_00"
SINK_BODY_PATH = f"{KITCHEN_ROOT}/Sink/Geometry/fixture_sinkBasin_01_obj_00"

# Read straight out of the scene file rather than re-measured: same counter, same place as the old arm.
COUNTER_TOP_Z = 0.9271005392074585

# Measured with UsdGeom.BBoxCache on the composed scene: it is a hole in the work surface, not cosmetic.
# A body placed over it drops 0.164 m into the basin (floor at 0.7029) instead of resting on the counter.
SINK_OPENING_X = (-0.2620, 0.2289)
SINK_OPENING_Y = (-0.6647, 0.0551)
SINK_BASIN_Z = 0.7029


def is_over_the_sink(x: float, y: float) -> bool:
    """Is this world point over the basin rather than over solid countertop?"""
    return (
        SINK_OPENING_X[0] <= x <= SINK_OPENING_X[1]
        and SINK_OPENING_Y[0] <= y <= SINK_OPENING_Y[1]
    )
ROBOT_MOUNT_XY = (0.003746023867279291, 0.6600190997123718)

# Duplicated from parol6_gripper's measured 0.0474 m gap rather than imported, so this module stays arm-agnostic.
PRODUCE_PATH = f"{KITCHEN_ROOT}/sm_food_produce_zucchini_a01_01"
GRASPABLE_WIDTH_M = 0.0414


def ensure_kitchen_assets() -> Path:
    """Fetch both SimReady bundles into ``assets/kitchen/``; return the scene file."""
    for name, upstream, root_asset, textures in _BUNDLES:
        cache = KITCHEN_DIR / name
        wanted = [(root_asset, cache / root_asset)]
        wanted += [(p, cache / p) for p in _PAYLOADS]
        wanted += [(f"Textures/{t}", cache / "Textures" / t) for t in textures]
        missing = [(rel, path) for rel, path in wanted if not path.is_file()]
        if not missing:
            continue
        print(f"[kitchen_scene] fetching {name} into {cache}", flush=True)
        for rel, path in missing:
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"{upstream}/{rel}"
            try:
                with urllib.request.urlopen(url, timeout=180) as response, path.open("wb") as handle:
                    handle.write(response.read())
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(f"could not fetch kitchen asset {url}: {exc}") from exc
            print(f"[kitchen_scene]   {rel} ({path.stat().st_size} bytes)", flush=True)
    if not SCENE_USDA.is_file():
        raise FileNotFoundError(f"kitchen scene file is missing: {SCENE_USDA}")
    return SCENE_USDA


def _deinstance_subtree(stage: object, root_path: str) -> None:
    """Clear instanceable flags throughout a subtree.
    USD refuses to author any opinion on an instance proxy; repeated since clearing one can expose more."""
    from pxr import Usd

    while True:
        root = stage.GetPrimAtPath(root_path)
        if not root or not root.IsValid():
            return
        for prim in Usd.PrimRange(root):
            if prim.IsInstanceable():
                prim.SetInstanceable(False)
                break
        else:
            return


def _fix_counter_collision_offsets(stage: object) -> None:
    """Normalize the counter's ``-inf`` authored contact/rest offsets."""
    from pxr import PhysxSchema

    _deinstance_subtree(stage, COUNTER_BODY_PATH)
    mesh_path = f"{COUNTER_BODY_PATH}/body_01_mesh_00"
    mesh = stage.GetPrimAtPath(mesh_path)
    if not mesh or not mesh.IsValid():
        raise RuntimeError(f"Missing counter collision mesh: {mesh_path}")
    physx_collision = PhysxSchema.PhysxCollisionAPI(mesh)
    if not physx_collision:
        physx_collision = PhysxSchema.PhysxCollisionAPI.Apply(mesh)
    physx_collision.CreateContactOffsetAttr().Set(0.005)
    physx_collision.CreateRestOffsetAttr().Set(0.0)
    print(
        f"[kitchen_scene] counter collision offsets normalized: {mesh_path} "
        "contactOffset=0.005 restOffset=0.0 (was -inf/-inf)",
        flush=True,
    )


def _anchor_fixture_to_world(stage: object, prim_path: str, joint_path: str) -> None:
    """Pin a fixture so it cannot move. Kinematic, not a fixed joint.
    A fixed joint still lets contacts push the body a little (measured 0.432 mm buzz with PBD fluid); kinematic can't move at all."""
    from pxr import UsdPhysics

    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        raise RuntimeError(f"Cannot anchor missing prim: {prim_path}")
    # USD refuses any opinion on an instance proxy, and these bundles arrive
    # instanceable -- the same reason the collider fixes need this.
    _deinstance_subtree(stage, prim_path)
    rigid_body = UsdPhysics.RigidBodyAPI(prim)
    if not rigid_body:
        rigid_body = UsdPhysics.RigidBodyAPI.Apply(prim)
    rigid_body.CreateKinematicEnabledAttr().Set(True)
    disabled = _disable_fixture_joints(stage, prim_path)
    print(
        f"[kitchen_scene] pinned {prim_path} as a kinematic body"
        + (f", disabling {disabled} of its own joints" if disabled else ""),
        flush=True,
    )


def _disable_fixture_joints(stage: object, body_path: str) -> int:
    """Turn off the joints inside a pinned fixture. Returns how many.
    PhysX can't put a kinematic body in an articulation, so the counter bundle's own drawer joints must be disabled."""
    from pxr import Usd, UsdPhysics

    # The joints are siblings of Geometry under the asset root, not children of the
    # body, so walk up to the asset and search from there.
    root_path = body_path.rsplit("/Geometry/", 1)[0]
    root = stage.GetPrimAtPath(root_path)
    if not root or not root.IsValid():
        return 0
    count = 0
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        joint = UsdPhysics.Joint(prim)
        if not joint:
            continue
        joint.CreateJointEnabledAttr().Set(False)
        prim.SetActive(False)
        count += 1
    return count


def _fix_produce_physics(stage: object) -> None:
    """Make the produce graspable: convex collision, and a mass that matches its size.
    Scaling a SimReady asset leaves two silent faults: an SDF collider (unsupported against the gripper's own SDF jaws) and an unrescaled mass."""
    from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

    root = stage.GetPrimAtPath(PRODUCE_PATH)
    if not root or not root.IsValid():
        return
    # USD refuses any opinion on an instance proxy, and this asset arrives instanceable -- same helper the counter needs.
    _deinstance_subtree(stage, PRODUCE_PATH)

    scale = 1.0
    ops = UsdGeom.Xformable(root).GetOrderedXformOps()
    for op in ops:
        if op.GetOpName() == "xformOp:scale":
            value = op.Get()
            if value is not None:
                scale = float(value[0])

    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr()
            if approximation.Get() == "sdf":
                approximation.Set("convexHull")
                if prim.HasAPI(PhysxSchema.PhysxSDFMeshCollisionAPI):
                    prim.RemoveAPI(PhysxSchema.PhysxSDFMeshCollisionAPI)
                print(
                    f"[kitchen_scene] produce collider sdf -> convexHull on "
                    f"{prim.GetName()}: the SSG-48's jaws are SDF too, and PhysX does "
                    "not support SDF against SDF -- the jaws stop on nothing",
                    flush=True,
                )
        if prim.HasAPI(UsdPhysics.MassAPI) and abs(scale - 1.0) > 1e-6:
            mass_attr = UsdPhysics.MassAPI(prim).GetMassAttr()
            mass = mass_attr.Get()
            if mass:
                corrected = float(mass) * scale ** 3
                mass_attr.Set(corrected)
                print(
                    f"[kitchen_scene] produce mass {float(mass):.4f} -> "
                    f"{corrected:.4f} kg: a USD scale of {scale:.2f} cuts the volume to "
                    f"{scale ** 3:.3f} of native but leaves an authored mass alone",
                    flush=True,
                )


def verify_produce(stage: object) -> tuple[float, float, float]:
    """Assert the produce composed, and report whether the jaws could close on it.
    Raises if the payload never composed (a 404 leaves an empty prim with no error); otherwise reports the width."""
    from pxr import Usd, UsdGeom, UsdPhysics

    prim = stage.GetPrimAtPath(PRODUCE_PATH)
    if not prim or not prim.IsValid():
        raise RuntimeError(
            f"the produce did not compose at {PRODUCE_PATH}. Its payload is fetched from "
            "the SimReady bucket at load time, so this is usually a network failure or a "
            "renamed upstream asset rather than a scene error"
        )
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"])
    box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    size = tuple(float(box.GetMax()[i] - box.GetMin()[i]) for i in range(3))
    if max(size) <= 0.0:
        raise RuntimeError(
            f"{PRODUCE_PATH} composed with an empty bound, so its payload resolved to "
            "nothing. USD reports no error for a payload it cannot fetch"
        )
    approximations = {
        str(UsdPhysics.MeshCollisionAPI(child).GetApproximationAttr().Get())
        for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies())
        if child.HasAPI(UsdPhysics.MeshCollisionAPI)
    }
    if "sdf" in approximations:
        raise RuntimeError(
            f"{PRODUCE_PATH} still has an SDF collider. The SSG-48's jaws are SDF too "
            "and PhysX does not support SDF against SDF -- the jaws will stop on "
            "nothing and the produce cannot be picked up, with every collider looking "
            "correct on screen. _fix_produce_physics should have converted it"
        )
    width = sorted(size)[1]
    verdict = (
        f"the jaws close on it ({GRASPABLE_WIDTH_M * 1000:.1f} mm max)"
        if width <= GRASPABLE_WIDTH_M
        else f"TOO FAT for the jaws' {GRASPABLE_WIDTH_M * 1000:.1f} mm -- it is scenery, not a target"
    )
    print(
        f"[kitchen_scene] produce composed at {PRODUCE_PATH}: "
        f"{max(size) * 1000:.0f} mm long, {width * 1000:.1f} mm across, collider "
        f"{'/'.join(sorted(approximations)) or 'none'} -- {verdict}",
        flush=True,
    )
    return size


def build_kitchen(stage: object) -> str:
    """Reference the kitchen scene, anchor its fixtures, and return its root path.
    Must run before ``World()``/``world.reset()``."""
    from isaacsim.core.utils.stage import add_reference_to_stage

    scene_path = ensure_kitchen_assets()
    add_reference_to_stage(usd_path=str(scene_path), prim_path=KITCHEN_ROOT)
    root = stage.GetPrimAtPath(KITCHEN_ROOT)
    if not root or not root.IsValid():
        raise RuntimeError(f"Kitchen scene did not compose at {KITCHEN_ROOT}: {scene_path}")

    _fix_produce_physics(stage)
    verify_produce(stage)
    _fix_counter_collision_offsets(stage)
    _anchor_fixture_to_world(stage, COUNTER_BODY_PATH, f"{KITCHEN_ROOT}/CounterAnchor")
    _anchor_fixture_to_world(stage, SINK_BODY_PATH, f"{KITCHEN_ROOT}/SinkAnchor")
    print(
        f"[kitchen_scene] kitchen composed at {KITCHEN_ROOT}: countertop z={COUNTER_TOP_Z:.4f}, "
        f"arm mount {ROBOT_MOUNT_XY}",
        flush=True,
    )
    return KITCHEN_ROOT
