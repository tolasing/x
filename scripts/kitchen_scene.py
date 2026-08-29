"""The kitchen counter and sink the PAROL6 stands on.

The `gamepad` branch's kitchen scene, brought across unchanged except that the
B601 is gone. `assets/kitchen/counter_with_sink.usda` is that branch's own file
with its `reBot_B601_DM` prim removed and nothing else touched, so the counter,
the sink, the blue grid environment, the bowl and the onion all compose at
exactly the transforms they had there. The PAROL6 is referenced onto it at
runtime, at the spot the B601 used to occupy.

The two vendored SimReady bundles it references (`counter_a01/`,
`sink_basin_a01/`) are **fetched on first use** rather than committed: the
`gamepad` branch tracked them through `git-lfs`, this container has no `git-lfs`
installed, and the blobs in this repo's history are therefore unreadable pointer
files. Same fetch-on-first-use pattern as `bench_scene.ensure_table_asset()`.
See `assets/kitchen/SOURCE.md`.

Two repairs are carried over from that branch's `rebot_vr_teleop.py`, both
needed for the scene to hold still at all:

* both fixtures compose as **free dynamic bodies with no joint to world**, so
  `_anchor_fixture_to_world()` pins each at its composed pose (a
  `UsdPhysics.FixedJoint` with `body1` set and the world-side local pose
  snapshot from the current transform, since neither sits at the origin);
* the counter's `body_01_mesh_00` authors `physxCollision:contactOffset` and
  `restOffset` as `-inf`, which `_fix_counter_collision_offsets()` normalizes.

``pxr`` imports are function-local so the constants below can be read before a
``SimulationApp`` exists, the rule every scene module here follows.
"""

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
# The USD payload chain each bundle composes from; their own subLayers pull in
# the rest. Textures are referenced as ``../Textures/<name>.png`` -- capital T,
# which is what the bucket serves (the lowercase form 404s).
_PAYLOADS = (
    "payloads/base.usda", "payloads/instances.usda", "payloads/materials.usda",
    "payloads/robot.usda", "payloads/geometries.usd",
    "payloads/Physics/physics.usda", "payloads/Physics/physx.usda",
)

KITCHEN_ROOT = "/World/CounterWithSink"
COUNTER_BODY_PATH = f"{KITCHEN_ROOT}/Counter/Geometry/body_01_obj_00"
SINK_BODY_PATH = f"{KITCHEN_ROOT}/Sink/Geometry/fixture_sinkBasin_01_obj_00"

# The countertop, and the spot on it the B601 used to stand. Both read straight
# out of the scene file rather than re-measured -- this is the same counter at
# the same place, and the arm goes where the old one was.
COUNTER_TOP_Z = 0.9271005392074585

# The sink opening, measured with UsdGeom.BBoxCache on the composed scene. **It is
# a hole in the work surface**, and that is not cosmetic: a body placed over it does
# not rest on the counter, it drops 0.164 m into the basin (floor at 0.7029). That
# reads exactly like the discarded-collider free-fall this project has hit before,
# which is why the footprint is published here rather than left to be rediscovered.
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

    Collision prims inside these bundles sit behind instanceable references, and
    USD refuses to author any opinion on an instance proxy. Repeat until none is
    left: clearing one exposes children that may themselves be instanceable.
    """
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
    """Pin a free dynamic body exactly where it currently sits."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        raise RuntimeError(f"Cannot anchor missing prim: {prim_path}")
    transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    translation = transform.ExtractTranslation()
    rotation = transform.ExtractRotationQuat()
    joint = UsdPhysics.FixedJoint.Define(stage, Sdf.Path(joint_path))
    joint.CreateBody1Rel().SetTargets([Sdf.Path(prim_path)])
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*translation))
    joint.CreateLocalRot0Attr().Set(
        Gf.Quatf(float(rotation.GetReal()), Gf.Vec3f(*rotation.GetImaginary()))
    )
    print(f"[kitchen_scene] anchored {prim_path} via {joint_path}", flush=True)


def build_kitchen(stage: object) -> str:
    """Reference the kitchen scene, anchor its fixtures, and return its root path.

    Must run before ``World()``/``world.reset()``, like everything else authored
    onto this stage: a physics tensor view created after PhysX initializes them
    is invalidated.
    """
    from isaacsim.core.utils.stage import add_reference_to_stage

    scene_path = ensure_kitchen_assets()
    add_reference_to_stage(usd_path=str(scene_path), prim_path=KITCHEN_ROOT)
    root = stage.GetPrimAtPath(KITCHEN_ROOT)
    if not root or not root.IsValid():
        raise RuntimeError(f"Kitchen scene did not compose at {KITCHEN_ROOT}: {scene_path}")

    _fix_counter_collision_offsets(stage)
    _anchor_fixture_to_world(stage, COUNTER_BODY_PATH, f"{KITCHEN_ROOT}/CounterAnchor")
    _anchor_fixture_to_world(stage, SINK_BODY_PATH, f"{KITCHEN_ROOT}/SinkAnchor")
    print(
        f"[kitchen_scene] kitchen composed at {KITCHEN_ROOT}: countertop z={COUNTER_TOP_Z:.4f}, "
        f"arm mount {ROBOT_MOUNT_XY}",
        flush=True,
    )
    return KITCHEN_ROOT
