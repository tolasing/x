"""The kitchen counter and sink the PAROL6 stands on.

The `gamepad` branch's kitchen scene, brought across unchanged except that the
B601 is gone. `assets/kitchen/counter_with_sink.usda` is that branch's own file
with its `reBot_B601_DM` prim removed, so the counter, the sink, the blue grid
environment and the bowl all compose at exactly the transforms they had there.

**One further edit since:** the onion is now a zucchini, at the same transform and
scaled 0.70. The onion is 80-95 mm across and the SSG-48's jaws open to a measured
47.4 mm, so it was set dressing the arm could never pick up -- the same objection
`CLAUDE.md` raises against this gripper and a mug body. The zucchini asset is
205 x 52 mm at native scale, which is still too fat; 0.70 makes it **144 mm long
and 36.3 mm across**, matching the width the sponge already proves these jaws close
on. Its origin sits at its base and its long axis is local X, so it drops straight
into the onion's transform. It composes with `RigidBodyAPI`, so it is a free body
like the onion was, not scenery. The PAROL6 is referenced onto it at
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

# The produce on the worktop, and the width the SSG-48 can actually close on.
# `parol6_gripper` measures the fingertip gap at 0.0474 m and `parol6_scene` takes
# 3 mm of clearance a side off it; that number is duplicated here rather than
# imported because this module is arm-agnostic and must stay importable without the
# PAROL6 stack. verify_produce() reports rather than raises if it drifts.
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
    """Pin a fixture so it cannot move. **Kinematic, not a fixed joint.**

    Both fixtures compose as free dynamic bodies with no joint to world, so
    something has to hold them. This used to author a ``UsdPhysics.FixedJoint``,
    carried over from the ``gamepad`` branch, and that is a *solver constraint*
    rather than infinite rigidity: the body is still simulated, still has finite
    mass, and every contact pushes it a little before the constraint pulls it back.

    Measured, 240 steps after settling, peak-to-peak:

    | scene | sink | counter | crumbs |
    |---|---|---|---|
    | CPU, no fluid | 0.000 mm | 0.000 mm | 0.000 mm |
    | GPU dynamics, no fluid | 0.000 mm | 0.000 mm | 0.000 mm |
    | **GPU + PBD fluid, fixed joints** | **0.432 mm** | 0.000 mm | 0.648 mm |
    | GPU + PBD fluid, **kinematic** | **0.000 mm** | 0.000 mm | 0.724 mm |

    So the buzz only appears once the fluid is in the scene -- particles reaching
    the basin nudge the sink, and a joint-held body answers by oscillating. A
    kinematic body is not simulated at all: it is infinitely massive by definition
    and cannot be pushed, which is what a fixture actually is.

    The remaining crumb motion is water flowing around 2 g crumbs. That one is real
    physics and is left alone.

    ``joint_path`` is kept in the signature so callers read unchanged; nothing is
    authored at it any more.
    """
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

    **PhysX cannot put a kinematic body in an articulation**, and the counter bundle
    ships eight prismatic *drawer* joints between its body and its shelves. Pinning
    the body therefore produced eight

        Articulations with kinematic bodies are not supported, please exclude
        joint (.../joint_shelf_0N_joint_00) from articulation

    which is a real regression from the kinematic fix and not cosmetic: PhysX drops
    those joints, so the drawers become loose bodies rather than staying shut.

    Disabling them is the right answer rather than a workaround. This is a wiping
    cell; nothing opens a drawer, an articulated counter is one more thing that can
    wobble under the arm, and the bundle's own joint set is already partly broken --
    ``joint_shelf_07`` points at a prim that does not exist and PhysX refuses it
    before any of this.
    """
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

    Two separate faults, both caused by *scaling a SimReady asset*, and both silent.

    **1. Its collider is an SDF, and so is the gripper's.** The asset ships
    ``physics:approximation = "sdf"`` with ``PhysxSDFMeshCollisionAPI``, and
    ``parol6_gripper.author_sdf_collision`` gives the SSG-48's jaws an SDF too, at
    resolution 256. PhysX's SDF collision is built for a mesh against **convex**
    shapes -- it samples one body's vertices against the other's distance field --
    and **SDF against SDF is not a supported pair**. The symptom is exactly what it
    was reported as: the jaws stop on something invisible and the vegetable will not
    be picked up, while every collider looks perfectly correct on screen.

    A courgette is a slightly bent cylinder, so ``convexHull`` loses nothing that
    matters and puts the pair back to SDF-against-convex, which is the case SDF
    collision exists for.

    **2. A USD scale does not rescale an authored mass.** ``counter_with_sink.usda``
    scales the asset 0.70 to bring it inside the jaws, which cuts its volume to
    0.343 of native -- but ``physics:mass`` is an authored number and stays at the
    full-size 0.3356 kg. That leaves a 144 mm vegetable weighing what a 205 mm one
    did: **2247 kg/m3, denser than concrete**. Grip is friction against clamp force,
    so tripling an object's mass is a direct way to make it slip out of the jaws --
    a second, independent reason the grasp would fail.

    Rescaled by the cube of the scale actually authored on the prim, so the fix
    follows the scale rather than assuming it.
    """
    from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

    root = stage.GetPrimAtPath(PRODUCE_PATH)
    if not root or not root.IsValid():
        return
    # USD refuses any opinion on an instance proxy, and this asset arrives
    # instanceable -- which is also why a plain Usd.PrimRange walks straight past the
    # collider without finding it. Same helper the counter already needs.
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

    The onion this replaced was 80-95 mm across against a 47.4 mm jaw opening, i.e.
    scenery the arm could never pick up. The zucchini is here to be graspable, so the
    thing worth checking is not that a prim exists but that it is still **narrow
    enough** -- a payload that silently reverts to native scale is 52 mm and back to
    being scenery, and nothing else in this scene would notice.

    Raises if it did not compose at all (a remote payload that 404s composes as an
    empty prim, with no error anywhere), and reports the width otherwise.
    """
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
