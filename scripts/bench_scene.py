"""The work table the B601's bench rail is bolted to.

The kitchen scene was an authored ``.usd`` with a vendored counter and sink,
both of which arrived as free dynamic bodies that had to be anchored to world at
runtime. This scene is built from a fresh stage instead, so there is no authored
file to keep in sync and nothing to de-instance or re-anchor.

The table is NVIDIA's Isaac SimReady heavy-duty packing table -- the same asset
the Mefron cell's own ``mefron.usd`` payloads twice. Several facts about it were
measured off the composed stage rather than assumed, and every one of them
changed what this module does:

* **The dressed ``packing_table.usd`` is the wrong entry point.** It is 14 MB and
  pulls 80 MB of dependencies, most of it decorative crates on a *lower shelf*
  whose textures 404 upstream. It also carries ``container_h20``, a **free rigid
  body sitting on the work surface** across 0.73 m x 0.49 m of it -- exactly where
  the robot and the cable go. Referencing the bare table prop instead drops all
  of that: 8.2 MB, four material files, nothing to deactivate.
* **The bare prop is authored in centimetres and carries no colliders at all.**
  It has zero physics APIs on any of its 15 prims; the dressed parent supplies
  both the units, via ``scale = (0.01, 0.01, 0.01)``, and the collision.
* **The unit scale is applied twice to a collider and once to the visual, so a
  mesh collider on this asset cannot be made to line up.** Referenced into a
  metre stage with an explicit 0.01 scale, the table *renders* with its top at
  0.99405 -- correct -- while a raycast finds its collider at **0.00994**, a
  hundredth of that. The physics parser converts the layer's ``metersPerUnit``
  itself and then applies the authored scale on top of it; Hydra applies only the
  authored scale. Measured on all three placements that could plausibly work --
  ``CollisionAPI`` on the referencing prim, and ``MeshCollisionAPI`` with
  ``boundingCube`` or ``convexHull`` on the leaf meshes -- and every one produced
  the same 100x-small collider, with a dropped cube falling through the table and
  landing on the tiny one at the origin.

  So the referenced asset is **visual only**, and this module authors its own
  static collider box from the measured extents. That is exact, it is under this
  module's control, and it is the same static-``UsdGeom.Cube``-with-``CollisionAPI``
  pattern ``bench_rail`` already uses for the rail frame. It also sidesteps
  upstream's own collision authoring, which asks for an approximation through a
  bare ``physics:approximation`` custom token with no ``MeshCollisionAPI`` behind
  it -- the exact shape of the ``Coffee_Mug_A01`` bug this project already found,
  an attribute PhysX never reads.
* **The work surface is dead flat at z = 0.99405.** Fifteen probe cubes dropped
  across it all settled to that value to five decimals.

The table is rotated 90 degrees about Z so its long axis runs along world **Y**,
which is the axis the derived URDF's ``rail_joint`` slides on. Rotating a
reference is free; changing the rail axis would mean re-deriving the robot.

The asset is fetched on first use into a gitignored directory, the same way
``launch_rebot_b601.ensure_robot_asset()`` fetches the B601. That keeps an 8 MB
binary out of git while removing the network from every later scene open --
the S3 resolver has been observed failing intermittently here.

``pxr`` imports are function-local so the dataclasses can be imported before
``SimulationApp`` exists and unit-tested on plain Python, matching
``bench_rail.py``.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

SIMREADY_ROOT = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac"
)
TABLE_UPSTREAM_DIR = f"{SIMREADY_ROOT}/Props/PackingTable/props/SM_HeavyDutyPackingTable_C02_01"
TABLE_ASSET_NAME = "SM_HeavyDutyPackingTable_C02_01.usd"
# The four MDL files the prop's own materials reference, relative to it. OmniPBR
# and friends resolve from Isaac Sim's own MDL search paths and are not fetched.
TABLE_MATERIAL_NAMES = (
    "materials/Metal_Glossy_A.mdl",
    "materials/MetalPainted_White_Glossy_A.mdl",
    "materials/Wood_Laminate_Gray_A.mdl",
    "materials/Wood_Pressed_A.mdl",
)
# The textures those four MDLs reference. Fetching the .mdl files alone leaves
# the bench grey and logs a resolver warning per map: the MDL is only the
# recipe. Enumerated from the MDLs themselves rather than guessed.
TABLE_TEXTURE_NAMES = tuple(
    f"materials/textures/{group}/{name}.png"
    for group, names in (
        (
            "Metal_Glossy_A",
            ("T_Metal_Glossy_A_Albedo", "T_Metal_Glossy_A_Normal", "T_Metal_Glossy_A_ORM"),
        ),
        (
            "MetalPainted_White_Glossy_A",
            (
                "T_MetalPainted_White_Glossy_A_Albedo",
                "T_MetalPainted_White_Glossy_A_Normal",
                "T_MetalPainted_White_Glossy_A_ORM",
            ),
        ),
        (
            "Wood_Laminate_Gray_A",
            (
                "T_Wood_Laminate_Gray_A_Albedo",
                "T_Wood_Laminate_Gray_A_Normal",
                "T_Wood_Laminate_Gray_A_ORM",
            ),
        ),
        (
            "Wood_Pressed_A",
            ("T_Wood_Pressed_A1_Albedo", "T_Wood_Pressed_A1_Normal", "T_Wood_Pressed_A1_ORM"),
        ),
    )
    for name in names
)
TABLE_CACHE_DIR = REPO_ROOT / "assets" / "bench" / "packing_table"

WORK_TABLE_ROOT = "/World/WorkTable"
TABLE_PHYSICS_MATERIAL_PATH = "/World/WorkTablePhysicsMaterial"

# Measured with UsdGeom.BBoxCache on the composed stage and confirmed by dropped
# probe cubes. The prop's own extents are centimetres; these are the metres the
# 0.01 scale below produces.
TABLE_LENGTH = 2.4736
TABLE_DEPTH = 0.7620
TABLE_TOP_Z = 0.99405
# Centimetres to metres. The unit conversion the dressed parent asset performs,
# restated here because this module references the prop directly.
TABLE_UNIT_SCALE = 0.01
# The collider slab this module authors under the work surface. Thick enough
# that nothing tunnels through it at any plausible speed, and it only has to
# reach down far enough to look solid -- the legs are visual, and the catch plane
# at z=0 handles anything that leaves the table.
TABLE_COLLIDER_THICKNESS = 0.08
TABLE_COLLIDER_PATH = f"{WORK_TABLE_ROOT}Collider"


def ensure_table_asset(cache_dir: Path | None = None) -> Path:
    """Fetch the packing table prop into a local cache, and return its path.

    Mirrors ``launch_rebot_b601.ensure_robot_asset()``: download once, reuse
    forever, keep the binary out of git. Provenance and a manual refetch live in
    ``assets/bench/SOURCE.md``.
    """
    cache_dir = cache_dir or TABLE_CACHE_DIR
    target = cache_dir / TABLE_ASSET_NAME
    wanted = [(TABLE_ASSET_NAME, target)] + [
        (name, cache_dir / name) for name in TABLE_MATERIAL_NAMES + TABLE_TEXTURE_NAMES
    ]
    missing = [(name, path) for name, path in wanted if not path.is_file()]
    if not missing:
        return target
    print(f"[bench_scene] fetching packing table into {cache_dir}", flush=True)
    for name, path in missing:
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"{TABLE_UPSTREAM_DIR}/{name}"
        try:
            with urllib.request.urlopen(url, timeout=180) as response, path.open("wb") as handle:
                handle.write(response.read())
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"could not fetch packing table asset {url}: {exc}") from exc
        print(f"[bench_scene]   {name} ({path.stat().st_size} bytes)", flush=True)
    if not target.is_file():
        raise FileNotFoundError(f"packing table was not found after download: {target}")
    return target


@dataclass(frozen=True)
class WorkTableConfig:
    """Placement and surface properties of the packing table.

    ``yaw_deg`` is 90 by construction: it is what puts the table's long axis on
    world Y so the rail slides along it. It is a field rather than a constant only
    so a test can assert the rotated extents follow it.
    """

    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw_deg: float = 90.0
    # A work surface a cable should stay put on rather than slide across. No
    # physics material is authored on this asset at all, so PhysX would otherwise
    # fall back to its engine default -- the same gap that made the B601's fingers
    # slide off everything they held.
    static_friction: float = 0.9
    dynamic_friction: float = 0.8
    restitution: float = 0.0

    def __post_init__(self) -> None:
        if self.yaw_deg not in (0.0, 90.0, 180.0, 270.0):
            raise ValueError(
                f"Work table yaw must be an axis-aligned quarter turn, got {self.yaw_deg}"
            )
        if not 0.0 <= self.restitution <= 1.0:
            raise ValueError("Restitution must be in [0, 1]")
        if self.static_friction < 0.0 or self.dynamic_friction < 0.0:
            raise ValueError("Friction coefficients must be non-negative")

    @property
    def top_z(self) -> float:
        """World Z of the work surface, given the table sits on the floor."""
        return self.position[2] + TABLE_TOP_Z

    @property
    def half_extent_x(self) -> float:
        """Half-depth along world X after the yaw. 0.3810 at the default 90 deg."""
        rotated = self.yaw_deg in (90.0, 270.0)
        return 0.5 * (TABLE_DEPTH if rotated else TABLE_LENGTH)

    @property
    def half_extent_y(self) -> float:
        """Half-length along world Y after the yaw. 1.2368 at the default 90 deg."""
        rotated = self.yaw_deg in (90.0, 270.0)
        return 0.5 * (TABLE_LENGTH if rotated else TABLE_DEPTH)

    def contains(self, x: float, y: float, margin: float = 0.0) -> bool:
        """Whether a world XY point lies on the work surface, inset by ``margin``."""
        return (
            abs(x - self.position[0]) <= self.half_extent_x - margin
            and abs(y - self.position[1]) <= self.half_extent_y - margin
        )


@dataclass(frozen=True)
class WorkTableInfo:
    """What the entrypoint needs after the table is built."""

    root_path: str
    collider_path: str
    top_z: float
    half_extent_x: float
    half_extent_y: float
    config: WorkTableConfig = field(repr=False, default_factory=WorkTableConfig)


def _define_physics_material(stage: object, config: WorkTableConfig) -> object:
    from pxr import Sdf, UsdPhysics, UsdShade

    UsdShade.Material.Define(stage, Sdf.Path(TABLE_PHYSICS_MATERIAL_PATH))
    prim = stage.GetPrimAtPath(TABLE_PHYSICS_MATERIAL_PATH)
    material = UsdPhysics.MaterialAPI.Apply(prim)
    material.CreateStaticFrictionAttr().Set(float(config.static_friction))
    material.CreateDynamicFrictionAttr().Set(float(config.dynamic_friction))
    material.CreateRestitutionAttr().Set(float(config.restitution))
    return prim


def build_work_table(stage: object, config: WorkTableConfig | None = None) -> WorkTableInfo:
    """Reference the packing table, orient it, and give it a real collider.

    Must run before ``World()``/``world.reset()``, like everything else authored
    onto this stage: a physics tensor view created after PhysX initializes them
    is invalidated.
    """
    from isaacsim.core.utils.stage import add_reference_to_stage
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    config = config or WorkTableConfig()
    asset_path = ensure_table_asset()
    add_reference_to_stage(usd_path=str(asset_path), prim_path=WORK_TABLE_ROOT)

    root = stage.GetPrimAtPath(WORK_TABLE_ROOT)
    if not root or not root.IsValid():
        raise RuntimeError(f"Packing table did not compose at {WORK_TABLE_ROOT}: {asset_path}")

    xformable = UsdGeom.Xformable(root)
    xformable.ClearXformOpOrder()
    xformable.AddTranslateOp().Set(Gf.Vec3d(*config.position))
    xformable.AddRotateZOp().Set(float(config.yaw_deg))
    xformable.AddScaleOp().Set(Gf.Vec3f(TABLE_UNIT_SCALE, TABLE_UNIT_SCALE, TABLE_UNIT_SCALE))

    material_prim = _define_physics_material(stage, config)

    # The referenced asset is visuals only -- see the module docstring for why a
    # mesh collider on it lands at a hundredth scale. Refuse to continue if it
    # ever ships a dynamic body, which would fall through this scene's floor.
    for prim in stage.Traverse():
        if str(prim.GetPath()).startswith(WORK_TABLE_ROOT) and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise RuntimeError(
                f"{prim.GetPath()} arrived as a dynamic rigid body; the table must be static"
            )

    # A static UsdGeom.Cube with CollisionAPI and no RigidBodyAPI: PhysX treats it
    # as world geometry, so it needs no anchoring joint and does not care that
    # this scene has no ground plane of its own.
    half_x, half_y = config.half_extent_x, config.half_extent_y
    center_z = config.top_z - 0.5 * TABLE_COLLIDER_THICKNESS
    cube = UsdGeom.Cube.Define(stage, Sdf.Path(TABLE_COLLIDER_PATH))
    cube.CreateSizeAttr(1.0)
    cube.CreateExtentAttr([Gf.Vec3f(-0.5, -0.5, -0.5), Gf.Vec3f(0.5, 0.5, 0.5)])
    collider_xform = UsdGeom.Xformable(cube)
    collider_xform.AddTranslateOp().Set(
        Gf.Vec3d(config.position[0], config.position[1], center_z)
    )
    collider_xform.AddScaleOp().Set(
        Gf.Vec3f(2.0 * half_x, 2.0 * half_y, TABLE_COLLIDER_THICKNESS)
    )
    # Invisible: the asset above supplies the look, this only supplies the physics.
    UsdGeom.Imageable(cube).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)

    collider_prim = cube.GetPrim()
    UsdPhysics.CollisionAPI.Apply(collider_prim)
    UsdShade.MaterialBindingAPI.Apply(collider_prim)
    UsdShade.MaterialBindingAPI(collider_prim).Bind(
        UsdShade.Material(material_prim),
        bindingStrength="weakerThanDescendants",
        materialPurpose="physics",
    )

    info = WorkTableInfo(
        root_path=WORK_TABLE_ROOT,
        collider_path=TABLE_COLLIDER_PATH,
        top_z=config.top_z,
        half_extent_x=config.half_extent_x,
        half_extent_y=config.half_extent_y,
        config=config,
    )
    print(
        f"[bench_scene] work table at {config.position} yaw={config.yaw_deg:g} deg: "
        f"top z={info.top_z:.5f}, x +/-{info.half_extent_x:.4f}, y +/-{info.half_extent_y:.4f}, "
        f"static collider slab {TABLE_COLLIDER_THICKNESS:.3f} m thick at {TABLE_COLLIDER_PATH}",
        flush=True,
    )
    return info
