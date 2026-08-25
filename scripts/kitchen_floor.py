"""A static floor under the kitchen, because this scene has no ground plane.

Nothing in `assets/kitchen_scene.usd` catches anything. The Counter and Sink are
authored as free dynamic bodies and have to be nailed down with fixed joints at
runtime (`_anchor_fixture_to_world`), and `KitchenPropsConfig._validate_placement`
rejects any prop whose footprint leaves the countertop with the words "there is no
ground plane to catch it". That is tolerable while every prop starts at rest and
nothing touches it. It stops being tolerable the moment a robot is pushing objects
around a 0.68 m-deep counter for hours at a time: a knocked prop does not land, it
accelerates forever, and PhysX keeps integrating it.

The floor is a plain `UsdGeom.Cube` with `CollisionAPI` and **no** `RigidBodyAPI`,
which PhysX treats as static world geometry -- the same pattern `overhang_rail`
uses for the gantry frame, whose own docstring notes it "does not care that this
scene has no ground plane anywhere".

It is made **visible** on purpose. A matte floor under the counter costs nothing
physically and is a strict improvement for camera observations, which currently
look out into void wherever the counter does not fill the frame.

The floor is the safety net; it is not the diagnostics. A prop on the floor is
still a failed episode, and the runtime z-watchdog is what says so -- see
`FALL_Z` in the wipe task. Keep both.

`pxr` imports are function-local so `FloorConfig` can be read while building the
argument parser, before `SimulationApp` exists.
"""

from __future__ import annotations

from dataclasses import dataclass

from overhang_rail import COUNTER_TOP_Z

FLOOR_ROOT = "/CounterWithSink/KitchenFloor"
FLOOR_MATERIAL_PATH = f"{FLOOR_ROOT}/FloorMaterial"
FLOOR_PHYSICS_MATERIAL_PATH = f"{FLOOR_ROOT}/FloorPhysicsMaterial"

# Any tracked body below this has left the counter. Matches the floor_z already
# used by _verify_props_at_rest, which is the counter top less a small margin.
FALL_Z = 0.90


@dataclass(frozen=True)
class FloorConfig:
    """A slab whose top face is the kitchen floor at world z = 0."""

    size_x: float = 6.0
    size_y: float = 6.0
    thickness: float = 0.05
    top_z: float = 0.0
    color: tuple[float, float, float] = (0.42, 0.40, 0.38)
    roughness: float = 0.75
    static_friction: float = 0.60
    dynamic_friction: float = 0.50
    restitution: float = 0.0
    visible: bool = True

    def __post_init__(self) -> None:
        for name in ("size_x", "size_y", "thickness"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if self.top_z >= COUNTER_TOP_Z:
            raise ValueError(
                f"floor top {self.top_z} is at or above the countertop {COUNTER_TOP_Z}; "
                "it would catch the props where they stand"
            )
        if self.top_z >= FALL_Z:
            raise ValueError(f"floor top {self.top_z} is at or above the fall watchdog height {FALL_Z}")
        if not 0.0 <= self.restitution <= 1.0:
            raise ValueError(f"restitution must be in [0, 1], got {self.restitution}")
        for name in ("static_friction", "dynamic_friction"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be non-negative, got {getattr(self, name)}")

    @property
    def center_z(self) -> float:
        """Cube centre, so the *top* face lands exactly on ``top_z``."""
        return self.top_z - 0.5 * self.thickness

    def covers(self, x: float, y: float) -> bool:
        return abs(x) <= 0.5 * self.size_x and abs(y) <= 0.5 * self.size_y


def build_floor(stage: object, config: FloorConfig | None = None) -> str:
    """Author the static floor slab. Returns its prim path.

    Must be called before ``World()``, like everything else authored onto this
    stage: runtime USD writes do not reach PhysX on this path.
    """
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    config = config or FloorConfig()

    material = UsdShade.Material.Define(stage, Sdf.Path(FLOOR_MATERIAL_PATH))
    shader = UsdShade.Shader.Define(stage, Sdf.Path(f"{FLOOR_MATERIAL_PATH}/Shader"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*config.color))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(config.roughness)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

    cube = UsdGeom.Cube.Define(stage, Sdf.Path(FLOOR_ROOT))
    cube.CreateSizeAttr(1.0)
    cube.CreateExtentAttr([Gf.Vec3f(-0.5, -0.5, -0.5), Gf.Vec3f(0.5, 0.5, 0.5)])
    xformable = UsdGeom.Xformable(cube)
    xformable.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, config.center_z))
    xformable.AddScaleOp().Set(Gf.Vec3f(config.size_x, config.size_y, config.thickness))

    prim = cube.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdShade.MaterialBindingAPI.Apply(prim)
    UsdShade.MaterialBindingAPI(prim).Bind(UsdShade.Material(material))

    # Bind a real physics material to the *collider*, not just the visual purpose.
    # Every SimReady prop in this scene binds its authored physics to the visual
    # purpose only, so friction never reaches PhysX unbidden; do not repeat it.
    physics_material = UsdPhysics.MaterialAPI.Apply(
        UsdShade.Material.Define(stage, Sdf.Path(FLOOR_PHYSICS_MATERIAL_PATH)).GetPrim()
    )
    physics_material.CreateStaticFrictionAttr().Set(config.static_friction)
    physics_material.CreateDynamicFrictionAttr().Set(config.dynamic_friction)
    physics_material.CreateRestitutionAttr().Set(config.restitution)
    UsdShade.MaterialBindingAPI(prim).Bind(
        UsdShade.Material(stage.GetPrimAtPath(Sdf.Path(FLOOR_PHYSICS_MATERIAL_PATH))),
        UsdShade.Tokens.weakerThanDescendants,
        "physics",
    )

    if not config.visible:
        UsdGeom.Imageable(prim).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    return FLOOR_ROOT


def fallen_bodies(poses: dict[str, tuple[float, float, float]], fall_z: float = FALL_Z) -> list[str]:
    """Names of any tracked body that has dropped below ``fall_z``.

    The floor stops the physics blow-up but hides the bug -- an object lying on the
    floor looks like a stable scene. This is the observability half: it turns "fell"
    into something an episode can be scored on.
    """
    return sorted(name for name, position in poses.items() if position[2] < fall_z)
