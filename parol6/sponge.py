"""The sponge the PAROL6 pushes a spill with. A rigid block, sized by the gripper.
Height is derived from the jaws' usable grip depth, not their pad span -- using the pad span once cost five stalled grasps."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from parol6.kitchen_scene import is_over_the_sink
from parol6.gripper import (
    MEASURED_JAW_PAD_SPAN_M,
    MEASURED_TIP_GAP_M,
    MEASURED_USABLE_GRIP_DEPTH_M,
    SAFE_GRIP_DEPTH_M,
    UPSTREAM_TCP_OFFSET_M,
)
from parol6.scene import (
    WORK_ZONE_AZIMUTH_RAD,
    WORK_ZONE_KEEP_OUT_M,
    WORK_ZONE_RADIUS_M,
)
from parol6.teleop_math import TOPDOWN_FLOOR_M

SPONGE_PATH = "/World/Sponge"
SPONGE_PHYSICS_MATERIAL_PATH = "/World/PhysicsMaterials/Sponge"

# Clearance per side inside the open jaws, matching parol6_scene.GRASP_CUBE_JAW_MARGIN_M.
JAW_MARGIN_M = 0.003
MAX_SPONGE_WIDTH_M = MEASURED_TIP_GAP_M - 2.0 * JAW_MARGIN_M

# Margin above the top-down floor: at exactly the floor, the clamp engages every tick and the descent sticks.
FLOOR_MARGIN_M = 0.004
# Derived from usable grip depth, not pad span -- using the pad span once made every valid sponge ungraspable.
MIN_SPONGE_HEIGHT_M = SAFE_GRIP_DEPTH_M + TOPDOWN_FLOOR_M + FLOOR_MARGIN_M
# The missing ceiling: insertion is now fixed at SAFE_GRIP_DEPTH_M, so height above that is just protrusion.
MAX_SPONGE_HEIGHT_M = MEASURED_USABLE_GRIP_DEPTH_M + TOPDOWN_FLOOR_M + 0.040

# Mount-polar placement chosen to be inside the work zone, clear of the sink, and away from the puddle's default spot.
DEFAULT_SPONGE_RADIUS_M = 0.18
DEFAULT_SPONGE_AZIMUTH_DEG = 55.0


@dataclass(frozen=True)
class SpongeConfig:
    """A free rigid block for the jaws to hold against the worktop and drag."""

    # The push face, across the stroke. Free -- no gripper measurement bounds it.
    length: float = 0.090
    # Bounded by MEASURED_TIP_GAP_M; the extra clearance over the grasp cube's 0.030 buys yaw tolerance.
    width: float = 0.030
    # See the module docstring. Two measured constraints meet here.
    height: float = 0.075
    # Explicit, never a density. Deliberately heavier than a real ~20 g sponge, since too light a mass ratio makes PhysX jitter.
    mass: float = 0.060
    radius: float = DEFAULT_SPONGE_RADIUS_M
    azimuth_deg: float = DEFAULT_SPONGE_AZIMUTH_DEG
    # Grippier than the grasp cube's 0.9/0.8, since this is dragged sideways under load rather than merely lifted.
    static_friction: float = 1.0
    dynamic_friction: float = 0.9
    restitution: float = 0.0
    color: tuple[float, float, float] = (0.95, 0.82, 0.25)

    def __post_init__(self) -> None:
        if self.mass <= 0.0:
            raise ValueError(f"sponge mass must be positive, got {self.mass}")
        if self.length <= 0.0:
            raise ValueError(f"sponge length must be positive, got {self.length}")
        if self.width > MAX_SPONGE_WIDTH_M:
            raise ValueError(
                f"a sponge {self.width:.4f} m wide does not fit the SSG-48's measured "
                f"{MEASURED_TIP_GAP_M:.4f} m fingertip gap with {JAW_MARGIN_M:.3f} m of "
                f"clearance a side; the widest these jaws can close around is "
                f"{MAX_SPONGE_WIDTH_M:.4f} m"
            )
        if self.width <= 0.0:
            raise ValueError(f"sponge width must be positive, got {self.width}")
        if self.height < MIN_SPONGE_HEIGHT_M:
            raise ValueError(
                f"a sponge {self.height:.4f} m tall protrudes only "
                f"{self.height - SAFE_GRIP_DEPTH_M:.4f} m below the fingertip plane, "
                f"under the {TOPDOWN_FLOOR_M:.3f} m top-down TCP floor (plus "
                f"{FLOOR_MARGIN_M:.3f} m margin), so it can never be pressed to the "
                f"counter: the floor clamps the descent and the sponge stops in mid-air. "
                f"Minimum {MIN_SPONGE_HEIGHT_M:.4f} m"
            )
        if self.height > MAX_SPONGE_HEIGHT_M:
            raise ValueError(
                f"a sponge {self.height:.4f} m tall protrudes "
                f"{self.height - SAFE_GRIP_DEPTH_M:.4f} m below the fingertips, which is "
                f"more lever than pad. Maximum {MAX_SPONGE_HEIGHT_M:.4f} m"
            )
        if not WORK_ZONE_KEEP_OUT_M <= self.radius <= WORK_ZONE_RADIUS_M:
            raise ValueError(
                f"sponge at radius {self.radius:.3f} m is outside the working annulus "
                f"{WORK_ZONE_KEEP_OUT_M:.2f}..{WORK_ZONE_RADIUS_M:.2f} m. Nearer than that "
                "is inside the base casting; further is past where grasps solve"
            )
        if abs(math.radians(self.azimuth_deg)) > WORK_ZONE_AZIMUTH_RAD:
            raise ValueError(
                f"sponge at azimuth {self.azimuth_deg:+.1f} deg is outside the "
                f"+-{math.degrees(WORK_ZONE_AZIMUTH_RAD):.0f} deg arc this arm solves "
                "grasps in. joint1 stops at +-97.4 deg, so the arm cannot turn to face it"
            )
        if not 0.0 <= self.restitution <= 1.0:
            raise ValueError("Restitution must be in [0, 1]")
        if self.static_friction < 0.0 or self.dynamic_friction < 0.0:
            raise ValueError("Friction coefficients must be non-negative")

    @property
    def protrusion(self) -> float:
        """How far the sponge's underside hangs below the jaws' fingertip plane.
        Derived from grip depth, not pad span -- the pad span demanded a deeper insertion than the gripper allows."""
        return float(self.height) - SAFE_GRIP_DEPTH_M

    @property
    def grasp_tcp_height(self) -> float:
        """Where the fingertip plane goes, above the work surface, to pick it up."""
        return self.protrusion

    @property
    def wipe_tcp_height(self) -> float:
        """Where the fingertip plane sits with the underside on the counter."""
        return self.protrusion

    @property
    def floor_clearance(self) -> float:
        """How much room the wiping pose leaves above the top-down TCP floor."""
        return self.wipe_tcp_height - TOPDOWN_FLOOR_M

    @property
    def wipe_flange_height(self) -> float:
        """Where the flange sits while wiping. Reported, for the viewer's sake."""
        return self.wipe_tcp_height + UPSTREAM_TCP_OFFSET_M

    @property
    def aspect(self) -> float:
        """Height over the narrow footprint axis. Reported, never asserted."""
        return float(self.height) / float(self.width)

    @property
    def density(self) -> float:
        """kg/m3. Reported, never used to derive the mass."""
        return float(self.mass) / (float(self.length) * float(self.width) * float(self.height))

    @property
    def resting_center_z_offset(self) -> float:
        return 0.5 * float(self.height)

    def world_position(self, mount) -> tuple[float, float, float]:
        """Centre of the sponge in world coordinates, resting on ``mount``'s surface."""
        angle = math.radians(self.azimuth_deg)
        world_x, world_y = mount.to_world(
            self.radius * math.cos(angle), self.radius * math.sin(angle)
        )
        return (
            float(world_x),
            float(world_y),
            float(mount.surface_z + self.resting_center_z_offset),
        )

    def validate_placement(self, mount) -> None:
        """Reject a sponge that is unreachable, or parked over the basin."""
        x, y, _ = self.world_position(mount)
        if is_over_the_sink(x, y):
            raise ValueError(
                f"the sponge at ({x:+.3f}, {y:+.3f}) is over the sink opening, so it would "
                "drop into the basin instead of resting on the worktop"
            )
        if not mount.in_work_zone(x, y):
            raise ValueError(
                f"the sponge at ({x:+.3f}, {y:+.3f}) is outside the measured work zone. "
                f"Its radius and azimuth are inside the annulus, so what rejects it is the "
                f"box clip to the counter: x {mount.work_zone_x}, y {mount.work_zone_y}"
            )


@dataclass(frozen=True)
class SpongeInfo:
    """What an entrypoint needs after the sponge is built."""

    prim_path: str
    position: tuple[float, float, float]
    config: SpongeConfig = field(repr=False, default_factory=SpongeConfig)


def build_sponge(
    stage: object,
    mount,
    config: SpongeConfig | None = None,
    *,
    kinematic: bool = False,
) -> SpongeInfo:
    """Author the sponge resting on the work surface.
    Must run before ``World()``/``world.reset()``. ``kinematic=True`` scripts it along a stroke with no arm in the scene."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    config = config or SpongeConfig()
    config.validate_placement(mount)
    position = config.world_position(mount)

    UsdShade.Material.Define(stage, Sdf.Path(SPONGE_PHYSICS_MATERIAL_PATH))
    material_prim = stage.GetPrimAtPath(SPONGE_PHYSICS_MATERIAL_PATH)
    material = UsdPhysics.MaterialAPI.Apply(material_prim)
    material.CreateStaticFrictionAttr().Set(float(config.static_friction))
    material.CreateDynamicFrictionAttr().Set(float(config.dynamic_friction))
    material.CreateRestitutionAttr().Set(float(config.restitution))

    # A unit cube scaled to the block, matching parol6_rail._define_box: UsdGeom.Cube
    # has one size attribute, so a non-cubic box is a scale op on top of it.
    cube = UsdGeom.Cube.Define(stage, Sdf.Path(SPONGE_PATH))
    cube.CreateSizeAttr(1.0)
    cube.CreateExtentAttr([Gf.Vec3f(-0.5, -0.5, -0.5), Gf.Vec3f(0.5, 0.5, 0.5)])
    cube.CreateDisplayColorAttr([Gf.Vec3f(*config.color)])
    xformable = UsdGeom.Xformable(cube)
    xformable.ClearXformOpOrder()
    xformable.AddTranslateOp().Set(Gf.Vec3d(*position))
    xformable.AddScaleOp().Set(
        Gf.Vec3f(float(config.length), float(config.width), float(config.height))
    )

    prim = cube.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    rigid_body = UsdPhysics.RigidBodyAPI.Apply(prim)
    if kinematic:
        rigid_body.CreateKinematicEnabledAttr().Set(True)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr().Set(float(config.mass))
    UsdShade.MaterialBindingAPI.Apply(prim)
    UsdShade.MaterialBindingAPI(prim).Bind(
        UsdShade.Material(material_prim),
        bindingStrength="weakerThanDescendants",
        materialPurpose="physics",
    )

    print(
        f"[parol6_sponge] sponge at {position}: "
        f"{config.length * 1000:.0f}x{config.width * 1000:.0f}x{config.height * 1000:.0f} mm, "
        f"{config.mass * 1000:.0f} g, radius {config.radius:.3f} m azimuth "
        f"{config.azimuth_deg:+.1f} deg{', KINEMATIC' if kinematic else ''}",
        flush=True,
    )
    print(
        f"[parol6_sponge] it hangs {config.protrusion * 1000:.1f} mm below the fingertip "
        f"plane (height {config.height * 1000:.0f} mm less the jaws' measured "
        f"{MEASURED_JAW_PAD_SPAN_M * 1000:.1f} mm pad span), so the commanded TCP goes to "
        f"{config.wipe_tcp_height * 1000:.1f} mm above the counter to press it down -- "
        f"{config.floor_clearance * 1000:.1f} mm clear of the "
        f"{TOPDOWN_FLOOR_M * 1000:.0f} mm top-down floor, with the flange at "
        f"{config.wipe_flange_height * 1000:.0f} mm",
        flush=True,
    )
    if config.aspect > 1.6:
        print(
            f"[parol6_sponge] NOTE: aspect {config.aspect:.1f} on a "
            f"{config.length * 1000:.0f}x{config.width * 1000:.0f} mm footprint, taller "
            "than the 1.5 the B601's connector boot shipped at. That boot tipped because "
            "the cable towed it; nothing tows this, and verify_sponge() reads the settled "
            "position back rather than predicting it",
            flush=True,
        )
    return SpongeInfo(prim_path=SPONGE_PATH, position=position, config=config)


def verify_sponge(
    info: SpongeInfo,
    measured_mass: float,
    measured_position,
    *,
    tolerance_m: float = 0.005,
) -> str:
    """Assert the authored sponge reached PhysX, and is resting where it was put.
    A tipped sponge shows as a large Z drop with the centre roughly in place, since its resting height changes on its side."""
    config = info.config
    if abs(float(measured_mass) - config.mass) > 1e-4:
        raise RuntimeError(
            f"PhysX reports the sponge at {float(measured_mass):.5f} kg, but "
            f"{config.mass:.5f} kg was authored; the mass never reached the engine"
        )
    position = tuple(float(v) for v in measured_position)
    drift_xy = math.hypot(position[0] - info.position[0], position[1] - info.position[1])
    drift_z = position[2] - info.position[2]
    if abs(drift_z) > tolerance_m or drift_xy > tolerance_m:
        tipped = abs(drift_z + 0.5 * (config.height - config.width)) < 0.01
        hint = (
            " That drop is almost exactly half the difference between its height and its "
            "width, so it has TIPPED ONTO ITS SIDE rather than fallen."
            if tipped
            else " A large negative Z with no lateral drift is the discarded-collider trap: "
            "the body is in free fall and nothing will have reported it."
        )
        raise RuntimeError(
            f"sponge settled at {position}, {drift_xy * 1000:.1f} mm across and "
            f"{drift_z * 1000:+.1f} mm in Z from the authored {info.position}.{hint}"
        )
    return (
        f"PASS: sponge reached PhysX at {float(measured_mass):.4f} kg and is resting "
        f"{drift_xy * 1000:.1f} mm / {drift_z * 1000:+.1f} mm from where it was authored"
    )


__all__ = [
    "FLOOR_MARGIN_M",
    "JAW_MARGIN_M",
    "MAX_SPONGE_HEIGHT_M",
    "MAX_SPONGE_WIDTH_M",
    "MIN_SPONGE_HEIGHT_M",
    "SPONGE_PATH",
    "SpongeConfig",
    "SpongeInfo",
    "build_sponge",
    "verify_sponge",
]
