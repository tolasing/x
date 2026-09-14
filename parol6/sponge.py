"""The sponge the PAROL6 pushes a spill with. A rigid block, sized by the gripper.

Structurally the twin of ``parol6_scene.GraspCubeConfig`` -- mount-polar placement,
explicit mass, explicit physics material, and a settled-height read-back -- but it
answers a different question. The cube is a payload proxy that exists to be *lifted*;
this exists to be **held against the worktop and dragged**, and that changes which of
the gripper's measured numbers binds.

## Every dimension comes from a measurement in another file

| dimension | value | what fixes it |
|---|---|---|
| width (the pinch axis) | 0.036 m | ``MEASURED_TIP_GAP_M`` 0.0474, less clearance a side |
| height | 0.075 m | ``MEASURED_JAW_PAD_SPAN_M`` + ``TOPDOWN_FLOOR_M`` + margin |
| length (the push face) | 0.090 m | the free axis; nothing constrains it but the work zone |

**The height is the load-bearing choice and it took two constraints, not one.**

``MEASURED_JAW_PAD_SPAN_M`` is 0.0509 m: the band from the jaw roots down to the
fingertip plane, which is the only part of the jaw that can actually hold something.
A sponge *shorter* than that sits entirely inside the band with its underside flush
with the fingertips -- so the jaw tips reach the counter at the same instant the
sponge does, and **the fingers, not the sponge, take the press load**. Wiping with the
fingertips is not wiping.

So the sponge has to stick out below the fingertip plane, and

    protrusion = height - MEASURED_JAW_PAD_SPAN_M

is how far. That is also exactly the **TCP height while wiping**: with the sponge's
underside on the counter, the fingertip plane sits ``protrusion`` above it. Which
brings in the second constraint, and it is the one that would have been missed:

``parol6_teleop_math.TOPDOWN_FLOOR_M`` is **0.020 m and it bounds the TCP** -- the
commanded fingertip plane, per ``parol6_gamepad.step()``. (It was a *flange* floor of
0.080 when ``CLAUDE.md`` was written; that pair was re-measured with the SSG-48 fitted
and the old numbers are recorded there as actively dangerous.) A sponge whose
protrusion is under 0.020 m therefore cannot be pressed to the counter at all at the
shipped default: the operator drives down, the floor clamps, and the sponge stops in
mid-air with nothing reporting why.

Hence ``height >= MEASURED_JAW_PAD_SPAN_M + TOPDOWN_FLOOR_M + FLOOR_MARGIN_M``, which
is asserted rather than commented, and 0.075 m clears it by 4.1 mm.

## What is deliberately not asserted

Aspect ratio. At 0.075 tall on a 0.090 x 0.036 footprint the narrow axis is 2.1,
worse than the 1.5 the B601's connector boot shipped at. ``CLAUDE.md`` records that an
80 mm boot on a 30 x 20 footprint **tipped over before the arm arrived**, dragging the
cable's end with it -- but it tipped because *the cable towed it*, and nothing tows
this. Reported, and left to the settled-position read-back to catch, which is the
measurement rather than the prediction.

``pxr`` imports are function-local so this can be imported before a ``SimulationApp``
exists, the rule every scene module here follows.
"""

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

# Clearance left on each side inside the open jaws, matching
# parol6_scene.GRASP_CUBE_JAW_MARGIN_M: sized right up to the measured gap, the arm
# would have to place the jaws to a fraction of a millimetre before they closed
# around the sponge rather than onto it.
JAW_MARGIN_M = 0.003
MAX_SPONGE_WIDTH_M = MEASURED_TIP_GAP_M - 2.0 * JAW_MARGIN_M

# How far the wiping TCP height must clear the top-down floor. Small, but not zero:
# at exactly the floor the clamp engages on every tick and the operator feels the
# descent stick without the sponge ever touching down.
FLOOR_MARGIN_M = 0.004
# **Derived from the usable GRIP DEPTH, not from the jaws' pad span, and the
# difference is the bug that cost five autonomous grasps.**
#
# It used to be ``MEASURED_JAW_PAD_SPAN_M + floor + margin`` = 74.90 mm. But
# ``protrusion`` was ``height - pad_span``, so the insertion demanded was *always*
# the pad span, 50.90 mm, whatever the height -- while the gripper body's central
# boss allows only 38.18 mm for a block crossing the centreline. The tallest sponge
# that could actually be inserted was 62.18 mm, and this floor rejected everything
# under 74.90 mm. **The accepted band and the graspable band were disjoint: every
# sponge the validation permitted was one the gripper could not take.**
#
# Sized off SAFE_GRIP_DEPTH_M so both ends now come from the same measurement.
MIN_SPONGE_HEIGHT_M = SAFE_GRIP_DEPTH_M + TOPDOWN_FLOOR_M + FLOOR_MARGIN_M
# The ceiling that was missing entirely. Insertion is `height - protrusion`, which is
# now SAFE_GRIP_DEPTH_M by construction, so what bounds height from above is how much
# the sponge may protrude before it is a lever rather than a pad.
MAX_SPONGE_HEIGHT_M = MEASURED_USABLE_GRIP_DEPTH_M + TOPDOWN_FLOOR_M + 0.040

# Where the sponge waits. Mount-polar, like everything else placed in this cell.
#
# Chosen against three things at once and none of them is arbitrary: inside the
# working half-annulus, clear of the sink opening (whose front lip is at x = 0.2289,
# and this lands 43 mm in front of it), and well away from the puddle's own default
# so the arm is not asked to stand in the spill to pick its sponge up.
DEFAULT_SPONGE_RADIUS_M = 0.18
DEFAULT_SPONGE_AZIMUTH_DEG = 55.0


@dataclass(frozen=True)
class SpongeConfig:
    """A free rigid block for the jaws to hold against the worktop and drag."""

    # The push face, across the stroke. Free -- no gripper measurement bounds it.
    length: float = 0.090
    # The pinch axis. Bounded by MEASURED_TIP_GAP_M, and set to the one width this
    # project has a recorded success at -- parol6_scene's grasp cube is 0.030 for the
    # same reason, with 0.040 recorded as "did not go in".
    #
    # **What the extra clearance buys is YAW tolerance, and that is the point.** The
    # slot is 47.363 mm and this block is 90 mm long, so a yaw error rotates its
    # corners into the fingers: at 0.036 there is 5.68 mm a side and it jams at 7.45
    # degrees, at 0.030 there is 8.68 mm and 11.52 degrees. Measured, the arm stopped
    # its descent with the fingertip plane 1.8 mm ABOVE a 75 mm sponge -- the
    # signature of a top corner caught on a fingertip rather than of the block being
    # too wide to enter at all.
    width: float = 0.030
    # See the module docstring. Two measured constraints meet here.
    height: float = 0.075
    # Explicit, never a density -- CLAUDE.md's standing rule against
    # CableConfig.segment_mass. Deliberately heavier than a real ~20 g sponge for the
    # reason recorded there: a body two orders of magnitude lighter than the arm
    # holding it is a mass ratio PhysX solves badly, and the jaws jitter on contact.
    mass: float = 0.060
    radius: float = DEFAULT_SPONGE_RADIUS_M
    azimuth_deg: float = DEFAULT_SPONGE_AZIMUTH_DEG
    # Grippier than the grasp cube's 0.9/0.8, because unlike the cube this is dragged
    # sideways under load rather than merely lifted. Authored rather than left unset:
    # PhysX combines the two bodies' materials, so an unauthored one falls back to the
    # engine default on the sponge's side of every contact -- CLAUDE.md records the
    # same gap making the B601's fingers slide off everything.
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

        The single derived number this whole design turns on. It is simultaneously
        the TCP height for grasping (the sponge enters ``SAFE_GRIP_DEPTH_M`` with it
        standing on the counter) and the TCP height for wiping (underside on the
        counter). One number, both jobs.

        **It is derived from the grip DEPTH, not the jaws' pad span.** The pad span
        is how much finger there is; the grip depth is how far an object can go in
        before it meets the body's drive boss -- 38.18 mm against the span's 50.90.
        Using the span here demanded an insertion 12.72 mm deeper than exists, so the
        commanded grasp pose was unreachable and five attempts stalled on it.
        """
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

    Must run before ``World()``/``world.reset()``, like everything else physical on
    this stage: a physics tensor view created after PhysX initializes them is
    invalidated.

    ``kinematic=True`` is what ``kitchen_spill_check.py`` uses to script the sponge
    along a stroke with **no arm in the scene at all** -- the stage that answers
    "can a sponge do this?" before anything is asked of the robot. A kinematic body
    still collides and still pushes; it just is not pushed back.

    **No contact offset is authored**, deliberately, for the reason
    ``parol6_scene.build_grasp_cube`` records: CLAUDE.md's measured table has every
    sub-minimum offset silently discarding the collider, while authoring none at all
    lands correctly.

    The long axis is laid along **world X**, across the shipped stroke's -Y push, so
    the 0.090 m face sweeps broadside rather than edge-on.
    """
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

    Pure, so the caller supplies the read-backs off the live ``RigidPrim`` and this
    decides what they mean -- the same split as ``parol6_scene.verify_grasp_cube``,
    and here it carries a third job those do not: a sponge that **tipped** shows up as
    a large drop in Z with the centre roughly where it was, because a 0.075 m block
    lying on its 0.036 m side has its centre at 0.018 m instead of 0.0375 m.
    """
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
