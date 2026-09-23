"""A spill on the kitchen counter: PBD liquid, loose dirt, and the sink as the goal.
Upstream's particle demos are centimetre/Y-up; this stage is metre/Z-up, so ``particle_contact_offset`` is guarded to 0.003-0.050 m by name."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from parol6.kitchen_scene import (
    COUNTER_TOP_Z,
    SINK_BASIN_Z,
    SINK_OPENING_X,
    SINK_OPENING_Y,
    is_over_the_sink,
)

SPILL_ROOT = "/World/Spill"
PARTICLE_SYSTEM_PATH = f"{SPILL_ROOT}/ParticleSystem"
PBD_MATERIAL_PATH = f"{SPILL_ROOT}/Water"
LIQUID_POINTS_PATH = f"{SPILL_ROOT}/Liquid"


def liquid_points_path(index: int = 0) -> str:
    """Path of patch ``index``'s particle set.
    One particle system, many point sets -- every patch shares the same offsets and material."""
    return f"{SPILL_ROOT}/Liquid{int(index):02d}"
DIRT_ROOT = f"{SPILL_ROOT}/Dirt"
DIRT_PHYSICS_MATERIAL_PATH = f"{SPILL_ROOT}/DirtPhysicsMaterial"

# Two-sided guard: too low and fluid silently sinks through the counter; too high
# means a centimetre-authored value (upstream demos run 1.0-7.0) was pasted in.
MIN_PARTICLE_CONTACT_OFFSET_M = 0.003
MAX_PARTICLE_CONTACT_OFFSET_M = 0.050

# PhysX's own documented relationships, so one authored number fixes the rest.
FLUID_REST_OFFSET_SCALE = 0.6
SOLID_REST_OFFSET_SCALE = 0.9

# PBD is GPU-only, sharing an 8 GB dev card with rendering; a cap rather than a
# warning, since a puddle that quietly asks for 200k particles takes the machine down.
MAX_PARTICLE_COUNT = 20000

# How far below the counter top before a body counts as having left the worktop --
# bigger than resting penetration, smaller than the basin's 0.164 m drop.
LEFT_THE_COUNTER_M = 0.020

# Water. Reported against the authored particle mass rather than used to derive it.
WATER_DENSITY = 1000.0


# The metric


@dataclass(frozen=True)
class SinkScore:
    """Where a population of bodies ended up. The whole definition of "clean".
    ``elsewhere`` is the diagnostic: below the counter top but not over the sink."""

    total: int
    in_sink: int
    on_counter: int
    elsewhere: int

    def __post_init__(self) -> None:
        if self.in_sink + self.on_counter + self.elsewhere != self.total:
            raise ValueError(
                f"SinkScore buckets {self.in_sink}/{self.on_counter}/{self.elsewhere} "
                f"do not sum to {self.total}"
            )

    @property
    def fraction_in_sink(self) -> float:
        return 0.0 if self.total == 0 else float(self.in_sink) / float(self.total)

    @property
    def fraction_elsewhere(self) -> float:
        return 0.0 if self.total == 0 else float(self.elsewhere) / float(self.total)

    def __str__(self) -> str:
        return (
            f"{self.in_sink}/{self.total} in the sink ({self.fraction_in_sink * 100:.0f}%), "
            f"{self.on_counter} still on the counter, {self.elsewhere} elsewhere"
        )


def sink_score(
    positions,
    *,
    surface_z: float = COUNTER_TOP_Z,
    margin_m: float = LEFT_THE_COUNTER_M,
    basin_margin_m: float = 0.05,
) -> SinkScore:
    """Bucket world positions into in-sink / on-counter / elsewhere.
    "In-sink" means left through the basin footprint plus a margin, not "resting in the basin"."""
    in_sink = on_counter = elsewhere = 0
    counter_floor = float(surface_z) - float(margin_m)
    margin = float(basin_margin_m)
    for position in positions:
        x, y, z = (float(v) for v in position)
        if z >= counter_floor:
            on_counter += 1
        elif (
            SINK_OPENING_X[0] - margin <= x <= SINK_OPENING_X[1] + margin
            and SINK_OPENING_Y[0] - margin <= y <= SINK_OPENING_Y[1] + margin
        ):
            in_sink += 1
        else:
            elsewhere += 1
    return SinkScore(
        total=in_sink + on_counter + elsewhere,
        in_sink=in_sink,
        on_counter=on_counter,
        elsewhere=elsewhere,
    )


def below_basin(positions, *, basin_z: float = SINK_BASIN_Z, margin_m: float = 0.02) -> int:
    """How many bodies went past the basin floor rather than resting in it.
    Reported, never scored -- most liquid that reaches the basin leaks through to the room floor."""
    floor = float(basin_z) - float(margin_m)
    return sum(1 for p in positions if float(p[2]) < floor)


def verify_particles_are_live(seeded, measured, *, min_motion_m: float = 1e-5) -> str:
    """Assert the particles are actually simulating **and** reaching USD.
    A read-back identical to the seed means one of three silent failures: GPU off, Fabric on, or readback suppressed."""
    if len(seeded) != len(measured):
        raise RuntimeError(
            f"seeded {len(seeded)} particles but read back {len(measured)}"
        )
    moves = sorted(
        max(abs(float(a[i]) - float(b[i])) for i in range(3))
        for a, b in zip(seeded, measured)
    )
    motion = moves[-1] if moves else 0.0
    median = moves[len(moves) // 2] if moves else 0.0
    if motion < min_motion_m:
        raise RuntimeError(
            f"not one of {len(measured)} particles moved more than {motion:.2e} m while "
            "settling, so the liquid is FROZEN AT ITS SEED. Check, in this order: GPU "
            "dynamics on the physics scene, Fabric off, and /physics/suppressReadback "
            "cleared. Every number taken against this puddle would be meaningless"
        )
    # Median as well as max: a couple of particles that leaked through the worktop
    # fall the counter's whole height and make the max meaningless as a summary.
    return (
        f"PASS: the liquid is live -- settling moved it a median {median * 1000:.1f} mm "
        f"and at most {motion * 1000:.1f} mm"
    )


def stroke_for(
    mount,
    spill,
    sponge,
    *,
    press_depth_m: float,
    lateral_offset_m: float = 0.0,
) -> tuple[float, float, float, float]:
    """Where the sponge starts, where it ends, and at what height it presses.
    Returns ``(x, start_y, end_y, press_z)`` in world metres, derived from the spill's seeded footprint."""
    seeds = spill.particle_positions(mount, mount.surface_z)
    center_x, center_y = spill.world_center(mount)
    fallback = (float(center_x), float(center_y + 0.5 * spill.span_y))
    return stroke_from_points(
        seeds,
        sponge,
        surface_z=mount.surface_z,
        press_depth_m=press_depth_m,
        lateral_offset_m=lateral_offset_m,
        fallback=fallback,
    )


def stroke_from_points(
    points,
    sponge,
    *,
    surface_z: float,
    press_depth_m: float,
    lateral_offset_m: float = 0.0,
    fallback: tuple[float, float] | None = None,
) -> tuple[float, float, float, float]:
    """The same stroke, derived from an explicit set of points.
    Callers must pass points still on the counter (see ``leftovers_on_counter``), not basin-fallen ones."""
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    if xs:
        center_x = 0.5 * (min(xs) + max(xs))
        far_y = max(ys)
    elif fallback is not None:
        center_x, far_y = float(fallback[0]), float(fallback[1])
    else:
        raise ValueError("stroke_from_points needs either points or a fallback centre")
    # Start with the sponge's leading face just outside the puddle, so the first
    # contact is a push rather than a drop onto the middle of it.
    start_y = far_y + 0.5 * sponge.width + 0.02
    # Finish inside the basin's y-span, so the material carried ahead of the sponge
    # is over the hole when the sponge lifts away from it.
    end_y = SINK_OPENING_Y[1] - 0.030
    x = center_x + lateral_offset_m
    # The sponge's CENTRE height with its underside on the counter, less the
    # commanded press depth.
    press_z = float(surface_z) + 0.5 * sponge.height - press_depth_m
    return float(x), float(start_y), float(end_y), float(press_z)


def leftovers_on_counter(positions, *, surface_z: float = COUNTER_TOP_Z) -> list:
    """The subset of ``positions`` still resting on the worktop.
    Lifted out so a planner acts on the same set other call sites report, rather than a third copy."""
    floor = float(surface_z) - LEFT_THE_COUNTER_M
    return [p for p in positions if float(p[2]) >= floor]


def describe_leftovers(positions, *, surface_z: float = COUNTER_TOP_Z) -> str:
    """Where the material still on the counter actually is.
    Distinguishes upstream-of-stroke (too short) from beside-it (spill wider than the sponge)."""
    floor = float(surface_z) - LEFT_THE_COUNTER_M
    left = [p for p in positions if float(p[2]) >= floor]
    if not left:
        return "nothing left on the counter"
    xs = [float(p[0]) for p in left]
    ys = [float(p[1]) for p in left]
    return (
        f"{len(left)} left on the counter, spanning x {min(xs):+.3f}..{max(xs):+.3f} "
        f"({(max(xs) - min(xs)) * 1000:.0f} mm), y {min(ys):+.3f}..{max(ys):+.3f} "
        f"({(max(ys) - min(ys)) * 1000:.0f} mm)"
    )


def verify_spill_settled(
    positions,
    *,
    surface_z: float = COUNTER_TOP_Z,
    leak_tolerance: float = 0.02,
) -> str:
    """Assert the puddle is resting **on** the counter and has not leaked through it.
    This is the first check the spill check runs; everything else builds on it."""
    score = sink_score(positions, surface_z=surface_z)
    if score.total == 0:
        raise RuntimeError(
            "the liquid read back as zero particles. Either the particle set never "
            "composed, or PhysX is not writing positions back to USD -- note that "
            "upstream's own particle demo constructs with fabric explicitly disabled"
        )
    if score.fraction_elsewhere > leak_tolerance:
        raise RuntimeError(
            f"{score.elsewhere} of {score.total} particles "
            f"({score.fraction_elsewhere * 100:.0f}%) are below the counter top and not "
            f"over the sink: the puddle is LEAKING THROUGH the counter's collision mesh. "
            f"Nothing reports this on its own. Raise particle_contact_offset, or check "
            f"that kitchen_scene._fix_counter_collision_offsets still runs"
        )
    if score.in_sink:
        raise RuntimeError(
            f"{score.in_sink} of {score.total} particles are already in the sink before "
            "anything has wiped: the puddle was seeded over the basin. Move it -- "
            "SpillConfig rejects that placement, so this means the mount moved under it"
        )
    heights = [float(p[2]) - float(surface_z) for p in positions]
    heights.sort()
    median = heights[len(heights) // 2]
    return (
        f"PASS: {score.total} liquid particles settled on the counter, median "
        f"{median * 1000:+.1f} mm above the surface, none through it and none in the sink"
    )


# The liquid


@dataclass(frozen=True)
class SpillConfig:
    """A puddle of PBD water on the worktop.
    Placed mount-polar since the reachable set is a half-annulus; every offset derives from ``particle_contact_offset``."""

    # Mount-relative centre placement: constrained by the 0.31 m annulus (whole footprint), the sink's near lip, and its x-span.
    radius: float = 0.233
    azimuth_deg: float = -31.0
    # Carriage position (world Y) needed to work this patch, since radius/azimuth are about the rail-mounted shoulder.
    carriage_y: float = 0.0
    # Footprint and layer count: sized to the sponge's 90 mm band, with margin for the
    # puddle spreading as it collapses out of its seeded layers.
    span_x: float = 0.06
    span_y: float = 0.06
    # One layer, not two: two layers of an 80 mm footprint was a 13 mm deep puddle,
    # far thicker than a real spill, and too deep to be pushed rather than flowed around.
    layers: int = 1
    # The master offset, in metres (not the demo's 1.0..7.0, which is centimetres).
    # 0.004 makes a single layer a 4.8 mm film rather than 7.2 mm.
    particle_contact_offset: float = 0.004
    # Explicit, never derived from a density, so geometry changes can't silently
    # re-derive the mass; ``density`` reports what this implies instead.
    particle_mass: float = 0.00011
    # PBD water, transcribed from particleUtils.AddPBDMaterialWater at this stage's metersPerUnit of 1.0.
    cohesion: float = 0.01
    surface_tension: float = 0.0074
    friction: float = 0.10
    viscosity: float = 0.0000017
    damping: float = 0.0
    vorticity_confinement: float = 0.0
    color: tuple[float, float, float] = (0.18, 0.42, 0.68)
    # Off by default because it blinds the measurement: with it on, ``points`` reads back zero particles.
    isosurface: bool = False

    def __post_init__(self) -> None:
        offset = float(self.particle_contact_offset)
        if offset < MIN_PARTICLE_CONTACT_OFFSET_M:
            raise ValueError(
                f"particle_contact_offset {offset:.5f} m is under the "
                f"{MIN_PARTICLE_CONTACT_OFFSET_M} m floor. Below it the fluid sinks "
                "through the counter's collision mesh with no error anywhere -- the same "
                "silent shape as the sub-minimum contact offset CLAUDE.md records "
                "discarding a collider and free-falling 219 m"
            )
        if offset > MAX_PARTICLE_CONTACT_OFFSET_M:
            raise ValueError(
                f"particle_contact_offset {offset:.5f} m is over the "
                f"{MAX_PARTICLE_CONTACT_OFFSET_M} m ceiling, which almost certainly means "
                "a CENTIMETRE value from an upstream demo has been pasted into a metre "
                "stage. omni.physx's own ParticleSamplerDemo offers 1.0 to 7.0 and is "
                "authored in centimetres and Y-up; this stage is metres and Z-up"
            )
        if self.layers < 1:
            raise ValueError(f"a puddle needs at least one particle layer, got {self.layers}")
        if self.span_x <= 0.0 or self.span_y <= 0.0:
            raise ValueError(f"puddle footprint must be positive, got {self.span_x}x{self.span_y}")
        if self.particle_mass <= 0.0:
            raise ValueError(f"particle_mass must be positive, got {self.particle_mass}")
        if self.particle_count > MAX_PARTICLE_COUNT:
            raise ValueError(
                f"this puddle asks for {self.particle_count} particles, over the "
                f"{MAX_PARTICLE_COUNT} cap. PBD runs on the GPU only and the dev card is "
                "an 8 GB RTX 5050 Laptop already carrying the SimReady kitchen and RTX "
                "lighting. Shrink the footprint, drop a layer, or raise "
                "particle_contact_offset (which coarsens the fluid)"
            )

    # derived offsets, all from the one master

    @property
    def fluid_rest_offset(self) -> float:
        return FLUID_REST_OFFSET_SCALE * float(self.particle_contact_offset)

    @property
    def solid_rest_offset(self) -> float:
        return SOLID_REST_OFFSET_SCALE * float(self.particle_contact_offset)

    @property
    def contact_offset(self) -> float:
        """Where contact with rigid and static geometry begins to be generated."""
        return float(self.particle_contact_offset)

    @property
    def rest_offset(self) -> float:
        """Where the fluid comes to rest against the counter. Matches its own rest
        offset so a settled puddle sits on the worktop rather than hovering over it."""
        return self.fluid_rest_offset

    @property
    def particle_spacing(self) -> float:
        """Seeding pitch for a fluid grid: twice the fluid rest offset."""
        return 2.0 * self.fluid_rest_offset

    @property
    def grid_dims(self) -> tuple[int, int, int]:
        spacing = self.particle_spacing
        return (
            max(1, int(round(float(self.span_x) / spacing))),
            max(1, int(round(float(self.span_y) / spacing))),
            int(self.layers),
        )

    @property
    def particle_count(self) -> int:
        dim_x, dim_y, dim_z = self.grid_dims
        return dim_x * dim_y * dim_z

    @property
    def total_mass(self) -> float:
        return self.particle_count * float(self.particle_mass)

    @property
    def density(self) -> float:
        """kg/m3 this mass and spacing imply. Reported, never used to derive anything."""
        return float(self.particle_mass) / (self.particle_spacing ** 3)

    def mount_at_patch(self, mount):
        """``mount`` with the shoulder slid to this patch's carriage position.
        Same operation ``parol6_teleop._live_mount`` does live; this is its authoring-time twin."""
        from dataclasses import replace

        return replace(mount, mount_y=float(self.carriage_y))

    def world_center(self, mount) -> tuple[float, float]:
        """Centre of the puddle on the worktop, in world coordinates."""
        angle = math.radians(self.azimuth_deg)
        at_patch = self.mount_at_patch(mount)
        return at_patch.to_world(
            self.radius * math.cos(angle), self.radius * math.sin(angle)
        )

    def particle_positions(self, mount, surface_z: float) -> list[tuple[float, float, float]]:
        """The seeded grid, in world coordinates, resting on ``surface_z``.
        First layer sits one fluid rest offset above the surface, so it starts in contact rather than dropping in."""
        center_x, center_y = self.world_center(mount)  # already at the patch carriage
        dim_x, dim_y, dim_z = self.grid_dims
        spacing = self.particle_spacing
        low_x = center_x - 0.5 * (dim_x - 1) * spacing
        low_y = center_y - 0.5 * (dim_y - 1) * spacing
        low_z = float(surface_z) + self.fluid_rest_offset
        return [
            (low_x + i * spacing, low_y + j * spacing, low_z + k * spacing)
            for i in range(dim_x)
            for j in range(dim_y)
            for k in range(dim_z)
        ]

    def deliverable_fraction(self, mount) -> float:
        """Fraction of the puddle a straight push toward the sink could ever deliver.
        Liquid outside the basin's x-span can't be pushed in along -Y; reported since a stroke need not be axis-aligned."""
        seeds = self.particle_positions(mount, mount.surface_z)
        if not seeds:
            return 0.0
        over = sum(1 for p in seeds if SINK_OPENING_X[0] <= p[0] <= SINK_OPENING_X[1])
        return float(over) / float(len(seeds))

    def validate_placement(self, mount) -> None:
        """Reject a puddle that is unreachable, or already in the sink.
        Checked over the whole seeded footprint, not just the centre -- a centre can be in-zone with corners outside it."""
        at_patch = self.mount_at_patch(mount)
        center_x, center_y = self.world_center(mount)
        seeds = self.particle_positions(mount, mount.surface_z)
        over_sink = [p for p in seeds if is_over_the_sink(p[0], p[1])]
        if over_sink:
            raise ValueError(
                f"{len(over_sink)} of {len(seeds)} liquid particles are seeded over the "
                f"sink opening and would fall into the basin with nothing having wiped "
                f"them. The puddle centre is ({center_x:+.3f}, {center_y:+.3f}) and its "
                f"footprint is {self.span_x:.3f} x {self.span_y:.3f} m; seed it on solid "
                "worktop and let the arm push it in"
            )
        if not at_patch.in_work_zone(center_x, center_y):
            raise ValueError(
                f"the puddle centre ({center_x:+.3f}, {center_y:+.3f}) is outside the "
                f"measured work zone (radius {self.radius:.3f} m, azimuth "
                f"{self.azimuth_deg:+.1f} deg) even with the carriage at "
                f"{self.carriage_y:+.3f} m. That zone is a HALF-ANNULUS about the "
                "shoulder -- radius, azimuth and the box clip all have to pass"
            )
        unreachable = [p for p in seeds if not at_patch.in_work_zone(p[0], p[1])]
        if unreachable:
            print(
                f"[kitchen_spill] NOTE: {len(unreachable)} of {len(seeds)} seeded particles "
                f"are outside the work zone -- the arm cannot reach that part of the spill "
                f"where it starts. The centre is reachable and liquid spreads, so this is "
                f"reported rather than refused; shrink the footprint or move the radius "
                f"in from {self.radius:.3f} m",
                flush=True,
            )


@dataclass(frozen=True)
class SpillInfo:
    """What an entrypoint needs after the liquid is built."""

    particle_system_path: str
    points_path: str
    center: tuple[float, float]
    particle_count: int
    config: SpillConfig = field(repr=False, default_factory=SpillConfig)

def _ensure_particle_system(stage: object, config: "SpillConfig") -> None:
    """Author the one particle system, its material and its post-processing.
    One system, many point sets -- every patch shares it. No-op if it already exists."""
    from omni.physx.scripts import particleUtils, physicsUtils
    from pxr import Gf, Sdf, UsdShade

    if stage.GetPrimAtPath(Sdf.Path(PARTICLE_SYSTEM_PATH)).IsValid():
        return

    scene_path = Sdf.Path("/World/PhysicsScene")
    if not stage.GetPrimAtPath(scene_path).IsValid():
        raise RuntimeError(
            "no UsdPhysics.Scene at /World/PhysicsScene; the particle system needs one "
            "as its simulation owner and must be authored after it"
        )

    particle_system = particleUtils.add_physx_particle_system(
        stage,
        Sdf.Path(PARTICLE_SYSTEM_PATH),
        particle_system_enabled=True,
        simulation_owner=scene_path,
        # All five authored explicitly: physics that must reach PhysX shouldn't rely
        # on unstated defaults.
        contact_offset=config.contact_offset,
        rest_offset=config.rest_offset,
        particle_contact_offset=config.particle_contact_offset,
        solid_rest_offset=config.solid_rest_offset,
        fluid_rest_offset=config.fluid_rest_offset,
        solver_position_iterations=16,
        # Caps particle speed so the sponge can't tunnel a particle through the worktop.
        max_velocity=5.0,
        global_self_collision_enabled=True,
        non_particle_collision_enabled=True,
    )
    if particle_system is None:
        raise RuntimeError(f"PhysX would not define a particle system at {PARTICLE_SYSTEM_PATH}")

    material_path = Sdf.Path(PBD_MATERIAL_PATH)
    # One prim carries two materials (per upstream's own arrangement): the isosurface
    # takes its look from the material bound here, not from displayColor on the points.
    material = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, material_path.AppendChild("Shader"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*config.color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.15)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.75)
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.33)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

    particleUtils.add_pbd_particle_material(
        stage,
        material_path,
        friction=config.friction,
        viscosity=config.viscosity,
        cohesion=config.cohesion,
        surface_tension=config.surface_tension,
        damping=config.damping,
        vorticity_confinement=config.vorticity_confinement,
    )
    system_prim = stage.GetPrimAtPath(Sdf.Path(PARTICLE_SYSTEM_PATH))
    physicsUtils.add_physics_material_to_prim(stage, system_prim, material_path)
    UsdShade.MaterialBindingAPI.Apply(system_prim)
    UsdShade.MaterialBindingAPI(system_prim).Bind(material)

    if config.isosurface:
        # Deliberately all-defaults: these lengths auto-derive from the particle contact offset above.
        particleUtils.add_physx_particle_isosurface(stage, Sdf.Path(PARTICLE_SYSTEM_PATH))
        particleUtils.add_physx_particle_smoothing(stage, Sdf.Path(PARTICLE_SYSTEM_PATH))
        # Anisotropy numbers ARE set because upstream sets them for the isosurface
        # case; they're ratios, not lengths, so they carry across units unchanged.
        particleUtils.add_physx_particle_anisotropy(
            stage, Sdf.Path(PARTICLE_SYSTEM_PATH), scale=5.0, min=1.0, max=2.0
        )


def build_spill(
    stage: object, mount, config: SpillConfig | None = None, *, index: int = 0
) -> SpillInfo:
    """Author one patch of PBD water resting on the work surface.
    Must run before ``World()``/``world.reset()``. The points prim has no transform ops, so readback is world-space."""
    from omni.physx.scripts import particleUtils
    from pxr import Gf, Sdf, UsdGeom

    config = config or SpillConfig()
    config.validate_placement(mount)

    UsdGeom.Xform.Define(stage, Sdf.Path(SPILL_ROOT))
    _ensure_particle_system(stage, config)
    points_path = liquid_points_path(index)

    positions = config.particle_positions(mount, mount.surface_z)
    points = particleUtils.add_physx_particleset_points(
        stage,
        Sdf.Path(points_path),
        [Gf.Vec3f(*p) for p in positions],
        [Gf.Vec3f(0.0)] * len(positions),
        [config.fluid_rest_offset * 2.0] * len(positions),
        Sdf.Path(PARTICLE_SYSTEM_PATH),
        self_collision=True,
        fluid=True,
        # Patches share a group so they merge into one body of liquid if the operator
        # ever pushes two together, which is what real puddles do.
        particle_group=0,
        particle_mass=float(config.particle_mass),
        density=0.0,
    )
    points.CreateDisplayColorAttr([Gf.Vec3f(*config.color)])

    ops = UsdGeom.Xformable(points.GetPrim()).GetOrderedXformOps()
    if ops:
        raise RuntimeError(
            f"{points_path} carries transform ops {[op.GetOpName() for op in ops]}. "
            "The points attribute is read back as world coordinates by sink_score, and an "
            "xform op here would offset every measurement without reporting anything"
        )

    center = config.world_center(mount)
    deliverable = config.deliverable_fraction(mount)
    print(
        f"[kitchen_spill] puddle {index} at ({center[0]:+.3f}, {center[1]:+.3f}) with the "
        f"carriage at {config.carriage_y:+.3f}: {config.particle_count} particles, "
        f"{config.span_x * 1000:.0f}x{config.span_y * 1000:.0f} mm x {config.layers} "
        f"layer(s), {config.total_mass * 1000:.0f} g, spacing "
        f"{config.particle_spacing * 1000:.1f} mm, particle contact offset "
        f"{config.particle_contact_offset * 1000:.1f} mm",
        flush=True,
    )
    # Which way the basin is and how far, signed and named -- printing a fixed
    # direction was wrong for the patches furthest from the sink.
    if center[1] > SINK_OPENING_Y[1]:
        gap, direction = center[1] - SINK_OPENING_Y[1], "-Y"
    elif center[1] < SINK_OPENING_Y[0]:
        gap, direction = SINK_OPENING_Y[0] - center[1], "+Y"
    else:
        gap, direction = 0.0, "none -- it is already level with the basin"
    print(
        f"[kitchen_spill]   the basin is {gap * 1000:.0f} mm away, push {direction}; "
        f"{deliverable * 100:.0f}% of the patch sits on x-columns that cross it "
        f"({SINK_OPENING_X[0]:+.3f}..{SINK_OPENING_X[1]:+.3f})"
        + ("" if deliverable > 0.99 else " -- a straight push cannot deliver the rest"),
        flush=True,
    )
    if index == 0:
        print(
            f"[kitchen_spill] {config.density:.0f} kg/m3 against water's {WATER_DENSITY:.0f}; "
            "the mass is authored, not derived from a density, and this line reports the "
            "consequence rather than hiding it",
            flush=True,
        )
        print(
            "[kitchen_spill] isosurface on (with smoothing and anisotropy): the puddle "
            "renders as an extracted surface rather than as the solver's own spheres"
            if config.isosurface
            else "[kitchen_spill] isosurface OFF: the puddle renders as the solver spheres it is",
            flush=True,
        )
    return SpillInfo(
        particle_system_path=PARTICLE_SYSTEM_PATH,
        points_path=points_path,
        center=(float(center[0]), float(center[1])),
        particle_count=config.particle_count,
        config=config,
    )


def read_particle_positions(stage: object, points_path: str | None = None):
    """The live particle positions, as a list of ``(x, y, z)`` world tuples.
    Empty is treated as failure, not an empty puddle -- that would look like a perfectly cleaned one."""
    from pxr import UsdGeom

    if points_path is not None:
        paths = [points_path]
    else:
        # Every patch, gathered. The spill is one population as far as the score is
        # concerned -- an operator who pushes two puddles together has one puddle.
        root = stage.GetPrimAtPath(SPILL_ROOT)
        paths = (
            [
                str(child.GetPath())
                for child in root.GetChildren()
                if child.GetName().startswith("Liquid")
            ]
            if root and root.IsValid()
            else []
        )
    gathered = []
    for path in sorted(paths):
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            continue
        attribute = UsdGeom.Points(prim).GetPointsAttr()
        if not attribute:
            continue
        value = attribute.Get()
        if value is None:
            continue
        gathered.extend((float(q[0]), float(q[1]), float(q[2])) for q in value)
    return gathered


# The dirt


@dataclass(frozen=True)
class DirtConfig:
    """Loose crumbs on the worktop, for the sponge to sweep in alongside the liquid.
    Rigid bodies needing no GPU, scattered from a seeded generator so runs stay comparable."""

    count: int = 12
    size: float = 0.010
    # Explicit, never a density. Same rule as everywhere else here.
    mass: float = 0.002
    # Scatter radius sized to the sponge's 90 mm band, not the mess: at 0.055 crumbs
    # spanned wider than the band and strokes missed them.
    scatter_m: float = 0.035
    static_friction: float = 0.6
    dynamic_friction: float = 0.5
    restitution: float = 0.0
    color: tuple[float, float, float] = (0.35, 0.26, 0.16)
    seed: int = 6041

    def __post_init__(self) -> None:
        if self.count < 0:
            raise ValueError(f"dirt count must be non-negative, got {self.count}")
        if self.size <= 0.0:
            raise ValueError(f"dirt size must be positive, got {self.size}")
        if self.mass <= 0.0:
            raise ValueError(f"dirt mass must be positive, got {self.mass}")
        if self.scatter_m < 0.0:
            raise ValueError(f"dirt scatter must be non-negative, got {self.scatter_m}")
        if not 0.0 <= self.restitution <= 1.0:
            raise ValueError("Restitution must be in [0, 1]")

    def world_positions(
        self, center: tuple[float, float], surface_z: float
    ) -> list[tuple[float, float, float]]:
        """Crumb centres, scattered about ``center`` and resting on ``surface_z``.
        Rejection-sampled so no two crumbs overlap -- a uniform scatter let PhysX shove them apart unwiped."""
        rng = random.Random(self.seed)
        # Diagonal, not edge: two axis-aligned cubes touch corner-first.
        separation = float(self.size) * math.sqrt(2.0) * 1.05
        half = 0.5 * float(self.size)
        placed: list[tuple[float, float, float]] = []
        attempts = 0
        max_attempts = 400 * max(1, int(self.count))
        while len(placed) < int(self.count):
            attempts += 1
            if attempts > max_attempts:
                raise ValueError(
                    f"could not place {self.count} crumbs {self.size * 1000:.0f} mm across "
                    f"inside a {self.scatter_m * 1000:.0f} mm scatter without overlapping "
                    f"(got {len(placed)}). Overlapping bodies are shoved apart by PhysX on "
                    "the first step and drift before anything has wiped them. Widen "
                    "scatter_m, shrink the crumbs, or ask for fewer"
                )
            angle = rng.uniform(-math.pi, math.pi)
            # sqrt for a uniform areal scatter rather than a clump at the centre.
            radius = float(self.scatter_m) * math.sqrt(rng.random())
            x = float(center[0]) + radius * math.cos(angle)
            y = float(center[1]) + radius * math.sin(angle)
            if any(math.hypot(x - px, y - py) < separation for px, py, _ in placed):
                continue
            placed.append((x, y, float(surface_z) + half))
        return placed


    def validate_placement(self, center, surface_z: float, mount) -> None:
        """Reject crumbs seeded over the basin, and report any out of reach.
        Sink placement is a hard failure; being merely out of reach is reported, since crumbs get shoved."""
        placed = self.world_positions(center, surface_z)
        over_sink = [p for p in placed if is_over_the_sink(p[0], p[1])]
        if over_sink:
            raise ValueError(
                f"{len(over_sink)} of {len(placed)} crumbs are seeded over the sink "
                f"opening and would drop into the basin unwiped. Their scatter is "
                f"{self.scatter_m:.3f} m about ({center[0]:+.3f}, {center[1]:+.3f})"
            )
        unreachable = [p for p in placed if not mount.in_work_zone(p[0], p[1])]
        if unreachable:
            print(
                f"[kitchen_spill] NOTE: {len(unreachable)} of {len(placed)} crumbs start "
                f"outside the work zone. Reported rather than refused -- crumbs get "
                f"pushed around -- but shrink scatter_m if the arm cannot start on them",
                flush=True,
            )


@dataclass(frozen=True)
class DirtInfo:
    """What an entrypoint needs after the dirt is built."""

    prim_paths: tuple[str, ...]
    positions: tuple[tuple[float, float, float], ...]
    config: DirtConfig = field(repr=False, default_factory=DirtConfig)


def build_dirt(
    stage: object,
    center: tuple[float, float],
    surface_z: float,
    config: DirtConfig | None = None,
    *,
    mount=None,
    index: int = 0,
) -> DirtInfo:
    """Author the loose crumbs, resting on the work surface.
    Must run before ``World()``/``world.reset()``. No contact offset is authored -- the engine default lands correctly."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    config = config or DirtConfig()
    if mount is not None:
        config.validate_placement(center, surface_z, mount)
    UsdGeom.Xform.Define(stage, Sdf.Path(DIRT_ROOT))

    UsdShade.Material.Define(stage, Sdf.Path(DIRT_PHYSICS_MATERIAL_PATH))
    material_prim = stage.GetPrimAtPath(DIRT_PHYSICS_MATERIAL_PATH)
    material = UsdPhysics.MaterialAPI.Apply(material_prim)
    material.CreateStaticFrictionAttr().Set(float(config.static_friction))
    material.CreateDynamicFrictionAttr().Set(float(config.dynamic_friction))
    material.CreateRestitutionAttr().Set(float(config.restitution))

    positions = config.world_positions(center, surface_z)
    paths: list[str] = []
    half = 0.5 * float(config.size)
    for i, position in enumerate(positions):
        path = f"{DIRT_ROOT}/Crumb{int(index):02d}_{i:02d}"
        cube = UsdGeom.Cube.Define(stage, Sdf.Path(path))
        cube.CreateSizeAttr(float(config.size))
        cube.CreateExtentAttr([Gf.Vec3f(-half, -half, -half), Gf.Vec3f(half, half, half)])
        cube.CreateDisplayColorAttr([Gf.Vec3f(*config.color)])
        xformable = UsdGeom.Xformable(cube)
        xformable.ClearXformOpOrder()
        xformable.AddTranslateOp().Set(Gf.Vec3d(*position))

        prim = cube.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr().Set(float(config.mass))
        UsdShade.MaterialBindingAPI.Apply(prim)
        UsdShade.MaterialBindingAPI(prim).Bind(
            UsdShade.Material(material_prim),
            bindingStrength="weakerThanDescendants",
            materialPurpose="physics",
        )
        paths.append(path)

    print(
        f"[kitchen_spill] {len(paths)} crumbs scattered within {config.scatter_m * 1000:.0f} mm "
        f"of ({center[0]:+.3f}, {center[1]:+.3f}): {config.size * 1000:.0f} mm across, "
        f"{config.mass * 1000:.1f} g each, seed {config.seed}",
        flush=True,
    )
    return DirtInfo(
        prim_paths=tuple(paths),
        positions=tuple(positions),
        config=config,
    )


def verify_dirt_settled(
    info: DirtInfo,
    measured_positions,
    *,
    z_tolerance_m: float = 0.006,
    xy_tolerance_m: float = 0.030,
) -> str:
    """Assert the crumbs reached PhysX and are still on the counter.
    Lateral tolerance is deliberately loose -- the spill collapsing onto them is real physics, not a discarded collider."""
    authored = info.positions
    measured = [tuple(float(v) for v in p) for p in measured_positions]
    if len(measured) != len(authored):
        raise RuntimeError(
            f"read back {len(measured)} crumb positions for {len(authored)} authored crumbs"
        )
    worst_xy = 0.0
    worst_z = 0.0
    for want, got in zip(authored, measured):
        worst_xy = max(worst_xy, math.hypot(got[0] - want[0], got[1] - want[1]))
        worst_z = max(worst_z, abs(got[2] - want[2]))
    if worst_z > z_tolerance_m:
        raise RuntimeError(
            f"crumbs settled up to {worst_z * 1000:.1f} mm in Z from where they were "
            f"authored. A drop is the discarded-collider trap: the bodies are in free "
            f"fall and nothing will have reported it"
        )
    if worst_xy > xy_tolerance_m:
        raise RuntimeError(
            f"crumbs slid up to {worst_xy * 1000:.1f} mm sideways before anything wiped "
            f"them, past the {xy_tolerance_m * 1000:.0f} mm bound. Some lateral drift is "
            f"expected -- the puddle collapses onto them -- but this much means they were "
            f"seeded overlapping each other and PhysX shoved them apart"
        )
    return (
        f"PASS: {len(measured)} crumbs reached PhysX and are on the counter, having moved "
        f"{worst_xy * 1000:.1f} mm across and {worst_z * 1000:.1f} mm in Z as the spill "
        f"settled onto them"
    )


__all__ = [
    "COUNTER_TOP_Z",
    "SINK_BASIN_Z",
    "DirtConfig",
    "DirtInfo",
    "SinkScore",
    "SpillConfig",
    "SpillInfo",
    "build_dirt",
    "below_basin",
    "build_spill",
    "describe_leftovers",
    "read_particle_positions",
    "sink_score",
    "verify_dirt_settled",
    "verify_particles_are_live",
    "verify_spill_settled",
]
