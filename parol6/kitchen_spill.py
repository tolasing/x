"""A spill on the kitchen counter: PBD liquid, loose dirt, and the sink as the goal.

**"Clean" needs no cleaning model here, and that is the whole reason this shape was
chosen.** ``kitchen_scene`` already publishes the sink opening as a measured hole in
the work surface -- ``SINK_OPENING_X``, ``SINK_OPENING_Y``, ``SINK_BASIN_Z`` = 0.7029
against a ``COUNTER_TOP_Z`` of 0.92710 -- recorded there because a body placed over it
does not rest on the counter, it *drops 0.164 m into the basin*. So the success metric
for wiping is

    z < COUNTER_TOP_Z  and  is_over_the_sink(x, y)

which is physics read off the scene, identical for a water particle and for a crumb.
No soiling scalar, no swept-distance rule, no per-tile bookkeeping, and nothing that
can be tuned into agreeing with a desired answer. ``sink_score()`` is that test and it
is pure, so the arithmetic can be checked without a ``SimulationApp``.

## Isaac Sim 6.0.1 does have liquid, and it is raw PhysX

The full PBD stack is present: ``PhysxSchema.PhysxParticleSystem``,
``omni.physx.scripts.particleUtils`` (``AddPBDMaterialWater``, isosurface, anisotropy,
smoothing, Poisson mesh sampling) and three working demos in ``omni.physx.demos``.
There is **no Isaac-level wrapper** -- nothing under ``isaacsim*`` so much as mentions
``PhysxParticleSystem`` -- so this module authors the schema directly through
``particleUtils``.

## The unit trap, stated before it can be walked into

**Every upstream particle demo is authored in centimetres and Y-up.**
``ParticleSamplerDemo`` offers a particle contact offset of 1.0 to 7.0 and
``ParticleDemoBase.setup_base_scene`` asks for ``UsdGeom.Tokens.y``. This stage is
**metres and Z-up**. A contact offset copied across unconverted is not a small error:
1.0 would be a one-metre offset, and the off-by-ten in the other direction is exactly
what ``CLAUDE.md`` records costing a debugging cycle on the cable, where a
centimetre-authored 2.0 became 0.002 and PhysX silently discarded the collider.

``SpillConfig.__post_init__`` rejects **both** directions -- see
``MIN_PARTICLE_CONTACT_OFFSET_M`` and ``MAX_PARTICLE_CONTACT_OFFSET_M``. An offset
large enough to have been pasted from a centimetre demo is refused by name.

## Everything the offsets derive from is one number

``particle_contact_offset`` is the master, and PhysX's own documented relationships
give the rest: the fluid rest offset is 0.6 of it, and a fluid grid is seeded at twice
that. They are authored **explicitly** rather than left to default, the rule
``cable.py`` records for the D6 joints' ``physics:collisionEnabled``: this project does
not rely on unstated defaults for physics that has to reach PhysX.

``pxr`` and ``omni.physx`` imports are function-local so the dataclasses below can be
imported and checked before a ``SimulationApp`` exists, the rule every scene module
here follows.
"""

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

    **One particle system, many sets.** ``add_physx_particleset_points`` takes the
    system as an argument, so every patch shares ``PARTICLE_SYSTEM_PATH`` and only the
    point sets multiply -- which is what keeps the offsets, the material and the GPU
    buffers single-sourced across the whole spill.
    """
    return f"{SPILL_ROOT}/Liquid{int(index):02d}"
DIRT_ROOT = f"{SPILL_ROOT}/Dirt"
DIRT_PHYSICS_MATERIAL_PATH = f"{SPILL_ROOT}/DirtPhysicsMaterial"

# **The unit guard, and it is two-sided on purpose.**
#
# Below: PhysX discards what it cannot resolve, and CLAUDE.md's measured table has a
# 0.002 m contact offset composing cleanly, reporting as a collider, and free-falling
# 219 m. A particle system's failure is the same shape -- fluid that sinks through the
# counter with no error anywhere.
#
# Above: 0.05 m is far larger than any sane offset on a 0.10 m puddle, and it is the
# magnitude a value pasted from a centimetre-authored demo lands at (that demo's
# slider runs 1.0 to 7.0). Refusing it by name is what turns the unit trap into a
# message instead of a mystery.
MIN_PARTICLE_CONTACT_OFFSET_M = 0.003
MAX_PARTICLE_CONTACT_OFFSET_M = 0.050

# PhysX's own documented relationships, so one authored number fixes the rest.
FLUID_REST_OFFSET_SCALE = 0.6
SOLID_REST_OFFSET_SCALE = 0.9

# PBD is GPU-only and the dev card is an RTX 5050 Laptop with 8 GB (CLAUDE.md reads it
# off nvidia-smi), sharing that with RTX raytraced lighting and the SimReady kitchen.
# A cap rather than a warning: a puddle that quietly asks for 200k particles does not
# fail, it takes the machine down with it.
MAX_PARTICLE_COUNT = 20000

# How far below the counter top a body has to be before it counts as having left the
# worktop. Larger than any resting penetration and far smaller than the basin's
# 0.164 m drop, so neither a settled particle nor a fallen one is ambiguous.
LEFT_THE_COUNTER_M = 0.020

# Water. Reported against the authored particle mass rather than used to derive it.
WATER_DENSITY = 1000.0


# --------------------------------------------------------------------------------
# The metric
# --------------------------------------------------------------------------------


@dataclass(frozen=True)
class SinkScore:
    """Where a population of bodies ended up. The whole definition of "clean".

    Three buckets, and ``elsewhere`` is not a rounding bin -- it is the diagnostic.
    A body below the counter top that is **not** over the sink has gone through the
    worktop or off its edge, which for liquid is the leak this module's first check
    exists to catch and for a crumb is a miss that went on the floor.
    """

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

    Pure: hand it the read-back point array or a list of crumb positions and it
    decides what they mean. ``positions`` is any iterable of ``(x, y, z)``.

    **In-sink means "left the worktop through the basin", and that is deliberately
    not the same as "is resting in the basin".** Two measurements forced the
    distinction, in opposite directions, and both were got wrong once:

    * the sink opening's footprint is the **rim**, and the basin is wider below it, so
      a crumb that has fallen through and come to rest on the basin floor can settle
      outside ``SINK_OPENING_X/Y``. Scoring on the bare footprint counted 4 or 5 of 12
      crumbs a run as lost while they sat in the sink. Hence ``basin_margin_m``;
    * and scoring instead on *height between the counter top and the basin floor*
      fails the other way: measured, **40 of 144 water particles pour into the basin
      and keep going**, through its collider to the room floor. A 4.8 mm fluid
      particle leaks through geometry that holds a 10 mm crumb. That is worth knowing
      -- ``below_basin`` reports it -- but it is not a wiping failure. The liquid did
      leave the counter, through the sink, which is the whole task.

    So: below the counter top, and within the rim's footprint plus a basin margin.
    """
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

    Reported, never scored. A fluid particle is smaller than a crumb and leaks through
    geometry that holds one; measured, most of the liquid that reaches the basin ends
    up on the room floor below it. For the wiping question that is still a success --
    it left the counter through the sink -- but a silent leak is exactly the kind of
    thing this project makes loud rather than discovering later.
    """
    floor = float(basin_z) - float(margin_m)
    return sum(1 for p in positions if float(p[2]) < floor)


def verify_particles_are_live(seeded, measured, *, min_motion_m: float = 1e-5) -> str:
    """Assert the particles are actually simulating **and** reaching USD.

    Pure. Compares the seeded grid against the read-back and requires that something
    moved. A settling puddle always moves a little -- gravity pulls the upper layer
    down and the fluid relaxes sideways -- so a read-back that is bit-identical to the
    seed means one of three things, and every one of them is silent:

    * **the fluid is not simulating.** PBD is GPU-only, and Isaac's ``World`` resets
      the physics device to CPU, which clears the ``enableGPUDynamics`` flag the
      callers author. PhysX does log "Particles feature is only supported on GPU", but
      it logs it among thousands of startup lines and the scene composes perfectly;
    * **Fabric is on.** Isaac turns it on with the CUDA device, and the ``points``
      attribute then keeps its authored value while the simulation runs elsewhere.
      Upstream's own particle demo constructs with ``fabric_compatible=False``, which
      is the same fact stated as a constructor argument;
    * **readback is suppressed.** ``set_device("cuda")`` also sets
      ``/physics/suppressReadback = True``, so enabling the only device PBD runs on is
      precisely what stops the results being written back. Turning Fabric off is NOT
      enough on its own -- measured, that left the particles just as still.

    Either way every downstream number would be taken against a puddle frozen at its
    seed, and a wipe that moved nothing would be indistinguishable from a wipe that
    was never simulated.
    """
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

    Returns ``(x, start_y, end_y, press_z)``, all in world metres.

    **Derived from the spill's own seeded footprint and the measured sink opening,
    not chosen.** ``kitchen_scene`` publishes the basin's near lip as
    ``SINK_OPENING_Y[1]``; the stroke starts clear of the far edge of the puddle and
    finishes past that lip, so material carried ahead of the sponge is over the hole
    when the sponge lifts away.

    ``lateral_offset_m`` displaces the whole stroke sideways. It is what
    ``kitchen_spill_check --dry-run`` uses to sweep solid worktop instead: a control
    that must move nothing into the sink, without which a puddle that slid off on its
    own would read as a successful wipe.

    ``sponge`` is duck-typed -- only ``width`` and ``height`` are read -- and ``mount``
    is whatever ``SpillConfig.mount_at_patch`` already requires (a dataclass carrying
    ``mount_y`` and ``surface_z``). So this module keeps importing nothing from any
    robot's stack, which is the property that lets one spill serve several arms.
    """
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

    ``stroke_for`` feeds this the spill's *seeded* grid. A closed-loop planner feeds
    it the particles' **measured** positions, so the next stroke is aimed at where
    the mess actually is rather than where it was poured. One derivation, because
    two copies of it would drift apart silently -- the reason ``stroke_for`` itself
    was lifted out of ``kitchen_spill_check``.

    Only two of the four numbers come from the points: the far edge in Y, which is
    where the sponge must start behind, and the centre in X. ``end_y`` is the
    measured sink lip and ``press_z`` is sponge-and-counter geometry, neither of
    which depends on where the material lies.

    **Callers pass points that are still ON THE COUNTER** -- see
    ``leftovers_on_counter``. Passing everything lets a particle that has already
    poured into the basin set ``far_y``, which drags the stroke's start toward the
    sink and shortens the very push that is meant to clear the counter. The seeded
    path cannot hit that, so it is a bug only the measured path can have.
    """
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

    The predicate ``describe_leftovers`` and ``_SpillWatch.line`` were both applying
    inline. Lifted so a planner can act on the same set those two report, rather
    than a third copy of the same threshold.
    """
    floor = float(surface_z) - LEFT_THE_COUNTER_M
    return [p for p in positions if float(p[2]) >= floor]


def describe_leftovers(positions, *, surface_z: float = COUNTER_TOP_Z) -> str:
    """Where the material still on the counter actually is.

    Written because the first working run left 75% of the liquid behind and there was
    no way to tell *why* from the score alone. Liquid left upstream of the stroke means
    the stroke was too short; liquid left beside it means the spill spread wider than
    the sponge. Those want opposite fixes, and the score cannot distinguish them.
    """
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

    Pure, so the caller supplies the read-back and this decides what it means -- the
    same split ``parol6_scene.verify_grasp_cube`` uses, and here for the same reason.

    **This is the first thing the spill check runs and everything else is built on
    it.** The counter's collider is a large static triangle mesh whose authored
    contact and rest offsets were both ``-inf`` until
    ``kitchen_scene._fix_counter_collision_offsets`` normalized them, and PBD
    particles falling through a mesh collider is both a classic PhysX failure and a
    completely silent one. It is the same shape as the discarded-collider trap
    ``CLAUDE.md`` records: composes cleanly, reports as simulated, ends up 219 m down.

    A settled puddle should be entirely in the ``on_counter`` bucket. Anything in
    ``elsewhere`` went through the worktop.
    """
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


# --------------------------------------------------------------------------------
# The liquid
# --------------------------------------------------------------------------------


@dataclass(frozen=True)
class SpillConfig:
    """A puddle of PBD water on the worktop.

    Placed **mount-polar** -- a radius and an azimuth about the arm -- for the reason
    ``parol6_scene.GraspCubeConfig`` records: the reachable set is a half-annulus, and
    that is the parameterisation which can be checked against it while an x/y pair
    cannot.

    Every offset derives from ``particle_contact_offset``. Read the module docstring
    before changing it; the guard around it is a unit trap, not a tuning range.
    """

    # Mount-relative placement of the puddle's centre. **Three constraints meet here
    # and there is not much room left between them**, which is worth knowing before
    # anyone moves it. Measured against the shipped mount at rail centre:
    #
    # 1. The whole FOOTPRINT has to be inside the 0.31 m annulus, not just the centre.
    #    The first default (radius 0.26) put the centre comfortably in reach and the
    #    far corners at 0.326 m -- the arm could reach the middle of its own spill and
    #    not the edge of it.
    # 2. No part of it may start over the basin, so every seed needs world y above the
    #    sink's near lip at +0.0551 (``SINK_OPENING_Y``).
    # 3. The whole footprint has to sit inside the sink's own x-span, which ends at
    #    +0.2289 (``SINK_OPENING_X``). The second default straddled that edge and 19%
    #    of the puddle would have been pushed straight PAST the basin onto solid
    #    worktop -- a task that cannot be completed, presenting as a wipe that works
    #    and then stops improving. ``deliverable_fraction()`` reports this.
    #
    #    **And it is the SPONGE's band that has to fit inside the basin, not the
    #    puddle's.** Measured: with the puddle centred at x = 0.1897 the sponge swept
    #    +0.145..+0.235 while the basin ends at +0.2289, so the sponge's +X end
    #    overhung the hole by 6 mm. Liquid and crumbs migrate along the pushing face
    #    and leave at its ends -- and they left exactly there, onto the solid strip
    #    beyond the basin. The leftovers ran out to x = +0.278, well past both. That
    #    cost ~70% of the spill and reads as a feeble wipe rather than as an aiming
    #    error 6 mm wide.
    #
    # What is left is a narrow band, and 0.233 / -31.0 deg sits in the middle of it:
    # footprint x +0.145..+0.205, y +0.090..+0.150, radius 0.192..0.275, with the
    # sponge's own 90 mm band at +0.130..+0.220 -- inside the basin at both ends.
    radius: float = 0.233
    azimuth_deg: float = -31.0
    # **Where the CARRIAGE has to be to work this patch**, along world Y.
    #
    # The radius and azimuth above are about the shoulder, and the shoulder rides the
    # rail -- 1.3713 m either way. So a patch is fully specified by "slide the
    # carriage to here, then it is at this radius and azimuth", which is also exactly
    # the sequence the operator performs. 0.0 is rail centre and reproduces the single
    # patch every measured number here was taken against.
    #
    # Note only the patch at rail centre can be pushed straight into the sink: the
    # basin spans y -0.6647..+0.0551 and does not travel. A patch further down the
    # counter has to be swept along it first, which is a much longer job.
    carriage_y: float = 0.0
    # Footprint on the worktop, and how many particle layers deep. Two layers reads as
    # a spill rather than a film while keeping the count small.
    # **0.06, and the sponge is why -- twice over.** The sponge is 0.090 m along the
    # stroke's cross-axis, so one pass clears a 90 mm band and nothing wider. But a
    # puddle does not stay the size it was seeded: it collapses out of its layers and
    # SPREADS. Measured at 0.08 x 0.08 x 2 layers, the first stroke took 25.6% of the
    # liquid and the second and third took nothing at all -- the giveaway that what was
    # left had escaped sideways past the sponge's ends rather than being left behind
    # it. 0.06 leaves 15 mm a side for the spread.
    span_x: float = 0.06
    span_y: float = 0.06
    # **One layer, not two.** Two layers of 80 mm footprint was 85 g of water -- a
    # 13 mm deep puddle, where a real spill of that size is a millimetre or two. A
    # deep puddle does not get pushed, it flows around the pusher.
    layers: int = 1
    # The master offset. Metres. NOT the demo's 1.0..7.0, which is centimetres.
    # 0.004 rather than 0.006 so a single layer is a 4.8 mm film rather than a 7.2 mm
    # one: the fluid rest offset sets the particle spacing, and the spacing IS the
    # minimum thickness a fluid sheet can have.
    particle_contact_offset: float = 0.004
    # Explicit, never derived from a density -- CLAUDE.md's standing rule against
    # CableConfig.segment_mass, because a density silently re-derives the mass the
    # moment the geometry changes. `density` reports what this implies instead, and
    # this value is the one that puts it near water at the default spacing.
    particle_mass: float = 0.00011
    # PBD water, transcribed from particleUtils.AddPBDMaterialWater **at this stage's
    # metersPerUnit of 1.0**.
    #
    # That helper is itself the proof the unit trap in this module's docstring is real
    # rather than hypothetical: it reads the stage's metersPerUnit and scales surface
    # tension by mpu**3 and viscosity by its inverse. Its centimetre viscosity is 1.7,
    # its metre viscosity is 0.0000017 -- SIX orders of magnitude apart, on a number
    # nothing would flag. Named here rather than left inside the helper so the values
    # are visible and tunable, and so the next reader sees which system they are in.
    cohesion: float = 0.01
    surface_tension: float = 0.0074
    friction: float = 0.10
    viscosity: float = 0.0000017
    damping: float = 0.0
    vorticity_confinement: float = 0.0
    color: tuple[float, float, float] = (0.18, 0.42, 0.68)
    # Render the puddle as an extracted surface rather than as the solver's own
    # spheres -- which is what it looks like otherwise, a scatter of blue pebbles.
    #
    # **Off by default, and the reason is not cost: it BLINDS THE MEASUREMENT.**
    # Measured, with the isosurface on the ``points`` attribute reads back **zero
    # particles** -- PhysX stops writing them to USD entirely, because the render path
    # is now the generated ``<system>/Isosurface`` mesh. Upstream's own isosurface
    # tests are the tell: they check that mesh's *extents* and never read the points
    # once it is on.
    #
    # Nothing about the solver changes, so the wipe still works exactly as well; it
    # simply cannot be scored, since ``sink_score`` counts particles. So this is an
    # opt-in for looking at the scene and recording it, and the entrypoints stop
    # asserting on liquid when it is set rather than reporting a confident 0%.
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

    # --- derived offsets, all from the one master ------------------------------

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

        Everything polar here is about the SHOULDER, which rides the rail, so a patch
        away from rail centre is only meaningful against the mount the arm will
        actually have when it works that patch. ``parol6_teleop._live_mount`` does the
        same thing from the live joint; this is its authoring-time twin.
        """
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

        The first layer sits one fluid rest offset above the surface so the puddle
        starts in contact rather than dropping into it.
        """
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

        The basin is a finite hole: ``SINK_OPENING_X`` ends at +0.2289. Liquid seeded
        on an x-column outside that span cannot be pushed *into* the sink at all by a
        stroke along -Y -- it crosses the sink's line and lands back on solid worktop.

        Reported rather than asserted, because a stroke need not be axis-aligned and
        an operator may deliberately place a puddle elsewhere. But a check that
        plateaus below 1.0 for this reason looks exactly like a wipe that has stopped
        working, so the number is printed at build time where it can be believed.
        """
        seeds = self.particle_positions(mount, mount.surface_z)
        if not seeds:
            return 0.0
        over = sum(1 for p in seeds if SINK_OPENING_X[0] <= p[0] <= SINK_OPENING_X[1])
        return float(over) / float(len(seeds))

    def validate_placement(self, mount) -> None:
        """Reject a puddle that is unreachable, or already in the sink.

        Separate from ``__post_init__`` because it needs a mount, and the mount rides
        the rail. Called by ``build_spill`` and by the entrypoints at argument-parse
        time so a bad placement is a clean error minutes before the URDF build.

        **Checked over the whole seeded footprint, not just the centre.** That is the
        same lesson ``parol6_scene.in_work_zone`` already carries about bounding boxes
        and annuli, and it bit here immediately: the first default put the puddle's
        centre comfortably in the zone at radius 0.26 while its corners sat at 0.326,
        outside the 0.31 m reach. The arm could have reached the middle of its own
        spill and not the edge of it.

        The sink test is a **hard** failure over every seed -- a particle seeded above
        the basin falls in for free and inflates the score without anything wiping it.
        The work-zone test is reported rather than raised, because the liquid spreads
        while it settles and a seed-time snapshot is not a promise about where it ends
        up.
        """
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

    **One system, many point sets.** ``add_physx_particleset_points`` takes the system
    as an argument, so every patch of the spill shares this -- which is what keeps the
    offsets, the PBD material and the isosurface single-sourced across the whole mess
    rather than being re-derived per patch. Returns immediately if it already exists,
    so the caller can just call it per patch.
    """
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
        # All five authored explicitly. This project does not rely on unstated
        # defaults for physics that has to reach PhysX, and every one of these is a
        # metre value whose centimetre twin is an order of magnitude away.
        contact_offset=config.contact_offset,
        rest_offset=config.rest_offset,
        particle_contact_offset=config.particle_contact_offset,
        solid_rest_offset=config.solid_rest_offset,
        fluid_rest_offset=config.fluid_rest_offset,
        solver_position_iterations=16,
        # Metres per second. A spill has no business moving faster than this, and the
        # cap is what keeps a particle from tunnelling through the worktop when the
        # sponge shoves it.
        max_velocity=5.0,
        global_self_collision_enabled=True,
        non_particle_collision_enabled=True,
    )
    if particle_system is None:
        raise RuntimeError(f"PhysX would not define a particle system at {PARTICLE_SYSTEM_PATH}")

    material_path = Sdf.Path(PBD_MATERIAL_PATH)
    # **One prim carrying two materials, and that is upstream's own arrangement.**
    # ``ParticlePostProcessingDemo`` notes that "the isosurface uses the render material
    # assigned to the particle system", so the extracted surface takes its appearance
    # from whatever is bound there -- not from the ``displayColor`` on the points, which
    # is only ever seen when the isosurface is off. So this prim gets a
    # UsdPreviewSurface *and* the PBD material API, and is bound to the system twice:
    # once for physics, once for looks.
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
        # **Deliberately all-defaults, which is the opposite of this module's usual
        # rule -- and for the same reason as the rule.** Every length these three APIs
        # take (grid spacing, surface distance, smoothing radius) auto-derives from the
        # particle contact offset already authored above. Setting them by hand would
        # mean re-deriving four more metre values from a body of upstream examples
        # written in centimetres, which is exactly the trap this file opens with. The
        # unstated-defaults rule is about physics that must reach PhysX; this is
        # rendering, and the defaults are the safe path rather than the lazy one.
        particleUtils.add_physx_particle_isosurface(stage, Sdf.Path(PARTICLE_SYSTEM_PATH))
        particleUtils.add_physx_particle_smoothing(stage, Sdf.Path(PARTICLE_SYSTEM_PATH))
        # The three anisotropy numbers ARE set, because upstream sets them: its own
        # demo overrides exactly these when the isosurface is on, with `min=1.0`
        # commented "avoids gaps in surface". They are ratios, not lengths, so they
        # carry across from a centimetre stage unchanged.
        particleUtils.add_physx_particle_anisotropy(
            stage, Sdf.Path(PARTICLE_SYSTEM_PATH), scale=5.0, min=1.0, max=2.0
        )


def build_spill(
    stage: object, mount, config: SpillConfig | None = None, *, index: int = 0
) -> SpillInfo:
    """Author one patch of PBD water resting on the work surface.

    Must run before ``World()``/``world.reset()``, like everything else physical on
    this stage: a physics tensor view created after PhysX initializes them is
    invalidated.

    Call it once per patch with a distinct ``index``; the particle system, its
    material and its post-processing are authored on the first call and shared.

    The ``UsdGeom.Points`` prim is deliberately authored with **no transform ops at
    all**, so the ``points`` attribute PhysX writes back each step is already in world
    coordinates and ``sink_score`` can consume it directly. A stray xform op here
    would offset every measurement silently, so it is asserted rather than assumed.
    """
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
    # Which way the basin is, and how far. **Signed, and named**: the basin spans
    # y -0.6647..+0.0551 and does not travel, so a patch below it needs pushing in +Y
    # and one above it in -Y. Printing "-Y" for every patch was wrong for exactly the
    # ones furthest from the sink, which are the ones an operator most needs told.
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

    World, because ``build_spill`` asserts the points prim carries no transform ops.

    Returns an empty list if the attribute is missing, which the callers treat as a
    failure rather than as an empty puddle: upstream's own particle demo constructs
    with ``fabric_compatible=False``, which is a strong hint that positions reach USD
    only while Fabric is off, and a silently empty read would otherwise look exactly
    like a puddle that had been perfectly cleaned.
    """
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


# --------------------------------------------------------------------------------
# The dirt
# --------------------------------------------------------------------------------


@dataclass(frozen=True)
class DirtConfig:
    """Loose crumbs on the worktop, for the sponge to sweep in alongside the liquid.

    Rigid bodies, so unlike the liquid they need no GPU and no particle system, and
    they are what makes the check meaningful when the fluid is turned off.

    Scattered from a **seeded** generator. The spill's own behaviour is not
    reproducible run to run -- PBD is GPU work -- but there is no reason to make the
    crumbs' starting layout vary as well, and a fixed layout is what lets two runs be
    compared at all.
    """

    count: int = 12
    size: float = 0.010
    # Explicit, never a density. Same rule as everywhere else here.
    mass: float = 0.002
    # Scatter radius about the puddle centre. **Sized to the sponge, not to the mess.**
    # The sponge is 0.090 m along the stroke's cross-axis, so a single pass clears a
    # 90 mm band and nothing wider. At 0.055 the crumbs spanned 110 mm, the ends fell
    # outside the swept band, and three strokes delivered 25% -- which reads as a
    # feeble wipe rather than as a mess wider than the tool. 0.035 keeps every crumb
    # inside the band with margin.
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

        **Rejection-sampled so no two crumbs overlap**, which a plain uniform scatter
        does not give you. Measured with the naive version: crumbs spawned
        interpenetrating, PhysX shoved them apart on the first step, and they drifted
        up to 12.8 mm sideways *while settling* -- before anything had wiped. That
        reads as the discarded-collider trap in ``verify_dirt_settled`` and it is
        nothing of the sort; it is the scene being authored in an illegal state.

        Deterministic for a given seed, and it raises rather than silently placing
        fewer crumbs if the scatter cannot hold them.
        """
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

        Same split as ``SpillConfig.validate_placement`` and for the same reasons: a
        crumb spawned above the sink opening falls in unwiped and inflates the score,
        which is a hard failure; one merely out of reach is reported, because the
        crumbs get shoved about and where they start is not where they end.
        """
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

    Must run before ``World()``/``world.reset()``.

    **No contact offset is authored**, deliberately, and for the reason
    ``parol6_scene.build_grasp_cube`` records: CLAUDE.md's measured table has every
    sub-minimum offset discarding the collider and the body free-falling, while
    authoring none at all lands correctly. The engine default stands and the settled
    position is read back instead.
    """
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

    Pure, the same split as ``parol6_scene.verify_grasp_cube``, and the **Z** half is
    there for the same reason: a discarded collider produces no error, no warning, and
    a body hundreds of metres down. That half stays tight.

    **The lateral half is deliberately loose, and the first version had it wrong.** It
    asserted the crumbs were within 6 mm of where they were authored and failed at
    12.1 mm -- reported, correctly by its own logic, as the discarded-collider trap.
    It is nothing of the sort. The crumbs are seeded *under the puddle*, and a 16 g
    spill collapsing out of its seeded layer flows around them and nudges them a
    centimetre. That is the spill behaving like a spill, and asserting it away would
    mean asserting the liquid does nothing.

    What actually has to hold before wiping is that the crumbs are on the counter and
    have not fallen through it, which is the Z test and the score, not the seed.
    """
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
