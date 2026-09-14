"""The floor rail the PAROL6 stands on, in front of the kitchen counter.

The arm used to be bolted to the countertop itself. That works, but it spends the
counter's own depth standing on it: the arm reaches 0.3565 m to a bare flange, so
an arm *on* the counter has its own base inside the area it is meant to work.
Standing it on a rail **in front** of the counter -- where a person stands -- gets
the base off the work surface entirely and lets the whole reachable half-annulus
fall on it.

This module authors only the **static** hardware -- the beam, its two floor posts
and their feet, and the carriage plate -- and reports where the arm mounts.
``parol6_scene.build_parol6_cell()`` does the mounting. The sliding DOF is
deliberately **not** here: on the B601 the rail is a real articulation DOF baked
into a derived URDF by ``bench_robot.py`` (see that module for why bolting a joint
onto composed USD cannot work), and doing the same here is the next stage. For now
``carriage_y`` is a fixed position that the arm is placed at.

## Which side is the front, and it was measured

The counter runs along world Y, 3.0226 m long, with its top at z = 0.9271.
Profiling its meshes by height (``UsdGeom`` points, per 0.05 m band) settles which
face is which: the x = -0.3392 side is flat at every height -- that is the back,
against the wall -- while the +X side steps in and out with doors, drawer fronts
and handles, and recesses to +0.2304 below z = 0.05, which is a toe kick. So
**+X is the front**, the cabinet body reaches +0.3085 and the handles +0.3405.

``rail_x`` = 0.40 puts the beam's front face at 0.37, clearing the handles by
29.5 mm. Nothing on the counter is above its own top surface, so the arm and its
carriage -- which sit at z >= 0.968 -- are clear of it in every configuration; the
only parts of this cell that have to dodge the cabinet are the beam, the posts and
the feet, all of which are below it.

## The mount height is measured, and it is a band with a cliff at both ends

The arm faces the counter, so it is yawed 180 degrees: its reachable half-annulus
faces its own +X and ``joint1`` cannot turn it past +-97.4 degrees. Solving
top-down grasps with ``PinocchioArmIK`` on a 0.06 m grid of the countertop, TCP
60 mm above the surface, at ``rail_x`` = 0.40:

| mount z | vs counter top | cells solved | counter depth reached | median ``min_sv`` |
|---------|----------------|--------------|-----------------------|-------------------|
| 0.72    | -0.207         | **0/168**    | --                    | --                |
| 0.76    | -0.167         | 11/168       | +0.20 .. +0.34        | 0.0622            |
| 0.86    | -0.067         | 36/168       | +0.08 .. +0.34        | 0.0795            |
| 0.92    | -0.007         | 46/168       | +0.08 .. +0.34        | 0.0893            |
| **0.98**| **+0.053**     | **46/168**   | **+0.08 .. +0.34**    | **0.0986**        |
| 1.04    | +0.113         | 38/168       | +0.08 .. +0.34        | 0.1034            |
| 1.10    | +0.173         | 26/168       | +0.14 .. +0.34        | 0.0899            |
| 1.14    | +0.213         | 6/168        | +0.20 .. +0.34        | 0.1095            |
| 1.16    | +0.233         | **0/168**    | --                    | --                |

A cliff at each end rather than a falloff, the same shape ``BenchRailConfig``
records for the B601 -- and the same reason to gate on it: between the last
working height and the raw reach envelope everything composes, nothing errors and
no cell ever solves. ``__post_init__`` rejects anything outside the measured band.

0.98 is shipped: mid-band, the joint peak of coverage and conditioning, and 53 mm
above the counter so the whole arm works above the surface rather than across its
edge. Every solved cell is far above ``SINGULARITY_FLOOR`` (worst 0.0557).

## What this cannot do, and it is the arm rather than the mount

**It reaches about 0.28 m into a 0.68 m counter** -- world x +0.06 to +0.34 at the
shipped mount, against a counter spanning -0.339 to +0.341. Sliding the rail
closer does not fix it (the beam is already 29.5 mm off the handles) and neither
does height; the arm reaches 0.3565 m and a chunk of that is spent on the standoff.
So this cell works a **band along the counter's front edge**, the rail giving it
the length. The far half of the counter, the sink at x = -0.017 and the bowl at
x = +0.037 are outside it. ``CLAUDE.md`` already reaches the same conclusion from
the other direction ("a kitchen counter is 600-650 mm deep and this covers ~300 mm
in front of itself"); this is that number measured in the composed geometry.

USD imports are function-local so ``Parol6RailConfig`` can be read and unit-tested
before a ``SimulationApp`` exists, the rule every scene module here follows.
Everything authored must land before ``World()``/``world.reset()``.
"""

from __future__ import annotations

from dataclasses import dataclass

from parol6.kitchen_scene import COUNTER_TOP_Z

# Counter footprint, measured with UsdGeom.BBoxCache on the composed scene file.
# The front face is the handle line, not the cabinet body -- the handles are what
# the beam has to clear.
COUNTER_FRONT_X = 0.3405
COUNTER_BACK_X = -0.3392
COUNTER_HALF_LENGTH_Y = 1.5113

# The measured working band for the mounting plane, as an offset from the counter
# top. See the module docstring's table: 0.76 works and 0.72 does not, 1.14 works
# and 1.16 does not. Gated on the *grasp-pose* band, never on the reach envelope.
MIN_WORKING_MOUNT_OFFSET_M = -0.167
MAX_WORKING_MOUNT_OFFSET_M = +0.213

# The arm turns to face the counter. Its half-annulus faces its own +X and the
# counter is at world -X of the rail, so this is 180 degrees exactly.
MOUNT_YAW_DEG = 180.0

PAROL6_RAIL_ROOT = "/World/Parol6Rail"
ALUMINIUM_MATERIAL_PATH = "/World/Parol6RailAluminium"

# 0.375, not the 0.40 first shipped: 25 mm nearer the counter, which buys 25 mm of
# working depth on it. That is as close as the beam goes -- its front face then sits
# 4.5 mm off the drawer handles at 0.3405, and __post_init__ rejects anything closer.
DEFAULT_RAIL_X = 0.375
# Level with the counter top rather than 53 mm above it. Mid-band on the measured
# ladder either way (0.92 and 0.98 solve the same cells), and it puts the arm's base
# plane exactly on the work surface, which is where a person's hands work from.
DEFAULT_MOUNT_Z = COUNTER_TOP_Z

# The beam is exactly as long as the counter it serves, so the two end flush and
# the rail cannot drift from the counter if either measurement is re-taken.
# ``beam_length`` is ``2 * travel + 4 * post_section``, so the travel is what is
# left inside the posts: +-1.3713 m, reaching to within 0.14 m of each end.
#
# **This number is load-bearing twice.** It is the visual beam here, and it is the
# ``rail_joint`` limit ``parol6_robot`` bakes into the derived URDF -- which is
# what ``PinocchioArmIK`` actually solves against. Raising it here alone changes
# nothing at all and the failure is silent: the solver simply never uses the
# travel it was told about. ``bench_rail.DEFAULT_RAIL_TRAVEL`` carries the same
# warning for the B601, where it was found by a sweep that stayed at 93.1% while
# reporting a rail excursion pinned at exactly the old limit.
DEFAULT_POST_SECTION = 0.07
DEFAULT_TRAVEL = COUNTER_HALF_LENGTH_Y - 2.0 * DEFAULT_POST_SECTION


@dataclass(frozen=True)
class Parol6RailConfig:
    """Rail geometry, all in metres. ``mount_z`` is the robot's mounting plane."""

    rail_x: float = DEFAULT_RAIL_X
    mount_z: float = DEFAULT_MOUNT_Z
    # Where the carriage sits along the rail. A fixed position, not a DOF: see the
    # module docstring. y = 0 puts the arm level with the sink and the bowl.
    carriage_y: float = 0.0
    travel: float = DEFAULT_TRAVEL
    counter_top_z: float = COUNTER_TOP_Z
    counter_front_x: float = COUNTER_FRONT_X
    beam_section: float = 0.06
    post_section: float = DEFAULT_POST_SECTION
    # Still used -- beam_z is derived from it -- even though this module no longer
    # draws a plate. See build_parol6_rail.
    plate_thickness: float = 0.012
    foot_size: tuple[float, float, float] = (0.26, 0.14, 0.02)
    aluminium_color: tuple[float, float, float] = (0.72, 0.73, 0.75)

    def __post_init__(self) -> None:
        if self.travel <= 0.0:
            raise ValueError(f"rail travel must be positive, got {self.travel}")
        if abs(self.carriage_y) > self.travel:
            raise ValueError(
                f"carriage_y {self.carriage_y} is past the rail's +-{self.travel} m travel"
            )
        # The cliff gate. Between the last working height and the arm's raw reach
        # envelope everything composes and nothing solves, which is exactly the
        # failure mode BenchRailConfig.MAX_WORKING_DROP_M exists to reject.
        offset = self.mount_z - self.counter_top_z
        if not MIN_WORKING_MOUNT_OFFSET_M <= offset <= MAX_WORKING_MOUNT_OFFSET_M:
            raise ValueError(
                f"mount_z {self.mount_z} m puts the mounting plane {offset:+.3f} m from the "
                f"counter top ({self.counter_top_z:.4f} m), outside the measured working band "
                f"[{MIN_WORKING_MOUNT_OFFSET_M:+.3f}, {MAX_WORKING_MOUNT_OFFSET_M:+.3f}]. "
                "Outside it the scene composes cleanly and no grasp on the counter ever solves"
            )
        if self.beam_front_x <= self.counter_front_x:
            raise ValueError(
                f"rail_x {self.rail_x} m puts the beam's front face at {self.beam_front_x:.4f} m, "
                f"into the counter's front face at {self.counter_front_x:.4f} m"
            )
        if self.beam_bottom_z <= 0.0:
            raise ValueError(f"beam bottom {self.beam_bottom_z} m is at or below the floor")

    @property
    def beam_z(self) -> float:
        """Beam centreline. The carriage plate rides on top, its upper face at mount_z."""
        return self.mount_z - self.plate_thickness - 0.5 * self.beam_section

    @property
    def beam_bottom_z(self) -> float:
        return self.beam_z - 0.5 * self.beam_section

    @property
    def beam_front_x(self) -> float:
        """The face nearest the counter -- the number that has to clear the handles."""
        return self.rail_x - 0.5 * self.beam_section

    @property
    def counter_clearance(self) -> float:
        return self.beam_front_x - self.counter_front_x

    @property
    def beam_length(self) -> float:
        return 2.0 * self.travel + 4.0 * self.post_section

    @property
    def post_y(self) -> float:
        """Posts stand just outside the travel, so the carriage never meets one."""
        return self.travel + 1.5 * self.post_section

    @property
    def mount_position(self) -> tuple[float, float, float]:
        """Where base_link's origin goes: on the plate, at the carriage."""
        return (float(self.rail_x), float(self.carriage_y), float(self.mount_z))


def _define_aluminium(stage: object, config: Parol6RailConfig) -> object:
    from pxr import Gf, Sdf, UsdShade

    material = UsdShade.Material.Define(stage, Sdf.Path(ALUMINIUM_MATERIAL_PATH))
    shader = UsdShade.Shader.Define(stage, Sdf.Path(f"{ALUMINIUM_MATERIAL_PATH}/Shader"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*config.aluminium_color)
    )
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.35)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _define_box(
    stage: object,
    path: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    material: object,
) -> None:
    """One frame member. CollisionAPI but never RigidBodyAPI, so PhysX treats it as
    static world geometry: the rail then needs no anchoring joint and does not care
    that this scene has no ground plane of its own."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    cube = UsdGeom.Cube.Define(stage, Sdf.Path(path))
    cube.CreateSizeAttr(1.0)
    cube.CreateExtentAttr([Gf.Vec3f(-0.5, -0.5, -0.5), Gf.Vec3f(0.5, 0.5, 0.5)])
    xformable = UsdGeom.Xformable(cube)
    xformable.AddTranslateOp().Set(Gf.Vec3d(*center))
    xformable.AddScaleOp().Set(Gf.Vec3f(*size))
    prim = cube.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdShade.MaterialBindingAPI.Apply(prim)
    UsdShade.MaterialBindingAPI(prim).Bind(UsdShade.Material(material))


def build_parol6_rail(
    stage: object, config: Parol6RailConfig | None = None
) -> Parol6RailConfig:
    """Author the rail hardware and return the config the arm mounts against."""
    from pxr import Sdf, UsdGeom

    config = config or Parol6RailConfig()
    UsdGeom.Xform.Define(stage, Sdf.Path(PAROL6_RAIL_ROOT))
    material = _define_aluminium(stage, config)

    _define_box(
        stage,
        f"{PAROL6_RAIL_ROOT}/Beam",
        (config.rail_x, 0.0, config.beam_z),
        (config.beam_section, config.beam_length, config.beam_section),
        material,
    )
    for label, sign in (("A", -1.0), ("B", 1.0)):
        _define_box(
            stage,
            f"{PAROL6_RAIL_ROOT}/Post{label}",
            (config.rail_x, sign * config.post_y, 0.5 * config.beam_bottom_z),
            (config.post_section, config.post_section, config.beam_bottom_z),
            material,
        )
        foot_x, foot_y, foot_z = config.foot_size
        _define_box(
            stage,
            f"{PAROL6_RAIL_ROOT}/Foot{label}",
            # Offset away from the counter, so the footprint braces the arm's own
            # reach direction rather than sticking under the cabinet.
            (config.rail_x + 0.5 * (foot_x - config.post_section), sign * config.post_y, 0.5 * foot_z),
            (foot_x, foot_y, foot_z),
            material,
        )
    # **No carriage plate here.** ``parol6_robot._add_carriage_visual`` draws it on
    # ``base_link`` instead, so it rides the carriage it represents rather than
    # sitting at rail centre while the arm slides 1.37 m away from it. This module's
    # own docstring and CLAUDE.md both already said the base_link one "replaces" the
    # static one -- but the static one was still being drawn, so the scene carried
    # two, and this one had a COLLIDER 21.5 mm inside the counter's front face.
    # ``plate_thickness`` stays: ``beam_z`` is derived from it.
    print(
        f"[parol6_rail] rail at x={config.rail_x:.3f} (beam front {config.beam_front_x:.4f}, "
        f"{config.counter_clearance * 1000:.1f} mm off the counter's {config.counter_front_x:.4f} "
        f"front face), mounting plane z={config.mount_z:.4f} "
        f"({config.mount_z - config.counter_top_z:+.3f} m vs the counter top), "
        f"carriage at y={config.carriage_y:+.3f} of +-{config.travel:.2f} m",
        flush=True,
    )
    return config
