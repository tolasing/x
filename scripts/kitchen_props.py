"""Indian kitchen props for the counter: two steel thalis and two coffee mugs.

The authored kitchen scene is a generic Western one -- an NVIDIA SimReady counter
and sink, a ceramic bowl and an onion. This module dresses it as an Indian kitchen
instead, adding two stainless-steel *thali* plates and a red and a brown coffee mug.

Two findings from surveying Isaac Sim 6.0's own SimReady library set the approach,
and both are easy to re-litigate wrongly later:

* **The mugs exist upstream; the thalis do not.** ``SimReady/Residential/Kitchen/
  Dishware/`` ships fifteen ``Coffee_Cup_*`` assets, and every one of them is a
  branded *disposable paper takeaway cup with a lid* (their own
  ``wikidata curated_path`` reads ``disposable_cup/paper_cup``); ``Coffee_Cup_F01``
  even authors its lid as a second, separate rigid body that falls off.
  ``Coffee_Mug_A01`` is the only real ceramic mug in the bucket
  (``mug/coffee_mug``, one rigid body) -- and it ships purple, so getting "one red
  and one brown" means retinting it either way.
* **No physics-ready thali exists in any simulation asset library.** RoboCasa is
  American-kitchen by construction and sources its objects from Objaverse, so going
  that route means a ~30 GB registry pull, a text search over noisy annotations, a
  GLB->USD conversion, and *then* authoring scale, mass, collider and physics
  material by hand anyway. Blender is not installed in this container.

A thali, however, is a surface of revolution: a 2D profile spun about Z. So it is
generated here instead -- deterministic, no new dependency, and the profile stays
pure Python and therefore unit-testable (``tests/test_kitchen_props.py``).

USD imports are function-local, for the same two reasons as ``overhang_rail``: the
teleop entrypoint reads these dataclasses while building its argument parser, which
happens before ``SimulationApp`` exists, and keeping the geometry free of ``pxr``
lets it be tested on a plain Python runtime.

Everything authored here must exist *before* ``World()`` / ``world.reset()``: Isaac
Sim 6 invalidates existing physics tensor views when a new one appears after PhysX
tensor initialization.

Two jobs on the mugs are deliberately *not* done here -- the visual retint, and
repairing the collider the asset ships broken (see ``MUG_COLLISION_APPROXIMATION``).
Both need the prim de-instanced first, and ``rebot_vr_teleop`` already owns a tested
``_deinstance_subtree()`` for exactly that. This module names what needs doing in
``PropsInfo.mug_tint_bindings`` / ``PropsInfo.simready_prop_paths`` and lets
``rebot_vr_teleop._finalize_kitchen_props()`` apply it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from overhang_rail import COUNTER_BACK_X, COUNTER_HALF_LENGTH_Y, COUNTER_TOP_Z

PROPS_ROOT = "/CounterWithSink/IndianProps"
STEEL_MATERIAL_PATH = f"{PROPS_ROOT}/ThaliSteelMaterial"
STEEL_PHYSICS_MATERIAL_PATH = f"{PROPS_ROOT}/ThaliSteelPhysicsMaterial"
CERAMIC_MATERIAL_ROOT = f"{PROPS_ROOT}/MugCeramicMaterials"

# Measured with UsdGeom.BBoxCache over the vendored assets, at the placements
# assets/kitchen/SOURCE.md records. COUNTER_BACK_X/COUNTER_HALF_LENGTH_Y in
# overhang_rail are the same measurement rounded; these two are what the counter's
# *other* two bounds and the sink's footprint come to, and placement needs all of
# them. The scene has no ground plane anywhere, so a prop whose footprint leaves
# the countertop does not land on the floor -- it falls forever.
COUNTER_FRONT_X = 0.3405
SINK_X_RANGE = (-0.2620, 0.2289)
SINK_Y_RANGE = (-0.6647, 0.0551)

# The one genuine ceramic coffee mug in Isaac Sim 6.0's SimReady kitchen library.
# Composed bounds 0.1208 x 0.0810 x 0.0972 m -- the 0.1208 is body plus handle, the
# body itself is 0.081 m across, which fits rebot_vr_teleop's measured
# GRIPPER_USABLE_OPENING_M of 0.10 m if the fingers close across the body.
MUG_PAYLOAD_URL = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/"
    "SimReady/Residential/Kitchen/Dishware/Coffee_Mug_A01/sm_rc_dishware_mug_coffee_a01.usd"
)
# An unsuffixed reference arc grafts the asset's RootNode children directly onto the
# referencing prim, discarding its own root name -- the same behaviour
# rebot_vr_teleop's COUNTER_BODY_PATH/SINK_BODY_PATH already rely on. So there is no
# extra "/RootNode/" segment here either.
MUG_BODY_RELPATH = "Geometry/sm_rc_dishware_mug_coffee_a01_01_obj_00"

# Coffee_Mug_A01 ships a broken collider, and PhysX says so at every scene open:
#
#   triangle mesh collision (approximation None/MeshSimplification) cannot be a part
#   of a dynamic body, falling back to convexHull approximation
#
# Its instances.usda *asks* for SDF collision -- but authors
# ``custom token physics:approximation = "sdf"``, an unschematized attribute, and
# leaves PhysicsMeshCollisionAPI/PhysxSDFMeshCollisionAPI off its apiSchemas list
# entirely. The scene's own bowl and onion author the identical intent correctly
# (both schemas applied, non-custom token), which is what makes this an upstream
# slip rather than a design choice. Unrepaired the mug collides as a solid lump: no
# interior, no handle gap.
#
# The repair needs the prim de-instanced first, so it lives in the teleop
# entrypoint's _finalize_kitchen_props() next to the tested _deinstance_subtree(),
# not here.
MUG_COLLISION_APPROXIMATION = "sdf"


@dataclass(frozen=True)
class ThaliConfig:
    """One stainless-steel thali, all in metres.

    Two numbers here are deliberately *not* what a real thali measures, and both
    matter:

    ``wall_thickness`` is 3 mm against a real thali's ~0.6 mm gauge, because a
    sub-millimetre shell gives PhysX degenerate, contact-unstable collision
    geometry. It is a simulation-conditioning number, not a physical one.

    ``mass`` is therefore explicit, and that is not a nicety: the closed shell these
    defaults generate measures **221.5 cm^3**, which at steel's 7900 kg/m^3 would
    weigh **1.75 kg** -- five times a real 0.28 m thali. Letting PhysX derive mass
    from density over the thickened volume would put a 1.75 kg plate on the counter
    and let the thickening leak straight into the dynamics. (Deriving mass from
    density is the same mistake behind the 2.08 kg bowl AGENTS.md records.)

    ``segments`` is high because no normals are authored: the mesh is emitted with
    ``subdivisionScheme = "none"`` and the renderer computes flat per-face normals,
    so faceting is hidden by segment count rather than by shading. 96 segments is
    3.75 degrees per facet. Authoring split/smooth normals would mean deciding which
    profile corners are hard edges, which is a lot of machinery for a prop.
    """

    diameter: float = 0.280
    depth: float = 0.030
    foot_diameter: float = 0.150
    wall_thickness: float = 0.003
    rim_width: float = 0.006
    # Exponent on the wall's rise. >1 keeps the floor flat and steepens toward the
    # rim, which is the thali profile; 1.0 would be a plain cone.
    wall_curve: float = 1.6
    wall_samples: int = 12
    segments: int = 96
    # "sdf" rather than "convexHull": a hull fills the dish with an invisible dome,
    # so nothing could be set down in the thali and the gripper could never reach
    # its floor. SDF over convexDecomposition because a decomposition of a 3 mm
    # shell readily produces hulls that bridge the bowl, and because the scene's
    # own bowl and onion already collide as SDF -- matching them keeps one story.
    collision_approximation: str = "sdf"
    mass: float = 0.35
    steel_color: tuple[float, float, float] = (0.85, 0.86, 0.88)
    roughness: float = 0.24
    static_friction: float = 0.35
    dynamic_friction: float = 0.30
    restitution: float = 0.10

    def __post_init__(self) -> None:
        if self.diameter <= 0.0 or self.depth <= 0.0:
            raise ValueError("Thali diameter and depth must be positive")
        if self.mass <= 0.0:
            raise ValueError("Thali mass must be positive")
        if self.foot_diameter >= self.diameter:
            raise ValueError(
                f"Thali foot diameter {self.foot_diameter} m must be smaller than the rim diameter {self.diameter} m"
            )
        if self.rim_width >= 0.5 * self.diameter:
            raise ValueError(f"Thali rim width {self.rim_width} m must be less than its radius")
        if self.wall_thickness >= self.depth:
            raise ValueError(
                f"Thali wall thickness {self.wall_thickness} m must be less than its depth {self.depth} m"
            )
        if self.wall_thickness >= 0.5 * self.foot_diameter:
            raise ValueError("Thali wall thickness leaves no inner floor")
        if self.segments < 8:
            raise ValueError("A revolved thali needs at least 8 segments")
        if self.wall_samples < 2:
            raise ValueError("The thali wall needs at least 2 profile samples")
        if self.wall_curve <= 0.0:
            raise ValueError("Thali wall curve exponent must be positive")

    @property
    def radius(self) -> float:
        return 0.5 * self.diameter


@dataclass(frozen=True)
class MugConfig:
    """One retinted ``Coffee_Mug_A01``.

    No mass override: unlike its collider, the asset's mass *is* authored properly.
    Its ``instances.usda`` applies a real ``PhysicsMassAPI`` to the collision mesh
    with ``physics:mass = 0.76``, which is heavy for a mug but plausible for
    stoneware and is a deliberate upstream value. (Do not confuse it with the
    ``custom double pxr:usd:physics_mass`` on the *wrapper* prim in ``base.usda``,
    which is a stray unschematized attribute PhysX never reads.)

    Its **collision approximation** is a different story, and is genuinely broken
    upstream -- see ``MUG_COLLISION_APPROXIMATION``.
    """

    name: str
    tint: tuple[float, float, float]
    roughness: float = 0.18


@dataclass(frozen=True)
class PropPlacement:
    """Where one prop sits on the countertop, and how wide it is.

    ``footprint_radius`` is what the counter/sink/neighbour invariants are checked
    against, so it is the prop's widest horizontal half-extent, not its nominal one.
    """

    name: str
    x: float
    y: float
    footprint_radius: float


# The existing SimReady props, so new placements can be checked against them.
# (Positions as authored in assets/kitchen_scene.usd; radii from their composed
# bounds -- bowl 0.175 m across, onion 0.099 m.)
EXISTING_PROPS: tuple[PropPlacement, ...] = (
    PropPlacement("bowl", 0.0369, 0.3013, 0.0875),
    PropPlacement("onion", 0.1408, 0.4486, 0.0500),
)


@dataclass(frozen=True)
class KitchenPropsConfig:
    """The full prop set and where it goes.

    Placements run along **Y at x ~= 0**, and that is not cosmetic.
    ``OverhangConfig.mount_z`` is 1.80 m, which leaves only 0.039 m of margin
    against the measured 0.912 m maximum hang at the 0.9271 m countertop -- the arm
    works close to full extension there and has very little radial freedom off the
    rail line. Y is the free axis instead: the rail travels +/-1.25 m, which is the
    entire point of the gantry. Every placement here sits inside that travel.

    The clear countertop is ``y > 0.055`` (where the bowl and onion already are) and
    ``y < -0.665``; between those the sink is cut into the surface.
    """

    thali: ThaliConfig = field(default_factory=ThaliConfig)
    mugs: tuple[MugConfig, MugConfig] = (
        MugConfig(name="MugRed", tint=(0.62, 0.09, 0.09)),
        MugConfig(name="MugBrown", tint=(0.31, 0.19, 0.12)),
    )
    thali_placements: tuple[PropPlacement, PropPlacement] = (
        PropPlacement("ThaliA", 0.02, 0.80, 0.140),
        PropPlacement("ThaliB", 0.02, -0.95, 0.140),
    )
    mug_placements: tuple[PropPlacement, PropPlacement] = (
        PropPlacement("MugRed", 0.02, 1.05, 0.0604),
        PropPlacement("MugBrown", 0.02, -1.20, 0.0604),
    )
    # Matches the rail's own half-travel. Kept as a field rather than imported from
    # OverhangConfig so a caller that overrode --rail-travel can pass the real value.
    rail_travel: float = 1.25

    def __post_init__(self) -> None:
        if len(self.mugs) != len(self.mug_placements):
            raise ValueError("Each mug needs exactly one placement")
        placements = list(self.thali_placements) + list(self.mug_placements)
        names = [placement.name for placement in placements]
        if len(set(names)) != len(names):
            raise ValueError(f"Prop names must be unique: {names}")
        for placement in placements:
            _validate_placement(placement)
        for index, placement in enumerate(placements):
            for other in list(placements[index + 1 :]) + list(EXISTING_PROPS):
                gap = math.hypot(placement.x - other.x, placement.y - other.y)
                clearance = placement.footprint_radius + other.footprint_radius
                if gap < clearance:
                    raise ValueError(
                        f"Prop {placement.name} overlaps {other.name}: centres {gap:.4f} m apart "
                        f"but footprints need {clearance:.4f} m"
                    )


def _validate_placement(placement: PropPlacement) -> None:
    """Reject a placement that would fall off the counter or land in the sink.

    Both of these are hard errors because both are outright bugs: with no ground
    plane in the composition, a prop off the counter falls forever, and one over the
    sink drops into the basin.
    """
    radius = placement.footprint_radius
    if radius <= 0.0:
        raise ValueError(f"Prop {placement.name} needs a positive footprint radius")
    if placement.x - radius < COUNTER_BACK_X or placement.x + radius > COUNTER_FRONT_X:
        raise ValueError(
            f"Prop {placement.name} at x={placement.x} overhangs the counter "
            f"(x in [{COUNTER_BACK_X}, {COUNTER_FRONT_X}]); there is no ground plane to catch it"
        )
    if abs(placement.y) + radius > COUNTER_HALF_LENGTH_Y:
        raise ValueError(
            f"Prop {placement.name} at y={placement.y} overhangs the counter "
            f"(|y| <= {COUNTER_HALF_LENGTH_Y}); there is no ground plane to catch it"
        )
    overlaps_sink_x = placement.x + radius > SINK_X_RANGE[0] and placement.x - radius < SINK_X_RANGE[1]
    overlaps_sink_y = placement.y + radius > SINK_Y_RANGE[0] and placement.y - radius < SINK_Y_RANGE[1]
    if overlaps_sink_x and overlaps_sink_y:
        raise ValueError(f"Prop {placement.name} at ({placement.x}, {placement.y}) sits over the sink cutout")


def unreachable_placements(config: KitchenPropsConfig) -> list[str]:
    """Names of props the arm can never be brought over, given the rail's travel.

    Deliberately *not* an error. A prop outside the carriage's travel is still
    perfectly good set dressing, and someone who passes a smaller ``--rail-travel``
    should get a warning rather than a crash -- unlike the counter and sink checks
    above, which are real bugs.
    """
    return [
        placement.name
        for placement in list(config.thali_placements) + list(config.mug_placements)
        if abs(placement.y) > config.rail_travel
    ]


@dataclass(frozen=True)
class PropsInfo:
    """What the teleop entrypoint needs after the props are authored.

    ``simready_prop_paths`` is only the mugs: they are vendored SimReady assets and
    bind their authored physics material to their *visual* purpose alone, which is
    the defect ``_configure_contact_materials()`` exists to undo. The thalis bind
    their own steel physics material to their colliders directly, so they need no
    fix-up.
    """

    body_paths: dict[str, str]
    simready_prop_paths: dict[str, str]
    mug_tint_bindings: tuple[tuple[str, str], ...]
    config: KitchenPropsConfig = field(repr=False, default_factory=KitchenPropsConfig)


def thali_profile(config: ThaliConfig) -> list[tuple[float, float]]:
    """The ``(radius, height)`` lathe profile, base plane at ``z = 0``.

    Traversed as one open polyline from the bottom centre, out across the foot, up
    the outside, across the rim lip, back down the inside and in across the inner
    floor to the centre. Revolving it closes the shell.

    The rim lip falls out of the traversal rather than being a special case: the
    last outer point and the first inner point are both at ``z = depth``, so the
    quad between them is the flat annulus on top.
    """
    radius = config.radius
    foot = 0.5 * config.foot_diameter
    thickness = config.wall_thickness
    depth = config.depth
    inner_radius = radius - config.rim_width
    inner_foot = foot - thickness

    profile: list[tuple[float, float]] = [(0.0, 0.0)]
    for sample in range(config.wall_samples):
        u = sample / (config.wall_samples - 1)
        profile.append((foot + (radius - foot) * u, depth * u**config.wall_curve))
    for sample in range(config.wall_samples - 1, -1, -1):
        u = sample / (config.wall_samples - 1)
        profile.append(
            (
                inner_foot + (inner_radius - inner_foot) * u,
                thickness + (depth - thickness) * u**config.wall_curve,
            )
        )
    profile.append((0.0, thickness))
    return profile


def revolve_profile(
    profile: list[tuple[float, float]],
    segments: int,
) -> tuple[list[tuple[float, float, float]], list[int], list[int]]:
    """Revolve a profile about Z into a watertight mesh.

    Returns ``(points, face_vertex_counts, face_vertex_indices)`` ready for
    ``UsdGeom.Mesh``. The first and last profile points must lie on the axis; they
    are welded into single pole vertices and capped with triangle fans, so every
    edge ends up shared by exactly two faces. Watertightness is not cosmetic here:
    an SDF collider is a signed *inside/outside* field, which an open shell leaves
    undefined -- and a convex decomposition of one produces junk hulls.

    Winding is chosen so face normals point out of the solid (the unit test asserts
    a positive signed volume, which is what actually pins that down).
    """
    if segments < 3:
        raise ValueError("A revolved surface needs at least 3 segments")
    if len(profile) < 3:
        raise ValueError("A revolved profile needs at least 3 points")
    if abs(profile[0][0]) > 1e-9 or abs(profile[-1][0]) > 1e-9:
        raise ValueError("The first and last profile points must sit on the axis of revolution")
    if any(abs(radius) <= 1e-9 for radius, _ in profile[1:-1]):
        raise ValueError("Only the first and last profile points may sit on the axis of revolution")

    angles = [2.0 * math.pi * index / segments for index in range(segments)]
    cosines = [math.cos(angle) for angle in angles]
    sines = [math.sin(angle) for angle in angles]

    points: list[tuple[float, float, float]] = [(0.0, 0.0, profile[0][1])]
    rings = profile[1:-1]
    for radius, height in rings:
        for index in range(segments):
            points.append((radius * cosines[index], radius * sines[index], height))
    points.append((0.0, 0.0, profile[-1][1]))

    bottom_pole = 0
    top_pole = len(points) - 1

    def ring_vertex(ring: int, index: int) -> int:
        return 1 + ring * segments + index % segments

    counts: list[int] = []
    indices: list[int] = []
    for index in range(segments):
        counts.append(3)
        indices.extend((bottom_pole, ring_vertex(0, index + 1), ring_vertex(0, index)))
    for ring in range(len(rings) - 1):
        for index in range(segments):
            counts.append(4)
            indices.extend(
                (
                    ring_vertex(ring, index),
                    ring_vertex(ring, index + 1),
                    ring_vertex(ring + 1, index + 1),
                    ring_vertex(ring + 1, index),
                )
            )
    last_ring = len(rings) - 1
    for index in range(segments):
        counts.append(3)
        indices.extend((ring_vertex(last_ring, index), ring_vertex(last_ring, index + 1), top_pole))
    return points, counts, indices


def apply_mesh_collision(prim: object, approximation: str) -> None:
    """Declare a mesh collider properly, schemas and all.

    Authoring ``physics:approximation`` without applying ``PhysicsMeshCollisionAPI``
    leaves it an unschematized attribute that PhysX never reads -- it then refuses
    the triangle mesh on a dynamic body and silently falls back to a convex hull.
    That is precisely the bug ``Coffee_Mug_A01`` ships with, so this is written once
    and used both for the thalis and for repairing the mug.

    ``sdf`` additionally needs ``PhysxSDFMeshCollisionAPI``, which is how the
    scene's bowl and onion are authored.
    """
    from pxr import PhysxSchema, UsdPhysics

    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr().Set(approximation)
    if approximation == "sdf":
        PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(prim)
    PhysxSchema.PhysxCollisionAPI.Apply(prim)


def _define_steel_material(stage: object, config: ThaliConfig) -> object:
    """A plain metallic UsdPreviewSurface, as in ``overhang_rail``."""
    from pxr import Gf, Sdf, UsdShade

    material = UsdShade.Material.Define(stage, Sdf.Path(STEEL_MATERIAL_PATH))
    shader = UsdShade.Shader.Define(stage, Sdf.Path(f"{STEEL_MATERIAL_PATH}/Shader"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*config.steel_color))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(config.roughness))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _define_ceramic_material(stage: object, mug: MugConfig) -> str:
    """A flat-coloured glazed-ceramic surface to bind over the mug's own texture.

    ``Coffee_Mug_A01``'s stock material is an ordinary ``UsdPreviewSurface`` whose
    ``diffuseColor`` is connected to a saturated purple albedo texture, so tinting
    it would give a muddy result. Overriding the whole surface with a constant
    colour is what actually produces "red" and "brown".
    """
    from pxr import Gf, Sdf, UsdShade

    path = f"{CERAMIC_MATERIAL_ROOT}/{mug.name}Material"
    material = UsdShade.Material.Define(stage, Sdf.Path(path))
    shader = UsdShade.Shader.Define(stage, Sdf.Path(f"{path}/Shader"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*mug.tint))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(mug.roughness))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return path


def _define_steel_physics_material(stage: object, config: ThaliConfig) -> object:
    from pxr import Sdf, UsdPhysics, UsdShade

    prim = UsdShade.Material.Define(stage, Sdf.Path(STEEL_PHYSICS_MATERIAL_PATH)).GetPrim()
    material = UsdPhysics.MaterialAPI.Apply(prim)
    material.CreateStaticFrictionAttr().Set(float(config.static_friction))
    material.CreateDynamicFrictionAttr().Set(float(config.dynamic_friction))
    material.CreateRestitutionAttr().Set(float(config.restitution))
    return prim


def _define_thali(
    stage: object,
    path: str,
    placement: PropPlacement,
    config: ThaliConfig,
    visual_material: object,
    physics_material: object,
) -> str:
    """Author one thali as a dynamic rigid body resting on the countertop.

    Returns the rigid body's prim path. The mesh *is* the body: the profile's base
    plane is at ``z = 0``, so translating the prim to the countertop height puts its
    foot flush on the surface.
    """
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    points, counts, indices = revolve_profile(thali_profile(config), config.segments)
    mesh = UsdGeom.Mesh.Define(stage, Sdf.Path(path))
    mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in points])
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateExtentAttr(
        [
            Gf.Vec3f(-config.radius, -config.radius, 0.0),
            Gf.Vec3f(config.radius, config.radius, config.depth),
        ]
    )
    # No normals are authored, so leave the renderer computing flat per-face ones
    # rather than letting USD's default catmullClark subdivision round off the rim.
    mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)

    xformable = UsdGeom.Xformable(mesh)
    xformable.AddTranslateOp().Set(Gf.Vec3d(placement.x, placement.y, COUNTER_TOP_Z))

    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    apply_mesh_collision(prim, config.collision_approximation)
    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr().Set(float(config.mass))

    UsdShade.MaterialBindingAPI.Apply(prim)
    binding = UsdShade.MaterialBindingAPI(prim)
    binding.Bind(UsdShade.Material(visual_material))
    # Bound to the collider directly, and for the *physics* purpose. Binding only
    # the visual material is exactly the defect that left the SimReady props'
    # authored friction unreachable by PhysX.
    binding.Bind(
        UsdShade.Material(physics_material),
        bindingStrength=UsdShade.Tokens.strongerThanDescendants,
        materialPurpose="physics",
    )
    return path


def _add_mug(stage: object, path: str, placement: PropPlacement) -> str:
    """Reference ``Coffee_Mug_A01`` onto the counter, and return its rigid body path.

    Neither the retint nor the collider repair happens here: both need the prim
    de-instanced first. See this module's docstring.
    """
    from isaacsim.core.utils.stage import add_reference_to_stage
    from pxr import Gf, UsdGeom

    add_reference_to_stage(usd_path=MUG_PAYLOAD_URL, prim_path=path)
    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid():
        raise RuntimeError(f"Coffee mug asset did not compose at {path} (needs network access to the SimReady bucket)")
    xformable = UsdGeom.Xformable(prim)
    xformable.ClearXformOpOrder()
    xformable.AddTranslateOp().Set(Gf.Vec3d(placement.x, placement.y, COUNTER_TOP_Z))

    body_path = f"{path}/{MUG_BODY_RELPATH}"
    body = stage.GetPrimAtPath(body_path)
    if not body or not body.IsValid():
        raise RuntimeError(f"Coffee mug rigid body is missing: {body_path}")
    return body_path


def build_indian_props(stage: object, config: KitchenPropsConfig | None = None) -> PropsInfo:
    """Author the thalis and mugs onto the counter.

    Must be called before ``World()`` / ``world.reset()``.
    """
    from pxr import Sdf, UsdGeom

    config = config or KitchenPropsConfig()
    UsdGeom.Xform.Define(stage, Sdf.Path(PROPS_ROOT))
    UsdGeom.Scope.Define(stage, Sdf.Path(CERAMIC_MATERIAL_ROOT))
    steel = _define_steel_material(stage, config.thali)
    steel_physics = _define_steel_physics_material(stage, config.thali)

    body_paths: dict[str, str] = {}
    for placement in config.thali_placements:
        body_paths[placement.name] = _define_thali(
            stage,
            f"{PROPS_ROOT}/{placement.name}",
            placement,
            config.thali,
            steel,
            steel_physics,
        )

    simready_prop_paths: dict[str, str] = {}
    tint_bindings: list[tuple[str, str]] = []
    for mug, placement in zip(config.mugs, config.mug_placements, strict=True):
        root = f"{PROPS_ROOT}/{mug.name}"
        body_paths[mug.name] = _add_mug(stage, root, placement)
        simready_prop_paths[mug.name] = root
        tint_bindings.append((root, _define_ceramic_material(stage, mug)))

    out_of_reach = unreachable_placements(config)
    if out_of_reach:
        print(
            f"[kitchen_props] WARNING: {', '.join(out_of_reach)} sit outside the rail's "
            f"+/-{config.rail_travel} m travel and cannot be reached; they are set dressing only",
            flush=True,
        )
    print(
        f"[kitchen_props] {len(config.thali_placements)} steel thali "
        f"(dia {config.thali.diameter} m, {config.thali.mass} kg, {config.thali.collision_approximation}) and "
        f"{len(config.mugs)} retinted Coffee_Mug_A01 "
        f"({', '.join(mug.name for mug in config.mugs)}) placed on the countertop at z={COUNTER_TOP_Z}",
        flush=True,
    )
    return PropsInfo(
        body_paths=body_paths,
        simready_prop_paths=simready_prop_paths,
        mug_tint_bindings=tuple(tint_bindings),
        config=config,
    )
