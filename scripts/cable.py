"""The wire: a rigid-body capsule chain with D6 joints, for cable-routing work.

Isaac Sim 6.0.1 offers three ways to simulate a deformable linear object, and
they are not interchangeable for *manipulation*:

* **Rigid capsules joined by D6 joints** -- what this module builds, following
  ``omni.physx.demos``' own ``RigidBodyRopeDemo``. PhysX-native rigid-body path,
  cheap, deterministic, and the only one a parallel-jaw gripper can reliably
  pinch and hold, because the jaws close on a real rigid collider.
* **Particle ropes.** Smoother bending and self-collision, but the jaws slide off
  a particle chain, and there is no per-link state to read back.
* **FEM deformables.** A wire is thin, so it tetrahedralises into badly
  conditioned elements, and it is expensive on the 8 GB card this repo targets.

Three rules here are load-bearing, and each is an instance of something this
project has already learned the hard way:

1. **The cable is free rigid bodies plus joints -- never an articulation.** No
   ``PhysicsArticulationRootAPI`` goes anywhere near it. ``bench_robot.py``'s
   docstring records ``omni.physx`` selecting and pinning an articulation root
   regardless of authoring order, joint order, or which prim carries the API; a
   second articulation beside the robot's own invites exactly that fight.
2. **Explicit per-segment mass, never a density.** See ``CableConfig.segment_mass``.
3. **Verify on the composed stage, not on the authored intent.** This project
   has found authored physics that never reached PhysX more than once -- a
   visual-only material binding, and a SimReady collider declared with an
   unschematized attribute. ``build_cable`` therefore re-reads what it wrote,
   and the entrypoint checks every segment is a real rigid body at startup.

Divergence from the demo worth stating: it packs bodies into a
``UsdGeom.PointInstancer`` and joints into a ``PhysxPhysicsJointInstancer``.
That is the right call for hundreds of ropes, and the wrong one here -- an
instanced body has no prim path, so ``RigidPrim`` cannot read it, and this scene
needs per-segment poses for the fall watchdog and the grasp check. A few dozen
explicit prims cost nothing.

``pxr`` imports are function-local so the dataclasses can be imported before
``SimulationApp`` exists and unit-tested on plain Python, matching
``bench_rail.py`` and ``bench_scene.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

CABLE_ROOT = "/World/Cable"
CABLE_PHYSICS_MATERIAL_PATH = "/World/CablePhysicsMaterial"

# Measured on the B601: an object pinned at the finger midpoint forced the fully
# open jaws apart until it was under this wide. Restated from
# rebot_vr_teleop.GRIPPER_USABLE_OPENING_M, which cannot be imported here because
# that module needs a SimulationApp; tests/test_cable.py asserts they agree.
GRIPPER_USABLE_OPENING_M = 0.10

# Smallest PhysX contact offset that still produces a working collider here.
#
# **Measured, and it fails silently below this.** Capsules authored with a
# contact offset of 0.002 or 0.004 m composed cleanly, reported as rigid bodies
# with colliders, and then fell straight through the floor and the table and
# kept going -- 219 m down after 400 steps, pure free-fall. At 0.008 and above,
# and with no PhysxCollisionAPI at all, identical capsules landed correctly.
# PhysX derives a minimum from the scene's tolerance scale and drops shapes under
# it without an error. The rope demo this module follows is authored in
# centimetres, where its contact offset of 2.0 means 0.02 m; converting that to
# 0.002 was an off-by-ten that produced exactly this.
MIN_CONTACT_OFFSET_M = 0.008

# How close to the bench the gripper can put its tool frame, holding the hand
# flat. **Measured on the composed scene**, by commanding the tool to a ladder of
# heights over the work surface and reading where it stopped tracking:
#
#     commanded above bench   measured stall
#     0.070 .. 0.040             tracks, <= 3 mm
#     0.035                      +3 mm
#     0.030                      +9 mm
#     0.020                      +25 mm
#     0.010                      +37 mm
#
# IK solves at every one of those heights -- bench_reach reports 100% of the
# surface reachable down to 4 mm -- so this is not a kinematic limit. It is the
# gripper body fouling the bench. Anything the arm is expected to *pinch* must
# therefore present grabbable material at roughly this height, which is what
# sizes ConnectorConfig.height below.
GRIPPER_BENCH_CLEARANCE_M = 0.040


@dataclass(frozen=True)
class ConnectorConfig:
    """A moulded connector on the end of the cable.

    Modelled on the Mefron scanner's own PCB connectors (JST 2.54, barrel jack,
    USB-A) with their moulded strain-relief boot. It exists because it is a far
    better parallel-jaw target than a 4 mm capsule *and* because it is what a
    cable-routing task actually terminates in -- the thing that gets plugged in.

    ``width`` is the dimension the jaws close across, so it is the one that has
    to clear ``GRIPPER_USABLE_OPENING_M``.

    **Every dimension here is set by the gripper, not by the connector**, and
    both of the first two attempts failed in the composed scene:

    * *14 mm, lying flat.* The hand held flat bottoms out on the bench at
      ``GRIPPER_BENCH_CLEARANCE_M`` (0.040 m), so the whole body sat under the
      jaws. The scripted grasp solved its IK, drove to the pose, closed on air
      and lifted nothing.
    * *80 mm tall on a 30 x 20 mm footprint.* Tall enough, and it **tipped over**
      before the arm arrived -- it settled at 20 mm above the bench instead of
      40, and dragged the cable's end in with it.

    So the boot is short enough to stand up (aspect ratio ~1.5 rather than 4) and
    still tall enough that the jaws have material to close on at a height they
    can actually occupy. ``width`` is the dimension the jaws close across, so it
    is the one that has to clear ``GRIPPER_USABLE_OPENING_M`` -- 45 mm against a
    measured 100 mm usable opening leaves plenty.
    """

    length: float = 0.055
    width: float = 0.045
    height: float = 0.070
    # A moulded plug and boot, and heavier than the cable on purpose: it is what
    # keeps the thing upright while the arm comes in.
    mass: float = 0.030
    # Where the jaws should close, measured up from the bench. Just clear of the
    # gripper's own floor rather than on the boot's centreline: the arm cannot
    # reliably get below GRIPPER_BENCH_CLEARANCE_M, and everything above it is
    # equally reachable, so the lowest workable grip is the one with the most
    # boot above it to hold on to.
    grasp_height: float = GRIPPER_BENCH_CLEARANCE_M + 0.004
    color: tuple[float, float, float] = (0.15, 0.15, 0.17)

    def __post_init__(self) -> None:
        for name in ("length", "width", "height", "mass"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"connector {name} must be positive, got {getattr(self, name)}")
        if not 0.0 < self.grasp_height < self.height:
            raise ValueError(
                f"connector grasp_height {self.grasp_height} must sit inside its own "
                f"height {self.height}"
            )
        if self.grasp_height < GRIPPER_BENCH_CLEARANCE_M:
            raise ValueError(
                f"connector grasp_height {self.grasp_height} m is under the gripper's measured "
                f"bench clearance of {GRIPPER_BENCH_CLEARANCE_M} m; the jaws cannot get that low"
            )
        if self.height > 2.0 * min(self.length, self.width):
            raise ValueError(
                f"connector {self.height} m tall on a {self.length} x {self.width} m footprint "
                "will tip over before the arm reaches it"
            )
        if self.width >= GRIPPER_USABLE_OPENING_M:
            raise ValueError(
                f"connector width {self.width} m does not fit the gripper's measured usable "
                f"opening of {GRIPPER_USABLE_OPENING_M} m"
            )


@dataclass(frozen=True)
class CableConfig:
    """Geometry, mass and joint tuning of the cable, all in metres and kg.

    ``segment_length`` is the capsule's *cylinder* height, excluding its two
    hemispherical caps, matching ``UsdGeom.Capsule.height``. Consecutive segments
    are spaced one radius closer than their full length so their caps overlap:
    that is what keeps a bent cable looking continuous instead of beading, and it
    is lifted straight from the PhysX demo's own spacing.

    **``segment_mass`` is explicit, and deliberately heavier than reality.** A
    real 0.5 m cable of this diameter is 30-40 g, i.e. ~2 g per segment, which
    against a ~2 kg arm is a mass ratio PhysX solves badly -- the jaws would jitter
    on contact. 4 g per segment doubles it to ~72 g total. This is the same trade
    the kitchen thali made when its wall had to be 5x over gauge for stable
    collision and its mass was then pinned rather than derived: fix the number
    that keeps the solver honest, and never replace it with a density, which
    would silently reintroduce the problem the moment the geometry changed.
    """

    segment_count: int = 18
    segment_length: float = 0.024
    radius: float = 0.004
    segment_mass: float = 0.004
    # How far a joint may bend, per axis. 75 degrees is loose enough to coil on
    # the bench and tight enough that the chain cannot fold back through itself.
    cone_angle_limit_deg: float = 75.0
    # Force drives on the two bending axes. Damping dominates: it is what makes
    # the cable settle instead of whipping. A little stiffness gives it the
    # memory of being straight that a real cable has.
    joint_damping: float = 0.03
    joint_stiffness: float = 0.005
    # PhysX offsets in metres. The demo's values are centimetres, so its contact
    # offset of 2.0 is 0.02 m here -- do not copy the number across, and do not
    # go below MIN_CONTACT_OFFSET_M, which PhysX enforces by silently discarding
    # the collider. Contact offset is only where contact *generation* begins;
    # rest offset is where bodies actually come to rest, so a contact offset
    # several times the radius does not lift the cable off the bench.
    contact_offset: float = 0.010
    rest_offset: float = 0.0
    static_friction: float = 0.9
    dynamic_friction: float = 0.8
    restitution: float = 0.0
    color: tuple[float, float, float] = (0.85, 0.32, 0.12)
    connector: ConnectorConfig | None = field(default_factory=ConnectorConfig)
    # A routing task eventually pins one end. Off by default: the scene ships a
    # free cable the operator can pick up anywhere.
    anchor_first_segment: bool = False

    def __post_init__(self) -> None:
        if self.segment_count < 2:
            raise ValueError(f"a cable needs at least 2 segments, got {self.segment_count}")
        for name in ("segment_length", "radius", "segment_mass"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if self.segment_length <= self.radius:
            raise ValueError(
                f"segment_length {self.segment_length} must exceed the radius {self.radius}, "
                "or consecutive segments would overlap past their own centres"
            )
        if not 0.0 < self.cone_angle_limit_deg < 180.0:
            raise ValueError(f"cone_angle_limit_deg must be in (0, 180), got {self.cone_angle_limit_deg}")
        if self.joint_damping < 0.0 or self.joint_stiffness < 0.0:
            raise ValueError("joint drive gains must be non-negative")
        if self.rest_offset < 0.0 or self.contact_offset <= self.rest_offset:
            raise ValueError(
                f"contact_offset {self.contact_offset} must exceed rest_offset {self.rest_offset}"
            )
        if self.contact_offset < MIN_CONTACT_OFFSET_M:
            raise ValueError(
                f"contact_offset {self.contact_offset} is under PhysX's usable minimum of "
                f"{MIN_CONTACT_OFFSET_M} m; below it the collider is silently discarded and the "
                "cable falls through the bench"
            )
        if not 0.0 <= self.restitution <= 1.0:
            raise ValueError("restitution must be in [0, 1]")
        if self.diameter >= GRIPPER_USABLE_OPENING_M:
            raise ValueError(
                f"cable diameter {self.diameter} m does not fit the gripper's measured usable "
                f"opening of {GRIPPER_USABLE_OPENING_M} m"
            )

    @property
    def diameter(self) -> float:
        return 2.0 * self.radius

    @property
    def segment_full_length(self) -> float:
        """Capsule length including both caps."""
        return self.segment_length + 2.0 * self.radius

    @property
    def spacing(self) -> float:
        """Distance between consecutive segment centres. Caps overlap by one radius."""
        return self.segment_full_length - self.radius

    @property
    def joint_offset(self) -> float:
        """Anchor offset along each body's own axis, so the two anchors coincide."""
        return 0.5 * self.spacing

    @property
    def length(self) -> float:
        """End-to-end length of the chain, caps included."""
        return (self.segment_count - 1) * self.spacing + self.segment_full_length

    @property
    def total_mass(self) -> float:
        connector_mass = 2.0 * self.connector.mass if self.connector is not None else 0.0
        return self.segment_count * self.segment_mass + connector_mass

    def fits_gripper(self, usable_opening: float = GRIPPER_USABLE_OPENING_M) -> bool:
        """Whether both the cable and its connectors fit between the jaws."""
        widest = self.diameter
        if self.connector is not None:
            widest = max(widest, self.connector.width)
        return widest < usable_opening


def quat_from_x_axis(direction: tuple[float, float, float]) -> tuple[float, float, float, float]:
    """Shortest-arc rotation taking local +X onto ``direction``, as wxyz.

    Capsules are authored with ``axis = "X"``, so this is what orients a segment
    along the cable's run. Pure function, unit-tested without Isaac Sim.
    """
    norm = math.sqrt(sum(component * component for component in direction))
    if norm <= 0.0:
        raise ValueError("direction must be non-zero")
    dx, dy, dz = (component / norm for component in direction)
    # Rotation from (1,0,0) to (dx,dy,dz): axis = x_hat X d, angle = acos(dx).
    dot = max(-1.0, min(1.0, dx))
    if dot > 1.0 - 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    if dot < -1.0 + 1e-12:
        # Antiparallel: any perpendicular axis works; pick Z.
        return (0.0, 0.0, 0.0, 1.0)
    axis = (0.0, -dz, dy)
    axis_norm = math.sqrt(axis[1] * axis[1] + axis[2] * axis[2])
    half = 0.5 * math.acos(dot)
    s = math.sin(half) / axis_norm
    return (math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s)


def segment_centers(
    config: CableConfig,
    start: tuple[float, float, float],
    direction: tuple[float, float, float] = (0.0, 1.0, 0.0),
) -> list[tuple[float, float, float]]:
    """Centre of every segment, laid out from ``start`` along ``direction``.

    ``start`` is the centre of the first segment, not the cable's end, so a
    caller placing a cable on a surface sets its Z to ``surface_z + radius``.
    """
    norm = math.sqrt(sum(component * component for component in direction))
    if norm <= 0.0:
        raise ValueError("direction must be non-zero")
    unit = tuple(component / norm for component in direction)
    return [
        (
            start[0] + unit[0] * config.spacing * i,
            start[1] + unit[1] * config.spacing * i,
            start[2] + unit[2] * config.spacing * i,
        )
        for i in range(config.segment_count)
    ]


def connector_centers(
    config: CableConfig,
    start: tuple[float, float, float],
    direction: tuple[float, float, float] = (0.0, 1.0, 0.0),
) -> list[tuple[float, float, float]]:
    """Centres of the two end connectors, butted onto the first and last segments."""
    if config.connector is None:
        return []
    centers = segment_centers(config, start, direction)
    norm = math.sqrt(sum(component * component for component in direction))
    unit = tuple(component / norm for component in direction)
    reach = 0.5 * (config.segment_full_length + config.connector.length) - config.radius
    # The boot stands on the bench rather than lying on the cable's own axis, so
    # its centre sits higher than the segments' by whatever the two half-heights
    # differ. `start` is the first segment's centre, one radius above the surface.
    rise = 0.5 * config.connector.height - config.radius
    first, last = centers[0], centers[-1]
    return [
        tuple(first[i] - unit[i] * reach + (rise if i == 2 else 0.0) for i in range(3)),
        tuple(last[i] + unit[i] * reach + (rise if i == 2 else 0.0) for i in range(3)),
    ]


@dataclass(frozen=True)
class CableInfo:
    """What the entrypoint needs after the cable is built."""

    root_path: str
    body_paths: tuple[str, ...]
    connector_paths: tuple[str, ...]
    joint_paths: tuple[str, ...]
    start: tuple[float, float, float]
    direction: tuple[float, float, float]
    config: CableConfig = field(repr=False, default_factory=CableConfig)

    @property
    def all_body_paths(self) -> tuple[str, ...]:
        return self.body_paths + self.connector_paths

    def tracked_bodies(self) -> dict[str, str]:
        """``{label: prim_path}`` for the FALL_Z watchdog."""
        tracked = {f"cable_seg{i:02d}": path for i, path in enumerate(self.body_paths)}
        for label, path in zip(("cable_connector_a", "cable_connector_b"), self.connector_paths):
            tracked[label] = path
        return tracked


def _define_physics_material(stage: object, config: CableConfig) -> object:
    from pxr import Sdf, UsdPhysics, UsdShade

    UsdShade.Material.Define(stage, Sdf.Path(CABLE_PHYSICS_MATERIAL_PATH))
    prim = stage.GetPrimAtPath(CABLE_PHYSICS_MATERIAL_PATH)
    material = UsdPhysics.MaterialAPI.Apply(prim)
    material.CreateStaticFrictionAttr().Set(float(config.static_friction))
    material.CreateDynamicFrictionAttr().Set(float(config.dynamic_friction))
    material.CreateRestitutionAttr().Set(float(config.restitution))
    return prim


def _apply_rigid_body(
    stage: object, prim: object, mass: float, config: CableConfig, material: object
) -> None:
    from pxr import PhysxSchema, UsdPhysics, UsdShade

    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.RigidBodyAPI.Apply(prim)
    mass_api = UsdPhysics.MassAPI.Apply(prim)
    # Mass, never density -- see CableConfig.segment_mass.
    mass_api.CreateMassAttr().Set(float(mass))
    collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    collision.CreateRestOffsetAttr().Set(float(config.rest_offset))
    collision.CreateContactOffsetAttr().Set(float(config.contact_offset))
    UsdShade.MaterialBindingAPI.Apply(prim)
    UsdShade.MaterialBindingAPI(prim).Bind(
        UsdShade.Material(material), bindingStrength="weakerThanDescendants", materialPurpose="physics"
    )


def _define_joint(stage: object, path: str, body0: str, body1: str, config: CableConfig) -> object:
    """One D6 between adjacent segments: translation and twist locked, bending free."""
    from pxr import Gf, Sdf, UsdPhysics

    joint = UsdPhysics.Joint.Define(stage, Sdf.Path(path))
    joint.CreateBody0Rel().SetTargets([Sdf.Path(body0)])
    joint.CreateBody1Rel().SetTargets([Sdf.Path(body1)])
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(float(config.joint_offset), 0.0, 0.0))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(float(-config.joint_offset), 0.0, 0.0))
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    # Adjacent capsules overlap by one radius on purpose, so their collision
    # MUST be off or PhysX shoves them apart. This defaults to false, but it is
    # authored explicitly: this project does not rely on unstated defaults for
    # physics that has to reach PhysX.
    joint.CreateCollisionEnabledAttr().Set(False)

    prim = joint.GetPrim()
    # A DOF is locked by making its limit range empty (low > high).
    for dof in ("transX", "transY", "transZ", "rotX"):
        limit = UsdPhysics.LimitAPI.Apply(prim, dof)
        limit.CreateLowAttr(1.0)
        limit.CreateHighAttr(-1.0)
    for dof in ("rotY", "rotZ"):
        limit = UsdPhysics.LimitAPI.Apply(prim, dof)
        limit.CreateLowAttr(-float(config.cone_angle_limit_deg))
        limit.CreateHighAttr(float(config.cone_angle_limit_deg))
        drive = UsdPhysics.DriveAPI.Apply(prim, dof)
        drive.CreateTypeAttr("force")
        drive.CreateDampingAttr(float(config.joint_damping))
        drive.CreateStiffnessAttr(float(config.joint_stiffness))
    return joint


def build_cable(
    stage: object,
    start: tuple[float, float, float],
    direction: tuple[float, float, float] = (0.0, 1.0, 0.0),
    config: CableConfig | None = None,
    root_path: str = CABLE_ROOT,
) -> CableInfo:
    """Author the cable and return what is needed to track it.

    Must run before ``World()``/``world.reset()``, like everything else authored
    onto this stage: a physics tensor view created after PhysX initializes them
    is invalidated, and runtime USD writes never reach PhysX on this path.
    """
    from pxr import Gf, Sdf, UsdGeom

    config = config or CableConfig()
    material = _define_physics_material(stage, config)
    UsdGeom.Xform.Define(stage, Sdf.Path(root_path))

    orientation = quat_from_x_axis(direction)
    quat = Gf.Quatf(orientation[0], Gf.Vec3f(orientation[1], orientation[2], orientation[3]))

    body_paths: list[str] = []
    for index, center in enumerate(segment_centers(config, start, direction)):
        path = f"{root_path}/Segment_{index:02d}"
        capsule = UsdGeom.Capsule.Define(stage, Sdf.Path(path))
        capsule.CreateAxisAttr("X")
        capsule.CreateHeightAttr(float(config.segment_length))
        capsule.CreateRadiusAttr(float(config.radius))
        capsule.CreateExtentAttr(
            [
                Gf.Vec3f(-0.5 * config.segment_full_length, -config.radius, -config.radius),
                Gf.Vec3f(0.5 * config.segment_full_length, config.radius, config.radius),
            ]
        )
        capsule.CreateDisplayColorAttr().Set([Gf.Vec3f(*config.color)])
        xformable = UsdGeom.Xformable(capsule)
        xformable.AddTranslateOp().Set(Gf.Vec3d(*center))
        xformable.AddOrientOp().Set(quat)
        _apply_rigid_body(stage, capsule.GetPrim(), config.segment_mass, config, material)
        body_paths.append(path)

    joint_paths: list[str] = []
    for index in range(len(body_paths) - 1):
        path = f"{root_path}/Joint_{index:02d}"
        _define_joint(stage, path, body_paths[index], body_paths[index + 1], config)
        joint_paths.append(path)

    connector_paths: list[str] = []
    if config.connector is not None:
        centers = connector_centers(config, start, direction)
        ends = (0, len(body_paths) - 1)
        for label, center, segment_index, sign in zip(("A", "B"), centers, ends, (-1.0, 1.0)):
            path = f"{root_path}/Connector_{label}"
            cube = UsdGeom.Cube.Define(stage, Sdf.Path(path))
            cube.CreateSizeAttr(1.0)
            cube.CreateExtentAttr([Gf.Vec3f(-0.5, -0.5, -0.5), Gf.Vec3f(0.5, 0.5, 0.5)])
            cube.CreateDisplayColorAttr().Set([Gf.Vec3f(*config.connector.color)])
            xformable = UsdGeom.Xformable(cube)
            xformable.AddTranslateOp().Set(Gf.Vec3d(*center))
            xformable.AddOrientOp().Set(quat)
            # Local X runs along the cable, matching the capsules' own axis.
            xformable.AddScaleOp().Set(
                Gf.Vec3f(config.connector.length, config.connector.width, config.connector.height)
            )
            _apply_rigid_body(stage, cube.GetPrim(), config.connector.mass, config, material)

            joint_path = f"{root_path}/ConnectorJoint_{label}"
            reach = 0.5 * (config.segment_full_length + config.connector.length) - config.radius
            joint = _define_joint(
                stage, joint_path, body_paths[segment_index], path, config
            )
            # Butt joint rather than a mid-chain one: the anchor sits on the
            # segment's own end cap and on the connector's inboard face.
            rise = 0.5 * config.connector.height - config.radius
            joint.CreateLocalPos0Attr().Set(
                Gf.Vec3f(float(sign * (reach - 0.5 * config.connector.length)), 0.0, 0.0)
            )
            # Local Z is world up for a cable laid flat, so this drops the anchor
            # from the boot's centre back down to the cable's own axis.
            joint.CreateLocalPos1Attr().Set(
                Gf.Vec3f(float(-sign * 0.5 * config.connector.length), 0.0, float(-rise))
            )
            connector_paths.append(path)
            joint_paths.append(joint_path)

    if config.anchor_first_segment:
        from pxr import UsdPhysics

        fixed = UsdPhysics.FixedJoint.Define(stage, Sdf.Path(f"{root_path}/WorldAnchor"))
        fixed.CreateBody1Rel().SetTargets([Sdf.Path(body_paths[0])])

    info = CableInfo(
        root_path=root_path,
        body_paths=tuple(body_paths),
        connector_paths=tuple(connector_paths),
        joint_paths=tuple(joint_paths),
        start=tuple(float(v) for v in start),
        direction=tuple(float(v) for v in direction),
        config=config,
    )
    print(
        f"[cable] built {config.segment_count} segments + {len(connector_paths)} connectors at "
        f"{info.start} along {info.direction}: length={config.length:.4f} m, "
        f"diameter={config.diameter:.4f} m, mass={config.total_mass * 1000:.1f} g, "
        f"{len(joint_paths)} D6 joints",
        flush=True,
    )
    return info


def verify_cable_physics(stage: object, info: CableInfo) -> None:
    """Re-read what was authored and confirm PhysX will actually see it.

    Not paranoia. This project has twice found authored physics that silently
    never reached PhysX -- a material bound for display only, and a SimReady
    collider requested through an attribute no schema declared. A cable whose
    segments quietly composed as static geometry would look almost right and be
    completely unusable.
    """
    from pxr import UsdPhysics

    for path in info.all_body_paths:
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            raise RuntimeError(f"cable body did not compose: {path}")
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise RuntimeError(f"cable body {path} is not a rigid body")
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            raise RuntimeError(f"cable body {path} has no collider")
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            raise RuntimeError(
                f"cable body {path} carries PhysicsArticulationRootAPI; the cable must stay "
                "free rigid bodies plus joints, never an articulation"
            )
        mass_attr = UsdPhysics.MassAPI(prim).GetMassAttr()
        if not mass_attr or not mass_attr.HasAuthoredValue() or mass_attr.Get() <= 0.0:
            raise RuntimeError(f"cable body {path} has no authored positive mass")

    for path in info.joint_paths:
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            raise RuntimeError(f"cable joint did not compose: {path}")
        collision_attr = UsdPhysics.Joint(prim).GetCollisionEnabledAttr()
        if collision_attr and collision_attr.Get():
            raise RuntimeError(
                f"cable joint {path} has collision enabled between its bodies; adjacent "
                "capsules overlap by one radius and PhysX would blow them apart"
            )
    print(
        f"[cable] verified on the composed stage: {len(info.all_body_paths)} rigid bodies, "
        f"{len(info.joint_paths)} joints, no articulation root",
        flush=True,
    )
