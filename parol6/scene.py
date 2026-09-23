"""The PAROL6 work cell: the arm bolted flat to a work surface, facing a kitchen counter and sink.
``in_work_zone()`` applies four tests; any three alone hand out points the arm cannot reach."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# The work surface is the kitchen counter, not the packing table; COUNTER_* are
# read straight out of the scene file.
from parol6.kitchen_scene import COUNTER_TOP_Z, SINK_BASIN_Z, is_over_the_sink
from parol6.rail import (
    COUNTER_BACK_X,
    COUNTER_FRONT_X,
    COUNTER_HALF_LENGTH_Y,
    MOUNT_YAW_DEG,
    Parol6RailConfig,
)
from parol6.robot import BASE_LINK_NAME, RAIL_JOINT_NAME, RAIL_LINK_NAME, TOOL_LINK_NAME
from parol6.gripper import (
    MEASURED_JAW_PAD_SPAN_M,
    MEASURED_TIP_GAP_M,
    TOOL_LINK_NAMES,
)

PAROL6_ROOT = "/World/Parol6"

COUNTER_DEPTH = COUNTER_FRONT_X - COUNTER_BACK_X

# Measured by sampling 400k configurations of the derived URDF. Radial figure is
# to the bare flange; the vendor's 0.400 m assumes the standard gripper fitted.
MAX_RADIAL_REACH_M = 0.3565
MAX_HEIGHT_ABOVE_BASE_M = 0.4721
# Positive. See the module docstring -- this arm never reaches its own base plane.
MIN_HEIGHT_ABOVE_BASE_M = 0.0261

# joint1's published limit, and the hard edge of the half-annulus.
JOINT1_LIMIT_RAD = 1.7
# Where grasps actually stop solving, a little inside it. Measured at r=0.20,
# z=+0.10: +-80 deg solve, +-100 deg do not.
WORK_ZONE_AZIMUTH_RAD = math.radians(80.0)

# Measured working zone at the shipped mount: a 0.06 m grid of the table solved
# at a 0.10 m grasp height.
WORK_ZONE_X = (-0.11, 0.19)
WORK_ZONE_Y = (-0.31, 0.29)
# ...and the annulus that actually bounds it.
WORK_ZONE_RADIUS_M = 0.31
# Cells nearer than this to the arm's own axis are inside the base casting. 0.10
# rather than the Arctos's 0.12: a smaller arm on a smaller base.
WORK_ZONE_KEEP_OUT_M = 0.10

# The grasp height WORK_ZONE_X/Y were measured at. The floor is real: at +0.02
# nothing solves anywhere, because the flange bottoms out at +0.0261.
WORK_ZONE_GRASP_HEIGHT_M = 0.10

# Two different mounts, and they must not be conflated: MEASURED_MOUNT_* is where
# WORK_ZONE_X/Y were swept (fixed); DEFAULT_MOUNT_* is where the arm stands now.
MEASURED_MOUNT_X = -0.10
MEASURED_MOUNT_Y = 0.0
_RAIL = Parol6RailConfig()
DEFAULT_MOUNT_X = _RAIL.rail_x
DEFAULT_MOUNT_Y = _RAIL.carriage_y
DEFAULT_MOUNT_Z = _RAIL.mount_z
# The arm faces the counter; without this the half-annulus work zone would point
# out into the room instead.
DEFAULT_MOUNT_YAW_RAD = math.radians(MOUNT_YAW_DEG)

# Chain nesting produced by the URDF importer, rooted at the articulation scope:
# /Parol6_Fixed/Geometry/base_link/L1/L2/L3/L4/L5/L6.
_LINK_CHAIN = ("L1", "L2", "L3", "L4", "L5", "L6")
TOOL_LINK = TOOL_LINK_NAME


@dataclass(frozen=True)
class Parol6MountConfig:
    """Where the arm is bolted, and the geometry that follows from it.
    ``surface_z`` (counter top) and ``mount_z`` (rail plane) are different numbers now."""

    mount_x: float = DEFAULT_MOUNT_X
    mount_y: float = DEFAULT_MOUNT_Y
    mount_z: float = DEFAULT_MOUNT_Z
    # The angle the arm is turned through about world Z; everything mount-relative
    # below is rotated out through this so the work zone still means something.
    mount_yaw: float = DEFAULT_MOUNT_YAW_RAD
    # The surface being worked, which is no longer the surface being stood on.
    surface_z: float = COUNTER_TOP_Z
    # Where the rail's centre sits along world Y; 0.0 by construction, not choice.
    # Not mount_y: that's the SHOULDER, which rides the carriage and moves.
    rail_centre_y: float = 0.0
    keep_out_radius: float = WORK_ZONE_KEEP_OUT_M

    def __post_init__(self) -> None:
        if self.surface_z <= 0.0:
            raise ValueError(f"surface_z must be above the floor, got {self.surface_z}")
        if self.mount_z <= 0.0:
            raise ValueError(f"mount_z must be above the floor, got {self.mount_z}")
        if not 0.0 <= self.keep_out_radius < WORK_ZONE_RADIUS_M:
            raise ValueError(
                f"keep_out_radius must be in [0, {WORK_ZONE_RADIUS_M}), "
                f"got {self.keep_out_radius}"
            )
        # NOT the Arctos's `reach_margin_x >= 0`, which would reject every mount on
        # this counter; what has to hold is that the arm can reach some of it.
        if not self.work_zone_reaches_the_counter:
            raise ValueError(
                f"mount ({self.mount_x}, {self.mount_y}) yawed "
                f"{math.degrees(self.mount_yaw):.0f} deg puts the working area "
                f"x {self.work_zone_x} y {self.work_zone_y} off the counter "
                f"(x [{COUNTER_BACK_X}, {COUNTER_FRONT_X}], "
                f"y +-{COUNTER_HALF_LENGTH_Y})"
            )

    @property
    def mount_position(self) -> tuple[float, float, float]:
        """Where ``base_link`` sits -- the shoulder, on the carriage.
        With a driven rail this **moves**; use ``root_position`` for the fixed frame."""
        return (float(self.mount_x), float(self.mount_y), float(self.mount_z))

    @property
    def root_position(self) -> tuple[float, float, float]:
        """Where ``rail_base`` goes: the prim's origin and the solver's root.
        Not ``base_link``, which rides the carriage: this is the fixed anchor."""
        return (float(self.mount_x), float(self.rail_centre_y), float(self.mount_z))

    @property
    def mount_quat_wxyz(self) -> tuple[float, float, float, float]:
        """The mount rotation, as a pure yaw about world Z."""
        half = 0.5 * self.mount_yaw
        return (math.cos(half), 0.0, 0.0, math.sin(half))

    @property
    def rotation_matrix(self) -> tuple[tuple[float, float, float], ...]:
        """The mount's world rotation, as rows. A pure yaw about Z.
        A world pose must be carried into this frame, position **and** orientation."""
        cos_y, sin_y = math.cos(self.mount_yaw), math.sin(self.mount_yaw)
        return (
            (cos_y, -sin_y, 0.0),
            (sin_y, cos_y, 0.0),
            (0.0, 0.0, 1.0),
        )

    def to_local(self, x: float, y: float) -> tuple[float, float]:
        """A world point, as an offset in the arm's own (unyawed) frame."""
        dx, dy = x - self.mount_x, y - self.mount_y
        cos_y, sin_y = math.cos(-self.mount_yaw), math.sin(-self.mount_yaw)
        return cos_y * dx - sin_y * dy, sin_y * dx + cos_y * dy

    def to_world(self, local_x: float, local_y: float) -> tuple[float, float]:
        """The inverse of ``to_local``."""
        cos_y, sin_y = math.cos(self.mount_yaw), math.sin(self.mount_yaw)
        return (
            self.mount_x + cos_y * local_x - sin_y * local_y,
            self.mount_y + sin_y * local_x + cos_y * local_y,
        )

    @property
    def _local_box(self) -> tuple[float, float, float, float]:
        """The measured work-zone box as offsets in the arm's own frame."""
        return (
            WORK_ZONE_X[0] - MEASURED_MOUNT_X,
            WORK_ZONE_X[1] - MEASURED_MOUNT_X,
            WORK_ZONE_Y[0] - MEASURED_MOUNT_Y,
            WORK_ZONE_Y[1] - MEASURED_MOUNT_Y,
        )

    @property
    def _world_box(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """That box carried out to world axes -- the AABB of the rotated rectangle.
        Reporting only: ``in_work_zone`` tests the box in the arm's own frame instead."""
        low_x, high_x, low_y, high_y = self._local_box
        corners = [
            self.to_world(cx, cy)
            for cx in (low_x, high_x)
            for cy in (low_y, high_y)
        ]
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]
        return (min(xs), max(xs)), (min(ys), max(ys))

    @property
    def work_zone_x(self) -> tuple[float, float]:
        return self._world_box[0]

    @property
    def work_zone_y(self) -> tuple[float, float]:
        return self._world_box[1]

    @property
    def work_zone_reaches_the_counter(self) -> bool:
        """Does the working area overlap the counter at all?"""
        (low_x, high_x), (low_y, high_y) = self._world_box
        return (
            low_x <= COUNTER_FRONT_X
            and high_x >= COUNTER_BACK_X
            and low_y <= COUNTER_HALF_LENGTH_Y
            and high_y >= -COUNTER_HALF_LENGTH_Y
        )

    @property
    def counter_depth_covered(self) -> float:
        """How much of the counter's depth the working area actually spans."""
        low_x, high_x = self.work_zone_x
        return max(0.0, min(high_x, COUNTER_FRONT_X) - max(low_x, COUNTER_BACK_X))

    @property
    def covers_full_counter_depth(self) -> bool:
        """False at every mount. Reported rather than asserted -- it is the arm."""
        return self.counter_depth_covered >= COUNTER_DEPTH - 1e-9

    def in_work_zone(self, x: float, y: float) -> bool:
        """Is this world point inside the measured working area?
        Four conditions: any three alone would hand out points the arm cannot reach."""
        local_x, local_y = self.to_local(x, y)
        radius = math.hypot(local_x, local_y)
        if not self.keep_out_radius <= radius <= WORK_ZONE_RADIUS_M:
            return False
        if abs(math.atan2(local_y, local_x)) > WORK_ZONE_AZIMUTH_RAD:
            return False
        low_x, high_x, low_y, high_y = self._local_box
        return low_x <= local_x <= high_x and low_y <= local_y <= high_y


@dataclass(frozen=True)
class Parol6CellInfo:
    """What an entrypoint needs after the cell is built."""

    robot_root: str
    articulation_path: str
    base_link_path: str
    tool_link_path: str
    # The shoulder, which rides the carriage.
    mount_position: tuple[float, float, float]
    # The fixed frame the solver's model is rooted at -- rail_base, at rail centre.
    # Every crossing between solver coordinates and world goes through this one.
    root_position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rail_link_path: str = ""
    config: Parol6MountConfig = field(repr=False, default_factory=Parol6MountConfig)


def link_path(articulation_path: str, link_name: str, *, rail: bool = True) -> str:
    """Absolute prim path of a link, walking the importer's nesting.
    ``rail=False`` gives the nesting without the rail, where ``base_link`` is the root."""
    parts = [articulation_path]
    if rail:
        parts.append(RAIL_LINK_NAME)
        if link_name == RAIL_LINK_NAME:
            return "/".join(parts)
    elif link_name == RAIL_LINK_NAME:
        raise ValueError(f"{RAIL_LINK_NAME!r} does not exist on a rail-less build")
    parts.append(BASE_LINK_NAME)
    if link_name == BASE_LINK_NAME:
        return "/".join(parts)
    if link_name in TOOL_LINK_NAMES:
        return "/".join([*parts, *_LINK_CHAIN, link_name])
    for name in _LINK_CHAIN:
        parts.append(name)
        if name == link_name:
            return "/".join(parts)
    raise ValueError(
        f"{link_name!r} is not a link of the PAROL6 chain or its tool "
        f"({(RAIL_LINK_NAME,) + (BASE_LINK_NAME,) + _LINK_CHAIN + TOOL_LINK_NAMES})"
    )


def find_articulation_root(stage: object, root: str = PAROL6_ROOT) -> str:
    """Locate the prim actually carrying ``PhysicsArticulationRootAPI``.
    Not ``base_link``: the importer applies it to an intermediate ``Geometry`` scope."""
    from pxr import UsdPhysics

    roots = [
        str(prim.GetPath())
        for prim in stage.Traverse()
        if str(prim.GetPath()).startswith(root) and prim.HasAPI(UsdPhysics.ArticulationRootAPI)
    ]
    if not roots:
        raise RuntimeError(f"No prim under {root} carries PhysicsArticulationRootAPI")
    if len(roots) > 1:
        raise RuntimeError(f"More than one articulation root under {root}: {roots}")
    return roots[0]


def find_base_link(stage: object, root: str = PAROL6_ROOT) -> str:
    """Locate the root link prim, by name rather than by path."""
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if path.startswith(root) and prim.GetName() == BASE_LINK_NAME:
            return path
    raise RuntimeError(f"No {BASE_LINK_NAME!r} prim composed under {root}")


def verify_mount_frame(stage: object, config: Parol6MountConfig | None = None) -> float:
    """Assert the mount adds a pure yaw and nothing else, on the composed stage.
    Teleop, the work-zone azimuth test and the tool-height floor all assume this. Returns the residual."""
    from pxr import UsdGeom

    config = config or Parol6MountConfig()
    prim = stage.GetPrimAtPath(PAROL6_ROOT)
    if not prim or not prim.IsValid():
        raise RuntimeError(f"PAROL6 asset did not compose at {PAROL6_ROOT}")

    ops = UsdGeom.Xformable(prim).GetOrderedXformOps()
    op_names = [op.GetOpName() for op in ops]
    if op_names != ["xformOp:translate", "xformOp:orient"]:
        raise RuntimeError(
            f"{PAROL6_ROOT} must carry exactly a translate then an orient op for the "
            f"solver frame to stay world-aligned, found {op_names}"
        )
    authored = tuple(float(v) for v in ops[0].Get())
    expected = config.root_position
    if max(abs(a - b) for a, b in zip(authored, expected)) > 1e-9:
        raise RuntimeError(f"mount translate {authored} does not match {expected}")

    base_path = find_base_link(stage)
    transform = UsdGeom.Xformable(stage.GetPrimAtPath(base_path)).ComputeLocalToWorldTransform(0.0)
    cos_y, sin_y = math.cos(config.mount_yaw), math.sin(config.mount_yaw)
    wanted = (
        (cos_y, sin_y, 0.0),
        (-sin_y, cos_y, 0.0),
        (0.0, 0.0, 1.0),
    )
    residual = max(
        abs(float(transform[row][col]) - wanted[row][col])
        for row in range(3)
        for col in range(3)
    )
    if residual > 1e-6:
        raise RuntimeError(
            f"{base_path} did not compose as a pure {math.degrees(config.mount_yaw):.1f} deg "
            f"yaw about world Z (residual {residual:.3e}); the teleop stick mapping, the "
            "work-zone azimuth test and the tool-height floor all assume that"
        )
    print(
        f"[parol6_scene] PASS: mount is a pure yaw about Z "
        f"({math.degrees(config.mount_yaw):.1f} deg, residual {residual:.9f})",
        flush=True,
    )
    return residual


def build_parol6_cell(
    stage: object,
    usd_path: str,
    config: Parol6MountConfig | None = None,
) -> Parol6CellInfo:
    """Reference the imported PAROL6 and stand it on the work surface.
    Must run before ``World()``/``world.reset()``, like everything else physical."""
    from isaacsim.core.utils.stage import add_reference_to_stage
    from pxr import Gf, Sdf, UsdGeom

    config = config or Parol6MountConfig()
    add_reference_to_stage(usd_path=usd_path, prim_path=PAROL6_ROOT)

    robot_prim = stage.GetPrimAtPath(PAROL6_ROOT)
    if not robot_prim or not robot_prim.IsValid():
        raise RuntimeError(f"PAROL6 asset did not compose at {PAROL6_ROOT}")
    xformable = UsdGeom.Xformable(robot_prim)
    xformable.ClearXformOpOrder()
    xformable.AddTranslateOp().Set(Gf.Vec3d(*config.root_position))
    # A yaw, and only a yaw: the arm has to face the counter it stands in front of.
    # verify_mount_frame() re-reads this off the composed stage.
    quat_w, quat_x, quat_y, quat_z = config.mount_quat_wxyz
    xformable.AddOrientOp().Set(Gf.Quatf(quat_w, Gf.Vec3f(quat_x, quat_y, quat_z)))

    # Searched for, not guessed: the importer puts PhysicsArticulationRootAPI on an
    # intermediate scope rather than on base_link. See find_articulation_root.
    articulation_path = find_articulation_root(stage)
    if not stage.GetPrimAtPath(Sdf.Path(articulation_path)).IsValid():
        raise RuntimeError(f"PAROL6 articulation scope did not compose at {articulation_path}")

    info = Parol6CellInfo(
        robot_root=PAROL6_ROOT,
        articulation_path=articulation_path,
        base_link_path=link_path(articulation_path, BASE_LINK_NAME),
        tool_link_path=link_path(articulation_path, TOOL_LINK),
        mount_position=config.mount_position,
        root_position=config.root_position,
        rail_link_path=link_path(articulation_path, RAIL_LINK_NAME),
        config=config,
    )
    zone_x, zone_y = info.config.work_zone_x, info.config.work_zone_y
    print(
        f"[parol6_scene] PAROL6 mounted at {info.mount_position} yawed "
        f"{math.degrees(config.mount_yaw):.0f} deg to face a work surface at "
        f"z={config.surface_z:.5f}; measured working zone "
        f"x [{zone_x[0]:+.2f}, {zone_x[1]:+.2f}] y [{zone_y[0]:+.2f}, {zone_y[1]:+.2f}] "
        f"at a {WORK_ZONE_GRASP_HEIGHT_M:.2f} m grasp height, "
        f"azimuth +-{math.degrees(WORK_ZONE_AZIMUTH_RAD):.0f} deg",
        flush=True,
    )
    if not config.covers_full_counter_depth:
        print(
            f"[parol6_scene] NOTE: this cell covers {config.counter_depth_covered:.2f} m of the "
            f"counter's {COUNTER_DEPTH:.3f} m depth, a band along its front edge. The arm "
            f"reaches {MAX_RADIAL_REACH_M:.4f} m and the standoff spends part of it; no mount "
            "or height fixes that.",
            flush=True,
        )
    return info


# A graspable payload cube

GRASP_CUBE_PATH = "/World/GraspCube"
GRASP_CUBE_PHYSICS_MATERIAL_PATH = "/World/PhysicsMaterials/GraspCube"

# Clearance left on each side of the cube inside the open jaws, so the arm need
# not place them to a fraction of a millimetre to close around it.
GRASP_CUBE_JAW_MARGIN_M = 0.003
# What fits between the pads, once that margin is taken off both sides.
MAX_GRASP_CUBE_SIZE_M = MEASURED_TIP_GAP_M - 2.0 * GRASP_CUBE_JAW_MARGIN_M
# NOT measured, unlike the number above: the jaw tips sit 0.2 mm past the
# fingertip plane, so gripping something flatter puts them in the table.
MIN_GRASP_CUBE_SIZE_M = 0.010

# Mid-annulus and 0.04 m outboard of the teleop home radius, so the operator has a
# short drive out and down to it rather than starting on top of it.
DEFAULT_GRASP_CUBE_RADIUS_M = 0.22
# Not 0: straight ahead at this radius is over the sink basin, where the cube
# drops 0.164 m instead of resting on the counter.
DEFAULT_GRASP_CUBE_AZIMUTH_DEG = -45.0

# Densities to compare a cube against when reporting one -- see GraspCubeConfig.
_LEAD_DENSITY = 11340.0
_OSMIUM_DENSITY = 22590.0


@dataclass(frozen=True)
class GraspCubeConfig:
    """A free rigid cube on the work surface for the jaws to pick up.
    Every dimension is set by the gripper's opening, not the cube."""

    # 0.030, not the 0.0414 these jaws will nominally close on: a 40 mm cube did
    # not go in, since what bounds a block is its DEPTH and YAW, not the tip gap.
    size: float = 0.030
    # Explicit, never a density: the mass IS the quantity under test here, and a
    # density would silently re-derive it the moment the geometry changes.
    mass: float = 1.0
    # Mount-relative polar placement, since the reachable set is a half-annulus;
    # the world point follows from a mount via world_position().
    radius: float = DEFAULT_GRASP_CUBE_RADIUS_M
    azimuth_deg: float = DEFAULT_GRASP_CUBE_AZIMUTH_DEG
    # Authored explicitly: leaving it unauthored falls back to the engine default
    # on the cube's side of every contact, including the one holding 1 kg.
    static_friction: float = 0.9
    dynamic_friction: float = 0.8
    restitution: float = 0.0
    color: tuple[float, float, float] = (0.85, 0.42, 0.10)

    def __post_init__(self) -> None:
        if self.mass <= 0.0:
            raise ValueError(f"grasp cube mass must be positive, got {self.mass}")
        if self.size > MAX_GRASP_CUBE_SIZE_M:
            raise ValueError(
                f"grasp cube {self.size:.4f} m across does not fit the SSG-48's measured "
                f"{MEASURED_TIP_GAP_M:.4f} m fingertip gap with {GRASP_CUBE_JAW_MARGIN_M:.3f} m "
                f"of clearance a side; the largest cube these jaws can close around is "
                f"{MAX_GRASP_CUBE_SIZE_M:.4f} m"
            )
        if self.size < MIN_GRASP_CUBE_SIZE_M:
            raise ValueError(
                f"grasp cube {self.size:.4f} m across is under the {MIN_GRASP_CUBE_SIZE_M:.3f} m "
                "practicality floor: the jaw tips sit 0.2 mm past the fingertip plane, so "
                "gripping something this flat across its middle puts them in the table"
            )
        if not self.keep_out_radius_ok:
            raise ValueError(
                f"grasp cube at radius {self.radius:.3f} m is outside the working annulus "
                f"{WORK_ZONE_KEEP_OUT_M:.2f}..{WORK_ZONE_RADIUS_M:.2f} m. Nearer than that is "
                "inside the base casting; further is past where grasps solve"
            )
        if abs(math.radians(self.azimuth_deg)) > WORK_ZONE_AZIMUTH_RAD:
            raise ValueError(
                f"grasp cube at azimuth {self.azimuth_deg:+.1f} deg is outside the "
                f"+-{math.degrees(WORK_ZONE_AZIMUTH_RAD):.0f} deg arc this arm solves grasps "
                "in. joint1 stops at +-97.4 deg, so the arm cannot turn to face it at all"
            )
        if not 0.0 <= self.restitution <= 1.0:
            raise ValueError("Restitution must be in [0, 1]")
        if self.static_friction < 0.0 or self.dynamic_friction < 0.0:
            raise ValueError("Friction coefficients must be non-negative")

    @property
    def keep_out_radius_ok(self) -> bool:
        return WORK_ZONE_KEEP_OUT_M <= self.radius <= WORK_ZONE_RADIUS_M

    @property
    def density(self) -> float:
        """kg/m3. Reported, never used to derive the mass."""
        return float(self.mass) / (float(self.size) ** 3)

    @property
    def denser_than_lead(self) -> bool:
        return self.density > _LEAD_DENSITY

    @property
    def denser_than_any_element(self) -> bool:
        return self.density > _OSMIUM_DENSITY

    @property
    def grasp_height(self) -> float:
        """Where the fingertip plane should sit, above the work surface.
        The cube's own mid-height: nothing stops the SSG-48 reaching the centreline."""
        return 0.5 * float(self.size)

    @property
    def resting_center_z_offset(self) -> float:
        """Height of the cube's centre above the surface once it has settled."""
        return 0.5 * float(self.size)

    def world_position(self, mount: Parol6MountConfig) -> tuple[float, float, float]:
        """Centre of the cube in world coordinates, resting on ``mount``'s surface."""
        angle = math.radians(self.azimuth_deg)
        # Through to_world(): radius and azimuth are in the ARM's frame, and the arm
        # is yawed to face the counter it stands in front of.
        world_x, world_y = mount.to_world(
            self.radius * math.cos(angle), self.radius * math.sin(angle)
        )
        return (
            float(world_x),
            float(world_y),
            float(mount.surface_z + self.resting_center_z_offset),
        )


@dataclass(frozen=True)
class GraspCubeInfo:
    """What an entrypoint needs after the cube is built."""

    prim_path: str
    position: tuple[float, float, float]
    config: GraspCubeConfig = field(repr=False, default_factory=GraspCubeConfig)


def build_grasp_cube(
    stage: object,
    mount: Parol6MountConfig | None = None,
    config: GraspCubeConfig | None = None,
) -> GraspCubeInfo:
    """Author a free rigid cube resting on the work surface, for the jaws to lift.
    No contact offset is authored: one under PhysX's minimum discards the collider silently."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    mount = mount or Parol6MountConfig()
    config = config or GraspCubeConfig()
    position = config.world_position(mount)

    if not mount.in_work_zone(position[0], position[1]):
        raise ValueError(
            f"grasp cube at ({position[0]:+.3f}, {position[1]:+.3f}) is outside the measured "
            f"work zone. Its radius and azimuth are inside the annulus, so what rejects it is "
            f"the box clip to the table: x {mount.work_zone_x}, y {mount.work_zone_y}"
        )

    UsdShade.Material.Define(stage, Sdf.Path(GRASP_CUBE_PHYSICS_MATERIAL_PATH))
    material_prim = stage.GetPrimAtPath(GRASP_CUBE_PHYSICS_MATERIAL_PATH)
    material = UsdPhysics.MaterialAPI.Apply(material_prim)
    material.CreateStaticFrictionAttr().Set(float(config.static_friction))
    material.CreateDynamicFrictionAttr().Set(float(config.dynamic_friction))
    material.CreateRestitutionAttr().Set(float(config.restitution))

    cube = UsdGeom.Cube.Define(stage, Sdf.Path(GRASP_CUBE_PATH))
    cube.CreateSizeAttr(float(config.size))
    half = 0.5 * float(config.size)
    cube.CreateExtentAttr([Gf.Vec3f(-half, -half, -half), Gf.Vec3f(half, half, half)])
    cube.CreateDisplayColorAttr([Gf.Vec3f(*config.color)])
    xformable = UsdGeom.Xformable(cube)
    xformable.ClearXformOpOrder()
    xformable.AddTranslateOp().Set(Gf.Vec3d(*position))

    prim = cube.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.RigidBodyAPI.Apply(prim)
    mass_api = UsdPhysics.MassAPI.Apply(prim)
    mass_api.CreateMassAttr().Set(float(config.mass))
    UsdShade.MaterialBindingAPI.Apply(prim)
    UsdShade.MaterialBindingAPI(prim).Bind(
        UsdShade.Material(material_prim),
        bindingStrength="weakerThanDescendants",
        materialPurpose="physics",
    )

    info = GraspCubeInfo(prim_path=GRASP_CUBE_PATH, position=position, config=config)
    print(
        f"[parol6_scene] grasp cube at {position}: {config.size * 1000:.0f} mm across, "
        f"{config.mass:.3f} kg, radius {config.radius:.3f} m azimuth "
        f"{config.azimuth_deg:+.1f} deg, fingertip plane wants "
        f"{config.grasp_height * 1000:.0f} mm above the surface "
        f"(jaws open to {MEASURED_TIP_GAP_M * 1000:.1f} mm, pads span "
        f"{MEASURED_JAW_PAD_SPAN_M * 1000:.1f} mm)",
        flush=True,
    )
    if config.denser_than_lead:
        reference = "any element" if config.denser_than_any_element else "lead"
        print(
            f"[parol6_scene] NOTE: that is {config.density:.0f} kg/m3, denser than {reference}. "
            "Expected, not a mistake: a mass this gripper can close on is a payload PROXY. "
            "parol6_payload.py is what actually answers the payload question",
            flush=True,
        )
    return info


def verify_grasp_cube(
    info: GraspCubeInfo,
    measured_mass: float,
    measured_position,
    *,
    tolerance_m: float = 0.005,
) -> str:
    """Assert the authored cube reached PhysX, and is resting where it was put.
    Pure, so ``tests/test_parol6_scene.py`` can drive it with read-backs off ``RigidPrim``."""
    config = info.config
    if abs(float(measured_mass) - config.mass) > 1e-4:
        raise RuntimeError(
            f"PhysX reports the grasp cube at {float(measured_mass):.5f} kg, but "
            f"{config.mass:.5f} kg was authored; the mass never reached the engine and "
            "every number taken against this payload would be meaningless"
        )
    position = tuple(float(v) for v in measured_position)
    drift_xy = math.hypot(position[0] - info.position[0], position[1] - info.position[1])
    drift_z = position[2] - info.position[2]
    if abs(drift_z) > tolerance_m or drift_xy > tolerance_m:
        raise RuntimeError(
            f"grasp cube settled at {position}, {drift_xy * 1000:.1f} mm across and "
            f"{drift_z * 1000:+.1f} mm in Z from the authored {info.position}. A large "
            "negative Z is the discarded-collider trap: the body is in free fall and "
            "nothing will have reported it"
        )
    return (
        f"PASS: grasp cube reached PhysX at {float(measured_mass):.4f} kg and is resting "
        f"{drift_xy * 1000:.1f} mm / {drift_z * 1000:+.1f} mm from where it was authored"
    )
