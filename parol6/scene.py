"""The PAROL6 work cell: the arm bolted flat to a work surface. No rail, no cable.

Stage-D of the PAROL6 evaluation, and the same cell shape as the Arctos's: the arm
bolts to the surface it works on and reaches **above** it. The B601 needs a linear
rail because ``joint2``/``joint3`` cap at an upper bound of 0 and it cannot descend
to its own base plane, so it has to stand on a carriage above the table and reach
down past it. Neither of the other two arms has that problem.

**But this arm has the reach-below problem in its most extreme form yet, and it
changes the cell rather than merely constraining it.** Measured over 400k sampled
configurations of the derived URDF:

| arm    | reach below its own mounting plane |
|--------|------------------------------------|
| B601   | -0.363 m                           |
| Arctos | -0.140 m                           |
| PAROL6 | **+0.026 m** -- it never gets there |

The PAROL6's flange cannot reach *down to* its own base plane, let alone below it.
For a flat-bolted arm that is harmless in the way that matters -- nothing it works
on is below the surface it stands on -- but it means the work surface is a hard
floor with roughly 60 mm of dead band above it, and a workpiece has to present
grabbable material above that. It also rules this arm out of the B601's rail
carriage geometry outright, where the mount sits 57 mm above the work surface.

## The working area is a half-annulus, and a bounding box is badly wrong here

``arctos_scene.in_work_zone()`` already warns that a bounding box is not the
reachable set, because the reachable set is an annulus and the box's corners sit
outside it. On this arm that is true *and* there is a second cut, much larger, that
the Arctos does not have:

**``joint1`` is limited to +-1.7 rad (97.4 deg), so the arm cannot turn to face
anything behind itself.** The zero pose points along world +X and the joint angle
*is* the azimuth, exactly (measured: ``joint1 = -1.70 rad`` puts the flange at
azimuth -97.40 deg). Grasps stop solving a little inside that, at about +-80 deg,
where the wrist can no longer make the orientation as well as the position:

    azimuth  -180 -160 -140 -120 -100  -80  -60  -40  -20   +0  +20 ... +80 +100 ...
    solves      .    .    .    .    .    Y    Y    Y    Y    Y    Y  ...   Y    .

So the reachable set is a **half-annulus in front of the arm**, and
``in_work_zone()`` applies an azimuth test as well as the radius and the box. Any
two of the three alone hand out points the arm cannot reach.

## The mount is measured, and so is what it cannot do

Gridding the tabletop for a range of mount positions, at several grasp heights,
top-down and level (they agree to within a cell):

| mount x   | reachable x (h=0.10) | reachable y  | cells solved |
|-----------|----------------------|--------------|--------------|
| -0.20     | -0.23 .. +0.07       | -0.31..+0.29 | 42/525       |
| -0.15     | -0.17 .. +0.13       | -0.31..+0.29 | 44/524       |
| **-0.10** | **-0.11 .. +0.19**   | -0.31..+0.29 | **45/524**   |
| -0.05     | -0.05 .. +0.25       | -0.31..+0.29 | 45/524       |
| 0.00      | +0.01 .. +0.31       | -0.31..+0.29 | 44/524       |
| +0.05     | +0.07 .. +0.37       | -0.31..+0.29 | 42/525       |

**Read the first column, not the last.** The reachable x-span is ~0.30 m wide at
every mount and simply slides with the mount: the arm reaches from about its own
axis to 0.30 m in front, and essentially nothing behind, because behind is past
``joint1``. Coverage peaks at -0.10 and -0.05, but by two or three cells, which is
noise at this grid size.

``-0.10`` is shipped for the same reason the Arctos uses it: it centres the
half-annulus on the table's depth, keeping the working area clear of both edges.

**What no mount achieves is covering the table's 0.762 m depth.** The Arctos does
(0.584 m reach); this arm reaches 0.3565 m to a bare flange and covers about 0.30 m
of the depth wherever it is bolted. That is not a mount to be tuned, it is the arm,
and ``Parol6MountConfig`` therefore does **not** carry the Arctos's
``reach_margin_x >= 0`` assertion -- which would reject every mount on this table
and read as a configuration error rather than as the measurement it is. What it
asserts instead is that the working area actually lands on the table.

Quote the working **area**, not a percentage: the packing table is 2.4736 m long
and this arm reaches 0.36 m, so a coverage percentage says almost nothing about the
arm and almost everything about the table.

USD imports are function-local so ``Parol6MountConfig`` can be imported and
unit-tested on plain Python before a ``SimulationApp`` exists, the rule
``BenchRailConfig``, ``CableConfig`` and ``ArctosMountConfig`` all follow.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# The work surface is the kitchen counter now, not the packing table. The
# counter's own footprint is what the mount and work-zone checks below are
# against; COUNTER_* are read straight out of the scene file.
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

# Measured by sampling 400k configurations of the derived URDF (parol6/probe.py),
# relative to base_link. The radial figure is to the **bare flange**; the vendor's
# 0.400 m is quoted with the standard gripper fitted, and there is no gripper here.
MAX_RADIAL_REACH_M = 0.3565
MAX_HEIGHT_ABOVE_BASE_M = 0.4721
# Positive. See the module docstring -- this arm never reaches its own base plane.
MIN_HEIGHT_ABOVE_BASE_M = 0.0261

# joint1's published limit, and the hard edge of the half-annulus.
JOINT1_LIMIT_RAD = 1.7
# Where grasps actually stop solving, a little inside it. Measured at r=0.20,
# z=+0.10: +-80 deg solve, +-100 deg do not.
WORK_ZONE_AZIMUTH_RAD = math.radians(80.0)

# Measured working zone at the shipped mount, from parol6/probe.py --footprint:
# a 0.06 m grid of the table solved at a 0.10 m grasp height. Top-down and level
# agree cell for cell at this height.
WORK_ZONE_X = (-0.11, 0.19)
WORK_ZONE_Y = (-0.31, 0.29)
# ...and the annulus that actually bounds it.
WORK_ZONE_RADIUS_M = 0.31
# Cells nearer than this to the arm's own axis are inside the base casting. 0.10
# rather than the Arctos's 0.12: a smaller arm on a smaller base.
WORK_ZONE_KEEP_OUT_M = 0.10

# The grasp height WORK_ZONE_X/Y were measured at. The floor is real: at +0.06 the
# reachable x-span narrows to -0.11..+0.13, and at +0.02 nothing solves anywhere,
# because the flange bottoms out at +0.0261 above the base plane.
WORK_ZONE_GRASP_HEIGHT_M = 0.10

# **Two different mounts, and they must not be conflated.**
#
# MEASURED_MOUNT_* is where the arm stood when WORK_ZONE_X/Y above were swept, so
# it is what turns that absolute box back into an offset from wherever the arm
# actually is. It is a property of the measurement and never changes.
#
# DEFAULT_MOUNT_* is where the arm stands now: on the rail in front of the counter,
# read from Parol6RailConfig so the rail hardware and the arm cannot drift apart.
#
# These were one constant while the arm sat at the packing table's origin, which is
# exactly why moving the mount silently shifted the whole work zone with it.
MEASURED_MOUNT_X = -0.10
MEASURED_MOUNT_Y = 0.0
_RAIL = Parol6RailConfig()
DEFAULT_MOUNT_X = _RAIL.rail_x
DEFAULT_MOUNT_Y = _RAIL.carriage_y
DEFAULT_MOUNT_Z = _RAIL.mount_z
# The arm faces the counter. Its reachable set is a half-annulus about its own +X
# and on the rail the counter is behind that, so without this the work zone points
# out into the room. parol6_rail's docstring has the measurement behind the angle.
DEFAULT_MOUNT_YAW_RAD = math.radians(MOUNT_YAW_DEG)

# Chain nesting produced by the URDF importer, rooted at the articulation scope:
# /Parol6_Fixed/Geometry/base_link/L1/L2/L3/L4/L5/L6.
_LINK_CHAIN = ("L1", "L2", "L3", "L4", "L5", "L6")
TOOL_LINK = TOOL_LINK_NAME


@dataclass(frozen=True)
class Parol6MountConfig:
    """Where the arm is bolted, and the geometry that follows from it.

    The arm no longer stands on the surface it works. It stands on a rail in front
    of the counter, yawed to face it, so ``surface_z`` is the **counter top** while
    ``mount_z`` is the rail's mounting plane, and the two are different numbers.
    """

    mount_x: float = DEFAULT_MOUNT_X
    mount_y: float = DEFAULT_MOUNT_Y
    mount_z: float = DEFAULT_MOUNT_Z
    # The angle the arm is turned through about world Z. Everything mount-relative
    # below is expressed in the arm's own frame and rotated out through this, which
    # is the whole reason the work zone still means something once the arm turns.
    mount_yaw: float = DEFAULT_MOUNT_YAW_RAD
    # The surface being worked, which is no longer the surface being stood on.
    surface_z: float = COUNTER_TOP_Z
    # Where the rail's centre sits along world Y. The beam is authored centred on
    # the origin by build_parol6_rail(), and the counter it matches is symmetric
    # about it, so this is 0.0 by construction rather than by choice.
    #
    # **It is not mount_y.** ``mount_y`` is the SHOULDER, which rides the carriage
    # and moves during teleoperation; this is the fixed anchor the solver's model
    # is rooted at. They are equal only while the carriage sits at rail centre.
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
        # NOT "the mount is on the work surface" -- it deliberately is not any more,
        # and NOT the Arctos's `reach_margin_x >= 0`, which asserts the arm reaches
        # the far edge and would reject every mount on this counter. What has to
        # hold is that the arm can reach some of the counter at all.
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

        This is what the work zone is measured about, and with a driven rail it
        **moves**: the controller rebuilds this config against the live rail joint
        every tick. For the fixed frame the solver is rooted at, use
        ``root_position``.
        """
        return (float(self.mount_x), float(self.mount_y), float(self.mount_z))

    @property
    def root_position(self) -> tuple[float, float, float]:
        """Where ``rail_base`` goes: the prim's origin and the solver's root.

        ``fix_base=True`` pins the URDF root, which with the rail is ``rail_base``
        at the rail's centre -- **not** ``base_link``, which rides the carriage
        below it. Every crossing between the solver's frame and world goes through
        this, and it stays put while the arm slides.

        Numerically equal to ``mount_position`` while the carriage sits at centre,
        which is the shipped default. They are separate properties because
        conflating a fixed frame with a moving one is precisely the bug that
        ``MEASURED_MOUNT_*`` and ``DEFAULT_MOUNT_*`` were split apart to prevent.
        """
        return (float(self.mount_x), float(self.rail_centre_y), float(self.mount_z))

    @property
    def mount_quat_wxyz(self) -> tuple[float, float, float, float]:
        """The mount rotation, as a pure yaw about world Z."""
        half = 0.5 * self.mount_yaw
        return (math.cos(half), 0.0, 0.0, math.sin(half))

    @property
    def rotation_matrix(self) -> tuple[tuple[float, float, float], ...]:
        """The mount's world rotation, as rows. A pure yaw about Z.

        The solver's model is rooted at ``base_link``, so a world pose has to be
        carried into this frame before it is handed over -- position **and**
        orientation. While the arm was bolted flat facing world +X this was the
        identity and every call site got away with ``world - mount``; it is not any
        more, and a world rotation passed through unchanged asks for a pose the arm
        cannot make, which reads as "no IK solution" rather than as a frame error.
        """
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

        Reported, and used for reporting only. ``in_work_zone`` tests the box in the
        arm's own frame instead, because once the mount is yawed the axis-aligned
        hull of a rotated rectangle is strictly larger than the rectangle.
        """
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

        **Four conditions, and the azimuth one is this arm's own.** The working
        area is a half-annulus in front of the arm, so:

        * a bounding-box test alone hands out the box's corners, which are outside
          the annulus (the Arctos's warning, and it applies here too);
        * a box-plus-radius test alone hands out everything *behind* the arm, which
          is the larger error here -- ``joint1`` stops at +-97.4 deg and grasps stop
          solving at about +-80, so a full half of the annulus is unreachable and a
          radius test says nothing about it.

        All four are applied in the arm's own frame, which is what keeps them true
        once the mount is yawed to face the counter.
        """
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

    The importer nests by kinematic parent, literally:
    ``<articulation>/rail_base/base_link/L1/L2/L3/L4/L5/L6``, with a grafted tool's
    links hanging off ``L6`` as siblings -- ``.../L6/tool_left_jaw`` and so on.
    Read off the composed stage rather than assumed, both when the jaw links became
    the first things on this branch to sit below the flange and again when
    ``rail_base`` became the root and pushed every path below it down a level.

    ``rail=False`` gives the nesting of a ``Parol6UrdfConfig(rail=False)`` build,
    where ``base_link`` is the root again.
    """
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

    Not ``base_link``. Measured on this import, exactly as on the Arctos: the URDF
    importer applies the articulation root to the intermediate ``Geometry`` scope
    that holds the link hierarchy, so ``Articulation("<root>/Geometry/base_link")``
    resolves to nothing and fails deep inside pxr with
    ``Path.IsValidPathString(NoneType)``, which names neither the prim nor the
    problem -- and ``simulation_app.close()`` then turns the raised exception into
    exit code 0. Searching for the API rather than guessing a path is both the fix
    and the thing that survives the next importer layout change.

    There is deliberately no fallback to the guessed path: that would reintroduce
    the trap with the diagnostic removed.
    """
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

    Was ``verify_mount_is_translation_only``, which asserted a translate op and no
    rotation at all. That held while the arm was bolted flat to the surface it
    worked; on the rail it faces the counter, so a rotation is now *required* and
    the property to guard is that it is a **yaw about world Z** -- no roll, no
    pitch, and the exact angle the config asked for. Returns the residual.

    Teleoperation reads its stick heading in the solver's root frame and projects
    it onto "the horizontal plane", which is the world horizontal plane only while
    the mount's rotation is about Z. The work-zone azimuth test and the tool-height
    floor rest on the same thing. The direct analogue of the B601's
    ``controller_pose_to_root()``, which ``CLAUDE.md`` keeps as "the guard that
    would fire immediately if that joint origin ever picked up a rotation again".
    """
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

    Must run before ``World()``/``world.reset()``, like everything else authored
    onto this stage: a physics tensor view created after PhysX initializes them is
    invalidated.

    The imported asset's root link is ``base_link`` -- upstream's ``world`` link and
    its fixed joint are stripped by ``parol6_robot`` -- and its URDF origin is the
    underside of the base casting, so placing the referenced prim at the mount point
    and turning it to face the counter is the whole mounting step: no re-posing of
    inner prims, and no rotation other than the yaw.
    """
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


# --- a graspable payload cube ------------------------------------------------

GRASP_CUBE_PATH = "/World/GraspCube"
GRASP_CUBE_PHYSICS_MATERIAL_PATH = "/World/PhysicsMaterials/GraspCube"

# Clearance left on each side of the cube inside the open jaws. The SSG-48's
# fingertip gap is a measured 0.0474 m, so a cube sized right up to it would need
# the arm to place the jaws to a fraction of a millimetre before they would close
# around it rather than onto it.
GRASP_CUBE_JAW_MARGIN_M = 0.003
# What fits between the pads, once that margin is taken off both sides.
MAX_GRASP_CUBE_SIZE_M = MEASURED_TIP_GAP_M - 2.0 * GRASP_CUBE_JAW_MARGIN_M
# A practicality floor, and unlike the number above it is NOT measured: the jaw
# tips sit 0.2 mm past the fingertip plane, so gripping a very flat object across
# its middle asks for the tips at a height the table is already occupying.
MIN_GRASP_CUBE_SIZE_M = 0.010

# Mid-annulus and 0.04 m outboard of the teleop home radius, so the operator has a
# short drive out and down to it rather than starting on top of it.
DEFAULT_GRASP_CUBE_RADIUS_M = 0.22
# **Not 0, and the sink is why.** Straight ahead of the arm at this radius is over
# the basin, where the cube drops 0.164 m instead of resting on the counter. -45
# swings it onto solid worktop with 0.10 m of margin, still mid-annulus and still
# well inside the +-80 deg span. It was 0 while the arm stood elsewhere on the
# counter and pointed the other way; moving the mount moved this with it.
DEFAULT_GRASP_CUBE_AZIMUTH_DEG = -45.0

# Densities to compare a cube against when reporting one. A 1 kg cube that fits
# these jaws is denser than any of them, which is a fact about the exercise rather
# than an error -- see GraspCubeConfig.
_LEAD_DENSITY = 11340.0
_OSMIUM_DENSITY = 22590.0


@dataclass(frozen=True)
class GraspCubeConfig:
    """A free rigid cube on the work surface for the jaws to pick up.

    **Every dimension here is set by the gripper, not by the cube**, which is the
    same rule ``cable.ConnectorConfig`` records for the B601's connector boot and
    the same two failure modes it was sized against -- material the jaws cannot
    reach, and a body that tips before the arm arrives. A cube does not tip (aspect
    ratio 1), so only the first one is live here, and it resolves the other way
    round from the B601's: there the jaws bottomed out 0.040 m above the bench and
    the target had to be made *tall*, while the SSG-48's fingertip plane reaches the
    surface with the flange still 0.105 m up, so the constraint is the **opening**.

    ``size`` therefore has to clear ``MEASURED_TIP_GAP_M`` (0.0474 m), and because
    the jaw pads span ``MEASURED_JAW_PAD_SPAN_M`` (0.0509 m) up from the fingertip
    plane, anything narrow enough to fit between them is automatically short enough
    to be held over its whole height. The two measurements do not have to agree like
    that and it is worth not assuming they still will.

    **The density is absurd on purpose.** 1 kg inside a body the jaws can close on
    is ~15600 kg/m3, half again the density of lead. That is not a modelling error,
    it is what the vendor's payload claim means for an object this gripper can hold:
    the claim is about torque at the flange, and the only way to apply 1 kg of it
    through a 0.0474 m opening is a proxy. ``density`` reports it rather than hiding
    it, and nothing here rejects it -- the mass is the experiment.

    Note this cube answers a *different* question from ``parol6_payload.py``, which
    computes the statics and is the module that can actually falsify the payload
    claim. Lifting this one exercises the grasp, the jaw drive and the friction,
    with the effort table's assumed motor torque still upstream of the answer.
    """

    # 0.030, not the 0.0414 these jaws will nominally close on. Reported from
    # driving it: a 40 mm cube did not go in.
    #
    # **The reason recorded here used to be wrong and is worth keeping corrected.**
    # It said the tip gap was "the widest point of an opening that narrows further
    # up". Slicing both finger meshes at 0.25 mm steps says otherwise: the gap is a
    # CONSTANT 47.363 mm from the fingertip plane up to -60.33 mm, where the back
    # plates interdigitate and it shuts. Nothing tapers.
    #
    # What actually bounds a block is its DEPTH and its YAW. The slot is only open
    # for 44.90 mm, and the body's central drive screw hangs to -67.05 mm, leaving
    # 38.18 mm for anything crossing the tool's X centreline. And a square cube's
    # corners sweep wider than its face as it yaws, which is what "the pads have to
    # reach past the cube's corners" was groping at.
    size: float = 0.030
    # Explicit, never a density -- CLAUDE.md's standing rule, recorded against
    # CableConfig.segment_mass: a density silently re-derives the mass the moment
    # the geometry changes, and here the mass IS the quantity under test.
    mass: float = 1.0
    # Mount-relative polar placement, because the reachable set is a half-annulus
    # and this is the parameterisation that can be checked against it. The world
    # point follows from a mount via world_position().
    radius: float = DEFAULT_GRASP_CUBE_RADIUS_M
    azimuth_deg: float = DEFAULT_GRASP_CUBE_AZIMUTH_DEG
    # The table authors 0.9/0.8 and PhysX combines the two bodies' materials, so
    # leaving this unauthored would fall back to the engine default on the cube's
    # side of every contact -- including the one that has to hold 1 kg. CLAUDE.md
    # records the same gap making the B601's fingers slide off everything.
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

        The cube's own mid-height. Unlike the B601's connector -- whose grasp band
        had to clear a 0.040 m gripper floor and so sat off-centre -- nothing stops
        the SSG-48 reaching a cube's centreline, so the centreline is what it uses.
        """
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

    Must run before ``World()``/``world.reset()``, like everything else physical on
    this stage: a physics tensor view created after PhysX initializes them is
    invalidated.

    **No contact offset is authored**, deliberately. CLAUDE.md records the measured
    trap -- a contact offset under PhysX's minimum has the collider silently
    discarded, and the body free-falls through the table with no error anywhere --
    and the same table records that authoring none at all lands correctly. So the
    engine default stands, and ``verify_grasp_cube()`` reads the settled height back
    because that failure is silent by construction.
    """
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

    Pure, so ``tests/test_parol6_scene.py`` can drive it: the caller supplies the
    read-backs off the live ``RigidPrim`` and this decides what they mean.

    Both checks exist because this project has now found **six** cases of authored
    physics silently never reaching PhysX, and this cube is the shape of two of
    them at once. The mass is one authored attribute standing in for the whole
    experiment. The height is the discarded-collider trap: an ignored collider
    produces no error, no warning and a body 219 m down after 400 steps.
    """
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
