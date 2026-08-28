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

from bench_scene import TABLE_DEPTH, TABLE_LENGTH, TABLE_TOP_Z
from parol6_robot import BASE_LINK_NAME, TOOL_LINK_NAME
from parol6_gripper import TOOL_LINK_NAMES

PAROL6_ROOT = "/World/Parol6"

TABLE_HALF_DEPTH_X = TABLE_DEPTH / 2.0
TABLE_HALF_LENGTH_Y = TABLE_LENGTH / 2.0

# Measured by sampling 400k configurations of the derived URDF (parol6_probe.py),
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

# Measured working zone at the shipped mount, from parol6_probe.py --footprint:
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

# -0.10 centres the half-annulus on the table's depth. See the docstring for why
# the choice is worth less here than on the Arctos: every mount covers about the
# same 0.30 m of the table's 0.762 m depth, just in a different place.
DEFAULT_MOUNT_X = -0.10
DEFAULT_MOUNT_Y = 0.0

# Chain nesting produced by the URDF importer, rooted at the articulation scope:
# /Parol6_Fixed/Geometry/base_link/L1/L2/L3/L4/L5/L6.
_LINK_CHAIN = ("L1", "L2", "L3", "L4", "L5", "L6")
TOOL_LINK = TOOL_LINK_NAME


@dataclass(frozen=True)
class Parol6MountConfig:
    """Where the arm is bolted, and the geometry that follows from it."""

    mount_x: float = DEFAULT_MOUNT_X
    mount_y: float = DEFAULT_MOUNT_Y
    # The arm stands *on* the work surface, so the mounting plane is the surface.
    # There is no plate and no beam to add, unlike the B601's carriage.
    surface_z: float = TABLE_TOP_Z
    keep_out_radius: float = WORK_ZONE_KEEP_OUT_M

    def __post_init__(self) -> None:
        if abs(self.mount_x) > TABLE_HALF_DEPTH_X:
            raise ValueError(
                f"mount_x {self.mount_x} is off the table (half depth {TABLE_HALF_DEPTH_X:.4f})"
            )
        if abs(self.mount_y) > TABLE_HALF_LENGTH_Y:
            raise ValueError(
                f"mount_y {self.mount_y} is off the table (half length {TABLE_HALF_LENGTH_Y:.4f})"
            )
        if self.surface_z <= 0.0:
            raise ValueError(f"surface_z must be above the floor, got {self.surface_z}")
        if not 0.0 <= self.keep_out_radius < WORK_ZONE_RADIUS_M:
            raise ValueError(
                f"keep_out_radius must be in [0, {WORK_ZONE_RADIUS_M}), "
                f"got {self.keep_out_radius}"
            )
        # NOT the Arctos's `reach_margin_x >= 0`. That check asserts the arm can
        # reach the table's far edge, which this arm cannot do from any mount --
        # see the module docstring. Asserting it would turn a measurement into a
        # spurious configuration error. What must hold is that the working area
        # lands on the table it is bolted to, and that is checked instead.
        if not self.work_zone_is_on_the_table:
            raise ValueError(
                f"mount ({self.mount_x}, {self.mount_y}) puts the working area off "
                f"the table: x {self.work_zone_x} against a table half-depth of "
                f"{TABLE_HALF_DEPTH_X:.4f}, y {self.work_zone_y} against a half-length "
                f"of {TABLE_HALF_LENGTH_Y:.4f}"
            )

    @property
    def mount_position(self) -> tuple[float, float, float]:
        return (float(self.mount_x), float(self.mount_y), float(self.surface_z))

    @property
    def work_zone_x(self) -> tuple[float, float]:
        """The measured working span, slid to this mount."""
        return (
            self.mount_x + (WORK_ZONE_X[0] - DEFAULT_MOUNT_X),
            self.mount_x + (WORK_ZONE_X[1] - DEFAULT_MOUNT_X),
        )

    @property
    def work_zone_y(self) -> tuple[float, float]:
        return (
            self.mount_y + (WORK_ZONE_Y[0] - DEFAULT_MOUNT_Y),
            self.mount_y + (WORK_ZONE_Y[1] - DEFAULT_MOUNT_Y),
        )

    @property
    def work_zone_is_on_the_table(self) -> bool:
        low_x, high_x = self.work_zone_x
        low_y, high_y = self.work_zone_y
        return (
            -TABLE_HALF_DEPTH_X <= low_x
            and high_x <= TABLE_HALF_DEPTH_X
            and -TABLE_HALF_LENGTH_Y <= low_y
            and high_y <= TABLE_HALF_LENGTH_Y
        )

    @property
    def max_edge_distance_x(self) -> float:
        """Distance to the further of the two table edges across the depth."""
        return max(
            abs(TABLE_HALF_DEPTH_X - self.mount_x),
            abs(-TABLE_HALF_DEPTH_X - self.mount_x),
        )

    @property
    def covers_full_table_depth(self) -> bool:
        """False on this arm at every mount, and reported rather than asserted."""
        return self.max_edge_distance_x <= MAX_RADIAL_REACH_M

    def in_work_zone(self, x: float, y: float) -> bool:
        """Is this world point inside the measured working area?

        **Four conditions, and the azimuth one is this arm's own.** The working
        area is a half-annulus in front of the arm clipped to the table, so:

        * a bounding-box test alone hands out the box's corners, which are outside
          the annulus (the Arctos's warning, and it applies here too);
        * a box-plus-radius test alone hands out everything *behind* the arm, which
          is the larger error here -- ``joint1`` stops at +-97.4 deg and grasps stop
          solving at about +-80, so a full half of the annulus is unreachable and a
          radius test says nothing about it.
        """
        dx = x - self.mount_x
        dy = y - self.mount_y
        radius = math.hypot(dx, dy)
        if not self.keep_out_radius <= radius <= WORK_ZONE_RADIUS_M:
            return False
        if abs(math.atan2(dy, dx)) > WORK_ZONE_AZIMUTH_RAD:
            return False
        low_x, high_x = self.work_zone_x
        low_y, high_y = self.work_zone_y
        return low_x <= x <= high_x and low_y <= y <= high_y


@dataclass(frozen=True)
class Parol6CellInfo:
    """What an entrypoint needs after the cell is built."""

    robot_root: str
    articulation_path: str
    base_link_path: str
    tool_link_path: str
    mount_position: tuple[float, float, float]
    config: Parol6MountConfig = field(repr=False, default_factory=Parol6MountConfig)


def link_path(articulation_path: str, link_name: str) -> str:
    """Absolute prim path of a link, walking the importer's nesting.

    The importer nests by kinematic parent, literally:
    ``<articulation>/base_link/L1/L2/L3/L4/L5/L6``, with a grafted tool's links
    hanging off ``L6`` as siblings -- ``.../L6/tool_left_jaw`` and so on. Verified
    against the composed stage rather than assumed, because the jaw links are the
    first thing on this branch to sit below the flange.
    """
    parts = [articulation_path, BASE_LINK_NAME]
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
        f"({_LINK_CHAIN + TOOL_LINK_NAMES})"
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


def verify_mount_is_translation_only(
    stage: object, config: Parol6MountConfig | None = None
) -> float:
    """Assert the mount adds no rotation, on the composed stage.

    Teleoperation reads its stick heading in the *solver's* root frame and projects
    it onto "the horizontal plane". That is the world horizontal plane only while
    ``base_link``'s world orientation is identity, which holds because
    ``build_parol6_cell`` authors a translate op and nothing else -- but the whole
    control mapping rests on it, so it is checked rather than trusted. Returns the
    measured rotation residual.

    The direct analogue of the B601's ``controller_pose_to_root()``, which
    ``CLAUDE.md`` keeps as "the guard that would fire immediately if that joint
    origin ever picked up a rotation again". It matters more on this arm than on the
    Arctos: the working area here is a half-annulus that faces world +X, so yawing
    the mount would move *which half of the table the arm can reach*, and
    ``in_work_zone()`` would go on answering about the old one.
    """
    from pxr import UsdGeom

    config = config or Parol6MountConfig()
    prim = stage.GetPrimAtPath(PAROL6_ROOT)
    if not prim or not prim.IsValid():
        raise RuntimeError(f"PAROL6 asset did not compose at {PAROL6_ROOT}")

    ops = UsdGeom.Xformable(prim).GetOrderedXformOps()
    op_names = [op.GetOpName() for op in ops]
    if op_names != ["xformOp:translate"]:
        raise RuntimeError(
            f"{PAROL6_ROOT} must carry exactly one translate op for the solver "
            f"frame to stay world-aligned, found {op_names}"
        )
    authored = tuple(float(v) for v in ops[0].Get())
    expected = config.mount_position
    if max(abs(a - b) for a, b in zip(authored, expected)) > 1e-9:
        raise RuntimeError(f"mount translate {authored} does not match {expected}")

    base_path = find_base_link(stage)
    transform = UsdGeom.Xformable(stage.GetPrimAtPath(base_path)).ComputeLocalToWorldTransform(0.0)
    residual = max(
        abs(float(transform[row][col]) - (1.0 if row == col else 0.0))
        for row in range(3)
        for col in range(3)
    )
    if residual > 1e-9:
        raise RuntimeError(
            f"{base_path} composed with a rotation (residual {residual:.3e}); the "
            "teleop stick mapping, the work-zone azimuth test and the tool-height "
            "floor all assume world axes"
        )
    print(
        f"[parol6_scene] PASS: mount is translation-only "
        f"(1 xform op, rotation residual {residual:.6f})",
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
    is the whole mounting step: no re-posing of inner prims, and no rotation.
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
    xformable.AddTranslateOp().Set(Gf.Vec3d(*config.mount_position))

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
        config=config,
    )
    zone_x, zone_y = info.config.work_zone_x, info.config.work_zone_y
    print(
        f"[parol6_scene] PAROL6 bolted at {info.mount_position} on a work surface at "
        f"z={config.surface_z:.5f}; measured working zone "
        f"x [{zone_x[0]:+.2f}, {zone_x[1]:+.2f}] y [{zone_y[0]:+.2f}, {zone_y[1]:+.2f}] "
        f"at a {WORK_ZONE_GRASP_HEIGHT_M:.2f} m grasp height, "
        f"azimuth +-{math.degrees(WORK_ZONE_AZIMUTH_RAD):.0f} deg",
        flush=True,
    )
    if not config.covers_full_table_depth:
        print(
            f"[parol6_scene] NOTE: the far table edge is {config.max_edge_distance_x:.3f} m "
            f"away against a {MAX_RADIAL_REACH_M:.4f} m reach, so this arm covers about "
            f"{zone_x[1] - zone_x[0]:.2f} m of the table's {TABLE_DEPTH:.3f} m depth. "
            "No mount fixes that; it is the arm.",
            flush=True,
        )
    return info
