"""The Arctos work cell: the arm bolted to a work surface. No rail, no cable.

Stage-D of the Arctos spike. Where the B601 needs a linear rail -- because
``joint2``/``joint3`` cap at an upper bound of 0 and it cannot descend to its own
base plane, so it has to stand on a carriage *above* the table and reach down past
it -- the Arctos has no such constraint (``CLAUDE.md``, "The top-down grasp exists
on this arm"). It simply bolts flat to the surface it works on, which is both the
simpler cell and the one the real hardware is sold for.

Two consequences follow from the mount being the work surface itself, and both are
the opposite sign to the B601:

* The work happens **above** the base plane, not below it. ``bench_reach``'s
  ``tool_standoff`` is a drop below the mounting plane; here it is a height above
  it, and the arm solves 100% of a height x radius grid from +0.02 m upward.
* The arm's limited **0.1403 m** of reach below its own base plane -- against the
  B601's 0.363 m below its mount -- stops mattering, because nothing it has to
  reach is down there.

USD imports are function-local so ``ArctosMountConfig`` can be imported and
unit-tested on plain Python before a ``SimulationApp`` exists, the rule
``BenchRailConfig`` and ``CableConfig`` already follow.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from arctos_robot import BASE_LINK_NAME
from bench_scene import TABLE_DEPTH, TABLE_LENGTH, TABLE_TOP_Z

ARCTOS_ROOT = "/World/Arctos"

TABLE_HALF_DEPTH_X = TABLE_DEPTH / 2.0
TABLE_HALF_LENGTH_Y = TABLE_LENGTH / 2.0

# Measured by sampling 400k configurations of the derived URDF (arctos_probe.py).
MAX_RADIAL_REACH_M = 0.5839
MAX_REACH_BELOW_BASE_M = 0.1403

# Measured working zone at the shipped mount, from arctos_probe.py --footprint:
# a 0.06 m grid of the table solved at a 0.040 m grasp height, level approach.
# Quoted as an area rather than a percentage on purpose -- the packing table is
# 2.4736 m long and this arm reaches 0.58 m, so "31.8% of the table" says more
# about the table than about the arm.
WORK_ZONE_X = (-0.35, 0.37)
WORK_ZONE_Y = (-0.49, 0.47)
# ...and the radius that actually bounds it. WORK_ZONE_X/Y are the *bounding box*
# of the reachable cells, not a rectangle every point of which is reachable: the
# reachable set is an annulus about the arm, and the box's corners sit 0.679 m
# from the mount, well past the 0.5839 m reach. Anything testing membership has
# to apply the radius too.
WORK_ZONE_RADIUS_M = 0.48

# Measured in the composed scene by commanding the tool to a ladder of heights
# over the table and reading where it stopped tracking -- the same experiment
# CLAUDE.md records for the B601, whose answer was 0.040 m. IK is not the
# constraint (every height solves, min_sv 0.05..0.14); the **gripper body** is.
#
#   commanded above table   top-down measured   level measured
#            0.140..0.080          tracks <1mm     tracks <1mm
#                   0.070          stalls 0.0771   tracks <1mm
#            0.060..0.020          stalls 0.0771   stalls 0.0669
#
# So anything this arm is expected to pinch must present grabbable material at
# roughly these heights -- twice the B601's 40 mm, because the Arctos gripper is
# much bulkier relative to its own tool frame.
GRIPPER_BENCH_CLEARANCE_TOPDOWN_M = 0.080
GRIPPER_BENCH_CLEARANCE_LEVEL_M = 0.070

# -0.10 is the furthest-back mount that still reaches the table's full depth.
# Measured, not chosen: at -0.15 the front edge falls away (+0.31 against the
# table's +0.381) and every mount behind that loses more. Sitting the arm back
# from centre keeps the working area in front of it.
DEFAULT_MOUNT_X = -0.10
DEFAULT_MOUNT_Y = 0.0

# Chain nesting produced by the URDF importer, rooted at the articulation scope.
_LINK_CHAIN = ("Link_1_1", "Link_2_1", "Link_3_1", "Link_4_1", "Link_5_1", "Link_6_1")
TOOL_LINK = "Gripper_1"


@dataclass(frozen=True)
class ArctosMountConfig:
    """Where the arm is bolted, and the geometry that follows from it."""

    mount_x: float = DEFAULT_MOUNT_X
    mount_y: float = DEFAULT_MOUNT_Y
    # The arm stands *on* the work surface, so the mounting plane is the surface.
    # There is no plate and no beam to add, unlike the B601's carriage.
    surface_z: float = TABLE_TOP_Z
    # Cells nearer than this to the arm's own axis are inside the base casting.
    keep_out_radius: float = 0.12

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
        if self.keep_out_radius < 0.0:
            raise ValueError(f"keep_out_radius must be non-negative, got {self.keep_out_radius}")
        # The whole point of this mount is that the arm can work on the surface it
        # stands on. If the nearest table edge is past its reach, it cannot.
        if self.reach_margin_x < 0.0:
            raise ValueError(
                f"mount_x {self.mount_x} puts the far table edge "
                f"{self.max_edge_distance_x:.4f} m away, past the arm's "
                f"{MAX_RADIAL_REACH_M} m reach"
            )

    @property
    def mount_position(self) -> tuple[float, float, float]:
        return (float(self.mount_x), float(self.mount_y), float(self.surface_z))

    @property
    def max_edge_distance_x(self) -> float:
        """Distance to the further of the two table edges across the depth."""
        return max(
            abs(TABLE_HALF_DEPTH_X - self.mount_x),
            abs(-TABLE_HALF_DEPTH_X - self.mount_x),
        )

    @property
    def reach_margin_x(self) -> float:
        return MAX_RADIAL_REACH_M - self.max_edge_distance_x

    def in_work_zone(self, x: float, y: float) -> bool:
        """Is this world point inside the measured working area?

        Three conditions, and the radius one is the easy one to forget: the
        working area is an **annulus** about the arm clipped to the table, so a
        bounding-box test alone claims the box's corners are reachable when they
        are 0.679 m away and the arm reaches 0.584 m.
        """
        import math

        radius = math.hypot(x - self.mount_x, y - self.mount_y)
        if not self.keep_out_radius <= radius <= WORK_ZONE_RADIUS_M:
            return False
        return WORK_ZONE_X[0] <= x <= WORK_ZONE_X[1] and WORK_ZONE_Y[0] <= y <= WORK_ZONE_Y[1]


@dataclass(frozen=True)
class ArctosCellInfo:
    """What an entrypoint needs after the cell is built."""

    robot_root: str
    articulation_path: str
    base_link_path: str
    tool_link_path: str
    mount_position: tuple[float, float, float]
    config: ArctosMountConfig = field(repr=False, default_factory=ArctosMountConfig)


def link_path(articulation_path: str, link_name: str) -> str:
    """Absolute prim path of a link, walking the importer's nesting."""
    parts = [articulation_path, "base_link"]
    if link_name == "base_link":
        return "/".join(parts)
    for name in _LINK_CHAIN:
        parts.append(name)
        if name == link_name:
            return "/".join(parts)
    if link_name == TOOL_LINK:
        return "/".join([*parts, TOOL_LINK])
    raise ValueError(f"{link_name!r} is not a link of the Arctos chain")


def find_articulation_root(stage: object, root: str = ARCTOS_ROOT) -> str:
    """Locate the prim actually carrying ``PhysicsArticulationRootAPI``.

    Not ``base_link``. The URDF importer applies the articulation root to the
    intermediate ``Geometry`` scope that holds the link hierarchy, not to the root
    link -- so ``Articulation("<root>/Geometry/base_link")`` resolves to nothing
    and fails deep inside pxr with ``Path.IsValidPathString(NoneType)``, which
    names neither the prim nor the problem. Worse, ``simulation_app.close()`` then
    turns the raised exception into exit code 0. Searching for the API rather than
    guessing a path is both the fix and the thing that survives the next importer
    layout change.

    Lives here rather than in an entrypoint because both ``arctos_sim_check.py``
    and ``arctos_teleop.py`` need it, and a second copy is a second thing to get
    wrong. There is deliberately no fallback to the guessed path: that would
    reintroduce the trap with the diagnostic removed.
    """
    from pxr import UsdPhysics

    roots = [
        str(prim.GetPath())
        for prim in stage.Traverse()
        if str(prim.GetPath()).startswith(root)
        and prim.HasAPI(UsdPhysics.ArticulationRootAPI)
    ]
    if not roots:
        raise RuntimeError(f"No prim under {root} carries PhysicsArticulationRootAPI")
    if len(roots) > 1:
        raise RuntimeError(f"More than one articulation root under {root}: {roots}")
    return roots[0]


def find_base_link(stage: object, root: str = ARCTOS_ROOT) -> str:
    """Locate the root link prim, by name rather than by path."""
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if path.startswith(root) and prim.GetName() == BASE_LINK_NAME:
            return path
    raise RuntimeError(f"No {BASE_LINK_NAME!r} prim composed under {root}")


def verify_mount_is_translation_only(
    stage: object, config: ArctosMountConfig | None = None
) -> float:
    """Assert the mount adds no rotation, on the composed stage.

    Teleoperation reads its stick heading in the *solver's* root frame and
    projects it onto "the horizontal plane". That is the world horizontal plane
    only while ``base_link``'s world orientation is identity, which holds because
    ``build_arctos_cell`` authors a translate op and nothing else -- but that is an
    assumption the whole control mapping rests on, so it is checked rather than
    trusted. Returns the measured rotation residual.

    This is the direct analogue of the B601's ``controller_pose_to_root()``, which
    CLAUDE.md keeps as "the guard that would fire immediately if that joint origin
    ever picked up a rotation again". The day someone yaws this mount to face the
    arm across the table's long axis, the failure would otherwise be silent and
    shaped exactly like "the sticks feel rotated".
    """
    from pxr import UsdGeom

    config = config or ArctosMountConfig()
    prim = stage.GetPrimAtPath(ARCTOS_ROOT)
    if not prim or not prim.IsValid():
        raise RuntimeError(f"Arctos asset did not compose at {ARCTOS_ROOT}")

    ops = UsdGeom.Xformable(prim).GetOrderedXformOps()
    op_names = [op.GetOpName() for op in ops]
    if op_names != ["xformOp:translate"]:
        raise RuntimeError(
            f"{ARCTOS_ROOT} must carry exactly one translate op for the solver "
            f"frame to stay world-aligned, found {op_names}"
        )
    authored = tuple(float(v) for v in ops[0].Get())
    expected = config.mount_position
    if max(abs(a - b) for a, b in zip(authored, expected)) > 1e-9:
        raise RuntimeError(f"mount translate {authored} does not match {expected}")

    base_path = find_base_link(stage)
    transform = UsdGeom.Xformable(
        stage.GetPrimAtPath(base_path)
    ).ComputeLocalToWorldTransform(0.0)
    residual = max(
        abs(float(transform[row][col]) - (1.0 if row == col else 0.0))
        for row in range(3)
        for col in range(3)
    )
    if residual > 1e-9:
        raise RuntimeError(
            f"{base_path} composed with a rotation (residual {residual:.3e}); the "
            "teleop stick mapping and the tool-height floor both assume world axes"
        )
    print(
        f"[arctos_scene] PASS: mount is translation-only "
        f"(1 xform op, rotation residual {residual:.6f})",
        flush=True,
    )
    return residual


def build_arctos_cell(
    stage: object,
    usd_path: str,
    config: ArctosMountConfig | None = None,
) -> ArctosCellInfo:
    """Reference the imported Arctos and stand it on the work surface.

    Must run before ``World()``/``world.reset()``, like everything else authored
    onto this stage: a physics tensor view created after PhysX initializes them is
    invalidated.

    The imported asset's root link is ``base_link`` and its URDF origin is the
    underside of the base casting, so placing the referenced prim at the mount
    point is the whole mounting step -- no re-posing of inner prims, and no
    rotation, since the arm stands upright the way it is authored.
    """
    from isaacsim.core.utils.stage import add_reference_to_stage
    from pxr import Gf, Sdf, UsdGeom

    config = config or ArctosMountConfig()
    add_reference_to_stage(usd_path=usd_path, prim_path=ARCTOS_ROOT)

    robot_prim = stage.GetPrimAtPath(ARCTOS_ROOT)
    if not robot_prim or not robot_prim.IsValid():
        raise RuntimeError(f"Arctos asset did not compose at {ARCTOS_ROOT}")
    xformable = UsdGeom.Xformable(robot_prim)
    xformable.ClearXformOpOrder()
    xformable.AddTranslateOp().Set(Gf.Vec3d(*config.mount_position))

    # Searched for, not guessed: the importer puts PhysicsArticulationRootAPI on
    # an intermediate scope rather than on base_link, and the path it picks is not
    # this module's to predict. See find_articulation_root's docstring.
    articulation_path = find_articulation_root(stage)
    if not stage.GetPrimAtPath(Sdf.Path(articulation_path)).IsValid():
        raise RuntimeError(f"Arctos articulation scope did not compose at {articulation_path}")

    info = ArctosCellInfo(
        robot_root=ARCTOS_ROOT,
        articulation_path=articulation_path,
        base_link_path=link_path(articulation_path, "base_link"),
        tool_link_path=link_path(articulation_path, TOOL_LINK),
        mount_position=config.mount_position,
        config=config,
    )
    print(
        f"[arctos_scene] Arctos bolted at {info.mount_position} on a work surface at "
        f"z={config.surface_z:.5f}; measured working zone "
        f"x [{WORK_ZONE_X[0]:+.2f}, {WORK_ZONE_X[1]:+.2f}] "
        f"y [{WORK_ZONE_Y[0]:+.2f}, {WORK_ZONE_Y[1]:+.2f}], "
        f"reach margin to the far edge {config.reach_margin_x:.3f} m",
        flush=True,
    )
    return info
