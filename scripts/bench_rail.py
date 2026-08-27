"""The bench slide the B601 stands on, and the work table it is bolted to.

The kitchen version of this module hung the arm *inverted* from an overhead
gantry, because the B601 sat on the countertop and could not reach its own work
surface: ``joint2``/``joint3`` are both limited to an upper bound of ``0``, so
the "fold in low and close" configurations do not exist and the arm cannot
descend to its own base plane within ~0.29 m.

That limit has not gone away -- it is a property of the arm, not of the kitchen.
What changed is the fix. Standing the robot upright on a **linear slide along
the back edge of the table** solves the same problem a different way: the dead
zone stays where it is, but it sits *behind* the robot over the table's back
edge, and the whole work area lies in front of it inside the reachable annulus.
The rail then covers the table's 2.47 m length, which one fixed base could not.

Keeping the rail also keeps the arm **redundant**. ``rail_joint`` is a driven
DOF of the same chain as ``joint1..joint6`` and it moves the tool, so the
``--gamepad`` path solves a 7-DOF chain against a 6-DOF task and retains a null
space. Solving only ``joint1..joint6`` would make the task square on an arm that
already lives against its joint caps.

This module authors only the *static* hardware -- the rail beam and its end
stops -- and poses the robot on it. The rail joint itself is **not** built here:
it is part of the robot's own kinematic chain, baked into a derived URDF by
``bench_robot.py``. See that module's docstring for why bolting a joint onto the
vendored USD from outside cannot work.

USD imports are function-local rather than module-level. The teleop entrypoint
reads ``BenchRailConfig``'s defaults while building its argument parser, which
happens before ``SimulationApp`` exists, and keeping the dataclasses free of
``pxr`` also lets their invariants be unit-tested on a plain Python runtime.

Everything authored here must exist *before* ``World()`` / ``world.reset()``:
Isaac Sim 6 invalidates existing physics tensor views when a new one appears
after PhysX tensor initialization.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Measured with UsdGeom.BBoxCache off the composed Isaac SimReady packing table
# (Isaac/6.0/Isaac/Props/PackingTable/packing_table.usd), which arrives in
# metres and Z-up. Kept here so the derived defaults below can be re-checked
# against the asset. The bare table is 2.4736 m x 0.7620 m; the scene rotates it
# 90 degrees about Z so its long axis runs along world Y, which is the axis the
# derived URDF's rail_joint slides on.
TABLE_TOP_Z = 0.99405
TABLE_HALF_LENGTH_Y = 1.2368
TABLE_HALF_DEPTH_X = 0.3810

# How far below its own base plane the upright arm's tool frame can reach *at
# all*, ignoring orientation. Sampled over 400k configurations of the derived
# bench URDF: -0.3630. The gantry measured 0.368 of travel above its inverted
# mount, so the envelope does mirror exactly as predicted -- for **position**.
MAX_REACH_BELOW_MOUNT_M = 0.363

# How far below the mounting plane the arm can still hold a *usable grasp pose*.
# This is the number that matters, and it is nowhere near the one above.
#
# Reachability was never the constraint on this arm; orientation is. At bench
# height the tool's reach axis is ~70 degrees off vertical and only comes level
# with vertical 0.3 m *above* the mount, so the grasp has to come in sideways
# with the hand held flat (see `bench_reach.pinch_tool_rotation`). That pose has
# a hard cliff, measured by sweeping carriage height against a grid of the work
# surface:
#
#     drop    cells solved   median min_sv
#     0.020      100%           0.1647
#     0.060      100%           0.1483   <- shipped default
#     0.100      100%           0.1510
#     0.110      100%           0.1404   <- last working height
#     0.120        0%           --       <- cliff
#     0.160        0%           --
#
# Not a gradual falloff: 110 mm works everywhere and 120 mm works nowhere. The
# gantry's own config validator had no bound of this kind at all, and CLAUDE.md
# records what that cost -- a mount height that "will not catch that for you"
# and failed silently in IK every tick instead of at startup.
MAX_WORKING_DROP_M = 0.110

# The world orientation base_link ends up with once mounted, as wxyz. Identity:
# the robot stands upright, unlike the gantry variant that flipped it 180
# degrees about world X. This is what makes
# `vr_teleop_math.controller_pose_to_root` an exact no-op on this branch.
MOUNT_QUAT_WXYZ = (1.0, 0.0, 0.0, 0.0)

BENCH_RAIL_ROOT = "/World/BenchRail"
ALUMINIUM_MATERIAL_PATH = "/World/BenchRailAluminiumMaterial"
# Authored by bench_robot.py into the derived URDF, so it arrives as a genuine
# articulation DOF rather than something grafted on afterwards.
RAIL_DOF_NAME = "rail_joint"
RAIL_BASE_LINK = "rail_base"
_AXIS_INDEX = {"X": 0, "Y": 1, "Z": 2}

# Defaults that mount_z is derived from, so the beam rests on the tabletop
# exactly rather than by a hand-tuned number.
# Rail half-travel. Sized from the reachability sweep, and the single source of
# truth for it: bench_robot bakes this into the derived URDF's joint limit, and
# PinocchioArmIK reads the limit from *there*, not from BenchRailConfig -- so a
# travel raised here but not re-derived changes nothing at all.
DEFAULT_RAIL_TRAVEL = 0.85
DEFAULT_PLATE_THICKNESS = 0.012
DEFAULT_BEAM_SECTION = 0.045
DEFAULT_MOUNT_Z = TABLE_TOP_Z + DEFAULT_PLATE_THICKNESS + DEFAULT_BEAM_SECTION


@dataclass(frozen=True)
class BenchRailConfig:
    """Bench rail geometry and tuning, all in metres.

    ``mount_z`` is the world Z of the robot's mounting plane -- the underside of
    ``base_link``, which is also ``rail_base``'s origin in the derived URDF. Its
    default is *derived*, not chosen: the rail beam rests on the tabletop and the
    carriage plate rides on top of the beam, so

        mount_z = table_top_z + plate_thickness + beam_section

    which is 0.99405 + 0.012 + 0.045 = 1.05105 m, i.e. the carriage sits 57 mm
    above the work surface.

    That 57 mm is far under the ``MAX_REACH_BELOW_MOUNT_M`` ceiling of 0.368 m,
    so unlike the gantry -- where mount height was the whole ballgame and 1.80 m
    made wiping outright impossible -- height is *not* the binding constraint
    here. The binding constraint is the ~0.29 m dead-zone radius, which is why
    ``rail_x`` puts the robot near the table's back edge and the work area in
    front of it. ``bench_reach.py`` measures both.

    ``rail_x`` is negative because the table's long axis runs along world Y after
    the scene rotates it, leaving X as depth: negative X is the back edge, away
    from the operator.
    """

    table_top_z: float = TABLE_TOP_Z
    mount_z: float = DEFAULT_MOUNT_Z
    rail_x: float = -0.28
    # Sized from the reachability sweep, not guessed. At +/-0.55 the arm ran the
    # carriage to its stop and still missed 58 of 840 cells, all of them at the
    # table's far ends (|y| ~ 1.18) where it needed 0.77 m of reach against a
    # 0.79 m maximum *and* a held orientation.
    travel: float = DEFAULT_RAIL_TRAVEL
    beam_section: float = DEFAULT_BEAM_SECTION
    plate_thickness: float = DEFAULT_PLATE_THICKNESS
    end_stop_section: tuple[float, float, float] = (0.070, 0.040, 0.070)
    aluminium_color: tuple[float, float, float] = (0.72, 0.73, 0.75)
    # ~2 kg of robot on the carriage. Critical damping there is 2*sqrt(k*m) =
    # 253 Ns/m, so 400 stays overdamped (no ringing when the operator lets the
    # stick snap back) while keeping follow lag at full slide speed down to
    # damping*speed/stiffness = 1.25 cm.
    drive_stiffness: float = 8000.0
    drive_damping: float = 400.0
    max_speed: float = 0.25
    deadzone: float = 0.15

    def __post_init__(self) -> None:
        if self.travel <= 0.0:
            raise ValueError("Rail travel must be positive")
        if self.mount_z <= self.table_top_z:
            raise ValueError(
                f"Rail mount height {self.mount_z} m is at or below the tabletop "
                f"({self.table_top_z} m) -- the robot would be inside the table"
            )
        # The bound OverhangConfig never had. CLAUDE.md records that its
        # __post_init__ "only rejects mounts at or below the countertop -- it
        # will not catch that for you", and a mount too high to work the surface
        # failed silently in IK every tick instead of at startup.
        #
        # Gated on the *grasp-pose* bound, not the raw reach envelope: the tool
        # can get 0.363 m below the mount but can only hold a usable pose down to
        # 0.110 m, and between those two numbers everything composes, nothing
        # errors, and no cell ever solves.
        drop = self.mount_z - self.table_top_z
        if drop > MAX_WORKING_DROP_M:
            raise ValueError(
                f"Rail mount height {self.mount_z} m puts the tabletop {drop:.3f} m below the "
                f"mounting plane, past the measured {MAX_WORKING_DROP_M} m at which the arm can "
                "still hold a grasp pose on it (0.120 m solved 0% of the surface)"
            )
        if self.travel + 0.5 * self.end_stop_section[1] > TABLE_HALF_LENGTH_Y:
            raise ValueError(
                f"Rail travel +/-{self.travel} m runs the carriage off the table "
                f"(half-length {TABLE_HALF_LENGTH_Y} m along Y)"
            )
        if abs(self.rail_x) + 0.5 * self.end_stop_section[0] > TABLE_HALF_DEPTH_X:
            raise ValueError(
                f"Rail at x={self.rail_x} m overhangs the table's edge "
                f"(half-depth {TABLE_HALF_DEPTH_X} m along X)"
            )
        if self.max_speed <= 0.0:
            raise ValueError("Rail slide speed must be positive")
        if not 0.0 <= self.deadzone < 1.0:
            raise ValueError("Rail deadzone must be in [0, 1)")
        if self.drive_stiffness <= 0.0 or self.drive_damping <= 0.0:
            raise ValueError("Rail drive gains must be positive")

    @property
    def beam_z(self) -> float:
        """World Z of the rail beam's centreline.

        The carriage plate (``rail_base``'s visual in the derived URDF) rides on
        top of the beam and its upper face is the robot's mounting plane, so the
        beam centreline sits one plate thickness plus half its own section below
        ``mount_z``.
        """
        return self.mount_z - self.plate_thickness - 0.5 * self.beam_section

    @property
    def beam_bottom_z(self) -> float:
        """Underside of the beam. Rests on the tabletop at the default mount_z."""
        return self.beam_z - 0.5 * self.beam_section

    @property
    def beam_length(self) -> float:
        """Beam spans the full travel plus a carriage's worth of overhang."""
        return 2.0 * self.travel + 4.0 * self.end_stop_section[1]

    @property
    def mount_drop(self) -> float:
        """How far the tabletop sits below the robot's mounting plane."""
        return self.mount_z - self.table_top_z


@dataclass(frozen=True)
class RailInfo:
    """What the teleop entrypoint needs to drive the rail after it is built."""

    dof_name: str
    axis: str
    axis_index: int
    lower: float
    upper: float
    mount_position: tuple[float, float, float]
    robot_root: str
    articulation_path: str
    base_link_path: str
    gripper_link_path: str
    config: BenchRailConfig = field(repr=False, default_factory=BenchRailConfig)


def _define_aluminium_material(stage: object, config: BenchRailConfig) -> object:
    """A plain metallic UsdPreviewSurface.

    Deliberately not the characteristic T-slot groove profile: that is purely
    cosmetic mesh work, and boxes plus a metallic surface already read as
    aluminium extrusion at VR viewing distance.
    """
    from pxr import Gf, Sdf, UsdShade

    material = UsdShade.Material.Define(stage, Sdf.Path(ALUMINIUM_MATERIAL_PATH))
    shader = UsdShade.Shader.Define(stage, Sdf.Path(f"{ALUMINIUM_MATERIAL_PATH}/Shader"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*config.aluminium_color))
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
) -> object:
    """Author one axis-aligned frame member.

    ``UsdGeom.Cube`` is unit-sized about its own origin, so the full extents go
    in the scale op. Frame members get ``CollisionAPI`` but never
    ``RigidBodyAPI``: PhysX then treats them as static world geometry, which
    means the rail needs no anchoring joints and does not care that this scene
    has no ground plane of its own.
    """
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
    return prim


def _build_frame(stage: object, config: BenchRailConfig, material: object) -> None:
    """The beam lying along the table's back edge, plus an end stop at each end."""
    from pxr import Sdf, UsdGeom

    frame_root = f"{BENCH_RAIL_ROOT}/Frame"
    UsdGeom.Xform.Define(stage, Sdf.Path(frame_root))

    _define_box(
        stage,
        f"{frame_root}/Beam",
        (config.rail_x, 0.0, config.beam_z),
        (config.beam_section, config.beam_length, config.beam_section),
        material,
    )

    stop_x, stop_y, stop_z = config.end_stop_section
    for label, sign in (("A", -1.0), ("B", 1.0)):
        _define_box(
            stage,
            f"{frame_root}/EndStop{label}",
            (
                config.rail_x,
                sign * (config.travel + 1.5 * stop_y),
                config.beam_bottom_z + 0.5 * stop_z,
            ),
            (stop_x, stop_y, stop_z),
            material,
        )


def build_bench_rail(stage: object, robot_root: str, config: BenchRailConfig | None = None) -> RailInfo:
    """Author the bench rail and pose the rail-mounted robot on it.

    ``robot_root`` must already reference the derived asset from
    ``bench_robot.build_bench_usd()``. That asset's own root link is
    ``rail_base``, so placing the referenced prim at the mount point is the whole
    mounting step -- no re-posing of inner prims, and no rotation authored here.
    Unlike the gantry variant there is no inversion to account for either: the
    derived URDF's rail joint origin is identity.
    """
    from pxr import Gf, Sdf, UsdGeom

    config = config or BenchRailConfig()
    material = _define_aluminium_material(stage, config)
    UsdGeom.Xform.Define(stage, Sdf.Path(BENCH_RAIL_ROOT))
    _build_frame(stage, config, material)

    robot_prim = stage.GetPrimAtPath(robot_root)
    if not robot_prim or not robot_prim.IsValid():
        raise RuntimeError(f"Bench robot did not compose at {robot_root}")
    xformable = UsdGeom.Xformable(robot_prim)
    xformable.ClearXformOpOrder()
    xformable.AddTranslateOp().Set(Gf.Vec3d(config.rail_x, 0.0, config.mount_z))

    articulation_path = f"{robot_root}/Geometry"
    base_link_path = f"{articulation_path}/{RAIL_BASE_LINK}/base_link"
    rail = RailInfo(
        dof_name=RAIL_DOF_NAME,
        axis="Y",
        axis_index=_AXIS_INDEX["Y"],
        lower=-float(config.travel),
        upper=float(config.travel),
        mount_position=(float(config.rail_x), 0.0, float(config.mount_z)),
        robot_root=robot_root,
        articulation_path=articulation_path,
        base_link_path=base_link_path,
        gripper_link_path=f"{base_link_path}/link1/link2/link3/link4/link5/link6/gripper_link",
        config=config,
    )
    print(
        f"[bench_rail] rail built: beam z={config.beam_z:.4f} (underside {config.beam_bottom_z:.4f} "
        f"on a tabletop at {config.table_top_z:.4f}); B601 upright at {rail.mount_position} "
        f"sliding along {rail.axis} in [{rail.lower:+.2f}, {rail.upper:+.2f}] m, "
        f"tabletop {config.mount_drop:.3f} m below the mounting plane",
        flush=True,
    )
    return rail
