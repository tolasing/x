"""Overhead aluminium-profile gantry the B601 hangs from and slides along.

The kitchen B601 was authored sitting *on* the countertop at world
``(0.0037, 0.660, 0.9271)``. That costs the arm most of the surface it is meant
to work on, and it runs straight into the measured reach limit recorded in
``rebot_vr_teleop.MIN_REACH_RADIUS_M``: ``joint2``/``joint3`` are both limited to
an upper bound of ``0``, so the "fold in low and close" configurations do not
exist and the arm cannot descend to countertop height within ~0.29 m of its own
base. The onion sits 0.25 m away and is simply unreachable there.

Hanging the arm from an overhead beam removes both problems: the counter is
freed entirely, and the arm approaches from above rather than trying to tuck
underneath itself. Sliding it along the beam then extends the workspace across
the counter's whole 3.02 m length instead of the ~0.45 m reachable from one
fixed base.

This module authors only the *static* gantry -- posts, cantilever brackets and
the beam -- and poses the robot on it. The rail joint itself is **not** built
here: it is part of the robot's own kinematic chain, baked into a derived URDF
by ``gantry_robot.py``. See that module's docstring for why bolting a joint onto
the vendored USD from outside cannot work.

USD imports are function-local rather than module-level. The teleop entrypoint
reads ``OverhangConfig``'s defaults while building its argument parser, which
happens before ``SimulationApp`` exists, and keeping the dataclasses free of
``pxr`` also lets their invariants be unit-tested on a plain Python runtime.

Everything authored here must exist *before* ``World()`` / ``world.reset()``:
Isaac Sim 6 invalidates existing physics tensor views when a new one appears
after PhysX tensor initialization.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Measured from the composed kitchen stage with ``UsdGeom.BBoxCache``; kept here
# so the derived defaults below can be re-checked against the asset.
COUNTER_TOP_Z = 0.9271
COUNTER_BACK_X = -0.339
COUNTER_HALF_LENGTH_Y = 1.511

# The world orientation ``base_link`` ends up with once mounted, as wxyz: 180
# degrees about world X, so robot base +Z points at world -Z and the arm hangs
# down. Authored by the derived URDF's ``rail_joint`` origin rather than here --
# this is the documented consequence, and what the headless mount check and
# ``vr_teleop_math.controller_pose_to_root`` are both written against.
MOUNT_FLIP_QUAT_WXYZ = (0.0, 1.0, 0.0, 0.0)

OVERHANG_ROOT = "/CounterWithSink/Overhang"
ALUMINIUM_MATERIAL_PATH = "/CounterWithSink/OverhangAluminiumMaterial"
# Authored by gantry_robot.py into the derived URDF, so it arrives as a genuine
# articulation DOF rather than something grafted on afterwards.
RAIL_DOF_NAME = "rail_joint"
RAIL_BASE_LINK = "rail_base"
_AXIS_INDEX = {"X": 0, "Y": 1, "Z": 2}


@dataclass(frozen=True)
class OverhangConfig:
    """Gantry geometry and rail tuning, all in metres.

    ``mount_z`` is set from a measured reachability sweep, not from link
    lengths. Exact forward kinematics over 609k sampled configurations of the
    derived URDF (joint1 is axisymmetric and joint6 rotates about the axis the
    tool sits on, so neither moves the tool) gives a maximum radial reach of
    **0.793 m** and a maximum hang of **0.912 m** below the mount -- both far
    larger than the ~0.51 m the link offsets suggest.

    Reachability therefore never constrained this; conditioning does. Sweeping
    the mount height against the countertop at z=0.9271:

        mount_z   drop   configs reaching r<=0.40   median min_sv
        1.287     0.36            44%                  0.131
        1.407     0.48            52%                  0.158
        1.467     0.54            57%                  0.165  <- peak
        1.567     0.64            79%                  0.148

    1.47 m put the counter at 60% of the maximum drop: past the folded-in
    crowding of a low mount, well short of the fully-extended singular edge, and
    at peak manipulability over the counter's half-width.

    **Raised to 1.80 m by request.** This is deliberately near the ceiling and
    is NOT the peak-conditioning height: the counter now sits 0.873 m below the
    mount against a 0.912 m maximum hang, leaving only 0.039 m of margin, so the
    arm works close to full extension over the countertop and median min_sv
    falls off the 0.165 peak the table above records for 1.47. Anything at or
    above ~1.84 m cannot reach the counter at all -- the tool would hang above
    it -- and `__post_init__` only rejects mounts at or *below* the countertop,
    so it will not catch that for you. Restore 1.47 (or pass
    `--rail-mount-height`) to get the measured-optimum geometry back.

    The rail runs along world Y because that is the counter's long axis: it
    spans 3.02 m in Y against only 0.68 m of depth in X.
    """

    mount_z: float = 1.80
    rail_x: float = 0.0
    travel: float = 1.25
    post_x: float = -0.45
    post_y: float = 1.45
    beam_section: float = 0.045
    post_section: tuple[float, float] = (0.090, 0.045)
    plate_thickness: float = 0.012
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
        if self.travel >= self.post_y:
            raise ValueError(f"Rail travel {self.travel} m leaves no clearance to the posts at +/-{self.post_y} m")
        if self.mount_z <= COUNTER_TOP_Z:
            raise ValueError(f"Rail mount height {self.mount_z} m is at or below the countertop ({COUNTER_TOP_Z} m)")
        if self.post_x > COUNTER_BACK_X:
            raise ValueError(
                f"Gantry posts at x={self.post_x} m would stand inside the counter (back edge {COUNTER_BACK_X} m)"
            )
        if self.rail_x <= self.post_x:
            raise ValueError("The rail must sit forward of the gantry posts")
        if self.max_speed <= 0.0:
            raise ValueError("Rail slide speed must be positive")
        if not 0.0 <= self.deadzone < 1.0:
            raise ValueError("Rail deadzone must be in [0, 1)")
        if self.drive_stiffness <= 0.0 or self.drive_damping <= 0.0:
            raise ValueError("Rail drive gains must be positive")

    @property
    def beam_z(self) -> float:
        """World Z of the rail beam's centreline.

        The carriage plate (``rail_base``'s visual in the derived URDF) is
        bolted to the underside of the beam and its lower face is the robot's
        mounting plane, so the beam sits one plate thickness plus half its own
        section above ``mount_z``.
        """
        return self.mount_z + self.plate_thickness + 0.5 * self.beam_section

    @property
    def post_height(self) -> float:
        return self.beam_z + 0.5 * self.beam_section

    @property
    def bracket_length(self) -> float:
        return self.rail_x - self.post_x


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
    config: OverhangConfig = field(repr=False, default_factory=OverhangConfig)


def _define_aluminium_material(stage: object, config: OverhangConfig) -> object:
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
    means the gantry needs no anchoring joints and does not care that this scene
    has no ground plane anywhere in its composition.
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


def _build_frame(stage: object, config: OverhangConfig, material: object) -> None:
    """Two uprights behind the counter, two cantilevers, and the rail beam."""
    from pxr import Sdf, UsdGeom

    frame_root = f"{OVERHANG_ROOT}/Frame"
    UsdGeom.Xform.Define(stage, Sdf.Path(frame_root))
    post_x_size, post_y_size = config.post_section

    for label, sign in (("A", -1.0), ("B", 1.0)):
        post_y = sign * config.post_y
        _define_box(
            stage,
            f"{frame_root}/Post{label}",
            (config.post_x, post_y, 0.5 * config.post_height),
            (post_x_size, post_y_size, config.post_height),
            material,
        )
        _define_box(
            stage,
            f"{frame_root}/Bracket{label}",
            (config.post_x + 0.5 * config.bracket_length, post_y, config.beam_z),
            (config.bracket_length, config.beam_section, config.beam_section),
            material,
        )

    _define_box(
        stage,
        f"{frame_root}/Beam",
        (config.rail_x, 0.0, config.beam_z),
        (config.beam_section, 2.0 * config.post_y, config.beam_section),
        material,
    )


def build_gantry(stage: object, robot_root: str, config: OverhangConfig | None = None) -> RailInfo:
    """Author the gantry frame and pose the rail-mounted robot on it.

    ``robot_root`` must already reference the derived asset from
    ``gantry_robot.build_gantry_usd()``. That asset's own root link is
    ``rail_base``, and the 180-degree inversion lives inside its ``rail_joint``,
    so placing the referenced prim at the mount point is the whole mounting
    step -- no re-posing of inner prims, and no flip authored here.
    """
    from pxr import Gf, Sdf, UsdGeom

    config = config or OverhangConfig()
    material = _define_aluminium_material(stage, config)
    UsdGeom.Xform.Define(stage, Sdf.Path(OVERHANG_ROOT))
    _build_frame(stage, config, material)

    robot_prim = stage.GetPrimAtPath(robot_root)
    if not robot_prim or not robot_prim.IsValid():
        raise RuntimeError(f"Gantry robot did not compose at {robot_root}")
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
        f"[overhang] gantry built: beam z={config.beam_z:.4f} posts x={config.post_x} "
        f"y=+/-{config.post_y}; B601 inverted at {rail.mount_position} sliding along "
        f"{rail.axis} in [{rail.lower:+.2f}, {rail.upper:+.2f}] m",
        flush=True,
    )
    return rail
