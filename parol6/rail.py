"""The floor rail the PAROL6 stands on, in front of the kitchen counter.
Standing it on the rail, rather than bolting it to the counter, gets its base off the work surface entirely."""

from __future__ import annotations

from dataclasses import dataclass

from parol6.kitchen_scene import COUNTER_TOP_Z

# Measured with UsdGeom.BBoxCache on the composed scene file; front face is the
# handle line, not the cabinet body.
COUNTER_FRONT_X = 0.3405
COUNTER_BACK_X = -0.3392
COUNTER_HALF_LENGTH_Y = 1.5113

# Measured working band for the mounting plane, offset from the counter top;
# gated on the grasp-pose band, never the raw reach envelope.
MIN_WORKING_MOUNT_OFFSET_M = -0.167
MAX_WORKING_MOUNT_OFFSET_M = +0.213

# The arm turns to face the counter. Its half-annulus faces its own +X and the
# counter is at world -X of the rail, so this is 180 degrees exactly.
MOUNT_YAW_DEG = 180.0

PAROL6_RAIL_ROOT = "/World/Parol6Rail"
ALUMINIUM_MATERIAL_PATH = "/World/Parol6RailAluminium"

# 25 mm nearer the counter than first shipped, as close as the beam goes before
# __post_init__ rejects it for crowding the drawer handles.
DEFAULT_RAIL_X = 0.375
# Level with the counter top: mid-band on the measured ladder, and puts the arm's
# base plane on the work surface, where a person's hands work from.
DEFAULT_MOUNT_Z = COUNTER_TOP_Z

# Also the rail_joint limit baked into the derived URDF -- PinocchioArmIK solves
# against that, not this, so raising it here alone silently changes nothing.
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
        # The cliff gate: between the last working height and the raw reach envelope,
        # everything composes and nothing solves.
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
    static world geometry needing no anchoring joint."""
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
    # No carriage plate here: parol6_robot._add_carriage_visual draws it on base_link
    # instead, so it rides the carriage rather than sitting fixed at rail centre.
    print(
        f"[parol6_rail] rail at x={config.rail_x:.3f} (beam front {config.beam_front_x:.4f}, "
        f"{config.counter_clearance * 1000:.1f} mm off the counter's {config.counter_front_x:.4f} "
        f"front face), mounting plane z={config.mount_z:.4f} "
        f"({config.mount_z - config.counter_top_z:+.3f} m vs the counter top), "
        f"carriage at y={config.carriage_y:+.3f} of +-{config.travel:.2f} m",
        flush=True,
    )
    return config
