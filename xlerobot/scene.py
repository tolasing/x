"""The XLeRobot's joint names, which arm is which, and the stage it stands on.
Pure Python plus pxr inside functions; nothing here starts Isaac Sim."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROBOT_PRIM = "/World/XLeRobot"
GROUND_PRIM = "/World/Ground"

# A virtual planar base: two prismatic joints and a continuous yaw between a massless
# `root` and `base_link`, the way ManiSkill models a wheeled base it does not simulate.
BASE_JOINTS = ("root_x_axis_joint", "root_y_axis_joint", "root_z_rotation_joint")
# Upstream's "_2" suffix says nothing about handedness. Measured off the URDF and the
# composed stage: the unsuffixed chain carries `Right_Arm_Camera` and sits at -Y with
# the robot facing +X, so it is the RIGHT arm; the "_2" chain carries `Left_Arm_Camera`.
RIGHT_ARM = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw")
LEFT_ARM = tuple(f"{name}_2" for name in RIGHT_ARM)
HEAD_JOINTS = ("head_pan_joint", "head_tilt_joint")

BASE_LINK = "base_link"
# Fixed-jointed frames the importer merged into their parent link: Xforms, not bodies.
JAW_TIPS = {
    "right": ("Fixed_Jaw", "Fixed_Jaw_tip", "Moving_Jaw", "Moving_Jaw_tip"),
    "left": ("Fixed_Jaw_2", "Fixed_Jaw_tip_2", "Moving_Jaw_2", "Moving_Jaw_tip_2"),
}


@dataclass(frozen=True)
class UrdfJoint:
    name: str
    kind: str
    lower: float
    upper: float
    effort: float
    velocity: float


def urdf_joints(urdf_path: Path) -> dict[str, UrdfJoint]:
    """Every non-fixed joint in the URDF, in file order: the DOFs PhysX should report.
    A ``continuous`` joint gets infinite limits, which is what PhysX reports for one."""
    robot = ElementTree.parse(urdf_path).getroot()
    joints = {}
    for joint in robot.findall("joint"):
        kind = joint.get("type")
        if kind == "fixed":
            continue
        limit = joint.find("limit")
        attrs = limit.attrib if limit is not None else {}
        unbounded = kind == "continuous"
        joints[joint.get("name")] = UrdfJoint(
            name=joint.get("name"),
            kind=kind,
            lower=-np.inf if unbounded else float(attrs.get("lower", 0.0)),
            upper=np.inf if unbounded else float(attrs.get("upper", 0.0)),
            effort=float(attrs.get("effort", 0.0)),
            velocity=float(attrs.get("velocity", 0.0)),
        )
    return joints


def build_stage(
    stage,
    usd_path: Path,
    *,
    base_skims_ground: bool = True,
    robot_pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
    environment_usd: Path | None = None,
    floor_prims: tuple[str, ...] = (),
    rooms: tuple[str, ...] = (),
) -> None:
    """Physics scene, a ground slab with its top at z = 0, a dome light, and the robot at ``robot_pose``
    (x, y, yaw on the floor). The asset's own PhysicsScene sits beside its default prim, so a reference
    never brings it."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics

    from xlerobot.robot import ANCHOR_JOINT

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    scene = UsdPhysics.Scene.Define(stage, Sdf.Path("/World/PhysicsScene"))
    scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
    scene.CreateGravityMagnitudeAttr().Set(9.81)

    # A static collider, no rigid body: a slab, not a plane, so nothing tunnels through it.
    ground = UsdGeom.Cube.Define(stage, Sdf.Path(GROUND_PRIM))
    ground.CreateSizeAttr().Set(1.0)
    xform = UsdGeom.Xformable(ground.GetPrim())
    xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.05))
    xform.AddScaleOp().Set(Gf.Vec3f(20.0, 20.0, 0.1))
    ground.CreateDisplayColorAttr().Set([Gf.Vec3f(0.35, 0.35, 0.38)])
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())

    dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/DomeLight"))
    dome.CreateIntensityAttr().Set(800.0)

    if environment_usd is not None:
        from xlerobot.environment import add_environment

        add_environment(stage, environment_usd)
        if rooms:
            from xlerobot.environment import keep_rooms

            dropped = keep_rooms(stage, rooms)
            print(f"[xlerobot] kept rooms {list(rooms)}; switched off {dropped}", flush=True)

    robot = stage.DefinePrim(Sdf.Path(ROBOT_PRIM), "Xform")
    robot.GetReferences().AddReference(str(usd_path))
    x, y, yaw = robot_pose
    placement = UsdGeom.Xformable(robot)
    # Upstream's root carries its own identity translate/orient/scale; replace that order with ours.
    placement.ClearXformOpOrder()
    placement.AddTranslateOp().Set(Gf.Vec3d(x, y, 0.0))
    placement.AddRotateZOp().Set(math.degrees(yaw))
    anchor = stage.GetPrimAtPath(f"{ROBOT_PRIM}/{ANCHOR_JOINT}")
    if anchor.IsValid():
        # The weld's body0 is the world, so its frame is a WORLD pose: left at the origin it would
        # drag a robot placed anywhere else back there. It must follow the placement exactly.
        joint = UsdPhysics.FixedJoint(anchor)
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(x, y, 0.0))
        joint.CreateLocalRot0Attr().Set(Gf.Quatf(math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)))

    if base_skims_ground:
        # The wheels are not simulated: the virtual joints ARE the locomotion. Upstream's
        # lowest base box spans z 0..0.1, resting exactly on the floor, so once the base is
        # welded to the world every base move dragged 75 kg of box across it (measured:
        # 677 N on root_x and a lagging drive). Only the base/floor pair is filtered; the
        # arms and the cart's sides still collide with everything.
        # An environment's own floors are the same floor, so they are filtered the same way.
        base = stage.OverridePrim(Sdf.Path(f"{ROBOT_PRIM}/{BASE_LINK}"))
        # The targets are the colliders themselves: a home's floor object is an Xform whose
        # CollisionAPI sits on a child mesh, and a pair filtered against a plain Xform filters nothing.
        filtered = UsdPhysics.FilteredPairsAPI.Apply(base).CreateFilteredPairsRel()
        for floor in (GROUND_PRIM, *floor_prims):
            for prim in Usd.PrimRange(stage.GetPrimAtPath(floor)):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    filtered.AddTarget(prim.GetPath())


def base_floor_filters(stage) -> list[str]:
    """Read back, off the composed stage, every collider base_link is filtered against."""
    from pxr import UsdPhysics

    base = stage.GetPrimAtPath(f"{ROBOT_PRIM}/{BASE_LINK}")
    if not base.HasAPI(UsdPhysics.FilteredPairsAPI):
        return []
    return [str(t) for t in UsdPhysics.FilteredPairsAPI(base).GetFilteredPairsRel().GetTargets()]


def find_articulation_root(stage, root: str = ROBOT_PRIM) -> str:
    """The one prim under ``root`` carrying ``PhysicsArticulationRootAPI``."""
    from pxr import UsdPhysics

    roots = [
        str(prim.GetPath())
        for prim in stage.Traverse()
        if str(prim.GetPath()).startswith(root) and prim.HasAPI(UsdPhysics.ArticulationRootAPI)
    ]
    if len(roots) != 1:
        raise RuntimeError(f"expected one articulation root under {root}, found {roots}")
    return roots[0]


def as_numpy(value) -> np.ndarray:
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value, dtype=np.float64)


def quat_to_matrix(quat) -> np.ndarray:
    """Rotation matrix from Isaac's (w, x, y, z) world-pose quaternion."""
    w, x, y, z = (float(v) for v in as_numpy(quat))
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def yaw_matrix(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class LinkProbe:
    """Reads link poses off PhysX. Jaw tips are Xforms the importer merged into their link,
    so their pose is the link's PhysX pose times a local offset read once from USD."""

    def __init__(self, stage, robot_prim: str = ROBOT_PRIM):
        from isaacsim.core.experimental.prims import RigidPrim
        from pxr import UsdGeom

        self._prims: dict[str, object] = {}
        self._local: dict[str, np.ndarray] = {}
        for side, (fixed_link, fixed_tip, moving_link, moving_tip) in JAW_TIPS.items():
            for link, tip in ((fixed_link, fixed_tip), (moving_link, moving_tip)):
                prim = stage.GetPrimAtPath(f"{robot_prim}/{link}/{tip}")
                if not prim.IsValid():
                    raise RuntimeError(f"{side} jaw tip {link}/{tip} is not on the composed stage")
                matrix = np.array(UsdGeom.Xformable(prim).GetLocalTransformation(), dtype=np.float64)
                self._local[tip] = matrix[3, :3]  # USD matrices are row-vector: translation is row 3
        links = {BASE_LINK, *(tips[0] for tips in JAW_TIPS.values()), *(tips[2] for tips in JAW_TIPS.values())}
        for link in links:
            self._prims[link] = RigidPrim(f"{robot_prim}/{link}", reset_xform_op_properties=False)

    def link(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        positions, orientations = self._prims[name].get_world_poses()
        return as_numpy(positions)[0].copy(), quat_to_matrix(as_numpy(orientations)[0])

    def tip(self, side: str, moving: bool) -> np.ndarray:
        link, tip = (JAW_TIPS[side][2], JAW_TIPS[side][3]) if moving else JAW_TIPS[side][:2]
        position, rotation = self.link(link)
        return position + rotation @ self._local[tip]
