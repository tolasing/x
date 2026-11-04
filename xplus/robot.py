"""The SO-101 Plus mobile manipulator as one floating-base USD articulation: two arms on a torso lift,
a tray, two DDSM115 hub wheels and two ball casters. The spec (section 10.3) gives masses, not
dimensions, so every dimension here is ASSUMED. ``build_robot`` is pure Python; ``write_robot_usd`` needs pxr."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from xplus.arm import (
    PAYLOAD_LINK,
    Arm,
    Box,
    Link,
    MassItem,
    box_mass,
    build_arm,
    combine,
    rotation,
    rotation_z,
    translation,
)
from xplus.servos import ARM_JOINTS, DAMPING_RATIO, Config, servo_for, stiffness_nm_per_rad
from xplus.so101 import ROBOT_DIR

DERIVED_DIR = ROBOT_DIR / "derived"
ROBOT_ROOT = "/xplus"
SIDES = ("right", "left")
LINEAR = ("prismatic", "suspension")

# DDSM115 (section 10.1, waveshare.com/wiki/DDSM115): 100.7 mm x 43 mm, 765 g, 0.96 N*m rated,
# 2.0 N*m locked-rotor, 115 rpm rated (0.61 m/s), 10 kg load per wheel.
WHEEL_RADIUS_M = 0.1007 / 2.0
WHEEL_WIDTH_M = 0.043
WHEEL_MASS_KG = 0.765
WHEEL_RATED_NM = 0.96
WHEEL_PEAK_NM = 2.0
WHEEL_RATED_RPM = 115.0
WHEEL_LOAD_RATING_KG = 10.0
# ASSUMED: the speed loop. The DDSM115 runs its own; here torque = gain * speed error, clamped, so
# full torque is reached 0.5 rad/s short of the commanded speed.
ASSUMED_WHEEL_SPEED_GAIN = WHEEL_PEAK_NM / 0.5

# Section 10.3's masses. Its compute + 3D camera (0.6 kg) and torso lift (~3 kg) are split ASSUMED.
BASE_FRAME_KG = 3.0  # the two casters' 0.1 kg included
BATTERY_KG = 0.8
ASSUMED_COMPUTE_KG = 0.3
ASSUMED_CAMERA_KG = 0.3
ASSUMED_TORSO_FIXED_KG = 2.0  # extrusion, NEMA 17 and lead screw, on the base
ASSUMED_CARRIAGE_KG = 1.0  # what the lead screw lifts, before the arms
TRAY_LOAD_KG = 5.0  # "stated max"
LOADED_HAND_KG = 0.5  # section 10.3's arm payload, 2 x 0.5 kg

# ASSUMED dimensions: a footprint about XLeRobot's, height-matched casters front and rear, and the
# axle under the loaded robot's CoM at ready, worked out in build_robot (section 10.4: "tray and
# torso CoM low and centred over the wheel axle").
ASSUMED_TRACK_M = 0.38
ASSUMED_CHASSIS_SIZE_M = (0.40, 0.30, 0.06)
# 40 mm, not 30: at 30 the chassis' rear edge, 0.23 m behind the axle, had a 7.5 deg departure angle
# and dragged at the foot of the 8 deg ramp (measured: the robot climbed tilted back on its edge).
ASSUMED_CHASSIS_CLEARANCE_M = 0.04
ASSUMED_CASTER_RADIUS_M = 0.025
ASSUMED_CASTER_X_M = 0.16
ASSUMED_CASTER_MASS_KG = 0.05
# Section 10.4 wants the casters "spring-loaded or height-matched so the drive wheels keep traction".
# Both were measured failing on their own. Rigid and height-matched, the four supports are statically
# indeterminate: PhysX put 15 N on each drive wheel and ~126 N on the casters. As a stiff compliant
# contact (2e4 N/m, no travel), the front caster lifted the drive wheels off the floor at the foot
# of the 8 deg ramp (they spun free at zero torque) and the robot stalled 0.51 m up. So each caster
# rides a sprung slide (ASSUMED): at the ramp's foot the front one compresses 0.16 * tan 8 deg =
# 22.5 mm, and 15 N + 3000 N/m * 22.5 mm = 82 N stays under the ~90 N that would lift the wheels.
# Undamped: a PhysX drive's damping eats its spring's static force, by ~c * 0.03 m/s (measured at rest:
# 500 N*s/m left a caster pushing 9.4 N where its spring said 21.7; at 0 the two agree exactly). The
# drives are ramped at 0.5 m/s^2 instead, which keeps the pitch mode from ringing.
ASSUMED_CASTER_SPRING_N_PER_M = 3000.0
ASSUMED_CASTER_PRELOAD_N = 15.0
ASSUMED_CASTER_DAMPING_N_S_PER_M = 0.0
ASSUMED_CASTER_TRAVEL_M = (-0.008, 0.025)  # droop below height-matched, compression above it
ASSUMED_TRAY_SIZE_M = (0.24, 0.26, 0.04)
ASSUMED_TRAY_X_M = 0.04
ASSUMED_COLUMN_X_M = -0.12
ASSUMED_COLUMN_SECTION_M = 0.04
ASSUMED_COLUMN_TOP_M = 1.0
ASSUMED_CROSSBAR_SIZE_M = (0.05, 0.42, 0.03)
ASSUMED_LIFT_LOW_M = 0.45  # crossbar top, where the arms bolt on, at torso_lift = 0
ASSUMED_LIFT_TRAVEL_M = 0.40
ASSUMED_ARM_SPACING_M = 0.30
# ASSUMED: the arm plates cantilever forward of the crossbar. Flush with it, the left arm's forearm
# met the column at +103 deg of pan, inside the SO-101's +-110 deg (measured, spec geometry).
ASSUMED_ARM_MOUNT_FORWARD_M = 0.06
# ASSUMED: a NEMA 17 on a 2 mm-lead screw. It does not back-drive, so this only bounds lifting.
ASSUMED_LIFT_THRUST_N = 300.0
ASSUMED_LIFT_STIFFNESS = 2.0e5  # N/m
ASSUMED_LIFT_DAMPING = 2.0e3  # N*s/m
ASSUMED_LIFT_READY_M = 0.20

ALUMINIUM = (0.62, 0.64, 0.68)
DARK = (0.12, 0.12, 0.13)
RUBBER = (0.05, 0.05, 0.05)
TRAY_COLOR = (0.82, 0.84, 0.86)


@dataclass
class Body:
    name: str
    link: Link
    wheel: tuple[float, float] | None = None  # (radius, width), cylinder along the body's z
    ball: float | None = None  # a caster ball's radius, centred on the body frame


@dataclass(frozen=True)
class RobotJoint:
    name: str
    # "revolute", "continuous", "prismatic", "suspension" (a sprung prismatic) or "fixed"; along +z
    kind: str
    parent: str
    child: str
    origin: np.ndarray  # 4x4, the child frame in the parent frame at q = 0
    lower: float = 0.0
    upper: float = 0.0
    # Drive: position gains (or a speed gain when stiffness is 0), and the force cap.
    stiffness: float = 0.0
    damping: float = 0.0
    max_force: float = 0.0
    target: float = 0.0


@dataclass
class Robot:
    geometry: str
    config: Config
    arm: Arm
    bodies: dict[str, Body]
    joints: list[RobotJoint]

    @property
    def dofs(self) -> list[RobotJoint]:
        return [j for j in self.joints if j.kind != "fixed"]

    def mass(self) -> float:
        return sum(item.mass for body in self.bodies.values() for item in body.link.masses)

    def ready(self) -> dict[str, float]:
        """Every arm joint and the lift: an arm left out would keep whatever target it had."""
        pose = {"torso_lift": ASSUMED_LIFT_READY_M}
        for side in SIDES:
            pose.update({f"{side}_{name}": self.arm.ready.get(name, 0.0) for name in ARM_JOINTS})
        return pose

    def poses(self, q: dict[str, float]) -> dict[str, np.ndarray]:
        """Every body frame in the robot frame (chassis at the origin, on the floor)."""
        poses = {"chassis": np.eye(4)}
        for joint in self.joints:
            pose = poses[joint.parent] @ joint.origin
            value = q.get(joint.name, 0.0)
            if joint.kind in ("revolute", "continuous"):
                pose = pose @ rotation_z(value)
            elif joint.kind in ("prismatic", "suspension"):
                pose = pose @ translation(0.0, 0.0, value)
            poses[joint.child] = pose
        return poses

    def subtree(self, body: str) -> set[str]:
        names = {body}
        for joint in self.joints:
            if joint.parent in names:
                names.add(joint.child)
        return names

    def adjacent(self) -> set[frozenset[str]]:
        return {frozenset((j.parent, j.child)) for j in self.joints}


def side_name(side: str, name: str) -> str:
    return f"{side}_{name}"


def _joint_inertia(arm: Arm, joint_name: str, q: dict[str, float]) -> float:
    """Inertia about one joint's axis of everything it moves, from the model: sets the damping."""
    poses = arm.poses(q)
    joint = arm.joint(joint_name)
    frame = poses[joint.child]
    axis, pivot = frame[:3, 2], frame[:3, 3]
    total = 0.0
    for name in arm.subtree(joint.child):
        rot, origin = poses[name][:3, :3], poses[name][:3, 3]
        for item in arm.links[name].masses:
            com = origin + rot @ item.com
            r = (com - pivot) - axis * float(axis @ (com - pivot))
            total += float(axis @ (rot @ item.inertia @ rot.T) @ axis) + item.mass * float(r @ r)
    return total


def build_robot(geometry: str, config: Config) -> Robot:
    arm = build_arm(geometry, config)
    sx, sy, sz = ASSUMED_CHASSIS_SIZE_M
    deck = ASSUMED_CHASSIS_CLEARANCE_M + sz
    chassis_centre = translation(0.0, 0.0, ASSUMED_CHASSIS_CLEARANCE_M + sz / 2.0)
    column_height = ASSUMED_COLUMN_TOP_M - deck
    column_pose = translation(ASSUMED_COLUMN_X_M, 0.0, deck + column_height / 2.0)
    column_size = (ASSUMED_COLUMN_SECTION_M, ASSUMED_COLUMN_SECTION_M, column_height)
    camera_pose = translation(ASSUMED_COLUMN_X_M + 0.02, 0.0, ASSUMED_COLUMN_TOP_M + 0.02)
    camera_size = (0.04, 0.12, 0.04)
    battery_pose = translation(-0.05, 0.0, ASSUMED_CHASSIS_CLEARANCE_M + 0.025)
    chassis = Link(
        "chassis",
        [
            box_mass(BASE_FRAME_KG, chassis_centre, ASSUMED_CHASSIS_SIZE_M),
            box_mass(BATTERY_KG, battery_pose, (0.15, 0.07, 0.05)),
            box_mass(ASSUMED_COMPUTE_KG, translation(0.10, 0.0, deck - 0.02), (0.10, 0.08, 0.03)),
            box_mass(ASSUMED_TORSO_FIXED_KG, column_pose, column_size),
            box_mass(ASSUMED_CAMERA_KG, camera_pose, camera_size),
        ],
        [
            Box("frame", chassis_centre, ASSUMED_CHASSIS_SIZE_M, ALUMINIUM),
            Box("column", column_pose, column_size, DARK),
            Box("camera", camera_pose, camera_size, DARK),
        ],
    )
    chassis.masses[0] = box_mass(BASE_FRAME_KG - 2 * ASSUMED_CASTER_MASS_KG, chassis_centre, ASSUMED_CHASSIS_SIZE_M)
    bodies = {"chassis": Body("chassis", chassis)}
    joints = []
    ball_inertia = np.eye(3) * 0.4 * ASSUMED_CASTER_MASS_KG * ASSUMED_CASTER_RADIUS_M**2
    for name, x in (("front_caster", ASSUMED_CASTER_X_M), ("rear_caster", -ASSUMED_CASTER_X_M)):
        link = Link(name, [MassItem(ASSUMED_CASTER_MASS_KG, np.zeros(3), ball_inertia)])
        bodies[name] = Body(name, link, ball=ASSUMED_CASTER_RADIUS_M)
        # +q pushes the ball up into the chassis; the spring's target below 0 is the preload.
        joints.append(
            RobotJoint(
                name,
                "suspension",
                "chassis",
                name,
                translation(x, 0.0, ASSUMED_CASTER_RADIUS_M),
                *ASSUMED_CASTER_TRAVEL_M,
                stiffness=ASSUMED_CASTER_SPRING_N_PER_M,
                damping=ASSUMED_CASTER_DAMPING_N_S_PER_M,
                max_force=1.0e4,
                target=-ASSUMED_CASTER_PRELOAD_N / ASSUMED_CASTER_SPRING_N_PER_M,
            )
        )

    tray_size = ASSUMED_TRAY_SIZE_M
    tray = Link("tray", [box_mass(TRAY_LOAD_KG, np.eye(4), tray_size)], [Box("tray", np.eye(4), tray_size, TRAY_COLOR)])
    bodies["tray"] = Body("tray", tray)
    joints.append(
        RobotJoint("tray", "fixed", "chassis", "tray", translation(ASSUMED_TRAY_X_M, 0.0, deck + tray_size[2] / 2))
    )

    wheel_inertia = WHEEL_MASS_KG * np.diag(
        [
            (3 * WHEEL_RADIUS_M**2 + WHEEL_WIDTH_M**2) / 12,
            (3 * WHEEL_RADIUS_M**2 + WHEEL_WIDTH_M**2) / 12,
            WHEEL_RADIUS_M**2 / 2,
        ]
    )
    for side, y in (("left", ASSUMED_TRACK_M / 2.0), ("right", -ASSUMED_TRACK_M / 2.0)):
        name = side_name(side, "wheel")
        bodies[name] = Body(
            name,
            Link(name, [MassItem(WHEEL_MASS_KG, np.zeros(3), wheel_inertia)]),
            wheel=(WHEEL_RADIUS_M, WHEEL_WIDTH_M),
        )
        # The wheel frame's +z is the axle, along the robot's +y: positive speed rolls it forward.
        joints.append(
            RobotJoint(
                name,
                "continuous",
                "chassis",
                name,
                translation(0.0, y, WHEEL_RADIUS_M) @ rotation("x", -math.pi / 2.0),
                damping=ASSUMED_WHEEL_SPEED_GAIN,
                max_force=WHEEL_PEAK_NM,
            )
        )

    bar = ASSUMED_CROSSBAR_SIZE_M
    crossbar_x = ASSUMED_COLUMN_X_M + ASSUMED_COLUMN_SECTION_M / 2.0 + bar[0] / 2.0
    # The carriage frame sits on the crossbar's top face, where the arms bolt on.
    bar_pose = translation(0.0, 0.0, -bar[2] / 2.0)
    carriage = Link(
        "carriage", [box_mass(ASSUMED_CARRIAGE_KG, bar_pose, bar)], [Box("crossbar", bar_pose, bar, ALUMINIUM)]
    )
    bodies["carriage"] = Body("carriage", carriage)
    joints.append(
        RobotJoint(
            "torso_lift",
            "prismatic",
            "chassis",
            "carriage",
            translation(crossbar_x, 0.0, ASSUMED_LIFT_LOW_M),
            lower=0.0,
            upper=ASSUMED_LIFT_TRAVEL_M,
            stiffness=ASSUMED_LIFT_STIFFNESS,
            damping=ASSUMED_LIFT_DAMPING,
            max_force=ASSUMED_LIFT_THRUST_N,
        )
    )

    # Damping for zeta ~0.7 against what each joint moves, at full extension with an empty hand.
    for side, y in (("right", -ASSUMED_ARM_SPACING_M / 2.0), ("left", ASSUMED_ARM_SPACING_M / 2.0)):
        for name, link in arm.links.items():
            body = side_name(side, name)
            bodies[body] = Body(body, Link(body, link.masses, link.boxes, link.collides))
        joints.append(
            RobotJoint(
                side_name(side, "mount"),
                "fixed",
                "carriage",
                side_name(side, "base"),
                translation(ASSUMED_ARM_MOUNT_FORWARD_M, y, 0.0),
            )
        )
        for joint in arm.joints:
            name = side_name(side, joint.name)
            if joint.kind == "fixed":
                joints.append(
                    RobotJoint(name, "fixed", side_name(side, joint.parent), side_name(side, joint.child), joint.origin)
                )
                continue
            servo = servo_for(arm.config, joint.name)
            stiffness = stiffness_nm_per_rad(servo)
            inertia = _joint_inertia(arm, joint.name, arm.extended)
            joints.append(
                RobotJoint(
                    name,
                    "revolute",
                    side_name(side, joint.parent),
                    side_name(side, joint.child),
                    joint.origin,
                    joint.lower,
                    joint.upper,
                    stiffness=stiffness,
                    damping=2.0 * DAMPING_RATIO * math.sqrt(stiffness * inertia),
                    max_force=servo.stall_nm,
                )
            )
    robot = Robot(geometry, config, arm, bodies, joints)
    # The axle under the loaded robot's CoM at ready. The wheels are left out: their own mass sits on
    # the axle wherever it goes.
    axle = loaded_com(robot, exclude=("left_wheel", "right_wheel"))[0]
    robot.joints = [
        replace(j, origin=translation(axle, 0.0, 0.0) @ j.origin) if j.kind == "continuous" else j for j in joints
    ]
    return robot


def loaded_com(robot: Robot, exclude: tuple[str, ...] = ()) -> np.ndarray:
    """The robot's CoM at ready in its own frame, tray full and LOADED_HAND_KG in each hand."""
    poses = robot.poses(robot.ready())
    total, moment = 0.0, np.zeros(3)
    for name, body in robot.bodies.items():
        if name in exclude:
            continue
        for item in body.link.masses:
            mass = LOADED_HAND_KG if name.endswith(PAYLOAD_LINK) else item.mass
            total += mass
            moment += mass * (poses[name] @ np.append(item.com, 1.0))[:3]
    return moment / total


def arm_dof(side: str, joint: str) -> str:
    if joint not in ARM_JOINTS:
        raise KeyError(joint)
    return side_name(side, joint)


def payload_link(side: str) -> str:
    return side_name(side, PAYLOAD_LINK)


def robot_usd_path(robot: Robot) -> Path:
    return DERIVED_DIR / f"xplus_{robot.geometry}_{robot.config.name}.usda"


def _quat(matrix: np.ndarray) -> tuple[float, float, float, float]:
    """(w, x, y, z) of a proper rotation matrix."""
    m = matrix[:3, :3]
    trace = float(np.trace(m))
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2.0
        return (0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s)
    i = int(np.argmax(np.diag(m)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k]) * 2.0
    q = [0.0, 0.0, 0.0, 0.0]
    q[0] = (m[k, j] - m[j, k]) / s
    q[1 + i] = 0.25 * s
    q[1 + j] = (m[j, i] + m[i, j]) / s
    q[1 + k] = (m[k, i] + m[i, k]) / s
    return tuple(q)


def principal(item: MassItem) -> tuple[np.ndarray, np.ndarray]:
    """Principal moments and the right-handed rotation whose columns are the principal axes."""
    moments, axes = np.linalg.eigh(item.inertia)
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1.0
    return moments, axes


def _obb_overlap(a: np.ndarray, a_size, b: np.ndarray, b_size, margin: float) -> bool:
    """Separating-axis test of two oriented boxes (4x4 poses, full sizes); True if they
    interpenetrate by more than ``margin``."""
    ra, rb = a[:3, :3], b[:3, :3]
    ha, hb = np.array(a_size) / 2.0, np.array(b_size) / 2.0
    d = b[:3, 3] - a[:3, 3]
    axes = [ra[:, i] for i in range(3)] + [rb[:, i] for i in range(3)]
    axes += [np.cross(ra[:, i], rb[:, j]) for i in range(3) for j in range(3)]
    for axis in axes:
        norm = np.linalg.norm(axis)
        if norm < 1e-9:
            continue
        axis = axis / norm
        reach = float(np.abs(ra.T @ axis) @ ha + np.abs(rb.T @ axis) @ hb)
        if abs(float(d @ axis)) > reach - margin:
            return False
    return True


def overlapping_pairs(
    robot: Robot, q: dict[str, float], margin: float = 1e-3, moving: set[str] | None = None
) -> set[tuple[str, str]]:
    """Body pairs whose collider boxes interpenetrate at ``q`` and that no joint connects: PhysX
    would push them apart forever, so they are filtered rather than left to fight. With ``moving``,
    only pairs one joint's motion can change: one body inside that set, the other outside it."""
    poses = robot.poses(q)
    boxes = [
        (body.name, poses[body.name] @ box.pose, box.size)
        for body in robot.bodies.values()
        if body.link.collides
        for box in body.link.boxes
    ]
    adjacent = robot.adjacent()
    pairs = set()
    for i, (name_a, pose_a, size_a) in enumerate(boxes):
        for name_b, pose_b, size_b in boxes[i + 1 :]:
            if name_a == name_b or frozenset((name_a, name_b)) in adjacent:
                continue
            if moving is not None and (name_a in moving) == (name_b in moving):
                continue
            if _obb_overlap(pose_a, size_a, pose_b, size_b, margin):
                pairs.add(tuple(sorted((name_a, name_b))))
    return pairs


def stowed(robot: Robot, side: str) -> dict[str, float]:
    """One arm straight out sideways at shoulder height, clear of the other arm's whole sweep."""
    pose = {side_name(side, name): value for name, value in robot.arm.extended.items()}
    # +pan turns an arm towards -y (its frame's z points down), so the right arm stows with +pi/2.
    pose[side_name(side, "shoulder_pan")] = math.pi / 2.0 if side == "right" else -math.pi / 2.0
    return pose


def limit_trial_start(
    robot: Robot, side: str, joint: str, end: float, samples: int = 60
) -> tuple[dict[str, float], float | None]:
    """Where to drive one joint to one end from: ready, with the other arm stowed. If that path folds
    the arm into the robot's own boxes, the first shoulder angle whose path stays clear instead. If
    none does, the start that gets furthest, and the last angle before its boxes meet (else None)."""
    other = SIDES[1 - SIDES.index(side)]
    ready = {**robot.ready(), **stowed(robot, other)}
    baseline = overlapping_pairs(robot, ready, margin=0.0)
    dof, lift = side_name(side, joint), side_name(side, "shoulder_lift")
    shoulder = robot.arm.joint("shoulder_lift")
    candidates = [ready] + [
        {**ready, lift: float(value)}
        for value in np.linspace(shoulder.lower, shoulder.upper, 15)
        if joint != "shoulder_lift"
    ]
    moving = robot.subtree(next(j.child for j in robot.joints if j.name == dof))
    best, best_contact, best_travel = ready, None, -1.0
    for start in candidates:
        path = [start[dof] + t * (end - start[dof]) for t in np.linspace(0.0, 1.0, samples)]
        hit = next(
            (
                i
                for i, q in enumerate(path)
                if overlapping_pairs(robot, {**start, dof: q}, margin=0.0, moving=moving) - baseline
            ),
            None,
        )
        if hit is None:
            return start, None
        contact = path[max(hit - 1, 0)]
        if abs(contact - start[dof]) > best_travel:
            best, best_contact, best_travel = start, contact, abs(contact - start[dof])
    return best, best_contact


def write_robot_usd(robot: Robot) -> tuple[Path, list[tuple[str, str]]]:
    """Author the robot to ``robots/xplus/derived`` and read it back; rebuilt every call."""
    from pxr import Gf, PhysxSchema, Sdf, Tf, Usd, UsdGeom, UsdPhysics, UsdShade

    path = robot_usd_path(robot)
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.FindOrOpen(str(path)) if path.exists() else Sdf.Layer.CreateNew(str(path))
    layer.Clear()
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, ROBOT_ROOT).GetPrim()
    stage.SetDefaultPrim(root)

    def material(name: str, friction: tuple[float, float]):
        shade = UsdShade.Material.Define(stage, f"{ROBOT_ROOT}/PhysicsMaterials/{name}")
        api = UsdPhysics.MaterialAPI.Apply(shade.GetPrim())
        api.CreateStaticFrictionAttr().Set(friction[0])
        api.CreateDynamicFrictionAttr().Set(friction[1])
        api.CreateRestitutionAttr().Set(0.0)
        return shade

    # ASSUMED: rubber tyre on a hard floor; the caster balls frictionless (min-combined to zero).
    rubber = material("rubber", (0.9, 0.8))
    caster = material("caster", (0.0, 0.0))
    PhysxSchema.PhysxMaterialAPI.Apply(caster.GetPrim()).CreateFrictionCombineModeAttr().Set("min")

    def place(xformable, pose: np.ndarray, scale=None) -> None:
        xformable.AddTranslateOp().Set(Gf.Vec3d(*(float(v) for v in pose[:3, 3])))
        w, x, y, z = _quat(pose)
        xformable.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
        if scale is not None:
            xformable.AddScaleOp().Set(Gf.Vec3f(*(float(v) for v in scale)))

    def bind(prim, shade) -> None:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(shade, UsdShade.Tokens.weakerThanDescendants, "physics")

    poses = robot.poses({})
    for body in robot.bodies.values():
        xform = UsdGeom.Xform.Define(stage, f"{ROBOT_ROOT}/{body.name}")
        place(xform, poses[body.name])
        prim = xform.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        if body.name == "chassis":
            # The root link of the floating base; on /xplus PhysX picked the carriage instead.
            UsdPhysics.ArticulationRootAPI.Apply(prim)
            articulation = PhysxSchema.PhysxArticulationAPI.Apply(prim)
            articulation.CreateEnabledSelfCollisionsAttr().Set(True)
            articulation.CreateSolverPositionIterationCountAttr().Set(32)
            articulation.CreateSolverVelocityIterationCountAttr().Set(4)
            articulation.CreateSleepThresholdAttr().Set(0.0)
            articulation.CreateStabilizationThresholdAttr().Set(0.0)
        total = combine(body.link.masses)
        moments, axes = principal(total)
        mass = UsdPhysics.MassAPI.Apply(prim)
        mass.CreateMassAttr().Set(float(total.mass))
        mass.CreateCenterOfMassAttr().Set(Gf.Vec3f(*(float(v) for v in total.com)))
        mass.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*(float(max(v, 1e-9)) for v in moments)))
        w, x, y, z = _quat(np.pad(axes, ((0, 1), (0, 1))))
        mass.CreatePrincipalAxesAttr().Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
        for index, box in enumerate(body.link.boxes):
            cube = UsdGeom.Cube.Define(stage, f"{ROBOT_ROOT}/{body.name}/{Tf.MakeValidIdentifier(box.name)}_{index}")
            cube.CreateSizeAttr().Set(1.0)
            cube.CreateDisplayColorAttr().Set([Gf.Vec3f(*box.color)])
            place(cube, box.pose, box.size)
            if body.link.collides:
                UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        if body.wheel is not None:
            radius, width = body.wheel
            tyre = UsdGeom.Cylinder.Define(stage, f"{ROBOT_ROOT}/{body.name}/tyre")
            tyre.CreateAxisAttr().Set(UsdGeom.Tokens.z)
            tyre.CreateRadiusAttr().Set(radius)
            tyre.CreateHeightAttr().Set(width)
            tyre.CreateDisplayColorAttr().Set([Gf.Vec3f(*RUBBER)])
            UsdPhysics.CollisionAPI.Apply(tyre.GetPrim())
            bind(tyre.GetPrim(), rubber)
            hub = UsdGeom.Cylinder.Define(stage, f"{ROBOT_ROOT}/{body.name}/hub")
            hub.CreateAxisAttr().Set(UsdGeom.Tokens.z)
            hub.CreateRadiusAttr().Set(radius * 0.55)
            hub.CreateHeightAttr().Set(width * 1.02)
            hub.CreateDisplayColorAttr().Set([Gf.Vec3f(*ALUMINIUM)])
        if body.ball is not None:
            ball = UsdGeom.Sphere.Define(stage, f"{ROBOT_ROOT}/{body.name}/ball")
            ball.CreateRadiusAttr().Set(body.ball)
            ball.CreateDisplayColorAttr().Set([Gf.Vec3f(*DARK)])
            UsdPhysics.CollisionAPI.Apply(ball.GetPrim())
            bind(ball.GetPrim(), caster)

    UsdGeom.Scope.Define(stage, f"{ROBOT_ROOT}/joints")
    for joint in robot.joints:
        joint_path = f"{ROBOT_ROOT}/joints/{joint.name}"
        if joint.kind == "fixed":
            usd_joint = UsdPhysics.FixedJoint.Define(stage, joint_path)
        elif joint.kind in LINEAR:
            usd_joint = UsdPhysics.PrismaticJoint.Define(stage, joint_path)
            usd_joint.CreateAxisAttr().Set(UsdPhysics.Tokens.z)
            usd_joint.CreateLowerLimitAttr().Set(joint.lower)
            usd_joint.CreateUpperLimitAttr().Set(joint.upper)
        else:
            usd_joint = UsdPhysics.RevoluteJoint.Define(stage, joint_path)
            usd_joint.CreateAxisAttr().Set(UsdPhysics.Tokens.z)
            if joint.kind == "revolute":
                # USD revolute limits are in degrees.
                usd_joint.CreateLowerLimitAttr().Set(math.degrees(joint.lower))
                usd_joint.CreateUpperLimitAttr().Set(math.degrees(joint.upper))
        usd_joint.CreateBody0Rel().SetTargets([f"{ROBOT_ROOT}/{joint.parent}"])
        usd_joint.CreateBody1Rel().SetTargets([f"{ROBOT_ROOT}/{joint.child}"])
        usd_joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*(float(v) for v in joint.origin[:3, 3])))
        w, x, y, z = _quat(joint.origin)
        usd_joint.CreateLocalRot0Attr().Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
        usd_joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        usd_joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
        if joint.kind == "fixed":
            continue
        # USD angular gains are per degree; linear ones per metre.
        per = 1.0 if joint.kind in LINEAR else math.pi / 180.0
        drive = UsdPhysics.DriveAPI.Apply(usd_joint.GetPrim(), "linear" if joint.kind in LINEAR else "angular")
        drive.CreateTypeAttr().Set("force")
        drive.CreateStiffnessAttr().Set(joint.stiffness * per)
        drive.CreateDampingAttr().Set(joint.damping * per)
        drive.CreateMaxForceAttr().Set(joint.max_force)
        drive.CreateTargetPositionAttr().Set(joint.target / per)
        drive.CreateTargetVelocityAttr().Set(0.0)

    # Boxes that interpenetrate by construction, at q = 0 or at ready: approximation artefacts.
    filtered = sorted(overlapping_pairs(robot, {}) | overlapping_pairs(robot, robot.ready()))
    for name_a, name_b in filtered:
        prim = stage.GetPrimAtPath(f"{ROBOT_ROOT}/{name_a}")
        UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().AddTarget(f"{ROBOT_ROOT}/{name_b}")

    layer.Save()
    _verify(path, robot)
    return path, filtered


def _verify(path: Path, robot: Robot) -> None:
    """Read the articulation back off the composed file, not off the code that wrote it."""
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(path))
    roots = [str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if roots != [f"{ROBOT_ROOT}/chassis"]:
        raise RuntimeError(f"{path}: ArticulationRootAPI composes on {roots}, not only the chassis")
    authored = sum(
        float(UsdPhysics.MassAPI(p).GetMassAttr().Get()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)
    )
    if abs(authored - robot.mass()) > 1e-4:
        raise RuntimeError(f"{path}: bodies sum to {authored:.5f} kg, the model to {robot.mass():.5f}")
    for joint in robot.dofs:
        prim = stage.GetPrimAtPath(f"{ROBOT_ROOT}/joints/{joint.name}")
        if joint.kind == "revolute":
            low = UsdPhysics.RevoluteJoint(prim).GetLowerLimitAttr().Get()
            if abs(low - math.degrees(joint.lower)) > 1e-3:
                raise RuntimeError(f"{path}: {joint.name} lower limit {low} deg, the model {math.degrees(joint.lower)}")
        kind = "linear" if joint.kind in LINEAR else "angular"
        if not prim.HasAPI(UsdPhysics.DriveAPI, kind):
            raise RuntimeError(f"{path}: {joint.name} has no {kind} drive")
    collisions = stage.GetPrimAtPath(roots[0]).GetAttribute("physxArticulation:enabledSelfCollisions")
    if not collisions or collisions.Get() is not True:
        raise RuntimeError(f"{path}: self-collisions compose as {collisions.Get()}, not on")
