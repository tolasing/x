"""One SO-101 Plus arm as links, joints, masses and boxes, in either geometry:
``so101`` (the pinned SO-101 URDF's kinematics, limits and printed parts) or ``spec`` (the spec's own model)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from xplus.servos import ARM_JOINTS, Config, Servo, servo_for
from xplus.so101 import SERVO_LINK, TCP_JOINT, ensure_so101_urdf, read_urdf

GEOMETRIES = ("so101", "spec")
GRAVITY = 9.81

# ASSUMED: each URDF link's inertial lumps one stock STS3215 (55 g) with its printed parts; the
# URDF does not say. Swapping a servo adds (new - 55 g) where the STS3215 sat. Measured off the
# pinned upstream STLs (sts3215_03a_v1.stl sha256 a37c871f..., _no_horn_ 75ef3781...): their
# bounding box is centred 0.4 mm from the mesh origin, so a visual's origin IS the servo's centre.
ASSUMED_URDF_SERVO_MASS_KG = 0.055
# ASSUMED: the empty hand. A link PhysX can carry needs mass; 1 g is subtracted back out exactly.
ASSUMED_EMPTY_PAYLOAD_KG = 0.001
# Printed links are drawn as bars this thick, stopped short of each joint so neighbours do not
# interpenetrate. Looks only: every printed mass comes from the URDF or the spec, not from a bar.
ASSUMED_BAR_SECTION_M = (0.022, 0.022)
ASSUMED_BAR_END_GAP_M = 0.012

PRINTED_COLOR = (1.0, 0.82, 0.12)  # the URDF's "3d_printed"
PAYLOAD_COLOR = (0.85, 0.15, 0.12)

# The spec's model (section 7, "Model assumptions"): J2 to elbow 0.15 m, elbow to wrist 0.15 m,
# wrist to TCP 0.10 m; printed parts 60 / 50 / 25 / 60 g. The spec places nothing beyond the wrist,
# so these spots are ASSUMED, chosen so the model reproduces the spec's own three hand checks
# exactly: J2 holds 11.4 kg*cm of arm, and holding 500 g J3 needs 13.0 and J4 5.8 kg*cm.
SPEC_UPPER_M, SPEC_FOREARM_M, SPEC_HAND_M = 0.15, 0.15, 0.10
SPEC_PRINTED_KG = {"upper_arm": 0.060, "lower_arm": 0.050, "wrist": 0.025, "gripper": 0.048, "jaw": 0.012}
ASSUMED_SPEC_ROLL_FROM_WRIST_M = 0.025  # wrist printed part and the J5 servo sit here
ASSUMED_SPEC_GRIPPER_SERVO_M = 0.050  # from the wrist joint
ASSUMED_SPEC_GRIPPER_PRINTED_M = 0.060
ASSUMED_SPEC_JAW_PIVOT_M = 0.045
# The spec's sweep ranges (section 7), used as the spec geometry's limits.
SPEC_LIMITS_DEG = {"shoulder_lift": (-10.0, 100.0), "elbow_flex": (-150.0, 150.0), "wrist_flex": (-100.0, 100.0)}

# The URDF's long names, shortened; each is prefixed with the arm's side on the robot.
LINK_NAMES = {
    "base_link": "base",
    "shoulder_link": "shoulder",
    "upper_arm_link": "upper_arm",
    "lower_arm_link": "lower_arm",
    "wrist_link": "wrist",
    "gripper_link": "gripper",
    "moving_jaw_so101_v1_link": "jaw",
}
PAYLOAD_LINK = "payload"


@dataclass(frozen=True)
class Box:
    name: str
    pose: np.ndarray  # 4x4, centre and orientation in the link frame
    size: tuple[float, float, float]
    color: tuple[float, float, float]


@dataclass(frozen=True)
class MassItem:
    mass: float
    com: np.ndarray
    inertia: np.ndarray  # 3x3 about its own COM, in the link frame


@dataclass
class Link:
    name: str
    masses: list[MassItem] = field(default_factory=list)
    boxes: list[Box] = field(default_factory=list)
    collides: bool = True


@dataclass(frozen=True)
class Joint:
    name: str
    kind: str  # "revolute" or "fixed"; a revolute turns about its frame's +z
    parent: str
    child: str
    origin: np.ndarray  # 4x4, the joint (= child) frame in the parent frame at q = 0
    lower: float = 0.0
    upper: float = 0.0


@dataclass
class Arm:
    geometry: str
    config: Config
    links: dict[str, Link]
    joints: list[Joint]  # parent before child
    ready: dict[str, float]
    # Upper arm, forearm and hand straight out, level with J2: the spec's worst case.
    extended: dict[str, float]

    def joint(self, name: str) -> Joint:
        return next(j for j in self.joints if j.name == name)

    def mass(self) -> float:
        return sum(item.mass for link in self.links.values() for item in link.masses)

    def poses(self, q: dict[str, float]) -> dict[str, np.ndarray]:
        """Every link frame in the arm-base frame."""
        poses = {"base": np.eye(4)}
        for joint in self.joints:
            pose = poses[joint.parent] @ joint.origin
            if joint.kind == "revolute":
                pose = pose @ rotation_z(q.get(joint.name, 0.0))
            poses[joint.child] = pose
        return poses

    def holding_torques(self, q: dict[str, float], payload_kg: float) -> dict[str, float]:
        """Torque (N*m) each revolute joint needs to hold the arm still against gravity, by hand:
        the same quantity PhysX reports as gravity compensation, so the two can be compared."""
        poses = self.poses(q)
        weights = []
        for name, link in self.links.items():
            for item in link.masses:
                mass = payload_kg if name == PAYLOAD_LINK else item.mass
                weights.append((name, mass, (poses[name] @ np.append(item.com, 1.0))[:3]))
        torques = {}
        for joint in self.joints:
            if joint.kind != "revolute":
                continue
            frame = poses[joint.child]
            axis, pivot = frame[:3, 2], frame[:3, 3]
            distal = self.subtree(joint.child)
            moment = sum(
                (
                    np.cross(point - pivot, np.array([0.0, 0.0, -mass * GRAVITY]))
                    for name, mass, point in weights
                    if name in distal
                ),
                np.zeros(3),
            )
            torques[joint.name] = -float(axis @ moment)
        return torques

    def subtree(self, link: str) -> set[str]:
        names = {link}
        for joint in self.joints:
            if joint.parent in names:
                names.add(joint.child)
        return names


def rotation_z(angle: float) -> np.ndarray:
    matrix = np.eye(4)
    c, s = math.cos(angle), math.sin(angle)
    matrix[:2, :2] = [[c, -s], [s, c]]
    return matrix


def rotation(axis: str, angle: float) -> np.ndarray:
    matrix = np.eye(4)
    c, s = math.cos(angle), math.sin(angle)
    i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    matrix[i, i], matrix[i, j], matrix[j, i], matrix[j, j] = c, -s, s, c
    return matrix


def translation(x: float, y: float, z: float) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, 3] = (x, y, z)
    return matrix


def box_inertia(mass: float, size, pose: np.ndarray) -> np.ndarray:
    a, b, c = size
    local = mass / 12.0 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])
    rot = pose[:3, :3]
    return rot @ local @ rot.T


def box_mass(mass: float, pose: np.ndarray, size) -> MassItem:
    return MassItem(mass, pose[:3, 3].copy(), box_inertia(mass, size, pose))


def combine(items: list[MassItem]) -> MassItem:
    """One body's mass, COM and inertia about that COM, from its parts (parallel-axis theorem)."""
    mass = sum(item.mass for item in items)
    com = sum((item.mass * item.com for item in items), np.zeros(3)) / mass
    inertia = np.zeros((3, 3))
    for item in items:
        d = item.com - com
        inertia += item.inertia + item.mass * (float(d @ d) * np.eye(3) - np.outer(d, d))
    return MassItem(mass, com, inertia)


def bar(name: str, start: np.ndarray, end: np.ndarray, *, up: np.ndarray | None = None) -> Box | None:
    """A printed-part bar from ``start`` to ``end`` (link frame), cut short of both joints."""
    span = end - start
    length = float(np.linalg.norm(span)) - 2.0 * ASSUMED_BAR_END_GAP_M
    if length <= 0.0:
        return None
    x = span / np.linalg.norm(span)
    helper = np.array([0.0, 0.0, 1.0]) if up is None else up
    if abs(float(helper @ x)) > 0.9:
        helper = np.array([0.0, 1.0, 0.0])
    y = np.cross(helper, x)
    y /= np.linalg.norm(y)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([x, y, np.cross(x, y)])
    pose[:3, 3] = (start + end) / 2.0
    return Box(name, pose, (length, *ASSUMED_BAR_SECTION_M), PRINTED_COLOR)


def _add_bar(link: Link, name: str, start: np.ndarray, end: np.ndarray, **kwargs) -> None:
    box = bar(name, start, end, **kwargs)
    if box is not None:
        link.boxes.append(box)


def _servo_items(servo: Servo, pose: np.ndarray, *, already_kg: float) -> tuple[list[MassItem], Box]:
    """The servo's box, and the mass to add for it on top of ``already_kg`` already in the link."""
    extra = servo.mass_kg - already_kg
    if extra < -1e-9:
        raise ValueError(f"{servo.name} ({servo.mass_kg} kg) is lighter than the {already_kg} kg it replaces")
    items = [box_mass(extra, pose, servo.size_m)] if extra > 1e-9 else []
    return items, Box(f"servo_{servo.name}", pose, servo.size_m, servo.color)


def build_arm(geometry: str, config: Config) -> Arm:
    if geometry == "so101":
        return _so101_arm(config)
    if geometry == "spec":
        return _spec_arm(config)
    raise ValueError(f"unknown geometry {geometry!r}; expected one of {GEOMETRIES}")


def _so101_arm(config: Config) -> Arm:
    urdf_joints, urdf_links = read_urdf(ensure_so101_urdf())
    links = {}
    for urdf_name, name in LINK_NAMES.items():
        source = urdf_links[urdf_name]
        link = Link(name, [MassItem(source.mass, source.com, source.inertia)])
        if urdf_name in SERVO_LINK:
            items, box = _servo_items(
                servo_for(config, SERVO_LINK[urdf_name]), source.servo, already_kg=ASSUMED_URDF_SERVO_MASS_KG
            )
            link.masses += items
            link.boxes.append(box)
        links[name] = link

    joints = []
    for name in ARM_JOINTS:
        source = urdf_joints[name]
        if not np.allclose(source.axis, (0.0, 0.0, 1.0)):
            raise RuntimeError(f"{name}: URDF axis {source.axis}, the model expects +z")
        joints.append(
            Joint(
                name,
                "revolute",
                LINK_NAMES[source.parent],
                LINK_NAMES[source.child],
                source.origin,
                source.lower,
                source.upper,
            )
        )
    tcp = urdf_joints[TCP_JOINT]
    joints.append(Joint(PAYLOAD_LINK, "fixed", LINK_NAMES[tcp.parent], PAYLOAD_LINK, tcp.origin))
    joints = _chain_order(joints)

    # Printed parts as bars from each joint towards the next, at the height of the link's COM.
    links["base"].boxes.append(Box("plate", translation(0.012, 0.0, 0.006), (0.10, 0.07, 0.012), PRINTED_COLOR))
    urdf_name = {short: long for long, short in LINK_NAMES.items()}
    jaw_com = urdf_links["moving_jaw_so101_v1_link"].com
    for joint in joints:
        if joint.parent == "base" or joint.child == "jaw":
            continue
        if joint.kind == "fixed":
            # The fixed jaw: from the roll joint out to the TCP.
            start, end = np.zeros(3), joint.origin[:3, 3].copy()
        else:
            height = urdf_links[urdf_name[joint.parent]].com[2]
            start, end = np.array([0.0, 0.0, height]), np.array([*joint.origin[:2, 3], height])
        _add_bar(links[joint.parent], f"bar_to_{joint.child}", start, end)
    _add_bar(links["jaw"], "bar", np.array([0.0, 0.0, jaw_com[2]]), np.array([*(2.0 * jaw_com[:2]), jaw_com[2]]))
    links[PAYLOAD_LINK] = _payload_link()

    arm = Arm("so101", config, links, joints, ready={}, extended={})
    arm.extended = _find_extension(arm)
    return arm


def _spec_arm(config: Config) -> Arm:
    """SO-101's base and pan bracket (with the J2 servo), then the spec's planar chain from J2 on."""
    so101 = _so101_arm(config)
    links = {name: so101.links[name] for name in ("base", "shoulder")}
    pan = so101.joint("shoulder_pan")
    # J2 where the SO-101's is, but turned so that +z (its axis) is horizontal and q = 0 points the
    # arm straight forward, level: positive lifts it, as in the spec's -10..100 deg sweep.
    j2_in_base = (pan.origin @ so101.joint("shoulder_lift").origin)[:3, 3]
    wanted = translation(*j2_in_base) @ rotation("x", math.pi / 2.0)
    j2 = np.linalg.inv(pan.origin) @ wanted

    def limits(name: str) -> tuple[float, float]:
        if name in SPEC_LIMITS_DEG:
            return tuple(math.radians(v) for v in SPEC_LIMITS_DEG[name])
        joint = so101.joint(name)
        return joint.lower, joint.upper

    roll = translation(ASSUMED_SPEC_ROLL_FROM_WRIST_M, 0.0, 0.0) @ rotation("y", math.pi / 2.0)
    # In the gripper frame +z runs along the arm, out from the roll joint.
    along = SPEC_HAND_M - ASSUMED_SPEC_ROLL_FROM_WRIST_M
    # The jaw's pivot frame: +x out along the arm, so opening (+q) swings it away from the fixed jaw.
    jaw = translation(0.0, 0.012, ASSUMED_SPEC_JAW_PIVOT_M - ASSUMED_SPEC_ROLL_FROM_WRIST_M) @ rotation(
        "y", -math.pi / 2.0
    )
    joints = [
        pan,
        Joint("shoulder_lift", "revolute", "shoulder", "upper_arm", j2, *limits("shoulder_lift")),
        Joint(
            "elbow_flex", "revolute", "upper_arm", "lower_arm", translation(SPEC_UPPER_M, 0, 0), *limits("elbow_flex")
        ),
        Joint("wrist_flex", "revolute", "lower_arm", "wrist", translation(SPEC_FOREARM_M, 0, 0), *limits("wrist_flex")),
        Joint("wrist_roll", "revolute", "wrist", "gripper", roll, *limits("wrist_roll")),
        Joint("gripper", "revolute", "gripper", "jaw", jaw, *limits("gripper")),
        Joint(PAYLOAD_LINK, "fixed", "gripper", PAYLOAD_LINK, translation(0.0, 0.0, along)),
    ]

    def servo_at(joint: str, pose: np.ndarray) -> tuple[list[MassItem], Box]:
        # The spec counts each servo's whole mass at its joint.
        return _servo_items(servo_for(config, joint), pose, already_kg=0.0)

    def printed(name: str, centre: np.ndarray, size) -> MassItem:
        return box_mass(SPEC_PRINTED_KG[name], translation(*centre), size)

    section = ASSUMED_BAR_SECTION_M
    upper = Link("upper_arm", [printed("upper_arm", np.array([SPEC_UPPER_M / 2, 0, 0]), (SPEC_UPPER_M, *section))])
    items, box = servo_at("elbow_flex", translation(SPEC_UPPER_M, 0, 0))
    upper.masses += items
    upper.boxes += [box, bar("bar", np.zeros(3), np.array([SPEC_UPPER_M, 0, 0]))]

    forearm = Link(
        "lower_arm", [printed("lower_arm", np.array([SPEC_FOREARM_M / 2, 0, 0]), (SPEC_FOREARM_M, *section))]
    )
    items, box = servo_at("wrist_flex", translation(SPEC_FOREARM_M, 0, 0))
    forearm.masses += items
    forearm.boxes += [box, bar("bar", np.zeros(3), np.array([SPEC_FOREARM_M, 0, 0]))]

    # The J5 servo's shaft runs along the arm: its box is turned so "tall" lies along x.
    wrist = Link("wrist", [printed("wrist", np.array([ASSUMED_SPEC_ROLL_FROM_WRIST_M, 0, 0]), (0.03, *section))])
    items, box = servo_at("wrist_roll", translation(ASSUMED_SPEC_ROLL_FROM_WRIST_M, 0, 0) @ rotation("y", math.pi / 2))
    wrist.masses += items
    wrist.boxes.append(box)

    gripper_servo_z = ASSUMED_SPEC_GRIPPER_SERVO_M - ASSUMED_SPEC_ROLL_FROM_WRIST_M
    printed_z = ASSUMED_SPEC_GRIPPER_PRINTED_M - ASSUMED_SPEC_ROLL_FROM_WRIST_M
    gripper = Link("gripper", [printed("gripper", np.array([0, 0, printed_z]), (0.03, 0.02, 0.05))])
    items, box = servo_at("gripper", translation(0, 0, gripper_servo_z) @ rotation("x", math.pi / 2))
    gripper.masses += items
    gripper.boxes += [
        box,
        bar("fixed_jaw", np.array([0, -0.01, 0]), np.array([0, -0.01, along]), up=np.array([1.0, 0, 0])),
    ]

    # The jaw's COM sits on the arm's axis past its pivot, so at q = 0 it adds exactly at 0.36 m.
    jaw_com = np.array([ASSUMED_SPEC_GRIPPER_PRINTED_M - ASSUMED_SPEC_JAW_PIVOT_M, -0.012, 0.0])
    moving = Link("jaw", [box_mass(SPEC_PRINTED_KG["jaw"], translation(*jaw_com), (0.04, 0.012, 0.02))])
    moving.boxes.append(Box("bar", translation(0.027, -0.012, 0.0), (0.042, 0.012, 0.016), PRINTED_COLOR))

    links.update({link.name: link for link in (upper, forearm, wrist, gripper, moving)})
    links[PAYLOAD_LINK] = _payload_link()
    straight = {"shoulder_lift": 0.0, "elbow_flex": 0.0, "wrist_flex": 0.0}
    # Upper arm up, forearm and hand forward: the SO-101's own zero pose, in the spec's angles.
    ready = {"shoulder_lift": math.pi / 2.0, "elbow_flex": -math.pi / 2.0}
    return Arm("spec", config, links, joints, ready=ready, extended=straight)


def _payload_link() -> Link:
    # A point mass at the TCP. No collider: it is what the jaws hold, not something they meet.
    sphere = 0.035
    link = Link(PAYLOAD_LINK, [MassItem(ASSUMED_EMPTY_PAYLOAD_KG, np.zeros(3), np.eye(3) * 1e-8)], collides=False)
    link.boxes.append(Box("load", np.eye(4), (sphere, sphere, sphere), PAYLOAD_COLOR))
    return link


def _chain_order(joints: list[Joint]) -> list[Joint]:
    ordered, known = [], {"base"}
    pending = list(joints)
    while pending:
        ready = [j for j in pending if j.parent in known]
        if not ready:
            raise RuntimeError(f"joints {[j.name for j in pending]} do not hang off the arm base")
        for joint in ready:
            ordered.append(joint)
            known.add(joint.child)
            pending.remove(joint)
    return ordered


def _find_extension(arm: Arm) -> dict[str, float]:
    """The pose that puts J3, the wrist and the TCP level with J2 and straight out from it: solved
    on the URDF's own kinematics, because its zero is the SO-101 calibration pose, not a straight arm."""
    j2, j3, j4 = arm.joint("shoulder_lift"), arm.joint("elbow_flex"), arm.joint("wrist_flex")

    def residual(x: np.ndarray) -> np.ndarray:
        poses = arm.poses({"shoulder_lift": x[0], "elbow_flex": x[1], "wrist_flex": x[2]})
        pivot = poses[j2.child][:3, 3]
        return np.array(
            [
                poses[j3.child][2, 3] - pivot[2],
                poses[j4.child][2, 3] - pivot[2],
                poses[PAYLOAD_LINK][2, 3] - pivot[2],
            ]
        )

    # Newton from a start in the right basin: upper arm tipped forward, elbow opened back.
    x = np.array([1.3, -1.3, 0.0])
    for _ in range(50):
        r = residual(x)
        if np.abs(r).max() < 1e-10:
            break
        jacobian = np.column_stack([(residual(x + step) - r) / 1e-7 for step in np.eye(3) * 1e-7])
        x = x - np.linalg.solve(jacobian, r)
    else:
        raise RuntimeError(f"no straight, level pose found for the SO-101 (residual {residual(x)})")
    pose = dict(zip(("shoulder_lift", "elbow_flex", "wrist_flex"), (float(v) for v in x)))
    for name, value in pose.items():
        joint = arm.joint(name)
        if not joint.lower <= value <= joint.upper:
            raise RuntimeError(f"the straight, level pose needs {name} = {value:.3f} rad, outside its limits")
    return pose
