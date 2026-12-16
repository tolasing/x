"""Kosha as one URDF and one USD articulation: the DIY base (SPEC §5-§9) carrying two AgileX PiPER-X arms.

    python -m kosha.robot                 # the URDF only (no Isaac needed)
    isaacpy scripts/kosha_build.py        # the URDF, then the USD (kosha/usd.py)

The base is built from boxes, cylinders and spheres at SPEC's sizes and masses; the arms are AgileX's URDF and
meshes (kosha/piper_x.py). The frame `base_link` sits on the floor under the midpoint of the drive axle: x forward,
y left, z up. Every figure here cites the SPEC section it comes from; sim-only guesses are named ASSUMED_*.
"""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from kosha import piper_x
from kosha.piper_x import DERIVED_DIR

SIDES = ("left", "right")  # left at +y
SIDE_SIGN = {"left": 1.0, "right": -1.0}
URDF_PATH = DERIVED_DIR / "kosha.urdf"
USD_DIR = DERIVED_DIR / "usd"
USD_MARKER = USD_DIR / "usd_path.txt"  # Isaac Lab's importer names and lays out the USD itself

# ---------------------------------------------------------------------------------------- §5 chassis and drive
FRAME_LENGTH_M = 0.64  # 4040 frame, outer (§5.1)
FRAME_WIDTH_M = 0.42
DECK_BOTTOM_Z_M = 0.140  # underside of the lower deck = ground clearance; the casters bolt under it (§5.1)
DECK_TOP_Z_M = 0.405  # top of the upper deck (§5.1)
WHEEL_RADIUS_M = 0.099  # ZLTECH ZLLG80-ASM250-4096, 198 mm OD (§5.2)
ASSUMED_WHEEL_WIDTH_M = 0.05
WHEEL_Y_M = 0.25  # tread centre: track 0.50 m, overall width 0.55 m (§5.1)
ASSUMED_WHEEL_MASS_KG = 4.5  # hub motor with tyre
WHEEL_RATED_NM = 6.0  # (§5.2)
WHEEL_PEAK_NM = 18.0
WHEEL_RATED_RPM = 160.0
WHEEL_MAX_RPM = 205.0
ENCODER_COUNTS_PER_REV = 4096  # ZLTECH's "4096 lines", taken as counts per rev: the coarser reading (§5.2)
# Sprung trailing arms, modelled as a vertical slide per wheel (§5.3). q = 0 is the wheel on a flat floor with the
# chassis level on its casters; +q moves the wheel up into the frame.
SUSPENSION_K_N_PER_M = 5000.0  # wheel rate (§5.3)
SUSPENSION_PRELOAD_N = 150.0  # per wheel at q = 0 (§5.3)
SUSPENSION_TRAVEL_M = (-0.025, 0.020)  # droop, bump (§5.3)
ASSUMED_SUSPENSION_DAMPING_N_S_PER_M = 90.0  # zeta ~0.3 on the wheel mass; see robot.py _author_physics
ASSUMED_CARRIER_MASS_KG = 0.6  # the moving half of the trailing arm and shock
CASTER_X_M = 0.26  # swivel axes (§5.1)
CASTER_Y_M = 0.15
CASTER_RADIUS_M = 0.0508  # 4 in polyurethane wheel; frictionless balls in the sim (§5.1)
CASTER_WIDTH_M = 0.0508  # 2 in tread (§5.1)
# How a caster is drawn: top plate under the lower deck, swivel, fork, and the wheel trailing the swivel axis as it
# does driving forward. Drawn only: the sim's caster is still the frictionless ball under the swivel axis, which
# neither swivels nor rolls, so the drawn wheel touches the floor ASSUMED_CASTER_TRAIL_M behind where the ball does.
ASSUMED_CASTER_TRAIL_M = 0.035  # swivel offset, as on common 4 in casters
ASSUMED_CASTER_PLATE_M = (0.10, 0.09, 0.006)  # top plate
ASSUMED_RUBBER_FRICTION = (0.9, 0.8)  # tyre, static/dynamic

# ---------------------------------------------------------------------------------------- §8 mast and arm mount
MAST_X_M = -0.10  # 4040 mast centre (§8.1)
MAST_TOP_Z_M = 1.25
MAST_SECTION_M = 0.04
POST_SECTION_M = 0.02  # 20x20 post from the mast top to the head plate (§7.1)
HEAD_PLATE_Z_M = 1.42  # underside of the head plate (§7.1)
HEAD_PLATE_X_M = (-0.13, 0.09)
HEAD_PLATE_Y_M = 0.07  # half width
# Default height; the clamp slides 0.60-1.00 m (§8.1). At 0.78 the stowed elbows rose into the lidar's cone behind
# the shoulders (link3 50.7 deg below it, the cone reaching 52): kosha_sensor_check measured 4.0% of the lidar's
# rays on the robot and its floor ring pushed out to 1.25 m behind them. At 0.70 they sit 55 deg below it.
SHOULDER_PLATE_TOP_Z_M = 0.70
SHOULDER_PLATE_X_M = (-0.08, 0.08)
SHOULDER_PLATE_HALF_WIDTH_M = 0.27
ARM_BASE_X_M = 0.0  # arm base centres: above the drive axle, 0.40 m apart (§8.1)
ARM_BASE_Y_M = 0.20
ASSUMED_GRASP_Z_M = 0.12  # grasp point on gripper_base's approach axis, 18 mm inside the fingertips (0.138)

# ---------------------------------------------------------------------------------------- §7 sensors
# Each is (x, y, z, roll, pitch, yaw) in base_link, rad. Camera frames look along +x with +z up ("world"
# convention); the optical frames ROS wants are derived from these by the recorder.
DEG = math.pi / 180.0
SENSOR_FRAMES = {
    # Livox Mid-360, upside down under the head plate: its -7..+52 deg field becomes -52..+7 (§7.2). At x 0.02 the
    # post behind it took 3.15% of its rays (kosha_sensor_check); at the plate's front edge it is 3 cm further off.
    "lidar_link": (0.05, 0.0, 1.384, math.pi, 0.0, 0.0),
    # Orbbec Gemini 335L on the plate's front edge, pitched 25 deg down (§7.3)
    "cam_front_link": (0.085, 0.0, 1.445, 0.0, 25.0 * DEG, 0.0),
    # Three global-shutter USB cameras, 15 deg down (§7.4)
    "cam_left_link": (-0.02, 0.075, 1.445, 0.0, 15.0 * DEG, 90.0 * DEG),
    "cam_right_link": (-0.02, -0.075, 1.445, 0.0, 15.0 * DEG, -90.0 * DEG),
    "cam_rear_link": (-0.135, 0.0, 1.445, 0.0, 15.0 * DEG, 180.0 * DEG),
    # Xsens MTi-3 on the lower deck at the drive-axle midpoint, the turning centre (§7.5)
    "imu_link": (0.0, 0.0, DECK_BOTTOM_Z_M + 0.01, 0.0, 0.0, 0.0),
}

# ---------------------------------------------------------------------------------------- §9 mass items
# (name, kg, size xyz, centre xyz). Lumped into base_link's one inertial; each is a solid box.
CHASSIS_ITEMS = [
    ("deck_lower", 3.63, (0.64, 0.42, 0.005), (0.0, 0.0, 0.1425)),  # 5 mm aluminium
    ("frame_lower", 3.40, (0.64, 0.42, 0.04), (0.0, 0.0, 0.165)),  # 2.24 m of 4040 at 1.5 kg/m
    ("frame_posts", 1.30, (0.64, 0.42, 0.217), (0.0, 0.0, 0.2935)),  # 4 corner posts
    ("deck_upper", 2.18, (0.64, 0.42, 0.003), (0.0, 0.0, 0.4035)),  # 3 mm aluminium
    ("battery", 11.0, (0.172, 0.33, 0.215), (-0.214, 0.0, 0.2525)),  # 24 V 50 Ah LiFePO4, across the rear (§6)
    ("thor", 1.60, (0.112, 0.243, 0.057), (0.20, 0.0, 0.1735)),  # Jetson AGX Thor dev kit (§4)
    ("power", 4.00, (0.15, 0.30, 0.10), (0.03, 0.0, 0.195)),  # ZLAC8015D, 3x DDR-240B-24, contactor, fuses (§6)
    ("suspension_mounts", 1.00, (0.30, 0.42, 0.05), (0.0, 0.0, 0.16)),  # pivots and shock towers
    ("casters", 2.80, (0.52, 0.30, 0.10), (0.0, 0.0, 0.07)),  # 4x 0.7 kg
    ("wiring", 1.50, (0.60, 0.40, 0.25), (0.0, 0.0, 0.27)),
    ("top_deck_items", 0.60, (0.12, 0.30, 0.06), (-0.25, 0.0, 0.435)),  # e-stop, router, USB hub
    ("mast", 1.65, (0.04, 0.04, 1.105), (MAST_X_M, 0.0, 0.6975)),  # 4040, 0.145-1.25 m
    ("braces", 0.90, (0.20, 0.30, 0.30), (-0.16, 0.0, 0.56)),  # two diagonal 4040 braces to the rear frame
    ("post", 0.10, (0.02, 0.02, 0.17), (MAST_X_M, 0.0, 1.335)),
    ("head", 1.05, (0.22, 0.14, 0.10), (-0.02, 0.0, 1.41)),  # plate, Mid-360, Gemini 335L, 3 cameras (§7)
    ("shoulder_plate", 1.80, (0.16, 0.54, 0.03), (0.0, 0.0, SHOULDER_PLATE_TOP_Z_M - 0.005)),  # plate + clamps (§8)
]

# Collision and visual boxes of base_link: (name, size, centre).
CHASSIS_BOXES = [
    (
        "bay",
        (FRAME_LENGTH_M, FRAME_WIDTH_M, DECK_TOP_Z_M - DECK_BOTTOM_Z_M),
        (0.0, 0.0, (DECK_TOP_Z_M + DECK_BOTTOM_Z_M) / 2),
    ),
    (
        "mast",
        (MAST_SECTION_M, MAST_SECTION_M, MAST_TOP_Z_M - DECK_TOP_Z_M),
        (MAST_X_M, 0.0, (MAST_TOP_Z_M + DECK_TOP_Z_M) / 2),
    ),
    (
        "post",
        (POST_SECTION_M, POST_SECTION_M, HEAD_PLATE_Z_M - MAST_TOP_Z_M),
        (MAST_X_M, 0.0, (HEAD_PLATE_Z_M + MAST_TOP_Z_M) / 2),
    ),
    (
        "head_plate",
        (HEAD_PLATE_X_M[1] - HEAD_PLATE_X_M[0], 2 * HEAD_PLATE_Y_M, 0.006),
        (sum(HEAD_PLATE_X_M) / 2, 0.0, HEAD_PLATE_Z_M + 0.003),
    ),
    (
        "shoulder_plate",
        (SHOULDER_PLATE_X_M[1] - SHOULDER_PLATE_X_M[0], 2 * SHOULDER_PLATE_HALF_WIDTH_M, 0.006),
        (sum(SHOULDER_PLATE_X_M) / 2, 0.0, SHOULDER_PLATE_TOP_Z_M - 0.003),
    ),
    # two braces, drawn as one box per side from the mast down to the rear cross member
    ("brace_left", (0.24, 0.04, 0.04), (-0.21, 0.05, 0.52)),
    ("brace_right", (0.24, 0.04, 0.04), (-0.21, -0.05, 0.52)),
]
BRACE_PITCH_RAD = -50.0 * DEG  # the braces rise towards the mast
# Sensor bodies: visual only, so the rays and cameras never start inside a collider.
SENSOR_VISUALS = {
    "lidar_link": ("cylinder", (0.0325, 0.06), (0.0, 0.0, -0.006)),  # 65 mm Mid-360, base against the plate
    "cam_front_link": ("box", (0.026, 0.124, 0.029), (0.0, 0.0, 0.0)),
    "cam_left_link": ("box", (0.02, 0.04, 0.04), (0.0, 0.0, 0.0)),
    "cam_right_link": ("box", (0.02, 0.04, 0.04), (0.0, 0.0, 0.0)),
    "cam_rear_link": ("box", (0.02, 0.04, 0.04), (0.0, 0.0, 0.0)),
}

ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]
FINGER_JOINTS = ["gripper_joint1", "gripper_joint2"]  # each one finger's travel [m]; the gap is joint1 - joint2

# Joint drives, authored into the USD (§3, §5). Angular gains per radian here; USD wants them per degree.
ASSUMED_ARM_GAINS = {  # stiffness N m/rad, damping N m s/rad, max torque N m
    "joint1": (400.0, 20.0, 30.0),
    "joint2": (400.0, 20.0, 30.0),
    "joint3": (400.0, 20.0, 30.0),
    "joint4": (100.0, 5.0, 10.0),
    "joint5": (100.0, 5.0, 10.0),
    "joint6": (100.0, 5.0, 10.0),
}
FINGER_GAINS = (2000.0, 50.0, 40.0)  # N/m, N s/m, N: AgileX's gripper is rated 40 N (§3)
ASSUMED_WHEEL_SPEED_GAIN = 40.0  # N m per rad/s of velocity error; the torque clamps at WHEEL_PEAK_NM

# Poses [rad], joint1..joint6, measured with kosha/ik.py (SPEC §8.2).
# stow: AgileX's zero, the arm folded back over itself (upper arm back, forearm forward, gripper ahead at
#   0.93 m), inside the footprint and under the lidar's cone.
# ready: grasp 0.30 m ahead of the arm base and 0.05 m above it, approach 45 deg down (IK, 0.0 mm).
POSES_DEG = {
    "stow": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "ready": [0.0, 68.4, -16.5, -2.0, 0.0, 0.0],
}
POSES = {name: [v * DEG for v in q] for name, q in POSES_DEG.items()}
FINGER_OPEN_M = 0.035  # each finger; 70 mm gap


# ---------------------------------------------------------------------------------------- URDF
@dataclass
class Inertial:
    mass: float
    com: np.ndarray
    inertia: np.ndarray  # 3x3 about the CoM, link axes

    @staticmethod
    def boxes(items) -> Inertial:
        mass = sum(m for _, m, _, _ in items)
        com = sum(m * np.asarray(c, float) for _, m, _, c in items) / mass
        inertia = np.zeros((3, 3))
        for _, m, size, centre in items:
            sx, sy, sz = size
            own = np.diag([m * (sy**2 + sz**2), m * (sx**2 + sz**2), m * (sx**2 + sy**2)]) / 12.0
            d = np.asarray(centre, float) - com
            inertia += own + m * (d @ d * np.eye(3) - np.outer(d, d))
        return Inertial(mass, com, inertia)


def _fmt(values) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)


def _origin(parent: ET.Element, xyz=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0)) -> None:
    ET.SubElement(parent, "origin", xyz=_fmt(xyz), rpy=_fmt(rpy))


def _inertial(link: ET.Element, inertial: Inertial) -> None:
    el = ET.SubElement(link, "inertial")
    _origin(el, inertial.com)
    ET.SubElement(el, "mass", value=f"{inertial.mass:.6g}")
    i = inertial.inertia
    ET.SubElement(
        el,
        "inertia",
        ixx=f"{i[0, 0]:.6g}",
        ixy=f"{i[0, 1]:.6g}",
        ixz=f"{i[0, 2]:.6g}",
        iyy=f"{i[1, 1]:.6g}",
        iyz=f"{i[1, 2]:.6g}",
        izz=f"{i[2, 2]:.6g}",
    )


def _shape(link: ET.Element, tag: str, name: str, kind: str, dims, xyz, rpy=(0.0, 0.0, 0.0), rgba=None) -> None:
    el = ET.SubElement(link, tag, name=name)
    _origin(el, xyz, rpy)
    geometry = ET.SubElement(el, "geometry")
    if kind == "box":
        ET.SubElement(geometry, "box", size=_fmt(dims))
    elif kind == "cylinder":
        ET.SubElement(geometry, "cylinder", radius=f"{dims[0]:.6g}", length=f"{dims[1]:.6g}")
    elif kind == "sphere":
        ET.SubElement(geometry, "sphere", radius=f"{dims[0]:.6g}")
    else:
        raise ValueError(kind)
    if tag == "visual" and rgba is not None:
        material = ET.SubElement(el, "material", name=f"{name}_mat")
        ET.SubElement(material, "color", rgba=_fmt(rgba))


def _joint(
    robot: ET.Element,
    name: str,
    kind: str,
    parent: str,
    child: str,
    xyz=(0, 0, 0),
    rpy=(0, 0, 0),
    axis=None,
    limit=None,
) -> None:
    joint = ET.SubElement(robot, "joint", name=name, type=kind)
    _origin(joint, xyz, rpy)
    ET.SubElement(joint, "parent", link=parent)
    ET.SubElement(joint, "child", link=child)
    if axis is not None:
        ET.SubElement(joint, "axis", xyz=_fmt(axis))
    if limit is not None:
        lower, upper, effort, velocity = limit
        ET.SubElement(
            joint,
            "limit",
            lower=f"{lower:.6g}",
            upper=f"{upper:.6g}",
            effort=f"{effort:.6g}",
            velocity=f"{velocity:.6g}",
        )


GREY = (0.55, 0.57, 0.6, 1.0)
DARK = (0.15, 0.15, 0.17, 1.0)
ORANGE = (0.95, 0.45, 0.1, 1.0)
BLUE = (0.2, 0.35, 0.8, 1.0)


def chassis_inertial() -> Inertial:
    return Inertial.boxes(CHASSIS_ITEMS)


def _add_caster(base: ET.Element, name: str, x: float, y: float) -> None:
    """A 4 x 2 in swivel caster with its swivel axis at (x, y), bolted under the lower deck (§5.1). Drawn as a plate,
    a swivel, a fork and the trailing wheel; its collider is the sim's frictionless ball under the swivel axis."""
    r, w = CASTER_RADIUS_M, CASTER_WIDTH_M
    axle = np.array([x - ASSUMED_CASTER_TRAIL_M, r])  # (x, z) of the wheel's axle
    across = (math.pi / 2, 0.0, 0.0)  # URDF cylinders run along z; the axle runs along y
    # The wheel's visual keeps the caster's name, which the ball shares, as the old sphere visual did: kosha/usd.py
    # finds the imported collider as f"{name}_1" to bind the frictionless material.
    _shape(base, "visual", name, "cylinder", (r, w), (axle[0], y, axle[1]), across, DARK)
    _shape(base, "collision", name, "sphere", (r,), (x, y, r))
    _shape(base, "visual", f"{name}_hub", "cylinder", (0.4 * r, w + 0.02), (axle[0], y, axle[1]), across, GREY)
    plate = ASSUMED_CASTER_PLATE_M
    _shape(base, "visual", f"{name}_plate", "box", plate, (x, y, DECK_BOTTOM_Z_M - plate[2] / 2), rgba=GREY)
    swivel_bottom = DECK_BOTTOM_Z_M - plate[2] - 0.012  # a 12 mm swivel race under the plate
    _shape(base, "visual", f"{name}_swivel", "cylinder", (0.032, 0.012), (x, y, swivel_bottom + 0.006), rgba=GREY)
    leg_y = w / 2 + 0.006  # fork legs 5 mm thick, 3.5 mm clear of the tread
    crown = np.array([x, swivel_bottom - 0.003])  # (x, z) of the fork's 6 mm crown
    _shape(base, "visual", f"{name}_crown", "box", (0.05, 2 * leg_y + 0.005, 0.006), (x, y, crown[1]), rgba=GREY)
    # Each leg runs from the crown down and back to the axle, and 12 mm past it round the hub.
    along = crown - axle
    length = float(np.hypot(*along))
    centre = (crown + axle) / 2 - 0.006 * along / length
    pitch = math.atan2(along[0], along[1])  # tilts the box's z from vertical towards +x
    for side, sign in (("l", 1.0), ("r", -1.0)):
        _shape(
            base,
            "visual",
            f"{name}_fork_{side}",
            "box",
            (0.03, 0.005, length + 0.012),
            (centre[0], y + sign * leg_y, centre[1]),
            (0.0, pitch, 0.0),
            GREY,
        )


def _add_base(robot: ET.Element) -> None:
    base = ET.SubElement(robot, "link", name="base_link")
    _inertial(base, chassis_inertial())
    for name, size, centre in CHASSIS_BOXES:
        rpy = (0.0, BRACE_PITCH_RAD, 0.0) if name.startswith("brace") else (0.0, 0.0, 0.0)
        colour = ORANGE if name == "shoulder_plate" else DARK if name == "bay" else GREY
        _shape(base, "visual", name, "box", size, centre, rpy, colour)
        _shape(base, "collision", name, "box", size, centre, rpy)
    for sx in (1, -1):
        for sy in (1, -1):
            name = f"caster_{'f' if sx > 0 else 'r'}{'l' if sy > 0 else 'r'}"
            _add_caster(base, name, sx * CASTER_X_M, sy * CASTER_Y_M)
    for name, (x, y, z, roll, pitch, yaw) in SENSOR_FRAMES.items():
        if name in SENSOR_VISUALS:
            kind, dims, offset = SENSOR_VISUALS[name]
            # visuals are drawn in base_link at the frame's position (shapes are symmetric enough)
            _shape(
                base,
                "visual",
                name.removesuffix("_link"),
                kind,
                dims,
                (x + offset[0], y + offset[1], z + offset[2]),
                rgba=BLUE,
            )
        link = ET.SubElement(robot, "link", name=name)
        _joint(robot, f"{name.removesuffix('_link')}_joint", "fixed", "base_link", name, (x, y, z), (roll, pitch, yaw))
        del link

    for side in SIDES:
        sign = SIDE_SIGN[side]
        carrier = ET.SubElement(robot, "link", name=f"{side}_wheel_carrier")
        _inertial(carrier, Inertial(ASSUMED_CARRIER_MASS_KG, np.zeros(3), np.eye(3) * 1e-3))
        _joint(
            robot,
            f"{side}_suspension",
            "prismatic",
            "base_link",
            f"{side}_wheel_carrier",
            (0.0, sign * WHEEL_Y_M, WHEEL_RADIUS_M),
            axis=(0, 0, 1),
            limit=(*SUSPENSION_TRAVEL_M, 2000.0, 1.0),
        )
        wheel = ET.SubElement(robot, "link", name=f"{side}_wheel")
        m, r, w = ASSUMED_WHEEL_MASS_KG, WHEEL_RADIUS_M, ASSUMED_WHEEL_WIDTH_M
        axial, radial = m * r**2 / 2, m * (3 * r**2 + w**2) / 12
        _inertial(wheel, Inertial(m, np.zeros(3), np.diag([radial, axial, radial])))
        upright = (math.pi / 2, 0.0, 0.0)  # URDF cylinders run along z; the axle is y
        _shape(wheel, "visual", f"{side}_tyre", "cylinder", (r, w), (0, 0, 0), upright, DARK)
        _shape(wheel, "visual", f"{side}_hub", "box", (0.6 * r, w + 0.004, 0.08 * r), (0, 0, 0), rgba=ORANGE)
        _shape(wheel, "collision", f"{side}_tyre", "cylinder", (r, w), (0, 0, 0), upright)
        speed = WHEEL_MAX_RPM * 2 * math.pi / 60
        _joint(
            robot,
            f"{side}_wheel_joint",
            "continuous",
            f"{side}_wheel_carrier",
            f"{side}_wheel",
            axis=(0, 1, 0),
            limit=(0.0, 0.0, WHEEL_PEAK_NM, speed),
        )


def _arm_elements() -> list[ET.Element]:
    """AgileX's arm and gripper as link/joint elements, unprefixed: the world link, the virtual `gripper` joint and
    its link, and the <mimic> tags dropped (Isaac's importer drops mimics anyway; both fingers are driven)."""
    elements = []
    for path in (piper_x.ARM_URDF, piper_x.GRIPPER_XACRO):
        root = ET.parse(path).getroot()
        for el in root:
            if el.tag not in ("link", "joint"):
                continue  # the xacro:include and comments
            name = el.get("name")
            if name in ("world", "world_to_base_link", "gripper", "gripper_link"):
                continue
            for mimic in el.findall("mimic"):
                el.remove(mimic)
            elements.append(el)
    return elements


def _add_arm(robot: ET.Element, side: str) -> None:
    prefix = f"{side}_"
    names = {el.get("name") for el in _arm_elements() if el.tag == "link"}
    for el in _arm_elements():
        el.set("name", prefix + el.get("name"))
        for tag in ("parent", "child"):
            ref = el.find(tag)
            if ref is not None and ref.get("link") in names:
                ref.set("link", prefix + ref.get("link"))
        for mesh in el.iter("mesh"):
            rel = os.path.relpath(piper_x.mesh_path(mesh.get("filename")), DERIVED_DIR)
            mesh.set("filename", rel)
        base = el.get("name").removeprefix(prefix)
        if el.tag == "joint" and base in ASSUMED_ARM_GAINS:
            el.find("limit").set("effort", f"{ASSUMED_ARM_GAINS[base][2]:.6g}")
        if el.tag == "joint" and base in FINGER_JOINTS:
            el.find("limit").set("effort", f"{FINGER_GAINS[2]:.6g}")
        robot.append(el)
    _joint(
        robot,
        f"{side}_mount",
        "fixed",
        "base_link",
        f"{prefix}base_link",
        (ARM_BASE_X_M, SIDE_SIGN[side] * ARM_BASE_Y_M, SHOULDER_PLATE_TOP_Z_M),
    )
    ET.SubElement(robot, "link", name=f"{prefix}grasp")
    _joint(robot, f"{side}_grasp_joint", "fixed", f"{prefix}gripper_base", f"{prefix}grasp", (0, 0, ASSUMED_GRASP_Z_M))


def write_urdf(path: Path = URDF_PATH) -> Path:
    piper_x.fetch()
    robot = ET.Element("robot", name="kosha")
    _add_base(robot)
    for side in SIDES:
        _add_arm(robot, side)
    ET.indent(robot)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = ET.tostring(robot, encoding="unicode")
    path.write_text('<?xml version="1.0"?>\n<!-- Generated by kosha/robot.py: do not edit. -->\n' + text + "\n")
    return path


# ---------------------------------------------------------------------------------------- summary
@dataclass
class MassSummary:
    total_kg: float
    parts: dict[str, float] = field(default_factory=dict)


def mass_summary() -> MassSummary:
    """Masses as the URDF has them, for SPEC §9 and the checks."""
    root = ET.parse(URDF_PATH).getroot()
    parts = {}
    for link in root.findall("link"):
        mass = link.find("inertial/mass")
        if mass is not None:
            parts[link.get("name")] = float(mass.get("value"))
    return MassSummary(sum(parts.values()), parts)


if __name__ == "__main__":
    print(f"URDF: {write_urdf()}")
    summary = mass_summary()
    print(f"mass {summary.total_kg:.2f} kg; chassis {summary.parts['base_link']:.2f} kg")
