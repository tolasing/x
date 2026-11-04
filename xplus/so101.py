"""Fetch-on-first-use of the pinned SO-101 URDF, and what the arm model reads from it.
Pure Python plus numpy; nothing here starts Isaac Sim."""

from __future__ import annotations

import hashlib
import urllib.request
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
ROBOT_DIR = REPO_ROOT / "robots" / "xplus"
UPSTREAM_DIR = ROBOT_DIR / "upstream"

# TheRobotStudio/SO-ARM100 (Apache-2.0), tip of `main` resolved with `git ls-remote` on 2026-11-04.
UPSTREAM_REVISION = "a758567c3978dfeefe282ede0500085a48fe8f78"
URDF_RELATIVE = "Simulation/SO101/so101_new_calib.urdf"
URDF_URL = f"https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/{UPSTREAM_REVISION}/{URDF_RELATIVE}"
# Pinned as well as the commit, so a re-fetch proves it is the arm every number was measured on.
URDF_SHA256 = "3a65d2d35e68a8d2f0c2cc176d19b884506543c93ba72980145b80abe276022c"
SOURCE_URDF = UPSTREAM_DIR / "so101_new_calib.urdf"

# Which joint's servo each link carries, read off the URDF's sts3215 visuals: the J2 servo sits
# on shoulder_link, the pan bracket, which is where the spec (section 5) wants it.
SERVO_LINK = {
    "base_link": "shoulder_pan",
    "shoulder_link": "shoulder_lift",
    "upper_arm_link": "elbow_flex",
    "lower_arm_link": "wrist_flex",
    "wrist_link": "wrist_roll",
    "gripper_link": "gripper",
}
TCP_JOINT = "gripper_frame_joint"


@dataclass(frozen=True)
class UrdfJoint:
    name: str
    kind: str
    parent: str
    child: str
    origin: np.ndarray  # 4x4, the joint (= child link) frame in the parent link frame
    axis: np.ndarray
    lower: float
    upper: float


@dataclass(frozen=True)
class UrdfLink:
    name: str
    mass: float
    com: np.ndarray
    inertia: np.ndarray  # 3x3 about the COM, in the link frame
    servo: np.ndarray | None  # 4x4 pose of its sts3215 visual, None if it carries none


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure_so101_urdf() -> Path:
    """Fetch the pinned URDF when it is not cached, and refuse any file but the pinned one."""
    if not SOURCE_URDF.is_file():
        UPSTREAM_DIR.mkdir(parents=True, exist_ok=True)
        print(f"[xplus] fetching {URDF_URL}", flush=True)
        with urllib.request.urlopen(URDF_URL, timeout=60) as response:
            data = response.read()
        partial = SOURCE_URDF.with_suffix(".part")
        partial.write_bytes(data)
        partial.replace(SOURCE_URDF)
    digest = _sha256(SOURCE_URDF)
    if digest != URDF_SHA256:
        raise RuntimeError(
            f"{SOURCE_URDF} has sha256 {digest}, not the pinned {URDF_SHA256}; delete it and run again, "
            "or upstream changed and every measured number in CLAUDE.md is stale"
        )
    return SOURCE_URDF


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF's fixed-axis roll, pitch, yaw: Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _origin(element) -> np.ndarray:
    matrix = np.eye(4)
    if element is not None:
        matrix[:3, :3] = rpy_matrix(*(float(v) for v in element.get("rpy", "0 0 0").split()))
        matrix[:3, 3] = [float(v) for v in element.get("xyz", "0 0 0").split()]
    return matrix


def read_urdf(path: Path) -> tuple[dict[str, UrdfJoint], dict[str, UrdfLink]]:
    robot = ElementTree.parse(path).getroot()
    joints = {}
    for joint in robot.findall("joint"):
        axis = joint.find("axis")
        limit = joint.find("limit")
        joints[joint.get("name")] = UrdfJoint(
            name=joint.get("name"),
            kind=joint.get("type"),
            parent=joint.find("parent").get("link"),
            child=joint.find("child").get("link"),
            origin=_origin(joint.find("origin")),
            axis=np.array([float(v) for v in (axis.get("xyz") if axis is not None else "0 0 0").split()]),
            lower=float(limit.get("lower")) if limit is not None else 0.0,
            upper=float(limit.get("upper")) if limit is not None else 0.0,
        )
    links = {}
    for link in robot.findall("link"):
        inertial = link.find("inertial")
        tensor = inertial.find("inertia").attrib
        ixx, iyy, izz, ixy, ixz, iyz = (float(tensor[k]) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz"))
        origin = _origin(inertial.find("origin"))
        rotation = origin[:3, :3]
        inertia = rotation @ np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]]) @ rotation.T
        servos = [
            _origin(visual.find("origin"))
            for visual in link.findall("visual")
            if Path(visual.find("geometry/mesh").get("filename")).name.startswith("sts3215")
        ]
        if len(servos) > 1:
            raise RuntimeError(f"{path}: {link.get('name')} carries {len(servos)} servos, the model expects one")
        links[link.get("name")] = UrdfLink(
            name=link.get("name"),
            mass=float(inertial.find("mass").get("value")),
            com=origin[:3, 3].copy(),
            inertia=inertia,
            servo=servos[0] if servos else None,
        )
    for link, joint in SERVO_LINK.items():
        if links[link].servo is None:
            raise RuntimeError(f"{path}: {link} should carry the {joint} servo but has no sts3215 visual")
    return joints, links
