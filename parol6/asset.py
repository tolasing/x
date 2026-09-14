"""Fetch-on-first-use of the pinned PAROL6 robot description.

The PAROL6 is an open-source 3D-printed 6-axis desktop arm from Source Robotics
(400 mm reach, 1 kg payload near the base and 0.5 kg across the workspace, 5.5 kg,
0.1 mm repeatability), evaluated here after the Arctos. Two things make it worth a
second evaluation on this project: upstream publishes **joint position limits and
gear ratios**, which the Arctos does not, and its URDF carries a real
``velocity="3"`` rad/s rather than the 1.0 this project had to invent for the
Arctos.

Same pattern as ``arctos_asset.ensure_arctos_asset()`` and
``bench_scene.ensure_table_asset()``: a blobless, no-checkout clone followed by a
path-scoped checkout of the pinned revision, landing in a **gitignored**
directory. ``git-lfs`` is not installed in this container and nothing upstream is
LFS-tracked, so ~9 MB of STL is fetched rather than committed.

**The source is the MoveIt repository, not the hardware one.** Source Robotics
publishes the same arm twice: ``PAROL6-Desktop-robot-arm`` is GPLv3 and holds the
BOM, STLs and build instructions, while ``PAROL6-ROS2-MOVEIT`` is **MIT** and holds
the ROS 2 package layout with the URDF and its meshes. This project takes the MIT
one. Only ``ros_parol/src/install/parol6/share/parol6/`` is checked out; the rest
of the repo is MoveIt configuration, launch files and a ros2_control hardware
interface, none of which this project uses.

Unlike the Arctos there is no xacro here and no repair needed to make the file
parse: ``parol6.urdf`` is a single valid XML document with each link and joint
defined exactly once. What it does need is in ``parol6/robot.py``.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

UPSTREAM_URL = "https://github.com/Source-Robotics/PAROL6-ROS2-MOVEIT.git"
# Resolved against the GitHub API; tip of `main`, dated 2026-08-08.
UPSTREAM_REVISION = "15cd5547ff702ce894477b5170b8a3c9b2a95f1f"

ASSET_CHECKOUT = REPO_ROOT / "robots" / "parol6" / "upstream"
# Upstream commits its colcon *install* tree, which is where the description
# package actually resolves as `package://parol6/...`.
DESCRIPTION_RELATIVE_DIR = Path("ros_parol/src/install/parol6/share/parol6")

SOURCE_URDF = ASSET_CHECKOUT / DESCRIPTION_RELATIVE_DIR / "urdf" / "parol6.urdf"
SOURCE_MESH_DIR = ASSET_CHECKOUT / DESCRIPTION_RELATIVE_DIR / "meshes"

MESH_URI_PREFIX = "package://parol6/meshes/"

# The end-of-arm tools live in the **source** package, not the committed colcon
# install tree the arm resolves from, so they need their own checkout path and
# their own mesh root. See TOOL_MESH_ROOT_TRAP below.
TOOL_RELATIVE_DIR = Path("ros_parol/src/parol6")
SOURCE_TOOL_XACRO_DIR = ASSET_CHECKOUT / TOOL_RELATIVE_DIR / "urdf" / "tools"
SOURCE_TOOL_MESH_DIR = ASSET_CHECKOUT / TOOL_RELATIVE_DIR / "meshes"
SSG48_XACRO = SOURCE_TOOL_XACRO_DIR / "ssg48_gripper.xacro"

# **Both mesh roots are addressed by the identical `package://parol6/meshes/`
# prefix, and only one of them holds each file.** The install tree carries the
# seven arm meshes and no tool meshes; the source tree carries the tool meshes.
# So a single rewrite of that prefix cannot serve both, and pointing the gripper
# at the arm's root fails by *silently missing meshes* rather than by an error --
# `parol6_gripper` therefore resolves its own absolute paths before grafting, and
# `parol6_robot._rewrite_mesh_uris` never sees them.
TOOL_MESH_ROOT_TRAP = True

# base_link plus L1..L6. Asserted after the fetch because a partial checkout is
# otherwise indistinguishable from a complete one until the importer chokes.
EXPECTED_MESH_NAMES = ("base_link", "L1", "L2", "L3", "L4", "L5", "L6")

# The SSG-48's own meshes, one body plus a mirrored jaw pair per variant.
EXPECTED_SSG48_MESH_NAMES = (
    "ssg48_body_simplified",
    "ssg48_finger_left_simplified",
    "ssg48_finger_right_simplified",
    "ssg48_pinch_left_simplified",
    "ssg48_pinch_right_simplified",
)


def ensure_parol6_asset() -> Path:
    """Fetch the pinned upstream description package when it is not cached.

    Returns the path to ``parol6.urdf``.
    """
    if SOURCE_URDF.is_file() and SOURCE_MESH_DIR.is_dir() and SSG48_XACRO.is_file():
        return SOURCE_URDF

    if ASSET_CHECKOUT.exists() and not (ASSET_CHECKOUT / ".git").is_dir():
        raise RuntimeError(
            f"Incomplete PAROL6 asset checkout at {ASSET_CHECKOUT}. "
            "Remove that directory and run again."
        )

    if not ASSET_CHECKOUT.exists():
        ASSET_CHECKOUT.parent.mkdir(parents=True, exist_ok=True)
        print(f"[parol6] fetching upstream description into {ASSET_CHECKOUT}", flush=True)
        subprocess.run(
            [
                "git",
                "clone",
                "--filter=blob:none",
                "--no-checkout",
                UPSTREAM_URL,
                str(ASSET_CHECKOUT),
            ],
            check=True,
        )
    subprocess.run(
        [
            "git",
            "-C",
            str(ASSET_CHECKOUT),
            "checkout",
            UPSTREAM_REVISION,
            "--",
            str(DESCRIPTION_RELATIVE_DIR),
            str(TOOL_RELATIVE_DIR / "urdf" / "tools"),
            str(TOOL_RELATIVE_DIR / "meshes"),
        ],
        check=True,
    )

    if not SOURCE_URDF.is_file():
        raise FileNotFoundError(f"PAROL6 URDF was not found after download: {SOURCE_URDF}")
    if not SOURCE_MESH_DIR.is_dir():
        raise FileNotFoundError(f"PAROL6 meshes were not found after download: {SOURCE_MESH_DIR}")
    missing = [
        name for name in EXPECTED_MESH_NAMES if not (SOURCE_MESH_DIR / f"{name}.STL").is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"PAROL6 meshes {missing} are absent from {SOURCE_MESH_DIR}; "
            "the upstream layout changed and parol6/asset.py needs to follow it"
        )
    if not SSG48_XACRO.is_file():
        raise FileNotFoundError(
            f"SSG-48 description was not found after download: {SSG48_XACRO}"
        )
    missing_tool = [
        name
        for name in EXPECTED_SSG48_MESH_NAMES
        if not (SOURCE_TOOL_MESH_DIR / f"{name}.stl").is_file()
    ]
    if missing_tool:
        raise FileNotFoundError(
            f"SSG-48 meshes {missing_tool} are absent from {SOURCE_TOOL_MESH_DIR}; "
            "note the tool meshes live in the source package, not the install tree"
        )
    return SOURCE_URDF


def main() -> int:
    """Report what this module derived. Run via ``scripts/parol6_asset.py``."""
    path = ensure_parol6_asset()
    meshes = sorted(SOURCE_MESH_DIR.glob("*.STL"))
    total_mb = sum(mesh.stat().st_size for mesh in meshes) / 1e6
    print(f"[parol6] urdf:   {path}")
    print(f"[parol6] meshes: {len(meshes)} STL, {total_mb:.1f} MB in {SOURCE_MESH_DIR}")
    return 0


if __name__ == "__main__":  # `python -m parol6.asset`
    raise SystemExit(main())
