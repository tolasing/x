"""Fetch-on-first-use of the pinned Arctos robot description.

The Arctos is an open-source 3D-printed 6-axis arm (600 mm reach, 2 kg payload,
~10 kg, roughly $326-500 in parts) being evaluated here as a cheaper alternative
to the Seeed reBot B601. ``Arctos-Robotics/ROS`` is MIT-licensed and ships a URDF
description package with STL meshes.

Same pattern as ``launch_rebot_b601.ensure_robot_asset()`` and
``bench_scene.ensure_table_asset()``: a blobless, no-checkout clone followed by a
path-scoped checkout of the pinned revision, landing in a **gitignored**
directory. ``git-lfs`` is not installed in this container and nothing upstream is
LFS-tracked, so ~18 MB of STL is fetched rather than committed.

Only ``arctos_urdf_description/`` is checked out. The rest of the upstream repo is
ROS Melodic MoveIt configuration and an Arduino sketch, none of which this project
uses.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

UPSTREAM_URL = "https://github.com/Arctos-Robotics/ROS.git"
# Resolved with `git ls-remote`; upstream's only commit on main, dated 2024-05-20.
UPSTREAM_REVISION = "405dc5faf9c529b229f21b30e05e8197ef38096e"

ASSET_CHECKOUT = REPO_ROOT / "robots" / "arctos" / "upstream"
DESCRIPTION_RELATIVE_DIR = Path("arctos_urdf_description")

# The *xacro*, deliberately, not the flattened ``arctos.urdf`` beside it. That
# file is two concatenated XML documents with the links and joints defined four
# times over, and no strict parser will take it -- see arctos_robot.py.
SOURCE_XACRO = ASSET_CHECKOUT / DESCRIPTION_RELATIVE_DIR / "urdf" / "arctos_urdf.xacro"
SOURCE_BROKEN_URDF = ASSET_CHECKOUT / DESCRIPTION_RELATIVE_DIR / "urdf" / "arctos.urdf"
SOURCE_MESH_DIR = ASSET_CHECKOUT / DESCRIPTION_RELATIVE_DIR / "meshes"

MESH_URI_PREFIX = "package://arctos_urdf_description/meshes/"


def ensure_arctos_asset() -> Path:
    """Fetch the pinned upstream description package when it is not cached.

    Returns the path to ``arctos_urdf.xacro``.
    """
    if SOURCE_XACRO.is_file() and SOURCE_MESH_DIR.is_dir():
        return SOURCE_XACRO

    if ASSET_CHECKOUT.exists() and not (ASSET_CHECKOUT / ".git").is_dir():
        raise RuntimeError(
            f"Incomplete Arctos asset checkout at {ASSET_CHECKOUT}. "
            "Remove that directory and run again."
        )

    if not ASSET_CHECKOUT.exists():
        ASSET_CHECKOUT.parent.mkdir(parents=True, exist_ok=True)
        print(f"[arctos] fetching upstream description into {ASSET_CHECKOUT}", flush=True)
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
        ],
        check=True,
    )

    if not SOURCE_XACRO.is_file():
        raise FileNotFoundError(f"Arctos xacro was not found after download: {SOURCE_XACRO}")
    if not SOURCE_MESH_DIR.is_dir():
        raise FileNotFoundError(f"Arctos meshes were not found after download: {SOURCE_MESH_DIR}")
    return SOURCE_XACRO


if __name__ == "__main__":
    path = ensure_arctos_asset()
    meshes = sorted(SOURCE_MESH_DIR.glob("*.stl"))
    total_mb = sum(mesh.stat().st_size for mesh in meshes) / 1e6
    print(f"[arctos] xacro:  {path}")
    print(f"[arctos] meshes: {len(meshes)} STL, {total_mb:.1f} MB in {SOURCE_MESH_DIR}")
