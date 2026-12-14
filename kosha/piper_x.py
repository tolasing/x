"""AgileX's PiPER-X URDF and meshes (agilexrobotics/agx_arm_urdf, MIT), fetched at a pinned commit and checked
by sha256 into robots/kosha/agx_arm_urdf/ (gitignored). Pure Python; nothing here starts Isaac Sim.

    python -m kosha.piper_x        # fetch (or re-check) the bundle
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ROBOT_DIR = REPO_ROOT / "robots" / "kosha"
UPSTREAM_DIR = ROBOT_DIR / "agx_arm_urdf"
DERIVED_DIR = ROBOT_DIR / "derived"

REPO = "agilexrobotics/agx_arm_urdf"
COMMIT = "680fa925cd00db7e2628563d2edc5540963045de"  # main, 2026-10-15
FILES = {
    "LICENSE": "247944c63de1573653722ba784f96123da267105b7b48577e0c8826a24b809f6",
    "piper_x/urdf/piper_x_description.urdf": "93eb2a84d01df81566a3c1ed275626d93a1c4275564a30c7899a35a672e265bb",
    # The arm plus AgileX's gripper (flange, gripper_base, two fingers). A xacro only for its include line, which
    # robot.py skips; the rest is plain URDF.
    "piper_x/urdf/piper_x_with_gripper_description.xacro": (
        "88561fe45a3f4e639c7a233b13574d88d7707b545110cb30b983e360cdb57420"
    ),
    "piper_x/meshes/base_link.stl": "b732cf8a1f8435f51e3ec860f11189c3ec63744d3df008b7d3e9b6505dfc483d",
    "piper_x/meshes/link1.stl": "60c53c4d5d20c5b663cc4ced2f5e322d2a857baa6e79cef04a33b5f9f7c1e985",
    "piper_x/meshes/link2.stl": "0316b881cd0bae6c9f8f794fabdee7fbf041f83f2f75980d34b67555fe8a3561",
    "piper_x/meshes/link3.stl": "c51994fa4ca6a0577cfc65fe5a666ad47ad6af8dc98fbe81b71c4a7fe8ad09a5",
    "piper_x/meshes/link4.stl": "10b69bde5305c53fbb4a6dc4e910e8604d54d250a969e6cda8128d8244989831",
    "piper_x/meshes/link5.stl": "fb7ab27270e6b5fa0b2e6df9fa37722062f4ff397cd4f89883d23551bedd0801",
    "piper_x/meshes/link6.stl": "8c391520fd963fe4f9b46afcde82ceeab2a93b73c01fc5debe039fe632f597e6",
    "piper_x/meshes/flange.stl": "f9ce752f93a6598858a779e3d8755a09e466b588efcffc3a1c3953773753a22b",
    "agx_gripper/meshes/gripper_base.stl": "0b839dc0bcb7d94e3422c74f6396b54a0441ba4836448ab5586e7f372d1bdbf3",
    "agx_gripper/meshes/gripper_link1.stl": "475a7d8db056524d7659fadf5a2c307d62791047b6214d733dfc7846ed1c613d",
    "agx_gripper/meshes/gripper_link2.stl": "3f88d534a85e28a33ef7d2061adacbd1d25214aa9325f9e464aad0f9e4b74606",
}
ARM_URDF = UPSTREAM_DIR / "piper_x/urdf/piper_x_description.urdf"
GRIPPER_XACRO = UPSTREAM_DIR / "piper_x/urdf/piper_x_with_gripper_description.xacro"
# The URDFs point their meshes at a ROS package; robot.py maps that prefix onto UPSTREAM_DIR.
PACKAGE_PREFIX = "package://agx_arm_description/agx_arm_urdf/"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch() -> Path:
    """Every pinned file present and matching its hash; downloads what is missing. Returns UPSTREAM_DIR."""
    for rel, digest in FILES.items():
        path = UPSTREAM_DIR / rel
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{rel}"
            with urllib.request.urlopen(url, timeout=60) as response:
                path.write_bytes(response.read())
        got = _sha256(path)
        if got != digest:
            raise RuntimeError(f"{path}: sha256 {got}, pinned {digest}. Delete it to re-fetch, or update the pin.")
    return UPSTREAM_DIR


def mesh_path(uri: str) -> Path:
    """package://agx_arm_description/agx_arm_urdf/<rel> -> the pinned file. The visuals name .dae files under
    meshes/dae/, which are not pinned: the STL beside them is the same shape, so both visual and collision use it."""
    if not uri.startswith(PACKAGE_PREFIX):
        raise ValueError(f"unexpected mesh URI {uri}")
    rel = uri[len(PACKAGE_PREFIX) :].replace("/meshes/dae/", "/meshes/").replace(".dae", ".stl")
    if rel not in FILES:
        raise ValueError(f"{uri} -> {rel}, which is not pinned")
    return UPSTREAM_DIR / rel


if __name__ == "__main__":
    print(f"{len(FILES)} files at {REPO}@{COMMIT[:7]} OK in {fetch()}")
