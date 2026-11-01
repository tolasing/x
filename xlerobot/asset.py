"""Fetch-on-first-use of the pinned XLeRobot upstream: its Isaac Sim zip and XLeVR.
Only those two paths are checked out; the other ~675 MB (docs, CAD, web_control) never leave GitHub."""

from __future__ import annotations

import hashlib
import subprocess
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

UPSTREAM_URL = "https://github.com/Vector-Wangel/XLeRobot.git"
# Resolved against the GitHub API; tip of `main`, pushed 2026-10-06. The Isaac Sim
# zip itself last changed in "Isaac Update", 2025-10-14.
UPSTREAM_REVISION = "b017b5e6354bd9f61f4247a920c72622ca0aade0"

ROBOT_DIR = REPO_ROOT / "robots" / "xlerobot"
ASSET_CHECKOUT = ROBOT_DIR / "upstream"
ISAAC_RELATIVE_DIR = Path("simulation/Isaac_sim")
XLEVR_RELATIVE_DIR = Path("XLeVR")

SOURCE_ZIP = ASSET_CHECKOUT / ISAAC_RELATIVE_DIR / "xlerobot.zip"
# Pinned as well as the commit: the zip is a binary blob, and a hash is the only way a
# re-fetch can prove it unpacked the same robot the check numbers were measured on.
SOURCE_ZIP_SHA256 = "95e97aa34aa1bb21e7f52b9f263010b716bb6d87d458717cc227d9c6b239b9aa"

UNPACKED_DIR = ROBOT_DIR / "usd"
PACKAGE_DIR = UNPACKED_DIR / "xlerobot"
SOURCE_USD = PACKAGE_DIR / "xlerobot" / "xlerobot.usd"
SOURCE_URDF = PACKAGE_DIR / "xlerobot.urdf"

XLEVR_DIR = ASSET_CHECKOUT / XLEVR_RELATIVE_DIR

# Asserted after the unpack because a partial zip is otherwise indistinguishable from a
# complete one until USD composition silently drops a sublayer.
EXPECTED_PACKAGE_FILES = (
    "xlerobot/xlerobot.usd",
    "xlerobot/configuration/xlerobot_base.usd",
    "xlerobot/configuration/xlerobot_physics.usd",
    "xlerobot/configuration/xlerobot_sensor.usd",
    "xlerobot.urdf",
    "xlerobot.srdf",
)
EXPECTED_XLEVR_FILES = (
    "xlevr/config.py",
    "xlevr/inputs/base.py",
    "xlevr/inputs/vr_ws_server.py",
    "web-ui/index.html",
    "web-ui/vr_app.js",
    "LICENSE",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkout() -> None:
    if ASSET_CHECKOUT.exists() and not (ASSET_CHECKOUT / ".git").is_dir():
        raise RuntimeError(f"Incomplete XLeRobot checkout at {ASSET_CHECKOUT}. Remove that directory and run again.")
    if not ASSET_CHECKOUT.exists():
        ASSET_CHECKOUT.parent.mkdir(parents=True, exist_ok=True)
        print(f"[xlerobot] fetching upstream into {ASSET_CHECKOUT}", flush=True)
        subprocess.run(
            ["git", "clone", "--filter=blob:none", "--no-checkout", UPSTREAM_URL, str(ASSET_CHECKOUT)],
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
            str(ISAAC_RELATIVE_DIR),
            str(XLEVR_RELATIVE_DIR),
        ],
        check=True,
    )


def _unpack() -> None:
    digest = _sha256(SOURCE_ZIP)
    if digest != SOURCE_ZIP_SHA256:
        raise RuntimeError(
            f"{SOURCE_ZIP} has sha256 {digest}, not the pinned {SOURCE_ZIP_SHA256}; "
            "upstream changed the zip and every measured number in CLAUDE.md is now stale"
        )
    print(f"[xlerobot] unpacking {SOURCE_ZIP.name} into {UNPACKED_DIR}", flush=True)
    safe_extract(SOURCE_ZIP, UNPACKED_DIR)


def safe_extract(archive_path: Path, destination: Path) -> None:
    """Unzip downloaded data, refusing any member that would land outside ``destination``."""
    with zipfile.ZipFile(archive_path) as archive:
        root = destination.resolve()
        for name in archive.namelist():
            target = (destination / name).resolve()
            if root not in target.parents and target != root:
                raise RuntimeError(f"{archive_path} member {name!r} escapes {destination}")
        archive.extractall(destination)


def ensure_xlerobot_asset() -> Path:
    """Fetch and unpack the pinned upstream when it is not cached.
    Returns the path to upstream's ``xlerobot.usd``, never edited here."""
    if not (SOURCE_ZIP.is_file() and (XLEVR_DIR / EXPECTED_XLEVR_FILES[0]).is_file()):
        _checkout()
    if not SOURCE_ZIP.is_file():
        raise FileNotFoundError(f"XLeRobot's Isaac Sim zip was not found after download: {SOURCE_ZIP}")
    if not SOURCE_USD.is_file():
        _unpack()

    missing = [name for name in EXPECTED_PACKAGE_FILES if not (PACKAGE_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{missing} are absent from {PACKAGE_DIR}; the zip's layout changed and "
            "xlerobot/asset.py needs to follow it"
        )
    missing = [name for name in EXPECTED_XLEVR_FILES if not (XLEVR_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(f"XLeVR files {missing} are absent from {XLEVR_DIR}")
    return SOURCE_USD


def main() -> int:
    """Report what this module fetched. Run via ``scripts/xlerobot_asset.py``."""
    path = ensure_xlerobot_asset()
    meshes = sorted((PACKAGE_DIR / "meshes").glob("*"))
    print(f"[xlerobot] revision: {UPSTREAM_REVISION}")
    print(f"[xlerobot] zip:      {SOURCE_ZIP} (sha256 {_sha256(SOURCE_ZIP)[:16]}..., pinned)")
    print(f"[xlerobot] usd:      {path}")
    print(f"[xlerobot] urdf:     {SOURCE_URDF}")
    print(f"[xlerobot] meshes:   {len(meshes)} files in {PACKAGE_DIR / 'meshes'}")
    print(f"[xlerobot] xlevr:    {XLEVR_DIR}")
    return 0


if __name__ == "__main__":  # `python -m xlerobot.asset`
    raise SystemExit(main())
