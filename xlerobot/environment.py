"""Where the XLeRobot stands: Imagine.io's SimReady homes or kitchens from Hugging Face, or any local USD.
Fetched with Hugging Face's own client against your account; both datasets are gated, so access is yours."""

from __future__ import annotations

import json
from pathlib import Path

from xlerobot.asset import ROBOT_DIR, safe_extract

ENVIRONMENT_PRIM = "/World/Environment"

# 1,000 furnished multi-room homes: four floorplans (1, 2, 3 and 4 bedrooms), each furnished 250
# ways. Entry and cabinet doors and drawers are articulated; authored and spot-checked by Imagine.io
# on Isaac Sim 6.0.1. CC BY-NC 4.0: NON-COMMERCIAL use only, commercial needs their licence.
# Gated, but automatically: accept the conditions on the dataset page and access is immediate.
HOMES_DATASET = "imagineio/PhysicalAI-SimReady-Homes"
# The dataset's commit, resolved against the Hugging Face API on 2026-11-01. A scene zip holds only
# the USD (~1 MB); its meshes and textures stream over https from Imagine.io's ungated
# PhysicalAI-SimReady-Assets at `main`, which no revision here can pin.
HOMES_REVISION = "bdeb01b4fdca55097036470dfe4f3890d934b8fb"
# The first scene in the listing. Its floorplan is unknown until it is fetched -- the index is gated
# too -- so fetch_home() prints the rooms it found.
DEFAULT_HOME = "007cce6d840062c019a336d1ddfd6483a791cd74e590d6bb254673f3fbe6d851"
HOME_DIR = ROBOT_DIR / "homes"

# 7,556 kitchen rooms, one self-contained .usdz each with a preview PNG. CC-BY-4.0, so usable
# commercially, but gated with MANUAL approval: request access, then wait for Imagine.io.
KITCHENS_DATASET = "imagineio/PhysicalAI-SimReady-Kitchens-v2"
# Resolved on 2026-11-01. Hugging Face masks a gated dataset's file hashes from anyone without
# access, so the commit is the only pin; it fixes each file's LFS pointer, and so the content.
KITCHENS_REVISION = "084557b08bd3b6e0f0a024c3ec7e6e26a69d6381"
# An L-shaped room with an island, chosen by layout name alone: look at the PNG fetched beside it.
DEFAULT_KITCHEN = "var_l_shaped_l_island_room_021c7f85"
KITCHEN_DIR = ROBOT_DIR / "kitchens"


def _download(dataset: str, revision: str, filename: str, local_dir: Path, gate: str) -> Path:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    try:
        return Path(hf_hub_download(dataset, filename, repo_type="dataset", revision=revision, local_dir=local_dir))
    except (GatedRepoError, RepositoryNotFoundError) as error:
        raise RuntimeError(
            f"Hugging Face refused {dataset}, which is gated ({gate}). Accept/request access at "
            f"https://huggingface.co/datasets/{dataset}, then log in once in this container: "
            '/isaac-sim/python.sh -c "from huggingface_hub import login; login()"'
        ) from error


def fetch_home(scene: str = DEFAULT_HOME) -> Path:
    """Download and unpack one home into ``robots/xlerobot/homes/<scene>/``; return its model.usdz."""
    gate = "automatic: accepting the conditions grants access at once"
    archive = _download(HOMES_DATASET, HOMES_REVISION, f"scenes/{scene}.zip", HOME_DIR, gate)
    unpacked = HOME_DIR / scene
    model = unpacked / "model.usdz"
    if not model.is_file():
        safe_extract(archive, unpacked)
    if not model.is_file():
        raise FileNotFoundError(f"{archive} unpacked without a model.usdz; Imagine.io changed the bundle layout")
    _report_rooms(unpacked / "metadata.json")
    print(f"[xlerobot] home {scene[:12]}: {model} (top-down view {unpacked / 'topdown.png'})", flush=True)
    return model


def _report_rooms(metadata_path: Path) -> None:
    """Name the home's rooms, read off its metadata: a 1-bedroom and a 4-bedroom share no defaults."""
    if not metadata_path.is_file():
        return
    rooms = json.loads(metadata_path.read_text()).get("rooms")
    if isinstance(rooms, list):
        names = [r.get("name") or r.get("type") or r.get("id") for r in rooms if isinstance(r, dict)]
        print(f"[xlerobot] home has {len(rooms)} rooms: {names}", flush=True)


def fetch_kitchen(scene: str = DEFAULT_KITCHEN) -> Path:
    """Download one kitchen (usdz, preview PNG, metadata) into ``robots/xlerobot/kitchens/``; return the .usdz."""
    gate = "MANUAL approval by Imagine.io"
    paths = {
        suffix: _download(KITCHENS_DATASET, KITCHENS_REVISION, f"scenes/{scene}/{scene}{suffix}", KITCHEN_DIR, gate)
        for suffix in (".usdz", ".png", "_metadata.json")
    }
    print(f"[xlerobot] kitchen {scene}: {paths['.usdz']} (preview {paths['.png']})", flush=True)
    return paths[".usdz"]


def environment_from_args(scene_usd: Path | None, kitchen_scene: str | None, home_scene: str | None) -> Path | None:
    """The scripts' three mutually exclusive flags, resolved to one USD path (or None: bare ground).
    A bare ``--home-scene``/``--kitchen-scene`` arrives as "default"."""
    if home_scene is not None:
        return fetch_home(DEFAULT_HOME if home_scene == "default" else home_scene)
    if kitchen_scene is not None:
        return fetch_kitchen(DEFAULT_KITCHEN if kitchen_scene == "default" else kitchen_scene)
    return scene_usd


def add_environment(stage, usd_path: Path) -> None:
    """Reference the environment at ``ENVIRONMENT_PRIM``, as authored: no rescale, no move."""
    from pxr import Sdf

    path = Path(usd_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"environment USD not found: {path}")
    # Absolute: Kit's stage is an anonymous layer, so a relative reference resolves against nothing
    # and composes an EMPTY prim without a word (measured: a counter with no bounds at all).
    stage.DefinePrim(Sdf.Path(ENVIRONMENT_PRIM), "Xform").GetReferences().AddReference(str(path))


def environment_bounds(stage):
    """World-space (min, max) of everything the environment draws: where the floor is, and where the robot can go."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeWorldBound(stage.GetPrimAtPath(ENVIRONMENT_PRIM)).ComputeAlignedRange()
    return tuple(box.GetMin()), tuple(box.GetMax())


if __name__ == "__main__":  # `python -m xlerobot.environment home|kitchen [scene]`: fetch only
    import sys

    kind, *scene = sys.argv[1:] or ["home"]
    (fetch_home if kind == "home" else fetch_kitchen)(*scene)
