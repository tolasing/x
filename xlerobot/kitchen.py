"""Kitchens for the XLeRobot: Imagine.io's SimReady kitchen rooms from Hugging Face, or any local USD.
Fetched with Hugging Face's own client against your account; the dataset is gated, so access is yours to request."""

from __future__ import annotations

from pathlib import Path

from xlerobot.asset import ROBOT_DIR

KITCHEN_PRIM = "/World/Kitchen"
KITCHEN_DIR = ROBOT_DIR / "kitchens"

# 7,556 complete kitchen rooms (single-wall, galley, L, U, G, with and without islands), one
# self-contained .usdz each with a preview PNG and a metadata JSON. CC-BY-4.0, by Imagine.io.
# Gated with MANUAL approval: request access on the dataset page, then export HF_TOKEN.
DATASET = "imagineio/PhysicalAI-SimReady-Kitchens-v2"
# The dataset's commit, resolved against the Hugging Face API on 2026-11-01. Every file is fetched
# at it, and a commit fixes each file's LFS pointer, so this pins the content too. (Hugging Face
# masks a gated dataset's file hashes from anyone without access, so none could be pinned here.)
DATASET_REVISION = "084557b08bd3b6e0f0a024c3ec7e6e26a69d6381"
# An L-shaped room with an island: two counter runs and floor to drive between them. Chosen by
# layout name alone -- the preview is gated too -- so look at the PNG fetched beside it.
DEFAULT_SCENE = "var_l_shaped_l_island_room_021c7f85"


def fetch_kitchen(scene: str = DEFAULT_SCENE) -> Path:
    """Download one scene (usdz, preview PNG, metadata) into ``robots/xlerobot/kitchens/`` and
    return the .usdz. Raises with the fix spelled out when the gate refuses."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    paths = {}
    for suffix in (".usdz", ".png", "_metadata.json"):
        filename = f"scenes/{scene}/{scene}{suffix}"
        try:
            paths[suffix] = Path(
                hf_hub_download(
                    DATASET, filename, repo_type="dataset", revision=DATASET_REVISION, local_dir=KITCHEN_DIR
                )
            )
        except (GatedRepoError, RepositoryNotFoundError) as error:
            raise RuntimeError(
                f"Hugging Face refused {DATASET}: it is gated with manual approval. Request access at "
                f"https://huggingface.co/datasets/{DATASET}, then `export HF_TOKEN=hf_...` (a read token "
                "from the account that was granted access) and run again"
            ) from error
    usdz = paths[".usdz"]
    print(f"[xlerobot] kitchen {scene}: {usdz} (preview {paths['.png']})", flush=True)
    return usdz


def add_kitchen(stage, usd_path: Path) -> None:
    """Reference the kitchen at ``KITCHEN_PRIM``, as authored: no rescale, no move."""
    from pxr import Sdf

    path = Path(usd_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"kitchen USD not found: {path}")
    # Absolute: Kit's stage is an anonymous layer, so a relative reference resolves against nothing
    # and composes an EMPTY prim without a word (measured: a counter with no bounds at all).
    stage.DefinePrim(Sdf.Path(KITCHEN_PRIM), "Xform").GetReferences().AddReference(str(path))


def kitchen_bounds(stage):
    """World-space (min, max) of everything the kitchen draws: where the floor is, and where the robot can go."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeWorldBound(stage.GetPrimAtPath(KITCHEN_PRIM)).ComputeAlignedRange()
    return tuple(box.GetMin()), tuple(box.GetMax())


if __name__ == "__main__":  # `python -m xlerobot.kitchen [scene]`: fetch only
    import sys

    fetch_kitchen(*sys.argv[1:2])
