"""RoboCasa kitchens as USD, fetched through Lightwheel's own SDK and referenced into the stage.
RoboCasa itself is MuJoCo-only; Lightwheel's rebuild of its kitchens for Isaac is the one USD source."""

from __future__ import annotations

from pathlib import Path

KITCHEN_PRIM = "/World/Kitchen"

# Not in Isaac Sim's image: `/isaac-sim/python.sh -m pip install lightwheel-sdk==1.0.3`.
LIGHTWHEEL_SDK_VERSION = "1.0.3"
SCENE = "robocasakitchen"
BACKEND = "robocasa"
# RoboCasa's 10 layouts x 10 styles; the ids are Lightwheel's, and they are the API's arguments.
DEFAULT_LAYOUT_ID = 1
DEFAULT_STYLE_ID = 1
# Each kitchen is a versioned build on Lightwheel's side. Resolved against their API on
# 2026-11-01; a (layout, style) not listed here is fetched at whatever is current and the
# version it got is printed, to be pinned here.
PINNED_VERSIONS = {(1, 1): "acb222b6-751f-4bc3-b161-ebe031ffb494"}


def _floorplan_loader():
    try:
        import lightwheel_sdk
        from lightwheel_sdk.loader import floorplan_loader
    except ImportError as error:
        raise RuntimeError(
            "RoboCasa kitchens come through Lightwheel's SDK, which Isaac Sim does not ship: "
            f"/isaac-sim/python.sh -m pip install lightwheel-sdk=={LIGHTWHEEL_SDK_VERSION}"
        ) from error
    if lightwheel_sdk.__version__ != LIGHTWHEEL_SDK_VERSION:
        raise RuntimeError(
            f"lightwheel-sdk {lightwheel_sdk.__version__} is installed; this was written against "
            f"{LIGHTWHEEL_SDK_VERSION}. Install that, or re-check xlerobot/kitchen.py against the new one"
        )
    return floorplan_loader


def fetch_kitchen(layout_id: int = DEFAULT_LAYOUT_ID, style_id: int = DEFAULT_STYLE_ID) -> tuple[Path, dict]:
    """The kitchen's USD path in the SDK's cache (~/.cache/lightwheel_sdk/floorplan/) and its metadata.
    If the API refuses without an account, ``lightwheel login`` once caches a token the SDK reuses."""
    pinned = PINNED_VERSIONS.get((layout_id, style_id))
    future = _floorplan_loader().acquire_usd(
        layout_id=layout_id, style_id=style_id, scene=SCENE, backend=BACKEND, version=pinned
    )
    usd_path, metadata = future.result()
    got = (metadata.get("layout_id"), metadata.get("style_id"))
    if got != (layout_id, style_id):
        raise RuntimeError(f"asked Lightwheel for layout/style {(layout_id, style_id)}, got {got}")
    if pinned is not None and metadata.get("version_id") != pinned:
        raise RuntimeError(f"pinned kitchen version {pinned}, Lightwheel served {metadata.get('version_id')}")
    if pinned is None:
        print(
            f"[xlerobot] kitchen {(layout_id, style_id)} is unpinned; it resolved to version "
            f"{metadata.get('version_id')} -- add that to PINNED_VERSIONS in xlerobot/kitchen.py",
            flush=True,
        )
    return Path(usd_path), metadata


def add_kitchen(stage, usd_path: Path) -> None:
    """Reference the kitchen at ``KITCHEN_PRIM``, as authored: no rescale, no move."""
    from pxr import Sdf

    stage.DefinePrim(Sdf.Path(KITCHEN_PRIM), "Xform").GetReferences().AddReference(str(usd_path))


def kitchen_bounds(stage):
    """World-space (min, max) of everything the kitchen draws: where the floor is, and where the robot can go."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeWorldBound(stage.GetPrimAtPath(KITCHEN_PRIM)).ComputeAlignedRange()
    return tuple(box.GetMin()), tuple(box.GetMax())
