"""Launch only the Seeed Studio reBot B601-RS in Isaac Sim with Newton.

Run inside the Newton branch's Isaac Sim 6.0.1 container:

    /isaac-sim/python.sh scripts/launch_rebot_b601.py

The official robot asset is downloaded and pinned on first launch. The stage
contains the robot and the physics scene required by Isaac Sim—no factory,
ground, props, controllers, networking, or physical-hardware integration.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from isaacsim import SimulationApp


REPO_ROOT = Path(__file__).resolve().parent.parent
ASSET_CHECKOUT = REPO_ROOT / "robots" / "rebot_b601" / "upstream"
ASSET_RELATIVE_DIR = Path("usd") / "reBot_B601_DM"
ASSET_PATH = ASSET_CHECKOUT / ASSET_RELATIVE_DIR / "reBot_B601_DM.usda"
UPSTREAM_URL = "https://github.com/Seeed-Projects/reBot-Isaacsim.git"
UPSTREAM_REVISION = "c3ee253ca113ea3514da442684ef5d4894219374"
ROBOT_PRIM_PATH = "/World/reBotB601"


def ensure_robot_asset() -> Path:
    """Fetch the pinned official USD bundle when it is not cached locally."""
    if ASSET_PATH.is_file():
        return ASSET_PATH

    if ASSET_CHECKOUT.exists() and not (ASSET_CHECKOUT / ".git").is_dir():
        raise RuntimeError(
            f"Incomplete reBot asset checkout at {ASSET_CHECKOUT}. "
            "Remove that directory and launch again."
        )

    if not ASSET_CHECKOUT.exists():
        ASSET_CHECKOUT.parent.mkdir(parents=True, exist_ok=True)
        print(f"[rebot_b601] Fetching official asset into {ASSET_CHECKOUT}", flush=True)
        subprocess.run(
            ["git", "clone", "--filter=blob:none", "--no-checkout", UPSTREAM_URL, str(ASSET_CHECKOUT)],
            check=True,
        )
    subprocess.run(
        ["git", "-C", str(ASSET_CHECKOUT), "checkout", UPSTREAM_REVISION, "--", str(ASSET_RELATIVE_DIR)],
        check=True,
    )
    if not ASSET_PATH.is_file():
        raise FileNotFoundError(f"B601 USD was not found after download: {ASSET_PATH}")
    return ASSET_PATH


def main() -> None:
    asset_path = ensure_robot_asset()
    simulation_app = SimulationApp(
        {
            "headless": False,
            "renderer": "RaytracedLighting",
            "width": 960,
            "height": 540,
            "multi_gpu": False,
            "limit_cpu_threads": 8,
        }
    )

    try:
        from isaacsim.core.api import World
        from isaacsim.core.utils.stage import add_reference_to_stage
        from isaacsim.core.utils.viewports import set_camera_view

        from newton_backend import enable_newton_physics

        if not enable_newton_physics():
            raise RuntimeError("Could not enable the Isaac Sim Newton physics backend")

        world = World()
        add_reference_to_stage(usd_path=str(asset_path), prim_path=ROBOT_PRIM_PATH)
        world.reset()

        for _ in range(3):
            simulation_app.update()
        set_camera_view(
            eye=[0.9, 0.9, 0.75],
            target=[0.0, 0.0, 0.35],
            camera_prim_path="/OmniverseKit_Persp",
        )

        print(f"[rebot_b601] Loaded {ROBOT_PRIM_PATH} with Newton physics", flush=True)
        while simulation_app.is_running():
            world.step(render=True)
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
