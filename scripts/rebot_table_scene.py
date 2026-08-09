"""Load a minimal B601 table scene.

This entrypoint loads only the assembled reBot B601, a table, and one fruit.

GUI::

    /isaac-sim/python.sh scripts/rebot_table_scene.py

Headless load check::

    /isaac-sim/python.sh scripts/rebot_table_scene.py --headless
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from isaacsim import SimulationApp


REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "scene" / "rebot_table_scene.yaml"


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Load, step briefly, and exit.")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    return parser.parse_args()


ARGS = _args()
simulation_app = SimulationApp(
    {
        "headless": ARGS.headless,
        "renderer": "RaytracedLighting",
        "width": 960,
        "height": 540,
        "multi_gpu": False,
        "limit_cpu_threads": 8,
    }
)

import omni.usd  # noqa: E402
import yaml  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.api.objects import FixedCuboid  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: E402
from isaacsim.core.utils.viewports import set_camera_view  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdLux  # noqa: E402

from launch_rebot_b601 import ROBOT_PRIM_PATH, ensure_robot_asset  # noqa: E402


def _fixed_box(world: World, path: str, position: list[float], size: list[float], color: list[float]) -> None:
    world.scene.add(
        FixedCuboid(
            prim_path=path,
            name=path.rsplit("/", 1)[-1],
            position=np.asarray(position, dtype=np.float32),
            size=1.0,
            scale=np.asarray(size, dtype=np.float32),
            color=np.asarray(color, dtype=np.float32),
        )
    )


def _build_table(world: World, cfg: dict) -> None:
    table = cfg["table"]
    cx, cy = table["center"]
    sx, sy, sz = table["size"]
    top_z = float(table["top_z"])
    color = table["color"]
    _fixed_box(world, "/World/Table/Top", [cx, cy, top_z - sz / 2], [sx, sy, sz], color)

    leg_size = table["leg_size"]
    inset = float(table["leg_inset"])
    leg_z = (top_z - sz) / 2
    for index, (x_sign, y_sign) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1)), start=1):
        x = cx + x_sign * (sx / 2 - inset)
        y = cy + y_sign * (sy / 2 - inset)
        _fixed_box(world, f"/World/Table/Leg{index}", [x, y, leg_z], [leg_size, leg_size, top_z - sz], color)


def _create_fruit_mesh(root_path: str, mesh_path: str, position: np.ndarray, scale: np.ndarray, color: np.ndarray) -> None:
    """Create a closed low-poly UV sphere without relying on optional Mesh APIs."""
    stage = omni.usd.get_context().get_stage()
    root = UsdGeom.Xform.Define(stage, Sdf.Path(root_path))
    root.AddTranslateOp().Set(Gf.Vec3d(*position.tolist()))
    mesh = UsdGeom.Mesh.Define(stage, Sdf.Path(mesh_path))
    rings, segments = 10, 20
    points = [Gf.Vec3f(0.0, 0.0, float(scale[2]))]
    for ring in range(1, rings):
        phi = np.pi * ring / rings
        for segment in range(segments):
            theta = 2.0 * np.pi * segment / segments
            points.append(
                Gf.Vec3f(
                    float(scale[0] * np.sin(phi) * np.cos(theta)),
                    float(scale[1] * np.sin(phi) * np.sin(theta)),
                    float(scale[2] * np.cos(phi)),
                )
            )
    points.append(Gf.Vec3f(0.0, 0.0, float(-scale[2])))
    bottom_index = len(points) - 1
    counts, indices = [], []
    for segment in range(segments):
        nxt = (segment + 1) % segments
        counts.append(3)
        indices.extend([0, 1 + nxt, 1 + segment])
    for ring in range(rings - 2):
        start = 1 + ring * segments
        next_start = start + segments
        for segment in range(segments):
            nxt = (segment + 1) % segments
            counts.append(4)
            indices.extend([start + segment, start + nxt, next_start + nxt, next_start + segment])
    last = 1 + (rings - 2) * segments
    for segment in range(segments):
        nxt = (segment + 1) % segments
        counts.append(3)
        indices.extend([last + segment, last + nxt, bottom_index])
    mesh.CreatePointsAttr().Set(points)
    mesh.CreateFaceVertexCountsAttr().Set(counts)
    mesh.CreateFaceVertexIndicesAttr().Set(indices)
    mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([Gf.Vec3f(*color.tolist())])


def _build_fruit(cfg: dict) -> object:
    fruit_cfg = cfg["fruit"]
    fruit_root = "/World/Fruit"
    mesh_path = f"{fruit_root}/VisualMesh"
    position = np.asarray(fruit_cfg["position"], dtype=np.float32)
    scale = np.asarray(fruit_cfg["scale"], dtype=np.float32)
    color = np.asarray(fruit_cfg["color"], dtype=np.float32)

    _create_fruit_mesh(fruit_root, mesh_path, position, scale, color)
    return omni.usd.get_context().get_stage().GetPrimAtPath(fruit_root)


def _build_scene(cfg: dict) -> tuple[World, object | None]:
    # Let World own the Kit-created stage, matching the official Isaac Sim
    # standalone examples and avoiding an asynchronous stage replacement.
    simulation_app.update()
    world = World()
    add_reference_to_stage(usd_path=str(ensure_robot_asset()), prim_path=ROBOT_PRIM_PATH)
    robot_prim = omni.usd.get_context().get_stage().GetPrimAtPath(ROBOT_PRIM_PATH)
    physics_variant = robot_prim.GetVariantSets().GetVariantSet("Physics")
    if not physics_variant.SetVariantSelection("none"):
        raise RuntimeError("Could not select the B601 visual-only Physics variant")
    _build_table(world, cfg)
    fruit = _build_fruit(cfg)

    stage = omni.usd.get_context().get_stage()
    dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/DomeLight"))
    dome.CreateIntensityAttr(450.0)
    dome.CreateColorAttr(Gf.Vec3f(0.94, 0.96, 1.0))

    world.reset()
    for _ in range(3):
        world.step(render=True)
    set_camera_view(eye=[1.35, 1.15, 0.95], target=[0.28, 0.0, 0.32], camera_prim_path="/OmniverseKit_Persp")
    return world, fruit


def main() -> None:
    with ARGS.config.open() as handle:
        cfg = yaml.safe_load(handle)
    world, fruit = _build_scene(cfg)
    print("[scene] B601 table scene loaded: robot + table + fruit", flush=True)
    print(f"[scene] fruit prim=/World/Fruit loaded={'yes' if fruit is not None else 'no'}", flush=True)
    try:
        while simulation_app.is_running():
            world.step(render=True)
            if ARGS.headless:
                break
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
