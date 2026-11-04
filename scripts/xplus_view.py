"""Look at the SO-101 Plus robot: alone on Isaac Sim's default blue grid, arms at ready or held straight out
with a payload, springs on, physics running until the window is closed."""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from xplus.arm import GEOMETRIES  # noqa: E402
from xplus.servos import CONFIGS, DEFAULT_CONFIG  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", choices=GEOMETRIES, default="so101", help="SO-101 URDF, or the spec's model")
    parser.add_argument("--config", choices=sorted(CONFIGS), default=DEFAULT_CONFIG, help="servo configuration")
    parser.add_argument("--spring", type=float, default=None, help="J2/J3 springs (fraction); default: the config's")
    parser.add_argument("--pose", choices=("ready", "extended"), default="ready", help="both arms' pose")
    parser.add_argument("--payload", type=float, default=0.0, help="kg in each hand")
    parser.add_argument("--clamp", choices=("rated", "stall"), default="stall", help="servo torque limit")
    parser.add_argument("--headless", action="store_true", help="no window (with --frames, a smoke run)")
    parser.add_argument("--frames", type=int, default=0, help="stop after this many frames; 0 = when closed")
    parser.add_argument("--screenshot", type=Path, default=None, help="save the viewport to this PNG at the last frame")
    return parser.parse_args()


ARGS = _parse_args()
sys.stdout.reconfigure(line_buffering=True)

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp(
    {"headless": ARGS.headless, "renderer": "RaytracedLighting", "width": 1600, "height": 900},
    experience="/isaac-sim/apps/isaacsim.exp.full.kit",
)

from xplus.arm import ASSUMED_EMPTY_PAYLOAD_KG  # noqa: E402
from xplus.robot import SIDES, build_robot, write_robot_usd  # noqa: E402
from xplus.scene import build_stage  # noqa: E402
from xplus.sim import RobotSim  # noqa: E402

PHYSICS_DT = 1.0 / 240.0


def main() -> int:
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.rendering_manager import ViewportManager
    from isaacsim.core.simulation_manager import SimulationManager

    config = CONFIGS[ARGS.config]
    robot = build_robot(ARGS.geometry, config)
    usd_path, _ = write_robot_usd(robot)
    print(f"[xplus] {ARGS.geometry} {config.name} ({config.title}): {usd_path}")
    SimulationManager.switch_physics_engine("physx", verbose=True)
    context = omni.usd.get_context()
    context.new_stage()
    for _ in range(4):
        simulation_app.update()
    stage = context.get_stage()
    build_stage(stage, usd_path)
    for _ in range(8):
        simulation_app.update()
    ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=[1.6, -1.4, 1.3], target=[0.0, 0.0, 0.6])

    world = World(physics_dt=PHYSICS_DT, rendering_dt=PHYSICS_DT * 4)
    spring = config.spring if ARGS.spring is None else ARGS.spring
    sim = RobotSim(world, stage, robot, spring=spring, render=False)
    sim.reset()
    pose = robot.ready()
    if ARGS.pose == "extended":
        for side in SIDES:
            pose.update({f"{side}_{name}": value for name, value in robot.arm.extended.items()})
    print(
        f"[xplus] {ARGS.pose}, {ARGS.payload} kg in each hand, {ARGS.clamp} clamps, springs {spring:.0%}; "
        "close the window to quit"
    )

    def start() -> None:
        sim.go(pose, teleport=True)
        for side in SIDES:
            sim.clamp_arm(side, ARGS.clamp)
            sim.set_payload(side, max(ARGS.payload, ASSUMED_EMPTY_PAYLOAD_KG))

    start()
    frame, restart = 0, False
    while simulation_app.is_running() and (ARGS.frames == 0 or frame < ARGS.frames):
        if not world.is_playing():
            # Paused, just show it. Stopped in the GUI, PhysX's views are gone: start over on Play.
            restart = restart or world.is_stopped()
            world.render()
            continue
        if restart:
            sim.reset()
            start()
            restart = False
        sim.step(4)
        if not ARGS.headless or ARGS.screenshot:
            world.render()
        frame += 1
    if ARGS.screenshot:
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

        ARGS.screenshot.parent.mkdir(parents=True, exist_ok=True)
        capture_viewport_to_file(get_active_viewport(), str(ARGS.screenshot.resolve()))
        for _ in range(30):  # the capture lands a few frames later
            world.render()
        print(f"[xplus] viewport saved to {ARGS.screenshot}")
    held = {side: sim.payload_position(side).round(3).tolist() for side in SIDES}
    print(f"[xplus] after {frame} frames the hands are at {held}")
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
