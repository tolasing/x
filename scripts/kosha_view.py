"""Look at Kosha: the robot alone on the blue grid (or in a world), physics running, arms at a pose.

DISPLAY=:1 isaacpy scripts/kosha_view.py --pose ready              # in a window
isaacpy scripts/kosha_view.py --headless --frames 240 --pose ready --screenshot build/kosha_ready.png
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kosha.robot import POSES  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--headless", action="store_true")
parser.add_argument("--frames", type=int, default=0, help="stop after this many frames (0: until closed)")
parser.add_argument("--pose", choices=sorted(POSES), default="stow")
parser.add_argument("--world", default="grid", help="grid, warehouse, office, hospital or hotel")
parser.add_argument("--screenshot", type=Path, help="save the last frame as a PNG")
parser.add_argument("--eye", type=float, nargs=3, default=[2.2, -1.8, 1.6], help="camera position, m")
parser.add_argument("--target", type=float, nargs=3, default=[0.0, 0.0, 0.7], help="camera target, m")
ARGS = parser.parse_args()

from kosha import app  # noqa: E402

simulation_app = app.start(ARGS.headless)
PHYSICS_DT = 1.0 / 120.0


def main() -> int:
    import numpy as np
    from isaacsim.core.utils.viewports import set_camera_view

    world, stage, sim = app.build(simulation_app, physics_dt=PHYSICS_DT, rendering_dt=1.0 / 60.0, world=ARGS.world)
    sim.place(0.0, 0.0, pose=ARGS.pose)
    if not ARGS.headless:
        set_camera_view(eye=np.array(ARGS.eye), target=np.array(ARGS.target))
    frame = 0
    while simulation_app.is_running() and (ARGS.frames == 0 or frame < ARGS.frames):
        if not world.is_playing():
            simulation_app.update()
            continue
        if not sim.articulation.is_physics_tensor_entity_valid():
            simulation_app.update()
            continue
        sim.apply_targets()
        world.step(render=True)
        frame += 1
        if frame % 120 == 0:
            p, _ = sim.base_pose()
            pitch, roll = sim.pitch_roll_deg()
            loads = sim.wheel_loads()
            print(
                f"[kosha] t={frame * PHYSICS_DT:.1f}s base z {p[2] * 1000:.1f} mm, pitch {pitch:.2f} roll {roll:.2f} "
                f"deg, wheel loads L {loads['left']:.0f} R {loads['right']:.0f} N, "
                f"mass {sim.total_mass():.2f} kg, CoM {np.round(sim.centre_of_mass(), 3).tolist()}"
            )
    if ARGS.screenshot:
        from kosha.snapshot import Snapshot

        snap = Snapshot()
        snap.aim(ARGS.eye, ARGS.target)
        print(f"[kosha] screenshot {snap.save(ARGS.screenshot, world.render)}")
    return 0


if __name__ == "__main__":
    app.run(main)
