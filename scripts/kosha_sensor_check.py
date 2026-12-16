"""Do Kosha's cameras see what SPEC §7.10 says? PhysX raycasts at the SPEC §7.7 poses, no rendering; exit 1 on any
FAIL. Saves a top-down floor-coverage map, one panel per camera, to build/kosha_coverage.png.

    isaacpy scripts/kosha_sensor_check.py --headless

1. all cameras together: the nearest floor seen straight ahead (<= 1.05 m, the front camera's own geometry), and
   within 30 deg of forward and all round (reported);
2. each camera's pixels that land on the robot, arms stowed and at ready (reported).
Cameras are modelled as rays through every 4th pixel of their pinhole models (kosha/sensors.py CAMERAS). There is no
lidar: Kosha is teleoperated only (SPEC §1 R9, §7.2).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--headless", action="store_true")
parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "build" / "kosha_coverage.png")
ARGS = parser.parse_args()

from kosha import app  # noqa: E402

simulation_app = app.start(ARGS.headless)

import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from kosha.robot import FRAME_LENGTH_M, SENSOR_FRAMES, WHEEL_Y_M  # noqa: E402
from kosha.scene import WORLD_ROBOT  # noqa: E402
from kosha.sensors import BASE_PRIM, CAMERAS, camera_rays, raycaster  # noqa: E402

PHYSICS_DT = 1.0 / 120.0
PIXEL_STEP = 4
CAMERA_RANGE_M = 30.0
FLOOR_Z_M = 0.01  # a hit below this is on the floor
SECTOR_DEG = 10.0
FRONT_DEG = 30.0  # either side of straight ahead, for the blind radius
REQUIRED = {
    "front_floor_m": 1.05,  # straight ahead: the front camera's lowest ray, 1.03 m from base_link (§7.3)
}
SENSOR_LABELS = {
    "front": "front RGB-D",
    "left": "left camera",
    "right": "right camera",
    "rear": "rear camera",
}


def frame_pose(name: str) -> tuple[np.ndarray, np.ndarray]:
    x, y, z, roll, pitch, yaw = SENSOR_FRAMES[name]
    return np.array([x, y, z]), Rotation.from_euler("xyz", [roll, pitch, yaw]).as_matrix()


def main() -> int:
    rays = {}

    def make_sensors(stage) -> None:
        for name, spec in CAMERAS.items():
            rays[name] = (
                spec.frame,
                CAMERA_RANGE_M,
                raycaster(
                    f"{BASE_PRIM}/{spec.frame}/coverage",
                    camera_rays(spec, PIXEL_STEP),
                    min_range=0.05,
                    max_range=CAMERA_RANGE_M,
                    hit_paths=True,
                ),
            )

    world, stage, sim = app.build(
        simulation_app, physics_dt=PHYSICS_DT, render=not ARGS.headless, before_reset=make_sensors
    )
    failures = []

    def check(ok: bool, msg: str) -> None:
        print(("PASS: " if ok else "FAIL: ") + msg, flush=True)
        if not ok:
            failures.append(msg)

    def scan(pose: str) -> dict[str, dict]:
        """Every camera's rays in base_link: hit points, and which hit the robot or the floor."""
        sim.place(0.0, 0.0, pose=pose)
        sim.step(int(1.5 / PHYSICS_DT))
        base_p, base_r = sim.base_pose()
        out = {}
        for name, (frame, max_range, caster) in rays.items():
            data = caster.get_data()
            depths = np.asarray(data["depths"], dtype=np.float64)
            local = np.asarray(data["hit_positions"], dtype=np.float64).reshape(-1, 3)
            paths = [str(p) for p in data["hit_prim_paths"]]
            if len(paths) != len(depths) or len(local) != len(depths):
                raise RuntimeError(f"{name}: {len(depths)} depths, {len(local)} points, {len(paths)} paths")
            hit = np.isfinite(depths) & (depths > 0.0) & (depths < 0.999 * max_range)
            frame_p, frame_r = frame_pose(frame)
            in_base = frame_p + local @ frame_r.T  # SENSOR frame -> base_link
            world_z = (base_p + in_base @ base_r.T)[:, 2]
            robot = np.array([hit[i] and paths[i].startswith(WORLD_ROBOT) for i in range(len(paths))], dtype=bool)
            floor = hit & ~robot & (world_z < FLOOR_Z_M)
            parts: dict[str, int] = {}
            for i in np.flatnonzero(robot):
                part = paths[i][len(WORLD_ROBOT) :].split("/")[-1]
                parts[part] = parts.get(part, 0) + 1
            out[name] = {
                "points": in_base,
                "hit": hit,
                "robot": robot,
                "floor": floor,
                "rays": len(depths),
                "parts": dict(sorted(parts.items(), key=lambda kv: -kv[1])),
            }
        return out

    stowed, ready = scan("stow"), scan("ready")

    def nearest_floor(data: dict, names) -> np.ndarray:
        """Per sector (centre angle from +x, CCW), the nearest floor point any of ``names`` sees [m]; inf if none."""
        sectors = np.full(int(360 / SECTOR_DEG), np.inf)
        for name in names:
            d = data[name]
            p = d["points"][d["floor"]]
            if len(p) == 0:
                continue
            r = np.hypot(p[:, 0], p[:, 1])
            k = (np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360.0 // SECTOR_DEG).astype(int)
            np.minimum.at(sectors, k, r)
        return sectors

    # 1. all cameras: the nearest floor seen straight ahead, and round the robot ------------------------------------
    centres = (np.arange(int(360 / SECTOR_DEG)) + 0.5) * SECTOR_DEG
    all_floor = nearest_floor(stowed, list(rays))
    off_front = np.abs((centres + 180.0) % 360.0 - 180.0)
    ahead = float(all_floor[off_front <= SECTOR_DEG].max())
    blind = float(all_floor[off_front <= FRONT_DEG].max())
    check(
        ahead <= REQUIRED["front_floor_m"],
        f"the cameras see the floor straight ahead from {ahead:.2f} m (limit {REQUIRED['front_floor_m']} m); within "
        f"+-{FRONT_DEG:g} deg of forward from {blind:.2f} m; all round {all_floor.min():.2f}-{all_floor.max():.2f} m",
    )
    print(
        f"       nearest floor seen by any camera, per {SECTOR_DEG:g} deg from forward (CCW): "
        f"{np.round(all_floor, 2).tolist()}"
    )

    # 2. each camera's view of the robot ---------------------------------------------------------------------------
    for label, data in (("stowed", stowed), ("ready", ready)):
        seen = ", ".join(
            f"{SENSOR_LABELS[name]} {100 * data[name]['robot'].sum() / data[name]['rays']:.1f}%" for name in rays
        )
        print(f"       pixels on the robot, arms {label}: {seen}")

    _draw(stowed, ARGS.out, blind)
    print(f"[kosha] coverage map {ARGS.out}")
    print(f"[kosha] sensor check: {'FAIL' if failures else 'PASS'} ({len(failures)} failed)")
    return 1 if failures else 0


def _draw(data: dict, path: Path, blind_m: float) -> None:
    """Small multiples: one panel per camera and one for all together, floor points seen, top down, forward up."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, recessive, mark = "#1f1f1f", "#b4b4b4", "#257de0"
    panels = [*SENSOR_LABELS, "all"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.4), dpi=110)
    for ax in axes.flat[len(panels) :]:
        ax.set_visible(False)
    half = 4.0
    for ax, name in zip(axes.flat, panels):
        names = list(SENSOR_LABELS) if name == "all" else [name]
        for n in names:
            d = data[n]
            p = d["points"][d["floor"]]
            p = p[(np.abs(p[:, 0]) < half) & (np.abs(p[:, 1]) < half)]
            ax.scatter(-p[:, 1], p[:, 0], s=0.6, c=mark, linewidths=0, rasterized=True)  # forward up, left left
        for radius in (1.0, 2.0, 3.0):
            ax.add_patch(plt.Circle((0, 0), radius, fill=False, color=recessive, lw=0.8))
            ax.text(radius * 0.71, radius * 0.71, f"{radius:g} m", color="#6b6b6b", fontsize=7)
        ax.add_patch(
            plt.Rectangle(
                (-WHEEL_Y_M - 0.025, -FRAME_LENGTH_M / 2),
                2 * WHEEL_Y_M + 0.05,
                FRAME_LENGTH_M,
                fill=False,
                color=ink,
                lw=1,
            )
        )
        if name == "all":
            ax.add_patch(plt.Circle((0, 0), blind_m, fill=False, color=ink, lw=1.2, ls="--"))
            ax.text(0.05, blind_m + 0.08, f"floor within ±30° from {blind_m:.2f} m", color=ink, fontsize=8)
        ax.set_title("all cameras" if name == "all" else SENSOR_LABELS[name], color=ink, fontsize=10, loc="left")
        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)
        ax.set_aspect("equal")
        ax.tick_params(colors="#6b6b6b", labelsize=7)
        for spine in ax.spines.values():
            spine.set_color(recessive)
    fig.suptitle("Kosha: floor seen by each camera, arms stowed (top down, forward up, metres)", color=ink, fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    app.run(main)
