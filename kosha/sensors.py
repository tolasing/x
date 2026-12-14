"""Kosha's sensors in the sim, at the SPEC §7 poses (the URDF frames under base_link):
- a Mid-360-like lidar: a PhysX raycast sensor (isaacsim.sensors.experimental.physics) with 20,000 rays spread over
  the Mid-360's -7..+52 deg field, mounted upside down like the real one. It hits colliders only, and its pattern is
  fixed, where the real one never repeats;
- IMUs at the lidar (the Mid-360's own) and on the chassis (the MTi-3);
- the four cameras as Replicator render products: RGB everywhere, depth on the front (Gemini 335L).
Physics sensors must be authored before world.reset(); call Sensors(...) between build_stage and World().
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from kosha.scene import WORLD_ROBOT

BASE_PRIM = f"{WORLD_ROBOT}/Geometry/base_link"
LIDAR_FRAME = "lidar_link"
LIDAR_FOV_DEG = (-7.0, 52.0)  # Mid-360's vertical field, in its own (upright) frame (§7.2)
LIDAR_POINTS_PER_FRAME = 20000  # 200k points/s at 10 Hz (§7.2)
LIDAR_RATE_HZ = 10.0
LIDAR_RANGE_M = (0.1, 40.0)  # blind zone; 40 m at 10% reflectivity (§7.2)
IMU_FRAMES = {"livox": "lidar_link", "base": "imu_link"}


@dataclass(frozen=True)
class CameraSpec:
    frame: str
    hfov_deg: float
    resolution: tuple[int, int]  # width, height
    depth: bool


# The sim renders at 640x400 to fit the 8 GB laptop GPU next to CloudXR; the real cameras run 1280x800 (§7.3, §7.4).
CAMERAS = {
    "front": CameraSpec("cam_front_link", 90.0, (640, 400), True),  # Gemini 335L depth FOV 90 x 65 deg
    "left": CameraSpec("cam_left_link", 100.0, (640, 400), False),  # OV9782 on a wide M12 lens (open item §12)
    "right": CameraSpec("cam_right_link", 100.0, (640, 400), False),
    "rear": CameraSpec("cam_rear_link", 100.0, (640, 400), False),
}
HORIZONTAL_APERTURE_MM = 20.955


def mid360_directions(n: int = LIDAR_POINTS_PER_FRAME, fov_deg=LIDAR_FOV_DEG) -> np.ndarray:
    """``n`` unit vectors spread evenly (a Fibonacci lattice) over the band of elevations ``fov_deg``, in the
    lidar's own frame. Even in solid angle, as the Mid-360's accumulated pattern is."""
    lo, hi = (math.sin(math.radians(v)) for v in fov_deg)
    i = np.arange(n) + 0.5
    z = lo + (hi - lo) * i / n
    azimuth = math.pi * (3.0 - math.sqrt(5.0)) * i
    r = np.sqrt(1.0 - z * z)
    return np.stack([r * np.cos(azimuth), r * np.sin(azimuth), z], axis=1)


def camera_rays(spec: CameraSpec, step: int = 8) -> np.ndarray:
    """Unit rays through every ``step``-th pixel of a pinhole camera in its frame (+x ahead, +z up)."""
    width, height = spec.resolution
    focal = width / 2.0 / math.tan(math.radians(spec.hfov_deg) / 2.0)
    u, v = np.meshgrid(np.arange(step / 2, width, step), np.arange(step / 2, height, step))
    rays = np.stack([np.full(u.shape, focal), -(u - width / 2.0), -(v - height / 2.0)], axis=-1).reshape(-1, 3)
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def raycaster(path: str, directions: np.ndarray, *, min_range: float, max_range: float, hit_paths: bool):
    """A PhysX raycast sensor at ``path`` (its parent must be a rigid body or a frame under one)."""
    from isaacsim.sensors.experimental.physics import Raycast, RaycastSensor

    authored = Raycast.create(
        path,
        ray_origins=np.zeros_like(directions),
        ray_directions=directions,
        min_range=min_range,
        max_range=max_range,
        output_frame="SENSOR",
        report_hit_prim_paths=hit_paths,
        translations=[[0.0, 0.0, 0.0]],
        orientations=[[1.0, 0.0, 0.0, 0.0]],
    )
    return RaycastSensor(authored)


class Sensors:
    """Create after build_stage and before World(): physics sensors are authored into the stage."""

    def __init__(self, *, lidar: bool = True, imus: bool = True, cameras=tuple(CAMERAS), hit_paths: bool = False):
        self.lidar = None
        if lidar:
            self.lidar = raycaster(
                f"{BASE_PRIM}/{LIDAR_FRAME}/mid360",
                mid360_directions(),
                min_range=LIDAR_RANGE_M[0],
                max_range=LIDAR_RANGE_M[1],
                hit_paths=hit_paths,
            )
        self.imus = {}
        if imus:
            from isaacsim.sensors.experimental.physics import IMU, IMUSensor

            for name, frame in IMU_FRAMES.items():
                self.imus[name] = IMUSensor(
                    IMU.create(
                        f"{BASE_PRIM}/{frame}/imu_{name}",
                        translations=[[0.0, 0.0, 0.0]],
                        orientations=[[1.0, 0.0, 0.0, 0.0]],
                    )
                )
        self.cameras = {name: _Camera(name, CAMERAS[name]) for name in cameras}

    def lidar_points(self) -> tuple[np.ndarray, list[str]]:
        """The latest scan in lidar_link: (N, 3) hit points of the rays that hit, and their prim paths."""
        data = self.lidar.get_data()
        depths = np.asarray(data["depths"], dtype=np.float64)
        hits = np.asarray(data["hit_positions"], dtype=np.float64).reshape(-1, 3)
        valid = np.isfinite(depths) & (depths > LIDAR_RANGE_M[0]) & (depths < LIDAR_RANGE_M[1])
        paths = list(data["hit_prim_paths"]) if data["hit_prim_paths"] is not None else []
        if paths:
            paths = [p for p, ok in zip(paths, valid) if ok]
        return hits[valid], paths

    def imu(self, name: str) -> dict:
        return self.imus[name].get_data()


class _Camera:
    """A USD camera under a URDF camera frame and its render product with RGB (and depth) annotators."""

    def __init__(self, name: str, spec: CameraSpec) -> None:
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, UsdGeom

        stage = omni.usd.get_context().get_stage()
        path = f"{BASE_PRIM}/{spec.frame}/camera"
        camera = UsdGeom.Camera.Define(stage, path)
        width, height = spec.resolution
        camera.CreateHorizontalApertureAttr().Set(HORIZONTAL_APERTURE_MM)
        camera.CreateVerticalApertureAttr().Set(HORIZONTAL_APERTURE_MM * height / width)
        camera.CreateFocalLengthAttr().Set(HORIZONTAL_APERTURE_MM / 2.0 / math.tan(math.radians(spec.hfov_deg) / 2.0))
        camera.CreateClippingRangeAttr().Set((0.05, 100.0))
        # The frame looks along +x with +z up; a USD camera looks along its -z with +y up. Columns: the camera's
        # x, y, z in the frame. USD matrices are row-vector, hence the transpose.
        m = np.eye(4)
        m[:3, :3] = np.column_stack([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])
        UsdGeom.Xformable(camera.GetPrim()).AddTransformOp().Set(Gf.Matrix4d(m.T.tolist()))
        self.name, self.spec, self.path = name, spec, path
        self.render_product = rep.create.render_product(path, spec.resolution)
        self.rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        self.rgb.attach(self.render_product)
        self.depth = None
        if spec.depth:
            self.depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
            self.depth.attach(self.render_product)

    def intrinsics(self) -> tuple[float, float, float, float]:
        width, height = self.spec.resolution
        f = width / 2.0 / math.tan(math.radians(self.spec.hfov_deg) / 2.0)
        return f, f, width / 2.0, height / 2.0

    def image(self) -> np.ndarray:
        return np.asarray(self.rgb.get_data())[..., :3].astype(np.uint8)

    def depth_m(self) -> np.ndarray:
        return np.asarray(self.depth.get_data(), dtype=np.float32)
