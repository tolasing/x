"""Kosha's sensors in the sim, at the SPEC §7 poses (the URDF frames under base_link):
- an IMU on the chassis (the MTi-3);
- the four cameras as Replicator render products: RGB everywhere, depth on the front (Gemini 335L).
No lidar: Kosha is teleoperated only (SPEC §1 R9, §7.2). raycaster() is kept for scripts/kosha_sensor_check.py.
Physics sensors must be authored before world.reset(); call Sensors(...) between build_stage and World().
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from kosha.scene import WORLD_ROBOT

BASE_PRIM = f"{WORLD_ROBOT}/Geometry/base_link"
IMU_FRAMES = {"base": "imu_link"}  # the MTi-3 (§7.5)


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


def camera_specs(resolution: tuple[int, int] | None = None) -> dict[str, CameraSpec]:
    """CAMERAS, each rendered at ``resolution`` (width, height) instead if given. The horizontal field stays; the
    vertical one follows the aspect, so keep it 16:10."""
    if resolution is None:
        return dict(CAMERAS)
    width, height = (int(v) for v in resolution)
    return {name: replace(spec, resolution=(width, height)) for name, spec in CAMERAS.items()}


def camera_rays(spec: CameraSpec, step: int = 8) -> np.ndarray:
    """Unit rays through every ``step``-th pixel of a pinhole camera in its frame (+x ahead, +z up)."""
    width, height = spec.resolution
    focal = width / 2.0 / math.tan(math.radians(spec.hfov_deg) / 2.0)
    u, v = np.meshgrid(np.arange(step / 2, width, step), np.arange(step / 2, height, step))
    rays = np.stack([np.full(u.shape, focal), -(u - width / 2.0), -(v - height / 2.0)], axis=-1).reshape(-1, 3)
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def raycaster(path: str, directions: np.ndarray, *, min_range: float, max_range: float, hit_paths: bool):
    """A PhysX raycast sensor at ``path`` (its parent must be a rigid body or a frame under one), every ray cast
    every physics step."""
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
    """Create after build_stage and before World(): physics sensors are authored into the stage. ``cameras`` are
    names in ``specs`` (default CAMERAS; camera_specs() for another resolution)."""

    def __init__(self, *, imus: bool = True, cameras=tuple(CAMERAS), specs=None):
        specs = CAMERAS if specs is None else specs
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
        self.cameras = {name: _Camera(name, specs[name]) for name in cameras}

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
