"""PNG snapshots from a look-at camera through a Replicator render product (works headless, unlike the viewport
capture). Needs a running SimulationApp."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def look_at_matrix(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """4x4 world transform of a USD camera (looks along its -z, +y up) at ``eye`` looking at ``target``."""
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, forward)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = right, true_up, -forward, eye
    return m


class Snapshot:
    def __init__(self, path: str = "/World/SnapshotCamera", resolution=(1280, 720), focal_mm: float = 18.0) -> None:
        import omni.replicator.core as rep
        import omni.usd
        from pxr import UsdGeom

        stage = omni.usd.get_context().get_stage()
        self.camera = UsdGeom.Camera.Define(stage, path)
        self.camera.CreateFocalLengthAttr().Set(focal_mm)
        self.camera.CreateClippingRangeAttr().Set((0.05, 200.0))
        self._op = UsdGeom.Xformable(self.camera.GetPrim()).AddTransformOp()
        self.render_product = rep.create.render_product(path, resolution)
        self.annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        self.annotator.attach(self.render_product)

    def aim(self, eye, target) -> None:
        from pxr import Gf

        self._op.Set(Gf.Matrix4d(look_at_matrix(eye, target).T.tolist()))

    def rgb(self, render, frames: int = 8) -> np.ndarray:
        """Render ``frames`` times with ``render()`` (e.g. world.render), then the RGB image."""
        for _ in range(frames):
            render()
        data = np.asarray(self.annotator.get_data())
        return data[..., :3].astype(np.uint8)

    def save(self, path: Path, render, frames: int = 8) -> Path:
        from PIL import Image

        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(self.rgb(render, frames)).save(path)
        return path
