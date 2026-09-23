"""Shading normals for STL-derived meshes, shared by every arm on this project.
The STL importer authors no normals at all, so Hydra falls back to smooth vertex-averaged shading that blurs every hard edge of a machined part."""

from __future__ import annotations

from pathlib import Path


def crease_normals(points, faces, crease_degrees: float = 40.0):
    """Per-face-vertex shading normals with a crease angle. Pure numpy.
    Weighted by the angle each face subtends at the vertex, not by area, which rounds edges that should stay hard."""
    import numpy as np

    vertices = np.asarray(points, dtype=np.float64)
    triangles = np.asarray(faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"points must be (V, 3), got {vertices.shape}")
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError(f"faces must be (F, 3), got {triangles.shape}")
    if triangles.size and (triangles.min() < 0 or triangles.max() >= len(vertices)):
        raise ValueError("faces index points that do not exist")
    if not 0.0 < crease_degrees < 180.0:
        raise ValueError(f"crease_degrees must be in (0, 180), got {crease_degrees}")
    threshold = float(np.cos(np.radians(crease_degrees)))

    def normalized(vectors, fallback=(0.0, 0.0, 1.0)):
        """Unit vectors, with degenerate ones given a direction instead of NaN."""
        lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
        degenerate = lengths[..., 0] <= 1e-20
        unit = np.divide(vectors, lengths, out=np.zeros_like(vectors), where=~degenerate[..., None])
        unit[degenerate] = fallback
        return unit

    face_normals = normalized(
        np.cross(
            vertices[triangles[:, 1]] - vertices[triangles[:, 0]],
            vertices[triangles[:, 2]] - vertices[triangles[:, 0]],
        )
    )

    smooth = np.zeros_like(vertices)
    for corner in range(3):
        here = triangles[:, corner]
        to_next = normalized(vertices[triangles[:, (corner + 1) % 3]] - vertices[here])
        to_prev = normalized(vertices[triangles[:, (corner + 2) % 3]] - vertices[here])
        angle = np.arccos(np.clip(np.einsum("fx,fx->f", to_next, to_prev), -1.0, 1.0))
        np.add.at(smooth, here, angle[:, None] * face_normals)
    smooth = normalized(smooth)

    # Per corner, keep the smooth normal only where it still agrees with this
    # face; otherwise this corner sits on a crease and takes the face's own.
    per_corner = smooth[triangles]
    agreement = np.einsum("fcx,fx->fc", per_corner, face_normals)
    hard = agreement < threshold
    per_corner[hard] = np.repeat(face_normals[:, None, :], 3, axis=1)[hard]
    return per_corner


def author_face_normals(usd_file_path: str, crease_degrees: float = 40.0) -> int:
    """Give the imported meshes shading normals. Returns how many meshes got them.
    Edits ``payloads/geometries.usd`` directly -- the importer's stub holds no meshes to write through."""
    import numpy as np
    from pxr import Usd, UsdGeom, Vt

    geometry_layer = Path(usd_file_path).parent / "payloads" / "geometries.usd"
    if not geometry_layer.is_file():
        raise FileNotFoundError(
            f"no geometry payload at {geometry_layer}; the importer's layout changed "
            "and author_face_normals() needs to follow it"
        )
    stage = Usd.Stage.Open(str(geometry_layer))
    if stage is None:
        raise RuntimeError(f"could not open {geometry_layer} to author normals")
    touched = 0

    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        if mesh.GetNormalsAttr().Get():
            continue
        points = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        if not points or not counts or not indices:
            continue
        if set(counts) != {3}:
            raise RuntimeError(
                f"{prim.GetPath()} is not all triangles ({sorted(set(counts))}); "
                "the normal computation below assumes an STL-derived triangle mesh"
            )

        per_corner = crease_normals(
            np.asarray(points, dtype=np.float64),
            np.asarray(indices, dtype=np.int64).reshape(-1, 3),
            crease_degrees,
        )
        mesh.CreateNormalsAttr().Set(
            Vt.Vec3fArray.FromNumpy(per_corner.reshape(-1, 3).astype(np.float32))
        )
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        touched += 1

    if not touched:
        raise RuntimeError(
            f"{geometry_layer} yielded no meshes needing normals; the import is not "
            "what this function was measured against"
        )
    stage.GetRootLayer().Save()
    return touched
