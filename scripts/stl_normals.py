"""Shading normals for STL-derived meshes, shared by every arm on this project.

**The STL importer authors no normals at all.** Measured on the Arctos import and
again on the PAROL6 one: every mesh comes through with the full triangle count and
``subdivisionScheme = none``, but ``normals`` empty. STL only ever stores a
per-facet normal and no shared vertices; the converter welds the vertices and drops
the facet normals on the floor. With nothing authored, Hydra falls back to smooth
vertex-averaged normals, which smears shading across every hard edge of a machined
part -- the arm renders soft and waxy, and it reads as a blurry mesh rather than as
missing data.

Lifted out of ``arctos_robot`` when the PAROL6 branch needed the identical fix on
identically-produced meshes (both descriptions are SolidWorks URDF exporter output
with STL geometry). Neither arm owns this, so neither module holds it, and this one
is pure numpy plus a function-local ``pxr`` import. ``arctos_robot`` re-exports both
names so existing imports keep working.
"""

from __future__ import annotations

from pathlib import Path


def crease_normals(points, faces, crease_degrees: float = 40.0):
    """Per-face-vertex shading normals with a crease angle. Pure numpy.

    ``points`` is (V, 3), ``faces`` is (F, 3) of vertex indices. Returns (F, 3, 3):
    one normal per corner of each triangle.

    Smooth where the surface is locally smooth -- a finely tessellated cylinder
    should not show every facet -- and the face's own normal at any edge sharper
    than ``crease_degrees``, which is what keeps a machined part's edges crisp.

    **Weighted by the angle each face subtends at the vertex, not by area**, and
    that is load-bearing rather than a refinement. Area weighting double-counts a
    flat face that happens to be split into two triangles, which is every
    quadrilateral in a CAD export: on a unit cube the top face contributes twice,
    dragging the averaged normal to ``normalize((-1, -1, 2))``, only 35 degrees off
    the face it belongs to -- inside a 40 degree crease angle, so the corner is
    smoothed and the cube renders with rounded edges. Angle weighting gives each
    of the three faces at that corner an equal 90 degrees and the edge stays hard.
    A cube must come out 100% flat-shaded, and ``tests/test_arctos_robot.py``
    asserts exactly that.

    ``crease_degrees`` is measured from the corner's averaged normal to the face's
    own, which is roughly **half** the dihedral angle between adjacent faces -- so
    the default 40 creases at about 80 degrees between faces, and a 60 degree
    dihedral still shades smooth.

    Split out of ``author_face_normals`` with no USD in it so the geometry can be
    checked on plain Python, the rule the rest of this repo's maths follows.
    """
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

    **The STL converter authors none at all.** Measured on the import: every mesh
    comes through with the full triangle count and ``subdivisionScheme = none``, but
    ``normals`` empty. STL only ever stores a per-facet normal and no shared
    vertices; the converter welds the vertices and drops the facets' normals on the
    floor. With nothing authored, Hydra falls back to smooth vertex-averaged
    normals, which smears shading across every hard edge of a machined part -- the
    arm renders soft and waxy, and it reads as a blurry mesh rather than as missing
    data.

    So compute them, with a crease angle rather than flat-shading everything: a
    vertex normal is used where the surface is locally smooth (the finely
    tessellated cylinders, which would otherwise show every facet), and the face's
    own normal at an edge sharper than ``crease_degrees``. That is what a CAD
    viewer does, and it is the most the source data supports -- STL carries no
    smoothing groups to honour.

    Authored ``faceVarying`` because that is the only interpolation that can hold
    two different normals at one shared vertex, which is precisely what a hard edge
    is.

    Edits ``payloads/geometries.usd`` directly rather than the composed stage. The
    file the importer returns is a 1.2 KB stub over payloads: traversing it finds
    no meshes to fix, and writing through it would author overs into the stub
    instead of the layer that actually holds the points.
    """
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
