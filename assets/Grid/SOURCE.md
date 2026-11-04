# Isaac Sim's default blue grid

`default_environment.usd` is Isaac Sim 6.0's own `Isaac/Environments/Grid/default_environment.usd`:
the file `World.scene.add_default_ground_plane()` references. It holds an infinite collision plane
(`GroundPlane/CollisionPlane`), a 100 m grid mesh with the `theGrid` OmniPBR material, and a sphere
light. `xplus/scene.py` references it at `/World/defaultGroundPlane` and binds its own floor
friction to the collision plane.

Restored from this repo's `main` (commit `a70363d`), where it was a plain blob, not LFS. On
2026-11-04 every file here was byte-identical to the Isaac 6.0 asset server's copy under
`https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Environments/Grid/`:

| file | sha256 |
|---|---|
| `default_environment.usd` | `78e9a1e72a8838a13d0f65c49cd487ab92e89233cd128b057730b5b5b4ca2164` |
| `Materials/Textures/Wireframe_blue.png` | `940b96ee8c8e53bd1acbc770d4ca0ac98bed9c96439ab386d1b27dbc9790cc4e` |
| `Materials/Textures/WireframeBlur_blue.png` | `44fc0e82007bb0bd94631cd7ec45986a71ed74b9413899fbffac13efe151be4b` |
| `Materials/Textures/WireframeBlur_basecolor.png` | `deab39088eaf39ed7be951966c5e6bd5e58b90ab64743b0cdc8e5579fd5a99d9` |

These are the only three textures the USD references. Vendoring them means the grid needs no
network. They fall under NVIDIA's Omniverse content licence, not the repo's.
