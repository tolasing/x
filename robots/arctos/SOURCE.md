# Arctos robot description

The Arctos is an open-source 3D-printed 6-axis arm being evaluated on this branch
as a cheaper alternative to the Seeed reBot B601 (600 mm reach, 2 kg payload,
~10 kg, roughly $326-500 in parts against the B601's Rs 2.29 lakh).

Its description is fetched from
[`Arctos-Robotics/ROS`](https://github.com/Arctos-Robotics/ROS) by
`scripts/arctos_asset.py` on first use.

- Upstream revision: `405dc5faf9c529b229f21b30e05e8197ef38096e` (only commit on `main`, 2024-05-20)
- Package: `arctos_urdf_description/` -- `urdf/arctos_urdf.xacro` and 10 STL meshes (~18 MB)
- License: MIT (see the upstream repository)

`git-lfs` is not installed in this container and nothing upstream is LFS-tracked,
so the meshes are fetched rather than committed. Delete
`robots/arctos/upstream/` to force a clean re-fetch, and `robots/arctos/derived/`
to force the URDF repair and USD import to run again.

## Read the xacro, not the URDF

`arctos.urdf` is **not valid XML** -- two concatenated `<?xml?>...</robot>`
documents with the 10 links and 9 joints defined four times over. Nothing in this
repo may use it. `scripts/arctos_robot.py` builds from `arctos_urdf.xacro`
instead, which is clean, and `tests/test_arctos_robot.py` asserts that the
flattened file still fails to parse so the decision cannot be quietly undone.

## The derived description is not upstream's

`scripts/arctos_robot.py` writes `derived/urdf/arctos_fixed.urdf`, which differs
from upstream in three load-bearing ways. See that module's docstring and
`CLAUDE.md` for why each is necessary:

- every arm joint is `revolute` with **assumed** position limits, not `continuous`;
- link masses and inertias are scaled by 0.2591 so the arm weighs 10 kg, not 38.60 kg;
- `package://` mesh URIs are absolute paths into `robots/arctos/upstream/`.

The joint limits are the biggest caveat on every number this branch reports. They
are guesses in `arctos_robot.JOINT_LIMITS_DEG`, and correcting them against real
hardware re-derives everything downstream.
