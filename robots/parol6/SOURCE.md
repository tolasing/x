# PAROL6 robot description

The PAROL6 is an open-source 3D-printed 6-axis desktop arm from Source Robotics,
evaluated on this branch after the Arctos: 400 mm reach, **1 kg payload near the
base and 0.5 kg across the workspace**, 5.5 kg, 0.1 mm repeatability, stepper
driven through planetary gearboxes and belts.

Its description is fetched from
[`Source-Robotics/PAROL6-ROS2-MOVEIT`](https://github.com/Source-Robotics/PAROL6-ROS2-MOVEIT)
by `scripts/parol6_asset.py` on first use.

- Upstream revision: `15cd5547ff702ce894477b5170b8a3c9b2a95f1f` (`main`, 2026-08-08)
- Package: `ros_parol/src/install/parol6/share/parol6/` -- `urdf/parol6.urdf` and 7 STL meshes (~9.2 MB)
- License: **MIT** (see the upstream repository)

Deliberately **not** `Source-Robotics/PAROL6-Desktop-robot-arm`, which is the same
project's GPLv3 hardware repository. The MoveIt repo above publishes the same
description under MIT, and it is the one with the ROS 2 package layout.

`git-lfs` is not installed in this container and nothing upstream is LFS-tracked,
so the meshes are fetched rather than committed. Delete
`robots/parol6/upstream/` to force a clean re-fetch, and `robots/parol6/derived/`
to force the URDF repair and USD import to run again.

## Upstream's URDF is in far better shape than the Arctos's

Worth saying plainly, because the Arctos experience does not transfer: `parol6.urdf`
is a single valid XML document with each link and joint defined exactly once, real
inertia tensors on every link, and **published position limits**. The Arctos branch's
largest caveat -- "the joint limits are guesses, and every number rests on them" --
does not apply here.

## The derived description is not upstream's

`scripts/parol6_robot.py` writes `derived/urdf/parol6_fixed.urdf`. See that module's
docstring and `CLAUDE.md` for why each change is necessary:

- `L6` becomes a bounded `revolute` joint rather than `continuous`;
- joints are renamed `L1..L6` -> `joint1..joint6`, because upstream gives the joints
  and the links the same names and this repo resolves both by name;
- the `world` link and its fixed `base_joint` are stripped, leaving `base_link` as
  the URDF root;
- per-joint effort replaces upstream's placeholder `300` N m, **derived** from the
  three stepper motors' own datasheets (`17HS08-1004S` 0.13 N m holding,
  `17HS16-2004S1` 0.45, `17HS24-2104S` 0.65) through the published per-joint
  reduction ratios and mechanism, then halved because holding torque is a stall
  figure -- giving 1.37, 6.11, 5.25, 0.85, 0.85, 0.61 N m. Two inputs remain
  assumed: which motor sits on which joint (`ASSUMED_MOTOR_ASSIGNMENT`, unpublished
  anywhere) and the holding-to-usable fraction (`ASSUMED_USABLE_TORQUE_FRACTION`,
  because no datasheet carries a torque-speed curve);
- link masses and inertias are scaled so the arm weighs 5.5 kg, not 3.17 kg;
- the seven `<material name="">` elements are given unique names;
- `package://` mesh URIs become absolute paths into `robots/parol6/upstream/`.

The mass correction is weaker than the Arctos's and is flagged as such: there the
error was a uniform density and one scale was exactly right, whereas here the
missing 2.33 kg is almost certainly six unmodelled steppers, which are lumped at
the joints rather than spread uniformly.

## There is no gripper

Upstream's arm description ends at the `L6` flange and ships no tool, so nothing on
this branch can pinch. Source Robotics publishes the SSG-48 adaptive gripper
separately under Apache-2.0 with its arm links deliberately stripped out
(`gripper` + prismatic `jaw1`/`jaw2` at +-0.024 m + a `tcp` frame link), ready to be
grafted onto `L6` the way `bench_robot.py` grafts the rail above `base_link`. That
is not done here. Grafting it later re-derives the flange clearance and the TCP
offset; everything else survives.
