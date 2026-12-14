# robots/kosha: where its files come from

Everything in this folder except this file is gitignored. It is fetched or generated on first use.

| Path | What | Made by |
|---|---|---|
| `agx_arm_urdf/` | AgileX PiPER-X URDF, gripper xacro and STL meshes | `python -m kosha.piper_x` |
| `derived/kosha.urdf` | Base + mast + head + two prefixed PiPER-X arms | `python -m kosha.robot` |
| `derived/usd/kosha/kosha.usda` | That URDF through Isaac Lab's URDF importer, with Kosha's physics authored on top | `isaacpy scripts/kosha_build.py` |

## Upstream

- Repository: https://github.com/agilexrobotics/agx_arm_urdf
- Commit: `680fa925cd00db7e2628563d2edc5540963045de` (main, 2026-10-15)
- Licence: MIT (`agx_arm_urdf/LICENSE`, copyright 2026 aalicecc)
- Files used: `LICENSE`, `piper_x/urdf/piper_x_description.urdf`,
  `piper_x/urdf/piper_x_with_gripper_description.xacro`, `piper_x/meshes/{base_link,link1..link6,flange}.stl`,
  `agx_gripper/meshes/{gripper_base,gripper_link1,gripper_link2}.stl`.
  Their sha256s are in `kosha/piper_x.py` `FILES`. A file that doesn't match its hash stops the fetch.

## What `kosha/robot.py` changes in the arm

- Prefixes every link and joint with `left_` or `right_`.
- Drops the upstream `world` link, the gripper's virtual link and the `<mimic>` tag: the Isaac importer drops
  `<mimic>` anyway, and `kosha/usd.py` drives both fingers.
- Maps `package://agx_arm_description/agx_arm_urdf/` mesh paths onto `agx_arm_urdf/`, and `.dae` onto the `.stl`
  of the same name.
- Adds a fixed `{side}_mount` (shoulder plate) and a `{side}_grasp` frame 0.12 m out from `gripper_base`.

Masses, inertias, joint limits and mesh geometry are AgileX's, unchanged.
