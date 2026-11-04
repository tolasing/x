# The SO-101 URDF behind the `so101` geometry

The arm's kinematics, joint limits and printed-part masses come from The Robot Studio's SO-101
follower URDF. `xplus/so101.py` fetches it on first use.

- Repo: [`TheRobotStudio/SO-ARM100`](https://github.com/TheRobotStudio/SO-ARM100), licensed **Apache-2.0**.
- Revision: `a758567c3978dfeefe282ede0500085a48fe8f78`, the tip of `main` on 2026-11-04.
- File: `Simulation/SO101/so101_new_calib.urdf`, sha256
  `3a65d2d35e68a8d2f0c2cc176d19b884506543c93ba72980145b80abe276022c`. It is pinned as well as the commit.
- The URDF is the only file used. No meshes are fetched: the arm is drawn as boxes.

## What was measured once

These files were not fetched again; the measurement is recorded here instead:

- `assets/sts3215_03a_v1.stl`, sha256 `a37c871f...`
- `assets/sts3215_03a_no_horn_v1.stl`, sha256 `75ef3781...`

Both have a bounding box of 45.4 × 24.8 × 39.6 mm, centred 0.4 mm from the mesh origin. So each
`sts3215*` visual's origin in the URDF is the servo's centre. That is where `xplus/arm.py` places a
replacement servo and its extra mass.

## What is not upstream's

Under `derived/`, `xplus_<geometry>_<config>.usda` is the whole robot, authored by `xplus/robot.py`
and rewritten on every run. Delete `upstream/` to force a clean re-fetch.
