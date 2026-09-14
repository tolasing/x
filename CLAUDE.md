# CLAUDE.md

The only doc in this repo. Branch `parol6`; there is one arm here and nothing else.

## What this is

An NVIDIA Isaac Sim work cell built around the **Source Robotics PAROL6** — a
400 mm desktop 6-axis arm, 5.5 kg, stepper-driven, 3D-printed — with an **SSG-48
parallel gripper**, standing on a **driven linear rail** in front of a kitchen
counter with a sink. The task is wiping a spill into that sink.

**There is no physical hardware.** Everything targets Isaac Sim; treat all sim
behaviour as illustrative. Nothing in the URDF models backlash, belt compliance
or print-layer flex.

Pinned: Isaac Sim **6.0.1**, Python **3.12**, PhysX. The description comes from
`Source-Robotics/PAROL6-ROS2-MOVEIT` (MIT), fetched and repaired on first use —
it cannot be used as delivered.

**9 DOFs, in this order:** `rail_joint`, `joint1..joint6`, `tool_left_jaw_joint`,
`tool_right_jaw_joint` — the rail first, because it is upstream of `joint1`.

## The numbers that bound every decision

| quantity | value |
|---|---|
| max radial reach (bare flange) | **0.3565 m** |
| working area | half-annulus, radius **0.10 – 0.31 m**, azimuth **±80°** |
| `joint1` limit | ±1.7 rad (97.4°) — the arm cannot face behind itself |
| rail travel | **±1.3713 m** (beam 3.0226 m = the counter's own length) |
| counter top | z = **0.92710**; sink basin z = **0.7029** |
| mount | x = 0.375, y = 0.0, z = 0.98, yawed **180°** to face the counter |
| TCP offset from flange `L6` | **0.105 m** along local −Z |
| tool floors (TCP) | top-down **0.020 m**, level **0.060 m** |
| reach below its own base plane | **+0.0261 m** — it never gets there |

`Parol6MountConfig.in_work_zone()` applies **four** tests — box, inner radius,
outer radius *and* azimuth; any three hand out points the arm cannot reach. The
zone belongs to the **shoulder**, which rides the carriage, so anything testing it
must rebuild the mount at the live rail position.

**It is not a kitchen arm**: a dinner plate is 260 mm across against a 210 mm
radial band, and a counter is 600 mm deep against ~300 mm of coverage.

## Docker profiles

Build via `.devcontainer/<profile>/build-images.sh` or
`docker compose --profile <name> build`. Tags carry the Isaac Sim pin
(`x-base-601`): docker tags are global on this machine, not branch-scoped, and a
collision has happened here before.

| profile | for |
|---|---|
| `x-base` | scenes, URDF derivation, every headless check |
| `x-isaaclab` | **required by `--gamepad`** (`isaaclab.devices.Se3Gamepad`) |
| `x-curobo` | **required by `parol6_curobo.py`** (CUDA 12.8 toolchain + a cuRobo source build) |

Devcontainers need the X11 block (xauth cookie, `/tmp/.X11-unix`, `DISPLAY`) or a
GUI launch hangs in `omni.kit.renderer.core` waiting on a display.

Dev GPU: **RTX 5050 Laptop, 8 GB** (sm_120) — which rules out finetuning a 3B
VLA locally and makes a rendering viewport alongside a cuRobo warmup or a PBD
fluid genuinely tight.

## Running it

```bash
cd /workspace/x

# the work cell, in order
/isaac-sim/python.sh scripts/parol6_asset.py            # fetch the pinned upstream (~9 MB)
/isaac-sim/python.sh scripts/parol6_robot.py            # repair the URDF, print what changed
/isaac-sim/python.sh scripts/parol6_probe.py [--footprint]   # no Isaac Sim; ~2 min, --samples 20000 is seconds
/isaac-sim/python.sh scripts/parol6_sim_check.py [--scene] [--clearance-sweep] --headless --no-render

# gamepad teleoperation (x-isaaclab)
/isaac-sim/python.sh scripts/parol6_teleop.py
/isaac-sim/python.sh scripts/parol6_teleop.py --spill --debug-input
/isaac-sim/python.sh scripts/parol6_teleop.py --scripted-test --headless --no-render   # asserts, exits non-zero
/isaac-sim/python.sh scripts/parol6_teleop.py --axis-check --headless --no-render

# the spill, proved with NO arm in the scene
/isaac-sim/python.sh scripts/kitchen_spill_check.py --headless --no-render
/isaac-sim/python.sh scripts/kitchen_spill_check.py --headless --no-render --dry-run

# cuRobo: drag /World/target in the viewport (x-curobo)
/isaac-sim/python.sh scripts/parol6_curobo.py --print-retract   # no Isaac Sim, no cuRobo
/isaac-sim/python.sh scripts/parol6_curobo.py --fit-spheres     # cuRobo, no Isaac Sim; run once after building
/isaac-sim/python.sh scripts/parol6_curobo.py --plan-check --headless --no-render
/isaac-sim/python.sh scripts/parol6_curobo.py --draw-spheres
/isaac-sim/python.sh scripts/parol6_curobo.py

# demonstrations and behaviour cloning (--demo-replay needs no pad)
/isaac-sim/python.sh scripts/parol6_teleop.py --spill --record datasets/clean.hdf5
/isaac-sim/python.sh scripts/parol6_teleop.py --spill --spill-patches 1 --demo-replay 5 \
    --record datasets/synthetic.hdf5 --headless --no-render
/isaac-sim/python.sh scripts/parol6_train_bc.py --dataset datasets/synthetic.hdf5 --validate

# checks
/isaac-sim/python.sh -m py_compile scripts/*.py
/isaac-sim/python.sh -m pytest -q tests/
ruff check scripts tests        # not installed in-container; CI runs it
```

**Canonical, and they assert:** `parol6_sim_check.py --scene`,
`parol6_teleop.py --scripted-test`, `parol6_curobo.py --plan-check`,
`kitchen_spill_check.py`. Last measured: sim check 6 PASS lines, 6.4000 kg, rail
±1.3713 m along world Y, work zone **5 of 5, worst 1.0 mm**; scripted test home
0.4 mm / 0.0016 rad / FK 0.02 mm, +X tracked 0.95, residual 0.0 mm every phase.

## How it is driven

Gamepad, over an absolute Cartesian target accumulated from stick velocity,
leashed against the measured tool, solved with `PinocchioArmIK` every tick, and
re-based onto the deliverable pose when a solve fails. Three things are
load-bearing:

- **`--gamepad-frame` is `polar`.** The workspace is an annulus 0.21 m deep, and
  a Cartesian sideways push holds X while the radius grows — 0.25 m of stick took
  the tool 0.227 → 0.348 m, out of the zone. Polar's heading comes from the
  tool's **position** about the base, not its orientation, so no wrist rotation
  can flip it. `tool-yaw` *does* flip, at 45° of pitch, and no sign fixes it: its
  two candidate axes are orthogonal in 3D, so no negation makes the branch switch
  continuous.
- **`advance_polar_target()` rotates the target about the base**, rather than
  stepping along the tangent. A tangent step always lands outside the circle in
  *both* directions, so swinging back does not cancel it: measured +1.3 mm per
  swing cycle, +15.4 mm over twelve. Exact rotation gives −0.000 mm over thirty.
- **The rail is `driven`, not `solved`.** A minimum-norm IK step minimises
  `||dq||` over a vector mixing metres and radians; a prismatic column is
  magnitude 1 against this arm's 0.1–0.35, so the carriage is 3–10× cheaper and
  the solver reaches for it. Measured with the rail in the chain: a swing
  delivered 96% of itself by sliding the whole robot, and a **pure wrist roll**
  travelled it 81 mm. The triggers own it instead; `--rail-mode solved` is the A/B.

`scripts/parol6_curobo.py` is the exception and the only **planner** here: it
plans the 7-DOF chain including the rail, because a dragged target is otherwise
unreachable almost everywhere, and it prices the rail explicitly
(`cspace_distance_weight`) rather than letting the units decide.

**Its target is a ghost of the SSG-48, not a cube** — a translucent copy of the
gripper's own visual meshes, origin at the TCP to match `ee_link: tool_tcp`. The
goal carries an *orientation*, and a cube looks the same from every side: a wrist
roll putting the jaws across an object rather than around it is invisible until
the arm moves. Placement is measured off the composed stage and verified to
overlay the live gripper to **0.0000 mm** per link. Two silent traps: these
meshes compose **instanceable** and USD drops any opinion authored on an instance
proxy, and a bound `UsdPreviewSurface` beats `displayColor` — so the ghost is
de-instanced *and* unbound before tinting, and asserted to carry no collider.

**The action vector is the articulation's own 9-DOF target** — rail, six arm
joints, two jaws — so a demonstration from any input path trains the same policy.

## Conventions

- **Do not write tests unless they are asked for.** Ship the change that was
  requested and stop. A headless check that asserts is an entrypoint mode, not a
  pytest module.
- **Never commit or push unless asked in the current conversation.** Stage only
  files related to the requested change; preserve unrelated worktree edits.
- **Resolve DOFs and links by name, never by index.** `rail_joint` is at DOF 0
  and a fitted tool adds its own; every index that could have been hardcoded has
  already moved once.
- **Author everything physics-related before `World()`/`world.reset()`.** A
  physics tensor view created after PhysX initialises them is invalidated.
- **Verify authored physics on the composed stage.** Six times now something
  authored has silently never reached the runtime — a visual-only material
  binding, an unschematized SDF collider, a double-scaled collider, a discarded
  contact offset, a dangling URDF material, an STL with no normals. Read it back.
- **And check the inverse: that a thing is really absent.** `Dockerfile.curobo`
  was written around "Isaac Sim 6.0.1 ships no torch", from a `find -type d`
  that cannot match a symlink and a glob covering only `exts/`. It ships torch
  2.11.0+cu128 in `extsDeprecated/omni.isaac.ml_archive`; Kit loads torch from
  that path, and a bare `python.sh` cannot import it at all. Two failed builds
  were needed because each disproved half of the other — on disk but not on
  `sys.path` — and the fix needs both halves: install torch into site-packages
  *and* point the prebundle at it, so there is one torch however it is reached.
  A search that cannot see a thing is not evidence the thing is gone.
- **`simulation_app.close()` discards the exit code**, and buffered stdout with
  it. It does not return — Kit tears the process down from inside it — so
  anything after it is dead code. Flush and `os._exit(code)` **before** calling
  it, or a check that prints `FAIL:` still exits 0.
- **Pin every external dependency**, and suffix docker tags with the Isaac Sim
  pin.
- **Measure; do not guess.** Where a number is assumed, name it so
  (`ASSUMED_MOTOR_ASSIGNMENT`). Never tune a derived figure to make a table agree
  with a vendor claim.
- **Solving a pose and reaching it are different claims.** Free-space IK puts the
  top-down floor at 0.030 m where PhysX puts it at 0.080. Only the second counts.
- **Driving it is a test no automated check replaces.** Three real control bugs
  were found by a person with a pad, minutes after everything went green:
  `--scripted-test`, `--axis-check` and the unit tests all exercise *poses*, and
  none exercised a *path*. Take an operator's report as evidence and then go
  measure — twice the reported mechanism was wrong and the report still right.

## Layout

`parol6/` is the **library** — scene builders, config dataclasses, the control
law, pure math; nothing in it builds a `SimulationApp` at import scope, so it is
importable from pytest and a plain interpreter. `scripts/` holds only what you
**run**, four of them thin runners over a package module that is a library first
and a command second.

| `parol6/` | what |
|---|---|
| `asset.py`, `robot.py`, `gripper.py` | fetch the pinned upstream, repair its URDF (six defects, listed there), graft the SSG-48, insert the rail, re-import. Writes the **gitignored** `robots/parol6/derived/` |
| `rail.py`, `kitchen_scene.py`, `scene.py` | the rail, the counter and sink, standing the arm in front of them; `scene.in_work_zone()` |
| `kitchen_spill.py`, `sponge.py` | the PBD puddle and crumbs, and a sponge sized by the SSG-48's measured jaw numbers |
| `gamepad.py`, `teleop_math.py`, `autonomy.py`, `record.py` | the control law and its pure math; scripted waypoints through `absolute_pose_source`; demonstration recording |
| `probe.py`, `arm_ik.py` | kinematics and sweeps (owns `SINGULARITY_FLOOR`), and `PinocchioArmIK` — the solver every path uses |
| `gamepad_ik.py`, `gamepad_input.py`, `stl_normals.py` | shared utilities, none PAROL6-specific |

| `scripts/` | what |
|---|---|
| `parol6_teleop.py` | the session: gamepad, `--spill`, `--auto-clean`, `--co-drive`, `--record`, `--scripted-test`, `--axis-check` |
| `parol6_curobo.py` | cuRobo planning to a target dragged in the viewport |
| `parol6_sim_check.py` | the composed-scene check |
| `kitchen_spill_check.py` | the spill, proved with **no arm in the scene** |
| `parol6_payload.py`, `parol6_train_bc.py` | the torque model and the BC pipeline |
| `parol6_asset.py`, `parol6_robot.py`, `parol6_gripper.py`, `parol6_probe.py` | thin runners over the package module of the same name |

## Known unfinished

- **`parol6_curobo.py` has never been run.** `nvcc` is absent from the current
  container, so cuRobo cannot even be imported here. Its config, frame
  conversions and home solve are verified; no plan, sphere fit or `--plan-check`
  number is. Build `x-curobo`, then `--fit-spheres`, then `--plan-check`.
- **`--payload` does not work.** Its cube spawns at the world origin and is
  fixed-jointed to a flange a metre away, which yanks the arm; 0.5 and 1.0 kg
  return identical numbers. The vendor's payload claim is quoted, not measured.
- **The wipe leaves about half the liquid** — a rigid flat-faced sponge squeezes
  a water film out sideways, and nothing here absorbs. 55% liquid and 75% crumbs
  into the sink, against a 0% dry-run control.
- **The joint limits are upstream's URDF set**, and upstream publishes two
  disagreeing ones. Also assumed: drivetrain efficiencies, the joint→motor
  assignment, and the rail's effort/velocity limits (200 N, 0.5 m/s — the vendor
  has no rail).
