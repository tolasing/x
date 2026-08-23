# CLAUDE.md

Project-specific context for **x**.

`AGENTS.md` is the operational doc — how to run each path, and the safety rules.
This file is the *why*: what the project is, and the findings that were expensive
to establish and are easy to undo by accident. Don't duplicate AGENTS.md here.

## What this repo is

An NVIDIA Isaac Sim project built around the **Seeed reBot B601**, a small 6-DOF
cobot with a parallel-jaw gripper, working in an authored kitchen scene
(`assets/kitchen_scene.usd`: a counter, a sink, a bowl and an onion).

The B601 hangs **inverted from an overhead aluminium gantry** and **slides along
a rail** above the counter. It is teleoperated three ways, all of which drive the
same controller: a Meta Quest over CloudXR, a gamepad, and the keyboard.

**There is no physical B601 hardware.** Everything targets Isaac Sim only. Treat
all sim behaviour — contact dynamics, drive response, grasping — as illustrative,
not validated against real hardware.

Pinned: Isaac Sim **6.0.1**, Python **3.12**, PhysX backend (Newton exists on the
gamepad script behind `--physics-engine newton`, but the VR/gantry path is
PhysX-only and has no Newton code path at all).

## Why the robot is on a gantry

The B601 originally sat *on* the countertop at `(0.0037, 0.660, 0.9271)`. That
cost it most of its own work surface and ran into a hard kinematic limit:
`joint2` and `joint3` are both capped at an **upper bound of 0**, so the
"fold in low and close" configurations do not exist and the arm cannot descend to
countertop height within ~0.29 m of its own base. The onion sits 0.25 m away and
was simply unreachable.

Hanging it from above removes that, and the rail extends the workspace along the
counter's 3.02 m length instead of the ~0.45 m reachable from one fixed base.

### Measured reachability — use these numbers, don't re-derive from link lengths

Exact forward kinematics over 609k sampled configurations of the derived URDF
(`joint1` is axisymmetric, and `joint6` rotates about the axis the tool sits on,
so neither moves the tool — only `joint2..joint5` matter):

- **max radial reach 0.793 m**
- **max hang 0.912 m below the mount**, 0.368 m above it

Both are far larger than the ~0.51 m the link offsets suggest. Reachability was
never the constraint here; **conditioning** is. Sweeping mount height against the
0.9271 m countertop:

| `mount_z` | drop | configs reaching `r<=0.40` | median `min_sv` |
|---|---|---|---|
| 1.287 | 0.36 | 44% | 0.131 |
| 1.407 | 0.48 | 52% | 0.158 |
| **1.470** | **0.54** | **57%** | **0.165** ← peak |
| 1.567 | 0.64 | 79% | 0.148 |

1.47 m put the counter at 60% of maximum drop: past the folded-in crowding of a
low mount, well short of the fully-extended singular edge.

**`OverhangConfig.mount_z` is now 1.80 m, raised by request — deliberately off
that measured optimum.** The counter sits 0.873 m below the mount against the
0.912 m maximum hang, leaving **0.039 m of margin**, so the arm works close to
full extension over the countertop and `min_sv` falls well short of the 0.165
peak. Anything at or above **~1.84 m cannot reach the counter at all**, and
`OverhangConfig.__post_init__` only rejects mounts at or *below* the countertop —
it will not catch that for you. `--rail-mount-height` overrides it per run; 1.47
restores the measured optimum.

## The findings that cost the most

### PhysX Jacobians are referenced to the link centre of mass

`get_jacobian_matrices()` reports each link's Jacobian about its **centre of
mass**, while the controller targets and measures the link **origin**. On the
B601 `gripper_link`'s COM sits **0.114 m inboard**, so an uncorrected Jacobian
describes a point partway up the wrist — the tool undershoots every command while
the rest of the arm swings to compensate.

Measured: `gripper_link` sits 0.260 m from the base, but the raw Jacobian behaves
as a point at 0.146 m (= 0.260 − 0.114). `shift_jacobian_reference_point()` in
`scripts/gamepad_ik.py` corrects it, and `PhysXArticulationJacobian.evaluate()`
applies it every frame.

**NVIDIA's own Franka example has this latent** — it takes `current_position`
from `RigidPrim(".../panda_hand").get_world_poses()` (origin) and the Jacobian row
from `get_link_indices("panda_hand")` (COM). It gets away with it because the
Franka hand's COM is near its origin. Do not assume copying an NVIDIA example is
safe on a robot with a real tool offset.

### An IK solver must not credit itself with motion a clamped joint never made

`levenberg_marquardt_ik_step` advanced its running pose estimate by the raw
solve, not the delta left after joint-limit clamping. When a joint saturates,
subsequent iterations then solve against a pose the robot is not in. Because
`joint2`/`joint3` cap at 0 and an inverted mount rides those limits constantly,
this made the arm walk itself down onto the countertop with the operator touching
nothing. On a discriminating two-joint case the old code achieved 50% of the
commanded motion; corrected, 100%. Static-target drift went from ~170 mm to 0.0 mm.

### Velocity input needs an anti-windup leash; absolute tracking does not

The desktop drivers integrate a virtual hand into an *absolute* target, but a
stick is a *velocity* input. The two diverge the moment the arm cannot follow,
and the operator has no way to see how far the target has drifted. Measured from
a real session: the hand integrated to the 0.45 m workspace clamp and the wrist
to 143°, position error reached 0.589 m, `min_sv` collapsed to 7.2e-4.

`leash_target_to_reach()` caps the lead at `--desktop-lead-limit` (0.12 m) and
returns a correction the driver subtracts from its hand so it cannot wind up
again. A/B from an identical pose: 0.558 m of runaway → 0.091 m. While the arm
keeps up the lead is ~0.003 m, so it never interferes.

**Applied to `--gamepad`/`--keyboard` only.** VR passes `target_lead_limit=None`
on purpose: a tracked hand is an absolute pose the operator can see and
physically move back, which is exactly the feedback a stick lacks.

### An inverted mount breaks the "no root rotation" assumption

`openxr_pose_to_base()` deliberately applies no robot-root rotation, which is
correct only while the root's world orientation is identity. Inverted, root `+Z`
is world `-Z`: raising the controller would drive the tool *down* and wrist yaw
would be mirrored. `controller_pose_to_root()` re-expresses the controller in the
root's own axes, applied identically to the calibration snapshot and to every
later pose. With an identity root rotation it is an exact no-op, so `--bare` is
provably unchanged.

## Repo layout

### The active path

- `assets/kitchen_scene.usd` — authored scene. Counter and Sink are vendored
  SimReady fixtures with **no ground plane anywhere**, anchored at runtime.
- `scripts/gantry_robot.py` — derives the rail-mounted robot: fetches the pinned
  upstream URDF, inserts a `rail_base` link and a prismatic `rail_joint` above
  `base_link` (the 180° inversion lives in that joint's origin), re-imports.
  Result: 9 DOFs with `rail_joint` at index 0. Cached in the gitignored
  `robots/rebot_b601/gantry/`.
- `scripts/overhang_rail.py` — the static gantry (posts, cantilevers, beam) and
  `OverhangConfig`. USD imports are function-local so the dataclasses can be
  imported before `SimulationApp` exists and unit-tested on plain Python.
- `scripts/rebot_vr_teleop.py` — the entrypoint: VR, `--gamepad`, `--keyboard`.
- `scripts/gamepad_input.py` — carb.input adapter, shared with the gamepad script.
- `scripts/gamepad_ik.py`, `scripts/vr_teleop_math.py` — pure math, no Isaac Sim,
  covered by `tests/test_gamepad_ik.py`.
- `scripts/rebot_gamepad_teleop.py` — separate counter-mounted gamepad path.

### Legacy — present but not part of the active path

`robots/cr5/`, `configs/curobo/`, `configs/scene/table_layout.yaml`,
`scripts/build_scene.py`, `scripts/import_cr5.py`, `scripts/motion_gen_teleop.py`,
`examples/curobo_reference/`, `assets/factory/`, the Newton smoke tests, and the
`base`/`curobo` Docker profiles. These are from an earlier Dobot CR5 + cuRobo
factory-cell project. `examples/curobo_reference/` is **broken on 6.0.1** (the
`omni.isaac.*` namespace no longer exists) and was deliberately left that way.

## Conventions

- **Resolve DOFs and links by name, never by hardcoded index.** `rail_joint`
  lands at DOF 0 on the gantry robot and does not exist on `--bare`, so the arm
  is at indices 1..6 in one and 0..5 in the other. Both are exercised by the
  canonical headless checks.
- The rail must be **baked into the URDF**, not grafted onto a composed stage.
  A joint from world to any link is consumed as a fixed-base *marker* with its
  type ignored; adding an intermediate anchor yields a DOF whose drive tracks
  perfectly but which `omni.physx` pins by selecting `base_link` as root
  regardless of authoring order, joint order, or which prim carries
  `PhysicsArticulationRootAPI`. Runtime USD writes never reach PhysX, and
  `PhysicsArticulationRootAPI` cannot be removed without removing
  `NewtonArticulationRootAPI` **first** — it declares the physics one as a
  built-in. All four were tried and measured; see `gantry_robot.py`'s docstring.
- Pin every external dependency: Isaac Sim (`docker/.env.base`), the upstream
  reBot revision (`scripts/launch_rebot_b601.py`), cuRobo (`docker/.env.curobo`),
  Isaac Lab (`docker/.env.isaaclab`).
- **Docker image tags are global on this machine, not branch-scoped.** Suffix
  them with the Isaac Sim pin (`x-base-601`); a tag collision between branches
  has already happened once here.
- Devcontainers need the X11 block (xauth cookie, `/tmp/.X11-unix`, `DISPLAY`) or
  a GUI launch hangs in `omni.kit.renderer.core` waiting on a display connection.
- Dev GPU: RTX PRO 4000 Blackwell (sm_120). `TORCH_CUDA_ARCH_LIST=12.0+PTX`.

## Isaac Lab

Isaac Lab's version support is easy to get wrong, because upstream contradicts
itself. The authoritative table is in the repo's own README:

| Isaac Lab | Isaac Sim |
|---|---|
| `v3.0.0*`, `release/3.0.0-beta2`, `develop` | **6.0.0 / 6.0.1** ← ours |
| `main`, `v2.3.X` | 4.5 / 5.0 / 5.1 |

So **`main` is the wrong branch for us** — the 3.0.0 line is the one that targets
Isaac Sim 6.0.1, and its `pyproject.toml` requires Python `>=3.12,<3.13`, which
matches our 3.12 (Isaac Sim 5.x is Python 3.11). The docs site's `/main/` badge
says 6.0.1 while its pip-install page still pins `isaacsim==5.1.0`; trust the
README table and the Python requirement, not the badges.

Wanted for teleop/IK plumbing and, more importantly, the imitation-learning and
demonstration-recording pipeline — nothing in standalone Isaac Sim replaces that.

Installed against the existing `/isaac-sim` binary (symlink `_isaac_sim`, then
`./isaaclab.sh --install robomimic`), not via pip, since the container already
has Isaac Sim.

Verified on this hardware: Isaac Lab **6.1.14** (tag `v3.0.0-beta2.patch1`)
installs and imports against Isaac Sim 6.0.1 / Python 3.12 with CUDA available,
and `isaaclab.devices` exposes `Se3Gamepad`/`Se3Keyboard`/`Se3SpaceMouse`. With it
installed, both canonical headless checks still produce **identical** numbers.

**One measured side effect, and the reason the profile is a separate image:**
Isaac Lab pins `pin-pink==3.1.0`, which drops the `NoSolutionFound` exception
that Isaac Sim's own `isaacsim.robot_motion.pink` extension imports — so that
extension stops loading wherever Isaac Lab is installed. Nothing here uses it and
the scene is unaffected, but it means Isaac Lab must not be added to the base
image: `Dockerfile.isaaclab` builds `FROM x-base` so the base profile keeps a
working Pink extension. It also installs its own `torch` (2.10.0+cu128),
`usd-core` and a newer numpy into Isaac Sim's Python.

**`--gamepad` takes its input from Isaac Lab and its IK from upstream Seeed; VR
and keyboard are unchanged, by choice.** Input is
`isaaclab.devices.Se3Gamepad`, replacing `GamepadTeleopDriver`/
`gamepad_virtual_hand_axes` for that mode. The arm solve is `PinocchioArmIK`
(`scripts/rebot_vr_teleop.py`), a port of the upstream project's
`reBotArm_control_py.kinematics.solve_ik` — the solver behind its
`isaacsim_ik_sender.py` — running in-process rather than over that project's UDP
link. `isaaclab.controllers.DifferentialIKController` is still available behind
`--gamepad-isaaclab-ik`, but is **not** the default; see below.

### Why not Isaac Lab's differential IK here

Measured on the inverted gantry, driving pitch while translating:

| solver | pitch | position | `min_sv` | outcome |
|---|---|---|---|---|
| `DifferentialIKController` | 72% | 44% | 1.5e-5 | wedged, never recovered |
| `levenberg_marquardt_ik_step` | overshot 2.2× | wrong direction | 4.5e-2 | wild |
| `PinocchioArmIK` | 93% | — | 8e-4 | converges |

Both single-shot solvers apply their step **unconditionally**, so on a hard pose
they increase the error every tick. Pinocchio's CLIK has a **backtracking line
search** — a step is only accepted if it reduces the error, halving up to four
times otherwise — plus iteration to a tolerance and per-iteration joint-limit
clamping. On an arm that lives against `joint2`/`joint3`'s upper-bound-of-0 caps
that difference is the whole ballgame. Two further notes, both load-bearing:

- Its model is built from **this repo's own derived gantry URDF**, so the rail
  and the 180° inversion are already in it. FK and Jacobian come from one model
  rooted at the *fixed* `rail_base`. The PhysX path cannot do this: its measured
  pose is relative to `base_link`, which **rides the rail**, so a rail-inclusive
  PhysX Jacobian claims the rail moves the tool while the measured pose cannot
  see it — the solver pushes the rail, sees nothing, and pushes harder.
- Pinocchio reports the `gripper_link` **frame**, not its centre of mass, so the
  0.114 m COM correction `shift_jacobian_reference_point()` exists for is simply
  unnecessary on this path.

### The rail is an arm joint, not scenery

`rail_joint` is a driven DOF of the same kinematic chain as `joint1..joint6`, and
it moves the tool. Solving only `joint1..joint6` makes the 6-DOF task square with
no null space — fatal on a mount already riding its caps. `--gamepad` therefore
solves the **7-DOF** chain and commands the rail as part of the arm; there is no
LB/RB rail axis and no START rebase in this mode, because `Se3Gamepad` has no
such controls in its fixed layout.

### Anti-windup still applies, and is not optional

The target is accumulated and **leashed** (`--desktop-lead-limit`), position and
orientation both. Releasing the sticks re-bases it onto the measured pose, and a
*failed* solve re-bases it onto the pose the solver could actually deliver.
Without that last part the arm locks up: the line search correctly refuses to
worsen the error, while the target keeps accumulating against the leash cap, so
every further stick push adds to something already unreachable and the operator
cannot steer out. VR and `--keyboard` keep their own leash, clutch, rail and
rebase button for the same underlying reason — both drive a genuinely
accumulated/tracked absolute target.

### Stick axes follow the tool

`--gamepad-frame` defaults to `tool-yaw`: translation is expressed in the tool's
heading about the vertical, so forward keeps meaning forward after the arm is
rotated. Rotations stay about the base axes — a wrist that redefines its own
rotation axes as it turns is much harder to aim. The heading is taken from
whichever of the tool's X/Y axes retains more horizontal component. Using X
alone was a real bug: gamepad pitch rotates about root Y, which tilts X out of
horizontal until at 90° its horizontal length is exactly 0 (measured
1.000 → 0.866 → 0.500 → 0.000 over a 0..90° sweep), the heading went undefined,
and the axes silently snapped back to base — so the mapping worked at the home
pose and broke the moment the tool pointed up or down. `base` and `tool` are the
other two options. The migration worth doing next is the recording pipeline.

`--gamepad` now requires the `x-isaaclab` Docker profile specifically — Isaac
Lab isn't installed on the plain `x-base` profile VR/`--keyboard` still run on.
