# CLAUDE.md

Project-specific context for **x**.

`AGENTS.md` is the operational doc — how to run each path, and the safety rules.
This file is the *why*: what the project is, and the findings that were expensive
to establish and are easy to undo by accident. Don't duplicate AGENTS.md here.

## What this repo is

An NVIDIA Isaac Sim project built around the **Seeed reBot B601**, a small 6-DOF
cobot with a parallel-jaw gripper, working in an authored kitchen scene
(`assets/kitchen_scene.usd`: a counter, a sink, a bowl and an onion), dressed as an
Indian kitchen at runtime with two steel thalis and a red and a brown coffee mug
(`scripts/kitchen_props.py`).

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

**That 1.80 default is incompatible with wiping, and not marginally.** A pad held
face-down on the counter needs the tool 0.7679 m below a 1.80 m mount against a
measured maximum of 0.7527 m, so the wipe pose has *no solution at all* — 0 of 504
counter cells, against 100% at 1.47. `--wipe-task` therefore refuses any mount
above ~1.785 m up front rather than letting the IK fail silently every tick. See
"Wiping needs mount_z 1.47" below.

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

### The wipe pad must hang off the *side* of the wrist, not the end

Pointing the wrist down and reaching down draw on the same `joint2`/`joint3`
range — both capped at an upper bound of 0 — so on this arm they trade off
directly. Measured by sampling 500k–600k configurations of the derived gantry
URDF (`scripts/wipe_reach.py`, and the analysis is reproducible from it):

- The tool's **−X reach axis** can point straight down only at **world z ≥ 1.276**,
  a third of a metre *above* the 0.9271 countertop. Down at wiping height the
  best it manages is 0.679 alignment with vertical — about **47° off**, an
  edge-digging pose, not a wipe.
- Tool-local **±Z and ±Y reach 1.000** — dead vertical — at that same height.

So a sponge hanging off the end of the wrist cannot wipe this counter at *any*
mount height that also clears it. Mount the pad on the side instead, face normal
along tool-local **−Z**: local Y is the finger-spread axis and local X is the
reach axis, so Z is the free one. The required tool pose then collapses to a
plain yaw about world Z, and `joint6` — which does not move the tool frame and is
therefore useless to a hanging pad — becomes a real DOF that tilts the face.

**Yaw is free, and treating it as fixed reads as "unreachable".** The pad is a
rectangle, so any yaw that puts it flat is a valid wipe. The first version of the
sweep demanded yaw 0 and reported **0% of the counter reachable**; sweeping yaw
reports **100%**. 90° solves almost everywhere (1076 of 1328 cells), which also
happens to be the yaw that runs the pad's length along the counter's long axis.

**Seeding matters more than it looks.** Solutions here sit at joint values a
hand-picked seed does not come near (`joint5` ≈ −1.5, `joint6` ≈ +2.6), and
`PinocchioArmIK`'s backtracking line search correctly refuses a step that worsens
the error — so a bad seed does not converge slowly, it **terminates immediately**.
Use uniform random restarts inside the joint limits, and prefer the
best-conditioned solution rather than the first: taking whichever turned up first
was on its own enough to drag a cell to `min_sv` 0.0010, under `SINGULARITY_FLOOR`,
while a 0.15 solution existed at the same cell.

### The pad's spring is a force sensor, and its drive target must stay at 0

`sponge_joint` is a prismatic DOF baked into the derived URDF below
`gripper_link`, with a soft position drive (600 N/m, damping 15) whose **target is
pinned at 0 forever**. It is a passive spring, not an actuator. That buys one
measured number, `F = k*q`, doing three jobs at once: the press indicator the VR
operator needs (there is no haptics on this path), the coverage predicate's press
gate, and the per-episode demo QA filter.

Commanding compression would make the joint track the command instead of the
contact and `F = k*q` would stop measuring anything. Do not "just command more
preload".

**Verified on the imported robot, not assumed** — worth stating because CLAUDE.md
already records two cases where authored physics silently failed to reach PhysX:

- `sponge_joint` arrives as a real articulation DOF (index 9 of 10).
- Its gravity equilibrium measures **0.000898 m** against a predicted
  `mg/k = 0.000981` — ratio 0.915, so the authored 600 N/m is genuinely in PhysX.
- It tracks a commanded target and returns to the gravity equilibrium when released.
- Adding it leaves the arm chain **bit-identical**: same tool pose to six decimals,
  `min_sv` delta exactly 0.

**The nominal preload must sit inside the WIPING band, not on its edge.** With the
LIGHT/WIPING boundary at `q_target`, two identical 10 mm presses classified
differently on floating-point noise, so the operator's indicator flickered at
exactly the press they aim for. `q_wipe_min = 0.006` moves the boundary below it.

### The two robot variants need separate caches

`--wipe-task` derives a *different robot* -- ten DOFs rather than nine. Sharing one
cache directory would re-import on every launch that toggled the flag, and worse,
would let a run load the other variant's USD while believing its own URDF.
`gantry_robot.derived_dir()` splits them into `gantry/` and `gantry_sponge/`, both
under the gitignored `robots/rebot_b601/`. With `--wipe-task` off the derived URDF
is byte-identical to the one the canonical checks have always loaded.

### Wiping needs mount_z 1.47; at 1.80 it is not merely worse, it is impossible

The pad can be held face-down at most **0.7527 m below the mount**. Wiping height
is `COUNTER_TOP_Z + 0.105` = 1.0321 m, so the **maximum mount height that admits a
face-down wipe is 1.785 m** — the shipped 1.80 misses it by **15 mm**.

Measured over the countertop at 0.03 m cells, tool-down pose at every cell:

| `mount_z` | cells solved | median `min_sv` | worst `min_sv` |
|---|---|---|---|
| **1.47** | **100%** (1328/1328) | **0.2067** | 0.1027 |
| 1.80 | **0%** (0/504) | — | — |

This is why the mount question is load-bearing for wiping specifically rather
than a conditioning preference: 1.80 m is not a degraded wipe, it is no wipe.

**The rail's ±1.25 m travel does not bound the wipe region.** Swept over the full
3.022 m counter (|y| ≤ 1.511), all 643 cells solve with the rail peaking at
1.249 m — the arm's own reach covers the remaining 0.261 m at each end. Do not
clip the wipeable region to rail travel.

### The Indian props are generated, not vendored — and the mug ships broken

Two survey results set `scripts/kitchen_props.py`'s whole shape. Both cost real time
to establish and both look like something you could just look up:

- **No physics-ready Indian thali exists in any simulation asset library.** RoboCasa
  is an American kitchen by construction and draws its objects from Objaverse, so
  that route is a ~30 GB registry pull, a text search over noisy annotations, a
  GLB→USD conversion, and *then* authoring scale, mass, collider and physics
  material by hand anyway. A thali is a surface of revolution, so it is generated
  from a 2D lathe profile instead — pure Python, no `pxr`, unit-tested in
  `tests/test_kitchen_props.py`. There is no Blender in the container and none is
  wanted.
- **Every `Coffee_Cup_*` in SimReady is a disposable paper takeaway cup.** All
  fifteen of them (`wikidata curated_path = disposable_cup/paper_cup`), and
  `Coffee_Cup_F01` authors its lid as a *second* rigid body that falls off.
  `Coffee_Mug_A01` is the only genuine ceramic mug in the bucket, and it ships
  purple — so both mugs are that one asset, retinted.

**`Coffee_Mug_A01` ships a collider PhysX silently discards.** It asks for SDF
collision via `custom token physics:approximation = "sdf"` but never applies
`PhysicsMeshCollisionAPI`/`PhysxSDFMeshCollisionAPI` — an unschematized attribute
PhysX never reads. It then refuses a triangle mesh on a dynamic body and falls back
to a convex hull: a mug with no interior and no handle gap, plus two errors at every
scene open. The scene's own bowl and onion author the identical intent *correctly*,
which is what makes this an upstream slip rather than a choice.
`_finalize_kitchen_props()` re-declares it properly. Do not assume a SimReady prop's
authored physics is actually reaching PhysX — this is now the second way that has
been false here, after the visual-only material binding.

**The thali's wall is deliberately 5× too thick, and its mass is therefore
explicit.** 3 mm against a real ~0.6 mm gauge, because a sub-millimetre shell gives
PhysX degenerate collision geometry. The closed shell that generates measures
221.5 cm³, which at steel's 7900 kg/m³ would be **1.75 kg** — five times a real
0.28 m thali. `ThaliConfig.mass` pins it at 0.35 kg so the conditioning fix cannot
leak into the dynamics. Never replace that with a density.

Placement is along **Y at x ≈ 0.02**, and that is forced: at `mount_z` 1.80 m there
is only 0.039 m of hang margin over the countertop, so the arm has almost no radial
freedom off the rail line, while the rail itself travels ±1.25 m. Props off the
counter do not land on the floor — there is no ground plane anywhere — so
`KitchenPropsConfig` rejects any placement that overhangs the counter or sits over
the sink cutout, and warns (but does not fail) for one outside the rail's travel.

A thali is 0.28 m across against the gripper's measured 0.10 m usable opening, so it
is a rim-grasp or push target, never a pick. The mug body at 0.081 m fits.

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
- `scripts/kitchen_props.py` — the Indian counter props: a procedural steel thali
  (pure-Python lathe + revolve) and two retinted `Coffee_Mug_A01` references, with
  the same function-local-`pxr` structure as `overhang_rail.py`. Authored into the
  live stage from `_open_scene()`; `--no-indian-props` skips it. Covered by
  `tests/test_kitchen_props.py`.
- `scripts/wipe_tool.py` — the compliant wipe pad: `SpongeConfig`, the chamfered
  box mesh, the stack-height and press-force algebra, `classify_contact`, and the
  URDF emitters `gantry_robot` bakes in. Pure Python.
- `scripts/wipe_dirt.py` — the dirt occupancy grid and the coverage predicate. The
  grid is the state; the `PointInstancer` is only a view, so the visual can be
  swapped later without touching the math. Pure Python.
- `scripts/kitchen_floor.py` — the static catch plane at z=0 and the `FALL_Z`
  watchdog helper, for a scene that otherwise has no ground plane anywhere.
- `scripts/arm_ik.py` — `PinocchioArmIK`, split out of `rebot_vr_teleop.py` so it
  can be used without a `SimulationApp`. Needs only numpy and pinocchio;
  `pinocchio` is imported inside `__init__` for the same reason `overhang_rail`
  keeps `pxr` function-local. Also exposes `frame_jacobian()`,
  `min_singular_value()` and `controlled_limits`.
- `scripts/wipe_reach.py` — the Stage-0 reachability sweep: solves a pad-flat
  pose on a grid over the countertop and reports where it succeeds, how well
  conditioned it is, and the reachable-cell mask that bounds where dirt may be
  seeded. No Isaac Sim. Covered by `tests/test_wipe_reach.py`.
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
- Dev GPU: **RTX 5050 Laptop, 8 GB** (sm_120, driver 580.173.02) — read off
  `nvidia-smi`, 2026-08-24. This line previously claimed an RTX PRO 4000
  Blackwell (24 GB); the arch flag `TORCH_CUDA_ARCH_LIST=12.0+PTX` is right for
  either, but the memory is not. 8 GB trains low-dim behaviour cloning fine and
  image BC at 128² with small batches, and rules out finetuning a 3B-parameter
  VLA locally — LoRA and 4-bit included. Check the card before planning around it.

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
