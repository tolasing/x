# CLAUDE.md

Project-specific context for **x**, branch `cabling`.

`AGENTS.md` is the operational doc — how to run each path, and the safety rules.
This file is the *why*: what the project is, and the findings that were expensive
to establish and are easy to undo by accident. Don't duplicate AGENTS.md here.

## What this repo is

An NVIDIA Isaac Sim project built around the **Seeed reBot B601**, a small 6-DOF
cobot with a parallel-jaw gripper, doing **cable routing and wiring for Mefron's
assembly line**. The scene is a work bench: an Isaac SimReady packing table, the
B601 standing on a linear rail along its back edge, and a manipulable wire lying
on the surface.

The B601 is teleoperated three ways, all of which drive the same controller: a
Meta Quest over CloudXR, a gamepad, and the keyboard.

**There is no physical B601 hardware.** Everything targets Isaac Sim only. Treat
all sim behaviour — contact dynamics, drive response, grasping — as illustrative,
not validated against real hardware.

Pinned: Isaac Sim **6.0.1**, Python **3.12**, PhysX backend (Newton exists on the
gamepad script behind `--physics-engine newton`, but the VR/bench path is
PhysX-only and has no Newton code path at all).

### What the sibling repo does and does not give you

The task context comes from **`tolasing/isaac-cobot`** (public): the Mantra
fingerprint-scanner assembly — `PCB Assembly`, `main holder`, `screen`,
`backpanel support`, with JST 2.54 / USB-A / RJ45 / barrel-jack connectors on the
PCB — sitting on Isaac packing tables on a factory floor.

**It contains no cable or wiring code.** It is the earlier Dobot CR5 / Franka +
cuRobo project. Everything about the wire here was built from scratch. Don't go
looking there for a rope implementation; there isn't one.

The `assets/mefron/*.usd` files that used to live in this repo were **unusable**
and are gone: `packing_table.usd` referenced a `props/` subdirectory that was
never committed (absent from `isaac-cobot` too), `mefron.usd` payloaded the
gitignored `assets/factory/Factory.usd`, and both are authored in **centimetres**
against this repo's metres.

## Why the robot stands on a rail on the bench

The B601 has a hard kinematic limit that shapes every layout decision: **`joint2`
and `joint3` are both capped at an upper bound of 0**, so the "fold in low and
close" configurations do not exist and the arm cannot descend to its own base
plane within ~0.29 m.

Standing it upright on a **linear slide along the table's back edge** solves that
by placing the dead zone *behind* the robot, over the table's back edge, with the
whole work area in front of it inside the reachable annulus. The rail then covers
the table's 2.47 m length, which one fixed base could not.

Keeping the rail also keeps the arm **redundant**. `rail_joint` is a driven DOF
of the same chain as `joint1..joint6` and it moves the tool, so `--gamepad`
solves a 7-DOF chain against a 6-DOF task and retains a null space. Solving only
`joint1..joint6` would make the task square on an arm that already lives against
its joint caps.

### Measured bench geometry — use these numbers, don't re-derive them

The work table is NVIDIA's Isaac SimReady heavy-duty packing table prop, measured
on the composed stage with `UsdGeom.BBoxCache` and confirmed by fifteen probe
cubes dropped across the surface (all settled to the same value to five decimals):

| quantity | value |
|---|---|
| length (world Y after the 90° yaw) | 2.4736 m |
| depth (world X) | 0.7620 m |
| work-surface Z | **0.99405 m** |
| rail line (`rail_x`) | −0.28 m |
| mounting plane (`mount_z`) | 1.05105 m = 0.99405 + 0.012 plate + 0.045 beam |
| rail travel | ±0.85 m |

`mount_z` is *derived*, not chosen: the rail beam rests on the tabletop and the
carriage plate rides on top of it. The tabletop then sits 0.057 m below the
mounting plane.

**Final certification** (`bench_reach.py --cell 0.04`): **840 of 840 cells of the
work surface solve a grasp pose**, median `min_sv` 0.1876, worst 0.1001, zero
cells under `SINGULARITY_FLOOR`.

## The findings that cost the most

### The reach axis cannot point down at bench height, and the mount flip does not fix it

This is the single most important thing in this file, and it was predicted wrong
before it was measured.

The kitchen build hung the B601 **inverted** from a gantry and found that a wipe
pad on the end of the wrist could not lie flat on the counter: the tool's −X
reach axis managed only **0.679** toward vertical at working height, and could
only point straight down at world z ≥ 1.276 — a third of a metre *above* its work
surface. Pointing the wrist along the reach axis and reaching out draw on the
same `joint2`/`joint3` range.

The prediction here was that standing the robot upright would reverse that
coupling, since reaching down would now move those joints away from the cap.
**It does not.** Sampling 400k configurations of the derived bench URDF, best
alignment of each tool axis with world *down*, by tool height relative to the
mounting plane:

| tool z (rel. mount) | −X (reach axis) | −Z and ±Y |
|---|---|---|
| −0.20 … −0.10 | 0.006 | 1.000 |
| −0.05 … 0.00 | 0.325 | 1.000 |
| +0.00 … +0.10 | 0.586 | 1.000 |
| +0.30 … +0.60 | **1.000** | 1.000 |

Same structure, same number, other way up: the reach axis only comes level with
vertical **0.3 m above the mount**, on a bench the robot is standing on. A
top-down grid solved **0 of 16** sampled cells at *every* carriage height tried,
and the first mount-height sweep reported 0% everywhere, which is what surfaced it.

The fix is the wipe pad's lesson adapted. There the answer was to remount the
tool on the *side* of the wrist so the free axis did the work. Jaws cannot be
remounted, so here the **approach** moves instead: hold the hand flat with local
−Z down — an axis that reaches 1.000 at bench height — and come in **level**,
jaws spreading horizontally across the wire. Measured on the same cells: **16 of
16, median `min_sv` 0.1499**.

`bench_reach.pinch_tool_rotation()` is that pose. Do not "simplify" it back to a
top-down grasp.

### Mount height has a cliff, not a falloff, and the config must gate on it

Sweeping carriage height against a grid of the work surface, in the side-approach
pose:

| drop below mount | cells solved | median `min_sv` |
|---|---|---|
| 0.020 | 100% | 0.1647 |
| **0.060** | **100%** | **0.1483** ← shipped default (0.057) |
| 0.100 | 100% | 0.1510 |
| 0.110 | 100% | 0.1404 ← last working height |
| **0.120** | **0%** | — ← cliff |
| 0.160 … 0.340 | 0% | — |

110 mm works everywhere and 120 mm works nowhere. `BenchRailConfig.__post_init__`
rejects anything past `MAX_WORKING_DROP_M = 0.110`.

Two separate numbers live here and they are nowhere near each other. The tool can
physically get **0.363 m** below the mount (`MAX_REACH_BELOW_MOUNT_M`, sampled) —
and that figure *does* mirror the gantry's measured 0.368 m of travel above its
inverted mount exactly, so the envelope mirrors for **position**. It is
*orientation* that does not. Gating on the reach envelope would admit every
config in the dead band, where everything composes, nothing errors, and no cell
ever solves. CLAUDE.md already recorded that the gantry's own validator "will not
catch that for you"; this one does.

### PhysX silently discards a collider below its minimum contact offset

The rope demo this project's cable follows is authored in **centimetres**, where
its contact offset of `2.0` means **0.02 m**. Converting that to 0.002 was an
off-by-ten, and the failure mode is vicious: the capsules composed cleanly,
reported as rigid bodies with colliders, passed every authored-state assertion —
and fell straight through the table, the floor and everything else, 219 m down
after 400 steps of pure free-fall. No error, no warning.

Measured, identical capsules otherwise:

| contact offset | result |
|---|---|
| none authored | lands correctly |
| 0.002, 0.004 | **collider discarded, free-falls** |
| 0.008, 0.012, 0.020 | lands correctly |

`CableConfig` rejects anything under `MIN_CONTACT_OFFSET_M = 0.008`. Contact
offset is only where contact *generation* begins — rest offset is where bodies
come to rest — so a contact offset several times the segment radius does not lift
the cable off the bench.

### A centimetre-authored asset double-scales its collider

The bare packing-table prop is authored `metersPerUnit = 0.01` and carries **zero
physics APIs** on any of its 15 prims. Referenced into a metre stage with the
explicit 0.01 scale its dressed parent uses, it *renders* with its top at
0.99405 — correct — while a raycast finds its collider at **0.00994**, a
hundredth of that. The physics parser converts the layer's `metersPerUnit` itself
and then applies the authored scale on top; Hydra applies only the authored scale.

All three placements that could plausibly work were measured — `CollisionAPI` on
the referencing prim, and `MeshCollisionAPI` with `boundingCube` or `convexHull`
on the leaf meshes — and every one produced the same 100×-small collider, with a
dropped cube falling through the table and landing on the tiny one at the origin.

So the referenced asset is **visual only** and `bench_scene.py` authors its own
static collider slab from the measured extents. Do not try to "fix" the mesh
collider; it cannot be made to line up.

(Upstream's own collision authoring asks for its approximation through a bare
`physics:approximation` custom token with no `MeshCollisionAPI` behind it — the
same unschematized-attribute shape as the `Coffee_Mug_A01` bug the kitchen build
found, an attribute PhysX never reads. Third instance of authored physics
silently not reaching PhysX in this project.)

### The gripper bottoms out 40 mm above the bench, and that sizes the connector

IK is not the constraint on grasp height — `bench_reach` certifies the whole
surface reachable from 4 mm to 100 mm above it, median `min_sv` 0.145…0.176. The
**gripper body** is. Commanding the tool to a ladder of heights over the bench and
reading where it stopped tracking:

| commanded above bench | measured stall |
|---|---|
| 0.070 … 0.040 | tracks, ≤ 3 mm |
| 0.035 | +3 mm |
| 0.030 | +9 mm |
| 0.020 | +25 mm |
| 0.010 | +37 mm |

`cable.GRIPPER_BENCH_CLEARANCE_M = 0.040`. Anything the arm is expected to pinch
must present grabbable material at roughly that height, which is what sizes
`ConnectorConfig`. Two earlier sizings both failed in the composed scene:

- **14 mm, lying flat.** Entirely under the jaws. The scripted grasp solved its
  IK, drove to the pose, closed on air, lifted nothing.
- **80 mm tall on a 30 × 20 mm footprint.** Tall enough, and it **tipped over**
  before the arm arrived — settled at 20 mm instead of 40, dragging the cable's
  end with it.

The shipped boot is 55 × 45 × 70 mm (aspect ~1.5, stable) with its grasp band at
44 mm, and `ConnectorConfig.__post_init__` rejects both failure modes by name.

### The jaws are not at the tool frame

The fingers extend along tool-local **−X**, with their midpoint
`GRIPPER_FINGER_OFFSET_M` (0.042 m) out along it. In the side-approach pose that
axis is **horizontal**, so aiming `gripper_link` at the connector put the fingers
42 mm *past* it and they closed on air.

This is the same class of mistake as referencing a Jacobian to a link's centre of
mass and its pose to the link origin: two points on one rigid body, 0.1 m apart,
silently substituted for each other. Note also that the offset being horizontal
means it does **not** enter the tool's target *height* — `bench_reach`'s
`tool_standoff` is the connector's grasp band, not a finger offset.

### The rail limit the solver obeys lives in the URDF, not in the config

`BenchRailConfig.travel` is scene geometry. `PinocchioArmIK` reads the rail's
joint limit from the **derived URDF**, which `bench_robot.py` bakes at build
time. Raising travel in the config alone changes nothing at all, and the failure
is silent: the sweep simply never uses the travel it was told about.

Measured, and this is how it was found: at ±0.55 the grid solved **93.1%** (58 of
840 cells failing, all at the table's far ends) with the rail excursion pinned at
exactly 0.550. Raising `BenchRailConfig.travel` to 0.85 changed the result by
**zero cells** — same 93.1%, same 0.550 excursion — until the URDF was
re-derived, at which point it went to **100%** with excursion 0.850.
`DEFAULT_RAIL_TRAVEL` in `bench_rail.py` is now the single source both read.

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
`joint2`/`joint3` cap at 0 and this arm rides those limits on any mount, this
made the arm walk itself down into its work surface with the operator touching
nothing. On a discriminating two-joint case the old code achieved 50% of the
commanded motion; corrected, 100%. Static-target drift went from ~170 mm to
0.0 mm, and `_verify_upright_control_frame` still asserts that 0.0 every run.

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

### The upright mount makes `controller_pose_to_root()` a provable no-op

`openxr_pose_to_base()` deliberately applies no robot-root rotation, which is
correct only while the root's world orientation is identity. The gantry broke
that: inverted, root +Z was world −Z, so raising the controller drove the tool
*down* and wrist yaw was mirrored. `controller_pose_to_root()` exists for that.

On the bench the rail joint's origin is identity, `base_link`'s world quaternion
measures exactly `(1, 0, 0, 0)`, and the function is an exact no-op. It is kept,
called, and asserted inert — it is the guard that would fire immediately if that
joint origin ever picked up a rotation again.

### The cable is free rigid bodies plus joints — never an articulation

No `PhysicsArticulationRootAPI` goes anywhere near it, and `verify_cable_physics()`
raises if one appears. `bench_robot.py`'s docstring records `omni.physx` selecting
and pinning an articulation root regardless of authoring order, joint order, or
which prim carries the API; a second articulation beside the robot's own invites
exactly that fight.

Adjacent capsules overlap by one radius on purpose — that is what keeps a bent
cable looking continuous instead of beading — so their pairwise collision **must**
be off or PhysX shoves them apart. `physics:collisionEnabled` defaults to false on
a joint, but it is authored explicitly: this project does not rely on unstated
defaults for physics that has to reach PhysX.

### The cable's mass is explicit and deliberately heavy

A real 0.5 m cable of this diameter is 30–40 g, i.e. ~2 g per segment, which
against a ~2 kg arm is a mass ratio PhysX solves badly — the jaws jitter on
contact. `CableConfig.segment_mass` is 4 g, ~92 g for the whole assembly. Same
trade the kitchen thali made when its wall had to be 5× over gauge for stable
collision and its mass was then pinned rather than derived. **Never replace it
with a density**, which would silently reintroduce the problem the moment the
geometry changed.

Measured on the composed scene: the cable settles to a median segment height
**0.57 mm** from the predicted resting height, with an end-to-end span 0.985 of
its authored length, and nothing trips `FALL_Z`.

## Repo layout

- `scripts/bench_scene.py` — the work table: fetch-on-first-use of the Isaac
  packing-table prop into a gitignored cache, the 90° yaw that puts its long axis
  on world Y, and the static collider slab. `WorkTableConfig` is pure Python.
- `scripts/bench_robot.py` — derives the rail-mounted robot: fetches the pinned
  upstream URDF, inserts a `rail_base` link and a prismatic `rail_joint` above
  `base_link`, re-imports. Result: 9 DOFs with `rail_joint` at index 0. Cached in
  the gitignored `robots/rebot_b601/bench/`.
- `scripts/bench_rail.py` — the static rail hardware (beam, end stops) and
  `BenchRailConfig`. USD imports are function-local so the dataclasses can be
  imported before `SimulationApp` exists and unit-tested on plain Python.
- `scripts/cable.py` — the wire: `CableConfig`, `ConnectorConfig`, the capsule
  chain and its D6 joints, and `verify_cable_physics()`. Pure Python plus
  function-local `pxr`. Covered by `tests/test_cable.py`.
- `scripts/bench_floor.py` — the static catch plane at z=0 and the `FALL_Z`
  watchdog helper, for a scene that otherwise has no ground plane anywhere.
- `scripts/arm_ik.py` — `PinocchioArmIK`, usable without a `SimulationApp`. Needs
  only numpy and pinocchio. Also exposes `frame_jacobian()`,
  `min_singular_value()` and `controlled_limits`.
- `scripts/bench_reach.py` — the Stage-0 reachability sweep: solves the
  side-approach grasp pose on a grid over the work surface and reports where it
  succeeds, how well conditioned it is, and the reachable-cell mask that bounds
  where the cable may be seeded. `--sweep-mount-height` produces the cliff table
  above. No Isaac Sim. Covered by `tests/test_bench_reach.py`.
- `scripts/rebot_vr_teleop.py` — the entrypoint: VR, `--gamepad`, `--keyboard`.
  Builds the whole scene at runtime; there is no authored `.usd`.
- `scripts/gamepad_input.py` — carb.input adapter, shared with the gamepad script.
- `scripts/gamepad_ik.py`, `scripts/vr_teleop_math.py` — pure math, no Isaac Sim,
  covered by `tests/test_gamepad_ik.py`.
- `scripts/rebot_gamepad_teleop.py` — separate robot-only gamepad path, carried
  over unchanged. Never touches the bench scene.
- `mantra scanner/` — the SolidWorks CAD source for the Mefron scanner assembly
  and its PCB connectors. Reference material, not loaded by anything yet.
- `scripts/arctos_asset.py`, `scripts/arctos_robot.py`, `scripts/arctos_probe.py`,
  `scripts/arctos_scene.py`, `scripts/arctos_sim_check.py`,
  `scripts/arctos_teleop_math.py`, `scripts/arctos_gamepad.py`,
  `scripts/arctos_teleop.py` — the Arctos work cell
  (branch `arctos` only): fetch the pinned upstream description, repair its URDF,
  measure the kinematics with Pinocchio, build the arm a bench to stand on, and
  verify in Isaac Sim that it reaches into it, then drive its end effector from a
  gamepad. No rail and no cable. Independent of the B601 stack in both directions —
  nothing above imports them. The control law is split across three files on
  purpose: `arctos_teleop.py` builds a `SimulationApp` at import scope and is
  unimportable by pytest, so the controller lives in `arctos_gamepad.py` and its
  math in `arctos_teleop_math.py`, both with Isaac imports function-local. Covered
  by `tests/test_arctos_robot.py`, `tests/test_arctos_scene.py`,
  `tests/test_arctos_teleop_math.py` and `tests/test_arctos_gamepad.py`.
- `scripts/stl_normals.py` — `crease_normals()` and `author_face_normals()`, shared
  by every arm whose meshes come from an STL export. Lifted out of `arctos_robot`
  when the PAROL6 needed the identical fix on identically-produced meshes; that
  module re-exports both names so existing imports keep working.
- `scripts/parol6_asset.py`, `scripts/parol6_robot.py`, `scripts/parol6_probe.py`,
  `scripts/parol6_scene.py`, `scripts/parol6_sim_check.py`,
  `scripts/parol6_teleop_math.py`, `scripts/parol6_gamepad.py`,
  `scripts/parol6_teleop.py` — the PAROL6 work cell (branch `parol6` only), the same
  six stages as the Arctos and structurally parallel so the two read side by side.
  No cable. It has the SSG-48 gripper (`scripts/parol6_gripper.py`) and, on a
  kitchen counter, a **driven floor rail** — `rail_joint` at DOF 0, part of the IK
  chain, so the arm is 7-DOF against a 6-DOF task and 9 DOFs in total.
  `scripts/parol6_rail.py` and `scripts/kitchen_scene.py` build that cell.
- `scripts/kitchen_spill.py`, `scripts/parol6_sponge.py`,
  `scripts/kitchen_spill_check.py` — the wiping task: a PBD water puddle and loose
  crumbs on the counter, a rigid sponge sized entirely by the SSG-48's measured jaw
  numbers, and the sink as the goal. `kitchen_spill_check.py` proves the sponge with
  **no robot in the scene** — a kinematic sponge on a scripted stroke — before the arm
  is asked for anything. `kitchen_spill` is arm-agnostic and imports nothing from the
  PAROL6 stack; `parol6_sponge` is the piece that knows about the gripper.
  Independent of both the B601 bench stack and the Arctos modules in both directions
  — the shared code is `arm_ik`, `bench_scene` (the table, on the pre-kitchen
  builds), `bench_floor`, `bench_reach.SINGULARITY_FLOOR`, `stl_normals`, and — for
  the rail's trigger channel only — `gamepad_input.GamepadInput` and
  `gamepad_ik.apply_deadzone`. Covered by `tests/test_parol6_robot.py`,
  `tests/test_parol6_scene.py`, `tests/test_parol6_teleop_math.py` and
  `tests/test_parol6_gamepad.py`.
- `scripts/parol6_curobo.py`, `configs/curobo/parol6.yml`,
  `docker/Dockerfile.curobo`, `docker/verify_curobo.py` — the cuRobo path
  (branch `parol6` only): collision-aware motion planning to a target cube dragged
  in the viewport, on the `x-curobo` Docker profile. The only motion **planner**
  in this repo; everything else solves IK per tick. Plans the 7-DOF chain
  `rail_joint, joint1..joint6`. `--print-retract` and `--fit-spheres` build no
  `SimulationApp` at all, and `--plan-check` is the canonical headless check.
  `configs/curobo/parol6_spheres.yml` is generated by `--fit-spheres` and
  gitignored. Imports nothing from `parol6_teleop.py` and nothing imports it, so
  the gamepad and VR numbers cannot move because it exists. **No tests**, per the
  convention below: the headless check is an entrypoint mode.

## Conventions

- **Do not write tests unless they are asked for.** Ship the change that was
  requested and stop there. Adding test coverage alongside it is scope this repo's
  owner has not asked for, and it is not a substitute for the measurement in the
  composed scene that this project actually validates things with. Wait to be asked.
- **Resolve DOFs and links by name, never by hardcoded index.** `rail_joint`
  lands at DOF 0 on the bench robot and does not exist on `--bare`, so the arm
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
  built-in. All four were tried and measured; see `bench_robot.py`'s docstring.
- **Everything physics-related must be authored before `World()`/`world.reset()`.**
  A physics tensor view created after PhysX initializes them is invalidated.
- **Verify authored physics on the composed stage.** This project has now found
  *four* separate cases where it silently never reached PhysX: a visual-only
  material binding, `Coffee_Mug_A01`'s unschematized SDF collider, the
  double-scaled table collider, and the discarded sub-minimum contact offset.
- Pin every external dependency: Isaac Sim (`docker/.env.base`), the upstream
  reBot revision (`scripts/launch_rebot_b601.py`), Isaac Lab (`docker/.env.isaaclab`).
- **Docker image tags are global on this machine, not branch-scoped.** Suffix
  them with the Isaac Sim pin (`x-base-601`); a tag collision between branches
  has already happened once here.
- Devcontainers need the X11 block (xauth cookie, `/tmp/.X11-unix`, `DISPLAY`) or
  a GUI launch hangs in `omni.kit.renderer.core` waiting on a display connection.
- Dev GPU: **RTX 5050 Laptop, 8 GB** (sm_120, driver 580.173.02) — read off
  `nvidia-smi`, 2026-08-24. 8 GB trains low-dim behaviour cloning fine and image
  BC at 128² with small batches, and rules out finetuning a 3B-parameter VLA
  locally — LoRA and 4-bit included. Check the card before planning around it.
- `git-lfs` is **not installed** in this container, and nothing is LFS-tracked any
  more. Large vendor assets are gitignored and fetched on first use instead, the
  way `launch_rebot_b601.ensure_robot_asset()` and
  `bench_scene.ensure_table_asset()` both do.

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

**One measured side effect, and the reason the profile is a separate image:**
Isaac Lab pins `pin-pink==3.1.0`, which drops the `NoSolutionFound` exception
that Isaac Sim's own `isaacsim.robot_motion.pink` extension imports — so that
extension stops loading wherever Isaac Lab is installed. It logs an `ImportError`
at every startup; nothing here uses it and the scene is unaffected, but it means
Isaac Lab must not be added to the base image: `Dockerfile.isaaclab` builds
`FROM x-base` so the base profile keeps a working Pink extension. It also
installs its own `torch` (2.10.0+cu128), `usd-core` and a newer numpy into Isaac
Sim's Python.

**`--gamepad` takes its input from Isaac Lab and its IK from upstream Seeed; VR
and keyboard are unchanged, by choice.** Input is
`isaaclab.devices.Se3Gamepad`. The arm solve is `PinocchioArmIK`, a port of the
upstream project's `reBotArm_control_py.kinematics.solve_ik` running in-process
rather than over that project's UDP link.
`isaaclab.controllers.DifferentialIKController` is still available behind
`--gamepad-isaaclab-ik`, but is **not** the default; see below.

### Why not Isaac Lab's differential IK here

Measured on the rail-mounted arm, driving pitch while translating:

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

- Its model is built from **this repo's own derived bench URDF**, so the rail is
  already in it. FK and Jacobian come from one model rooted at the *fixed*
  `rail_base`. The PhysX path cannot do this: its measured pose is relative to
  `base_link`, which **rides the rail**, so a rail-inclusive PhysX Jacobian claims
  the rail moves the tool while the measured pose cannot see it — the solver
  pushes the rail, sees nothing, and pushes harder.
- Pinocchio reports the `gripper_link` **frame**, not its centre of mass, so the
  0.114 m COM correction `shift_jacobian_reference_point()` exists for is simply
  unnecessary on this path.

### Seeding matters more than it looks

Solutions on this arm sit at joint values a hand-picked seed does not come near,
and `PinocchioArmIK`'s backtracking line search correctly refuses a step that
worsens the error — so a bad seed does not converge slowly, it **terminates
immediately**. `bench_reach.sweep()` uses uniform random restarts inside the joint
limits, warm-started from the previous cell along a serpentine path, and prefers
the **best-conditioned** solution rather than the first: on the kitchen sweep,
taking whichever turned up first was on its own enough to drag a cell to `min_sv`
0.0010, under `SINGULARITY_FLOOR`, while a 0.15 solution existed at the same cell.

### Anti-windup still applies, and is not optional

The target is accumulated and **leashed** (`--desktop-lead-limit`), position and
orientation both. Releasing the sticks re-bases it onto the measured pose, and a
*failed* solve re-bases it onto the pose the solver could actually deliver.
Without that last part the arm locks up: the line search correctly refuses to
worsen the error, while the target keeps accumulating against the leash cap, so
every further stick push adds to something already unreachable and the operator
cannot steer out.

### Stick axes follow the tool

`--gamepad-frame` defaults to `tool-yaw`: translation is expressed in the tool's
heading about the vertical, so forward keeps meaning forward after the arm is
rotated. Rotations stay about the base axes. The heading is taken from whichever
of the tool's X/Y axes retains more horizontal component. Using X alone was a real
bug: gamepad pitch rotates about root Y, which tilts X out of horizontal until at
90° its horizontal length is exactly 0 (measured 1.000 → 0.866 → 0.500 → 0.000
over a 0..90° sweep), the heading went undefined, and the axes silently snapped
back to base. `base` and `tool` are the other two options.

`--gamepad` requires the `x-isaaclab` Docker profile specifically — Isaac Lab
isn't installed on the plain `x-base` profile VR/`--keyboard` still run on.

## Arctos feasibility (branch `arctos`)

The B601 costs **Rs 2.29 lakh**, so this branch evaluates a cheaper arm and then
builds it a working cell. The
[Arctos](https://arctosrobotics.com/) is an open-source 3D-printed 6-axis arm --
600 mm reach, 2 kg payload, ~10 kg, **$326-500 in parts**, roughly a fifth the
price -- and `Arctos-Robotics/ROS` (MIT) ships a URDF and STL meshes.

**Nothing here touches the B601 bench stack.** It is five new `scripts/arctos_*.py`
files, two test modules, and a `.gitignore` block. The B601 canonical headless
check still reports its four documented PASS lines at their recorded values.

**There is no cable in this cell and no rail.** The task here is the arm, not the
wiring job the B601 was built for.

**Verdict: it imports, it drives, and it reaches every point of its work zone to
within 3 mm.** On the axis that has cost this project the most -- whether the tool
can point at the bench -- it is strictly better than the B601. What is left is
assumption, not obstacle: the joint limits are guesses, and they are the one thing
worth confirming against real hardware before trusting any number here.

### Upstream's description cannot be used as delivered

Four defects, all measured against the pinned revision, all repaired by
`scripts/arctos_robot.py`:

1. **`arctos.urdf` is not valid XML.** Two concatenated `<?xml?>...</robot>`
   documents, each with a stray extra `</robot>`, with the 10 links and 9 joints
   defined **four times** across 2006 lines. urdfdom, Pinocchio and the Isaac
   importer all reject it. `arctos_urdf.xacro` beside it *is* clean -- 281 lines,
   one `<robot>`, each link and joint once -- and its only xacro features are three
   `<xacro:include>` elements. Dropping those leaves a valid URDF, so this repo
   needs **no ROS and no `xacro` binary**: `ElementTree` parses the file directly
   because `xmlns:xacro` is declared on the root.
   `tests/test_arctos_robot.py` asserts the flattened file still fails to parse.
2. **Every arm joint is `type="continuous"`** -- upstream publishes no position
   limits anywhere. This breaks `PinocchioArmIK` *structurally*, not numerically:
   Pinocchio models a continuous joint as `JointModelRUBZ` with `nq=2, nv=1`, while
   `arm_ik.PinocchioArmIK._full_q()` indexes `q` by joint ordinal and `__init__`
   reads finite limits to clamp against. Converting to bounded `revolute` is what
   makes `nq == nv` and lets this project's existing solver run unmodified. That is
   the reason for the conversion, not tidiness.
3. **The masses are 3.9x too heavy.** Upstream's links total **38.60 kg** for an
   arm the vendor sells as **10 kg** -- a SolidWorks export at the wrong density,
   with the inertia tensors wrong by the same factor because they came from the
   same bad density over the same geometry. So **one** uniform scale (**0.2591**)
   on mass *and* inertia is the exactly-right correction: geometry and centres of
   mass are untouched and stay consistent. Deliberately not a density override, for
   the reason recorded against `CableConfig.segment_mass`.
4. **Its transmissions name joints that do not exist** (`"Revolute 21"`,
   `"Slider 28"` -- with spaces, matching nothing in the model). Harmless, since
   transmissions are dropped, but a fair measure of how much of upstream's
   description is machine-generated and unchecked.

### The top-down grasp exists on this arm

This is the headline, and it is the exact question that was predicted wrong twice
on the B601. Best alignment of the tool's **reach/approach axis** with world down,
400k sampled configurations each, heights relative to the mounting plane:

| tool z (rel. mount) | B601 reach axis (-X) | Arctos approach axis |
|---|---|---|
| -0.20 ... -0.10 | 0.006 | **1.000** |
| -0.05 ... 0.00 | 0.325 | **1.000** |
| +0.00 ... +0.10 | 0.586 | **1.000** |
| +0.30 ... +0.60 | 1.000 | 1.000 |

The B601's defining constraint -- `joint2`/`joint3` capped at an upper bound of 0,
so pointing the wrist along the reach axis and reaching out draw on the same range,
which forced the whole side-approach `pinch_tool_rotation()` design and survived
the mount flip -- **is simply absent here**. Both grasps are available at bench
height: top-down 1.000, level (flat hand) 1.000.

Solving a height x radius grid of real grasp poses with `PinocchioArmIK`, 12
restarts, best-conditioned solution kept:

| tool z (rel. base) | top-down solved | median `min_sv` | level solved | median `min_sv` |
|---|---|---|---|---|
| -0.06 | 75% | 0.0600 | 75% | 0.1098 |
| -0.02 | 92% | 0.0576 | 75% | 0.1097 |
| **+0.02 ... +0.25** | **100%** | 0.0693..0.1116 | **100%** | 0.1145..0.1384 |

Zero cells under `SINGULARITY_FLOOR` in either. The level approach is consistently
better conditioned (overall median 0.1143 against 0.0815), which is worth knowing
but is a preference, not a constraint -- unlike on the B601, where it was the only
option that existed.

The failures are all at 0.45 m radius *below* the base plane, and that is the real
asymmetry: **the Arctos reaches only 0.1403 m below its own base**, against the
B601's 0.363 m below its mount. A table-mounted Arctos works *above* the surface it
is bolted to, so this does not bite -- but it rules out the B601's rail-carriage
geometry, where the mount sits 57 mm above the work surface and the arm reaches
down past it.

### Reach envelope, and the gripper's own axes

Sampled inside the assumed limits, relative to `base_link`: max radial reach
**0.5839 m** (vendor claims 0.600 m), max height **+0.8520 m**, max depth
**-0.1403 m**.

The jaws are not at the tool frame here either, and `arctos_probe.gripper_frame()`
measures rather than assumes it -- the B601 lesson applied before it could cost
anything. Fingers extend along tool-local **-Y** (11.0 deg off, because the finger
midpoint carries a 7.7 mm sideways offset that is *not* part of the approach
direction and is orthogonalised out), jaws spread along **-Z**, finger midpoint
**0.0407 m** out. Almost exactly the B601's 0.042 m, on a different axis.

There is **no spherical wrist**: `joint4`/`joint5`/`joint6` axes do not intersect
(0.127 m and 0.052 m offsets), so no closed-form IK exists. Irrelevant here --
`PinocchioArmIK` is numerical already.

### It imports and drives

`scripts/arctos_sim_check.py --headless --no-render`, all measured off the live
articulation rather than trusted:

- 8 DOFs, `joint1..joint6, jaw1, jaw2`, all resolved by name;
- the repaired joint limits **reached PhysX** -- all six match the derived URDF;
- the mass correction **reached PhysX** -- link masses sum to **10.0000 kg**, not
  upstream's 38.60;
- base drift **0.000000 m** (`fix_base` took), worst arm-joint sag **0.0019 rad**
  holding the home pose at stiffness 2000 / damping 100;
- drives track a commanded pose to **0.0016 rad** worst-case.

Both PhysX read-backs are there because this project has now found *five* cases of
authored physics silently never reaching PhysX. These two are exactly that shape --
a rewritten joint type and a rescaled mass, either of which could compose cleanly
and reach nothing.

### Three traps the spike hit

- **The importer puts `PhysicsArticulationRootAPI` on the intermediate `Geometry`
  scope, not on `base_link`.** `Articulation("<root>/Geometry/base_link")` then
  fails deep inside pxr with `Path.IsValidPathString(NoneType)`, which names
  neither the prim nor the problem, and `simulation_app.close()` turns the raised
  exception into **exit code 0**. `find_articulation_root()` searches for the API
  rather than guessing a path.
- **`simulation_app.close()` drops buffered stdout.** Every PASS line from a
  completed run vanished, leaving a silent exit-0 that looked like an early return.
  `sys.stdout.reconfigure(line_buffering=True)` fixes it; a file-based trace is
  what found it.
- **The URDF importer names its output after the URDF *file stem*, not the
  `<robot name>` attribute.** Caching against `ROBOT_NAME` meant the cache never
  hit and every run re-imported 18 MB of mesh.

### The work cell: bolted flat, no rail, no cable

The B601 needs a rail because it cannot descend to its own base plane. The Arctos
does not, so its cell is the simple one the hardware is sold for: the arm bolted
flat to the work surface, reaching **above** the plane it stands on. Its meagre
0.1403 m of reach *below* its base stops mattering, because nothing it works on is
down there.

`scripts/arctos_scene.py` builds it on the same Isaac packing table the bench uses.

**The mount is measured, not chosen.** Gridding the tabletop at a 0.040 m grasp
height for a range of mount positions:

| mount x | reachable x | reachable y |
|---|---|---|
| -0.30 | -0.35 .. +0.13 | -0.49 .. +0.47 |
| -0.20 | -0.35 .. +0.25 | -0.49 .. +0.47 |
| **-0.10** | **-0.35 .. +0.37** | **-0.49 .. +0.47** |
| 0.00 | -0.35 .. +0.37 | -0.49 .. +0.47 |

`-0.10` is the furthest-back mount that still covers the table's full 0.762 m
depth; every mount behind it loses the front edge. Quote the working **area**, not
a percentage: the table is 2.4736 m long and this arm reaches 0.58 m, so "31.8% of
the table" says more about the table than about the arm.

`WORK_ZONE_X`/`WORK_ZONE_Y` bound that area, and a **bounding box is not the
reachable set** -- it is an annulus about the arm, and the box's far corners sit
0.679 m from the mount against a 0.5839 m reach. `in_work_zone()` applies the
radius as well, and a test asserts all four corners are rejected. A box-only test
hands out every one of them.

### The gripper bottoms out at 80 mm, and that is twice the B601's figure

Same experiment `CLAUDE.md` records for the B601 -- command the tool to a ladder of
heights over the surface and read where it stops tracking. IK is not the
constraint; every height here solves at `min_sv` 0.05..0.14. The **gripper body**
is:

| commanded above surface | top-down measured | level measured |
|---|---|---|
| 0.140 … 0.080 | tracks, < 1 mm | tracks, < 1 mm |
| 0.070 | **stalls at 0.0771** | tracks, < 1 mm |
| 0.060 … 0.020 | stalls at 0.0771 | **stalls at 0.0669** |

So `GRIPPER_BENCH_CLEARANCE_TOPDOWN_M = 0.080` and `..._LEVEL_M = 0.070`, against
the B601's **0.040**. The Arctos gripper is much bulkier relative to its own tool
frame, and anything it is expected to pinch has to present grabbable material at
roughly twice the height.

### Top-down is not merely available here — it is the only one that works

The free-space sweep says both grasps solve at bench height. The **composed scene**
says otherwise, and this is the reason the scene check exists:

| approach | grasp height | work-zone points reached |
|---|---|---|
| top-down | 0.090 m | **5 of 5, worst 3.0 mm** |
| level | 0.080 m | 2 of 5 (worst 188 mm) |
| level | 0.200 m | 5 of 5, worst 2.6 mm |
| level | 0.300 m | 5 of 5, worst 2.4 mm |

Level works perfectly 0.2 m up and fails at the bench, so it is height-dependent:
coming in horizontally at working height puts the arm's own links through the
surface it is bolted to. Solving in free space and reaching in PhysX are different
claims, and only the second one matters.

This is the exact mirror of the B601. That arm **cannot point down**, so it must
approach level. This one **must point down**, because approaching level drives its
elbow into its own bench. Opposite robots, opposite answers, and neither is
guessable from the other.

### The trap that faked three different bugs

The reach check first reported 300-400 mm errors, and the cause was none of the
things it looked like. The solver was innocent throughout -- its own FK sat
**0.01-0.05 mm** from every target. Raising the effort limit from 20 to 60 N m
changed nothing, so it was not torque. What it actually was: the URDF's **assumed
1.0 rad/s velocity limit** means a 4 rad slew takes over four seconds, and the
check was measuring after three. Measure a still-moving arm and it reads exactly
like a failed solve.

Report FK error, joint error and tool error separately, always. Any one of them
alone points at the wrong culprit. `--reach-steps` defaults to 1500 for this
reason and must stay generous.

### The arm rendered as a see-through smear, for two separate reasons

Both were missing data, neither was the renderer or the lighting, and the first
diagnosis found only the second of them. Fix both.

#### 1. Dropping `materials.xacro` made every surface black and invisible

Upstream's three `<xacro:include>` elements are **not** equivalent, and this
module originally treated them as if they were. ``arctos_urdf.trans`` is ROS
``transmission_interface`` wiring and ``arctos_urdf.gazebo`` is a Gazebo plugin --
neither is wanted. But ``materials.xacro`` holds the only **definitions** of the
two materials that every `<visual>` in the model references by name.

Dropping it left ten bare `<material name="paint_metallic_blue_2"/>` references
resolving to nothing, and the importer turned those into:

    color3f inputs:diffuseColor = (0, 0, 0)
    float   inputs:opacity      = 0

**Black and fully transparent**, with no error at any stage. The arm renders as a
smear you look straight through into its own interior, which reads as a broken or
low-resolution mesh and sends the diagnosis a long way from the fault. Inlining the
include gives `diffuseColor = (0.5647, ...)` -- the URDF's 0.7765 sRGB in linear --
and `opacity = 1`.

This is the fifth case in this project of authored appearance or physics silently
never reaching the runtime, and the first one that was self-inflicted.
`_check_materials_are_defined()` now raises on a dangling reference, on a
zero-alpha material, and on a malformed rgba, because a dangling material is
silent in USD and has to be made loud somewhere.

#### 2. The STL import authors no shading normals at all

Read off the imported geometry:

| mesh | points | faces | normals | subdivisionScheme |
|---|---|---|---|---|
| `base_link` | 24683 | 49804 | **0** | `none` |
| `Link_1_1` | 74956 | 150056 | **0** | `none` |

Every mesh, zero normals. STL only ever stores a per-facet normal and no shared
vertices; the converter welds the vertices and drops the facet normals. Nothing
is wrong with the geometry -- the full triangle count survives and subdivision is
correctly off -- but with no normals authored, Hydra falls back to smooth
vertex-averaged ones, which smears shading straight across every hard edge of a
machined part.

`arctos_robot.author_face_normals()` computes them on import, with a crease angle
rather than flat-shading everything: smooth on the finely tessellated cylinders,
the face's own normal at a sharp edge. Authored `faceVarying`, because that is the
only interpolation that can hold two different normals at one shared vertex --
which is precisely what a hard edge is.

**Two traps in doing that, both hit:**

- **The file the importer returns is a 1.2 KB stub over payloads.** Traversing it
  finds no meshes at all -- the first attempt reported "normals authored on 0
  meshes" and looked like it had worked. The points live in
  `payloads/geometries.usd`, and writing through the composed stage would author
  overs into the stub instead. Edit that layer directly, and raise if it yields no
  meshes rather than silently doing nothing.
- **Weight by the angle each face subtends at the vertex, never by area.** Area
  weighting double-counts a flat face that happens to be split into two triangles
  -- which is every quadrilateral in a CAD export. On a unit cube it pulls the
  averaged normal to `normalize((-1, -1, 2))`, only 35 degrees off the face it
  belongs to, inside a 40 degree crease angle, so the corner smooths and the cube
  renders with rounded edges. Measured on the real meshes the difference is large:
  `Link_6_1`, a small flat plate, went from 50% to **100%** flat-shaded and
  `Link_2_1` from 17% to 33%. `crease_normals()` is pure numpy for exactly this
  reason, and a cube-is-100%-hard test is the regression guard.

Note `crease_degrees` is measured from the corner's averaged normal to the face's
own, roughly **half** the dihedral angle, so the default 40 creases at about 80
degrees between faces.

The geometry payload grows 6 MB to 19 MB, which is fine for a gitignored build
artifact. Physics is untouched: points and face indices are not modified, and the
work-cell check reports the same 3.0 mm worst reach error either way.

### Teleoperation: the stick heading has a sign, and it is not guessable

The arm is driven from a gamepad by `scripts/arctos_teleop.py`, over the same
control law as the B601's `--gamepad` -- accumulate an absolute Cartesian target
from stick velocity, leash it against the measured tool, solve with
`PinocchioArmIK` every tick, re-base onto the deliverable pose when the solve
fails, latch the joint target once when the sticks are released. All of that
ports unchanged. Four things do not.

**The chain is square.** `joint1..joint6` against a 6-DOF task, with no rail and
therefore no null space — the exact thing this file warns about for the B601
("solving only `joint1..joint6` would make the task square"). Every B601 `min_sv`
figure was taken *with* the rail's redundancy and none of them transfers.

Measured, and this is the part that does not behave like the B601: conditioning
dips **below `SINGULARITY_FLOOR` (2e-3) during perfectly ordinary driving**. A
pitch-while-translating push reaches `min_sv` **1.7e-03** — while still tracking
0.87 of commanded at `ik_err` 1.8e-03, and recovering immediately afterwards. Jam
the stick past the reach envelope and it reaches **4.8e-06**.

So `min_sv` is **reported and never acted on**, and the scripted test does not
gate on it. Gating would fail a healthy arm: `SINGULARITY_FLOOR` is
`bench_reach`'s threshold for certifying a *static* grasp cell, and a transient
while slewing is a different claim. `SINGULARITY_FLOOR`'s stick fade is likewise
not ported — on a square arm, fading authority near a singularity makes it feel
dead exactly where the operator needs authority to steer out.

That pitch-while-translating case is worth dwelling on, because it is the same
command that wedged Isaac Lab's `DifferentialIKController` on the B601 at `min_sv`
1.5e-05 with the arm never recovering. Here it dips and comes back, which is
`PinocchioArmIK`'s backtracking line search doing the thing a single unconditional
damped step cannot. On an arm with no null space to absorb a bad step, that
difference is worth more, not less — which is why `DifferentialIKController` is
dropped from this path entirely rather than kept behind a flag.

What *is* asserted is **recovery**, the property the target re-base exists for:
after the over-drive left the arm at `min_sv` 4.8e-06, a sustained push still moved
it **189 mm, 0.84 of commanded**, with conditioning back to 1.07e-01. The B601's
measured failure without that re-base was the arm "simply ceasing to respond",
with the target parked against the leash cap and no way back. The assertion is on
*responsiveness*, not direction: the over-drive can throw a square arm right across
its workspace (measured: a +X over-drive ending 0.23 m in −X), and from wherever it
lands "back along the stick" need not point home.

The debug line also reports `sat`, the count of chain joints against a limit. On a
square arm that is a **lost DOF**, not slack taken up elsewhere, and it reads to
the operator exactly like a singularity while being a different fault.

**The `tool-yaw` heading must be built from the measured gripper axes, and one
branch must be negated.** The B601 picks whichever of the tool's raw X/Y *columns*
keeps more of itself horizontal, because its reach axis is tool −X and its pitch
axis is tool Y. Those indices mean nothing here. The Arctos equivalent is
`approach` (fingers, ≈ −Y) and `normal` (≈ +X): `topdown_rotation` sends `approach`
vertical leaving `normal` horizontal, `level_rotation` does the reverse, and they
are orthogonal so the heading is always defined.

But the two candidates point in **opposite directions**. Evaluated:

| yaw | top-down `R@normal` | level `R@approach` |
|---|---|---|
| 0° | `(0, −1, 0)` | `(0, +1, 0)` |
| +90° | `(+1, 0, 0)` | `(−1, 0, 0)` |

So `tool_yaw_heading()` negates the `normal` branch. Without it the operator's
"forward" flips 180° the instant they pitch the wrist between the two grasps --
the same class of silent mapping break as the B601's measured `1.000 → 0.866 →
0.500 → 0.000` heading collapse, and equally invisible until someone drives it.
`tests/test_arctos_teleop_math.py` sweeps the handover and asserts continuity.

A consequence: with the sign fixed the top-down heading at yaw *y* is
`(−sin y, cos y, 0)`, so `--home-yaw` **defaults to −90°**, where stick-forward is
world +X. The homing solve pins that yaw rather than fanning it, because a fan
returns whichever solution is best conditioned and would leave the initial stick
mapping arbitrary.

**The floor on commanded tool height is orientation-aware, and it is partial.**
`GRIPPER_BENCH_CLEARANCE_TOPDOWN_M` (0.080) is not enough on its own: the level
clearance is *lower* (0.070) but the binding constraint in a level pose is the
arm's own elbow going through the table, which is only known to clear at 0.200 m.
So the floor interpolates from 0.080 to 0.200 on how well the approach axis aligns
with world down. It bounds the **tool frame** -- that is the frame the 0.080 was
measured on -- and not the fingers and not the elbow, so it is a measured-backed
mitigation, not a proof of no collision. `--flat-floor` disables the
interpolation for A/B.

**The sticks drive the finger midpoint, not the tool frame.** `--tool-point`
defaults to `fingers`: 0.0407 m out along `approach`, which `gripper_frame()`
already measured. This is the B601's "the jaws are not at the tool frame" lesson
applied before it could cost anything -- there, aiming `gripper_link` at a
connector put the jaws 42 mm past it and closed them on air. `--tool-point frame`
restores the B601's semantics exactly (the offset becomes the zero vector).

The jaws are actuated here for the first time on this branch, as a binary toggle
(`Se3Gamepad`'s gripper channel is a toggle, not an analog trigger).
`vr_teleop_math.gripper_from_trigger()` is deliberately **not** reused: its 0.07 m
open position is a B601 finger position on a joint whose upper limit is 0.0715 m,
**4.7× this jaw's entire 0.015 m travel**, and PhysX would clamp it silently while
the symptom read as "the gripper never opens". Both jaw endpoints are read back off
the live articulation at startup -- a never-before-driven prismatic pair is exactly
the shape of the five cases this project has found of authored physics never
reaching PhysX.

### What the teleop measured

`--scripted-test` replays a fixed stick schedule with no pad and no display, and
unlike the B601's equivalent it **asserts and exits non-zero**, so it is usable as
a canonical check. It also needs no Isaac Lab at all: dropping
`DifferentialIKController` (measured worse on the B601, and this arm has no null
space to absorb a single unconditional damped step) leaves `Se3Gamepad` as the
only Isaac Lab import, and the stub replaces it. So it runs on plain `x-base`.

| quantity | measured |
|---|---|
| home pose | tool 0.9 mm, joint 0.0034 rad, solver FK 0.01 mm, `min_sv` 0.129 |
| +X tracked fraction at 0.15 m/s | **0.94** |
| idle droop after the sticks are released | 0.9–4.0 mm, of which **0.00 mm** in the settled second half |
| worst `min_sv`, ordinary driving | 1.7e-03 (in `pitch+move`) |
| worst `min_sv`, deliberate over-drive | 4.8e-06 — and recovered from |
| responsiveness after the over-drive | **189 mm, 0.84 of commanded** |
| solver-frame residual against the PhysX tool pose | **0.0 mm**, every phase |
| rotation lead under sustained rotation | **0.1200**, exactly the cap |
| lead after releasing the sticks | **0.0000 m** |
| jaws | both endpoints within 0.1 mm |

The frame A/B reads straight off `frame_pushB`, which pushes +X after a 90° yaw:
under `tool-yaw` the displacement has rotated onto +Y (`[-0.008, 0.106, 0.000]`)
because the push follows the tool's new heading, while under `base` it stays on X
(`[0.031, -0.000, -0.007]`). That is the whole difference between the two,
measured. Under `tool` neither the +X direction nor the floor is asserted at all —
the sticks command the end-effector's own body frame there, so stick-forward is not
world +X and the −Z stick does not drive downward.

Two of the table's rows need reading carefully:Two of the table's rows need reading carefully:

- **The 1.0 rad/s velocity limit is not binding at the shipped sensitivity.** That
  limit is the trap that "faked three different bugs" and the reason `--reach-steps`
  is 1500, so it was the main risk to the stick feel. At 0.15 m/s the arm tracks
  0.95 of commanded, so `--max-velocity` exists but is not needed. It is still an
  *assumed* number, and raising it re-derives the URDF and the cached import.
- **The idle droop is the drive, not the latch.** Latching the joint target at the
  measured pose leaves the drive with ~zero error, so the arm takes up load and
  settles a millimetre or two low -- consistent with the 0.0019 rad of sag
  `arctos_sim_check` already measures holding the home pose at stiffness 2000. The
  property the latch actually guarantees is that it *settles* rather than sliding,
  which is what the B601's measured 0.198 m of droop did not, so the check measures
  the second half of each idle phase rather than the whole of it.

**The scripted test steps at a fixed physics dt, and that is not a detail.** Its
schedule is counted in *ticks*, but headless with no rendering the loop runs far
faster than real time, so the live loop's `dt = min(physics_dt, wall_clock)` clamp
hands each tick ~2 ms instead of a frame's 16.7 ms. Motion per phase then varies
with machine load — measured `dt_mean` ranged 0.0021 to 0.0070 across runs, a 3×
spread, which moved every reported number and made the conditioning checks flake
in both directions. Stepping at `physics_dt` makes the run bit-for-bit
reproducible, and it is also the *realistic* value: in a live session rendering
takes longer than 16.7 ms, so the clamp saturates every frame anyway. The clamp is
still computed and asserted each tick; it just no longer perturbs the motion.

### What is still assumed

- **The joint limits.** Upstream publishes none and there is no physical arm.
  `arctos_robot.JOINT_LIMITS_DEG` holds conservative symmetric guesses (J1 +-180,
  J2/J3 +-120, J4 +-180, J5 +-110, J6 +-180 deg), and **every number in this
  section rests on them**. One dataclass, so correcting them re-derives everything
  downstream -- but until they are confirmed, the reach envelope, the mount choice
  and every sweep table are provisional.
- **The effort and velocity limits**, for the same reason. 20 N m turned out not
  to be the binding constraint, but that is a measurement of this scene, not a
  statement about the hardware.
- **The gripper opens 30 mm total** (`jaw1`/`jaw2`, 0-0.015 m each). Nothing in
  this cell needs it yet, but it is a hard ceiling on what this arm can ever pinch,
  and it is small.

Also unmeasured, and cheap to forget: this is a **3D-printed arm with stepper
drives**. The 2 kg payload and the drive stiffness that holds the home pose to
0.0019 rad in sim say nothing about backlash, belt compliance or print-layer flex
on real hardware -- none of which exists in the URDF at all.

## PAROL6 evaluation (branch `parol6`)

The Arctos verdict held, but its **movement looks slow in real-hardware video**, so
this branch evaluates the arm the Arctos is most often compared against. Two things
have to be separated before any of it means anything:

- **In our sim the slowness was ours.** `ArctosUrdfConfig.max_velocity = 1.0` rad/s
  is a number this project invented; upstream Arctos publishes none. This file
  already records that assumption "faking three different bugs".
- **On real hardware it is probably the motion planning, not the drives** -- the
  Hackaday teardown's reading, and not something a URDF can settle.

The PAROL6 helps on the half that is measurable: it ships **`velocity="3"` rad/s**
in its own URDF, corroborated by the vendor's max-speed video (J2/J3 ~25 RPM,
J4/J5 ~50 RPM). Three times the Arctos figure, and **upstream's number rather than
ours** -- which is the theme of this whole branch.

### The servo-only question, answered by torque

The brief was "servo only, 1 kg payload". **That combination does not exist in the
cheap open-source tier, and the reason is torque rather than availability.** Holding
1 kg at 0.4-0.5 m costs ~4-5 N m for the payload alone; with the arm's own moment
the shoulder needs ~10 N m continuous. The Feetech STS3215 behind the entire
SO-ARM/LeRobot family is **2.94 N m stall**, perhaps a third of that continuous.
Arms that genuinely deliver ~10 N m use Dynamixel XM/XH540-class servos, which puts
you at an Interbotix ViperX 300 (750 g working payload) at roughly **$5.5k -- more
than the B601 this whole line of work exists to undercut**. AM-ARM200 claims 1 kg on
STS3215s at 520 mm and publishes no URDF; the claim is ~3x past servo stall.

So: **stepper-driven, and PAROL6.** Vendor figures 400 mm reach, 1 kg near the base
falling to 0.5 kg across the workspace, 5.5 kg, 0.1 mm repeatability.

### Upstream's description is in far better shape than the Arctos's

Worth saying first, because the Arctos experience does not transfer. `parol6.urdf`
is a single valid XML document, 513 lines, each of its 8 links and 7 joints defined
exactly once, real inertia tensors on every link, and **published position limits**.
The Arctos branch's largest caveat -- "the joint limits are guesses, and every
number rests on them" -- does not apply.

Taken from `Source-Robotics/PAROL6-ROS2-MOVEIT` (**MIT**), deliberately not the same
project's `PAROL6-Desktop-robot-arm` (GPLv3), which publishes the same description
under a heavier licence.

Six repairs, all in `scripts/parol6_robot.py`:

1. **`L6` is `type="continuous"`** -- one joint rather than the Arctos's six, and
   upstream even authors a `<limit>` on it that a continuous joint makes Pinocchio
   ignore. Converting to bounded `revolute` is what makes `nq == nv`.
2. **The joints and links share names** (`L1..L6` for both). This repo's first
   convention is resolve-by-name, which that collision makes ambiguous at every call
   site. Renamed to `joint1..joint6`.
3. **`effort="300"` on all six joints** is a placeholder -- 300 N m out of a NEMA17
   is off by two orders of magnitude. Replaced with a figure **derived from the
   motors' own datasheets** through the published reduction ratios (6.4, 20, 18.095,
   4, 4, 10), giving **2.74, 12.22, 10.50, 1.71, 1.71, 1.22 N m**. **First time on
   this project an effort figure is derived rather than guessed.**

   **This was got wrong once, and the correction is the more useful lesson.** The
   first version multiplied those ratios by a single invented 0.50 N m motor torque
   and a flat 0.80 efficiency, on the stated grounds that the BOM called for "six
   48 mm 2 A NEMA17s". It does not. It calls for **three different motors** --
   `17HS08-1004S` 0.16 N m, `17HS16-2004S1` 0.45, `17HS24-2104S` 0.65, in 20/40/60 mm
   bodies, quantities 1/3/2 -- and every torque is published. So this file's claim
   that "the *shape* is published fact; only the scale is assumed" was **backwards**:
   collapsing three motors into one got the shape wrong too. The efficiency was flat
   for the same reason, though the vendor publishes the mechanism per joint (belt on
   J1/J4/J5, planetary on J2/J6, both in series on J3).

   **Then it was got wrong a second time, and this is the more valuable half.**
   Correcting the motors is not enough, because the datasheets publish *holding*
   torque -- the stall figure, the point at which the motor is about to lose
   synchronism -- and a positioning drive cannot be run there. Feeding it in raw
   gave J2 a 10.4 N m ceiling and a computed payload of **8.5 kg near the base
   against a vendor claim of 1 kg**: an answer nobody should believe, produced from
   entirely correct published inputs by using the wrong *quantity*. The URDF
   `effort` wants usable continuous torque, and none of the three datasheets
   contains a torque-speed curve, so that conversion cannot be read off them.
   `ASSUMED_USABLE_TORQUE_FRACTION` is that conversion, and it **ships at 1.0 --
   the raw stall figure -- by the repo owner's explicit decision.** The case for it
   is that every effort in the table is then traceable to a datasheet and nothing
   in the chain is invented. The case against is the paragraph above and it has not
   gone away: the effort table is now an **upper bound rather than a working
   limit**, and `parol6_payload.py`'s figures should be read as ceilings. 0.5 is
   the conventional half-of-holding stepper sizing and remains one flag away
   (`--usable-torque-fraction 0.5`).

   Two facts only a datasheet gave up: the small motor holds **0.13 N m**, not the
   BOM catalogue's "16Ncm" -- the parts list was wrong -- and the EG17 planetary is
   **94%** efficient, not the 0.80 assumed while the vendor page was unreachable.

   Consequences against the original table: J2 went 8.00 -> 12.22 and **J6 fell
   4.00 -> 1.22**, because J6 carries the single smallest motor in the BOM behind
   the second-highest reduction. The wrist, not the shoulder, is this arm's torque
   limit -- which is what PhysX had been saying all along and the old table could
   not express. That ratio is a property of the BOM and survives the fraction: at
   0.5 the same table reads 1.37 / 6.11 / 5.25 / 0.86 / 0.86 / 0.61.

   The result now tracks the vendor's published split rather than dwarfing it:
   1 kg holds out to ~0.20 m radius and 0.5 kg to ~0.25 m, beyond which the model
   is *more* conservative than the vendor. It is not tuned to that; the agreement
   is what makes the derivation worth trusting.

   What is still assumed and is named as such: the **joint -> motor assignment**
   (`parol6_robot.ASSUMED_MOTOR_ASSIGNMENT`), which nobody publishes -- not the BOM,
   not the docs, and the 101-page assembly manual has no motor text at all. The
   quantities plus the published mechanism nearly force it: the two 0.65 N m motors
   pair with the only two 20:1 planetaries (J2/J3), the one 0.16 N m with the
   highest reduction and lightest axis (J6), the three 0.45 N m fill J1/J4/J5. Also
   assumed: the efficiency *values* (belt 0.95, planetary 0.80) and
   `motor_torque_scale`, which replaced the old torque override and **must never be
   tuned to make the payload tables agree with the vendor**.
4. **The masses are ~1.7x too light** -- 3.1697 kg against a vendor 5.5 -- the
   opposite sign to the Arctos's 3.9x-too-heavy. One uniform scale on mass and
   inertia. **This correction is weaker than the Arctos's and must not be quoted as
   equivalent:** there the error was a single wrong density, so one scale was
   *exactly* right; here the missing 2.33 kg is almost certainly six unmodelled
   steppers, which are lumped at the joints rather than spread through the geometry.
   Right total, somewhat wrong distribution.
5. **A `world` link and fixed `base_joint` above `base_link`**, stripped so
   `base_link` is the root and `fix_base=True` does the pinning.
6. **All seven materials are `<material name="">`** with rgba inline -- so the
   Arctos's black-and-transparent trap does *not* repeat, but an empty name seven
   times over is not a material key. Hoisted to named definitions.

The STL meshes carry **no shading normals**, exactly as the Arctos's do. That fix
was lifted out to `scripts/stl_normals.py` and is now shared by both arms unchanged.

### Upstream publishes its limits twice, and the two disagree

| joint | URDF (rad) | URDF width | docs width | note |
|---|---|---|---|---|
| L1 | -1.7 .. 1.7 | 194.8 deg | 246.1 deg | docs wider |
| L2 | -0.98 .. 1.0 | 113.5 deg | 141.6 deg | docs quoted about -90 deg |
| L3 | -2.0 .. 1.3 | 189.1 deg | 395.7 deg | docs quoted about +180 deg |
| L4 | -2.0 .. 2.0 | 229.2 deg | 210.9 deg | URDF wider |
| L5 | -2.1 .. 2.1 | 240.6 deg | 180.0 deg | URDF wider |
| L6 | -3.1 .. 3.1 | 355.2 deg | 360.0 deg | agree |

The docs quote J2/J3/J6 about non-zero standby poses, so the zero offset between the
conventions is unknown and the widths cannot be intersected. **The URDF's are taken**
-- self-consistent with the kinematics actually solved -- transcribed into
`UPSTREAM_JOINT_LIMITS_RAD`, and the build asserts the file still matches so an
upstream change is loud. This is the one thing left to confirm against hardware, and
it is a far smaller caveat than the Arctos's.

### The reach envelope, and the thing that decides the cell

Sampled over 400k configurations of the derived URDF, relative to `base_link`:

| quantity | PAROL6 | Arctos | B601 |
|---|---|---|---|
| max radial reach | **0.3565 m** | 0.5839 m | -- |
| max height above mount | +0.4721 m | +0.8520 m | -- |
| reach **below** its own mounting plane | **+0.0261 m** | -0.1403 m | -0.363 m |

Two things follow, and the second is the important one.

The 0.3565 m is to the **bare flange**: the vendor's 0.400 m is quoted with the
standard gripper fitted and there is no gripper here, so the two are consistent.

**The flange never reaches down to its own base plane, let alone below it.** For a
flat-bolted arm that is harmless in the way that matters -- nothing it works on is
below the surface it stands on -- but the work surface becomes a hard floor with a
dead band above it, and it rules the arm out of the B601's rail-carriage geometry
outright.

Both grasps are available at bench height (alignment 1.000 top-down and level), as
on the Arctos and unlike the B601.

### The working area is a half-annulus, and that is `joint1`

`joint1` stops at **+-1.7 rad (97.4 deg)**, so the arm cannot turn to face anything
behind itself. The zero pose points along world +X and the joint angle *is* the
azimuth exactly (measured: `joint1 = -1.70` puts the flange at azimuth -97.40 deg).
Grasps stop solving a little inside that, at about **+-80 deg**:

    azimuth  -180 -160 -140 -120 -100  -80  -60  -40  -20   +0  +20 ... +80 +100 ...
    solves      .    .    .    .    .    Y    Y    Y    Y    Y    Y  ...   Y    .

So `parol6_scene.in_work_zone()` applies **four** tests -- box, inner radius, outer
radius and **azimuth**. The Arctos's version already warns that a bounding box is
not the reachable set because the set is an annulus; here a box-plus-radius test is
*also* wrong, and by more, because it hands out the entire half of the annulus
behind the arm.

### A ported sweep reported 0 of 84 cells, and the arm was innocent

`arctos_probe.work_band_sweep()` passes a single `yaw` to both the cell's **position
azimuth** and its **tool roll**. Harmless on that arm. Ported straight across, it
reported **0 of 84 top-down cells solved** at every height and radius -- while the
free-space alignment survey said the approach axis reaches 1.000 down at every one
of them. Both were right:

    azimuth   0 deg: of 24 rolls tried, the only one that fails is   0 deg
    azimuth  45 deg: of 24 rolls tried, the only one that fails is  45 deg
    azimuth  90 deg: of 24 rolls tried, the only one that fails is  90 deg

The single degenerate roll at each cell is **exactly the roll that equals the
azimuth**, where the reference axis lies along the radial direction and the base yaw
and the flange roll line up. Coupling the two demanded precisely that roll, 84 times
out of 84. Decoupled, both grasps solve 100% inside the envelope.

For a bare flange the roll about the approach axis has no physical meaning at all,
so `GRASP_ROLLS` is a fixed fan over the circle, deliberately *not* offset to dodge
the degenerate roll. Report a sweep's orientation fan and its position fan
separately; one angle driving both is a coupling waiting to be mistaken for a
kinematic limit.

### The clearance ladder reverses the Arctos's answer

Commanding the tool to a ladder of heights over the table and reading where it stops
tracking, in the composed scene:

| commanded above surface | top-down measured | level measured |
|---|---|---|
| 0.200 … 0.080 | tracks, -0.3 mm | tracks, -0.3 mm |
| 0.060 | **stalls at 0.0757** | tracks, -0.3 mm |
| 0.050 | stalls at 0.0765 | tracks, -0.2 mm |
| 0.040 | stalls at 0.0775 | tracks, -0.1 mm |
| 0.030 | stalls at 0.0783 | +2.5 mm |
| 0.020 | no IK solution | no IK solution |

So `TOPDOWN_FLOOR_M = 0.080` and `LEVEL_FLOOR_M = 0.040`. **Level reaches lower than
top-down here, the reverse of the Arctos**, where level was the *higher* floor
(0.200 m) because a horizontal approach drove that arm's elbow through the table.
That does not happen on this arm. `orientation_floor()` therefore interpolates the
other way, and porting the Arctos's constants would have banned exactly the poses
this arm is best at.

Note also that free-space IK puts the top-down floor at 0.030 m where PhysX puts it
at 0.080. Solving a pose and reaching it remain different claims.

### The mount is measured, and what it cannot do is the headline

| mount x | reachable x (h=0.10) | reachable y | cells solved |
|---|---|---|---|
| -0.20 | -0.23 .. +0.07 | -0.31..+0.29 | 42/525 |
| -0.15 | -0.17 .. +0.13 | -0.31..+0.29 | 44/524 |
| **-0.10** | **-0.11 .. +0.19** | -0.31..+0.29 | **45/524** |
| -0.05 | -0.05 .. +0.25 | -0.31..+0.29 | 45/524 |
| 0.00 | +0.01 .. +0.31 | -0.31..+0.29 | 44/524 |
| +0.05 | +0.07 .. +0.37 | -0.31..+0.29 | 42/525 |

**Read the first column, not the last.** The reachable x-span is ~0.30 m wide at
every mount and simply slides with it: the arm reaches from about its own axis to
0.30 m in front and essentially nothing behind, because behind is past `joint1`.
`-0.10` is shipped because it centres the half-annulus on the table's depth.

**No mount covers the packing table's 0.762 m depth.** The Arctos does; this arm
reaches 0.3565 m and covers ~0.30 m of the depth wherever it is bolted. So
`Parol6MountConfig` deliberately does **not** carry the Arctos's `reach_margin_x >= 0`
assertion, which would reject every mount and read as a configuration error rather
than the measurement it is. It asserts the working area lands on the table instead,
and reports the shortfall.

### It imports, it drives, and it reaches its work zone to 0.7 mm

`scripts/parol6_sim_check.py --scene --headless --no-render`, all read off the live
articulation:

**These are the bare-flange, rail-less figures this evaluation was made on**, kept
because they are what the arm alone does; `Parol6UrdfConfig(rail=False, tool="none")`
still rebuilds that robot and a test asserts it stays reproducible. The shipped cell
adds the SSG-48 and the rail, and its numbers are in "The rail is the seventh DOF".

- 6 DOFs, `joint1..joint6`, all resolved by name -- which doubles as the read-back
  that the **joint rename reached PhysX**;
- the repaired joint limits reached PhysX, all six matching the derived URDF;
- the mass correction reached PhysX: link masses sum to **5.5000 kg**, not 3.17;
- base drift **0.000000 m**, worst arm-joint sag **0.0015 rad** holding home;
- drives track a commanded pose to **0.0008 rad**;
- **5 of 5 work-zone points reached, worst 0.7 mm** (the Arctos's was 3.0 mm).

### Teleoperation

Same control law as the B601's `--gamepad` and the Arctos's. Five things differ, and
most of them had to be measured rather than reasoned about:

**The stick frame is `polar`, not `tool-yaw`.** This is the big one and it is not a
preference: `tool-yaw` reverses at 45 degrees of wrist pitch and a Cartesian sideways
axis walks the tool out of the annulus. Both are documented at length above. The
Arctos's careful heading-sign derivation *does* port -- the raw branches sit at dot
-1.000 at every roll here too, so its negation is needed -- but that only makes the
two canonical grasp poses agree and does nothing for the poses between them. **Porting
a fix without porting its test is how that went unnoticed.**

**The height floor runs the other way**, per the clearance ladder above.

**The gripper channel drives the SSG-48's jaws** as a binary toggle. This file used
to say there was no gripper and that the channel drove nothing; both stopped being
true when the tool was fitted.

**The home radius is 0.18 m, not the Arctos's 0.25.** Not cosmetic: the working
annulus is 0.10-0.31 m against a 0.3565 m reach, so homing at 0.25 leaves 0.106 m in
front, and the scripted test's own +X phase commands 0.1125 m -- landing at radius
0.3625, past the envelope. Measured consequence: a joint saturated on that phase and
**stayed** saturated, the arm could not descend afterwards, and the failure surfaced
three phases later as "the tool floor never engaged". Size a home pose against the
envelope it lives in.

What `--scripted-test` measures:

| quantity | measured |
|---|---|
| home pose | tool 0.2 mm, joint 0.0011 rad, solver FK 0.01 mm, `min_sv` 0.114 |
| +X tracked fraction at 0.15 m/s | **0.94** |
| idle droop after release | 0.1-0.9 mm, of which **0.00 mm** in the settled second half |
| worst `min_sv`, ordinary driving | **7.66e-02** |
| worst `min_sv`, deliberate over-drive | **6.18e-02** |
| responsiveness after the over-drive | **169.7 mm, 0.75 of commanded, all of it back along the stick** |
| solver-frame residual against the PhysX tool pose | **0.0 mm**, every phase |
| floor engagement | engages and holds at 68.9 mm of descent |
| polar radius drift, 30 net-zero swing cycles | **-0.000 mm** |

All measured under the shipped `polar` frame. Under the earlier Cartesian default the
first three read 3.97e-02, 3.58e-02 and 167 mm with only 6.7 mm back along the stick --
polar improves them because pulling back is radially inward, which always points home.

**Both `min_sv` figures stay well above `SINGULARITY_FLOOR`, which the Arctos's do
not** (1.7e-03 ordinary, 4.8e-06 over-driven). Do not read that as this controller
being safer -- it is the same controller on a shorter arm. The
working annulus is only 0.21 m deep, so the leash and the target re-base retire an
over-drive long before the elbow can straighten. **The envelope defends the
conditioning.** `min_sv` is still reported and not gated, because the *policy* is
what is being kept: a chain can be driven into a singularity whether or not it is
square. **Those two figures are from the square-chain era and no longer hold** —
see "The rail is the seventh DOF" below, where the same schedule reads 1.03e-04 and
2.95e-03.

The schedule's last phase is this arm's own failure mode and has no Arctos
equivalent: a sustained sideways push walks it into **`joint1`'s limit**, which on a
square arm is a lost DOF that imitates a singularity while `min_sv` stays healthy
(measured: `sat=1` at `min_sv` 3.9e-02). That is what `last_saturated_joints` exists
to tell apart, and it is the common case here rather than an edge case.

### The stick frame flipped 180 degrees, and only live driving found it

`tool_yaw_heading()` picks between two candidate axes -- `approach` and `-normal` --
by whichever keeps more of itself horizontal. **Measured on a continuous pitch
sweep, that branch switch reverses the operator's forward at 45 degrees:**

    pitch   reach_h  compl_h   branch   heading
      40d     0.643    0.766   normal   (+1.000, +0.000)
      45d     0.707    0.707   normal   (+1.000, +0.000)
      50d     0.766    0.643    reach   (-1.000, +0.000)  <- flip

It cannot be repaired by a sign change. `approach` and `normal` are **orthogonal in
3D**, so their horizontal projections are not generally parallel -- in a pitch sweep
they are anti-parallel. No fixed negation makes a switch between them continuous.

**The test that passed was the wrong test.** It compared `topdown_rotation(roll)`
against `level_rotation(roll)` -- two *different* rotations that happen to agree at
dot +1.000 -- and reported continuity while the arm was unusable. The property
needed is continuity along **one continuous path**, and only a sweep can check it.
`tests/test_parol6_teleop_math.py` now sweeps pitch and asserts the flip is still
there, so `tool-yaw` cannot quietly become the default again.

This was found by an operator driving the arm with a pad and reporting "d-pad up is
fine up to a certain angle, after that the forearm rotates". Neither the scripted
test, nor `--axis-check`, nor the unit tests caught it, because all three exercise
poses rather than paths.

### `polar` is the default frame, because the workspace is an annulus

The same session surfaced a second problem, and this one is geometry rather than a
bug. Pushing sideways in Cartesian Y holds X fixed, so the **radius grows**:

| tick | cmd X | cmd Y | radius from mount | in work zone |
|---|---|---|---|---|
| 87 | +0.126 | -0.016 | 0.227 | yes |
| 89 | +0.125 | -0.106 | 0.249 | yes |
| 91 | +0.125 | -0.234 | 0.324 | yes |
| 92 | +0.125 | -0.265 | **0.348** | **no** |

0.25 m of sideways stick took the tool from 0.227 m to 0.348 m against a 0.3565 m
reach and out of the work zone. On an arm whose reachable set is an annulus 0.21 m
deep, a Cartesian sideways axis spends its whole travel budget going outward.

So `apply_command_frame` gained a `polar` frame and it is now the default: left
stick up/down moves **out/in radially**, left/right **swings around the base at
constant radius**, Z and the rotations are unchanged. Measured on the same push,
radius went 0.180 -> 0.184 instead of 0.180 -> 0.206.

**Its heading comes from the tool's POSITION about the base, not its orientation**,
which is what makes the flip above structurally impossible: no wrist rotation can
change the tool's azimuth. That is asserted directly -- the same pitch sweep that
flips `tool-yaw` moves the polar heading by less than 0.01.

It also improved the numbers the scripted test already reported: worst `min_sv` rose
from 3.97e-02 to 7.66e-02 in ordinary driving, and the post-over-drive recovery from
167 mm with 6.7 mm back along the stick to **169.7 mm with all of it back along the
stick** -- because in polar, pulling back is radially inward, which always points
home.

#### The tangent step ratchets, and calling it "not a fault" was wrong

The first implementation integrated a polar command by converting it to a world
direction and adding `direction * dt`. That steps along the **tangent** of the
circle, which always lands outside it -- and because the tangent points outward in
*both* directions, swinging back does not cancel the error. It accumulates:

    swing cycle    1     2     3   ...   12
    radius drift  +1.3  +2.6  +4.0  ...  +15.4 mm

Measured with a net-zero commanded arc, so every millimetre is error, against a
`base` frame that drifts 0.00 mm over the same schedule. On a working annulus 0.21 m
deep this walks the tool out of the reachable set during ordinary driving.

This was noted when polar was written, quantified at "~4 mm over 0.10 m of arc", and
**dismissed in this file as "a polygon approximating a circle, not a fault"**. It was
reported from live driving the same day as "it runs good but the errors build up and
it misbehaves". A bounded per-operation error and a *monotonic* one are different
things, and the question to ask of any incremental integrator is not how big one
step's error is but whether repeated opposite operations cancel it.

`advance_polar_target()` rotates the target about the base by the arc angle instead,
which is exact: the radius moves only when the radial channel asks. Measured after:
**-0.000 mm over 30 swing cycles**, with the radial channel still delivering its
commanded 100 mm. `tests/test_parol6_gamepad.py` asserts the net-zero-arc property
for both frames.

Note the arc angle is `tangential_rate * dt / radius`, so the tangential stick is a
constant **linear** speed rather than a constant angular one -- it feels the same
whatever radius the tool sits at, and it necessarily spins faster near the base.

`apply_command_frame`'s polar branch still exists and returns the instantaneous
*direction*, which is what `--axis-check` and the frame tests want. It must not be
used for integration, and says so.

On the base axis itself the azimuth is undefined -- `polar_heading()` returns `None`
and the caller falls back to the base frame rather than dividing by zero, which the
0.10 m keep-out radius should prevent anyway.

### What live driving caught that no automated check did

Worth recording as a class, because this branch has now hit it twice in one session:
**`--scripted-test`, `--axis-check` and the unit tests all exercise poses; none of
them exercised a path.** The heading flip needed a continuous sweep. The Cartesian
sideways problem needed someone to push a stick until it ran out. Both were invisible
to a check that samples configurations and asserts on each one independently.

`--axis-check` was added during that session and is the right first diagnostic -- it
drives each channel alone through the real controller and PhysX and prints where the
tool went -- but note that it too only proved the *instantaneous* mapping correct. It
reported nine clean rows while the frame was still capable of reversing.

### `simulation_app.close()` discards the exit code, not just exceptions

`CLAUDE.md` already records that `simulation_app.close()` turns a raised exception
into exit 0. **It is broader than that: it does the same to an ordinary non-zero
return.** Measured three ways on `parol6_sim_check.py`:

    raise SystemExit(1) after close()  -> process exits 0
    os._exit(1)         after close()  -> process exits 0
    os._exit(1)         before close() -> process exits 1

`close()` does not return -- Kit tears the process down from inside it and sets the
status itself -- so anything after it is dead code. A run printing
`FAIL: ... 1 check(s) failed` still exited **0**, which means neither this check nor
**`arctos_sim_check.py`, which AGENTS.md lists as canonical**, could gate anything
reading an exit status. Both now flush and `os._exit(code)` *before* close, and both
catch `BaseException` so an exception cannot leave the code unset.

This is not a footnote: it cost a debugging cycle on this branch directly. The first
`parol6_teleop.py --scripted-test` run failed with an `AttributeError` on line 810
and reported **exit 0 with no traceback at all**, which reads exactly like "the app
started and stopped".

### Driving it is a test that none of the automated checks replace

Two of this branch's three real control bugs were found by a person with a pad in
about ten minutes, after every automated check was green:

| symptom reported | actual fault |
|---|---|
| "d-pad up is fine to a certain angle, after that the forearm rotates" | `tool_yaw_heading` reverses at 45 deg of pitch |
| "left/right also moves the eef forward" | not true -- X held to 1 mm; the *arm* swings. But it exposed the radius growing 0.227 -> 0.348 m |
| "runs good but the errors build up and it misbehaves" | the polar tangent-step ratchet, +1.3 mm per swing cycle |

The third was a bug this file had already described and dismissed. Note also that the
operator's second report was **wrong about the mechanism and right that something was
wrong** -- the telemetry contradicted the stated symptom and still led to a real
fault. Take the report as evidence, then measure rather than argue.

`--axis-check` exists because of this session and is the right first diagnostic: it
drives each gamepad channel alone through the real controller and PhysX and prints
where the tool went, with no pad and no display. But it shares the blind spot --
it printed nine clean rows while the frame could still reverse mid-motion.

`--debug-input` prints commanded *and* measured tool pose plus the live heading, which
is what let a report of "wrong axis" be separated from the frame, from the envelope
and from the pad in a single pass.

### The rail is the seventh DOF, and the operator owns it

`CLAUDE.md` answered "is it a kitchen arm?" with no, and named the two shapes that
would work: "the gantry-plus-rail approach the kitchen build used, or an arm in the
0.8-1.0 m class". The rail is the first of those. `parol6_rail.py` shipped it as
static hardware with the sliding DOF explicitly deferred; this is that DOF.

**The action vector is the articulation's own** -- `rail_joint`, six arm joints,
two jaws -- which is what the imitation-learning work this project is heading for
needs: a policy predicts that vector, and a rail outside it would leave
demonstrations bifurcated. `--rail-mode` decides only **who sets the rail's value**,
not whether it is in the action.

It shipped as `solved` (`PinocchioArmIK` given `[rail_joint, joint1..joint6]`, seven
against a 6-DOF task, the arm redundant and the "square chain" retired) and that was
**wrong to drive**, which only a person with a pad found. The default is `driven`:
the triggers command the carriage and the arm is solved about it. See "Redundancy
plus a prismatic joint" below -- it is the most transferable thing in this section.

`bench_robot.py`'s surgery ports directly: a `rail_base` link becomes the URDF root,
`fix_base=True` pins it, and `base_link` hangs off a prismatic `rail_joint` below.
Three things do not port.

**The axis sign is this arm's own.** A URDF axis lives in the joint frame, which an
identity origin makes the parent frame -- the prim's. The B601's prim is unrotated so
its `0 1 0` is plainly world +Y; this one is **yawed 180 degrees** to face the
counter, so local +Y is world -Y and the axis is `0 -1 0`. `RAIL_AXIS_LOCAL` is one
tuple read by both the URDF writer and the controller, because a disagreement there
is silent: the arm slides the wrong way with every joint position looking healthy,
which is exactly how the SSG-48's jaws went out sideways instead of closing.
`parol6_sim_check` drives the joint and reads the direction off PhysX rather than
trusting any of that.

**The carriage plate is drawn on `base_link`, not on `rail_base`.** The B601 puts it
on the root, which `fix_base` pins -- fine there, wrong here: a plate on the anchor
stays at mid-rail while the arm slides 1.37 m away from it.

**The polar frame has to be re-centred, and then anchored.** This is the trap, and
it is silent both times.

`polar_heading()` and `advance_polar_target()` take radius and azimuth about the
solver's root. That root is now the *fixed* `rail_base` at rail centre, not the
shoulder. Slide the carriage a metre and a tool 0.18 m in front of the shoulder
reads as radius 1.02 about the rail centre; "radially out" comes to mean "along the
counter" and the annulus the frame is built on is no longer centred on the arm.
Nothing raises. Both functions took an `origin`, defaulting to zeros so every
rail-less call keeps its meaning.

Then the obvious `origin` -- the **measured** rail -- turned out to be wrong too,
and worse. It closes a loop: a tangential swing lets the redundant solver run the
rail a little, which moves the centre the next arc is swept about, which changes the
radius, which the solver answers with more rail. Measured on the existing net-zero
30-swing schedule: **21.5 mm of radius walk**. That is precisely the ratchet
`advance_polar_target` was written to eliminate, arriving by a different route, and
the test written for the first one caught the second. The origin is the **commanded**
carriage, which moves only when the operator pulls a trigger. Back to 0.000 mm.

Note the general shape: *the frame a command is expressed in must not be a function
of the solver's own choices.* Redundancy makes that easy to violate.

**The slide integrates the rail joint directly, and translates the Cartesian target
along the rail by the same amount.** Both halves are needed: the joint command is
what moves the carriage, and the matching target translation is what keeps the arm
holding its pose *relative* to the carriage instead of folding to stay put in the
fixed root frame. It is added after the frame conversion -- run through `polar` it
would be read as a radial/tangential pair and swing the target about the shoulder
instead of carrying it down the counter.

**The slide is leashed against the measured carriage**, at 0.1 s of travel. It is a
velocity input, and this file's rule for those holds here as everywhere: an
accumulated target the hardware cannot keep up with winds up with nothing showing the
operator how far ahead it has got. Measured without it, releasing the trigger left
the target ~20 mm past the carriage, which kept travelling after the operator stopped
asking -- and the idle-latch check read 17.4 mm of "droop" that was really the slide
finishing itself.

**Solving the arm about the carriage means telling the solver where the carriage is.**
`rail_joint` is not a controlled joint in `driven` mode, so Pinocchio holds it at the
model's neutral 0 unless told otherwise, and every pose is then for a robot standing
at rail centre. `PinocchioArmIK.set_fixed_joint()` exists for that, and
`_measured_chain_q()` calls it -- deliberately *there* rather than in `step()`, so
every caller about to run FK or a Jacobian gets a model that matches the robot.
Measured with the sync missing: the arm chased a target the carriage was already
carrying it toward, so a slide moved the tool **twice** as far as the rail, and the
solver-frame residual read **364.6 mm**. Measured with it in `step()` only: the model
went one tick stale across a physics step, 4.2 mm at 0.25 m/s, which would have
tripped the 5 mm frame assertion the moment the rail got faster.

#### Redundancy plus a prismatic joint: the minimum-norm step picks the rail

This is the general lesson and it is not about this arm.

A damped-least-squares IK step minimises `||dq||` over the joint vector. On a chain
mixing prismatic and revolute joints that norm **adds metres to radians**, which is
dimensionally meaningless -- and it decides which joint does the work. A prismatic
column is metres-of-tool per metre-of-joint, magnitude **1**. This arm's revolute
columns are metres per radian, **0.1 .. 0.35**, because it is short. So the carriage
is three to ten times "cheaper" than any arm joint, and the solver reaches for it to
satisfy anything with a component along the rail.

Measured on `--axis-check` with the rail in the chain:

| channel | tool moved | carriage moved |
|---|---|---|
| left stick UP/DOWN (radial) | 0.107 m | **0.000** |
| left stick LEFT/RIGHT (swing) | 0.097 m | **0.094** |
| D-pad RIGHT (**pure roll**) | 0.494 rad | **0.081 m** |
| right stick RIGHT (**pure yaw**) | 0.494 rad | **0.040 m** |

A swing delivered 96% of itself by sliding the whole robot, and a command with *no
translation in it at all* travelled the carriage 81 mm. With the rail driven instead,
every one of those rows reads `0.0000` and only the triggers move it.

Weighting the rail's column would fix the swing and break the slide: the trigger's
own motion would then be delivered by the arm first and the carriage only once the
arm ran out. The fix has to be structural, not a scalar.

Note what the operator actually reported: *"when I try to move forward or backwards
it's sliding, but the slide buttons themselves also work."* The forward/back channel
is the one column in that table that was already clean. **Right that something was
wrong, wrong about which control** -- the same shape as the earlier report this file
records ("left/right also moves the eef forward" -- it did not; the arm swung). Take
the report as evidence and go measure; do not argue with it and do not take the
stated mechanism as the fault.

`--axis-check` printed nine clean rows through all of this, because it reported only
the tool delta. It reports the **carriage on every row** now, which is the column
that makes this visible in one pass.

Input is the **triggers**, read through `gamepad_input.GamepadInput` beside
`Se3Gamepad` and combined into a signed axis exactly as `gamepad_ik.py` already does
for the B601. `Se3Gamepad`'s vector is full -- six motion channels plus the gripper
toggle, which now drives the jaws -- and its binding table reaches no trigger and no
shoulder at all. `RailGamepad` composes the two rather than forking a vendored class.

#### The bug this found in `arm_ik`, which is shared with both other arms

`PinocchioArmIK.solve()` stepped the **whole model's** Jacobian while
`frame_jacobian()` sliced to the controlled columns, then returned only the
controlled slots -- so the caller got a configuration whose FK is *not* the pose the
solve converged on.

It had always been latent and always been harmless, because every joint outside a
controlled set was a gripper finger: downstream of the tool frame, contributing a
structural zero column, so the extra freedom did nothing. `frame_jacobian`'s own
docstring says as much. **The rail is the first uncontrolled joint that moves the
tool**, and it turned a solved work-zone cell into a **360 mm reach error while
reporting `last_error` 7.7e-05 and `last_success` True** -- the solver quietly using
a DOF it was told not to control, then discarding the value. Restricting the step to
`q_indices` puts every cell back to 0.02 mm. The B601 and Arctos checks report their
recorded numbers unchanged either way, as the structural-zero argument predicts.

This is the same family as the entry above it: an IK solver must not credit itself
with motion it is not going to hand back.

#### A fixed joint is not a fixture, and the fluid is what exposed it

Reported as "the things on the table are jumpy, including the sink". The sink is the
tell: it is a *fixture* and should not move at all.

Both fixtures compose as free dynamic bodies with no joint to world, and the
`gamepad` branch held them with a `UsdPhysics.FixedJoint`. **That is a solver
constraint, not rigidity**: the body is still simulated, still has finite mass, and
every contact pushes it before the constraint pulls it back. Measured, 240 steps
after settling, peak-to-peak:

| scene | sink | counter | crumbs |
|---|---|---|---|
| CPU, no fluid | 0.000 mm | 0.000 mm | 0.000 mm |
| GPU dynamics, no fluid | 0.000 mm | 0.000 mm | 0.000 mm |
| **GPU + PBD fluid, fixed joints** | **0.432 mm** | 0.000 mm | 0.648 mm |
| GPU + PBD fluid, **kinematic** | **0.000 mm** | 0.000 mm | 0.724 mm |

So it appears only once the fluid is in the scene — particles reaching the basin
nudge the sink, and a joint-held body answers by oscillating. **The scene had been
fine for its whole life until a spill was added to it**, which is why nothing had
noticed.

Kinematic is the right authoring and the fix: a kinematic body is not simulated at
all, is infinitely massive by definition, and cannot be pushed. Which is what a
fixture *is*.

The remaining ~0.6 mm of crumb motion is water flowing around 2 g crumbs — real
physics, left alone. Raising the solver to TGS with 32 position iterations was tried
and is **not** shipped: it moved the crumbs' worst case 0.772 → 0.575 mm while making
the *mean* worse (0.223 → 0.267), which is noise, not an improvement, and it costs
solver time every step.

#### SDF against SDF is not a supported pair, and it reads as "something is blocking it"

Reported from driving: the zucchini could not be picked up, *while every collider
looked correct on screen*. Both causes are consequences of **scaling a SimReady
asset**, and neither reports itself.

**The collider was an SDF, and so are the jaws.** The asset ships
`physics:approximation = "sdf"` with `PhysxSDFMeshCollisionAPI`, and
`parol6_gripper.author_sdf_collision` gives the SSG-48 an SDF at resolution 256.
PhysX's SDF collision is built for a mesh against **convex** shapes — it samples one
body's vertices against the other's distance field — and SDF-against-SDF is not
supported. The jaws stop on nothing. A courgette is a bent cylinder, so `convexHull`
loses nothing and puts the pair back to the case SDF exists for.

**A USD scale does not rescale an authored mass.** The scene scales the asset 0.70 to
bring it inside the jaws, cutting its volume to 0.343 of native — but `physics:mass`
is an authored number and stayed at the full-size 0.3356 kg. That left a 144 mm
vegetable at **2247 kg/m³, denser than concrete**. Grip is friction against clamp
force, so that is an independent second reason it would slip. Corrected to 0.115 kg,
by the cube of the scale actually authored on the prim rather than an assumed one.

Note what made this hard to see: the asset composes **instanceable**, and
`Usd.PrimRange` walks straight past an instance proxy — so a probe of the produce
subtree found a rigid body with *no collider at all* until it was re-run with
`Usd.TraverseInstanceProxies()`. `_deinstance_subtree` already existed for the
counter and is what the fix reuses. `verify_produce()` now **raises** if an SDF
collider survives, because the failure it causes looks like anything but a collision
setting.

#### The scene carried two carriage plates, and the spare one was blocking the arm

`parol6_rail`'s docstring and this file both said the plate on `base_link`
**replaces** the static one — because a plate on the rail anchor stays at mid-rail
while the arm slides 1.37 m away from it. The base_link one was duly added. **The
static one was never deleted**, so the cell carried both, and the spare had a
`CollisionAPI` while the rider is visual-only.

It sat at world x 0.3190…0.5590 just under the counter top, and the work zone runs
x 0.085…0.3405 — so **21.5 mm of it lay inside the reachable band**, at rail centre,
which is exactly where the work-zone check probes. That is what
`parol6_sim_check --scene` had been reporting as

    FAIL: parol6 reach -- worst tool error 139.1 mm (tolerance 10 mm)

for long enough that it was twice written off as a pre-existing failure unrelated to
whatever was being changed. It was pre-existing; it was also a box the arm was
hitting. Deleting the duplicate returns the check to **5 of 5 points, worst 1.0 mm**.

The rider had its own bug, cosmetic but glaring: `carriage_plate_offset_x` was
`+0.064` where the casting it sits under is centred at local **−0.064**. `base_link`
is yawed 180° to face the counter, so local +X is world −X, and the plate was pushed
**149.5 mm into the counter**. Corrected, and shortened 0.24 → 0.205 m so it clears
the counter's front face by 5.5 mm — the same clearance the beam gets.

Two lessons worth keeping. **A "replaces" in a docstring is not a deletion**, and
nothing here checked that the thing being replaced was gone. And a reach failure
that survives several unrelated changes is not thereby *explained* — this one was
filed as background noise for as long as it was inconvenient.

#### Measured

Rail length is derived, not chosen: `DEFAULT_TRAVEL = COUNTER_HALF_LENGTH_Y -
2 * post_section` = **1.3713 m**, so `beam_length` is **3.0226 m** -- exactly the
counter's own length, ends flush, with the posts at +-1.4763 inside them.

`parol6_sim_check.py --scene`, read off PhysX:

| quantity | measured |
|---|---|
| DOFs | **9**, `rail_joint` first, all resolved by name |
| link masses | 6.4000 kg = 5.50 arm + 0.400 tool + **0.500 carriage** |
| rail limits off PhysX | -1.3713 .. +1.3713, matching the derived URDF |
| rail forward / reverse | joint +-1.3713 -> base +-1.3713 m **along world Y** |
| off-axis drift, tool ride error | **0.00 mm** both, both directions |
| work zone | 5 of 5, worst 1.2 mm, solver FK 0.02 mm every cell |

`parol6_teleop.py --scripted-test`, which passes every assertion in both modes:

| quantity | `driven` (shipped) | `solved` | no rail, before |
|---|---|---|---|
| home tool / joint / FK | 0.4 mm / 0.0016 rad / 0.02 mm | same | same |
| +X tracked | 0.95 | 0.95 | 0.95 |
| `+rail` carriage, tool along world Y | +0.3646 m, +0.3689 m (0.98) | +0.3588, +0.3629 (0.97) | -- |
| off-axis during a slide | 1.6 mm | 0.5 mm | -- |
| carriage moved by a swing or a roll | **0.0 mm** | 94 mm / 81 mm | -- |
| `joint1_limit` tracked | 0.58, `sat=1` | **0.92**, `sat=1` | 0.58, `sat=1` |
| responsiveness after over-drive | 202.0 mm, 0.90 | 204.9 mm, 0.91 | 197.1 mm, 0.88 |
| worst `min_sv`, ordinary driving | 1.43e-03 | 1.03e-04 | 2.04e-03 |
| worst `min_sv`, over-drive | 3.80e-03 | 2.95e-03 | 4.43e-03 |
| solver-frame residual | 0.0 mm every phase | 0.0 mm | 0.0 mm |

Read the `joint1_limit` row and the carriage-slide row together, because they are the
whole trade and they point opposite ways.

`solved` genuinely **helps where the rail is the missing DOF**: a sideways push that
ends against `joint1`'s stop tracks 0.92 of commanded instead of 0.58, because the
solver runs the carriage to relieve it. That is real, and it is what redundancy is
for.

`solved` also **slides the robot when nobody asked**, including on commands with no
translation in them. That is not a tuning problem, it is the units argument above,
and it makes the arm unpleasant to drive in a way no automated check here noticed.
The trade is not close: a driver can slide the carriage themselves in a moment, and
cannot un-slide a base that wanders under a wrist rotation.

Neither mode helps **conditioning**, and `solved` hurts it. A 6x7 Jacobian cannot
have a smaller `min_sv` than the 6x6 at the *same* configuration -- but the solver no
longer visits the same configurations, and on the sustained wrist yaw it answers from
an arm posture the square chain could not have reached, at 1.6e-04. Redundancy buys
reach, not conditioning. `min_sv` stays reported and never gated.

Two schedule changes, both physics rather than bookkeeping, and both about the same
thing: **the carriage coasts.** Every still phase before the rail followed motion the
arm made with its own joints, which stop within a tick or two of the target being
latched. A 0.25 m/s axis carrying a 6 kg robot does not.

The still phases after any rail motion went from 30 ticks to 90, because a 30-tick
still was still moving 4.8 mm through its own second half. And the whole-phase droop
bound gets the carriage's stopping distance added to it, but **only** when the
carriage was moving into that phase: releasing the trigger re-bases the rail target
onto the measured position at once, and the drive still needs about three ticks to
arrest it, coasting ~13 mm. The settled-half check stays at 1 mm and is the assertion
that actually guarantees the latch holds -- 0.49 mm through that same phase.

### VR over CloudXR: the picture is live and the arm is not

**OPEN BUG.** `--vr --cloudxr` streams a correct stereo picture to a Meta Quest and the
arm cannot be driven at all. `TeleopManager` never invokes the head or the controller
observer. Measured live:

    [parol6_teleop] XR state: profile='vr' enabled=True display=True status=Running XR
    [parol6_teleop] OpenXR: Connected
    [Teleop][Anchor] Created at '/World/XRAnchor', pos=(0,0,0), mode=fixed
    WARNING: no valid headset pose after 30s ... callbacks=0 state=waiting for headset snapshot
    WARNING: no valid right controller grip pose after 30s ... callbacks=0 source=none
    color swapchain failures: 0    "did not call every XR Function": 0

Getting here cost four separate faults, three of them now fixed. They are recorded
because each one **completely masked the next**, and three of the four produced the
identical user-facing symptom -- "it connects and the headset is blank" -- from
unrelated causes.

#### 1. The experience file, which decides whether XR exists at all

`parol6_teleop.py` hardcoded `experience="/isaac-sim/apps/isaacsim.exp.full.kit"`. That
experience only **registers** `omni.kit.xr.core` and never starts it -- the Kit log says
`[ext: omni.kit.xr.core-109.0.0] registered` with no matching `startup` -- so
`_start_stereo_xr()` died on `ModuleNotFoundError: No module named 'omni.kit.xr'`, which
reads like a broken install and is really the wrong `.kit` file. `12a653c` had ported
`_start_stereo_xr` from the B601 and left behind the line directly above it in the
reference. `isaacsim.exp.base.xr.vr.kit` is the right one; `_WANT_XR` selects it.

**`--vr-scripted-test` runs on the XR experience too**, as the B601 keeps both of its
headless checks there. It never calls `_start_stereo_xr()`, so it needs no headset --
and it is the only automated proof this cell composes under that experience at all. Its
13 phase lines are bit-identical either way, which is what makes the move safe.

#### 2. The B601's render budget is not portable to this cell

`renderQuality="quality"` with `resolutionMultiplier=0.9` asks CloudXR for a
**4096x3584 RGBA8 swapchain per eye**. The B601's bench fits that on the 8 GB dev card.
This cell does not: CloudXR's own runtime holds ~2 GB and `--spill` puts a PBD fluid on
the same GPU. Two identical runs reached `Running XR` and `OpenXR: Connected` and then
**crashed** 72 s in, inside `CreateRtxHydraEngineWithFlags`:

    [omni.rtx] Out of GPU memory allocating resource 'XR Shareable Swapchain Texture
      - display: hmdRight aov: LdrColor resolution: 4096 x 3584 ...'
    VkResult: ERROR_OUT_OF_DEVICE_MEMORY        crash report: gpuOutOfMemory='oom'

It is a **crash, not an exception** -- Kit dies in the renderer, so no Python guard can
catch it and the only defence is not asking for the allocation. `--xr-render-quality`
(default `balanced`) and `--xr-resolution-scale` (default 0.5, i.e. 31% of the pixels)
exist for this. Pixel cost is quadratic; the `omni.rtx` error names the exact resolution
it failed on, which is the number to size against.

#### 3. An anchor at the world origin is inside the counter

`TeleopManager` creates `/World/XRAnchor` at `(0,0,0)` and the B601 leaves it there
until a head pose arrives. That is safe **on its stage** -- a bare table in open space --
and fatal here, where the origin is floor level directly under the counter body. The
operator sat inside geometry looking at black, and if the head observer never fired
(see 4) they stayed there until `_configure_xr_view` timed out and **raised**, killing a
connected session. Same code as the B601, different scene, opposite outcome.

`_configure_xr_view` now seeds position **and** a yaw-only rotation taken from the
eye->look_at bearing before waiting, and warns instead of raising. Two further notes:

- **The seeded anchor is a FLOOR origin, not an eye.** CloudXR reports a stage-relative
  head pose, so the operator's own standing height stacks on top of it: seeding at eye
  height 1.28 put them ~1.5 m higher again, reported from the headset as "right above
  the bot". `ASSUMED_STANDING_EYE_M` (1.55) is subtracted so `--xr-eye-position` means
  the same thing on the seeded and calibrated paths. The calibrated path never had the
  problem -- `compute_xr_anchor()` subtracts the measured head position.
- Seeding position alone leaves the anchor rotation at identity, so the operator's world
  heading is whichever way they happen to be physically facing. It was reported as the
  view being off to the "left" with eye and look_at both on y=0.

#### 4. `world.step()` does not dispatch Kit's global update event

`TeleopManager._on_update` is registered against `omni.kit.app.GLOBAL_EVENT_UPDATE` and
is the **only** thing that ever calls `_notify_head_observers` or
`_notify_controller_inputs_observers`. `world.step()` does not dispatch that event at any
render cadence. The session loop read

    should_render = render and physics_step % ARGS.render_every == 0
    world.step(render=should_render)
    if not should_render:
        simulation_app.update()

and at the default `--render-every 1` `should_render` is True on every tick, so
`simulation_app.update()` was **never reached for the whole session**. Both XR wait loops
had the same shape. Measured by A/B on `--vr-emulate`, same schedule, one line the
difference:

| pump | controller callbacks | arm |
|---|---|---|
| `world.step()` + `simulation_app.update()` | **650** | tracks, every check passes |
| `world.step()` alone | **0 in every phase** | dead |

`_pump_teleop_observers()` does both, and the session loop now pumps under `ARGS.vr`.
Scoped to VR deliberately: the gamepad and keyboard paths read input through carb, not
through this event, and their recorded numbers must not move.

#### What is left, and what it is not

The live run **still reports `callbacks=0` with all four fixes in**. What that rules
out matters as much as what it leaves:

- it is **not** the control law, the OpenXR->base conversion, the 180 degree mount
  rotation, the IK, PhysX, or the `TeleopManager -> observer -> Parol6VRSnapshot`
  plumbing. `--vr-emulate` drives all of that through the **real** `TeleopManager` and
  passes at 650 callbacks;
- it is **not** the display -- swapchain created, every frame submitted, zero
  `did not call every XR Function`;
- it is **not** the missing pump, which was real and is fixed.

What remains is `TeleopManager._on_update` returning early at

    if not self._deviceio_session.update():
        if self._update_fail_count == 0 and self._on_status_changed:
            self._on_status_changed("Connected (no data)")
        self._update_fail_count += 1
        return

before any observer is notified. **This path is completely silent here**, because
`parol6_teleop.py` passes no `on_status_changed` -- a permanently failing tracking
session is indistinguishable from a quiet one. Note that `TeleopManager` opens a
**second** OpenXR instance beside Kit's own, in headless mode, against the same runtime:

    Kit's:    applicationName 'Isaac-Sim XR VR',  engine 'Omniverse Kit XR'
    Teleop's: applicationName 'IsaacSimTeleop',   engine 'OXR_Tracking'
              "Created OpenXR session (headless mode)"
              "DeviceIOSession: Creating session with 2 trackers"

Whether a second, non-rendering session can receive input from CloudXR at all -- OpenXR
delivers input only to the **focused** session, which the rendering one owns -- is the
open question. Unverified either way; do not assume it before measuring.

#### Two lessons that outlive this bug

**CloudXR's runtime can lose its Vulkan device, and then nothing you do in this repo
matters.** Its own log said

    ERROR [vk_cmd_submit_locked] vkQueueSubmit: VK_ERROR_DEVICE_LOST
    ERROR [comp_swapchain_create_init] do_post_create_vulkan_setup failed: XRT_ERROR_VULKAN
    ERROR [ipc_handle_swapchain_create] Error xrt_comp_create_swapchain failed!

`VK_ERROR_DEVICE_LOST` is terminal per process: every later call on that device fails,
so `xrCreateSwapchain` returns nothing, Kit gets `swapchain == NULL`, `xrEndFrame` is
never called and the headset is black at 100% reproducibility -- while Isaac Sim reports
`Running XR` and `Connected` and looks entirely healthy. A GPU OOM in Isaac Sim can take
the runtime's device down with it, which is how fault 2 turned into hours of chasing a
blank screen. **Check `grep -c DEVICE_LOST` in the newest
`~/.cloudxr/logs/cxr_server.*.log` before suspecting this repo**, and restart CloudXR;
it cannot recover in place.

**`--vr-scripted-test` could never have found fault 4.** It calls `snapshot.update()`
directly, so it proves the conversion, the solver and PhysX and says *nothing* about how
a pose reaches the snapshot -- which is exactly where every one of these faults lived.
`--vr-emulate` exists for that gap: it drives the real `TeleopManager` through the
extension's own `set_debug_tracking(True)`, so the clutch, trigger and thumbstick travel
the same observer path a Quest uses, with no headset and no CloudXR. Two seams are real
and handled rather than papered over -- `_DebugControllerSnapshot` carries only
`inputs` and never a `grip_pose`, so the pose comes from the schedule; and the extension
exposes setters for trigger, thumbstick and clicks but **none for squeeze**, which is
this project's motion clutch, so the harness sets that field directly.

### cuRobo: the first planner here, and the rail is in its chain

`scripts/parol6_curobo.py` drives the arm to a cube dragged in the viewport, over
NVlabs cuRobo on a new `x-curobo` Docker profile. It is the first motion
**planner** on this branch -- every other path runs `PinocchioArmIK`, a per-tick
damped-least-squares step that has no notion of obstacles and cannot route around
the counter, the sink or the arm's own rail hardware.

Deliberately a separate entrypoint, not a flag on `parol6_teleop.py`: that file is
4400 lines and 66 flags already, it imports nothing from here, and none of its
recorded `--scripted-test` numbers should be able to move because cuRobo exists.

**cuMotion was the road not taken, and it is worth knowing it exists.** Isaac Sim
6.0.1 ships `isaacsim.robot_motion.cumotion` 1.3.1 (`cumotion` 1.1.0a2) --
cuRobo's productized NVIDIA successor -- **prebuilt, enabled by default in
`isaacsim.exp.base.kit`, with a `CollisionSphereGenerator` and a draggable-target
follow example that already takes a custom `--urdf`/`--xrdf`**. It needs no
Docker work at all. It was weighed and not taken: it is closed-source, a
different API from the one the sibling `isaac-cobot` project's code is written
against, and an XRDF rather than a cuRobo YAML. Recorded because "we would have
had to build a CUDA toolchain" is not true, and the next person should know the
choice was made rather than forced.

#### The pin is NVIDIA's own, and the obsolete line in the blueprint was a no-op

The cuRobo scaffolding this project shipped for the CR5 -- `Dockerfile.curobo`,
`.env.curobo`, `configs/curobo/cr5.yml`, `examples/curobo_reference/` -- is still
on the `main` branch and was recovered from there rather than rewritten. Two of
its notes carried straight across and saved a debugging cycle each: `joint_limits`
is not a valid cuRobo key at all (limits come from the URDF, and an invalid key is
a `TypeError` on load), and `urdf_path`/`asset_root_path`/`collision_spheres` are
**always** joined against cuRobo's own bundled directories unless the caller
resolves them to absolute first -- so a config that looks correct makes cuRobo
report a missing file that is sitting right there.

Three things about it did **not** carry across, all forced by Isaac Sim 6.0.1:

- **`rm -rf ${ISAACSIM_ROOT_PATH}/exts/omni.isaac.ml_archive/pip_prebundle/torch*`
  is a silent no-op here.** That extension is the Isaac Sim **4.x** torch
  prebundle and does not exist in 6.0.1; torch lives in
  `kit/python/lib/python3.12/site-packages/` and nothing shadows it. Deleting a
  path that is not there succeeds, which is the seventh instance in this project
  of something authored never reaching the thing it was authored for. Replaced by
  an **assertion**: the build now fails if any `pip_prebundle/torch` reappears.
  Isaac Lab's own `Dockerfile.curobo` still carries both that line and the
  pip-repair hack that exists only to undo its collateral damage; neither is
  needed here, and the repair was dropped with the deletion.
- **`x-base` has no torch at all** to conflict with, so the profile installs one.
  Measured: the `torch 2.10.0+cu128` in the running `x-isaaclab` image reports
  `INSTALLER=pip` -- it came from `isaaclab.sh --install`, not from Isaac Sim. The
  cuRobo profile pins that exact version so the two profiles agree rather than
  drift.
- **The cuRobo commit is not ours.** `/opt/IsaacLab/docker/Dockerfile.curobo`,
  inside the Isaac Lab release this repo already pins for Isaac Sim 6.0.1, installs
  `nvidia-curobo @ git+...@ebb71702f3f70e767f40fd8e050674af0288abe8`. Taking
  NVIDIA's own pin for our own Isaac Sim version is the same reasoning
  `.env.isaaclab` applies to the Isaac Lab ref. `TORCH_CUDA_ARCH_LIST` is **not**
  theirs: they ship a generic `8.0+PTX`, which would JIT from PTX on every launch
  on this sm_120 card.

`FROM x-base`, not `x-isaaclab`: `parol6_curobo.py` imports only `parol6_robot`,
`parol6_scene`, `parol6_rail`, `kitchen_scene`, `arm_ik`, `parol6_gripper`, and
none of those reference Isaac Lab -- which is imported, function-locally, by only
`parol6_gamepad.py`, `arctos_gamepad.py` and `rebot_vr_teleop.py`. So there is no
reason to inherit the pin-pink breakage. The cost is that this profile cannot run
`--gamepad`; nothing here wants a pad.

#### The rail is in the planned chain, and that is the opposite of the teleop default

Seven joints -- `rail_joint` plus `joint1..joint6` -- against a 6-DOF task. The
teleop path ships `--rail-mode driven` precisely to keep the rail *out* of the IK,
so this needs a reason.

It is the task. The arm alone reaches a half-annulus 0.10..0.31 m deep and +-80
deg wide **about its own shoulder**; a target dragged anywhere else is not
reachable at all, and that is most of the counter. With the rail the arm services
the counter's whole 3.02 m. A draggable target on a pinned carriage is a demo of
the envelope, not of the planner.

"Redundancy plus a prismatic joint: the minimum-norm step picks the rail" still
applies, and is answered rather than waved away. That finding is about an
**unweighted** minimum-norm step: `||dq||` adds metres to radians, a prismatic
column is magnitude 1 where this short arm's revolute columns are 0.1..0.35, so
the carriage is 3-10x cheaper and `--axis-check` measured a pure wrist roll
travelling it 81 mm. The column-magnitude ratio is a property of the **robot**,
not of the solver, so the same pull exists in a trajectory optimiser -- but there
the price is a field rather than an accident. `cspace_distance_weight` puts the
rail at **5.0**, the middle of that measured range, which prices a metre of
carriage like a metre of tool motion made by the arm instead of like a radian.

**That 5.0 is a starting point, not a measurement**, and the file says so. What
decides it is `--plan-check`, which reports carriage excursion on every goal, and
whose far goals (+-1.20 m of a +-1.3713 m travel) assert that the carriage
actually went there -- **signed**, not absolute, because a carriage that ran the
right distance the wrong way is exactly the failure CLAUDE.md already records the
rail axis sign producing silently. `--rail-weight` and `--pin-rail` are the A/Bs.

#### The collision spheres are fitted and verified, not proportioned

The CR5 spheres file this project shipped says of itself that it was "roughly
proportioned using the joint offsets ... **NOT** fit to the actual collision mesh
geometry ... a rough placeholder". Spheres are not decoration: they **are** what
the collision check tests, so a placeholder set is an arm that plans through the
counter while every prim looks right on screen.

`--fit-spheres` fits them to the derived URDF's own STL meshes with cuRobo's
`SphereFitType.VOXEL_VOLUME_SAMPLE_SURFACE`, and then **verifies the fit**: it
measures how far the furthest mesh vertex lies outside the nearest sphere and
fails if that exceeds `collision_sphere_buffer`. The file is gitignored and
regenerated, like the URDF it is fitted to, because a stale sphere set is worse
than no sphere set. `--draw-spheres` authors them as visual-only prims parented
under each link so the fit can be **looked at** on the composed stage, which is
what this project does with everything else it authors.

One fact makes all of that simple, and it is checked at fit time rather than
assumed: **every `<collision>` origin in the derived URDF is identity**, so mesh
coordinates are link coordinates and a fitted sphere needs no further transform.
The fitter raises if that ever stops being true.

#### `ee_link` is the TCP, and the two frames are labelled everywhere

`configs/curobo/parol6.yml` names `tool_tcp`, not `L6`. The teleop solver
deliberately uses the bare flange and applies the 0.105 m tool offset separately,
but what an operator means by dropping a cube somewhere is "put the fingertips
there" -- which is what `--tool-point` already defaults to. Naming the TCP makes
the cube's position literally the goal and removes a conversion that would
otherwise have to be right in two places.

This file already records 105 mm lost to the flange and the TCP being confused in
a debug line, so every pose printed here is labelled `flange=` / `tcp=`, and a
second visual-only marker rides the measured TCP beside the dragged goal.

`retract_config` is **measured**, not invented: it is the arm's own shipped home
pose, solved by the same `best_conditioned_grasp` call `parol6_teleop.main()`
makes (radius 0.18, 0.15 m above the counter, `--home-yaw -90`), at `min_sv`
**0.1191**, and cross-checked by forward kinematics to **0.0150 mm**.
`--print-retract` regenerates it and needs neither Isaac Sim nor cuRobo.

#### What has not been measured

**Nothing downstream of the image build has run.** `nvcc` is absent from the
running container, so cuRobo cannot be installed or imported here: the config's
shape, the URDF cross-checks, the frame conversions, the goal geometry and the
home solve are all verified, and every plan, every sphere fit and every number
`--plan-check` would report strictly are not. Expect the first post-build run to
find API details this got wrong.

The GPU budget is the named risk. The defaults sit well under both references'
(`--trajopt-seeds` 4 against 12, `collision_cache` 30/20 against Isaac Lab's
150/150) because this is an 8 GB card and this file already records a GPU OOM in
this same cell that was a **crash, not an exception** -- Kit died inside the
renderer, where no Python guard could catch it, and "the only defence is not
asking for the allocation."

### What is still assumed, and what is not done

- **The joint limits**, though far less so than the Arctos's -- upstream publishes
  two disagreeing sets and this branch takes the URDF's.
- **The drivetrain efficiencies** behind the effort table (belt 0.95, planetary 0.80,
  except the EG17 planetary's published 0.94) and the **joint -> motor assignment**,
  which nobody publishes. The holding torques and reduction ratios they scale are
  both published, and with `usable_torque_fraction` now at 1.0 there is no
  holding-to-usable assumption left in the table at all -- at the cost of it being a
  stall ceiling rather than a continuous rating.
- **The payload claim is UNVERIFIED.** `--payload` is written and **does not work**:
  the payload cube is spawned at the world origin and fixed-jointed to a flange
  1.1 m away, which yanks the arm, and 0.5 kg and 1.0 kg return identical numbers.
  The vendor's "1 kg near base, 0.5 kg across the workspace" is therefore quoted, not
  measured, and the derived effort table's most interesting prediction is untested.
- **The tangential stick is a constant *linear* speed**, so it sweeps angle faster
  the nearer the tool is to the base (`rate * dt / radius`). Deliberate -- the stick
  then feels the same at any radius -- but untested against an operator's preference,
  and constant angular speed is a one-line change if it feels twitchy near the
  keep-out radius.
- **The rail's own effort and velocity limits** (200 N, 0.5 m/s) and the carriage's
  0.5 kg. There is no rail in the vendor's product and no datasheet behind any of
  them; they are a plausible small linear actuator, named as such in
  `Parol6UrdfConfig`. The *travel* is not assumed -- it is the counter's measured
  length.
- Same as the Arctos: **a 3D-printed arm with stepper drives**. Nothing in the URDF
  models backlash, belt compliance or print-layer flex.

### Is it a kitchen arm? No, and the numbers say why

Asked directly, against plates and mugs. The usable top-down volume is radius
0.10-0.31 m, azimuth +-80 deg, height 0.03-0.41 m -- and the low end of that height
exists only in the 0.16-0.24 m radius band (at 0.28 m the floor is 0.06, at 0.35 m
it is 0.16). Concretely:

- a dinner plate is 260-280 mm across; the entire **radial** working band is 210 mm;
- a kitchen counter is 600-650 mm deep and this covers ~300 mm in front of itself,
  so no sink, no splashback, no wall shelf;
- +-80 deg means one arc in front, with no pivot to a drying rack beside it;
- the SSG-48's 48 mm stroke cannot grip an 80-95 mm mug body -- handle or plate rim
  only;
- 0.5 kg across the workspace against a 400-700 g plate or a 550-700 g full mug;
- wiping needs force control, and this is position control with no force sensing.

It is a **desktop** arm, which is what its own documentation calls it. A counter
needs the gantry-plus-rail approach the kitchen build used, or an arm in the
0.8-1.0 m class.

### Wiping a spill into the sink

The arm grabs a sponge and pushes spilled water and loose crumbs into the sink.
Teleoperated (`parol6_teleop.py --spill`); the sponge is proved first with **no arm in
the scene at all** by `kitchen_spill_check.py`.

**"Clean" needs no cleaning model, and that is the whole reason this shape was
chosen.** `kitchen_scene` already publishes the sink opening as a measured *hole* in
the work surface -- `SINK_BASIN_Z` = 0.7029 against `COUNTER_TOP_Z` = 0.92710, recorded
there because a body placed over it drops 0.164 m. So success is
`z < COUNTER_TOP_Z and over the opening`: physics read off the scene, the same test for
a water particle and for a crumb, with no soiling scalar, no swept-distance rule and
nothing that can be tuned into agreeing with a desired answer.

Measured, `kitchen_spill_check.py --headless --no-render`, 4 strokes of a **kinematic**
sponge:

| | in the sink |
|---|---|
| liquid (144 particles, 16 g) | **55%** |
| crumbs (12) | **75%** |
| `--dry-run` control, stroke displaced to miss the spill | **0%** |

That last row is the point of the control: without it, a puddle that slid off on its
own would read as a successful wipe.

#### Isaac Sim 6.0.1 has PBD fluid, and enabling it is what hides it

The full stack is present -- `PhysxSchema.PhysxParticleSystem`,
`omni.physx.scripts.particleUtils` (`AddPBDMaterialWater`, isosurface, anisotropy,
Poisson sampling) and three demos in `omni.physx.demos`. There is **no Isaac-level
wrapper**: nothing under `isaacsim*` mentions `PhysxParticleSystem`, so this authors
the schema directly.

**Three settings can each freeze the puddle, silently, and two of them are switched on
by fixing the first.** Measured in this order, each one looking exactly like the last:

1. PBD is **GPU-only**, and `World()` sets the physics device to CPU, overwriting the
   `enableGPUDynamics` the stage authored. PhysX *does* log "Particles feature is only
   supported on GPU" -- among thousands of startup lines, while the scene composes
   perfectly. Fix: `World(device="cuda")`.
2. That device then calls `enable_fabric(True)`, and with Fabric on the
   `UsdGeom.Points` `points` attribute keeps its authored value while the simulation
   runs somewhere else. (Upstream's `ParticleSamplerDemo` constructs with
   `fabric_compatible=False` -- the same fact stated as a constructor argument.)
3. And it sets **`/physics/suppressReadback = True`** -- literally "do not write
   results back to USD". Turning Fabric off is **not enough on its own**; measured,
   that left the particles just as still.

So enabling the only device the feature runs on is precisely what stops it being
measurable. `verify_particles_are_live()` exists for this: it compares the read-back
against the seeded grid and raises if nothing moved. Without it the symptom is 242
particles that "settled correctly" -- of course they had, they were sitting exactly
where they were authored.

#### The unit trap is real, and upstream's own helper proves it

Every particle demo is authored in **centimetres and Y-up**; this stage is metres and
Z-up. That is not a caveat, it is arithmetic: `AddPBDMaterialWater` reads the stage's
`metersPerUnit` and scales surface tension by `mpu**3` and viscosity by its inverse, so
water's viscosity is **1.7 in centimetres and 0.0000017 in metres** -- six orders of
magnitude, on a number nothing would flag. `SpillConfig` rejects a particle contact
offset on **both** sides (`MIN_/MAX_PARTICLE_CONTACT_OFFSET_M`): too small is the
discarded-collider trap this file already records against the cable, too large is a
centimetre value pasted into a metre stage.

#### The sponge's height is set by two measurements meeting

Everything about it comes from `parol6_gripper`, the way `GraspCubeConfig` and
`cable.ConnectorConfig` are sized by the tool rather than by the object:

* **width 0.036 m** -- `MEASURED_TIP_GAP_M` is 0.0474 and 0.040 is already recorded as
  "did not go in";
* **height 0.075 m**, and this one needed both constraints. `MEASURED_JAW_PAD_SPAN_M`
  is 0.0509: a sponge shorter than that sits entirely inside the jaws with its
  underside flush with the fingertips, so **the fingers, not the sponge, take the press
  load**. And `TOPDOWN_FLOOR_M` is **0.020 and bounds the TCP**, so the protrusion
  `height - 0.0509` must clear it or the floor clamps the descent and the sponge stops
  in mid-air. 0.075 gives **24.1 mm** of protrusion, 4.1 mm clear of the floor.

That protrusion is one number doing two jobs: it is the TCP height for *grasping* (the
pads take the top 50.9 mm with the sponge standing on the counter) and for *wiping*
(underside on the counter). Note `TOPDOWN_FLOOR_M` was a **flange** floor of 0.080 when
this file was first written and is a **TCP** floor of 0.020 now; the pair is not
comparable and `parol6_teleop_math` records why.

#### Size the mess to the tool, and aim the tool at the hole

Two placement facts, both of which cost most of a spill before they were understood:

* **the sponge's whole 90 mm band has to fit inside the basin's x-span**, which ends at
  +0.2289. Material migrates along the pushing face and leaves at its *ends*; with the
  band at +0.145..+0.235 one end overhung the hole by **6 mm** and the leftovers ran out
  to x = +0.278, on the solid strip beyond the basin. Liquid went 31% -> 48% on moving
  the stroke 15 mm.
* **a spill wider than the sponge cannot be cleared**, and a puddle does not stay the
  size it was seeded -- it collapses out of its layers and spreads. At 0.10 x 0.10 the
  first stroke took 25.6% and the second and third took **nothing**, which is the
  giveaway that what was left had escaped sideways rather than been left behind.

Measured, at otherwise identical settings:

| spill | liquid in the sink |
|---|---|
| 0.06 m footprint (shipped) | 55% |
| 0.04 m footprint | **73%** |
| 0.06 m, cohesion 0.10 instead of water's 0.01 | 42% |
| 0.06 m, sweep 0.05 m/s instead of 0.10 | 31% |

So narrowing the spill helps a lot; making the water stickier and pushing it slower
both make it **worse**. The residual is honest and is the model's own limit: **a rigid
flat-faced sponge squeezes roughly half a water film out sideways**, because that is
what a rigid block does. A real sponge absorbs, and nothing here absorbs -- see
`cable.py` for why this project does not reach for PhysX deformables.

#### "In the sink" is not "resting in the basin", and both readings were wrong once

The scoring bucket was got wrong in each direction, which is worth recording because
the two fixes pull against each other:

* the opening's footprint is the **rim**, and the basin is wider below it, so a crumb
  resting on the basin floor can settle *outside* `SINK_OPENING_X/Y`. Scoring on the
  bare footprint marked 4 or 5 of 12 crumbs a run as lost while they sat in the sink,
  and made the whole dirt figure look far noisier than it was. Hence `basin_margin_m`;
* scoring instead on **height** between the counter top and the basin floor fails the
  other way: measured, **45 of 144 water particles pour into the basin and keep going**,
  through its collider to the room floor. A 4.8 mm fluid particle leaks through
  geometry that holds a 10 mm crumb. `below_basin()` reports that and nothing scores
  it -- the liquid did leave the counter, through the sink, which is the task.

`is_over_the_sink()` is still exactly right for the job it was written for, deciding
where material may be **seeded**, and the configs still use it there.

#### The isosurface is real, and it is mutually exclusive with measuring

The puddle renders as a scatter of blue pebbles by default, because that is exactly
what it is: a ``UsdGeom.Points`` prim showing the solver's own spheres. PhysX can
extract a smooth surface from the particle field instead --
``PhysxParticleIsosurfaceAPI`` plus ``PhysxParticleSmoothingAPI`` and
``PhysxParticleAnisotropyAPI``, all on the particle *system* -- and it looks like
water.

**But turning it on reads back zero particles.** Measured: 0 of 144. PhysX stops
writing positions to USD altogether once the render path is the generated
``<system>/Isosurface`` mesh, and since ``sink_score`` counts particles, the liquid
score goes blind. Upstream's own isosurface tests are the tell -- they check that
mesh's *extents* and never read the points once it is on.

Nothing about the solver changes and the wipe works exactly as well; it simply cannot
be scored. So it is **opt-in** (``--isosurface`` on both entrypoints, default off), and
both entrypoints **stand the liquid assertions down and say so** rather than reporting
a confident 0% that would read as a wipe doing nothing.

Two smaller things came with it. The isosurface takes its appearance from the **render
material bound to the particle system** -- upstream says so in a comment -- so that one
prim now carries a ``UsdPreviewSurface`` *and* the PBD material API and is bound twice,
for physics and for looks; the points prim's ``displayColor`` is only ever seen with
the isosurface off. And the three post-processing APIs are deliberately left at their
**defaults**, which is the reverse of this file's usual rule: every length they take
auto-derives from the particle contact offset already authored, and setting them by
hand would mean re-deriving four more metre values from centimetre examples. The
unstated-defaults rule is about physics that must reach PhysX; this is rendering, and
here the defaults are the safe path rather than the lazy one. The anisotropy scale/min/
max *are* set, because upstream overrides exactly those when the isosurface is on --
and they are ratios, not lengths, so they carry across from a centimetre stage.

#### Small things that were not what they looked like

* **Crumbs "drifting" 12 mm before anything wiped** is not the discarded-collider trap
  the first `verify_dirt_settled` reported. They are seeded *under the puddle*, and a
  16 g spill collapsing onto them nudges them a centimetre. That is the spill behaving
  like a spill; asserting it away would mean asserting the liquid does nothing. The Z
  half of that check stays tight, the lateral half is deliberately loose.
* **Crumbs must be seeded non-overlapping.** A plain uniform scatter interpenetrates,
  PhysX shoves them apart on the first step, and they slide before anything touches
  them -- an illegal authored state reading as a physics fault. `DirtConfig` rejection-
  samples at a diagonal separation.
* **`--spill` is refused under `--scripted-test` and `--axis-check`**, for a stronger
  reason than `--cube`'s: GPU PBD is not reproducible run to run. Both of those runs
  were re-measured with this change in and come back **identical to the baseline** on
  every phase line.

Note this does not reopen "is it a kitchen arm?" above. The answer is still no: the
spill is 60 mm across and sits inside the 0.30 m band the arm covers in front of
itself, which is exactly the constraint that section describes.

### Grasping the sponge autonomously: hover, align, then Z alone

`scripts/parol6_autonomy.py` drives the arm through the same `absolute_pose_source`
seam VR uses, so the IK, the leash, the orientation floor and the jaws are all the
code a human already drives. `--co-drive` lets a plan be handed to a *running*
session through a command file, which is how the poses below were obtained and then
replayed.

**The procedure is the operator's and it is not optional.** Hover at a fixed height
well above the object with the jaws open, settle X, Y **and the wrist** there, and
only then close the Z. Holding Z at "wherever the previous segment ended" is not the
same thing: the alignment then happens at whatever height the arm was already at,
which on a lift-and-return is centimetres from the object's top face. A diagonal
approach drifted the tool 9.5 mm sideways through a nominally vertical 60 mm descent.

Measured, and the first autonomous grasp this cell has achieved -- no stalled
waypoint, sponge lifted **+58 mm** against a commanded 60 mm:

| pose | world (TCP frame) |
|---|---|
| hover | `(+0.280, -0.150, 1.083)` -- 155.9 mm above the counter, 80.9 mm clear of the sponge top |
| grasp | `(+0.281, -0.149, 0.969)` -- 41.9 mm above the counter, **33.1 mm of insertion** |

Three things had to be right at once, and each was wrong in a different way first.

#### `MEASURED_JAW_PAD_SPAN_M` is a mesh extent, not a grip depth

`SpongeConfig.protrusion` was `height - MEASURED_JAW_PAD_SPAN_M`, so the insertion it
demanded was **always 50.90 mm whatever the height**. Sliced from the meshes: the jaw
slot is a **constant 47.363 mm** at every depth (it does *not* narrow above the
fingertips, whatever the older comments said), open for 44.90 mm, and the gripper
body's central drive boss cuts that to **38.18 mm** for anything crossing the tool
centreline -- which a 90 mm sponge does.

Worse, `MIN_SPONGE_HEIGHT_M` was derived from the same 50.90 and rejected anything
under 74.90 mm, while the tallest sponge that could be inserted at all was 62.18 mm.
**The accepted band and the graspable band were disjoint: every sponge the validation
permitted was one the gripper could not take.** Five autonomous attempts failed on a
pose that did not exist.

`MEASURED_USABLE_GRIP_DEPTH_M` (0.0382) and `SAFE_GRIP_DEPTH_M` (0.032) are now
separate constants and `protrusion` derives from the latter. The shipped 75 x 30 mm
sponge is unchanged; its TCP height moves 24.1 -> **43.0 mm**. Same class as the
COM-vs-origin Jacobian substitution: two real measurements of two different things,
swapped.

#### The debug line reported the FLANGE, and it is 105 mm from the tool point

`Parol6GamepadController` computed `measured_point = tcp_from_tool(...)` and then
logged `measured_pose.translation` -- the flange. Every `measured=` in a session's
output was 105 mm (`UPSTREAM_TCP_OFFSET_M`) above the point the waypoints command.
A sponge held 16 mm below the fingertips was read as held at 121 mm, which made a
correctly seated grasp look like a friction pinch and sent a "corrected" wipe height
105 mm into the air, so the arm swept with the sponge dangling. Both frames are now
logged and **labelled** -- `flange=` and `tcp=`.

#### A gate below the platform's noise floor reads exactly like an obstruction

The arm holds a commanded pose to about **3 mm** laterally and **0.15-3 deg** at the
wrist -- drive sag, a bias rather than zero-mean noise, consistent with the
0.0015..0.0021 rad `parol6_sim_check` reports holding home. Alignment gates were set
at 0.002 m and 0.02 rad, under both. The gate never closed, Z stayed pinned at the
segment's start height, and the descent timed out ~50 mm short **having never been
allowed to begin** -- indistinguishable, from the outside, from hitting something.
`align_tolerance_m` is 0.005 and `align_tolerance_rad` 0.06.

A second bug hid the first: a gate oscillating at its tolerance reset
`ticks_on_current` on every transition, so the timeout could never fire and the run
burned its whole budget printing no stall line at all. The release is latched now.

#### What the executor still does not do

`Waypoint.kind` is only load-bearing where a `speed_m_s` is set, which interpolates
the path instead of commanding the endpoint. The rail cannot be driven from a handed-in
plan: with no plan running the controller's idle branch re-bases
`rail_target_position` onto the measured position every tick, which wipes an
externally set goal. The operator moves the carriage.

## Known unfinished

`--vr --cloudxr` on the PAROL6 gives a correct stereo picture and **an arm that cannot
be driven**: `TeleopManager` reports `callbacks=0` for both the head and the controller
observer. Four faults were found and three fixed on the way to that; the whole chain,
what it rules out, and the two lessons that outlive it are in "VR over CloudXR: the
picture is live and the arm is not" above. `--vr-emulate` is the headset-free check that
bounds it -- it drives the real `TeleopManager` and passes at 650 callbacks, so
everything downstream of the tracking session is known good.


`--cable-test` is a scripted side-approach pinch and lift on the cable's end
connector. **It does not pass**, and it is deliberately not part of canonical
validation — the same status the kitchen build's `--grasp-test` had.

What works: the arm solves the lateral grasp pose, drives to it within 0.012 rad,
and holds it. The scene around it is sound. What does not: the jaws close on the
boot and do not retain it, so the lift carries nothing. Two candidates remain,
neither yet measured — the closing force at this stiffness against a 30 g body,
and the exact finger-pad geometry, since the pads sit well inboard of the finger
link origins that `GRIPPER_FINGER_OFFSET_M` is measured between.

It is kept because it already found two real bugs, both now fixed and both
recorded above: the jaws not being at the tool frame, and the gripper's 40 mm
bench clearance.
