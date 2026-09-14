# reBot B601 workspace guidance — `cabling` branch

## Safety and repository policy

- Never commit or push unless the user explicitly asks for that action in the current conversation.
- Stage only files related to the requested change. Preserve unrelated and user-authored worktree changes.
- The VR path supports both the bare B601 PhysX stage and the bench scene (`--bare` selects the former; the bench scene is the default). Both are verified headless via `--headless --no-render`. Do not add Newton, dataset recording, or a real-robot bridge to either path unless explicitly requested.
- Anchor the upstream floating B601 root to world in the bare-stage overlay; a released clutch must hold the whole robot, not only its arm joints.
- Do not modify Isaac Sim files under `/isaac-sim`; keep compatibility workarounds and robot logic in this repository.
- Everything physics-related must be authored **before** `World()`/`world.reset()`. A physics tensor view created after PhysX initializes them is invalidated.

## The scene

A work bench, built from a fresh stage at runtime — there is no authored `.usd`
and no `--scene` flag.

| element | detail |
|---|---|
| work table | Isaac SimReady heavy-duty packing table, 2.4736 × 0.7620 m, top at **z = 0.99405** |
| robot | B601 standing upright on a linear rail along the table's back edge, mounting plane at `(-0.28, 0, 1.05105)` |
| rail | `rail_joint`, a real articulation DOF at index 0, travel ±0.85 m along world Y |
| cable | 18 capsule segments + 2 connector boots, 0.508 m, 8 mm diameter, 92 g, 19 D6 joints |
| floor | static catch plane at z = 0; the scene has no other ground plane |

The table asset is fetched into a gitignored `assets/bench/packing_table/` on
first launch (`bench_scene.ensure_table_asset()`), the same way the B601 itself
is. See `assets/bench/SOURCE.md` for provenance and a manual refetch.

## Separate teleoperation systems

These are independent workflows. Do not merge their control transports or dependencies.

### Meta Quest VR

Terminal 1:

```bash
/workspace/x/scripts/launch_cloudxr.sh
```

In the Quest CloudXR client at `https://nvidia.github.io/IsaacTeleop/client/release-1.0.x/`, select `Profile: Custom` and `Video Codec: H.264` before connecting.

Terminal 2, bench scene (default):

```bash
cd /workspace/x
/isaac-sim/python.sh scripts/rebot_vr_teleop.py --cloudxr
```

Or the minimal robot-only stage (no table, rail or cable):

```bash
cd /workspace/x
/isaac-sim/python.sh scripts/rebot_vr_teleop.py --bare --cloudxr
```

Both use PhysX only — this script has no Newton code path at all, and no
`--physics-engine` flag, unlike `rebot_gamepad_teleop.py` below.

The two stages use *different* B601 prim paths: `--bare` references the upstream
asset directly at `/World/reBot_B601_DM`, while the bench scene swaps in the
derived rail-mounted asset at `/World/B601Bench`, whose `base_link` sits under a
`rail_base` root link. `_use_bench_paths()` rebinds the path globals. **Resolve
DOFs and links by name, never by index** — the arm is at DOF 1..6 on the bench
and 0..5 on `--bare`.

Right-controller grip engages the motion clutch; the left thumbstick X drives the
rail. The tracked hand is an absolute pose, so VR deliberately passes
`target_lead_limit=None` — no anti-windup leash. See CLAUDE.md.

### Gamepad mode (`--gamepad`)

Requires the **`x-isaaclab`** Docker profile specifically; Isaac Lab is not
installed on the plain `x-base` profile that VR and `--keyboard` run on.

```bash
cd /workspace/x
/isaac-sim/python.sh scripts/rebot_vr_teleop.py --gamepad
```

Input is `isaaclab.devices.Se3Gamepad`; the arm solve is `PinocchioArmIK` over
the **full 7-DOF chain including `rail_joint`**. There is no separate rail axis
and no rebase button in this mode — `Se3Gamepad` has no equivalent controls.

`--gamepad-frame` defaults to `tool-yaw`. `--gamepad-isaaclab-ik` swaps in Isaac
Lab's `DifferentialIKController` for A/B comparison; it is measured worse here
and is not the default.

Diagnostic without a pad or a display:

```bash
/isaac-sim/python.sh scripts/rebot_vr_teleop.py --gamepad --gamepad-scripted-test --headless --no-render
```

### Keyboard mode (`--keyboard`, fallback)

```bash
cd /workspace/x
/isaac-sim/python.sh scripts/rebot_vr_teleop.py --keyboard
```

Same scene, same IK, no CloudXR and no OpenXR. Intended for setting up and
checking a scene without the headset ritual. Needs a visible window.

Both desktop modes accumulate an absolute target from a velocity input, so both
carry the anti-windup leash (`--desktop-lead-limit`, default 0.12 m). It is not
optional — see CLAUDE.md.

### Forked robot-only gamepad path

`scripts/rebot_gamepad_teleop.py` is a separate path that builds its **own
minimal robot-only stage** — no table, rail or cable — and does have a Newton
backend, which the bench path has no code for at all. Keeping it robot-only is
what makes it a clean A/B against `rebot_vr_teleop.py`.

It used to open the authored kitchen scene and pull the B601 out of it; that
scene is gone, and it never needed it.

```bash
/isaac-sim/python.sh scripts/rebot_gamepad_teleop.py --headless --no-render --physics-engine physx --keyboard-test
```

## Bench reachability sweep (Stage 0)

No Isaac Sim required — `PinocchioArmIK` needs only numpy and pinocchio.

Certify the work surface at the shipped carriage height:

```bash
cd /workspace/x
/isaac-sim/python.sh scripts/bench_reach.py --cell 0.04 --restarts 12
```

Current result: **840/840 cells (100%)**, median `min_sv` 0.1876, worst 0.1001,
zero cells under `SINGULARITY_FLOOR`, rail excursion 0.850 m.

Re-derive the mount-height cliff:

```bash
/isaac-sim/python.sh scripts/bench_reach.py --sweep-mount-height --cell 0.10 --y-limit 0.6 --restarts 8
```

**Two traps this sweep exists to catch, both of which have already bitten:**

1. The pose it solves is a **side approach with the hand held flat**, not a
   top-down pinch. A top-down grid solves 0 of 16 cells at every carriage height.
   Do not "simplify" `pinch_tool_rotation()`.
2. The rail limit the solver obeys comes from the **derived URDF**, not from
   `BenchRailConfig`. Raising `travel` without re-deriving changes nothing and
   fails silently. `bench_rail.DEFAULT_RAIL_TRAVEL` is the single source both read.

## Arctos work cell (branch `arctos` only)

The open-source Arctos arm as a cheaper alternative to the B601, bolted flat to a
work surface. **No rail and no cable** — the task here is the arm. Separate from
everything above: no B601 module imports these, and these import nothing from the
bench scene except `arm_ik`, `bench_scene`, `bench_floor` and `bench_reach`'s
`SINGULARITY_FLOOR`. Do not wire it into the bench stack without being asked.

```bash
cd /workspace/x
/isaac-sim/python.sh scripts/arctos_asset.py            # fetch the pinned upstream (~18 MB)
/isaac-sim/python.sh scripts/arctos_robot.py            # repair the URDF, print what changed
/isaac-sim/python.sh scripts/arctos_probe.py            # kinematics, no Isaac Sim
/isaac-sim/python.sh scripts/arctos_probe.py --footprint    # work-surface coverage by mount
/isaac-sim/python.sh scripts/arctos_sim_check.py --headless --no-render           # bare robot
/isaac-sim/python.sh scripts/arctos_sim_check.py --scene --headless --no-render   # full cell
/isaac-sim/python.sh -m pytest -q tests/test_arctos_robot.py tests/test_arctos_scene.py \
    tests/test_arctos_teleop_math.py tests/test_arctos_gamepad.py
```

`arctos_probe.py` takes ~2 min at its default 400k samples; `--samples 20000`
gives the same table shape in seconds. `--scene` composes the packing table, the
catch plane and the arm, then drives to five work-zone points and reads back where
the tool physically ended up.

Current results — `nq == nv` with all six arm joints bounded, max radial reach
0.5839 m, **top-down and level grasps both 1.000 at bench height** (the B601
manages 0.586 top-down), and in the composed cell **5 of 5 work-zone points
reached, worst 3.0 mm**, with all six Isaac Sim checks passing including both
PhysX read-backs.

Re-measure the gripper's bench clearance (the numbers behind
`arctos_scene.GRIPPER_BENCH_CLEARANCE_*_M`):

```bash
/isaac-sim/python.sh scripts/arctos_sim_check.py --scene --clearance-sweep --headless --no-render
```

**Seven traps this branch already hit, all fixed, all easy to reintroduce:**

1. Build from `arctos_urdf.xacro`, **never** `arctos.urdf` — the latter is two
   concatenated XML documents and no parser will take it.
2. The importer applies `PhysicsArticulationRootAPI` to the `Geometry` scope, not
   to `base_link`. Find it by API, not by path.
3. `simulation_app.close()` drops buffered stdout, so a completed run can look
   like a silent exit-0 with no output. Keep `sys.stdout.reconfigure(line_buffering=True)`.
4. **Use the top-down grasp, not the level one.** Both solve in free space; only
   top-down works in the composed cell. Coming in level at working height drives
   the arm's own links into the surface it is bolted to. This is the exact reverse
   of the B601 — do not carry `pinch_tool_rotation()`'s lesson across.
5. **Inline `materials.xacro`, drop only `.trans` and `.gazebo`.** That include
   holds the only definitions of the materials every `<visual>` names; without it
   the importer resolves them to black with `opacity = 0` and the arm renders
   see-through. `_check_materials_are_defined()` guards it.
6. **The STL import authors no shading normals**, so Hydra smooth-averages them
   and the arm renders soft and blurry. `author_face_normals()` fixes it on
   import — editing `payloads/geometries.usd` directly, since the file the
   importer returns is a stub over payloads and traversing it finds no meshes.
   Weight by angle, not area, or flat faces split into two triangles shade round.
7. **Give commanded poses time to settle.** The assumed 1.0 rad/s velocity limit
   means a 4 rad slew takes over four seconds; measuring early reads a moving arm
   as a failed solve, and it faked a torque bug and a frame bug before it was
   found. `--reach-steps` defaults to 1500. Report FK error, joint error and tool
   error separately — any one alone points at the wrong culprit.

### Arctos gamepad teleoperation

Cartesian end-effector teleop of the arm in its work cell. Same control law as the
B601's `--gamepad` — an absolute target accumulated from stick velocity, leashed,
and solved by `PinocchioArmIK` every tick — over a **square 6-DOF chain** with no
rail and no null space.

```bash
cd /workspace/x
# live: needs a display and a pad, and the x-isaaclab profile for Se3Gamepad
/isaac-sim/python.sh scripts/arctos_teleop.py --debug-input

# headless diagnostic: no pad, no display, and no Isaac Lab -- plain x-base works
/isaac-sim/python.sh scripts/arctos_teleop.py --scripted-test --headless --no-render
```

Only the live path needs `x-isaaclab`. `--scripted-test` swaps a stub in for
`Se3Gamepad` and the controller imports Isaac Lab nowhere else, so it runs on the
base profile — which is what makes it the canonical check here.

The sticks drive the **finger midpoint**, not the `Gripper_1` frame
(`--tool-point frame` restores the B601's semantics). `--gamepad-frame` defaults to
`tool-yaw`. `--tool-floor` bounds commanded tool height at the measured 0.080 m
top-down clearance and **rises toward 0.200 m as the wrist levels**, because a
level pose at bench height is a measured self-collision on this arm, not a
hypothetical; `--flat-floor` disables the interpolation.

Measured by `--scripted-test`, which steps at a fixed physics dt and is therefore
bit-for-bit reproducible: +X tracks **0.94** of commanded at the shipped 0.15 m/s,
idle droop settles to **0.00 mm** of further slide, the solver frame stays within
**0.0 mm** of world every phase, the rotation leash pins at exactly its 0.1200 cap
under sustained rotation, releasing the sticks retires the lead to **0.0000 m**,
and the jaws reach both endpoints.

`min_sv` is **reported, never gated**. It dips to 1.7e-03 under ordinary
pitch-while-translating and 4.8e-06 under a deliberate over-drive, both below
`SINGULARITY_FLOOR` — a square 6-DOF chain has no null space and gating on that
would fail a healthy arm, since the floor is `bench_reach`'s threshold for a
*static* grasp cell. What is gated is **recovery**: after the over-drive the arm
still moves **189 mm at 0.84 of commanded**. That is the property the target
re-base exists for, and its absence is what left the B601 "simply ceasing to
respond".

**Three things specific to this path:**

1. **The stick heading is built from the arm's measured `approach`/`normal` axes,
   and one of them must be negated.** Raw, the two grasp poses' candidate headings
   point in exactly opposite directions — `(0,-1,0)` against `(0,+1,0)` at yaw 0 —
   so without the sign fix in `tool_yaw_heading()` the operator's "forward" flips
   180° the instant they pitch the wrist between top-down and level. Do not port
   the B601's raw-X/Y-column rule; those indices mean nothing here.
2. **`--home-yaw` is pinned, not fanned.** At −90° the top-down heading is world
   +X, so stick-forward drives across the table's depth. A yaw fan would return
   whichever solution is best conditioned and leave the initial mapping arbitrary.
3. **`gripper_from_trigger()` must not be reused for the jaws.** Its 0.07 m open
   position is a B601 finger position, 4.7× this jaw's entire 0.015 m travel; PhysX
   clamps it silently and the symptom reads as "the gripper never opens".

The control law lives in `scripts/arctos_gamepad.py` and its math in
`scripts/arctos_teleop_math.py`, both free of Isaac imports at module scope, so
`tests/test_arctos_gamepad.py` drives `step()` end to end on a plain interpreter.
`scripts/arctos_teleop.py` builds a `SimulationApp` at import and is unimportable
by pytest — keep anything worth testing out of it.

## PAROL6 work cell (branch `parol6` only)

The Source Robotics PAROL6, evaluated after the Arctos because the Arctos looks slow
on real hardware. It now stands on a **driven floor rail in front of a kitchen
counter**, with the SSG-48 gripper fitted: 9 DOFs — `rail_joint`, `joint1..joint6`
and two jaws — and **no cable**. The **operator owns `rail_joint`** (`--rail-mode
driven`, the default): the triggers command the carriage and the arm is solved about
it. `--rail-mode solved` puts it in the IK chain instead, which is redundant and
measurably worse to drive — see below. Separate from everything above and from
the Arctos in both directions; the shared code is `arm_ik`, `bench_scene`,
`bench_floor`, `bench_reach.SINGULARITY_FLOOR`, `stl_normals`, and — for the rail's
trigger channel only — `gamepad_input.GamepadInput` and `gamepad_ik.apply_deadzone`.

```bash
cd /workspace/x
/isaac-sim/python.sh scripts/parol6_asset.py            # fetch the pinned upstream (~9 MB)
/isaac-sim/python.sh scripts/parol6_robot.py            # repair the URDF, print what changed
/isaac-sim/python.sh scripts/parol6_probe.py            # kinematics, no Isaac Sim
/isaac-sim/python.sh scripts/parol6_probe.py --footprint    # work-surface coverage by mount
/isaac-sim/python.sh scripts/parol6_sim_check.py --headless --no-render           # bare robot
/isaac-sim/python.sh scripts/parol6_sim_check.py --scene --headless --no-render   # full cell
/isaac-sim/python.sh scripts/parol6_sim_check.py --scene --clearance-sweep --headless --no-render
/isaac-sim/python.sh scripts/parol6_teleop.py --scripted-test --headless --no-render
/isaac-sim/python.sh scripts/parol6_teleop.py --axis-check --headless --no-render
/isaac-sim/python.sh -m pytest -q tests/test_parol6_robot.py tests/test_parol6_scene.py \
    tests/test_parol6_teleop_math.py tests/test_parol6_gamepad.py
```

`parol6_probe.py` takes ~2 min at its default 400k samples; `--samples 20000` gives
the same table shape in seconds.

**Know the envelope before driving it.** The working area is a **half-annulus**:
radius 0.10–0.31 m about the mount, azimuth **±80°**, because `joint1` stops at
±97.4° and the flange reaches 0.3565 m. The arm cannot turn to face anything behind
itself, and no mount covers the counter's 0.680 m depth — it covers about 0.26 m of
it, a band along the front edge. `Parol6MountConfig.in_work_zone()` applies box,
inner radius, outer radius *and* azimuth; any three of the four hand out points the
arm cannot reach.

**That annulus travels.** The rail is 3.0226 m of beam — exactly the counter's
length — giving the carriage ±1.3713 m, so the arm services the counter's whole
length in a band. The work zone is a property of the **shoulder**, which rides the
carriage, so anything testing it has to rebuild the mount at the live rail position;
`parol6_teleop._live_mount()` is that, and the `zone=` column of `--debug-input`
uses it.

The flange **cannot reach down to its own base plane** (+0.0261 m is its floor), so
the work surface has a dead band above it. This rules the arm out of the B601's
rail-*carriage* geometry, where the mount sits above the surface and the arm reaches
down past it; the kitchen rail stands the arm level with the counter instead.

### VR teleoperation (`--vr`)

Same entrypoint as the gamepad, the way the B601 does it — one script, several input
modes. Right grip is the motion clutch, right trigger the SSG-48 jaws, **left**
thumbstick X the rail (the triggers are taken on this path).

```bash
# live: ONE command. Starts CloudXR, waits for its runtime, launches the teleop,
# and stops CloudXR again on exit. Everything after it goes to parol6_teleop.py.
scripts/launch_parol6_vr.sh --spill --record datasets/clean.hdf5

# headless, no headset, asserts and exits non-zero
/isaac-sim/python.sh scripts/parol6_teleop.py --vr-scripted-test --headless --no-render
```

**Starting `TeleopManager` is not enough to get a picture in the headset.** It owns
tracking and the controller callbacks and does *not* start the XR display, so
connecting only the manager leaves Kit rendering the ordinary desktop viewport while
CloudXR streams nothing — the symptom being "the GUI opens on the laptop, not in VR,
although it is connected". `_start_stereo_xr()` selects Kit's `vr` profile and brings
the stereo display up, and it must run **before** the manager connects.
`_configure_xr_view()` then anchors the operator's eyes at `XR_EYE_POSITION` looking
at `XR_LOOK_AT`; without it the anchor sits at the world origin, which in this cell is
inside the counter.

`--restart-cloudxr` replaces a running server, `--keep-cloudxr` leaves it up when the
teleop exits, and `--accept-eula` is **passed to CloudXR**, not to the teleop — CloudXR
will not start until NVIDIA's licence is accepted, and the launcher deliberately does
not do that for you. It detects that specific failure and prints the command to re-run.

**It waits for the runtime SOCKET, not the env file.** CloudXR writes
`~/.cloudxr/run/cloudxr.env` and only later brings up the runtime it points at;
launching Isaac Sim in between gets a file that parses fine and a runtime that is not
there, and the failure surfaces deep inside the OpenXR extension naming neither. A
stale env file is worse than none — it parses and points at last session's dead
runtime — so the launcher deletes it before starting. `--cloudxr` validates the same
things on the Python side, ported from the B601's path.

**`controller_pose_to_root()` is load-bearing here, where the B601 asserts it inert.**
CLAUDE.md records that on the B601 bench `base_link`'s world quaternion is exactly
`(1,0,0,0)`, so the conversion is kept and asserted to be a no-op. This arm is **yawed
180°** to face the counter, so it is not. Traced end to end: OpenXR +X → base −Y →
solver +Y → **world −Y**; skip the conversion and it arrives at world +Y instead, and
the operator's left/right *and* forward/back are both inverted. `--vr-scripted-test`
asserts the sign of exactly that number, with a hand-up phase as the control (a yaw
cannot touch Z).

Two more things differ from the stick paths:

- **No leash.** A tracked hand is an absolute pose the operator can see and move back,
  so the lead is reported and never clamped — the same choice CLAUDE.md records for the
  B601's VR path.
- **The rail offset has to accumulate.** The absolute target is *recomputed from the
  calibration every tick*, so a slide added onto it survives one tick and is discarded.
  Measured before the fix: a 0.236 m carriage move dragged the tool 0.068 m (0.29 of
  it) at `ik_err` 1.1e-01; after, 0.254 m of 0.235 (1.08) at 1.0e-04. The stick path has
  no equivalent because it *integrates* its target, so a slide simply stays in it.

### Demonstrations and learning: BC now, RL next, VLA elsewhere

```bash
# record while you drive, from either input path
/isaac-sim/python.sh scripts/parol6_teleop.py --vr --cloudxr --spill --record datasets/clean.hdf5

# synthetic demos, no pad and no headset -- bootstraps the dataset and checks the pipeline
/isaac-sim/python.sh scripts/parol6_teleop.py --spill --spill-patches 1 --demo-replay 5 \
    --record datasets/synthetic.hdf5 --headless --no-render

# train
/isaac-sim/python.sh scripts/parol6_train_bc.py --dataset datasets/synthetic.hdf5 --validate
/isaac-sim/python.sh scripts/parol6_train_bc.py --dataset datasets/synthetic.hdf5 --epochs 50
```

**The action is the articulation's own 9-DOF target vector** — `rail_joint`, six arm
joints, two jaws — which CLAUDE.md already fixed as the action space when the rail
became a driven DOF. So a gamepad demo and a VR demo land in the same file and a
policy drives the same drives the operator did.

**`obs/` and `privileged/` are split at recording time and cannot be unsplit.** `obs/`
is proprioception plus tool pose — nothing a real PAROL6 could not read off its own
encoders. The spill scores go to `privileged/`, because a policy that learned to read
them would be conditioning on a channel no real robot has.

**Why BC first — the ordering is forced, not preferred:**

| | verdict |
|---|---|
| **VLA** | **Ruled out locally.** CLAUDE.md's measured 8 GB limit "rules out finetuning a 3B-parameter VLA locally — LoRA and 4-bit included". It also pays least on a single fixed task. |
| **RL** | **Attractive, and blocked.** The reward already exists and is not a guess: `sink_score` is physics. But it needs thousands of parallel envs and the spill is **PBD fluid, GPU-only** — those do not fit in 8 GB. `rsl_rl`/`skrl`/`sb3` are all absent too. |
| **BC** | **Runs today.** robomimic 0.4.0 and torch 2.10 are installed, and it consumes exactly what teleoperation already produces. |

Measured end to end on the synthetic set: 2 demos / 3030 steps → robomimic loads it
with no conversion step → BC trains on `cuda:0`, `action_loss` 0.304 → 0.041 over 20
epochs.

**The route to RL is already open and costs nothing to keep:** `--no-fluid` makes the
task crumbs-only, which is rigid bodies alone — parallelisable in a way the fluid is
not, with the *identical* `sink_score` reward.

### Joint efforts ship at the motors' stall torque

`ASSUMED_USABLE_TORQUE_FRACTION` is **1.0**, so the effort table is each joint's own
BOM motor holding torque through its own published reduction and efficiency:

| joint | J1 | J2 | J3 | J4 | J5 | J6 |
|---|---|---|---|---|---|---|
| N m | 2.74 | 12.22 | 10.50 | 1.71 | 1.71 | 1.22 |

Every figure traces to a datasheet, which is the point. **But holding torque is a
stall figure** — the point at which an open-loop stepper is about to lose synchronism
— so read these as an upper bound, not a continuous rating, and read
`parol6_payload.py` as ceilings. `--usable-torque-fraction 0.5` restores the
conventional half-of-holding sizing (1.37 / 6.11 / 5.25 / 0.86 / 0.86 / 0.61 N m).

Changing it re-derives the URDF and invalidates the cached USD import.

### cuRobo motion planning, and a target dragged in the GUI

**Requires the `x-curobo` Docker profile specifically** — the way `--gamepad`
requires `x-isaaclab`. cuRobo is a source build against a CUDA 12.8 toolchain the
plain `x-base` image does not carry, so nothing below runs anywhere else. Build
it with `.devcontainer/curobo/build-images.sh`, or
`docker compose --profile curobo build`.

`scripts/parol6_curobo.py` is the first motion **planner** on this branch. Every
other path here runs `PinocchioArmIK`, a per-tick damped-least-squares solve with
no notion of obstacles; cuRobo plans a collision-aware trajectory around the
counter, the sink and the rail hardware. Drag `/World/target` in the viewport,
let go, and the arm plans and executes a path to it.

```bash
cd /workspace/x
# no Isaac Sim, no cuRobo -- solve the shipped home pose and print retract_config
/isaac-sim/python.sh scripts/parol6_curobo.py --print-retract
# cuRobo but no Isaac Sim -- fit the collision spheres and verify they enclose the meshes
/isaac-sim/python.sh scripts/parol6_curobo.py --fit-spheres
# canonical check: asserts and exits non-zero
/isaac-sim/python.sh scripts/parol6_curobo.py --plan-check --headless --no-render
/isaac-sim/python.sh scripts/parol6_curobo.py --plan-check --pin-rail --headless --no-render
# GUI: look at the fitted spheres, then drive
/isaac-sim/python.sh scripts/parol6_curobo.py --draw-spheres
/isaac-sim/python.sh scripts/parol6_curobo.py
```

**`configs/curobo/parol6_spheres.yml` is generated and gitignored**, like the
derived URDF it is fitted to. Spheres that no longer match the geometry are a
collision check that passes through it without a word, so they are regenerated
rather than committed. Run `--fit-spheres` once after building the image; every
other mode refuses to start without the file and says exactly that.

**The rail is in the planned chain** — seven joints, `rail_joint` plus
`joint1..joint6`, against a 6-DOF task. That is deliberate and it is the opposite
of the teleop path's default: without it a dragged target is only reachable inside
the 0.10–0.31 m half-annulus about the shoulder, and with it the arm services the
counter's whole 3.02 m. CLAUDE.md's "Redundancy plus a prismatic joint" warning is
answered rather than ignored — the rail is **priced** (`cspace_distance_weight`
5.0, the middle of the measured 3–10× column-magnitude ratio) instead of being
free, `--plan-check` reports carriage excursion on every goal, and `--rail-weight`
/ `--pin-rail` are the A/Bs.

**Size the GPU budget before running with a viewport.** The defaults are well
under both reference implementations' (`--trajopt-seeds 4` against 12,
`--collision-cache-obb 30` / `--collision-cache-mesh 20` against Isaac Lab's
150/150) because this is an 8 GB card and CLAUDE.md records a GPU OOM in this same
cell that killed Kit from inside the renderer, uncatchable from Python. Run
`--headless --no-render` first.

This path is independent of everything else on the branch in both directions:
nothing imports it, it imports no Isaac Lab, and it does not touch
`parol6_teleop.py`. The gamepad and VR numbers cannot move because it exists.

### PAROL6 gamepad teleoperation

`scripts/parol6_teleop.py` drives the flange from a gamepad over the same control
law as the B601's `--gamepad` and the Arctos's. `--scripted-test` **asserts and
exits non-zero**, needs no pad, no display and no Isaac Lab, and is the canonical
check for this path.

Last measured (`--scripted-test`, shipped `driven` mode): home tool error 0.4 mm /
joint 0.0016 rad / solver FK 0.02 mm at `min_sv` 0.098; +X tracked **0.95** of
commanded at 0.15 m/s; idle droop 0.00 mm in the settled half of each still phase;
the slide moves the carriage **+0.3646 m** and the tool **0.3689 m along world Y**
(0.98 of commanded, 1.6 mm off-axis) with **0.0 mm** of carriage motion on any other
channel; **218.6 mm / 0.97 of commanded** still delivered after the deliberate
over-drive, all of it back along the stick; solver-frame residual 0.0 mm every phase;
the tool floor engages and holds; a sustained sideways push ends against `joint1`'s
limit and is reported as `sat=1` rather than mistaken for a singularity.

**Two of those moved when the efforts went to stall torque, and one of them was a
standing failure.** At the halved efforts the over-drive recovery was 0.54 of
commanded and the `joint1_limit` phase could not push hard enough to reach the stop
it is named for — `sat=0`, and the check failed on it. At stall torque the recovery
is 0.97 and the phase saturates as intended. `+X` (0.95) and `pitch+move` (0.02) are
unchanged, so those two were never torque-bound.

Worst `min_sv` is **1.43e-03** ordinary and **3.80e-03** over-driven. The IK chain is
square again in `driven` mode — the operator owns the rail — so a dip below
`SINGULARITY_FLOOR` is expected and is reported, never gated.

The still phases after any rail motion are 90 ticks, not 30, and the whole-phase
droop bound gets the carriage's stopping distance added when the carriage was moving
into that phase: **the carriage coasts** ~13 mm after the trigger is released, and a
0.25 m/s axis carrying a 6 kg robot needs about a second to settle. The settled-half
check stays at 1 mm and is what actually guarantees the latch holds.

**`--gamepad-frame` defaults to `polar`**, which is not what the other two arms
use. Left stick up/down moves the tool **out/in radially** from the base and
left/right **swings around it at constant radius**; Z and the rotations are
unchanged. That matches this arm's annular workspace — a Cartesian sideways push
holds X fixed and therefore drives the radius outward, and measured live it left the
work zone after 0.25 m of stick. `base` is the predictable fixed-world-axis
alternative. **`tool-yaw` has a measured 180° heading flip at 45° of wrist pitch**
and is kept for A/B only; do not make it the default again without a sweep test.

`--axis-check` is the first thing to run if the controls feel wrong: it drives each
gamepad channel on its own through the real controller and PhysX and prints where
the end effector actually went, with no pad and no display needed. Note it proves
the *instantaneous* mapping only — it reported nine clean rows while `tool-yaw` was
still capable of reversing mid-motion.

Two more defaults are sized to this arm and must not be copied from the Arctos:
`--home-yaw` is **−90°** and the home pose sits **0.18 m** from the mount, not 0.25 —
at 0.25 the scripted test's own +X phase lands past the reach envelope. `--home-yaw`
no longer affects the stick mapping under `polar` (the heading comes from position),
only the grasp orientation; a roll equal to the home point's own azimuth has no IK
solution and is nudged a few degrees with a printed note.

The **triggers slide the carriage** (RT = world +Y, LT = −Y, `--rail-speed`, default
0.25 m/s). They are read through `gamepad_input.GamepadInput` alongside
`Se3Gamepad`, whose own 7-vector is full and binds no trigger at all; `RailGamepad`
composes the two into one 8-wide `advance()`. The slide integrates the rail joint and
translates the Cartesian target by the same amount, so the arm holds its pose
relative to the carriage. It is leashed against the measured carriage, like every
other velocity input here.

**Do not put the rail back in the IK chain without driving it.** `--rail-mode solved`
is kept for A/B and it is worse: a damped-least-squares step minimises `||dq||` over
a vector mixing metres and radians, and a prismatic column is magnitude 1 against
this short arm's 0.1–0.35, so the carriage is the cheapest way to satisfy anything
along the rail. Measured on `--axis-check`: a swing delivered **96% of itself by
sliding the base**, and a **pure wrist roll travelled the carriage 81 mm**. It does
buy something real — a sideways push ending on `joint1`'s stop tracks 0.92 of
commanded instead of 0.58 — but a driver can slide the carriage themselves and cannot
un-slide a base that wanders under a wrist rotation.

`--axis-check` reports the **carriage position on every row**, not just the trigger
rows. That column is what makes the above visible in one pass; without it the check
printed nine clean rows while the base was travelling under every one of them.

The **X button toggles the SSG-48's jaws**. This document previously said the gripper
button drove nothing; that stopped being true when the tool was fitted.

**The `polar` frame is centred on the shoulder, which moves.** It takes its origin
from the *commanded* carriage, never the measured one: measured closes a loop through
the redundant solver and walked the radius 21.5 mm over a net-zero 30-swing schedule.
See CLAUDE.md.

### Wiping a spill into the sink

The arm grabs a sponge and pushes spilled water and loose crumbs into the sink. The
sink is a measured **hole** in the counter (`kitchen_scene.SINK_BASIN_Z` = 0.7029
against a countertop at 0.92710), so "clean" is `z < COUNTER_TOP_Z and over the
opening` — physics, with no cleaning model to tune.

**Prove the sponge before involving the arm.** This check builds the kitchen, the
spill and a *kinematic* sponge on a scripted stroke, with no URDF build, no
articulation and no IK. It asserts and exits non-zero.

```bash
cd /workspace/x
/isaac-sim/python.sh scripts/kitchen_spill_check.py --headless --no-render
/isaac-sim/python.sh scripts/kitchen_spill_check.py --headless --no-render --dry-run
```

Last measured, 4 strokes: **55% of the liquid and 75% of the crumbs into the sink**,
with the puddle read back live off USD, resting on the counter and not through it, and
the crumbs and sponge read back off PhysX. `--dry-run` displaces the same stroke
sideways to miss the spill and asserts **0%** reaches the sink — without that control,
a puddle that slid off on its own would read as a successful wipe.

**The mess comes in patches, and working them is what the rail is for.**
`--spill-patches` defaults to 3: one beside the sink at rail centre, the others down
the counter at carriage +0.55 and −0.90 m. Each is placed by a *carriage position*
plus a radius and azimuth, because the work zone is a half-annulus about the shoulder
and the shoulder rides the rail — so working a patch means sliding to it first. **The
basin does not travel** (it spans y −0.6647…+0.0551), so only patch 0 has a short push
in; the others have to be swept along the counter first. `--spill-patches 1` gives the
single patch every measured number here was taken against.

The onion is now a **zucchini**, scaled 0.70 to 144 × 36.3 mm. An onion is 80–95 mm
across against a 47.4 mm jaw opening — scenery the arm could never pick up.
`kitchen_scene.verify_produce()` reports the composed size against the graspable width
every run, because a payload that silently reverts to native scale is 52 mm and back to
being scenery with nothing else noticing.

Then drive it:

```bash
/isaac-sim/python.sh scripts/parol6_teleop.py --spill --debug-input
```

`--debug-input` adds a per-second `SPILL` line: the two scores, whether the sponge is
down on the counter, and how wide the leftovers have spread — which separates "not
pressing hard enough" from "the mess is wider than the tool" from "never picked the
sponge up".

**Four things to know before touching any of it:**

1. **PBD is GPU-only, and three separate settings each freeze it silently.**
   `World()` forces the physics device to CPU; fixing that turns Fabric on *and* sets
   `/physics/suppressReadback`, and either one leaves the puddle simulating perfectly
   while reading back frozen at its seed. `verify_particles_are_live()` is the guard.
2. **Every upstream particle demo is centimetres and Y-up**; this stage is metres and
   Z-up. `SpillConfig` rejects a contact offset on both sides for exactly that reason.
3. **The sponge is sized by the gripper, and its height by two constraints at once** —
   it must be taller than the jaws' 50.9 mm pad span (or the fingers take the press
   load instead of the sponge) *and* protrude past the 20 mm top-down TCP floor (or the
   floor clamps the descent). Do not shorten it.
4. **`--spill` is refused under `--scripted-test` and `--axis-check`**, because GPU PBD
   is not reproducible run to run and both of those assert on measured numbers. Both
   were re-run with this change in and are identical to the baseline.
5. **`--isosurface` makes the puddle look like water and blinds the liquid score.**
   PhysX stops writing particle positions to USD once it is rendering the extracted
   mesh — measured, 0 of 144 read back — so both entrypoints stand the liquid
   assertions down and say so. Use it for looking and recording; leave it off to
   measure. The wipe itself is unaffected either way.

## Canonical validation

```bash
cd /workspace/x
/isaac-sim/python.sh -m py_compile scripts/*.py
bash -n scripts/launch_cloudxr.sh
/isaac-sim/python.sh scripts/rebot_vr_teleop.py --bare --headless --no-render
/isaac-sim/python.sh scripts/rebot_vr_teleop.py --headless --no-render
/isaac-sim/python.sh scripts/rebot_gamepad_teleop.py --headless --no-render --physics-engine physx --keyboard-test
```

The non-bare run asserts, from measured physics state rather than the absence of
an exception:

- `PASS: cable at rest` — median segment height within 5 mm of the predicted
  resting height, nothing sunk into the bench, nothing below `FALL_Z`, everything
  still on the table, span within 0.80–1.02 of the authored length.
- `PASS: bench rail check` — the robot composed where the prismatic joint expects
  it, the base travels along the rail axis and only along it, stops at both
  travel limits, and the EEF rides the carriage.
- `PASS: upright control-frame check` — commanding the controller up raises the
  EEF, and a **held** target drifts 0.00 mm. That second number is the regression
  guard for the IK joint-limit clamp; it was ~170 mm before that fix.

Last measured: cable median z 0.99862 (0.57 mm), span 0.5004 m (0.985 of
authored); rail forward +0.7900 / reverse −0.7900 with 0.0000 off-axis drift and
0.0000 EEF ride error; control-frame drift 0.00 mm.

**The Isaac Sim checks now report their exit status correctly, and did not
before.** `simulation_app.close()` does not return — Kit tears the process down from
inside it and sets the status itself — so a check that printed
`FAIL: ... 1 check(s) failed` still exited **0**. That applied to
`arctos_sim_check.py` as listed above, and it means any earlier CI or scripted use
of these exit codes was reading a constant. Both sim checks and the two teleop
scripted tests now flush and `os._exit(code)` *before* closing the app. If you add
another Isaac Sim entrypoint, copy that tail; do not put anything after `close()`.

`--cable-test` is **not** part of canonical validation: it is unfinished and does
not pass. The arm reaches the commanded grasp pose to within 0.012 rad, but the
jaws do not retain the connector boot and the lift carries nothing. See
CLAUDE.md's "Known unfinished".

When a normal development Python with the optional dependencies is present, also run:

```bash
/isaac-sim/python.sh -m pytest -q tests/
ruff check scripts tests
```

410 tests currently pass. `ruff` is **not installed in this container**; run it
wherever it is available. Every test module is pure Python and needs no Isaac
Sim in the process, by design.

## Known environment noise

Two errors appear at startup and are **pre-existing, not caused by anything in
this repo**. Neither affects any result above:

- `ImportError: cannot import name 'NoSolutionFound' from 'pink.exceptions'` —
  the Isaac Lab / `pin-pink` conflict CLAUDE.md documents. Appears wherever Isaac
  Lab is installed.
- `FileNotFoundError: .../pip_prebundle/packaging/__init__.py`, cascading into
  `cannot import name 'GroundPlane' from 'isaacsim.core.experimental.objects'` —
  a broken file in Isaac Sim's own pip prebundle. Only shows up on the **Newton**
  experience, which `rebot_gamepad_teleop.py` loads; the bench path's base
  experience is unaffected.
