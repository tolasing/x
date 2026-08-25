# reBot B601 workspace guidance

## Safety and repository policy

- Never commit or push unless the user explicitly asks for that action in the current conversation.
- Stage only files related to the requested change. Preserve unrelated and user-authored worktree changes.
- The VR path supports both the bare B601 PhysX stage and the kitchen scene (`--bare` selects the former; the kitchen scene is the default). Both are verified headless via `--headless --no-render`. Do not add Newton, dataset recording, or a real-robot bridge to either path unless explicitly requested.
- Anchor the upstream floating B601 root to world in the bare-stage overlay; a released clutch must hold the whole robot, not only its arm joints.
- Do not modify Isaac Sim files under `/isaac-sim`; keep compatibility workarounds and robot logic in this repository.

## Separate teleoperation systems

These are independent workflows. Do not merge their control transports or dependencies.

### Meta Quest VR

Terminal 1:

```bash
/workspace/x/scripts/launch_cloudxr.sh
```

In the Quest CloudXR client at `https://nvidia.github.io/IsaacTeleop/client/release-1.0.x/`, select `Profile: Custom` and `Video Codec: H.264` before connecting.

Terminal 2, kitchen scene (default, `assets/kitchen_scene.usd`, verified headless via `--headless --no-render`):

```bash
cd /workspace/x
/isaac-sim/python.sh scripts/rebot_vr_teleop.py --cloudxr
```

Or the minimal robot-only stage (no kitchen geometry, `--bare`):

```bash
cd /workspace/x
/isaac-sim/python.sh scripts/rebot_vr_teleop.py --bare --cloudxr
```

Both scenes use the same `/CounterWithSink/reBot_B601_DM` B601 articulation path and the same PhysX-only physics (this script has no Newton code path at all -- no `--physics-engine` flag exists here, unlike the kitchen gamepad path below).

The kitchen scene's Counter and Sink are vendored SimReady fixtures authored
as unanchored dynamic bodies with no ground plane anywhere in the
composition -- `rebot_vr_teleop.py`'s non-bare scene-open path now anchors
both to world with a `UsdPhysics.FixedJoint` (`_anchor_fixture_to_world()`)
and normalizes a degenerate authored collision offset on the counter
(`_fix_counter_collision_offsets()`); `--headless --no-render` runs a
`_verify_fixture_stability()` regression check for this (verified: the sink
drifts 0.057 m in 120 steps without the anchors and 0.000 m with them).

The same non-bare path then dresses the counter as an Indian kitchen:
`scripts/kitchen_props.py`'s `build_indian_props()` adds two procedurally
generated stainless-steel thalis (0.280 m across, 0.35 kg, SDF collider) and
two `Coffee_Mug_A01` references retinted red and brown, all resting on the
countertop at z=0.9271. `--no-indian-props` skips them, which is how the
canonical headless numbers are A/B'd (verified: every other `PASS:` line is
numerically identical with and without the props).

Two things about the props are load-bearing rather than cosmetic:

* `KitchenPropsConfig` **rejects** a placement that overhangs the counter or
  sits over the sink cutout. There is no ground plane in this scene, so a prop
  that leaves the countertop does not land on the floor -- it falls forever.
  A placement outside the rail's travel only warns; it is still valid scenery.
* `Coffee_Mug_A01` ships a collider PhysX discards -- it asks for `sdf` via a
  `custom` (unschematized) `physics:approximation` and never applies
  `PhysicsMeshCollisionAPI`/`PhysxSDFMeshCollisionAPI`, so PhysX falls back to
  a convex hull and logs two errors per scene open.
  `_finalize_kitchen_props()` re-declares it, and also retints the mugs; both
  jobs need `_deinstance_subtree()` first, and the retint is *verified back*
  with `ComputeBoundMaterial()` because binding onto an instance proxy is a
  silent no-op.

`--headless --no-render` runs `_verify_props_at_rest()` for all four props:
under 1 mm of drift over 120 steps, still above z=0.90, and still carrying
`PhysicsRigidBodyAPI` (which is what would catch the mug's `Physics` variant
set resolving to its `none` variant). Measured: ThaliA 0.000000, ThaliB
0.000060, MugRed 0.000005, MugBrown 0.000147.

Four separate defects made the gripper unable to hold anything; all are
fixed, and all were measured live rather than derived from the URDF:

* `gripper_from_trigger()` (`scripts/vr_teleop_math.py`) closed to `0.008`,
  ~8 mm/finger short of the joint's own closed position -- a ~16 mm residual
  gap, which is why thin objects were never actually contacted;
* the same function opened to only `0.045` (0.09 m of finger travel), too
  narrow to fit around the onion at all, so no closing force could help;
* the finger colliders had **no physics material bound whatsoever**, and the
  SimReady props bind only their *visual* material to their colliders, so
  neither surface's friction ever reached PhysX (`_configure_contact_materials()`
  binds a 1.2/1.1 pad material with `frictionCombineMode="max"`, plus each
  prop's own authored physics material);
* gripper drive stiffness of 500 N/m produced only ~10 N of clamp on a thin
  bowl rim (force is stiffness times the *stalled* position error, which
  nearly vanishes on a thin object) against a 2.08 kg bowl -- now 2000 N/m.

Measured gripper limits worth knowing before assuming a grasp should work:
the finger pads sit ~2 cm inboard of the finger link origins, so the usable
opening is ~0.10 m, not the 0.14 m the link origins separate by; and the arm
cannot descend to countertop height within ~0.29 m horizontally of its own
base, so the onion (0.25 m away) cannot be reached there by a horizontal
approach at all. **Note:**
`assets/kitchen/counter_with_sink.usda` is not actually composed into
`assets/kitchen_scene.usd` at runtime (confirmed via `stage.GetUsedLayers()`)
-- it is a vestigial staging file; edit prim paths as they resolve in
`kitchen_scene.usd` itself, not that file. **Also note:** these fixes were
scoped to `rebot_vr_teleop.py` only -- `scripts/rebot_gamepad_teleop.py`
opens the same scene and has the identical unanchored-fixture defect plus
its own separate, still-uncorrected `0.008` gripper close value.

The kitchen scene's B601 sits on an authored counter, not at the world
origin like the bare stage (measured `ROBOT_ROOT` world translation ~=
`(0.0, 0.66, 0.93)`, i.e. roughly counter height). Reusing the bare stage's
`--xr-eye-position`/`--xr-look-at` defaults there put the viewer's eyes
below the counter surface. `BARE_XR_EYE_POSITION`/`BARE_XR_LOOK_AT` and
`KITCHEN_XR_EYE_POSITION`/`KITCHEN_XR_LOOK_AT` in `scripts/rebot_vr_teleop.py`
are separate constants selected automatically from `--bare`; override either
flag explicitly if the default still isn't right for a given headset/seating
position. The kitchen scene also gets its own supplemental dome light
(`_open_scene`, distinct prim path from the bare stage's) alongside its own
authored `SphereLight`, since the XR compositor renders stage lights (not
viewport-only lighting) and the scene's own light/render settings looked
tuned for the desktop viewport.

`_start_stereo_xr()` sets the VR profile's `renderQuality` to `quality` and
`resolutionMultiplier` to `0.9` (near-native; valid `renderQuality` values
are `performance`/`balanced`/`quality`/`off`). This was raised from a much
blurrier `performance`/`0.25` (1/16th the pixel count) by explicit choice.
Higher resolution means more GPU render and CloudXR encoder/bandwidth load;
if the stream stutters, drops frames, or a "low signal" indicator appears
even on a local connection, that is very likely the network (phone hotspots
in particular default to 2.4GHz and have weaker radios than a dedicated
router) rather than this repository's code -- there is no bitrate/resolution
override exposed by `isaacteleop.cloudxr` at the Python layer to fix that
from here. If lowering render load is the right tradeoff, dial
`resolutionMultiplier` back down (e.g. `0.5`-`0.6`) rather than assume a code
bug.

Add `--debug-input` for tracking, clutch, frame-delta, target, and IK diagnostics. Add `--desktop` only for a local Kit viewport. The live default is XR-only.

This path uses the PhysX articulation Jacobian in B601 root coordinates,
independent position/axis-angle errors, a multi-iteration Levenberg-Marquardt
IK solve (damping `0.01`, up to 20 iterations/step), and direct Isaac Sim
articulation targets. It does not use the forked Pinocchio/UDP sender.
The right Quest grip pose controls EEF base-frame XYZ plus orientation. By
default only yaw is tracked and calibrated EEF roll/pitch remain fixed
(prevents wrist tilt from coupling into unwanted arm motion); pass
`--full-orientation` to track the grip's full roll+pitch+yaw instead.

Quest controls:

- Hold right grip/squeeze: engage EEF motion; engagement rebases without a jump.
- Release right grip: hold the measured arm pose.
- Right trigger: proportional gripper close/open.
- Left-controller stick X: slide along the gantry rail (kitchen scene only).
- Left-controller Y: rebase/reset the Cartesian target to the measured EEF.
- Invalid or stale tracking: disengage and hold; reacquisition rebases before motion.

### Gamepad mode (`--gamepad`)

`/isaac-sim/python.sh scripts/rebot_vr_teleop.py --gamepad` takes its input from
Isaac Lab (`isaaclab.devices.Se3Gamepad`) and its arm solve from
`PinocchioArmIK`, the upstream Seeed CLIK solver. This means **`--gamepad`
requires the `x-isaaclab` Docker profile** -- Isaac Lab isn't installed on the
plain `x-base` profile that VR/`--keyboard` still run on. (Pinocchio itself
ships with Isaac Sim, so it is not the constraint.)

`isaaclab.controllers.DifferentialIKController` is available behind
`--gamepad-isaaclab-ik` but is **not** the default, and should not be made one
without re-measuring: on the inverted gantry a pitch-while-translating command
drove its `min_sv` to 1.5e-5 and the arm never recovered. It, and this
project's own `levenberg_marquardt_ik_step`, both apply their single damped
step unconditionally, so on a hard pose they make the error worse every tick.
`PinocchioArmIK` has a backtracking line search and will not take a step that
degrades the error. See CLAUDE.md for the measured comparison.

Se3Gamepad's axis layout is fixed, not this project's own: left stick = X/Y,
right stick U/D = Z, right stick L/R = yaw, D-pad U/D = pitch, D-pad L/R =
roll, X = toggle gripper open/close (a snap, not a ramp). **LB/RB and START are
inert** -- Se3Gamepad has no such controls. The rail is not lost with them,
though: it is a driven joint of the same chain, so `--gamepad` solves the
**7-DOF** chain (`rail_joint` + `joint1..joint6`) and the IK commands the rail
as part of the arm. There is no rebase button; releasing the sticks re-bases
the target anyway.

Translation follows the tool, not the base: `--gamepad-frame` defaults to
`tool-yaw`, so pushing forward keeps meaning forward after the arm is rotated.
`base` (axes pinned to the root frame) and `tool` (full body frame, rotations
included) are the alternatives. Rotations stay about the base axes in
`tool-yaw` on purpose -- a wrist that redefines its own rotation axes as it
turns is much harder to aim.

**Don't trust Se3Gamepad's own docstring or printed banner for axis signs.**
Reading `/opt/IsaacLab/source/isaaclab/isaaclab/devices/gamepad/se3_gamepad.py`
directly: its class docstring table claims yaw is "Right Stick Left (+ve) /
Right Stick Right (-ve)", but `_INPUT_STICK_VALUE_MAPPING` +
`_resolve_command_buffer` actually produce the opposite (`RIGHT_STICK_RIGHT` ->
+yaw). Verify every axis empirically on first live test; Isaac Lab's own
documentation is wrong here.

Se3Gamepad also has no `_poll()` fallback -- it relies solely on carb's
gamepad event subscription. `GamepadInput` (`scripts/gamepad_input.py`, still
used by `rebot_gamepad_teleop.py`) has one specifically because some GLFW
backends enumerate a pad but never reliably deliver buffered callbacks, on the
same hardware verified below. If `--gamepad` seems completely unresponsive,
this mismatch is the first thing to suspect -- there is no config knob on
Se3Gamepad to fix it.

**The leash applies here, and removing it is not safe.** An earlier revision
dropped it on the theory that a per-tick relative command cannot wind up. That
was wrong twice over: relative mode also cannot track a commanded *speed*
against a position drive (measured 17% of a 0.25 m/s command), and the
accumulated absolute target it was replaced with is exactly the thing that runs
away. `--desktop-lead-limit` therefore caps the lead for `--gamepad` as well as
`--keyboard`, on **both** position and orientation -- sizing the rotation cap by
"same time-worth of lead" instead put 0.50 rad against 0.12 m, and since the
pose error stacks metres and radians in one vector, any wrist error then
dominated the solve.

Two further re-basing rules, both of which exist because their absence was
observed:

- **Sticks centred re-bases the target onto the measured pose** (matching
  `rebot_gamepad_teleop.py`). The leash caps how far the target may lead but
  never retires a lead the arm has proven it cannot close.
- **A failed solve re-bases the target onto the pose the solver could actually
  deliver.** Without this the arm locks up: the line search correctly refuses to
  worsen the error, so it returns the measured pose unchanged while the target
  keeps accumulating against the leash cap (`lead` pinned at its limit,
  `ik_err` ~1e-1). Every further stick push then adds to a target already
  unreachable, and the operator has no way to steer out.

`--debug-input` prints `lead`, `rot_lead`, `ik_err` and `min_sv` once a second.
Healthy: `ik_err` ~1e-4 while driving and `0.00e+00` at rest, `lead` ~0.01-0.03
returning to `0.0000` on release. `ik_err` parked at ~1e-1 or `lead` pinned at
the cap means it is not keeping up.

Verified pad on this machine: a generic `Cosmic Byte Ares` (USB vendor `0079`)
which Kit enumerates as `Microsoft X-Box 360 pad`, GUID
`030000005e0400008e02000010010000`. If a future pad is *not* in SDL's
game-controller mapping database, GLFW exposes it only as a joystick and
`get_gamepad(0)` returns `None`; `IsaacLabGamepadController` raises with a hint
pointing at `/dev/input` and the `.devcontainer/isaaclab` evdev mapping.

### Keyboard mode (`--keyboard`, fallback)


`/isaac-sim/python.sh scripts/rebot_vr_teleop.py --keyboard` opens a normal Kit
window and drives the robot from this machine's keyboard — no CloudXR, no
OpenXR, no headset. Intended for setting up and checking a scene; VR stays the
training path.

It is **not** a second control path. `KeyboardTeleopDriver` is only another
producer of the same `VRControllerSnapshot` the OpenXR observer fills, so the
IK, clutch, gripper, rail and inverted-mount frame handling are literally the
same code. Held keys integrate a *virtual hand* pose (`integrate_virtual_hand`
in `vr_teleop_math.py`, unit-tested) that stands in for a tracked grip pose.
Keep it that way — do not add a keyboard-specific control path.

Key choice is not cosmetic. Checked against Kit's live hotkey registry, a
WASD/QE/R/F/SPACE/TAB layout collides with eight GUI actions (move, snap, scale,
select and rotate gizmos, focus prim, play/pause, quick search), so movement keys
also drive the toolbar. The current layout — arrows, PgUp/PgDn, `,`/`.`, `[`/`]`,
`O`/`C`, backtick, `B` — is registry-clear apart from `UP`, and
`_suspend_conflicting_hotkeys()` unbinds any remaining collision for the session
using `deregister_hotkey` (never `disable_hotkey`, which persists into the user's
saved preferences). Re-run that check before changing the layout.

Four details that are load-bearing:

- The driver does its own edge detection for `SPACE`/`TAB`;
  `VRControllerSnapshot.update()` is the OpenXR observer and never runs here.
- Engaging the clutch zeroes the virtual hand, so its position *is* the delta
  since engagement, which is what makes the workspace clamp correct.
- `last_valid_time` is refreshed every frame or `tracking_is_fresh()` drops the
  clutch after `--stale-timeout`.
- **Velocity input needs anti-windup, and the headset does not.** The driver
  integrates a virtual hand into an absolute target, so when the arm cannot
  follow, the target keeps advancing and the operator gets no feedback --
  measured 0.558 m of runaway lead, ik_err 1.3, min_sv 7e-6, and it stayed
  there after the keys were released. `leash_target_to_reach()` caps the lead
  at `--desktop-lead-limit` (0.12 m) and hands back a correction the driver
  subtracts from its hand so it cannot wind up again. Applied only to
  `--keyboard`: a tracked hand is an absolute pose the operator can see and
  move back, so VR passes `target_lead_limit=None` and is unchanged.
  `--gamepad` no longer needs this either, for a different reason -- see its
  own section above.

The XR and keyboard sessions share `_run_teleop_loop()`; the timeline Stop/Play
recovery in it is subtle, so do not fork a second loop. `--keyboard` also
selects `isaacsim.exp.full.kit` (not the XR experience, and not
`.full.newton.kit`, which disables PhysX) — both headless checks keep the XR
experience and are unaffected.

### Overhead gantry (kitchen scene only)

The kitchen B601 hangs **inverted** from an aluminium gantry and slides along a
rail on world Y (the counter's long axis), instead of sitting on the counter at
`(0.0, 0.66, 0.93)`. Mount plane `z=1.47`, travel ±1.25 m -- chosen from a measured reachability
sweep (max radial reach 0.793 m, max hang 0.912 m below the mount, both far
larger than link offsets suggest), at the mount height that peaks manipulability
over the counter's half-width. See `OverhangConfig`'s docstring for the table. This is what makes
the props reachable: the arm cannot descend to countertop height within ~0.29 m
of its own base, so approaching from above is the fix, not a cosmetic change.

The rail is a genuine articulation DOF, and it has to be baked into the robot's
URDF to be one. `scripts/gantry_robot.py` inserts a `rail_base` link plus a
prismatic `rail_joint` above `base_link` (the 180° flip lives in that joint's
origin) and re-imports, giving a 9-DOF robot with `rail_joint` at index 0. The
result is cached in the gitignored `robots/rebot_b601/gantry/`.

**Do not try to add the rail to the composed stage instead** — it does not
work, and the failure is silent rather than loud:

- A joint from world to any link of this articulation is consumed as a
  fixed-base *marker*; its joint type is ignored, so no DOF appears at all.
- Adding an intermediate anchor link does yield a `rail_joint` DOF whose drive
  tracks its target exactly, but `omni.physx` still selects `base_link` as the
  root link and pins it, so the anchor slides and the robot stays put. Authoring
  order, `reorder nameChildren`, joint declaration order, and moving
  `PhysicsArticulationRootAPI` were all tried; `link_names[0]` stayed
  `base_link` every time.
- Runtime USD writes (joint drive target, joint anchor) never reach PhysX on
  this path, and per-frame `set_world_poses` on the articulation root NaNs it.
- Removing `PhysicsArticulationRootAPI` requires removing
  `NewtonArticulationRootAPI` **first** — the Newton schema declares the physics
  one as a built-in, so deleting the physics one alone silently composes back in.

Because `rail_joint` lands at DOF index 0, arm/gripper DOFs must be resolved by
**name**, never by hardcoded index. `CartesianVRController` and
`PhysXArticulationJacobian` both do this; `--bare` still reports the arm at
indices 0-5 as an 8-DOF floating articulation, and both paths are covered by the
canonical headless checks.

At clutch engagement, calibrate the grip and EEF orientations as the fixed
reference for tracking. Yaw-only mode extracts only the aligned base-Z yaw
from the grip's rotation since calibration; never restore the removed manual
rotation-vector axis permutation, and never derive yaw by decomposing the
absolute grip/EEF orientations into Euler angles and subtracting (leaks
roll/pitch into the extracted yaw whenever the calibrated EEF pitch is
non-zero -- extract it from the grip's own delta rotation since calibration
instead, which stays exact regardless of the calibrated pose). When the
clutch is released, latch the measured arm joints once and keep that target
fixed; never refresh it continuously from gravity-displaced joint readings.

Translation is always in fixed B601 base axes and is independent of the XR view and desktop camera:

- Physical forward/back: base `+X/-X`.
- Physical left/right: base `+Y/-Y`.
- Physical up/down: base `+Z/-Z`.

Keep the EEF pose, target, PhysX Jacobian, and decoupled pose error in B601
root coordinates. The official B601 asset is floating-base: its PhysX
Jacobian starts with six free-base columns, so select arm columns `6:12`, not
the base columns `0:6`. Determine this from the runtime Jacobian shape rather
than hard-coding the fixed/floating classification.

### Kitchen gamepad

```bash
cd /workspace/x
/isaac-sim/python.sh scripts/rebot_gamepad_teleop.py --physics-engine physx --debug-input
```

This opens `assets/kitchen_scene.usd` and uses direct in-simulation geometric-Jacobian IK. It does not use UDP or the forked sender.

### Forked robot-only UDP gamepad

The fork is under `reBot-Isaacsim/reBotArm_Isaacsim` and remains a separate system. Its standalone sender computes IK with Pinocchio and transmits joint targets over UDP to its Isaac Sim receiver. Do not copy this transport into the direct in-simulation scripts.

Receiver terminal:

```bash
cd /workspace/x/reBot-Isaacsim/reBotArm_Isaacsim
/isaac-sim/python.sh isaacsim_joint_receiver.py
```

Sender terminal (after running `uv sync` once in `/workspace/x/reBot-Isaacsim`):

```bash
cd /workspace/x/reBot-Isaacsim/reBotArm_Isaacsim
/workspace/x/reBot-Isaacsim/.venv/bin/python isaacsim_gamepad_ik_sender.py --probe --debug-input
```

## Counter-wiping reachability sweep (Stage 0)

```bash
cd /workspace/x
/isaac-sim/python.sh scripts/wipe_reach.py --cell 0.03 --mount-z 1.47 --y-limit 1.25
```

No Isaac Sim and no GPU -- it drives `PinocchioArmIK` against the derived gantry
URDF directly, so it needs `robots/rebot_b601/gantry/` to already exist (run the
teleop entrypoint once if it does not). Exits non-zero when a gate fails.

Gates: >=95% of wipeable cells solved, median `min_sv` >= 0.10, and no solved
cell under `SINGULARITY_FLOOR` (2e-3). Measured 2026-08-24 at `--mount-z 1.47`:
**100% of 1328 cells, median `min_sv` 0.2067, worst 0.1027** -- all gates pass.

Two things this sweep establishes that are easy to get wrong, both written up in
CLAUDE.md:

- The pad's face normal is tool-local **-Z** (side of the wrist), not the **-X**
  reach axis. A pad hanging off the end cannot be held flat at counter height at
  any mount that clears the counter.
- Yaw is a **free** parameter and must be swept. Fixing it at 0 makes the same
  counter report 0% reachable instead of 100%.

At `--mount-z 1.80` (the shipped `OverhangConfig` default) the sweep reports
**0% reachable**: the maximum mount height admitting a face-down wipe is 1.785 m.
Wiping work must pass `--rail-mount-height 1.47`.

`--restarts`, `--seed` and `--sv-target` control the multi-start search; the
defaults are what the numbers above were measured with. `--yaws` overrides the
swept yaws, and `--no-props` sweeps the bare counter.

## Counter wiping (Stage 1)

```bash
cd /workspace/x
/isaac-sim/python.sh scripts/rebot_vr_teleop.py --wipe-task --rail-mount-height 1.47 --cloudxr
```

`--wipe-task` mounts a compliant pad on the wrist and is **off by default**: it
derives a different robot (an extra `sponge_joint` DOF, cached separately under
`robots/rebot_b601/gantry_sponge/`), so the canonical checks keep loading exactly
the robot they always have.

It **requires `--rail-mount-height 1.47`** and refuses anything above ~1.785 m up
front, with the reason, rather than letting the IK fail silently every tick. The
pad's face can be held flat at most 0.7527 m below the mount; see the Stage-0
sweep above. `--wipe-task` is also rejected with `--bare` -- there is no counter.

The pad's drive target is pinned at 0 and must stay there. It is a passive spring:
`F = k*q` off the measured `sponge_joint` value is simultaneously the operator's
press readout, the coverage predicate's press gate, and the demo QA filter.
Commanding compression makes the joint track the command instead of the contact
and destroys all three.

`--catch-plane` / `--no-catch-plane` adds a static floor at z=0, **on by default
for the kitchen scene**. This scene ships with no ground plane anywhere, so
anything knocked off the counter accelerates forever. A/B'd 2026-08-24: every
canonical `PASS:` number is byte-identical with and without it -- counter/sink
drift 0.000000, `ThaliA=0.000000 ThaliB=0.000060 MugRed=0.000005 MugBrown=0.000147`,
`world_z_delta=7.102e-04`, `measured_joint_error=4.487e-03`. Nothing currently
falls, so it is inert on the shipped scene and is there for what comes next.

Verified headless at `--wipe-task --rail-mount-height 1.47`: `sponge_joint`
imports as articulation DOF 9 of 10, and all five kitchen `PASS:` checks hold.

## Canonical validation

```bash
cd /workspace/x
/isaac-sim/python.sh -m py_compile scripts/gamepad_ik.py scripts/vr_teleop_math.py scripts/kitchen_props.py scripts/rebot_gamepad_teleop.py scripts/rebot_vr_teleop.py
bash -n scripts/launch_cloudxr.sh
/isaac-sim/python.sh scripts/rebot_vr_teleop.py --bare --headless --no-render
/isaac-sim/python.sh scripts/rebot_vr_teleop.py --headless --no-render
/isaac-sim/python.sh scripts/rebot_gamepad_teleop.py --headless --no-render --physics-engine physx --keyboard-test
```

`--grasp-test` is **not** part of canonical validation: it is unfinished and
does not pass. Its scaffolding (teleporting an object between the open
fingers) is what fails, not the robot -- a weightless object gets pushed
clear by the first finger that touches it, and the props cannot be reached
by a real approach at countertop height (see the reach limit above). The
gripper fixes themselves were confirmed interactively in VR instead.

When a normal development Python with the optional dependencies is present, also run:

```bash
pytest -q tests/test_gamepad_ik.py tests/test_kitchen_props.py tests/test_wipe_reach.py \
  tests/test_wipe_tool.py tests/test_wipe_dirt.py tests/test_kitchen_floor.py tests/test_gantry_sponge.py
ruff check scripts tests
```

`tests/test_kitchen_props.py` needs no Isaac Sim and runs under
`/isaac-sim/python.sh -m pytest` too, since the thali's geometry and every
placement invariant are pure Python by design.
