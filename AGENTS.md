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

`/isaac-sim/python.sh scripts/rebot_vr_teleop.py --gamepad` is the preferred
no-headset path. Left stick = base X/Y, LT/RT = base -Z/+Z, right stick L/R = yaw, right stick
U/D = pitch, D-pad L/R = roll, LB/RB = rail, A/B = gripper, START = rebase. The
translation half matches `rebot_gamepad_teleop.py`'s layout on purpose.

The gamepad defaults to **full roll+pitch+yaw** (`_full_orientation_enabled()`),
unlike the headset. Yaw-only exists to stop an unintended VR wrist tilt coupling
into motion; a stick axis is never unintended, and mapping yaw alone leaves the
tool unable to angle itself at the work. `--gamepad-yaw-only` restores it.

`GamepadInput` now lives in `scripts/gamepad_input.py` and is shared by both
entrypoints -- do not re-copy it. It carries real detail worth preserving: an
`_enum()` fallback across carb API versions (Kit 108 renamed Start to `MENU2`)
and a `_poll()` because some GLFW backends enumerate a pad but never deliver
buffered callbacks. `debug_input`/`log_prefix` are constructor arguments; the
class must not read any script's module-level `ARGS`.

**Velocity input needs anti-windup, and the headset does not.** The desktop
drivers integrate a virtual hand into an absolute target, so when the arm cannot
follow, the target keeps advancing and the operator gets no feedback -- measured
0.558 m of runaway lead, ik_err 1.3, min_sv 7e-6, and it stayed there after the
sticks were released. `leash_target_to_reach()` caps the lead at
`--desktop-lead-limit` (0.12 m) and hands back a correction the driver subtracts
from its hand so it cannot wind up again. Applied only to `--gamepad`/
`--keyboard`: a tracked hand is an absolute pose the operator can see and move
back, so VR passes `target_lead_limit=None` and is unchanged.

**No clutch by design.** `snapshot.squeeze` is pinned to 1.0, so the existing
hysteresis engages on frame one and stays engaged; "release to hold" comes from
the sticks centring, which leaves the virtual hand and therefore the target
unchanged. Do not add a clutch button back without a reason.

Verified pad on this machine: a generic `Cosmic Byte Ares` (USB vendor `0079`)
which Kit enumerates as `Microsoft X-Box 360 pad`, GUID
`030000005e0400008e02000010010000`. If a future pad is *not* in SDL's
game-controller mapping database, GLFW exposes it only as a joystick and
`get_gamepad(0)` returns `None`; `GamepadInput` raises with a hint pointing at
`/dev/input` and the devcontainer evdev mapping.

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

Three details that are load-bearing:

- The driver does its own edge detection for `SPACE`/`TAB`;
  `VRControllerSnapshot.update()` is the OpenXR observer and never runs here.
- Engaging the clutch zeroes the virtual hand, so its position *is* the delta
  since engagement, which is what makes the workspace clamp correct.
- `last_valid_time` is refreshed every frame or `tracking_is_fresh()` drops the
  clutch after `--stale-timeout`.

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

## Canonical validation

```bash
cd /workspace/x
/isaac-sim/python.sh -m py_compile scripts/gamepad_ik.py scripts/vr_teleop_math.py scripts/rebot_gamepad_teleop.py scripts/rebot_vr_teleop.py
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
pytest -q tests/test_gamepad_ik.py
ruff check scripts tests
```
