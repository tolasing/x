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
- Left-controller Y: rebase/reset the Cartesian target to the measured EEF.
- Invalid or stale tracking: disengage and hold; reacquisition rebases before motion.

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

When a normal development Python with the optional dependencies is present, also run:

```bash
pytest -q tests/test_gamepad_ik.py
ruff check scripts tests
```
