# CLAUDE.md

The only doc in this repo. Branch `xlerobot`; there is one robot here and nothing else.

## What this is

**XLeRobot** (`Vector-Wangel/XLeRobot`, Apache-2.0) in NVIDIA Isaac Sim. It is a
dual-arm mobile home robot: two 5-DOF SO-100 arms with jaw grippers and a pan/tilt
head on an IKEA cart. The robot is upstream's **own Isaac Sim USD**, checked as
delivered, repaired in an override layer, and driven from a Quest through
**XLeVR**, upstream's own VR input. Its surroundings are Imagine.io's SimReady homes
or kitchens from Hugging Face, or any local USD.

**There is no physical hardware.** Treat all sim behaviour as illustrative.

Pinned: Isaac Sim **6.0.1**, Python **3.12**, PhysX. Upstream is pinned at
`b017b5e`, and its Isaac Sim zip by sha256 (`robots/xlerobot/SOURCE.md`).

**17 DOFs**, always resolved by name:

| group | joints |
|---|---|
| virtual base | `root_x_axis_joint`, `root_y_axis_joint` (prismatic), `root_z_rotation_joint` (continuous) |
| **right** arm | `Rotation`, `Pitch`, `Elbow`, `Wrist_Pitch`, `Wrist_Roll`, `Jaw` |
| **left** arm | the same six, suffixed `_2` |
| head | `head_pan_joint`, `head_tilt_joint` |

The suffix says nothing about handedness. The unsuffixed chain carries
`Right_Arm_Camera` and sits at −Y with the robot facing +X, so it is the right
arm. Upstream's ManiSkill code agrees: its "first arm" (`target_joints[2..6]`)
follows the right controller. PhysX orders the DOFs breadth-first, interleaving
the arms (`Rotation, Rotation_2, head_pan_joint, Pitch, ...`), not in URDF order.

The base has no wheels in simulation. A massless `root` link with x/y/yaw joints
*is* the locomotion, the way ManiSkill models it.

## What the check measured

`xlerobot_sim_check.py --as-delivered` checks upstream's USD untouched. It
**fails 2 of 11**:

- **mass:** PhysX reports 82.25 kg against 79.25 authored. The three virtual links
  are authored at 0 kg, and PhysX substitutes 1 kg for each.
- **base drive:** the root floats. Commanding `root_x` +0.3 m moved `base_link`
  4 mm: floor friction held the 75 kg cart, so the joint pushed the 1 kg root away
  instead.

`base stands` passes as delivered only because the floor holds the cart up.

`xlerobot/robot.py` writes `derived/xlerobot.usda`, which sublayers upstream and adds:

1. **Isaac Sim's own `apply_fix_base`.** It adds a world weld *and* moves
   `ArticulationRootAPI` (with its solver settings) from the `root` body to
   `/xlerobot`. A weld alone does nothing: with the root API still on a rigid
   body, PhysX treats the weld as an external constraint, and the root fell
   11 m with no floor under it.
2. **The virtual links get an explicit 1 g** (`ASSUMED_VIRTUAL_LINK_MASS_KG`).

`scene.build_stage` also filters the `base_link`/floor contact pair. Upstream's
lowest base box spans z 0..0.1, so once the base is welded, every base move
dragged it across the floor: 677 N on `root_x` and a lagging drive. It also moves
the weld with the robot's placement, because the weld's frame is a *world* pose.

Derived, the check passes **11/11**, at the origin and at `--robot-pose 1.0 0.5 0.7`:
- 79.2552 kg in PhysX;
- every arm and head joint within 0.0002 rad;
- the base moves exactly 0.3/0.2 m and 0.5 rad, with 0 N holding and 0.0 mm of arm ride error.

The jaws are **open at the top of their range**: the tip gap is 10.3 mm at
0.05 rad and 112.8 mm at 1.6 rad.

Reported, not changed:
- Arm drives have `maxForce = inf`, because the URDF gives effort 0 and velocity 0.
- `base_link` is 74.87 kg.
- `base_link/visuals` is a collider, so PhysX convex-hulls the cart's visual
  meshes. The cart's shelves are solid, and PhysX logs an `[Error]` per mesh on
  every load.

## VR: XLeVR, not CloudXR

parol6's VR path (Isaac Sim's `RobotIKController` over CloudXR) was weighed and
not taken, for three reasons:
- It drives `dof_names[:N]`, and here the base DOFs come first and two arms share
  one articulation.
- It solves a 6-DoF pose target for a 5-DOF arm.
- CloudXR plus stereo encode is heavy on the 8 GB laptop GPU.

XLeVR maps both arms, the head and the base, and it is the input path real
XLeRobot hardware uses. **What was given up:** the headset shows passthrough, not
the sim. Watch the Isaac Sim viewport.

`xlerobot/vr.py` runs XLeVR's own `VRWebSocketServer` (wss **8442**, which
`vr_app.js` hardcodes) and serves `web-ui/` over HTTPS (8443). It does this on
daemon threads, with a local self-signed cert.

`xlerobot/vr_control.py` ports upstream's **ManiSkill** VR demo
(`demo_ctrl_action_ee_VR.py`), because it drives this URDF in radians. The
hardware script works in calibrated motor degrees. Every constant cites its
upstream line. Three behaviours are upstream's, not bugs:

- **The neutral hand is 3 mm from full reach.** Upstream's `INITIAL_EE` is the
  zero pose, so pushing the hand forward from there moves the tip 3 mm.
- **Wrist flex moves Pitch and Elbow too.** Upstream lifts the wrist to hold the
  tip's height, which makes the gripper's tilt `Wrist_Pitch − Pitch + Elbow`. The
  tip still drops 18.3 mm for 20°.
- **Squeezing the trigger closes the jaw.** It commands 0.1 rad, a 13.7 mm gap.
  Upstream's comment calls 0.1 "Open".

`--vr-check` measured each axis alone:
- hand 5 cm up → tip +50.0 mm; 5 cm back → −30.0 mm; 5 cm right → −43.9 mm (y);
- 20° roll → `Wrist_Roll` −0.4000 rad;
- left stick forward 1 s → base +89.6 mm;
- right stick → head pan −0.15 rad.

## Keyboard

`--keyboard` drives the robot from the keyboard, in the Isaac Sim window, with
**upstream's own key bindings**. `xlerobot/keyboard_control.py` ports them from
`demo_ctrl_action_ee_keyboard.py`, through the same planar IK as VR.

| what | keys |
|---|---|
| base | W/S forward/back, A/D turn |
| right arm | 8/U up/down, 9/I reach, 7/Y pan, 0/O wrist pitch, -/P wrist roll, V jaw |
| left arm | J/M up/down, K/, reach, H/N pan, L/. wrist pitch, ;// wrist roll, B jaw |
| head | R/T pan, F/G tilt |
| reset | X |

It differs from upstream in three ways:
- Upstream's per-frame steps become rates, assuming its 20 Hz.
- Upstream re-toggles the jaw on every frame V/B is held; here one press toggles
  it once.
- The arm's target is clamped to the reachable annulus. Upstream's winds up
  past full reach and then ignores the opposite key.

`--keyboard-check` measured every key at the kitchen spot, **11/11**:
- right arm: 8 → tip +98 mm, I → −100 mm, 7 → +0.20 rad, 0 → tilt +0.40,
  - → roll +0.60;
- V → jaw gap 7 → 118 mm; J → left tip +98 mm;
- W → base +100 mm, A → yaw +0.40, R → head pan +0.40;
- X resets.

Kit's own viewport hotkeys still listen: **F frames the selection**, and W/E/R
switch gizmos when something is selected. Click empty space so nothing is
selected.

## Environments: homes and kitchens

NVIDIA's own Hugging Face library (`nvidia/simready-assets`: 2,679 assets,
CC-BY-4.0, ungated) has **no room or home scene**, only parts. Isaac Sim 6.0's
own environments have no home either. Complete homes and kitchens come from
NVIDIA's SimReady partner **Imagine.io**.

`xlerobot/environment.py` fetches both with Hugging Face's own client
(`huggingface_hub` 0.36.2, already in Isaac Sim). Both are pinned to a dataset
commit. Hugging Face hides a gated dataset's file hashes from anyone without
access, so there are no file hashes to pin.

**Homes**, `--home-scene [DIGEST]`: `imagineio/PhysicalAI-SimReady-Homes`.
- 1,000 furnished multi-room homes on four floorplans (1/2/3/4 bedrooms), 250
  furnishings each.
- Doors, cabinet doors and drawers are articulated. Imagine.io authored and
  spot-checked them on Isaac Sim 6.0.1.
- **Gated, but automatically:** accept the conditions on the page and access is
  immediate.
- **CC BY-NC 4.0: non-commercial only.** Commercial use needs Imagine.io's
  evaluation or paid licence.
- Each scene zip (~1 MB) holds only the USD. Meshes and textures stream over
  https from the ungated `imagineio/PhysicalAI-SimReady-Assets` at `main`. That is
  unpinned, and it needs network.
- The default home is `scandinavian_4br`, seed 1, chosen off the index. It is the
  only plan with an island kitchen, and its kitchen is complete: fridge, oven,
  microwave, dishwasher, hood, sink, island and 19 cabinets, plus plates and cups.
  The house has 13 rooms over 333 m².
- With no `--robot-pose`, the robot starts in that kitchen's aisle at
  (2.0, 9.20, −π/2), facing the sink run (`HOME_ROBOT_POSES`). The run's
  counters front at y 8.65 and the island starts at y 9.85.
- The check's base drive moves 0.3 m forward, which from the aisle runs into the
  counter, so run the check in open floor. The living room at (10.0, 6.5, 0)
  works.
- Measured in this home:
  - The check passes **11/11** at (10.0, 6.5, 0).
  - `--vr-check` passes **13/13** at the kitchen spot.
  - That needed the cart filtered against **every home floor**, not just
    `/World/Ground`. Before that, turning the base in the kitchen scraped the
    floor's box collider: yaw fell 0.396 vs 0.398 rad, and the 0.32 N·m head
    drive was jolted 3.6 mrad.
  - The filter targets the collider meshes, not the floor Xforms.
  - First load takes ~20 min of asset streaming; cached after that.
- `fetch_home` prints the home's rooms; look at `topdown.png`. Its x/y are the
  home's own metres, with north = +y.

**`--rooms A,B`** keeps only those room groups of a home. A group carries its
furniture, colliders, joints *and* lights; the walls (`Architecture`) and the
lighting rig stay. Measured at the kitchen spot (1280×720, RaytracedLighting,
RTX 5050 8 GB):

| rooms | rendered | physics alone | GPU memory |
|---|---|---|---|
| all 13 | 20 fps (50 ms) | 15.9 ms/step | 4.8 GB |
| `Kitchen,LivingRoom` | 26 fps (39 ms) | 14.7 ms/step | 3.0 GB |
| `Kitchen` | **58 fps (17 ms)** | **1.9 ms/step** | 2.2 GB |

The living room costs ~13 ms of physics on its own; the cause is unmeasured.

**Kitchens**, `--kitchen-scene [NAME]`: `imagineio/PhysicalAI-SimReady-Kitchens-v2`.
- 7,556 single rooms (galley, L, U, G, islands), each a 55–58 MB `.usdz`.
- **CC-BY-4.0**, but gated with **manual** approval, which can take days.

**One-time access:** accept or request access on the dataset page, then log in
inside the container:
`/isaac-sim/python.sh -c "from huggingface_hub import login; login()"`.
That caches the token for every later run. Without access, a fetch fails with
exactly this instruction.

**Local USD**, `--scene-usd PATH`. **References must be absolute:** Kit's stage is
an anonymous layer, so a relative one composed an *empty* prim without a word.
Imagine.io's card documents the same trap. The check prints the environment's
bounds, so one that vanished shows up as an inverted, infinite box.

Dropped: RoboCasa (MuJoCo-only) and its Lightwheel USD rebuild.

## Running it

```bash
cd /workspace/x
/isaac-sim/python.sh scripts/xlerobot_asset.py                    # fetch + unpack the pinned upstream (~9 MB)
/isaac-sim/python.sh scripts/xlerobot_sim_check.py --as-delivered --headless --no-render   # exits 1: 2 FAILs
/isaac-sim/python.sh scripts/xlerobot_sim_check.py --headless --no-render                  # derived: 11 PASS
/isaac-sim/python.sh scripts/xlerobot_teleop.py --vr-check --headless --no-render          # no headset needed
/isaac-sim/python.sh scripts/xlerobot_teleop.py --vr              # prints https://<lan-ip>:8443 for the Quest
/isaac-sim/python.sh scripts/xlerobot_teleop.py --keyboard --home-scene --rooms Kitchen   # keyboard, in the window, at the sink, ~3x faster
/isaac-sim/python.sh scripts/xlerobot_teleop.py --keyboard-check --headless --no-render --home-scene
/isaac-sim/python.sh -m xlerobot.environment home|kitchen [SCENE] # fetch only (needs access + login)
# somewhere to stand: add  --home-scene [DIGEST] | --kitchen-scene [NAME] | --scene-usd PATH,  plus  --robot-pose X Y YAW
/isaac-sim/python.sh -m ruff check . && /isaac-sim/python.sh -m ruff format --check .
```

**Canonical, and they assert:** `xlerobot_sim_check.py` (derived) and
`xlerobot_teleop.py --vr-check`. A run takes 1–2 min.

## Docker

Everything here runs in **`x-base`** (Isaac Sim 6.0.1, tagged `x-base-601`). The
`x-isaaclab` and `x-curobo` profiles and `docker/verify_curobo.py` were inherited
from parol6 and are unused here. Their comments still name PAROL6. Devcontainers
need the X11 block, or a GUI launch hangs in `omni.kit.renderer.core`.

## Conventions

- **Do not write tests unless they are asked for.** A headless check that asserts
  is an entrypoint mode, not a pytest module.
- **Never commit or push unless asked in the current conversation.**
- **Resolve DOFs and links by name, never by index.** PhysX's order is not the URDF's.
- **Author everything physics-related before `World()`/`world.reset()`.** That
  includes every `RigidPrim` probe.
- **Never edit upstream's files.** Repairs go in the derived override layer and
  are read back on the composed stage (`robot._verify`).
- **A repair needs a measured FAIL behind it.** Check `--as-delivered` first.
- **`simulation_app.close()` discards the exit code.** Flush, then
  `os._exit(code)` instead.
- **Pin every external dependency**: the commit, the zip hash, the SDK version and
  the environment datasets' commits.
- **Measure; do not guess.** Name assumptions `ASSUMED_*`.
- **Driving it is a test no automated check replaces.** `--vr-check` proves the
  transport and the mapping, not that the mapping feels right in a headset.

## Layout

| path | what |
|---|---|
| `xlerobot/asset.py` | sparse, pinned fetch of `simulation/Isaac_sim` + `XLeVR`; zip hash; unpack |
| `xlerobot/robot.py` | the derived override layer and its read-back (needs a running SimulationApp) |
| `xlerobot/scene.py` | joint names, stage + placement + floor filter, `LinkProbe` (jaw tips off PhysX) |
| `xlerobot/vr.py`, `xlerobot/vr_control.py` | XLeVR's servers in-process; upstream's VR control law, ported |
| `xlerobot/environment.py` | Imagine.io SimReady homes and kitchens from Hugging Face; any local USD |
| `scripts/xlerobot_*.py` | the asset runner, the sim check, the teleop |

## Known unfinished

- **No one has driven it from a headset yet.**
- **The Imagine.io kitchens (v2) are untested.** They are waiting on manual
  approval. The default home is tested.
- **Some of the home's soft items are inert.** PhysX logs "Deformable Body
  feature is only supported on GPU" 5 times, because World() runs on the CPU.
- **The home brings its own PhysicsScene** (120 Hz) beside ours. Both compose,
  and the checks pass anyway, but which settings win is unverified.
- The arms' `maxForce = inf`. A finite value would need an assumed STS3215 torque.
- **This container's Isaac Sim is missing `packaging`** in
  `omni.services.pip_archive`. About a dozen extensions fail at startup
  (`core.experimental.objects`, `robot_motion.pink`, `cumotion`, `sensors.rtx`).
  None is used here.
- CI's `pytest` step collects no tests on this branch and exits 5. Ruff flags one
  long line in the inherited `docker/verify_curobo.py`.
