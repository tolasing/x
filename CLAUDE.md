# CLAUDE.md

The only doc in this repo. Branch `xlerobot`; there is one robot here and nothing else.

## What this is

**XLeRobot** (`Vector-Wangel/XLeRobot`, Apache-2.0) in NVIDIA Isaac Sim. It is a
dual-arm mobile home robot: two 5-DOF SO-100 arms with jaw grippers and a pan/tilt
head on an IKEA cart. The robot is upstream's **own Isaac Sim USD**, checked as
delivered, repaired in an override layer, and driven from a Quest through
**XLeVR**, upstream's own VR input, either in passthrough or seeing the sim in
the headset over **CloudXR**. Its surroundings are Imagine.io's SimReady homes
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
3. **Articulation self-collisions are off.** As delivered they are on, and
   `base_link`'s collider is its convex-hulled visual meshes. `--xr-check`'s big
   hand sweeps drove an arm into the cart, the solver blew up, and `base_link`
   landed 1.4e8 m away. In a headset, the view follows the base, so it went white.
   - Capping the arm drives at 3 N·m still flung it 5.6e6 m.
   - With self-collisions off, it drifted 0.0 mm.
   - The cost: the arms can pass through the cart.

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

## VR: two headset paths, one control law

| | `--vr` (XLeVR) | `--xr` (CloudXR) |
|---|---|---|
| the headset shows | passthrough; watch the Isaac Sim viewport | the sim, from behind the robot or from its head |
| input | Quest browser → XLeVR's websocket | Isaac Sim's teleop (OpenXR) → recentre → XLeVR's own processing |
| GPU | the viewport only | a stereo render and an encode; see the table below |
| connect | open a URL | only through the adb/DevTools workaround below |

Both end in XLeVR's `process_controller_data` and upstream's ManiSkill law, so the
behaviour below holds for both. parol6's path (Isaac Sim's `RobotIKController`)
is still not used. It drives `dof_names[:N]`, while here the base DOFs come first
and two arms share one articulation, and it solves a 6-DoF target for a 5-DOF arm.
`--xr` takes only CloudXR's transport, the raw controllers and the XR anchor.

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

### `--xr`: CloudXR, the sim in the headset

`scripts/launch_xlerobot_xr.sh [--restart-cloudxr] --headless --home-scene --rooms Kitchen`
starts Isaac Teleop's CloudXR runtime (isaacteleop 1.0.193, bundled with 6.0.1)
and waits for its socket, not its env file. It then sources that env and runs
`xlerobot_teleop.py --xr` in Isaac Sim's `isaacsim.exp.base.xr.vr.kit`.
**Headless works**, and saves the window.
- **CloudXR's EULA** must be accepted once: `--accept-eula` writes
  `~/.cloudxr/run/eula_accepted`. The script never passes it on its own.
- `launch_cloudxr.sh` preloads a valid `libPoco.so`, because the wheel's copy is
  malformed. It also installs pinned `websockets==15.0.1` into `~/.cloudxr/pydeps`
  and puts that first on CloudXR's path alone. `isaacteleop[cloudxr]` needs ≥ 14,
  and Kit's pip_prebundle carries 12.0.
- Until a headset joins, Kit logs `Failed to create OpenXR session` and retries.
  That is normal.

**The view**, `--xr-view`:
- `behind` (the default) is a chase view, as in a game: 1.5 m behind the head
  camera and 0.5 m above it, at 1.69 m. It follows every drive and turn.
- `head` is the head camera itself, 1.19 m up. Step back an inch and you are
  inside the robot's head, and the view goes white.

**Recentring** makes where you stand and face the robot's view and forward.
- **Squeeze both grips together** to recentre (`RecentreGesture`).
- **A does not work:** in a live session only the triggers and grips ever
  arrived, never A, B or a stick click, though the operator pressed A.
- `kill -USR1 <pid>` recentres from the host. The startup line prints the pid.
- The first head pose centres you on its own, usually while the headset is still
  on the table. Every bad mapping seen live came from that: left moved the arm
  right, the arm stuck at its limit, wrist pitch turned the gripper. **Squeeze once
  it is on.**
- `--xr` prints the hands in the recentred frame every 2 s (x right, y up,
  z back). Measured live, eyes at 1.83 m:
  - hands straight out in front: left (−0.15, 1.65, −0.47), right (0.09, 1.67, −0.49);
  - arms wide: x −0.76 and +0.83.

**The render turns a quarter more than Isaac Sim's own model of it**
(`KIT_XR_YAW_OFFSET_RAD`).
- `XrAnchorManager._build_matrix` models the view as `anchor @ OXR_TO_ISS`, with
  forward along +x.
- `_sync` hands XR Core the bare anchor, and the render puts forward along +y.
- Live, with the anchor yawed for `OXR_TO_ISS`, the robot stood to the
  operator's right, facing right. With the offset, it is straight ahead and the
  arms follow the hands.
- `--xr-check` models the render with that same offset, so it cannot catch the
  offset being wrong. Only the headset can.
- The operator still wants the yaw fine-tuned.

`--xr-check` needs no headset and no CloudXR, and passes **13/13**:
- the recentre gesture fires once per squeeze of both grips, never for one;
- the XR path's goals equal the browser's to 5.8e-8 m and 2.1e-6°;
- both views sit 0.00 mm off their point, facing 0.000° off robot-forward,
  before and after driving;
- hand up/back/right, the trigger, and the left stick forward and right all move
  PhysX;
- 16 hand sweeps of 0.4 m leave the base still, at 0.0 mm.

**The client** is `https://nvidia.github.io/IsaacCapture/client/release-1.0.x/`.
The old IsaacTeleop URLs are stale.
- Set: Immersive Mode VR; Device Profile Quest 3S (2048×1792 per eye, 90 Hz,
  AV1, 150 Mbps); Reference Space **local-floor**; XR Offset X/Y/Z **0**.
- The page keeps its settings in localStorage. Earlier sessions had left `local`,
  offsets Y −155 / Z +10, 120 Hz and a stale server IP, so check them.
- Accept the certificate once at `https://<lan-ip>:48322/`.

**CONNECT fails on Quest Browser 154** with "Failed to initialize WebGL renderer".
- CloudXR.js ends `initWebGL` with a `gl.getError()` check. It catches a stale
  `INVALID_VALUE` from an unrelated `drawElementsInstanced` earlier in the page.
- None of these helped: hiding the controller models, a 64×64 reprojection grid,
  the colour workaround off, texSubImage off.
- **The workaround:** before pressing CONNECT, set
  `WebGL2RenderingContext.prototype.getError` to return 0, over DevTools.
- So a CONNECT pressed by hand in the headset fails. The workaround is not in
  the repo yet.

**Killing the sim mid-stream breaks CloudXR.**
- Its Vulkan device is lost (`VK_ERROR_DEVICE_LOST`), and every later swapchain
  fails: `xrAcquireSwapchainImage(swapchain == NULL)`, with the GPU at ~5%.
- Restart CloudXR with the sim (`--restart-cloudxr`), and reload the client page
  first.
- A Kit that joined a client still in an older Kit's session got no swapchain
  either.

**The headset over adb** (developer mode, USB):
- `adb forward tcp:9222 localabstract:chrome_devtools_remote` exposes the Quest
  Browser's DevTools. Through it you can navigate, set the fields, accept the
  certificate (type `thisisunsafe` on the interstitial), and press buttons with
  `Runtime.evaluate` (`userGesture`). CDP mouse events never reach the page.
- The page draws **0 frames** unless the browser is in front and the headset tracks.
  `adb shell am start -a android.intent.action.VIEW -d <url> com.oculus.browser`
  brings it to the front.
- `am broadcast -a com.oculus.vrpowermanager.prox_close` makes it act as if worn;
  `automation_disable` undoes that.
- "Press the power button to enable cameras and microphones" is a sensor lock.
  The adb power key does not clear it: a person must press the button.
- The stream rides Wi-Fi (here, the same 5 GHz LAN). adb cannot carry WebRTC.

**The GPU is the limit, not the network.** Measured headless at the kitchen spot,
with `--rooms Kitchen`, the Quest 3S profile and the `performance` preset, on the
RTX 5050 8 GB. "Render" is CloudXR's `LayerCommitToGpuEnd`:

| `--xr-resolution` | render | loop | GPU | GPU memory |
|---|---|---|---|---|
| 1.0 | 91 ms | 9.5 Hz | 97% | 6.4 GB |
| **0.5** (default) | 32 ms | 23 Hz | 67% | 5.3 GB |
| 0.35 | 21 ms | 31 Hz | 68% | 5.1 GB |

- Encoding adds 12–14 ms on top.
- At 1.0, the render preset changed almost nothing; pixel count is what costs.
- Below 0.5 the GPU sits at ~68%, so something else bounds the loop. That is
  unmeasured.
- At 0.35, Isaac Sim holds 2.9 GB and CloudXR 2.1 GB.
- Each loop is one physics step of 1/60 s (World's default), so at 31 Hz the sim
  runs at about half real time. That is derived, not timed.
- **Judged in the headset:** ×0.35 was "terrible", too blurry to see. ×0.5 was
  "much better, not laggy at all", and it ran 19–25 Hz live. ×0.5 is the default.
- The client reported 98–111 ms pose-to-render at ×0.35.
- **A USB cable would not sharpen it.** The stream is already 2048×1792 per eye at
  150 Mbps; the GPU renders fewer pixels than that. The CloudXR web client only
  streams over the network, and adb cannot carry WebRTC.
- After the headset sat idle, the client stopped with "No video stream received".
  Restart CloudXR and the sim, and reconnect.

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
(`huggingface_hub` 0.36.2; a rebuilt container lacks it, so run
`/isaac-sim/python.sh -m pip install huggingface_hub==0.36.2`). Both are pinned to a dataset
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
/isaac-sim/python.sh scripts/xlerobot_teleop.py --xr-check --headless --no-render --home-scene   # no headset or CloudXR needed
scripts/launch_xlerobot_xr.sh --restart-cloudxr --headless --home-scene --rooms Kitchen   # the sim in the Quest; squeeze both grips; --accept-eula once
/isaac-sim/python.sh scripts/xlerobot_teleop.py --keyboard --home-scene --rooms Kitchen   # keyboard, in the window, at the sink, ~3x faster
/isaac-sim/python.sh scripts/xlerobot_teleop.py --keyboard-check --headless --no-render --home-scene
/isaac-sim/python.sh -m xlerobot.environment home|kitchen [SCENE] # fetch only (needs access + login)
# somewhere to stand: add  --home-scene [DIGEST] | --kitchen-scene [NAME] | --scene-usd PATH,  plus  --robot-pose X Y YAW
/isaac-sim/python.sh -m ruff check . && /isaac-sim/python.sh -m ruff format --check .
```

**Canonical, and they assert:** `xlerobot_sim_check.py` (derived),
`xlerobot_teleop.py --vr-check` and `--xr-check`. A run takes 1–2 min.

## Docker

Everything here runs in **`x-base`** (Isaac Sim 6.0.1, tagged `x-base-601`). The
`x-isaaclab` and `x-curobo` profiles and `docker/verify_curobo.py` were inherited
from parol6 and are unused here. Their comments still name PAROL6. Devcontainers
need the X11 block, or a GUI launch hangs in `omni.kit.renderer.core`.

The devcontainer binds `/dev/bus/usb` and allows char major 189, so `adb` reaches
a Quest on a cable, even one plugged in after start. A rebuilt container lacked:
- `huggingface_hub`;
- `adb` (`apt-get install adb`);
- `ruff`;
- everything under `~/.cloudxr`: the EULA marker and `pydeps`. `launch_cloudxr.sh`
  reinstalls `pydeps`.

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
| `xlerobot/xr.py` | Isaac Sim's teleop as raw Quest input; the recentre and its grip gesture; the XR anchor on the chosen view |
| `scripts/launch_cloudxr.sh`, `scripts/launch_xlerobot_xr.sh` | the CloudXR runtime (libPoco, websockets, EULA); the one-command `--xr` launch |
| `xlerobot/environment.py` | Imagine.io SimReady homes and kitchens from Hugging Face; any local USD |
| `scripts/xlerobot_*.py` | the asset runner, the sim check, the teleop |

## Known unfinished

- **Driven from a headset once, over `--xr`.** The view was right, the arms
  followed the hands, and ×0.5 was usable. Still to do:
  - fine-tune the yaw;
  - drive the base with the left stick in the headset;
  - drive `--vr` (XLeVR) from a headset at all.
- **Next: the 12 GB laptop.** Measure ×0.5, ×0.75 and ×1.0 there. Memory is not
  the limit here, so its chip decides.
- **The CONNECT workaround is not scripted.** A repo script should drive the Quest
  over adb + DevTools: set the client, accept the certificate, patch `getError`,
  press CONNECT.
- **The Quest may still be in "always worn" mode** (`prox_close`); the cable was
  out when the session ended. Run
  `adb shell am broadcast -a com.oculus.vrpowermanager.automation_disable`.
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
