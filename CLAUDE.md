# CLAUDE.md

The only doc in this repo. Branch `xplus`; there is one robot here and nothing else.

## What this is

The **SO-101 Plus** in NVIDIA Isaac Sim, built from the user's design spec
(*SO-101 Plus — modified LeRobot follower arm*, kept outside the repo). It is a
two-arm mobile manipulator:
- two SO-101 arms whose J2/J3 servos are upgraded, with J2/J3 gravity springs;
- a torso lift and a 5 kg tray;
- two Waveshare DDSM115 hub wheels and two casters (spec §10).

It stands alone on Isaac Sim's default blue grid. There is no kitchen, no home and
no other robot.

**There is no physical hardware.** Treat all sim behaviour as illustrative.

Pinned: Isaac Sim **6.0.1**, Python **3.12**, PhysX, CPU dynamics.
- The SO-101 URDF is pinned at `a758567` and by sha256 (`robots/xplus/SOURCE.md`).
- The grid is vendored byte-identical to Isaac 6.0's (`assets/Grid/SOURCE.md`).

**17 DOFs**, always resolved by name:

| group | joints |
|---|---|
| base | `left_wheel`, `right_wheel` (continuous, velocity drives); `front_caster`, `rear_caster` (sprung slides) |
| torso | `torso_lift` (prismatic, 0–0.40 m) |
| each arm | `{right,left}_` + LeRobot's `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper` |

The spec calls them J1..J5 and Gripper. The right arm sits at −y, with the robot
facing +x. The arms are the same arm translated, not mirrored, as on a LeRobot
bimanual. The base is a floating articulation rooted at `chassis`.

## The servo configurations (`xplus/servos.py`)

- Seven configs: §7.1's `stock` (all STS3215-C001, no springs) and §7.2's six.
- **The default is `j3rsbl85_j4sts3250`:** the screenshot's fourth row, with J2
  and J3 RSBL85-24 and J4 STS3250.
- Each config carries its spring fraction: 0.9 for §7.2 and 0 for `stock`.
  `--spring` overrides it.
- `SPEC_RESULTS` holds the spec's own numbers, for comparison only.
- The servo loop is §7's: `kp = stall / 3°`.
  - Damping gives ζ = 0.7 against the joint's own inertia at full extension with
    an empty hand. With a payload, ζ is lower.
  - `maxForce` is the stall torque by default. The checks clamp to the rated
    torque for "continuous" and to stall for "brief".
- The RSBL rated torques (15 and 28 kg·cm) are the spec's estimates.
- Dynamixel rated is stall ÷ 3, also the spec's estimate.

## Two geometries (`xplus/arm.py`), one robot (`xplus/robot.py`)

The Plus brackets have no CAD yet, so the arm is built from boxes. Each servo is a
box at its datasheet size, and each printed link is a bar.

**`so101` (default).**
- The kinematics and joint limits are the pinned URDF's exactly.
- Each link's inertial is the URDF's plus (new servo − 55 g) at the STS3215's
  centre.
  - `ASSUMED_URDF_SERVO_MASS_KG`: each URDF link lumps one stock servo.
  - The STL bounding box was measured centred 0.4 mm from its origin, so a visual
    origin is the servo centre.
- The URDF's zero is the calibration pose: upper arm up, forearm forward.
  `arm.extended` solves the straight, level pose: shoulder +76.0°, elbow −73.8°,
  wrist −5.0°.
- Full reach is **0.410 m**. The levers from J2/J3/J4 to the TCP are 41.1, 29.5
  and 15.9 cm; the spec has 40, 25 and 10.

**`spec`.**
- The spec's §7 model: J2 → 0.15 → 0.15 → 0.10 m, printed parts 60/50/25/60 g, and
  the sweep ranges as limits.
- Beyond the wrist the spec places nothing, so the `ASSUMED_SPEC_*` spots are
  chosen to reproduce its three hand checks. As measured in PhysX:
  - J2 holds 11.41 kg·cm of `current` arm (spec: 11.4);
  - `stock` holds 10.74 (spec: 10.7);
  - at 500 g, J3 needs 13.0 and J4 5.8 kg·cm (spec: 13.0 and 5.8).

**The robot.**
- §10.3 gives masses, not dimensions, so every dimension is `ASSUMED_*` in
  `robot.py`:
  - chassis 3 kg, battery 0.8, compute 0.3, camera 0.3, column + NEMA 2.0;
  - lift carriage 1.0;
  - tray 5.0;
  - wheels 2 × 0.765.
- PhysX mass with config 4: 15.875 kg (`so101`) or 15.935 kg (`spec`). With
  0.5 kg in each hand that is 16.87 kg, against §10.3's ~16.7.
- **The axle sits under the loaded CoM at ready** (tray full, 0.5 kg in each
  hand), as §10.4 asks: x = +28 mm (`so101`) or +22 mm (`spec`) from the chassis
  centre. `build_robot` works it out.
- **The casters are frictionless balls on sprung slides:** 3000 N/m, 15 N
  preload, −8/+25 mm travel. §10.4 offers "spring-loaded or height-matched"; this
  is both. Each simpler version failed a measurement:
  - **rigid and height-matched:** the four supports are statically
    indeterminate, and PhysX put 15 N on each drive wheel and ~126 N on the
    casters;
  - **a stiff compliant contact** (2×10⁴ N/m, no travel): at the foot of the 8°
    ramp the front caster lifted the drive wheels off the floor. They spun free
    at zero torque and the robot stalled 0.51 m up;
  - **with drive damping:** a PhysX drive's damping eats its spring's static
    force, by about c × 0.03 m/s. At 500 N·s/m a caster pushed 9.4 N where its
    spring said 21.7; at 0 the two agree exactly. So the slides are undamped,
    and the base check ramps every drive command at §10.2's 0.5 m/s².
- **Chassis clearance is 40 mm.** At 30 mm, the rear edge's 7.5° departure angle
  dragged at the foot of the 8° ramp.
- **The arm plates sit 6 cm forward of the crossbar.** Flush with it, the left
  forearm hit the torso column at +103° of pan, inside the ±110° range
  (measured).
- Self-collision is on. `write_robot_usd` filters only box pairs that
  interpenetrate by construction, tested at q = 0 and at ready. Measured: there
  are none.

## The checks

**`scripts/xplus_check.py`: arms, limits, payload.** It asserts, on config 4:

| | `so101` | `spec` | spec says |
|---|---|---|---|
| continuous (rated, springs 90%) | **0.655 kg, J2** | 0.665 kg, J2 | 0.67, J2 |
| brief (stall) | **2.04 kg, J2** | 2.09 kg, J2 | 2.09 |
| 500 g: J2 / J3 / J4 % of rated | 76 / 53 / 56 | 76 / 46 / 36 | 76 / 46 / 36 |
| TCP sag holding 500 g | 10.4 mm | 8.2 mm | 7.9 mm |

- **Payload sweep.**
  - It runs on PhysX's own gravity terms: shoulder × elbow × wrist at the spec's
    10/10/20° steps, ~4,100 poses, plus the extended pose.
  - The reading is taken once with 1 g in the hand and once with 1.001 kg.
  - It agrees with the hand model (`Arm.holding_torques`) to 6 mN·m.
  - **The base is placed level first,** as it is before every hold. On sprung
    casters the joint-end trials leave the chassis tilted 2.3°. Not re-placed,
    the sweep disagreed by 158 mN·m and J2 saturated at 0.97×.
- **Isaac's `get_dof_gravity_compensation_forces` is wrong for a floating base.**
  It slices the first D columns, but PhysX puts the root's 6 terms first.
  `RobotSim.gravity` reads the physics view and takes the last D.
- **Dynamic hold.**
  - Torque-clamped servos are loaded gradually. They hold 0.97× the limit, and at
    1.03× the limiting joint alone saturates.
  - Loaded all at once, the transient alone saturated J2 at 0.97× (measured).
    The spec's figure is a static capacity, hence the ramp.
- **Servo torque is PhysX's joint force less the spring.** It is not kp × error.
  - A held joint's error runs 2–9% above load/kp at 240 Hz. This is the same
    damping artefact as the casters': PhysX reports a steady joint velocity of
    about −0.045 rad/s that the damping term sees.
  - At 960 Hz the error is 2% above load/kp. The sag numbers carry this.
- **Isaac's `set_dof_positions` also overwrites every position target** with the
  new positions. Measured: it zeroed the casters' preload. `RobotSim._teleport`
  puts the targets back.
- **Joint ends.**
  - PhysX's limits match the model.
  - Every joint reaches both ends from ready, with the other arm stowed straight
    out sideways, and stops there when overdriven by 0.2 rad.
  - Where every path to an end makes the boxes meet (`robot.limit_trial_start`),
    the joint must stop where they meet instead. **`so101` elbow +97° stops at
    ~91.5°**: the folded forearm meets the shoulder bracket. The `stock` config
    blocks at 93° too, so this is the boxes, not the Plus.
- **The springs are ideal.** They cancel 90% of the arm's own weight at J2/J3 in
  every pose, computed from the arm model at the measured pose each step. That is
  the spec's own assumption; real springs compensate less away from their design
  pose.

**`scripts/xplus_base_check.py`: §10.2 at §10.3's 16.9 kg.** It asserts:

| | measured | spec (§10.2) |
|---|---|---|
| wheel load at rest | 7.55 / 6.35 kg (right / left); casters 2.97 kg, their preload | 10 kg/wheel rating |
| flat, rated torque | 0.606 m/s, the rated speed | 0.61 m/s |
| 8° ramp, rated torque | 16.9 kg climbs; 33.5 kg (1.2× the 27.9 kg torque limit) rolls back | 24.5 kg limit with Crr 0.02 |
| threshold, peak torque, 16.9 kg | climbs **13.8 mm**, not 14.1 | ~6.2 mm; "10 mm fails" |

- **The wheel load is the force each axle carries plus the wheel's own weight.**
  It is measured off `get_link_incoming_joint_force`, perpendicular to the axle.
- **The left/right split is not the model's.** The model puts 6.91 kg on each
  wheel, and its CoM sits 0.1 mm off centre.
  - The measured split fits both cylinder contacts sitting ~16 mm toward −y.
  - That is a contact artefact, not the robot.
- **PhysX has no rolling resistance.** So its ramp limit is the torque's own
  (27.9 kg). §10.2's 24.5 kg includes Crr 0.02.
- **The threshold beats §10.2's estimate by more than 2×.** §10.2 puts all the
  weight on the wheels and ignores the casters.
  - Here the sprung front caster climbs first and takes load. The robot also
    meets the edge moving at 0.15 m/s, not from a standstill.
  - The measured wheel load alone predicts 7.8 mm. Read 13.8 mm as optimistic.
- **The step is a kinematic box,** moved to each height in turn.
- **The ramp and the step sit 4 m to either side,** so the default view shows
  only the robot.

**`scripts/xplus_view.py`:** only the robot, on the blue grid, physics running.
- `--pose extended --payload 0.5` holds both arms out.
- `--headless --frames N` is a smoke run.

## Running it

```bash
cd /workspace/x
/isaac-sim/python.sh scripts/xplus_check.py --headless --no-render                 # config 4, SO-101 geometry (~6 min)
/isaac-sim/python.sh scripts/xplus_check.py --headless --no-render --geometry spec # the spec's own model: 0.67 / J2 / 2.09
/isaac-sim/python.sh scripts/xplus_check.py --headless --no-render --payload-only --config current   # any config, ~2 min
/isaac-sim/python.sh scripts/xplus_base_check.py --headless --no-render
DISPLAY=:1 /isaac-sim/python.sh scripts/xplus_view.py --pose extended --payload 0.5   # look at it, in a window
/isaac-sim/python.sh scripts/xplus_view.py --headless --frames 120 --pose extended --payload 0.5 --screenshot out.png
/isaac-sim/python.sh -m ruff check . && /isaac-sim/python.sh -m ruff format --check .
```

Drop `--headless --no-render` to watch a check run in the window.

## Docker

Everything here runs in **`x-base`** (Isaac Sim 6.0.1, tagged `x-base-601`).
- The `x-isaaclab` and `x-curobo` profiles and `docker/verify_curobo.py` were
  inherited from parol6 and are unused. Their comments still name PAROL6.
- Devcontainers need the X11 block, or a GUI launch hangs in
  `omni.kit.renderer.core`.
- **The GPU (RTX 5050 Laptop, 8 GB) was invisible to Isaac at first.** It
  logged `CUDA error 100` and NVML 999. Later in the same session it appeared.
  Every number above is CPU PhysX, which `World()` uses either way. The GPU only
  renders.
- **The container's `DISPLAY` said `:0`, but the host's X server was on `:1`**
  (only `/tmp/.X11-unix/X1` existed). With the wrong display, GLFW fails, Kit
  runs windowless, and you see nothing. Check `/tmp/.X11-unix` and set
  `DISPLAY` to match.
- **One Isaac Sim at a time.** Two at once stalled: the base check sat at
  12.7 GB RSS on this 22 GB machine while an arm check made no progress.
- **The Kit GUI logs import errors** from `omni.kit.property.physics` and
  `omni.physics.physxui`. They come from this container's Isaac install, not
  the robot, and the viewer runs regardless.

## Conventions

- **Do not write tests unless they are asked for.** A headless check that asserts
  is an entrypoint mode, not a pytest module.
- **Never commit or push unless asked in the current conversation.**
- **Resolve DOFs and links by name, never by index.** PhysX orders them
  breadth-first.
- **Author everything physics-related before `World()`/`world.reset()`.** That
  includes every `RigidPrim` probe (`RobotSim` makes them in `__init__`).
- **Read every authored property back off the composed file** (`robot._verify`).
- **A change to the robot needs a measured FAIL behind it.** Each `ASSUMED_*`
  that was changed says what it fixed.
- **`simulation_app.close()` discards the exit code.** Flush, then
  `os._exit(code)` instead.
- **Pin every external dependency**: the commit and sha256 of the URDF, and the
  vendored grid's hashes.
- **Measure; do not guess.** Name assumptions `ASSUMED_*`; cite the spec's
  section for every figure taken from it.

## Layout

| path | what |
|---|---|
| `xplus/so101.py` | pinned fetch of the SO-101 URDF; joints, inertials, servo spots |
| `xplus/servos.py` | servo datasheets, the seven configs, the spec's numbers |
| `xplus/arm.py` | one arm in either geometry: links, joints, mass items, boxes; FK and hand gravity |
| `xplus/robot.py` | the whole robot as one USD articulation; box-overlap tests; limit-trial starts |
| `xplus/scene.py` | the stage: the vendored grid, a light, the robot; the base check's ramp and step |
| `xplus/sim.py` | `RobotSim`: named DOFs, springs every step, payload/clamps at runtime, PhysX gravity |
| `scripts/xplus_*.py` | the arm check, the base check, the viewer |
| `assets/Grid/` | Isaac Sim's default blue grid, vendored |

## Known unfinished

- **The Plus brackets are boxes.** Servo boxes are centred where the STS3215 sat.
  Collisions found with them, such as the elbow's last ~5°, say little about a
  real bracket.
- **Backlash is not simulated.** Spec §2.3's geometric tip play is not in the
  dynamics.
- **The springs are ideal**, not `k·a·b` springs at 70–80%. Run `--spring 0.75`
  to see the build target.
- **The config table is unfinished.** Only config 4 has been run in both
  geometries. `--payload-only --config X` runs the rest, ~2 min each.
- **The viewer survives Stop then Play in the GUI** only since its last change.
  It crashed once on a stopped timeline; the restart path is untested in the
  window.
- CI's `pytest` step collects no tests on this branch and exits 5. Ruff flags one
  long line in the inherited `docker/verify_curobo.py`.
- **The base's pitch mode is undamped.** On the ramp the robot rocks ±2.5° on
  its rear caster. Drive damping cannot be used (see the casters), so a real
  damper is unmodelled.
