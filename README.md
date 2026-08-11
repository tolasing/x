# x — reBot B601 kitchen gamepad path

The active branch uses Isaac Sim 6.0.1 with the PhysX backend by default and the authored
scene [`assets/kitchen_scene.usd`](assets/kitchen_scene.usd). The embedded
Seeed reBot B601 is controlled interactively from a USB/Xbox-style gamepad by
incremental Cartesian commands solved through a damped-least-squares geometric
Jacobian IK controller. Newton remains available with `--physics-engine newton`
when its contact model is required. XR and cuRobo are separate legacy paths and
are not required here. The teleoperation entrypoint restores the B601's missing
position-drive stiffness/damping at startup so the arm does not collapse under
gravity, and releasing the sticks holds the current pose. A 0.18 default axis
deadzone filters controller drift.

Run inside the Isaac Sim container:

```bash
/isaac-sim/python.sh scripts/rebot_gamepad_teleop.py
```

To select Newton explicitly:

```bash
/isaac-sim/python.sh scripts/rebot_gamepad_teleop.py --physics-engine newton
```

If the controller is detected but appears idle, add `--debug-input`; it prints
the gamepad identity, sampled axis values, and the resulting IK target motion:

```bash
/isaac-sim/python.sh scripts/rebot_gamepad_teleop.py \
  --debug-input
```

Run the deterministic keyboard-equivalent motion check headlessly:

```bash
/isaac-sim/python.sh scripts/rebot_gamepad_teleop.py --headless --no-render \
  --physics-engine physx --keyboard-test
```

The controller drives the B601 end-effector pose through geometric Jacobian IK.
Gamepad commands are expressed in the fixed B601 base frame and then converted
to world coordinates for the Jacobian solve. The viewport camera has no effect
on control directions, and the mapping remains stable if the robot is placed
with a different world rotation:

- left stick up/down: base-frame `+X/-X`
- left stick right/left: base-frame `+Y/-Y`
- triggers: base-frame `+Z/-Z`
- right stick: pitch/yaw
- shoulders: roll
- A/B: close/open both fingers
- Start: reset the Cartesian target

Use
`--headless --no-render` only for a startup/IK check; a gamepad requires the
normal Kit app window.

The older CR5/cuRobo files remain in the repository as inactive legacy assets;
they are not imported by this entrypoint.

## Meta Quest/OpenXR teleoperation

Isaac Sim's installed `isaacsim.replicator.teleop` extension can provide
OpenXR controller poses to a separate B601 adapter. The current VR path is
live teleoperation only; it does not create HDF5 episodes yet.

The VR host must have a Meta Quest connected through an active OpenXR runtime
(for example Quest Link/Air Link), a working display/XR session, and GPU/XR
device access from the container. The existing devcontainer exposes the
desktop display and GPU, but headset passthrough still needs to be configured
on the host; no headset is required for the headless smoke check.

Start the XR-aware entrypoint from inside the Isaac Sim container:

```bash
/isaac-sim/python.sh scripts/rebot_vr_teleop.py
```

The script opens `assets/kitchen_scene.usd`, validates the B601 six-joint arm,
and waits for a tracked right Quest controller. Move the controller once when
prompted to calibrate it to the current end-effector pose. The mapping is:

- right controller aim pose: end-effector pose;
- right trigger: proportional gripper close/open;
- left Y: recalibrate/reset the target;
- releasing or losing tracking: hold the current arm pose.

Translation is applied through the fixed B601 base frame, not the viewport
camera. Orientation deltas are composed in the calibrated end-effector frame,
so roll and pitch remain local after other rotations. Position/rotation scales,
workspace radius, and stale-input timeout are available as command-line flags.

Run the scene/Jacobian/IK smoke check without a headset:

```bash
/isaac-sim/python.sh scripts/rebot_vr_teleop.py --headless --no-render
```

## Prerequisites

- Docker with the NVIDIA Container Toolkit, and an NVIDIA GPU
- (Optional) [VS Code](https://code.visualstudio.com/) with the
  [Dev Containers extension](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers)

## Quickstart

The active devcontainer builds one plain Isaac Sim 6.0.1 image with Newton;
cuRobo is retained only as an inactive legacy Dockerfile.

```bash
# Reopen this repo in the `.devcontainer/x` container, then run inside it
/isaac-sim/python.sh scripts/rebot_gamepad_teleop.py
```

The legacy `docker/container.py` profiles and CR5/cuRobo scripts remain
available for historical experiments but are not part of the gamepad path.

Open this repo in VS Code and use "Reopen in Container" with `.devcontainer/x`.

## Workspace layout

| Path | What it is |
|---|---|
| `assets/kitchen_scene.usd` | Authored kitchen environment with the embedded reBot B601 |
| `scripts/rebot_gamepad_teleop.py` | PhysX/Newton Cartesian gamepad teleoperation entrypoint |
| `scripts/rebot_vr_teleop.py` | Meta Quest/OpenXR B601 teleoperation entrypoint |
| `scripts/gamepad_ik.py` | Pure deadzone, quaternion, and damped-IK math |
| `scripts/vr_teleop_math.py` | Pure VR calibration, pose mapping, and safety helpers |
| `docker/` | Plain Isaac Sim image and inactive legacy cuRobo Dockerfile |
| `.devcontainer/x/` | Primary devcontainer and single plain Isaac Sim image workflow |
| `robots/cr5/`, `configs/curobo/` | Inactive legacy CR5/cuRobo assets |
| `data/waypoints/` | Recorded waypoints (joint-space JSON) |
| `tests/` | Pure-Python checks for configs/waypoints (no Isaac Sim required) |

## Development

```bash
pip install .[dev]
ruff check .
ruff format --check .
pytest
```
