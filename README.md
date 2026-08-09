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
The current command frame is the authored world frame, so it is not camera- or
gripper-relative:

- left stick up/down: world `+X/-X`
- left stick right/left: world `+Y/-Y`
- triggers: world `+Z/-Z`
- right stick: pitch/yaw
- shoulders: roll
- A/B: close/open both fingers
- Start: reset the Cartesian target

Because the current frame is world-fixed, screen-relative movement can feel
swapped or reversed when viewed from the camera. Camera-relative and tool-frame
control are recorded as the next teleoperation improvement. Use
`--headless --no-render` only for a startup/IK check; a gamepad requires the
normal Kit app window.

The older CR5/cuRobo files remain in the repository as inactive legacy assets;
they are not imported by this entrypoint.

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
| `scripts/gamepad_ik.py` | Pure deadzone, quaternion, and damped-IK math |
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
