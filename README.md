# x — reBot B601 kitchen gamepad path

The active branch uses Isaac Sim 6.0.1 with Newton physics and the authored
scene [`assets/kitchen_scene.usd`](assets/kitchen_scene.usd). The embedded
Seeed reBot B601 is controlled interactively from a USB/Xbox-style gamepad by
incremental Cartesian commands solved through a damped-least-squares geometric
Jacobian IK controller. Newton remains responsible for contact and deformation
physics. XR and cuRobo are separate legacy paths and are not required here.

Run inside the Isaac Sim container:

```bash
/isaac-sim/python.sh scripts/rebot_gamepad_teleop.py
```

The left stick moves X/Y, triggers move Z, the right stick controls pitch/yaw,
shoulders control roll, A/B close/open both fingers, and Start resets the pose
target. Use `--headless --no-render` only for a startup/IK check; a gamepad
requires the normal Kit app window.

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
| `scripts/rebot_gamepad_teleop.py` | Newton Cartesian gamepad teleoperation entrypoint |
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
