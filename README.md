# x — reBot B601 cable-routing bench

Isaac Sim **6.0.1**, PhysX, Python **3.12**.

A Seeed **reBot B601** cobot doing **cable routing and wiring for Mefron's
assembly line**, teleoperated three ways — Meta Quest over CloudXR, gamepad, and
keyboard — all driving the same controller.

The scene is a work bench, built from a fresh stage at runtime:

- an Isaac SimReady heavy-duty packing table, 2.4736 × 0.7620 m, work surface at
  **z = 0.99405 m**;
- the B601 standing **upright on a linear rail** along the table's back edge, its
  mounting plane at `(-0.28, 0, 1.05105)`, sliding ±0.85 m along the table's
  long axis;
- a **manipulable wire** — 18 rigid capsule segments joined by D6 joints, 0.508 m
  long, 8 mm diameter, with a moulded connector boot at each end;
- a static catch plane at z = 0, because nothing else in the scene is ground.

There is no physical B601 hardware. Everything targets Isaac Sim only; treat all
sim behaviour as illustrative, not validated against hardware.

## Why upright on a rail

`joint2` and `joint3` are both capped at an **upper bound of 0**, so the B601
cannot descend to its own base plane within ~0.29 m. Standing it on a slide along
the table's back edge puts that dead zone behind the robot and the whole work
area in front of it, and the rail covers the table's 2.47 m length that one fixed
base could not. Keeping the rail also keeps the arm redundant: `--gamepad` solves
the full 7-DOF chain against a 6-DOF task.

**A top-down grasp does not exist on this arm at bench height.** The tool's reach
axis manages only 0.344 toward vertical there, and only comes level with vertical
0.3 m *above* its own mount. The grasp is a **lateral approach with the hand held
flat**. This is measured, it is load-bearing, and `CLAUDE.md` explains it at
length — read that before changing the grasp pose.

Certified reachability: **840 of 840 work-surface cells solve**, median `min_sv`
0.1876.

## Quickstart

```bash
# Reopen this repo in the `.devcontainer/x` container, then run inside it:
/isaac-sim/python.sh scripts/rebot_vr_teleop.py --keyboard
```

The B601 asset and the packing table are both fetched and cached on first launch.

### VR

```bash
# terminal 1
/workspace/x/scripts/launch_cloudxr.sh
# terminal 2
/isaac-sim/python.sh scripts/rebot_vr_teleop.py --cloudxr
```

### Gamepad — needs the `x-isaaclab` profile

```bash
/isaac-sim/python.sh scripts/rebot_vr_teleop.py --gamepad
```

### Headless checks

```bash
/isaac-sim/python.sh scripts/rebot_vr_teleop.py --bare --headless --no-render
/isaac-sim/python.sh scripts/rebot_vr_teleop.py --headless --no-render
```

### Reachability sweep — no Isaac Sim needed

```bash
/isaac-sim/python.sh scripts/bench_reach.py --cell 0.04 --restarts 12
/isaac-sim/python.sh scripts/bench_reach.py --sweep-mount-height
```

## Prerequisites

- Docker with the NVIDIA Container Toolkit, and an NVIDIA GPU
- (Optional) [VS Code](https://code.visualstudio.com/) with the
  [Dev Containers extension](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers)

## Workspace layout

| Path | What it is |
|---|---|
| `scripts/rebot_vr_teleop.py` | The entrypoint: VR, `--gamepad`, `--keyboard`. Builds the scene at runtime |
| `scripts/bench_scene.py` | The work table: fetch-on-first-use, orientation, static collider |
| `scripts/bench_robot.py` | Derives the rail-mounted B601 (URDF surgery + re-import) |
| `scripts/bench_rail.py` | Rail hardware geometry and `BenchRailConfig` |
| `scripts/cable.py` | The wire: capsule chain, D6 joints, connector boots |
| `scripts/bench_reach.py` | Stage-0 reachability sweep and the mount-height cliff table |
| `scripts/bench_floor.py` | Static catch plane and the `FALL_Z` watchdog |
| `scripts/arm_ik.py` | `PinocchioArmIK` — converged full-pose IK, no `SimulationApp` needed |
| `scripts/gamepad_ik.py`, `scripts/vr_teleop_math.py` | Pure math: deadzones, quaternions, calibration, leash |
| `scripts/gamepad_input.py` | Shared carb.input gamepad adapter |
| `scripts/rebot_gamepad_teleop.py` | Separate robot-only gamepad path (has a Newton backend) |
| `scripts/waypoints.py` | Joint-space waypoint serialisation — kept for the recording pipeline |
| `assets/bench/` | Packing-table cache (gitignored) + `SOURCE.md` provenance |
| `mantra scanner/` | SolidWorks CAD for the Mefron scanner assembly and its PCB connectors |
| `docker/`, `.devcontainer/x/` | Isaac Sim base image and Isaac Lab profile |
| `tests/` | Pure-Python checks — no Isaac Sim in the process, by design |

## Development

```bash
/isaac-sim/python.sh -m pytest -q tests/     # 184 tests
ruff check scripts tests                      # not installed in-container
```

`AGENTS.md` is the operational doc — how to run each path and the safety rules.
`CLAUDE.md` is the *why*: the findings that were expensive to establish and are
easy to undo by accident. Read it before changing the grasp pose, the mount
height, the rail travel, or any PhysX offset.
