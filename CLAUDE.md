# CLAUDE.md

One of three docs in this repo, with `SPEC.md` and `README.md` (the BOM priced in India, at Robokits and Robu). Branch
`kosha`; there is one robot here and nothing else.

## What this is

**Kosha**: a DIY mobile base with two AgileX PiPER-X arms, for collecting real-world navigation data under
**teleop only**: no autonomy, so no lidar (SPEC R9, §7.2). No off-the-shelf AMR: two ZLTECH 8" hub motors on sprung
trailing arms, four casters, a 4040 frame, a 24 V LiFePO4 pack, a mast with a camera head (Orbbec Gemini 335L
RGB-D ahead, three monocular global-shutter cameras left, right and rear), an MTi-3 on the chassis, and an Intel
NUC (ASUS NUC 14 Pro) that records and streams. It is a data-collection rig: nothing runs a model on board.

- **`SPEC.md` is the design:** the research, the choices and why, sensor placement, power, the arm mount, the
  bill of materials and cost, the data format, and every number the sim measured (the **MEASURED** cells).
- **The code cites SPEC by section** (`§5.2`) for every number it takes from it. A sim-only guess is `ASSUMED_*`.
- **There is no hardware yet.** The sim is a design check: it moved the shoulder plate and the lidar while the
  robot had one, and found the odometry's effective track. It does not predict the real robot.
- **Rerun pending:** on 2026-12-16 the lidar came off (0.265 kg off the head) and a NUC replaced the Jetson Thor
  (1.0 kg less in the bay). SPEC's base, sensor and feasibility figures were measured before; rerun those three
  checks and update §5.4, §7.10, §9 and §11.4.
- **Personal project.** It lives in `tolasing/x` and nowhere else. Commit as the repo's local identity
  (`tolasing`); push with the `tolasing` gh account.

Pinned:
- Isaac Lab **3.0.0** on Isaac Sim **6.2.0**, Python 3.12, PhysX, isaacteleop **1.4.145** (`docker/Dockerfile.kosha`).
- AgileX `agx_arm_urdf` at `680fa92`, each file by sha256 (`robots/kosha/SOURCE.md`, `kosha/piper_x.py`).
- The blue grid is vendored byte-identical (`assets/Grid/SOURCE.md`). The driving worlds are NVIDIA's, fetched by
  URL and checked by md5 and size (`kosha/scene.py` `WORLDS`). `--world hotel` is a lobby built in `kosha/scene.py`
  from NVIDIA's ArchVis props, pinned the same way (`HOTEL_PROPS`); the build checks each prop's measured size.

**20 DOFs**, always resolved by name:

| group | joints |
|---|---|
| base | `left_wheel_joint`, `right_wheel_joint` (continuous, velocity drives); `left_suspension`, `right_suspension` (sprung vertical slides) |
| each arm | `{left,right}_joint1` … `_joint6` (PD drives) |
| each gripper | `{left,right}_gripper_joint1`, `_gripper_joint2`: each one finger's travel [m]; both are driven |

Left is +y and the robot faces +x. `base_link` is on the floor under the drive axle's midpoint. `{side}_grasp` is
0.12 m out from `{side}_gripper_base`. The sensor frames are SPEC §7.7's. The casters are drawn as swivel casters
(plate, fork, a wheel trailing the swivel axis) but are frictionless balls in the base's collision, under the swivel
axes, not joints.

## Build chain

```
isaacpy -m kosha.piper_x          AgileX URDF + meshes, pinned, into robots/kosha/agx_arm_urdf/   (pure Python)
isaacpy -m kosha.robot            robots/kosha/derived/kosha.urdf: base, mast, head, two prefixed arms
isaacpy scripts/kosha_build.py    that URDF through Isaac Lab's importer, Kosha's physics on top, read back
```

- On a fresh clone, fetch the arm once (`kosha.piper_x`). `kosha_build.py` writes the URDF itself.
- **Rerun `kosha_build.py` after pulling and after any change to `kosha/robot.py` or `kosha/usd.py`.** Every other
  script loads the USD it wrote (`robots/kosha/derived/usd/usd_path.txt`).
- The USD is not byte-reproducible: the importer writes its temp paths and numbers flattened prototypes in a
  different order each run. The URDF is.

## The checks

Each asserts from measured PhysX state, prints `PASS:`/`FAIL:` lines and exits 1 on any FAIL. The current results
are in SPEC §5.4, §7.10, §9, §11.3 and §11.4.

| script | what it asserts | time |
|---|---|---|
| `scripts/kosha_base_check.py --headless [--only mass flat ramp step tip brake odom]` | mass, wheel loads, speed, 6° and 10° ramps, 10 and 20 mm thresholds, tip margins in five arm cases, braking, odometry round a 4 m square | 1 min |
| `scripts/kosha_sensor_check.py --headless` | the cameras' blind radius ahead, their floor ring and pixels on the robot; writes `build/kosha_coverage.png` | 40 s |
| `scripts/kosha_xr_teleop.py --check` | no headset: recentre gesture, views, each hand moves only its arm, roll, trigger, both sticks, Y park, A/B/X episodes | 40 s |
| `scripts/kosha_xr_teleop.py --feasibility [--world warehouse] [--camera-res 1280x800]` | a scripted operator, every sensor on, 40 s: control ≥ 30 Hz, peak VRAM leaves 1.15 GB free for CloudXR (7 GB on the 8 GB card); records one episode | ~2 min |
| `scripts/bag_check.py [episode ...]` | an episode against SPEC §11: topics, rates, stamps, nothing dropped, `/odom` recomputed from the ticks, drift against `/gt/odom` (needs rosbags only) | seconds |
| `scripts/kosha_view.py --headless --frames 240 --pose ready --screenshot build/kosha_ready.png` | nothing: a smoke run and a picture | 35 s |

```bash
isaacpy -m ruff check . && isaacpy -m ruff format --check .
```

## Live in the Quest

Once on the host: a udev rule so the container's adb can open the Quest (Meta's USB vendor id is 2833).

```bash
echo 'SUBSYSTEM=="usb", ATTR{idVendor}=="2833", MODE="0666"' | sudo tee /etc/udev/rules.d/51-meta-quest.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
```

Once on the Quest:
- turn on developer mode and join Wi-Fi (the browser's WebRTC wants a network interface, though every byte goes
  over the cable);
- plug in the cable and accept **Allow USB debugging**, ticking **Always allow**. The key lives in the `kosha-adb`
  volume, so it sticks.

Once in the container, run CloudXR by hand and accept the Omniverse EULA it asks for in the terminal, then Ctrl-C.
The marker lives in the `kosha-cloudxr` volume. `launch_kosha_xr.sh` never accepts it for you.

```bash
isaacpy -m isaacteleop.cloudxr --setup-oob --usb-local \
    --cloudxr-env-config /workspace/isaaclab/source/isaaclab_teleop/isaaclab_teleop/cloudxrjs-cloudxr.env
```

Then, every time:

```bash
adb devices                                            # the Quest is `device`, not `unauthorized`
scripts/launch_kosha_xr.sh --world hotel --record      # CloudXR over USB, opens the page, runs the teleop
isaacpy scripts/bag_check.py                           # the newest episode under datasets/kosha/
```

- **Put the headset on before CONNECT.** If it is asleep or off your head, the Quest refuses the session.
- Look ahead and **squeeze both grips** to recentre. The hands move the arms, the trigger closes the gripper, the
  left stick drives, the right stick turns, Y parks the arms, and A/B/X start/save/discard an episode
  (`scripts/kosha_xr_teleop.py`'s docstring).
- Killing the sim mid-stream loses CloudXR's Vulkan device: restart both with `--restart-cloudxr`.
- If the page won't load, or the sim logs `OpenXR unavailable`, the USB port forwards are stale. Check from the
  Quest's side with `adb shell "nc -w 2 127.0.0.1 8080 </dev/null && echo ok"`, then run `adb reverse --remove-all`
  and restart with `--restart-cloudxr`.
- **On a GPU over 8 GB** the defaults (cameras at 640 × 400, XR render ×0.5) are only what fits the 8 GB card. Run
  `--feasibility --camera-res 1280x800` there first, then launch with `--camera-res 1280x800 --xr-resolution 1.0`.
  Neither is measured yet: put what `--feasibility` and `bag_check.py` report in SPEC §11.4.
- **Not done yet: a live session in the headset on this branch.** `--check` and `--feasibility` pass, but the
  stereo stream's own VRAM and frame rate are unmeasured (SPEC §11.4).

## Docker

```bash
docker build --network host -f docker/Dockerfile.kosha -t x-kosha docker      # or let the devcontainer do it
docker compose -f docker/docker-compose.yaml --profile kosha up -d kosha
docker exec -it kosha bash                                                     # WORKDIR /workspace/x
```

- Or open `.devcontainer/kosha/` in VS Code.
- `isaacpy` is `isaaclab.sh -p`: the Isaac Lab venv's Python with Kit on its path. Use it for everything.
- The container runs as uid 1000 with `HOME=/root`, so what it writes on the bind mount belongs to the host user.
- **A host reboot stops the container** (`Exited (255)`). Bring it back with the `up -d` line above.
- **The first Isaac Sim 6.2 start compiles RTX shaders.** With empty caches the headless viewer hung there. The
  `kosha-*-cache` volumes keep the caches. If a fresh volume hangs the same way, seed it from a working Isaac
  Sim 6.2 cache (kit cache, `ComputeCache`, `GLCache`) rather than wait.
- **One Isaac process at a time** on this 8 GB GPU.
- **On another host**, check `grep nvidia-uvm /proc/devices`. Its major is dynamic; if it is not 506, export
  `NVIDIA_UVM_MAJOR` before `up`, or CloudXR's CUDA can lose `/dev/nvidia-uvm` after a host `systemctl daemon-reload`.
- The startup log's `ROS2 Bridge startup failed` and `omni.kit.profiler.window` permission errors are harmless.
  The recorder writes bags with rosbags and needs no ROS.
- The `x-isaaclab` and `x-curobo` profiles and `docker/verify_curobo.py` are inherited from older branches and
  unused here.

## Traps (each was measured)

- **Fabric is on by default** (`kosha.app.build(fabric=True)`). PhysX writes poses to Fabric, which the renderer
  reads: one physics step took 3.27 ms writing USD and 0.89 ms writing Fabric. USD attributes of moving prims then
  go stale. Read poses through the articulation (`KoshaSim`), never off the USD prims.
- **PhysX wraps a continuous joint's position to ±π.** `KoshaSim.wheel_angles()` unwraps it, so it must be read at
  least every 0.14 s at full speed. `KoshaSim.step()` reads it every physics step. If you step the world yourself
  (`world.step`), call `sim.wheel_angles()` after each step or the encoder counts alias. A spin read only at its end
  measured a 0.10 m track.
- **The effective track is 0.530 m, not the 0.50 m tread** (`drive.SIM_EFFECTIVE_TRACK_M`).
  - The rigid tyres scrub when the robot pivots, and how much depends on the turn rate: 0.544 m at 0.3 rad/s,
    0.530 m at 1.0 rad/s.
  - Round the square, the odometry ended 85 cm and 13.7° off with the tread, and 15 cm and 2.2° off with 0.530.
  - `drive_body` and the teleop odometry both use it. Wheel-only heading is good to about 3% of the turning, and
    `bag_check.py` allows that much.
- **The importer drops `<mimic>`**, so `kosha/usd.py` drives both fingers and the teleop commands both. It also
  makes one hull per collision mesh, which fills the finger's jaw, so the fingers get a convex decomposition.
- **Isaac's URDF importer writes angular drive gains per degree.** `kosha/usd.py` converts them, and `_verify` reads
  every authored value back off the composed file.
- **Physics sensors go in before `World()`:** pass them to `kosha.app.build(before_reset=...)`.
- **Raycast sensors cast every ray every physics step** unless given `ray_time_offsets`. When the robot had a lidar,
  20,000 rays cost ~3.5 ms a step, and toggling the sensor's `enabled` attribute had no effect.
- **`simulation_app.close()` discards the exit code.** `kosha.app.run` flushes and calls `os._exit(code)`.

## Conventions

- **Do not write tests unless asked.** A headless check that asserts is an entrypoint mode, not a pytest module.
- **Never commit or push unless asked in the current conversation.**
- **A change to the robot needs a measured FAIL behind it,** and SPEC says what the check found (§7.10 has two).
- **Resolve DOFs and links by name**, never by index.
- **Measure, don't guess.** Every figure in SPEC is a datasheet value, a calculation shown in place, an estimate
  marked as one, or **MEASURED**.
- **Pin every external dependency** by commit and hash.
- Throwaway probes go in `build/` (gitignored), which the container can see. Episodes go in `datasets/kosha/`
  (gitignored), at ~25 MB/s with the sim's cameras.

## Layout

| path | what |
|---|---|
| `SPEC.md` | the design, the BOM and cost, and the sim's measurements |
| `README.md` | the BOM priced in India (₹ incl. GST, Robokits and Robu links) and where it departs from SPEC §10 |
| `kosha/piper_x.py` | pinned fetch of AgileX's PiPER-X URDF and meshes |
| `kosha/robot.py` | every dimension and mass (citing SPEC); writes `kosha.urdf`; poses; sensor frames |
| `kosha/usd.py` | the importer, then drives, springs, friction, finger hulls, solver settings; read back |
| `kosha/scene.py` | the grid, the base check's ramps and step, NVIDIA's warehouse, office and hospital, a hotel lobby |
| `kosha/app.py` | `start`, `build` (stage, Fabric, World, `KoshaSim`), `run` (exit codes) |
| `kosha/sim.py` | `KoshaSim`: named DOFs, wheel drives and encoders, loads, CoM, poses, teleports |
| `kosha/drive.py` | sticks → v/ω → wheel speeds; wheel odometry from quantized counts |
| `kosha/ik.py` | Pinocchio CLIK for one arm, base frame to grasp frame |
| `kosha/xr.py` | Quest controllers and head, recentring, hand following, the XR anchor (from the `xlerobot` branch) |
| `kosha/sensors.py` | the chassis IMU, four cameras, the raycaster the sensor check uses |
| `kosha/recorder.py` | episodes as rosbag2 MCAP with Jazzy types, plus `calibration.yaml` |
| `kosha/snapshot.py` | headless PNGs through a render product |
| `scripts/kosha_*.py`, `scripts/bag_check.py` | the build, the checks, the viewer, the teleop |
| `scripts/launch_kosha_xr.sh` | CloudXR over the USB cable, then the teleop |
| `docker/Dockerfile.kosha`, `.devcontainer/kosha/` | the image and the devcontainer |

## Not done

- **A live session in the Quest.** Everything before it passes headless; see "Live in the Quest".
- **Real drivers** (ZLAC8015D ros2_control, `agx_arm_ros`, Orbbec, UVC, MTi) wait until parts are bought. The
  recorder already writes their topics.
- **Nav2 and LIO are out of scope** (teleop only, SPEC R9). Conversion to a training format is not on this branch.
- **The sim's sensors are ideal:** no noise, no motion blur, no IMU bias.
- CI's `pytest` step collects no tests and exits 5. CI runs only on pushes to `main` and on pull requests.
