"""Stage 1: can a sponge push a spill into the sink? **With no robot in the scene.**

This is deliberately the first thing built and the first thing run. The arm is the
expensive, slow, historically fragile half of the problem, and every question this
check answers is upstream of it:

* does a PBD puddle authored in **metres** actually rest on the kitchen counter, or
  does it sink through the counter's static triangle-mesh collider? That failure is
  completely silent, and it is the same shape as the discarded-collider trap
  ``CLAUDE.md`` records -- composes cleanly, reports as simulated, ends up far below;
* do particle positions reach USD at all, so the score can be read back? Upstream's
  own particle demo constructs with Fabric explicitly disabled, which is a hint that
  wants confirming rather than assuming;
* and then the actual question: dragged at the height this gripper can hold it, does
  a rigid sponge carry liquid and crumbs over the sink lip?

So the sponge here is **kinematic** and scripted along a stroke. It still collides and
still pushes; it just is not pushed back, and no IK, no URDF build and no articulation
is involved. If this cannot pass, no amount of teleoperation makes it pass.

The success metric is ``kitchen_spill.sink_score`` and it is physics, not a model:
a body counts as cleaned when it is below the counter top and over the basin.

    /isaac-sim/python.sh scripts/kitchen_spill_check.py --headless --no-render
    /isaac-sim/python.sh scripts/kitchen_spill_check.py --headless --no-render --dry-run

``--dry-run`` sweeps the same stroke displaced sideways so it misses the spill
entirely, and asserts nothing reaches the sink. Without that control, a puddle that
merely slid off the worktop on its own would read as a successful wipe.
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="run without a window")
    parser.add_argument("--no-render", action="store_true", help="step physics without rendering")
    parser.add_argument(
        "--settle-steps",
        type=int,
        default=240,
        help="physics steps to let the puddle and crumbs come to rest before wiping",
    )
    parser.add_argument(
        "--strokes",
        type=int,
        default=4,
        help="how many push strokes to run over the spill",
    )
    parser.add_argument(
        "--sweep-speed",
        type=float,
        default=0.10,
        metavar="M_PER_S",
        help=(
            "how fast the sponge is dragged. Slow on purpose: a fast kinematic body "
            "punches through a PBD puddle instead of pushing it, and the fluid's own "
            "max_velocity cap is 5 m/s"
        ),
    )
    parser.add_argument(
        "--press-depth",
        type=float,
        default=0.001,
        metavar="M",
        help=(
            "how far the sponge's underside is driven below the counter top while "
            "sweeping. A millimetre, so no liquid slips under it; the sponge is "
            "kinematic, so this is a commanded penetration rather than a contact force"
        ),
    )
    parser.add_argument(
        "--min-liquid",
        type=float,
        default=0.30,
        metavar="FRACTION",
        help=(
            "fraction of the liquid that must end up in the sink for a PASS. **A "
            "working-mechanism bar, not a cleanliness target.** Measured at the shipped "
            "defaults: 48%. A rigid flat-faced sponge squeezes roughly half a water "
            "film out sideways as it pushes -- that is what a rigid block does, and a "
            "real sponge would absorb instead. Narrowing the spill helps a lot (73% at "
            "--spill-span 0.04); raising cohesion does not (42% at 0.10). GPU PBD is "
            "not reproducible run to run, so the bar carries real margin"
        ),
    )
    parser.add_argument(
        "--min-dirt",
        type=float,
        default=0.40,
        metavar="FRACTION",
        help=(
            "fraction of the crumbs that must end up in the sink for a PASS. Measured "
            "at the shipped defaults: 67%. Only 12 crumbs, so each is 8 percentage "
            "points and the run-to-run spread is wide"
        ),
    )
    parser.add_argument(
        "--particles",
        type=int,
        default=None,
        metavar="N",
        help=(
            "approximate particle budget; the puddle's footprint is kept and its "
            "particle contact offset coarsened to fit. PBD is GPU-only and the dev card "
            "is 8 GB, so this is the knob that matters if it will not fit"
        ),
    )
    parser.add_argument(
        "--spill-span",
        type=float,
        default=None,
        metavar="M",
        help=(
            "edge of the square puddle footprint (default 0.06). The sponge is 0.090 m "
            "across, and a spill wider than the tool sent to clear it cannot be cleared"
        ),
    )
    parser.add_argument(
        "--cohesion",
        type=float,
        default=None,
        metavar="VALUE",
        help=(
            "PBD cohesion (default 0.01, upstream's water). Higher holds the film "
            "together against being squeezed out sideways -- soapy water rather than "
            "clean water"
        ),
    )
    parser.add_argument(
        "--isosurface",
        action="store_true",
        help=(
            "render the puddle as a smooth extracted surface instead of the solver's "
            "raw spheres. **This blinds the liquid score**: with it on, PhysX stops "
            "writing particle positions to USD altogether and the read-back is zero "
            "particles, so the liquid assertions stand down and only the dirt is "
            "checked. The wipe itself is unaffected. For looking, not for measuring"
        ),
    )
    parser.add_argument("--no-fluid", action="store_true", help="crumbs only, no liquid")
    parser.add_argument("--no-dirt", action="store_true", help="liquid only, no crumbs")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "sweep the same stroke displaced sideways so it misses the spill, and assert "
            "NOTHING reaches the sink. The control: without it, a puddle that slid off on "
            "its own would read as a successful wipe"
        ),
    )
    return parser.parse_args()


ARGS = _parse_args()

# simulation_app.close() can tear the process down hard enough to drop buffered
# stdout, which has already turned a completed run on this project into a silent
# exit-0 that looked like an early return.
sys.stdout.reconfigure(line_buffering=True)

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp(
    {
        "headless": ARGS.headless,
        "renderer": "RaytracedLighting",
        "width": 1280,
        "height": 720,
        "multi_gpu": False,
        "limit_cpu_threads": 8,
    },
    experience="/isaac-sim/apps/isaacsim.exp.full.kit",
)

import carb  # noqa: E402
import numpy as np  # noqa: E402

# Isaac sets this to True whenever the physics device is CUDA, which is exactly when
# a PBD puddle can run at all. See where it is cleared, below.
_SUPPRESS_READBACK = "/physics/suppressReadback"

from kitchen_scene import SINK_OPENING_X, SINK_OPENING_Y, build_kitchen  # noqa: E402
from kitchen_spill import (  # noqa: E402
    DIRT_ROOT,
    DirtConfig,
    SpillConfig,
    build_dirt,
    below_basin,
    build_spill,
    describe_leftovers,
    read_particle_positions,
    sink_score,
    verify_dirt_settled,
    verify_particles_are_live,
    verify_spill_settled,
)
from parol6_rail import build_parol6_rail  # noqa: E402
from parol6_scene import Parol6MountConfig  # noqa: E402
from parol6_sponge import SpongeConfig, build_sponge, verify_sponge  # noqa: E402

# How far above the counter the sponge travels between strokes. Enough to clear the
# crumbs it has just pushed rather than dragging them back on the return leg.
LIFT_M = 0.060

# Sideways displacement for --dry-run. 0.15 m puts the stroke past the sink's own
# x-edge, so it sweeps solid worktop and cannot touch the spill or the basin.
DRY_RUN_OFFSET_M = 0.15


def _as_numpy(value) -> np.ndarray:
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value, dtype=np.float64)


def _spill_config() -> SpillConfig:
    """The puddle the flags describe, with its validation surfaced as SystemExit."""
    try:
        defaults = SpillConfig()
        overrides = {}
        if ARGS.spill_span is not None:
            overrides["span_x"] = ARGS.spill_span
            overrides["span_y"] = ARGS.spill_span
        if ARGS.cohesion is not None:
            overrides["cohesion"] = ARGS.cohesion
        if ARGS.isosurface:
            overrides["isosurface"] = True
        if ARGS.particles is not None:
            # Coarsen rather than shrink: the footprint is what the stroke is sized
            # against, so a smaller budget buys bigger particles, not a smaller spill.
            # count scales as offset**-2 over a fixed footprint at a fixed layer count.
            scale = (defaults.particle_count / max(1, ARGS.particles)) ** 0.5
            overrides["particle_contact_offset"] = defaults.particle_contact_offset * scale
        return SpillConfig(**overrides)
    except ValueError as error:
        raise SystemExit(f"--spill: {error}") from error


def _stroke(mount: Parol6MountConfig, spill: SpillConfig, sponge: SpongeConfig):
    """Where the sponge starts, where it ends, and at what height it presses.

    Derived from the spill's own seeded footprint and the measured sink opening, not
    chosen. ``kitchen_scene`` publishes the basin's near lip at ``SINK_OPENING_Y[1]``;
    the stroke starts clear of the far edge of the puddle and finishes past that lip.
    """
    seeds = spill.particle_positions(mount, mount.surface_z)
    center_x, center_y = spill.world_center(mount)
    far_y = max(p[1] for p in seeds) if seeds else center_y + 0.5 * spill.span_y
    # Start with the sponge's leading face just outside the puddle, so the first
    # contact is a push rather than a drop onto the middle of it.
    start_y = far_y + 0.5 * sponge.width + 0.02
    # Finish inside the basin's y-span, so the material carried ahead of the sponge
    # is over the hole when the sponge lifts away from it.
    end_y = SINK_OPENING_Y[1] - 0.030
    x = center_x + (DRY_RUN_OFFSET_M if ARGS.dry_run else 0.0)
    # The sponge's CENTRE height with its underside on the counter, less the commanded
    # press depth.
    press_z = mount.surface_z + 0.5 * sponge.height - ARGS.press_depth
    return float(x), float(start_y), float(end_y), float(press_z)


def _drive(prim, world, position, render: bool) -> None:
    """Put the kinematic sponge at a world position and step once.

    Through the physics tensor API, not the USD xform: runtime USD writes never reach
    PhysX, which is a rule this project has already paid for. For a kinematic body
    this sets the kinematic target, which is what makes it shove rather than teleport
    through what it is shoving.
    """
    prim.set_world_poses(
        positions=np.asarray([position], dtype=np.float32),
        orientations=np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
    )
    world.step(render=render)


def _sweep(prim, world, start, end, ticks: int, render: bool) -> None:
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    for step in range(1, max(1, int(ticks)) + 1):
        _drive(prim, world, start + (end - start) * (step / ticks), render)


def _liquid_positions(stage):
    return [] if ARGS.no_fluid else read_particle_positions(stage)


def _dirt_positions(dirt_prim):
    if dirt_prim is None:
        return []
    return [tuple(float(v) for v in p) for p in _as_numpy(dirt_prim.get_world_poses()[0])]


def main() -> int:
    from isaacsim.core.api import World
    from isaacsim.core.experimental.prims import RigidPrim
    from isaacsim.core.simulation_manager import SimulationManager
    import omni.usd
    from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdLux, UsdPhysics

    if ARGS.no_fluid and ARGS.no_dirt:
        raise SystemExit("--no-fluid and --no-dirt together leave nothing to clean")

    mount = Parol6MountConfig()
    spill_config = _spill_config()
    sponge_config = SpongeConfig()
    dirt_config = DirtConfig()
    # Validated here so a bad placement is a clean error before Isaac Sim spends a
    # minute composing the kitchen.
    spill_config.validate_placement(mount)
    sponge_config.validate_placement(mount)

    if not SimulationManager.switch_physics_engine("physx", verbose=True):
        raise RuntimeError("Could not switch Isaac Sim to PhysX")

    context = omni.usd.get_context()
    if not context.new_stage():
        raise RuntimeError("Isaac Sim could not create the stage")
    for _ in range(4):
        simulation_app.update()
    stage = context.get_stage()
    if stage is None:
        raise RuntimeError("Isaac Sim did not hand back a stage")

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    physics_scene = UsdPhysics.Scene.Define(stage, Sdf.Path("/World/PhysicsScene"))
    physics_scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
    physics_scene.CreateGravityMagnitudeAttr().Set(9.81)

    # **PBD runs on the GPU or not at all**, and omni.physx will switch the scene over
    # by itself when it finds a particle system. Authored explicitly anyway, and read
    # back below: this project does not rely on unstated defaults for physics that has
    # to reach PhysX, and "the fluid silently did nothing" is not a failure mode worth
    # discovering downstream of three other checks.
    physx_scene = PhysxSchema.PhysxSceneAPI.Apply(physics_scene.GetPrim())
    physx_scene.CreateEnableGPUDynamicsAttr().Set(True)
    physx_scene.CreateBroadphaseTypeAttr().Set("GPU")

    dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/DomeLight"))
    dome.CreateIntensityAttr().Set(450.0)
    dome.CreateColorAttr().Set(Gf.Vec3f(0.94, 0.96, 1.0))

    # Everything physics-related lands before World()/world.reset().
    build_kitchen(stage)
    build_parol6_rail(stage)

    spill_info = None if ARGS.no_fluid else build_spill(stage, mount, spill_config)
    dirt_info = None
    if not ARGS.no_dirt:
        dirt_info = build_dirt(
            stage,
            spill_config.world_center(mount),
            mount.surface_z,
            dirt_config,
            mount=mount,
        )
    sponge_info = build_sponge(stage, mount, sponge_config, kinematic=True)
    for _ in range(8):
        simulation_app.update()

    # **device="cuda", and it is not optional.** PBD particles run on the GPU or not
    # at all, and Isaac's World writes the physics device's own broadphase and GPU
    # dynamics flags over whatever the stage authored -- measured here: the explicit
    # enableGPUDynamics above read back False after World() with the default device,
    # and PhysX logged "Particles feature is only supported on GPU" among the startup
    # spam while the scene composed perfectly and the puddle sat frozen at its seed.
    world = World(device="cuda")
    # **And then Fabric back off, which the GPU device just turned on.** Measured:
    # with Fabric on, the puddle simulates perfectly on the GPU and the UsdGeom.Points
    # `points` attribute keeps its authored value forever -- 392 particles that had not
    # moved 7.3e-09 m after 240 settling steps. Nothing errors, because nothing is
    # wrong: the simulation is simply running somewhere this reads cannot see.
    # Upstream's own ParticleSamplerDemo constructs with fabric_compatible=False, which
    # is the same fact stated as a constructor argument.
    SimulationManager.enable_fabric(False)
    # **And the readback, which is the one that actually did it.** Isaac's
    # ``set_device("cuda")`` also sets ``/physics/suppressReadback = True`` -- "do not
    # write simulation results back to USD". So enabling the only device PBD runs on
    # is precisely what stops the results being readable. Two coupled settings pulling
    # opposite ways, neither of them wrong on its own, and the symptom is a puddle
    # that simulates perfectly and reads back frozen at its seed. Turning Fabric off
    # is NOT enough on its own; measured, that left the particles just as still.
    carb.settings.get_settings().set_bool(_SUPPRESS_READBACK, False)
    sponge_prim = RigidPrim(sponge_info.prim_path, reset_xform_op_properties=False)
    dirt_prim = (
        RigidPrim(f"{DIRT_ROOT}/Crumb.*", reset_xform_op_properties=False)
        if dirt_info is not None
        else None
    )
    render = not ARGS.no_render
    world.reset()
    world.step(render=render)
    if not world.is_playing():
        raise RuntimeError("Physics timeline did not start")

    failures: list[str] = []

    gpu_on = bool(physx_scene.GetEnableGPUDynamicsAttr().Get())
    print(
        f"[spill_check] GPU dynamics {'ENABLED' if gpu_on else 'DISABLED'}, broadphase "
        f"{physx_scene.GetBroadphaseTypeAttr().Get()}",
        flush=True,
    )
    if not gpu_on and spill_info is not None:
        failures.append(
            "FAIL: GPU dynamics is off after World(), so the PBD puddle will not simulate "
            "at all. The stage authors enableGPUDynamics=True; World overwrites it from "
            "its own physics device, so the device is what has to be right"
        )
    readback = not bool(carb.settings.get_settings().get(_SUPPRESS_READBACK))
    print(
        f"[spill_check] physics device {SimulationManager.get_physics_sim_device()}, "
        f"fabric {'on' if SimulationManager.is_fabric_enabled() else 'off'}, "
        f"USD readback {'on' if readback else 'OFF'}",
        flush=True,
    )
    if not readback and spill_info is not None:
        failures.append(
            f"FAIL: {_SUPPRESS_READBACK} is set, so PhysX will not write particle "
            "positions back to USD and the puddle cannot be measured at all"
        )

    # --- 1. did any of it reach PhysX, and is it resting on the counter? -------
    for _ in range(max(1, ARGS.settle_steps)):
        world.step(render=render)

    liquid = _liquid_positions(stage)
    if spill_info is not None and ARGS.isosurface:
        print(
            "[spill_check] --isosurface is on, so the liquid checks stand down: PhysX "
            "renders the extracted mesh and stops writing particle positions to USD, "
            f"and this reads back {len(liquid)} of {spill_info.particle_count}. Only the "
            "dirt is scored below. Re-run without it to measure the liquid",
            flush=True,
        )
    elif spill_info is not None:
        # Liveness FIRST. A frozen puddle passes every geometric check below -- it is
        # sitting exactly where it was authored, which is precisely what "settled
        # correctly" looks like.
        try:
            seeded = spill_config.particle_positions(mount, mount.surface_z)
            print(verify_particles_are_live(seeded, liquid), flush=True)
        except RuntimeError as error:
            failures.append(f"FAIL: liquid -- {error}")
        try:
            print(verify_spill_settled(liquid, surface_z=mount.surface_z), flush=True)
        except RuntimeError as error:
            failures.append(f"FAIL: liquid did not settle on the counter -- {error}")

    dirt = _dirt_positions(dirt_prim)
    if dirt_info is not None:
        try:
            print(verify_dirt_settled(dirt_info, dirt), flush=True)
        except RuntimeError as error:
            drifts = [
                float(np.linalg.norm(np.asarray(got[:2]) - np.asarray(want[:2])))
                for want, got in zip(dirt_info.positions, dirt)
            ]
            print(
                "[spill_check] per-crumb lateral drift (mm): "
                + " ".join(f"{d * 1000:.1f}" for d in drifts),
                flush=True,
            )
            failures.append(f"FAIL: crumbs did not settle on the counter -- {error}")

    sponge_mass = float(np.atleast_2d(_as_numpy(sponge_prim.get_masses()))[0][0])
    sponge_position = _as_numpy(sponge_prim.get_world_poses()[0])[0]
    try:
        print(verify_sponge(sponge_info, sponge_mass, sponge_position), flush=True)
    except RuntimeError as error:
        failures.append(f"FAIL: sponge -- {error}")

    before_liquid = sink_score(liquid, surface_z=mount.surface_z)
    before_dirt = sink_score(dirt, surface_z=mount.surface_z)
    print(f"[spill_check] before wiping: liquid {before_liquid}", flush=True)
    print(f"[spill_check] before wiping: dirt   {before_dirt}", flush=True)

    # --- 2. the stroke ---------------------------------------------------------
    x, start_y, end_y, press_z = _stroke(mount, spill_config, sponge_config)
    travel = abs(start_y - end_y)
    physics_dt = float(world.get_physics_dt())
    sweep_ticks = max(1, int(round(travel / max(1e-6, ARGS.sweep_speed) / physics_dt)))
    vertical_ticks = max(1, int(round(LIFT_M / max(1e-6, ARGS.sweep_speed) / physics_dt)))
    print(
        f"[spill_check] stroke: x={x:+.4f}, y {start_y:+.4f} -> {end_y:+.4f} "
        f"({travel * 1000:.0f} mm of travel, finishing "
        f"{(SINK_OPENING_Y[1] - end_y) * 1000:.0f} mm past the sink lip at "
        f"{SINK_OPENING_Y[1]:+.4f}), sponge centre z={press_z:.4f} (underside {ARGS.press_depth * 1000:.1f} mm into the "
        f"counter), {ARGS.strokes} stroke(s) at {ARGS.sweep_speed:.2f} m/s "
        f"= {sweep_ticks} ticks each"
        + ("  [DRY RUN: displaced sideways to miss the spill]" if ARGS.dry_run else ""),
        flush=True,
    )
    # **The SPONGE's whole band has to fit inside the basin, not just its centreline.**
    # Material migrates along the pushing face and leaves at its ends, so an end that
    # overhangs the basin's edge deposits onto solid worktop instead. Measured, a 6 mm
    # overhang on one end alone cost most of the spill.
    band = (x - 0.5 * sponge_config.length, x + 0.5 * sponge_config.length)
    if not ARGS.dry_run and not (
        SINK_OPENING_X[0] <= band[0] and band[1] <= SINK_OPENING_X[1]
    ):
        failures.append(
            f"FAIL: the sponge sweeps x {band[0]:+.4f}..{band[1]:+.4f}, which does not fit "
            f"inside the sink's x-span {SINK_OPENING_X[0]:+.4f}..{SINK_OPENING_X[1]:+.4f}. "
            "Whatever leaves the overhanging end lands on solid worktop, not in the basin"
        )
    elif not ARGS.dry_run:
        print(
            f"[spill_check] the sponge's {sponge_config.length * 1000:.0f} mm band "
            f"{band[0]:+.4f}..{band[1]:+.4f} clears the basin's edges by "
            f"{(band[0] - SINK_OPENING_X[0]) * 1000:.0f} / "
            f"{(SINK_OPENING_X[1] - band[1]) * 1000:.0f} mm",
            flush=True,
        )

    high = np.array([x, start_y, press_z + LIFT_M])
    # **Where the sponge actually got to, read off PhysX.** Added after the first run,
    # where nothing moved and there was no way to tell "the sponge swept and the spill
    # did not care" from "the sponge never moved at all". A kinematic body driven
    # through the tensor API is exactly the shape of the silent-authoring failures this
    # project keeps finding, and a stroke that never happened must not read as a wipe
    # that did not work.
    worst_drive_error = 0.0
    for stroke in range(max(1, ARGS.strokes)):
        _drive(sponge_prim, world, high, render)
        _sweep(sponge_prim, world, high, [x, start_y, press_z], vertical_ticks, render)
        _sweep(sponge_prim, world, [x, start_y, press_z], [x, end_y, press_z], sweep_ticks, render)
        _sweep(
            sponge_prim,
            world,
            [x, end_y, press_z],
            [x, end_y, press_z + LIFT_M],
            vertical_ticks,
            render,
        )
        _sweep(
            sponge_prim,
            world,
            [x, end_y, press_z + LIFT_M],
            high,
            sweep_ticks,
            render,
        )
        measured = _as_numpy(sponge_prim.get_world_poses()[0])[0]
        drive_error = float(np.linalg.norm(measured - high))
        worst_drive_error = max(worst_drive_error, drive_error)
        liquid_now = sink_score(_liquid_positions(stage), surface_z=mount.surface_z)
        dirt_now = sink_score(_dirt_positions(dirt_prim), surface_z=mount.surface_z)
        print(
            f"[spill_check] after stroke {stroke + 1}: liquid {liquid_now.fraction_in_sink * 100:5.1f}% "
            f"in sink, dirt {dirt_now.fraction_in_sink * 100:5.1f}% in sink; sponge back at "
            f"({measured[0]:+.3f},{measured[1]:+.3f},{measured[2]:+.3f}), "
            f"{drive_error * 1000:.1f} mm off the commanded return",
            flush=True,
        )
    if worst_drive_error > 0.010:
        failures.append(
            f"FAIL: the kinematic sponge finished {worst_drive_error * 1000:.1f} mm from where "
            "it was driven, so it is not following its commanded stroke. Nothing below this "
            "line is a statement about wiping"
        )

    # --- 3. let what went over the lip actually fall ---------------------------
    for _ in range(max(1, ARGS.settle_steps)):
        world.step(render=render)

    final_liquid = _liquid_positions(stage)
    final_dirt = _dirt_positions(dirt_prim)
    after_liquid = sink_score(final_liquid, surface_z=mount.surface_z)
    after_dirt = sink_score(final_dirt, surface_z=mount.surface_z)
    print(f"[spill_check] after wiping:  liquid {after_liquid}", flush=True)
    print(f"[spill_check] after wiping:  dirt   {after_dirt}", flush=True)
    # Where the leftovers are, not just how many. Upstream of the stroke means the
    # stroke was too short; beside it means the spill outgrew the sponge.
    print(
        f"[spill_check] leftover liquid: "
        f"{describe_leftovers(final_liquid, surface_z=mount.surface_z)}",
        flush=True,
    )
    print(
        f"[spill_check] leftover dirt:   "
        f"{describe_leftovers(final_dirt, surface_z=mount.surface_z)}",
        flush=True,
    )
    print(
        f"[spill_check] of what left the counter, {below_basin(final_liquid)} liquid and "
        f"{below_basin(final_dirt)} dirt went PAST the basin floor rather than resting in "
        f"it -- a fluid particle leaks through geometry that holds a crumb. Reported, not "
        f"scored: it still left the worktop through the sink",
        flush=True,
    )
    print(
        f"[spill_check] the sponge swept x "
        f"{x - 0.5 * sponge_config.length:+.3f}..{x + 0.5 * sponge_config.length:+.3f} "
        f"and y {start_y:+.3f} down to {end_y:+.3f}",
        flush=True,
    )

    # --- 4. what it means ------------------------------------------------------
    if ARGS.dry_run:
        # The control. A stroke that never touches the spill must not clean it, and
        # anything that reaches the sink here is something that got there on its own.
        controls = (("dirt", after_dirt),) if ARGS.isosurface else (
            ("liquid", after_liquid),
            ("dirt", after_dirt),
        )
        for label, score in controls:
            if score.total and score.fraction_in_sink > 0.02:
                failures.append(
                    f"FAIL: --dry-run swept past the spill and {score.fraction_in_sink * 100:.0f}% "
                    f"of the {label} still reached the sink. Whatever cleaned it, it was not "
                    "the sponge, and the wiping result cannot be attributed to the stroke"
                )
        if not failures:
            print(
                "PASS: the control stroke missed the spill and moved nothing into the sink, "
                "so a wiping result can be attributed to the sponge",
                flush=True,
            )
    else:
        if spill_info is not None and ARGS.isosurface:
            pass  # stood down above; the read-back is empty by construction
        elif spill_info is not None and after_liquid.fraction_in_sink < ARGS.min_liquid:
            failures.append(
                f"FAIL: {after_liquid.fraction_in_sink * 100:.0f}% of the liquid reached the "
                f"sink, under the {ARGS.min_liquid * 100:.0f}% bar ({after_liquid})"
            )
        elif spill_info is not None:
            print(
                f"PASS: the sponge pushed {after_liquid.fraction_in_sink * 100:.0f}% of the "
                f"liquid into the sink in {ARGS.strokes} stroke(s)",
                flush=True,
            )
        if dirt_info is not None and after_dirt.fraction_in_sink < ARGS.min_dirt:
            failures.append(
                f"FAIL: {after_dirt.fraction_in_sink * 100:.0f}% of the crumbs reached the "
                f"sink, under the {ARGS.min_dirt * 100:.0f}% bar ({after_dirt})"
            )
        elif dirt_info is not None:
            print(
                f"PASS: the sponge pushed {after_dirt.fraction_in_sink * 100:.0f}% of the "
                f"crumbs into the sink in {ARGS.strokes} stroke(s)",
                flush=True,
            )

    for failure in failures:
        print(failure, flush=True)
    if failures:
        print(f"FAIL: kitchen_spill_check -- {len(failures)} check(s) failed", flush=True)
        return 1
    print("PASS: kitchen_spill_check -- a sponge can clear this spill into the sink", flush=True)
    return 0


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except BaseException:
        # Printed HERE. Left to propagate, the traceback is swallowed whole by
        # simulation_app.close() and the run ends silently at exit 0.
        traceback.print_exc()
        code = 1
    # Flush, then exit WITHOUT calling simulation_app.close(). Measured on
    # parol6_sim_check.py: close() does not return -- Kit tears the process down from
    # inside it and sets the status itself -- so it discards the exit code, not just
    # exceptions, and anything after it is dead code.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
