"""Shared start-up for the scripts: Isaac Sim's app, a new stage with Kosha on it, the World and KoshaSim; and the
exit that keeps the exit code (simulation_app.close() discards it)."""

from __future__ import annotations

import os
import sys
import traceback

FULL_EXPERIENCE = "/isaac-sim/apps/isaacsim.exp.full.kit"


def start(headless: bool, experience: str = FULL_EXPERIENCE, width: int = 1280, height: int = 720):
    sys.stdout.reconfigure(line_buffering=True)
    if os.environ.get("KOSHA_STACKS"):  # a hang: every N s, print where each thread is
        import faulthandler

        faulthandler.dump_traceback_later(float(os.environ["KOSHA_STACKS"]), repeat=True)
    from isaacsim import SimulationApp

    return SimulationApp(
        {"headless": headless, "renderer": "RaytracedLighting", "width": width, "height": height},
        experience=experience,
    )


def build(
    simulation_app,
    *,
    physics_dt: float,
    rendering_dt: float | None = None,
    terrain: bool = False,
    world: str = "grid",
    render: bool = True,
    before_reset=None,
    fabric: bool = True,
):
    """(World, stage, KoshaSim), reset and playing, the robot at the origin with its arms stowed.
    ``before_reset(stage)`` runs once the stage is built and before the World starts: physics sensors go there.
    ``fabric``: PhysX writes poses to Fabric, which the renderer reads, instead of to USD: one physics step of Kosha
    took 3.27 ms writing USD and 0.89 ms writing Fabric (measured). USD attributes of moving prims then go stale:
    read poses through the articulation, as KoshaSim does."""
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.simulation_manager import SimulationManager

    from kosha.scene import build_stage
    from kosha.sim import KoshaSim
    from kosha.usd import usd_path

    if fabric:
        import carb
        from isaacsim.core.utils.extensions import enable_extension

        enable_extension("omni.physx.fabric")
        settings = carb.settings.get_settings()
        settings.set("/physics/updateToUsd", False)
        settings.set("/physics/updateVelocitiesToUsd", False)
    if not SimulationManager.switch_physics_engine("physx", verbose=True):
        raise RuntimeError("could not switch Isaac Sim to PhysX")
    context = omni.usd.get_context()
    if not context.new_stage():
        raise RuntimeError("Isaac Sim could not create the stage")
    for _ in range(4):
        simulation_app.update()
    stage = context.get_stage()
    build_stage(stage, usd_path(), terrain=terrain, world=world)
    for _ in range(8):
        simulation_app.update()
    if before_reset is not None:
        before_reset(stage)
    world_ = World(physics_dt=physics_dt, rendering_dt=rendering_dt or physics_dt, stage_units_in_meters=1.0)
    sim = KoshaSim(world_, stage, render=render)
    sim.reset()
    sim.place(0.0, 0.0)
    return world_, stage, sim


def run(main) -> None:
    """Run ``main()`` (returns an exit code), print any exception, flush and exit with that code."""
    try:
        code = main()
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
