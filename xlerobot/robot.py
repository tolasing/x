"""The derived XLeRobot USD: upstream's file sublayered untouched, with the three repairs it needs.
Each repair answers a measured FAIL (``xlerobot_sim_check.py --as-delivered``, or ``--xr-check``'s sweeps);
nothing here is speculative."""

from __future__ import annotations

import os
from pathlib import Path

from xlerobot.asset import ROBOT_DIR, ensure_xlerobot_asset

DERIVED_DIR = ROBOT_DIR / "derived"
DERIVED_USD = DERIVED_DIR / "xlerobot.usda"

# The links between the world and base_link that the virtual planar base slides along.
VIRTUAL_LINKS = ("root", "root_arm_1_link_1", "root_arm_1_link_2")
# ASSUMED: these links are bookkeeping, not hardware, and upstream authors them at 0 kg.
# PhysX refuses a massless body and substitutes 1 kg each -- 3 kg the robot does not have --
# so a small explicit mass replaces an implicit large one.
ASSUMED_VIRTUAL_LINK_MASS_KG = 1e-3
ASSUMED_VIRTUAL_LINK_INERTIA = 1e-6
# The name Isaac Sim's apply_fix_base gives the weld it adds under the default prim.
ANCHOR_JOINT = "fix_base_joint"


def build_xlerobot_usd() -> Path:
    """Write the override layer and return it; rebuilt every call, it is cheap and deterministic.
    Call it inside a running SimulationApp: repair 1 borrows Isaac Sim's own importer utilities."""
    from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics

    source = ensure_xlerobot_asset()
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.FindOrOpen(str(DERIVED_USD)) if DERIVED_USD.exists() else Sdf.Layer.CreateNew(str(DERIVED_USD))
    layer.Clear()
    # Relative, so the derived layer survives the repo being mounted somewhere else.
    layer.subLayerPaths.append(os.path.relpath(source, DERIVED_DIR))
    stage = Usd.Stage.Open(layer)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/xlerobot"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    # Repair 1: the articulation root floats. Measured as delivered: commanding root_x to
    # +0.3 m moved base_link 4 mm -- ground friction held the 75 kg cart, so the joint drove
    # the 1 kg root away from it instead. A world fixed joint alone is not enough: with
    # ArticulationRootAPI still on the root BODY, PhysX treats the weld as an external
    # constraint and the root fell 11 m with no ground under it. Isaac Sim's own fix_base
    # adds the joint AND moves the root API (and its physxArticulation settings) to /xlerobot.
    # body0 is the world, so the weld's frame is a world pose; xlerobot.scene.build_stage moves
    # it with the robot whenever the robot is placed anywhere but the origin.
    from isaacsim.asset.importer.utils import apply_fix_base

    apply_fix_base(stage)

    # Repair 2: PhysX summed 82.25 kg against 79.25 authored, the difference being exactly
    # 1 kg on each of these three.
    for name in VIRTUAL_LINKS:
        prim = stage.OverridePrim(Sdf.Path(f"/xlerobot/{name}"))
        mass = UsdPhysics.MassAPI.Apply(prim)
        mass.CreateMassAttr().Set(ASSUMED_VIRTUAL_LINK_MASS_KG)
        mass.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*(ASSUMED_VIRTUAL_LINK_INERTIA,) * 3))

    # Repair 3: the articulation collides with itself, and base_link's collider is its visual
    # meshes, convex-hulled into solid blocks. Measured by --xr-check's big hand sweeps: an arm
    # driven into the cart blew the solver up and flung base_link 1.4e8 m. Capping the arm drives
    # at 3 N*m still flung it 5.6e6 m; with self-collisions off the base drifted 0.0 mm.
    PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath("/xlerobot")).CreateEnabledSelfCollisionsAttr().Set(
        False
    )

    layer.Save()
    _verify(DERIVED_USD)
    return DERIVED_USD


def _verify(path: Path) -> None:
    """Read every repair back off the composed stage, not off the layer that authored them."""
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(path))
    joint = UsdPhysics.FixedJoint(stage.GetPrimAtPath(f"/xlerobot/{ANCHOR_JOINT}"))
    if not joint or [str(t) for t in joint.GetBody1Rel().GetTargets()] != ["/xlerobot/root"]:
        raise RuntimeError(f"{path}: the world anchor did not compose onto /xlerobot/root")
    if joint.GetBody0Rel().GetTargets():
        raise RuntimeError(f"{path}: the world anchor's body0 must be empty (the world)")
    roots = [str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if roots != ["/xlerobot"]:
        raise RuntimeError(f"{path}: ArticulationRootAPI composes on {roots}, not only /xlerobot")
    iterations = stage.GetPrimAtPath("/xlerobot").GetAttribute("physxArticulation:solverPositionIterationCount")
    if not iterations or iterations.Get() != 32:
        raise RuntimeError(f"{path}: upstream's 32 solver iterations did not move with the root API")
    for name in VIRTUAL_LINKS:
        mass = UsdPhysics.MassAPI(stage.GetPrimAtPath(f"/xlerobot/{name}")).GetMassAttr().Get()
        if mass is None or abs(mass - ASSUMED_VIRTUAL_LINK_MASS_KG) > 1e-9:  # authored as float32
            raise RuntimeError(f"{path}: {name} composes to {mass} kg, not {ASSUMED_VIRTUAL_LINK_MASS_KG}")
    self_collisions = stage.GetPrimAtPath("/xlerobot").GetAttribute("physxArticulation:enabledSelfCollisions")
    if not self_collisions or self_collisions.Get() is not False:
        raise RuntimeError(f"{path}: self-collisions compose as {self_collisions.Get()}, not off")
    selections = stage.GetPrimAtPath("/xlerobot").GetVariantSets()
    if selections.GetVariantSet("Physics").GetVariantSelection() != "PhysX":
        raise RuntimeError(f"{path}: upstream's Physics=PhysX variant selection was lost by the sublayer")
