"""The PAROL6 work cell: an arm on a driven rail at a kitchen counter.

Everything in here is a **library** -- scene builders, config dataclasses, the
control law, pure math. Nothing here builds a ``SimulationApp`` at import scope,
so every module is importable from pytest and from a plain interpreter; the
Isaac Sim imports that do exist are function-local for exactly that reason.

The things you *run* live in ``scripts/`` and import from here.

Module layout, roughly outside-in:

    asset, robot, gripper   fetch the pinned upstream and derive the URDF/USD
    rail, kitchen_scene     the rail hardware, the counter and the sink
    scene                   standing the arm in front of them; the work zone
    kitchen_spill, sponge   the PBD puddle, the crumbs, and the sponge
    gamepad, teleop_math    the control law and its pure math
    autonomy, record        scripted waypoints, and demonstration recording
    probe                   kinematics and sweeps; owns SINGULARITY_FLOOR
    arm_ik                  PinocchioArmIK -- the solver every path uses
    gamepad_ik, gamepad_input, stl_normals
                            shared utilities, none PAROL6-specific

Import as ``from parol6.robot import ...``. Nothing is re-exported here on
purpose: a module that has to be named to be used is a module whose dependency
is visible in the import line.
"""
