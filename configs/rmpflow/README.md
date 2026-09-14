# RMPflow config (deferred)

`../curobo/` is the motion-generation path on this branch: NVlabs cuRobo, pinned
in `../../docker/.env.curobo` and installed by the `x-curobo` Docker profile,
with `parol6.yml` and the generated `parol6_spheres.yml` configuring it for the
rail-mounted PAROL6. `../../scripts/parol6_curobo.py` is the entrypoint.

An RMPflow config would need its own Lula robot description (XRDF) generation
step, which is a materially bigger and less certain effort than the cuRobo
scaffolding beside it. Deferred until there is a concrete need for RMPflow
specifically — e.g. reactive obstacle avoidance between plans, which cuRobo's
`plan_single` does not cover.

Note that Isaac Sim 6.0.1 moved the goalposts here: Lula is deprecated (it lives
under `/isaac-sim/extsDeprecated/`), and `isaacsim.robot_motion.cumotion` ships
prebuilt and enabled in its place, with `isaacsim.robot_setup.xrdf_editor` as the
GUI for authoring the XRDF. So if this is ever picked up, cuMotion rather than
Lula/RMPflow is the thing to evaluate — it needs no Docker work at all and
auto-generates collision spheres. It was weighed against cuRobo for this branch
and not taken: it is closed-source, NVIDIA-proprietary, and a different API from
the one the sibling `isaac-cobot` project's code is written against.
