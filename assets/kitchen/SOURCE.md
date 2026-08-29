# NVIDIA kitchen counter with sink

`counter_with_sink.usda` combines two NVIDIA Isaac Sim 6.0 SimReady assets:

- `counter_a01/`: `Kitchen/Counters/Counter_A01/sm_fixture_counter_a01_01.usd`
- `sink_basin_a01/`: `Kitchen/Fixtures/Sink_Basin_A01/sm_fixture_sink_basin_a01_01.usd`

Source root:
`https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/SimReady/Residential/Kitchen/`

The sink translation is derived from the countertop opening boundary and the
composed asset bounds. The sink is centered at `X=-0.01655`, `Y=-0.3048`, with
its rim aligned to the countertop at `Z=0.9271` meters.

The downloaded bundles retain their original NVIDIA license files when those
files are present in the source distribution.

## Counter props

The bowl and onion are payload references in `kitchen_scene.usd` itself, resolved
from the same source root at scene-open time (so opening the scene needs network
access to that bucket):

- `Dishware/Bowl_H01/sm_kitchenware_bowl_h01_01.usd`
- `Food/Vegetables/Onion_A01/sm_food_produce_onion_a01_01.usd`

`scripts/kitchen_props.py` adds two more at runtime, from the same root:

- `Dishware/Coffee_Mug_A01/sm_rc_dishware_mug_coffee_a01.usd`, referenced twice and
  retinted red and brown.

**Why this asset and not a `Coffee_Cup_*`.** All fifteen `Coffee_Cup_*` assets in
`Dishware/` are branded *disposable paper takeaway cups with lids* -- their own
`wikidata curated_path` reads `disposable_cup/paper_cup` -- and `Coffee_Cup_F01`
authors its lid as a second, separate rigid body. `Coffee_Mug_A01` is the only
genuine ceramic mug in the bucket (`mug/coffee_mug`, one rigid body). It ships
purple, so a retint was needed regardless of which colours were wanted.

**Two defects in `Coffee_Mug_A01` worth knowing before re-vendoring it.** Both are
worked around in `rebot_vr_teleop._finalize_kitchen_props()`, and neither is present
on the bowl or the onion:

- its collision mesh asks for SDF collision via `custom token
  physics:approximation = "sdf"` but never applies
  `PhysicsMeshCollisionAPI`/`PhysxSDFMeshCollisionAPI`, so PhysX ignores it, rejects
  a triangle mesh on a dynamic body and falls back to a convex hull -- a mug with no
  interior and no handle gap;
- like every SimReady prop here, it binds its authored physics material to the
  *visual* purpose only, so its friction never reaches PhysX unbidden.

The steel thalis are not vendored at all: they are generated procedurally by
`scripts/kitchen_props.py`, because no physics-ready Indian thali exists in any
simulation asset library.
