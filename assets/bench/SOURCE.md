# Bench work table

`packing_table/` holds NVIDIA's Isaac Sim 6.0 SimReady **heavy-duty packing
table** prop, fetched on first launch by `scripts/bench_scene.py`'s
`ensure_table_asset()` — the same fetch-once-and-cache pattern
`scripts/launch_rebot_b601.py` uses for the B601 itself.

- **Upstream directory**:
  `https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Props/PackingTable/props/SM_HeavyDutyPackingTable_C02_01/`
- **Files fetched**: `SM_HeavyDutyPackingTable_C02_01.usd` (8.2 MB) plus the four
  `materials/*.mdl` files it references. `OmniPBR.mdl` and friends resolve from
  Isaac Sim's own MDL search paths and are deliberately not fetched.
- **License**: NVIDIA Omniverse License Agreement (content-pack terms), not open
  source — https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html

## Why the bare prop, not `packing_table.usd`

The dressed `packing_table.usd` one directory up is the asset `mefron.usd`
payloads, and it is the wrong entry point here:

- It is 14 MB and pulls **80 MB** of dependencies, ~55 MB of which are
  decorative crates and corrugated boxes sitting on the table's *lower shelf*.
- Fifteen of those dependencies — every corrugated-box texture — **404 upstream**,
  so the boxes render untextured however you fetch them.
- It carries `container_h20`, a **free rigid body sitting on the work surface**
  and occupying 0.73 m × 0.49 m of it, which is exactly where the robot and the
  cable go.

The bare prop has none of that. What it also has none of, and what
`bench_scene.py` therefore supplies itself:

- **Units.** The prop is authored in centimetres (`metersPerUnit = 0.01`). The
  dressed parent converts it with `xformOp:scale = (0.01, 0.01, 0.01)`;
  `TABLE_UNIT_SCALE` restates that.
- **Colliders.** The prop has *zero* physics APIs on any of its 15 prims. The
  dressed parent authors `physics:collisionEnabled` plus a bare
  `physics:approximation = "boundingCube"` custom token on the referencing prim —
  the same unschematized-attribute pattern CLAUDE.md records for
  `Coffee_Mug_A01`, where PhysX silently never read it. `build_work_table()`
  applies `UsdPhysics.MeshCollisionAPI` properly instead.

## Measured

Off the composed stage, with `UsdGeom.BBoxCache` and confirmed by fifteen probe
cubes dropped across the surface (all settled to the same value to five
decimals):

| quantity | value |
|---|---|
| length | 2.4736 m |
| depth | 0.7620 m |
| work-surface Z | **0.99405 m** |

The scene rotates the table 90° about Z so its long axis runs along world **Y**,
which is the axis the derived URDF's `rail_joint` slides on.

## Not committed to git

`packing_table/` is gitignored — it is a vendor-origin binary with no
redistribution terms of its own. Delete the directory to force a clean refetch,
or fetch it manually:

```bash
B="https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Props/PackingTable/props/SM_HeavyDutyPackingTable_C02_01"
mkdir -p assets/bench/packing_table/materials
curl -fL -o assets/bench/packing_table/SM_HeavyDutyPackingTable_C02_01.usd "$B/SM_HeavyDutyPackingTable_C02_01.usd"
for m in Metal_Glossy_A MetalPainted_White_Glossy_A Wood_Laminate_Gray_A Wood_Pressed_A; do
  curl -fL -o "assets/bench/packing_table/materials/$m.mdl" "$B/materials/$m.mdl"
done
```
