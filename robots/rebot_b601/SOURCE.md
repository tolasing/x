# reBot B601 Isaac Sim asset

The B601-RS simulation asset is fetched from Seeed Studio's official
[`Seeed-Projects/reBot-Isaacsim`](https://github.com/Seeed-Projects/reBot-Isaacsim)
repository by `scripts/launch_rebot_b601.py` on first launch.

- Upstream revision: `c3ee253ca113ea3514da442684ef5d4894219374`
- Asset: `usd/reBot_B601_DM/reBot_B601_DM.usda`
- License: Apache-2.0 (see the upstream repository)

The fetched checkout is intentionally ignored because its USD asset bundle is
large. Delete `robots/rebot_b601/upstream/` to force a clean re-fetch.

## Teleoperation runtime notes

`scripts/rebot_gamepad_teleop.py` supplies the B601 position-drive
stiffness/damping at runtime because the upstream physics layer provides joint
limits and `maxForce` but omits those drive gains. Releasing the gamepad sticks
holds the current end-effector pose, and a 0.18 default axis deadzone filters
controller drift.

The current gamepad mapping is world-fixed rather than camera- or gripper-
relative: left-stick up/down is world X, left-stick right/left is world Y, and
the triggers are world Z. Consequently, movement can look swapped or reversed
from the viewport camera. Camera-relative/tool-frame control remains a planned
follow-up.
