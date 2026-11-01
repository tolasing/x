# XLeRobot description and XLeVR

XLeRobot is Vector Wang's dual-arm mobile home robot: two SO-100/101 arms and a
two-servo head on an IKEA Råskog cart. It is fetched from
[`Vector-Wangel/XLeRobot`](https://github.com/Vector-Wangel/XLeRobot) by
`scripts/xlerobot_asset.py` on first use.

- Upstream revision: `b017b5e6354bd9f61f4247a920c72622ca0aade0` (`main`, pushed 2026-10-06)
- License: **Apache-2.0**. XLeVR has its own **MIT** licence (Emil Rofors, from telegrip).
- Checked out: `simulation/Isaac_sim/` and `XLeVR/` only, with a blobless clone. The
  other ~675 MB (docs, CAD, web_control) are never downloaded.

## What is used

`simulation/Isaac_sim/xlerobot.zip`, sha256
`95e97aa34aa1bb21e7f52b9f263010b716bb6d87d458717cc227d9c6b239b9aa` (3.4 MB, last
changed upstream 2025-10-14, "Isaac Update"). It is unpacked to `usd/` and holds:

- `xlerobot/xlerobot.usd`: Isaac Sim 5.x URDF-importer layout, with `Physics` and
  `Sensor` variant sets over `configuration/xlerobot_{base,physics,sensor}.usd`.
  The sensor layer is empty, so there are no cameras.
- `xlerobot.urdf`: byte-identical to `simulation/Maniskill/assets/xlerobot/xlerobot.urdf`.
- `meshes/`: STL, with `.convex.stl` hulls.

`XLeVR/` is used as-is: `xlevr/` (the websocket server and `ControlGoal`) and `web-ui/`.
Its `vr_monitor.py` is **not** used. It hardcodes `/home/vec/...`, `os.chdir`s, and
loads certs relative to the working directory. Its committed `cert.pem`/`key.pem`
are **never** used either, because that private key is public. `xlerobot/vr.py` makes
a local cert in `certs/`.

## What is not upstream's

`derived/xlerobot.usda` sublayers the upstream USD untouched and adds the two
repairs listed in `xlerobot/robot.py`. Both were measured as FAILs of
`xlerobot_sim_check.py --as-delivered` before they were written.

Delete `upstream/` and `usd/` to force a clean re-fetch. `derived/` is rewritten
on every run.
