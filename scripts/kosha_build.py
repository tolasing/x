"""Build Kosha's URDF and USD (kosha/robot.py, kosha/usd.py), then read the USD back.

    isaacpy scripts/kosha_build.py

Run it after pulling and after any change to kosha/robot.py or kosha/usd.py: every other script loads the USD
named in robots/kosha/derived/usd/usd_path.txt.
"""

import argparse
import os
import sys
import traceback

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
add_launcher_args(parser)
args = parser.parse_args()
args.require_kit = True  # the PhysX USD the sim runs on
args.physics = "isaacsim_physx"

from isaaclab.physics import PhysicsCfg  # noqa: E402


def main() -> int:
    from kosha.usd import build_usd

    with launch_simulation(cfg=PhysicsCfg(), launcher_args=args):
        print(f"USD: {build_usd()}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
