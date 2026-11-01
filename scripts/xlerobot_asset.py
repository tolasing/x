#!/usr/bin/env python3
"""Run ``xlerobot.asset`` -- fetch the pinned XLeRobot upstream and unpack its Isaac Sim zip.
A thin runner: the implementation lives in ``xlerobot/asset.py``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from xlerobot.asset import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
