#!/usr/bin/env python3
"""Run ``parol6.robot`` -- repair the upstream URDF and report what changed.
A thin runner: the implementation lives in ``parol6/robot.py``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from parol6.robot import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
