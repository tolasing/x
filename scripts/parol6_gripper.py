#!/usr/bin/env python3
"""Run ``parol6.gripper`` -- graft the SSG-48 and report its measured jaw geometry.
A thin runner: the implementation lives in ``parol6/gripper.py``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from parol6.gripper import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
