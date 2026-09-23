#!/usr/bin/env python3
"""Run ``parol6.probe`` -- kinematic feasibility sweeps, with no Isaac Sim.
A thin runner: the implementation lives in ``parol6/probe.py``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from parol6.probe import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
