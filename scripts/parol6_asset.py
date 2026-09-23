#!/usr/bin/env python3
"""Run ``parol6.asset`` -- fetch the pinned upstream PAROL6 description.
A thin runner: the implementation lives in ``parol6/asset.py``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from parol6.asset import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
