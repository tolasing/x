#!/usr/bin/env python3
"""Run ``parol6.gripper`` -- graft the SSG-48 and report its measured jaw geometry.

A runner, not an implementation. Everything this does lives in
``parol6/gripper.py``, which is a library first: the modules that import it
never want its command line. This file exists so the module stays runnable from
the repo root the way every other entrypoint is, and so ``scripts/`` lists what
can be run rather than what can be imported.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from parol6.gripper import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
