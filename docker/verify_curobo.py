#!/usr/bin/env python3
"""Verify that cuRobo actually reached this image, and that it reached it intact.
Run with ``--build`` at build time (no GPU yet), no flag at runtime, or ``--torch-only`` before the expensive cuRobo compile."""

from __future__ import annotations

import argparse
import glob
import os
import sys

# Matches Dockerfile.curobo's torch install and CUDA toolkit. Kept here rather
# than passed in so a runtime check is self-contained.
EXPECTED_TORCH_CUDA = "12.8"


def _fail(message: str) -> None:
    print(f"FAIL: {message}", flush=True)


def _ok(message: str) -> None:
    print(f"OK:   {message}", flush=True)


def torch_installs() -> list[str]:
    """Every distinct torch on the image, resolved through symlinks.
    ``realpath`` is what makes this meaningful: two installs can look identical to a path search."""
    root = os.environ.get("ISAACSIM_ROOT_PATH", "/isaac-sim")
    found = glob.glob(os.path.join(root, "**", "torch", "version.py"), recursive=True)
    return sorted({os.path.realpath(path) for path in found})


def check_torch() -> list[str]:
    """One torch, built for the CUDA this image's toolkit matches.
    Two torches on one image is a silent failure: an ABI fault at the first plan, not at install time."""
    failures: list[str] = []
    try:
        import torch
    except Exception as exc:  # noqa: BLE001 - any import failure is the finding
        return [f"import torch raised {type(exc).__name__}: {exc}"]

    _ok(f"torch {torch.__version__} from {torch.__file__}")

    if torch.version.cuda != EXPECTED_TORCH_CUDA:
        failures.append(
            f"torch is built for CUDA {torch.version.cuda}, expected "
            f"{EXPECTED_TORCH_CUDA}. cuRobo's kernels are compiled against this "
            "torch and the toolkit in the image; a mismatch means an ABI fault "
            "at the first plan, not at import"
        )

    installs = torch_installs()
    for path in installs:
        print(f"      install: {path}", flush=True)
    if len(installs) > 1:
        failures.append(
            f"{len(installs)} distinct torch installs on this image. cuRobo would "
            "compile against one and Isaac Sim import the other. Either drop the "
            "extra, or point it at the one to keep with a symlink the way Isaac "
            "Lab's own image does"
        )
    elif installs:
        _ok(f"exactly one torch install on the image ({len(installs)})")
    return failures


def check_curobo() -> list[str]:
    """cuRobo imported, and its CUDA kernels were actually built."""
    failures: list[str] = []
    try:
        import curobo
    except Exception as exc:  # noqa: BLE001
        return [f"import curobo raised {type(exc).__name__}: {exc}"]

    version = getattr(curobo, "__version__", "unknown")
    _ok(f"curobo {version} from {curobo.__file__}")

    # An install that ran to completion without compiling anything leaves the
    # package importable and every plan broken. Count the built extensions.
    lib_dir = os.path.join(os.path.dirname(curobo.__file__), "curobolib")
    kernels = sorted(glob.glob(os.path.join(lib_dir, "*.so")))
    if not kernels:
        failures.append(
            f"no compiled CUDA kernels under {lib_dir} -- the pip install "
            "reported success but built nothing. Check that nvcc is on PATH and "
            "that CUDA_HOME/TORCH_CUDA_ARCH_LIST are set in the image"
        )
    else:
        _ok(f"{len(kernels)} compiled cuRobo kernels, e.g. {os.path.basename(kernels[0])}")

    # The planner entrypoints, imported explicitly. These pull in most of the
    # compiled surface, so an ABI fault surfaces here rather than mid-plan.
    try:
        from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        failures.append(f"importing MotionGen raised {type(exc).__name__}: {exc}")
    else:
        _ok("curobo.wrap.reacher.motion_gen imports (MotionGen, MotionGenConfig)")
    return failures


def check_device() -> list[str]:
    """Runtime only: a real GPU, and cuRobo can put a tensor on it."""
    failures: list[str] = []
    import torch

    if not torch.cuda.is_available():
        return [
            "torch.cuda.is_available() is False -- cuRobo is GPU-only. Check the "
            "container has the nvidia runtime and a visible device"
        ]

    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    _ok(f"GPU {name}, sm_{major}{minor}, {total_gb:.1f} GiB")

    # Outside the compiled architecture list, kernels still run via +PTX JIT --
    # slowly and silently, worth naming rather than discovering as a 40s first plan.
    arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST", "")
    if arch_list and f"{major}.{minor}" not in arch_list:
        print(
            f"WARN: device is sm_{major}{minor} but TORCH_CUDA_ARCH_LIST is "
            f"'{arch_list}'. Kernels will JIT from PTX on first use.",
            flush=True,
        )

    try:
        from curobo.types.base import TensorDeviceType

        tensor_args = TensorDeviceType()
        probe = tensor_args.to_device([0.0, 0.0, 0.0])
    except Exception as exc:  # noqa: BLE001
        failures.append(f"cuRobo TensorDeviceType failed: {type(exc).__name__}: {exc}")
    else:
        _ok(f"cuRobo tensor on {probe.device}")

    # A GPU OOM here is a crash, not a catchable exception -- Kit dies inside the
    # renderer. warmup() plus a rendering viewport is the tight case; say the budget out loud.
    if total_gb < 10.0:
        print(
            f"WARN: {total_gb:.1f} GiB of VRAM. MotionGen.warmup() alongside a "
            "rendering viewport is tight here -- prefer --headless --no-render "
            "first, and keep --trajopt-seeds / --collision-cache-* small.",
            flush=True,
        )
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build",
        action="store_true",
        help="skip the checks that need a live GPU (for use inside docker build)",
    )
    parser.add_argument(
        "--torch-only",
        action="store_true",
        help=(
            "check only torch, and do not require cuRobo. Run BEFORE the cuRobo "
            "compile: that compile is the expensive part of the image, and a wrong "
            "torch makes every minute of it wasted"
        ),
    )
    args = parser.parse_args()

    failures = check_torch()
    if not args.torch_only:
        failures += check_curobo()
    if not args.build and not args.torch_only and not failures:
        failures += check_device()

    if failures:
        print("", flush=True)
        for failure in failures:
            _fail(failure)
        print(f"\nFAIL: cuRobo verification -- {len(failures)} check(s) failed", flush=True)
        return 1

    scope = "torch" if args.torch_only else ("build-time" if args.build else "runtime")
    print(f"\nPASS: cuRobo {scope} verification", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
