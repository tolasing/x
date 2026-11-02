#!/usr/bin/env bash
set -euo pipefail

# Isaac Sim 6.0.1 ships a malformed CloudXR libPoco.so in the teleop wheel.
# Prefer the valid copy shipped by the WebRTC extension and preload it before
# Python starts.  This also repairs the launch automatically if an Isaac Sim
# update restores the malformed wheel copy.
ISAAC_SIM_ROOT="${ISAAC_SIM_ROOT:-/isaac-sim}"
PYTHON_SH="${ISAAC_SIM_PYTHON:-${ISAAC_SIM_ROOT}/python.sh}"
CLOUDXR_NATIVE="${ISAAC_SIM_ROOT}/exts/isaacsim.replicator.teleop/pip_prebundle/isaacteleop/cloudxr/native"
CLIENT_URL="https://nvidia.github.io/IsaacCapture/client/release-1.0.x/"
CLIENT_HINT="Immersive Mode=VR; Device Profile=your Quest; Reference Space=local-floor; XR Offset X/Y/Z=0"

RESTART=0
STOP=0
PASSTHROUGH_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --restart) RESTART=1 ;;
    --stop) STOP=1 ;;
    *) PASSTHROUGH_ARGS+=("$arg") ;;
  esac
done

cloudxr_pids() {
  # Read /proc directly so the search command itself cannot match the module
  # name and be mistaken for a CloudXR process.
  local proc pid cmdline
  for proc in /proc/[0-9]*; do
    pid="${proc##*/}"
    [[ "$pid" == "$$" ]] && continue
    [[ -r "$proc/cmdline" ]] || continue
    cmdline="$(tr '\0' ' ' < "$proc/cmdline" 2>/dev/null || true)"
    [[ "$cmdline" == *isaacteleop.cloudxr* ]] && echo "$pid"
  done
}

stop_cloudxr() {
  local pids pid
  pids="$(cloudxr_pids || true)"
  if [[ -z "$pids" ]]; then
    echo "[cloudxr] no running CloudXR process found" >&2
    return 0
  fi
  echo "[cloudxr] stopping CloudXR PIDs: ${pids//$'\n'/ }" >&2
  kill -TERM $pids 2>/dev/null || true
  for _ in {1..10}; do
    sleep 1
    [[ -z "$(cloudxr_pids || true)" ]] && return 0
  done
  pids="$(cloudxr_pids || true)"
  [[ -z "$pids" ]] || kill -KILL $pids 2>/dev/null || true
}

if [[ "$STOP" == 1 ]]; then
  stop_cloudxr
  exit 0
fi

existing_pids="$(cloudxr_pids || true)"
if [[ -n "$existing_pids" ]]; then
  if [[ "$RESTART" == 1 ]]; then
    stop_cloudxr
  else
    echo "[cloudxr] already running (PIDs: ${existing_pids//$'\n'/ })" >&2
    echo "[cloudxr] use --restart to replace it, or --stop to shut it down" >&2
    echo "[cloudxr] Quest client (runtime-matched): $CLIENT_URL" >&2
    echo "[cloudxr] Before Connect select: $CLIENT_HINT" >&2
    exit 0
  fi
fi

if [[ ! -x "$PYTHON_SH" ]]; then
  echo "Isaac Sim launcher not found: $PYTHON_SH" >&2
  exit 1
fi

POCO="${ISAAC_SIM_POCO:-}"
if [[ -z "$POCO" ]]; then
  # The WebRTC extension carries the same ABI-compatible Poco build with
  # valid ELF page alignment.  Pick the first copy outside the CloudXR wheel.
  for candidate in "$ISAAC_SIM_ROOT"/extscache/*/bin/libPoco.so; do
    if [[ -f "$candidate" ]]; then
      POCO="$candidate"
      break
    fi
  done
fi

if [[ -n "$POCO" && -f "$POCO" ]]; then
  POCO_DIR="$(dirname "$POCO")"
  export LD_LIBRARY_PATH="$POCO_DIR:${CLOUDXR_NATIVE}:${LD_LIBRARY_PATH:-}"
  export LD_PRELOAD="${LD_PRELOAD:+${LD_PRELOAD}:}$POCO"
  echo "[cloudxr] using valid libPoco.so: $POCO" >&2
else
  echo "[cloudxr] warning: no replacement libPoco.so found; using Isaac Sim default" >&2
fi

# isaacteleop[cloudxr] needs websockets >= 14; Kit's pip_prebundle carries 12.0 and wins on
# python.sh's path. Install the pinned one into a CloudXR-only directory and put it first for
# this process alone, so Kit and XLeVR keep the websockets they were built against.
CLOUDXR_PYDEPS="${CLOUDXR_PYDEPS:-${HOME}/.cloudxr/pydeps}"
CLOUDXR_WEBSOCKETS="websockets==15.0.1"
if [[ ! -f "$CLOUDXR_PYDEPS/websockets/__init__.py" ]]; then
  echo "[cloudxr] installing $CLOUDXR_WEBSOCKETS into $CLOUDXR_PYDEPS" >&2
  "$PYTHON_SH" -m pip install -q --no-deps --target "$CLOUDXR_PYDEPS" "$CLOUDXR_WEBSOCKETS" >&2
fi
export PYTHONPATH="$CLOUDXR_PYDEPS${PYTHONPATH:+:$PYTHONPATH}"

echo "[cloudxr] Quest client (runtime-matched): $CLIENT_URL" >&2
echo "[cloudxr] Before Connect select: $CLIENT_HINT" >&2

exec "$PYTHON_SH" -m isaacteleop.cloudxr "${PASSTHROUGH_ARGS[@]}"
