#!/usr/bin/env bash
# One command for the XLeRobot seen from its own head in the Quest, through Isaac Sim's
# own XR: start the Isaac Teleop CloudXR runtime, wait for it, source its environment,
# then launch xlerobot_teleop.py --xr against it, in Isaac Sim's XR experience.
#
# Everything not consumed below is passed straight through to xlerobot_teleop.py, so
#
#     scripts/launch_xlerobot_xr.sh --home-scene --rooms Kitchen
#
# is the kitchen alone. --xr is added for you. In the headset, open the client URL
# printed below; --xr requests the XR display itself (the XR panel's Start, if not).
#
# **Why the wait loop exists.** CloudXR writes ~/.cloudxr/run/cloudxr.env and only
# later brings up the runtime socket it points at. Launching Isaac Sim in between
# gets a file that parses fine and a runtime that is not there yet, and the failure
# surfaces deep inside the OpenXR extension naming neither. So this waits for the
# SOCKET, not the file.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ISAAC_SIM_ROOT="${ISAAC_SIM_ROOT:-/isaac-sim}"
PYTHON_SH="${ISAAC_SIM_PYTHON:-${ISAAC_SIM_ROOT}/python.sh}"
ENV_FILE="${CLOUDXR_ENV:-${HOME}/.cloudxr/run/cloudxr.env}"
LOG="${CLOUDXR_LOG:-/tmp/xlerobot_cloudxr.log}"
CLIENT_URL="https://nvidia.github.io/IsaacCapture/client/release-1.0.x/"
WAIT_SECONDS="${CLOUDXR_WAIT:-90}"

KEEP=0
RESTART=0
PASSTHROUGH=()
CLOUDXR_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --keep-cloudxr)    KEEP=1 ;;
    --restart-cloudxr) RESTART=1 ;;
    # Routed to CloudXR, not to the teleop. Deliberately NOT set for you: it
    # accepts NVIDIA's CloudXR licence agreement, which is your decision to make.
    --accept-eula)     CLOUDXR_ARGS+=("$arg") ;;
    -h|--help)
      # Everything from line 2 up to the first non-comment line, so the header
      # and the help can never drift apart.
      awk 'NR>1 { if ($0 !~ /^#/) exit; sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"
      echo
      echo "Options handled here:"
      echo "  --restart-cloudxr   kill any running CloudXR and start a fresh one"
      echo "  --keep-cloudxr      leave CloudXR running when the teleop exits"
      echo "  --accept-eula       passed to CloudXR: accepts NVIDIA's licence"
      echo "                      non-interactively. Your decision; not set for you."
      echo "  everything else     passed through to xlerobot_teleop.py"
      exit 0 ;;
    *) PASSTHROUGH+=("$arg") ;;
  esac
done

cloudxr_running() {
  local proc pid cmdline
  for proc in /proc/[0-9]*; do
    pid="${proc##*/}"
    [[ "$pid" == "$$" ]] && continue
    [[ -r "$proc/cmdline" ]] || continue
    cmdline="$(tr '\0' ' ' < "$proc/cmdline" 2>/dev/null || true)"
    [[ "$cmdline" == *isaacteleop.cloudxr* ]] && return 0
  done
  return 1
}

report_cloudxr_failure() {
  # The server writes through a pipe and can still be flushing as it dies, so give
  # it a moment before reading -- otherwise the one line that says WHY is missing
  # and the report is just "it exited".
  sleep 1
  echo "[xlerobot_xr] ERROR: $1. Last lines of $LOG:" >&2
  tail -30 "$LOG" >&2 || true
  if grep -qi "EULA" "$LOG" 2>/dev/null; then
    echo >&2
    echo "[xlerobot_xr] CloudXR is refusing to start because its LICENCE has not been" >&2
    echo "[xlerobot_xr] accepted. Read it, and if you agree, re-run with:" >&2
    echo >&2
    echo "    scripts/launch_xlerobot_xr.sh --accept-eula ${PASSTHROUGH[*]-}" >&2
    echo >&2
    echo "[xlerobot_xr] That flag is passed to CloudXR and accepts NVIDIA's agreement." >&2
    echo "[xlerobot_xr] It is deliberately not set for you." >&2
  fi
  exit 1
}

STARTED_BY_US=0
cleanup() {
  if [[ "$STARTED_BY_US" == 1 && "$KEEP" == 0 ]]; then
    echo "[xlerobot_xr] stopping the CloudXR server we started" >&2
    "$HERE/launch_cloudxr.sh" --stop >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

if [[ "$RESTART" == 1 ]]; then
  "$HERE/launch_cloudxr.sh" --stop >/dev/null 2>&1 || true
fi

if cloudxr_running; then
  echo "[xlerobot_xr] CloudXR is already running; reusing it (--restart-cloudxr to replace)" >&2
else
  # A stale env file is worse than none: it parses, and points at a runtime that
  # died with the last session. Remove it so the wait below cannot succeed on it.
  rm -f "$ENV_FILE"
  echo "[xlerobot_xr] starting CloudXR, logging to $LOG" >&2
  "$HERE/launch_cloudxr.sh" "${CLOUDXR_ARGS[@]+"${CLOUDXR_ARGS[@]}"}" >"$LOG" 2>&1 &
  # By PID, not by name: until launch_cloudxr.sh exec()s into Python, no process is named
  # isaacteleop.cloudxr, and a name scan in that window read a starting server as dead and killed it.
  CLOUDXR_PID=$!
  STARTED_BY_US=1
fi

echo "[xlerobot_xr] Quest client: $CLIENT_URL" >&2
echo "[xlerobot_xr] in the client: Immersive Mode=VR, Device Profile=your Quest, Reference Space=local-floor, XR Offset X/Y/Z=0; then Connect" >&2

# Wait for the runtime SOCKET, which is what Isaac Sim actually needs.
deadline=$(( SECONDS + WAIT_SECONDS ))
socket=""
while (( SECONDS < deadline )); do
  if [[ -f "$ENV_FILE" ]]; then
    runtime_dir="$(sed -n 's/^export NV_CXR_RUNTIME_DIR=//p' "$ENV_FILE" | tr -d '"'"'"'' | tail -1)"
    if [[ -n "$runtime_dir" && -e "$runtime_dir/ipc_cloudxr" ]]; then
      socket="$runtime_dir/ipc_cloudxr"
      break
    fi
  fi
  if [[ "$STARTED_BY_US" == 1 ]] && ! kill -0 "$CLOUDXR_PID" 2>/dev/null; then
    report_cloudxr_failure "the CloudXR server exited"
  fi
  sleep 1
done

if [[ -z "$socket" ]]; then
  echo "[xlerobot_xr] Expected the socket under NV_CXR_RUNTIME_DIR from $ENV_FILE." >&2
  echo "[xlerobot_xr] Raise the wait with CLOUDXR_WAIT=180 if the host is just slow." >&2
  report_cloudxr_failure "CloudXR's runtime socket did not appear within ${WAIT_SECONDS}s"
fi
echo "[xlerobot_xr] CloudXR runtime is up: $socket" >&2

# Sourced HERE, before Kit starts: XR_RUNTIME_JSON in it is what points Isaac Sim's
# OpenXR session at CloudXR, and the teleop extension never sets it itself.
# shellcheck disable=SC1090
source "$ENV_FILE"
exec "$PYTHON_SH" "$HERE/xlerobot_teleop.py" --xr "${PASSTHROUGH[@]+"${PASSTHROUGH[@]}"}"
