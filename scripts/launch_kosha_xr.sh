#!/usr/bin/env bash
# Kosha in the Quest over CloudXR, headless: CloudXR over the USB cable (adb reverse, coturn; it opens the client page
# on the headset and presses CONNECT), then scripts/kosha_xr_teleop.py on that runtime. Run inside the kosha container.
#   scripts/launch_kosha_xr.sh [--restart-cloudxr] [kosha_xr_teleop.py args: --world warehouse --record ...]
# CloudXR's EULA must have been accepted once (CLAUDE.md, "Live in the Quest"); this script never accepts it for you.
# Killing the sim mid-stream loses CloudXR's Vulkan device (XLeRobot's finding): restart both with --restart-cloudxr.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${HOME}/.cloudxr/run/cloudxr.env"
LOG="${CLOUDXR_LOG:-/tmp/kosha_cloudxr.log}"
CLOUDXR_CFG=/workspace/isaaclab/source/isaaclab_teleop/isaaclab_teleop/cloudxrjs-cloudxr.env
WAIT_S="${CLOUDXR_WAIT:-90}"

RESTART=0
PASS=()
for a in "$@"; do
  case "$a" in
    --restart-cloudxr) RESTART=1 ;;
    *) PASS+=("$a") ;;
  esac
done

running() { pgrep -f 'isaacteleop\.cloudxr' >/dev/null; }
stop_cloudxr() {
  pkill -f 'isaacteleop\.cloudxr' || true
  pkill -f 'isaacteleop\.cloudxr\.runtime' || true
  pkill -x turnserver || true
  sleep 2
}

[[ "$RESTART" == 1 ]] && stop_cloudxr
if running; then
  echo "[kosha_xr] CloudXR already running; reusing it (--restart-cloudxr to replace)" >&2
else
  adb devices | grep -qw device || { echo "[kosha_xr] no authorised Quest on adb (adb devices)" >&2; exit 1; }
  rm -f "$ENV_FILE"
  echo "[kosha_xr] starting CloudXR over USB, log $LOG" >&2
  isaacpy -m isaacteleop.cloudxr --setup-oob --usb-local --cloudxr-env-config "$CLOUDXR_CFG" >"$LOG" 2>&1 </dev/null &
fi

deadline=$(( SECONDS + WAIT_S ))
until [[ -f "$ENV_FILE" ]] && ss -ltn | grep -q ':49100 '; do
  if (( SECONDS > deadline )); then
    echo "[kosha_xr] CloudXR did not come up in ${WAIT_S}s; last lines of $LOG:" >&2
    tail -20 "$LOG" >&2
    grep -qi eula "$LOG" && echo "[kosha_xr] accept NVIDIA's CloudXR EULA once (CLAUDE.md, Live in the Quest)" >&2
    exit 1
  fi
  sleep 1
done
# shellcheck disable=SC1090
source "$ENV_FILE"
echo "[kosha_xr] CloudXR is up; starting the sim (the first start compiles shaders for a few minutes)" >&2
exec isaacpy "$HERE/kosha_xr_teleop.py" "${PASS[@]+"${PASS[@]}"}"
