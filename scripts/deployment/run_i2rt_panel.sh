#!/bin/sh
set -eu
: "${I2RT_RUNTIME:?Set I2RT_RUNTIME to the private station runtime directory}"
rua_runtime=$I2RT_RUNTIME
: "${I2RT_PANEL_CONFIG:?Set I2RT_PANEL_CONFIG to a private panel JSON file}"
rua_source=$(readlink -f "$rua_runtime/panel-current/source")
# Optional operator-managed shell file; otherwise inherit exported credentials.
if [ -n "${I2RT_MODEL_ENV_FILE:-}" ]; then
  case "$I2RT_MODEL_ENV_FILE" in
    /*) ;;
    *) echo "I2RT_MODEL_ENV_FILE must be an absolute private file path" >&2; exit 2 ;;
  esac
  [ -r "$I2RT_MODEL_ENV_FILE" ] || { echo "I2RT_MODEL_ENV_FILE is not readable" >&2; exit 2; }
  . "$I2RT_MODEL_ENV_FILE"
fi
export PYTHONPATH="$rua_source/scripts/deployment:$rua_source/src:$rua_source/tools/station_console:$rua_source/tools/viewer:$rua_source/tools/traj_store:$rua_source/tools/exp_runner"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
exec flock -n -F "$rua_runtime/config/station-owner.lock" \
  "$rua_runtime/.venv/bin/python" -m station_console.server \
  --config "$I2RT_PANEL_CONFIG" \
  --output "$rua_runtime/panel-sessions/$(date +%Y%m%d-%H%M%S)-$$" \
  --token-file "$rua_runtime/config/panel.token" "$@"
