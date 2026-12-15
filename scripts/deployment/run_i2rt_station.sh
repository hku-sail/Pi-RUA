#!/bin/sh
# Default: software preflight only. --enable-hardware explicitly enables both arms.
set -eu
: "${I2RT_RUNTIME:?Set I2RT_RUNTIME to the private station runtime directory}"
rua_runtime=$I2RT_RUNTIME
: "${I2RT_PEAR_PYTHON:?Set I2RT_PEAR_PYTHON to the PEAR Python executable}"
: "${I2RT_CONTROLLER_CONFIG:?Set I2RT_CONTROLLER_CONFIG to the private frozen controller config}"
: "${I2RT_STATION_CONFIG:?Set I2RT_STATION_CONFIG to the private geometry config}"
: "${I2RT_TASK_FILE:?Set I2RT_TASK_FILE to the task description file}"
rua_release=$(readlink -f "$rua_runtime/panel-current")
# Optional operator-managed shell file; otherwise inherit exported credentials.
if [ -n "${I2RT_MODEL_ENV_FILE:-}" ]; then
  case "$I2RT_MODEL_ENV_FILE" in
    /*) ;;
    *) echo "I2RT_MODEL_ENV_FILE must be an absolute private file path" >&2; exit 2 ;;
  esac
  [ -r "$I2RT_MODEL_ENV_FILE" ] || { echo "I2RT_MODEL_ENV_FILE is not readable" >&2; exit 2; }
  . "$I2RT_MODEL_ENV_FILE"
fi
exec "$rua_release/python" "$rua_release/source/scripts/deployment/i2rt_station.py" \
  --runtime "$rua_runtime" \
  --release "$rua_release/source" \
  --pear-python "$I2RT_PEAR_PYTHON" \
  --controller-config "$I2RT_CONTROLLER_CONFIG" \
  --station-config "$I2RT_STATION_CONFIG" \
  --task-file "$I2RT_TASK_FILE" \
  --output "$rua_runtime/runs/debug/$(date +%Y%m%d-%H%M%S)-i2rt" \
  "$@"
