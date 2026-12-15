#!/bin/sh
# Use the current panel source for the optional CLI entry while excluding concurrent panel ownership.
set -eu
: "${I2RT_RUNTIME:?Set I2RT_RUNTIME to the private station runtime directory}"
rua_runtime=$I2RT_RUNTIME
rua_cli="$rua_runtime/panel-current/source/scripts/deployment/run_i2rt_station.sh"
for rua_arg in "$@"; do
  if [ "$rua_arg" = --enable-hardware ]; then
    exec flock -n -F "$rua_runtime/config/station-owner.lock" "$rua_cli" "$@"
  fi
done
exec "$rua_cli" "$@"
