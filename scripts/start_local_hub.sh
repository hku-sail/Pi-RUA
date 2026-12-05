#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMUX_SOCKET="${HUB_TMUX_SOCKET:-robot-hub}"
LOG_DIR="${HUB_LOG_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/robot_gpt_local_hub}"

HUB_HOST="${HUB_HOST:-127.0.0.1}"
HUB_PORT="${HUB_PORT:-8800}"
WATCH_ROOT="${HUB_WATCH_ROOT:-$REPO_ROOT/work_dirs}"
AUTH_MODE="${HUB_AUTH:-0}"
AUTH_DIR="${HUB_AUTH_DIR:-}"
READONLY_MODE="${HUB_READONLY:-0}"

if [ -n "${HUB_PYTHON_BIN:-}" ]; then
  PYTHON_BIN="$HUB_PYTHON_BIN"
elif [ -x "$REPO_ROOT/.venvs/libero-local/planner/bin/python" ]; then
  PYTHON_BIN="$REPO_ROOT/.venvs/libero-local/planner/bin/python"
else
  PYTHON_BIN="$(command -v python3)"
fi

mkdir -p "$LOG_DIR"
chmod 700 "$LOG_DIR" 2>/dev/null || true

format_url_host() {
  local h="$1"
  if [ "$h" = "0.0.0.0" ] || [ "$h" = "::" ]; then
    h="127.0.0.1"
  fi
  if [[ "$h" == *:* ]] && [[ "$h" != \[*\] ]]; then
    echo "[$h]"
  else
    echo "$h"
  fi
}

is_loopback_host() {
  case "$1" in
    127.0.0.1|::1|localhost) return 0 ;;
    *) return 1 ;;
  esac
}

has_session() {
  tmux -L "$TMUX_SOCKET" has-session -t "$1" 2>/dev/null
}

wait_http() {
  local url="$1"
  local label="$2"
  local attempts="${3:-60}"
  local ok_codes="${4:-200}"
  for _ in $(seq 1 "$attempts"); do
    if ! has_session hub-viewer; then
      echo "[ERROR] $label exited before becoming ready. Recent log output:" >&2
      tail -n 20 "$LOG_DIR/viewer.log" 2>/dev/null >&2 || true
      return 1
    fi
    local code
    code="$(curl -s --noproxy '*' --max-time 2 -o /dev/null -w '%{http_code}' "$url" 2>/dev/null || true)"
    case ",$ok_codes," in
      *",$code,"*) return 0 ;;
    esac
    sleep 0.25
  done
  echo "[ERROR] $label did not become ready at $url. Recent log output:" >&2
  tail -n 20 "$LOG_DIR/viewer.log" 2>/dev/null >&2 || true
  return 1
}

cmd_stop() {
  for s in hub-viewer hub-gateway hub-trace hub-dashboard; do
    if has_session "$s"; then
      tmux -L "$TMUX_SOCKET" kill-session -t "$s" 2>/dev/null || true
      echo "Stopped $s"
    fi
  done
}

cmd_start() {
  local auth_enabled=0
  if [ "$AUTH_MODE" = "1" ] || [ "$AUTH_MODE" = "true" ]; then
    auth_enabled=1
  fi
  if [ "$auth_enabled" -eq 0 ] && ! is_loopback_host "$HUB_HOST"; then
    echo "[ERROR] Refusing to bind non-loopback host '$HUB_HOST' without HUB_AUTH=1." >&2
    return 1
  fi

  local extra_args=()
  if [ "$WATCH_ROOT" != "$REPO_ROOT/work_dirs" ]; then
    extra_args+=(--watch-root "$WATCH_ROOT")
  fi
  if [ "$READONLY_MODE" = "1" ] || [ "$READONLY_MODE" = "true" ]; then
    extra_args+=(--readonly)
  fi
  local probe_codes="200"
  if [ "$auth_enabled" -eq 1 ]; then
    extra_args+=(--auth)
    if [ -n "$AUTH_DIR" ]; then
      extra_args+=(--auth-dir "$AUTH_DIR")
    fi
    probe_codes="403"
  fi

  local extra_quoted=""
  for arg in "${extra_args[@]}"; do
    extra_quoted+=" $(printf '%q' "$arg")"
  done

  if ! has_session hub-viewer; then
    (umask 077 && : >> "$LOG_DIR/viewer.log")
    chmod 600 "$LOG_DIR/viewer.log" 2>/dev/null || true
    local py_path="$REPO_ROOT/tools/viewer:$REPO_ROOT/tools/traj_store:$REPO_ROOT/tools/exp_runner:$REPO_ROOT/src"
    tmux -L "$TMUX_SOCKET" new-session -d -s hub-viewer \
      "umask 077 && cd $(printf '%q' "$REPO_ROOT") && PYTHONPATH=$(printf '%q' "$py_path") exec $(printf '%q' "$PYTHON_BIN") -m viewer --workspace $(printf '%q' "$REPO_ROOT")${extra_quoted} --host $(printf '%q' "$HUB_HOST") --port $(printf '%q' "$HUB_PORT") >>$(printf '%q' "$LOG_DIR/viewer.log") 2>&1"
  fi

  local url_host
  url_host="$(format_url_host "$HUB_HOST")"
  wait_http "http://${url_host}:${HUB_PORT}/api/health" "Unified Pi-RUA Viewer" 60 "$probe_codes"
  cmd_status
}

cmd_status() {
  local url_host
  url_host="$(format_url_host "$HUB_HOST")"
  echo "=== Pi-RUA Unified Local Hub ==="
  echo "Dashboard Hub : http://${url_host}:${HUB_PORT}/"
  echo "Trace Viewer  : http://${url_host}:${HUB_PORT}/trace#/runs"
  echo "Compare View  : http://${url_host}:${HUB_PORT}/trace#/compare"
  echo "Watch Root    : ${WATCH_ROOT}"
  echo "Logs          : ${LOG_DIR}/viewer.log"
  echo "--- tmux sessions (-L ${TMUX_SOCKET}) ---"
  tmux -L "$TMUX_SOCKET" ls 2>/dev/null || echo "(no active sessions)"
  echo "--- health ---"
  if [ "$AUTH_MODE" = "1" ] || [ "$AUTH_MODE" = "true" ]; then
    echo "Auth enabled (see ${LOG_DIR}/viewer.log for /open/<key> links)"
  else
    curl -fsS --noproxy '*' --max-time 3 "http://${url_host}:${HUB_PORT}/api/health" 2>/dev/null || echo "viewer unreachable"
    echo ""
  fi
}

cmd_logs() {
  tail -n "${1:-40}" "$LOG_DIR/viewer.log" 2>/dev/null || true
}

case "${1:-start}" in
  start) cmd_start ;;
  stop) cmd_stop ;;
  restart) cmd_stop; sleep 0.3; cmd_start ;;
  status) cmd_status ;;
  logs) cmd_logs "${2:-40}" ;;
  *)
    echo "Usage: $0 {start|stop|restart|status|logs [N]}" >&2
    exit 1
    ;;
esac
