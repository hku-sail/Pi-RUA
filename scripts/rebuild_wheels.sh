#!/usr/bin/env bash
# Offline rebuild of workspace wheels (src/*).
# Default mode publishes a new immutable Thin Overlay Venv and atomically updates LATEST
# without mutating any base venv (.venvs/*). Pass --inplace for legacy in-place reinstall.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODE="overlay"
RUN_TESTS=0
ALLOW_LEGACY_BASE=0
OVERLAY_ROOT_ARG=""
PLANNER_BASE_ARG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --inplace)
      MODE="inplace"
      shift
      ;;
    --overlay)
      MODE="overlay"
      shift
      ;;
    --test)
      RUN_TESTS=1
      shift
      ;;
    --allow-legacy-base)
      ALLOW_LEGACY_BASE=1
      shift
      ;;
    --overlay-root)
      OVERLAY_ROOT_ARG="${2:?--overlay-root requires a path}"
      shift 2
      ;;
    --planner-base-python)
      PLANNER_BASE_ARG="${2:?--planner-base-python requires a path}"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 [--overlay|--inplace] [--test] [--allow-legacy-base] [--overlay-root DIR] [--planner-base-python PY]"
      exit 0
      ;;
    *)
      echo "[rebuild] ERROR: Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

read_yaml_scalar() {
  local key="$1"
  local file="$2"
  [[ -f "$file" ]] || return 0
  awk -v k="$key" '
    /^[[:space:]]*#/ { next }
    {
      line = $0
      sub(/[[:space:]]+#.*$/, "", line)
      if (match(line, "^" k ":[[:space:]]*(.*)$")) {
        val = substr(line, length(k) + 2)
        gsub(/^[[:space:]]+|[[:space:]]+$/, "", val)
        gsub(/^["'\'']|["'\'']$/, "", val)
        print val
        exit
      }
    }
  ' "$file"
}

expand_path() {
  local raw="$1"
  if [[ "$raw" == "~/"* ]]; then
    printf '%s\n' "$HOME/${raw#"~/"}"
  elif [[ "$raw" == "~" ]]; then
    printf '%s\n' "$HOME"
  elif [[ "$raw" == /* ]]; then
    printf '%s\n' "$raw"
  else
    printf '%s\n' "$ROOT/$raw"
  fi
}

if [[ -f "$ROOT/configs/runtime.local.yaml" ]]; then
  CFG_FILE="$ROOT/configs/runtime.local.yaml"
else
  CFG_FILE="$ROOT/configs/runtime.example.yaml"
fi
PLANNER_REL="$(read_yaml_scalar "planner_python" "$CFG_FILE")"
PLANNER_REL="${PLANNER_REL:-.venvs/libero-local/planner/bin/python}"
if [[ -n "$PLANNER_BASE_ARG" ]]; then
  PLANNER_PY="$(expand_path "$PLANNER_BASE_ARG")"
elif [[ -n "${PLANNER_BASE_PY:-}" ]]; then
  PLANNER_PY="$(expand_path "$PLANNER_BASE_PY")"
else
  PLANNER_PY="$(expand_path "$PLANNER_REL")"
fi

NATIVE_PY="$ROOT/.venvs/libero-local/native/bin/python"
UV_BIN="$(command -v uv || echo "$HOME/.local/bin/uv")"

OVERLAY_ROOT_CFG="$(read_yaml_scalar "overlay_root" "$CFG_FILE")"
OVERLAY_ROOT="$(expand_path "${OVERLAY_ROOT_ARG:-${ROBOT_GPT_OVERLAY_ROOT:-${OVERLAY_ROOT_CFG:-.runtime-cache/overlays}}}")"

if [[ ! -x "$PLANNER_PY" ]]; then
  echo "[rebuild] ERROR: Missing planner Python interpreter: $PLANNER_PY" >&2
  exit 1
fi
if [[ "$MODE" == "inplace" && ! -x "$NATIVE_PY" ]]; then
  echo "[rebuild] ERROR: Missing native Python interpreter for --inplace mode: $NATIVE_PY" >&2
  exit 1
fi

# Workspace-scoped build lock prevents concurrent builds with different --overlay-root from racing on src/*/build.
# Store lock on local tmpfs/NVMe because some shared FUSE/NFS filesystems do not implement blocking flock(2) (ENOSYS).
mkdir -p "$ROOT/.runtime-cache" "$OVERLAY_ROOT"
BUILD_LOCK_DIR="${TMPDIR:-/tmp}/robot-gpt-build-locks"
mkdir -p "$BUILD_LOCK_DIR"

LOCAL_BUILD_VENV="${ROBOT_GPT_BUILD_VENV:-$HOME/.local/share/robot-gpt-venvs/build-tools}"

has_build_deps() {
  local py="$1"
  [[ -n "$py" && -x "$py" ]] && "$py" -c "import build, setuptools, tomli_w" >/dev/null 2>&1
}

ensure_local_build_venv() {
  local venv_py="$LOCAL_BUILD_VENV/bin/python"
  if has_build_deps "$venv_py"; then
    echo "$venv_py"
    return 0
  fi
  [[ -x "$UV_BIN" ]] || return 1

  local base_py=""
  for cand in "$(command -v python3.11 || true)" "$(command -v python3 || true)"; do
    if [[ -n "$cand" && -x "$cand" ]] && "$cand" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >/dev/null 2>&1; then
      base_py="$cand"
      break
    fi
  done
  [[ -n "$base_py" ]] || return 1

  mkdir -p "$(dirname "$LOCAL_BUILD_VENV")"
  (
    exec 8>"$BUILD_LOCK_DIR/build_venv.lock"
    flock 8
    if has_build_deps "$venv_py"; then
      exit 0
    fi
    local tmp_venv="${LOCAL_BUILD_VENV}.tmp.$$"
    rm -rf "$tmp_venv"
    trap 'rm -rf "$tmp_venv"' EXIT
    "$UV_BIN" venv --python "$base_py" -q "$tmp_venv" >/dev/null 2>&1 || exit 1
    if ! "$UV_BIN" pip install --python "$tmp_venv/bin/python" --offline -q build setuptools tomli-w >/dev/null 2>&1; then
      UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-15}" "$UV_BIN" pip install --python "$tmp_venv/bin/python" -q build setuptools tomli-w >/dev/null 2>&1 || exit 1
    fi
    has_build_deps "$tmp_venv/bin/python" || exit 1
    rm -rf "$LOCAL_BUILD_VENV"
    mv "$tmp_venv" "$LOCAL_BUILD_VENV"
    trap - EXIT
  ) || return 1

  if has_build_deps "$venv_py"; then
    echo "$venv_py"
    return 0
  fi
  return 1
}

# Auto-detect a fast local Python interpreter with `build`, `setuptools`, and `tomli_w`
# before falling back to PLANNER_PY (which may live on a slow network filesystem).
detect_build_py() {
  if [[ -n "${BUILD_PY:-}" && -x "${BUILD_PY}" ]]; then
    echo "$BUILD_PY"
    return 0
  fi
  local venv_py="$LOCAL_BUILD_VENV/bin/python"
  if has_build_deps "$venv_py"; then
    echo "$venv_py"
    return 0
  fi
  local sys_py="$(command -v python3 || true)"
  if has_build_deps "$sys_py"; then
    echo "$sys_py"
    return 0
  fi
  local local_py=""
  if local_py="$(ensure_local_build_venv)"; then
    echo "$local_py"
    return 0
  fi
  local prov="$(dirname "$(dirname "$PLANNER_PY")")/local_provenance.json"
  local prov_py=""
  if [[ -f "$prov" ]]; then
    prov_py="$("$PLANNER_PY" -c "import json,sys; print(json.load(open(sys.argv[1])).get('source_python',''))" "$prov" 2>/dev/null || true)"
  fi
  for cand in "$PLANNER_PY" "$prov_py"; do
    if has_build_deps "$cand"; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

BUILD_PY="$(detect_build_py)" || {
  echo "[rebuild] ERROR: Could not find a Python interpreter with 'build', 'setuptools', and 'tomli_w'. Set BUILD_PY=/path/to/python." >&2
  exit 1
}

# Fast stdlib-only interpreter for overlay publishing and JSON parsing (avoids network site-packages scan).
HOST_PY="$BUILD_PY"

echo "[rebuild] Mode=$MODE | BUILD_PY=$BUILD_PY | PLANNER_PY=$PLANNER_PY"

WS_LOCK_KEY="$(printf '%s' "$ROOT" | sha256sum | awk '{print substr($1,1,16)}')"
exec 9>"$BUILD_LOCK_DIR/build_${WS_LOCK_KEY}.lock"
flock 9

TMP_DIST="$(mktemp -d "${TMPDIR:-/tmp}/robot-gpt-wheels.XXXXXX")"
cleanup() {
  rm -rf "$TMP_DIST"
}
trap cleanup EXIT

clean_build_artifacts() {
  local p
  for p in \
    "$ROOT/build" "$ROOT/dist" "$ROOT"/*.egg-info "$ROOT/src"/*.egg-info \
    "$ROOT/tools/exp_runner/build" "$ROOT/tools/exp_runner/dist" "$ROOT/tools/exp_runner"/*.egg-info
  do
    if [[ -e "$p" ]]; then
      rm -rf "$p"
    fi
  done
}

echo "[rebuild] Cleaning previous build/dist/*.egg-info artifacts..."
clean_build_artifacts

echo "[rebuild] 1/3 Building workspace wheels (pi-rua + pi-rua-runtime + robot-exp-runner)..."
if ! "$BUILD_PY" "$ROOT/scripts/build_local.py" --out-dir "$TMP_DIST" >"$TMP_DIST/build_wheels.log" 2>&1; then
  echo "[rebuild] ERROR: Wheel build failed:" >&2
  cat "$TMP_DIST/build_wheels.log" >&2
  exit 1
fi

clean_build_artifacts

if [[ -f "$ROOT/tools/exp_runner/exp_runner/overlay/__main__.py" ]]; then
  OVERLAY_SCRIPT="$ROOT/tools/exp_runner/exp_runner/overlay/__main__.py"
elif [[ -f "$ROOT/src/exp_runner/overlay/__main__.py" ]]; then
  OVERLAY_SCRIPT="$ROOT/src/exp_runner/overlay/__main__.py"
else
  OVERLAY_SCRIPT="$ROOT/src/exp_runner/overlay.py"
fi

if [[ "$MODE" == "overlay" ]]; then
  echo "[rebuild] 2/3 Publishing immutable Thin Overlay snapshot under $OVERLAY_ROOT ..."
  WHEEL_ARGS=()
  for whl in "$TMP_DIST"/*.whl; do
    WHEEL_ARGS+=(--wheel "$whl")
  done
  EXTRA_OV_ARGS=()
  if [[ "$ALLOW_LEGACY_BASE" -eq 1 ]]; then
    EXTRA_OV_ARGS+=(--allow-legacy-base)
  fi
  # Invoke overlay.py directly (stdlib-only) with fast local HOST_PY so clean or remote base venvs bootstrap fast.
  PUB_JSON="$(
    PYTHONPATH="" PYTHONNOUSERSITE=1 "$HOST_PY" "$OVERLAY_SCRIPT" publish \
      --root "$ROOT" \
      --overlay-root "$OVERLAY_ROOT" \
      --planner-base-python "$PLANNER_PY" \
      "${EXTRA_OV_ARGS[@]}" \
      "${WHEEL_ARGS[@]}"
  )"
  {
    IFS= read -r OV_DIR
    IFS= read -r OV_PLANNER_PY
    IFS= read -r OV_ID
  } < <(printf '%s' "$PUB_JSON" | "$HOST_PY" -c "import json,sys; d=json.load(sys.stdin); print(d['overlay_dir']); print(d['planner_python']); print(d['overlay_id'])")

  echo "[rebuild] 3/3 Verifying published Thin Overlay '$OV_ID' against src/ ..."
  PYTHONPATH="" PYTHONNOUSERSITE=1 "$OV_PLANNER_PY" "$OVERLAY_SCRIPT" verify --root "$ROOT" --overlay-dir "$OV_DIR" >/dev/null
  echo "[rebuild] Thin Overlay published & verified: $OV_DIR (LATEST -> $OV_ID)"
  TEST_PY="$OV_PLANNER_PY"
else
  echo "[rebuild] 2/3 Installing wheels in-place into planner & native venvs (--inplace)..."
  export UV_LINK_MODE=copy
  # Remove any legacy or cross-role wheels before installing unified pi-rua.
  "$UV_BIN" pip uninstall --python "$PLANNER_PY" pi-rua-runtime robot-dashboard robot-viewer robot-model-adapter robot-exp-runner uni-robot-agent uni-robot-agent-runtime >/dev/null 2>&1 || true
  "$UV_BIN" pip install --python "$PLANNER_PY" --no-deps --reinstall \
    "$TMP_DIST"/pi_rua-*.whl "$TMP_DIST"/robot_exp_runner-*.whl

  "$UV_BIN" pip uninstall --python "$NATIVE_PY" pi-rua robot-model-adapter robot-exp-runner uni-robot-agent uni-robot-agent-runtime >/dev/null 2>&1 || true
  "$UV_BIN" pip install --python "$NATIVE_PY" --no-deps --reinstall \
    "$TMP_DIST"/pi_rua_runtime-*.whl

  echo "[rebuild] 3/3 Verifying installed package SHA256 hashes against src/..."
  PYTHONPATH="" PYTHONNOUSERSITE=1 "$PLANNER_PY" -c "
import sys
from pathlib import Path
from exp_runner.config import read_yaml, resolve_runtime_config_path, verify_packages
ws = Path(sys.argv[1])
rt = dict(read_yaml(resolve_runtime_config_path(ws)))
rt['use_overlays'] = False
rt['planner_python'] = sys.argv[2]
bm = dict(read_yaml(ws / 'configs/benchmarks/libero.yaml'))
bm['native_python'] = sys.argv[3]
ev = verify_packages(ws, rt, bm)
print('[rebuild] Package SHA256 verification PASSED:', {k: v for k, v in ev.items() if isinstance(v, str)})
" "$ROOT" "$PLANNER_PY" "$NATIVE_PY"
  TEST_PY="$PLANNER_PY"
fi

# Release workspace build lock before running optional unit tests.
exec 9>&-

if [[ "$RUN_TESTS" -eq 1 ]]; then
  RUFF_BIN=""
  if [[ -x "$(dirname "$PLANNER_PY")/ruff" ]]; then
    RUFF_BIN="$(dirname "$PLANNER_PY")/ruff"
  elif command -v ruff >/dev/null 2>&1; then
    RUFF_BIN="$(command -v ruff)"
  fi
  if [[ -n "$RUFF_BIN" ]]; then
    echo "[rebuild] Running ruff lint check (src tests tools scripts)..."
    "$RUFF_BIN" check src tests tools scripts
  else
    echo "[rebuild] NOTICE: ruff not installed in PATH or planner venv; skipping lint check."
  fi

  echo "[rebuild] Running unit tests across tests/pi_rua, tests/exp_runner, and tools/viewer..."
  PYTHONPATH="" PYTHONNOUSERSITE=1 "$TEST_PY" -m unittest discover -s "$ROOT/tests/pi_rua" -v
  PYTHONPATH="$ROOT/tools/traj_store" PYTHONNOUSERSITE=1 "$TEST_PY" -m unittest discover -s "$ROOT/tests/exp_runner" -v
  PYTHONPATH="$ROOT/tools/viewer:$ROOT/tools/traj_store" PYTHONNOUSERSITE=1 "$TEST_PY" -m unittest discover -s "$ROOT/tools/viewer/tests" -v
fi

echo "[rebuild] All wheels built, published, and verified."
