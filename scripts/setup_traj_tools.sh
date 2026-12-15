#!/usr/bin/env bash
# Bootstrap or refresh the isolated traj_store virtual environment on local persistent storage
# (avoiding shared-filesystem directory inode quota pressure and keeping .venvs/libero-local/planner untouched).
set -euo pipefail

ORIG_PWD="$PWD"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RAW_VENV_DIR="${TRAJ_TOOLS_VENV_DIR:-$HOME/.local/share/robot-gpt-venvs/traj-tools}"
if [[ "$RAW_VENV_DIR" = /* ]]; then
  VENV_DIR="$RAW_VENV_DIR"
else
  VENV_DIR="$ORIG_PWD/$RAW_VENV_DIR"
fi
VENV_DIR="$(python3 -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$VENV_DIR")"

LINK_PATH="$ROOT/.venvs/traj-tools"
UV_BIN="$(command -v uv || echo "$HOME/.local/bin/uv")"

if [[ ! -x "$UV_BIN" ]]; then
  echo "[setup_traj_tools] ERROR: 'uv' not found on PATH or at $HOME/.local/bin/uv" >&2
  exit 1
fi

mkdir -p "$(dirname "$VENV_DIR")" "$ROOT/.venvs"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "[setup_traj_tools] Creating Python 3.11 venv at $VENV_DIR ..."
  "$UV_BIN" venv "$VENV_DIR" --python 3.11
fi

echo "[setup_traj_tools] Installing tools/traj_store[dev] (editable) into $VENV_DIR ..."
export UV_LINK_MODE=copy
"$UV_BIN" pip install --python "$VENV_DIR/bin/python" -e "$ROOT/tools/traj_store[dev]"

if [[ -L "$LINK_PATH" ]]; then
  ln -sfn "$VENV_DIR" "$LINK_PATH"
elif [[ -e "$LINK_PATH" ]]; then
  echo "[setup_traj_tools] ERROR: $LINK_PATH exists and is not a symlink; remove or move it before re-running." >&2
  exit 1
else
  ln -s "$VENV_DIR" "$LINK_PATH"
fi

echo "[setup_traj_tools] Verifying installation..."
"$VENV_DIR/bin/python" -m traj_store --help >/dev/null
"$LINK_PATH/bin/python" -c "
import atif, duckdb, PIL, pyarrow, pydantic, yaml, traj_store
print('[setup_traj_tools] OK:', {
    'pyarrow': pyarrow.__version__,
    'duckdb': duckdb.__version__,
    'pillow': PIL.__version__,
    'pydantic': pydantic.__version__,
    'pyyaml': yaml.__version__,
    'atif': getattr(atif, '__version__', 'installed'),
    'traj_store': traj_store.__file__,
})
"
