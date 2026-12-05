"""Low-level YAML/JSON I/O, pure-Python .env parsing, credential resolution, and path helpers."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

from pi_rua.runtime.artifacts.atomic import write_json_atomic as _write_json_atomic

from ..utils import read_json_strict, redact

_SAFE_UNIT_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ENV_VAR_REF_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")
_IGNORED_ENV_KEYS = frozenset({"PATH", "HOME", "PWD", "SHLVL", "_"})
_SAFE_KEY_PLACEHOLDERS = frozenset({"ZTI", "ZTI_AUTO", "AUTO", "EMPTY"})

# Strict JSON loader alias for required manifests / status records
read_json = read_json_strict


def resolve_interpreter_path(root: Path, raw: str | Path) -> Path:
    """Resolve an interpreter path relative to ``root`` and collapse ``..`` without dereferencing symlinks."""
    expanded = os.path.expanduser(str(raw))
    if os.path.isabs(expanded):
        return Path(os.path.abspath(expanded))
    return Path(os.path.abspath(os.path.join(str(root), expanded)))


def validate_unit_key(unit_key: str) -> str:
    """Ensure unit_key is non-empty and safe to embed in filesystem paths and job IDs."""
    if not isinstance(unit_key, str) or not unit_key:
        raise ValueError(f"unit_key must be a non-empty string, got {unit_key!r}")
    if ".." in unit_key or "/" in unit_key or "\\" in unit_key or not _SAFE_UNIT_KEY_RE.match(unit_key):
        raise ValueError(f"Unsafe unit_key for path/job identity: {unit_key!r}")
    return unit_key


def resolve_runtime_config_path(ws: Path) -> Path:
    """Return ``configs/runtime.local.yaml`` when present, else fall back to ``configs/runtime.example.yaml``."""
    local_cfg = ws / "configs" / "runtime.local.yaml"
    if local_cfg.is_file():
        return local_cfg
    example_cfg = ws / "configs" / "runtime.example.yaml"
    if example_cfg.is_file():
        return example_cfg
    return local_cfg


def find_workspace_root(start: Path | None = None) -> Path:
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        has_runtime = (candidate / "configs" / "runtime.local.yaml").is_file() or (
            candidate / "configs" / "runtime.example.yaml"
        ).is_file()
        if has_runtime and (candidate / "src" / "pi_rua").is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not locate workspace root containing configs/runtime.local.yaml (or runtime.example.yaml) and src/pi_rua"
    )


def read_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def write_json_atomic(path: Path, value: Any) -> None:
    """Atomically write JSON with fsync via canonical ``pi_rua.runtime.artifacts.atomic``."""
    _write_json_atomic(Path(path), value, fsync=True)


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _expand_simple_env_vars(value: str, parsed: dict[str, str]) -> str:
    """Expand ``$VAR`` and ``${VAR}`` using already-parsed keys or ``os.environ`` (never executes shell)."""

    def _replace(match: re.Match[str]) -> str:
        var_name = match.group(1) or match.group(2)
        if var_name in parsed:
            return parsed[var_name]
        return os.environ.get(var_name, "")

    return _ENV_VAR_REF_RE.sub(_replace, value)


def _parse_double_quoted(raw: str, parsed: dict[str, str]) -> str:
    chars: list[str] = []
    i = 1
    n = len(raw)
    escape_map = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\", "$": "$"}
    while i < n:
        ch = raw[i]
        if ch == "\\" and i + 1 < n:
            nxt = raw[i + 1]
            if nxt in escape_map:
                if nxt == "$":
                    # Preserve escaped literal dollar from later var expansion via sentinel
                    chars.append("\x00DOLLAR\x00")
                else:
                    chars.append(escape_map[nxt])
                i += 2
                continue
        if ch == '"':
            break
        chars.append(ch)
        i += 1
    expanded = _expand_simple_env_vars("".join(chars), parsed)
    return expanded.replace("\x00DOLLAR\x00", "$")


def _parse_single_quoted(raw: str) -> str:
    end = raw.find("'", 1)
    return raw[1:end] if end != -1 else raw[1:]


def _parse_unquoted(raw: str, parsed: dict[str, str]) -> str:
    # Strip trailing inline comment preceded by whitespace
    comment_idx = -1
    for idx, ch in enumerate(raw):
        if ch == "#" and (idx == 0 or raw[idx - 1].isspace()):
            comment_idx = idx
            break
    trimmed = raw[:comment_idx].strip() if comment_idx != -1 else raw.strip()
    return _expand_simple_env_vars(trimmed, parsed)


def parse_env_file(path: Path | str) -> dict[str, str]:
    """Pure-Python `.env` / shell-export parser (zero subprocesses, zero shell execution).

    Supports:
    - Blank lines and `#` comment lines
    - Optional leading `export ` keyword
    - Single-quoted literal strings, double-quoted strings with standard escapes + `$VAR`/`${VAR}`,
      and unquoted values with inline `#` comment stripping
    - Never executes command substitutions (`$(...)` / backticks are treated strictly as literal text).
    """
    file_path = Path(path).expanduser()
    if not file_path.is_file():
        return {}
    try:
        text = file_path.read_text(encoding="utf-8")
    except OSError:
        return {}

    parsed: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") and len(line) > 7:
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key_part, val_part = line.split("=", 1)
        key = key_part.strip()
        if not _ENV_KEY_RE.match(key):
            continue
        val_raw = val_part.lstrip()
        if not val_raw:
            val = ""
        elif val_raw[0] == "'":
            val = _parse_single_quoted(val_raw)
        elif val_raw[0] == '"':
            val = _parse_double_quoted(val_raw, parsed)
        else:
            val = _parse_unquoted(val_raw, parsed)
        parsed[key] = val
    return parsed


def load_env_file_vars(env_file: str | None) -> dict[str, str]:
    """Safely parse environment variables declared in a `.env` or shell export file without spawning bash."""
    if not env_file:
        return {}
    parsed = parse_env_file(env_file)
    return {k: v for k, v in parsed.items() if k not in _IGNORED_ENV_KEYS}


def sanitize_model_config(model_cfg: dict[str, Any]) -> dict[str, Any]:
    """Strip secret API keys and redact nested credentials before persisting manifests."""
    safe: dict[str, Any] = {}
    for k, v in model_cfg.items():
        if "key" not in k.lower() or k.endswith("_env"):
            safe[k] = redact(v)
        elif k == "api_key_default" and isinstance(v, str) and v.strip().upper() in _SAFE_KEY_PLACEHOLDERS:
            safe[k] = v
    return safe


def resolve_model_credentials(model_cfg: dict[str, Any], *, offline: bool = False) -> tuple[str, str]:
    """Return (provider_url, api_key) from shell env or model env_file without writing secrets to disk."""
    file_vars = load_env_file_vars(model_cfg.get("env_file"))
    merged = {**file_vars, **os.environ}
    url_env = model_cfg.get("provider_url_env")
    url = (merged.get(url_env) if url_env else None) or model_cfg.get("provider_url")
    if not url:
        if offline:
            url = "http://127.0.0.1:1/v1"
        else:
            raise ValueError(f"Missing model provider URL (set {url_env} or provider_url in model YAML)")
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid provider URL: {url}")

    key_env = model_cfg["api_key_env"]
    key = merged.get(key_env) or str(model_cfg.get("api_key_default") or "")
    if not key and not offline:
        hint = f" or configure {model_cfg.get('env_file')}" if model_cfg.get("env_file") else ""
        raise ValueError(f"Missing API key in {key_env}{hint}; use EMPTY explicitly for keyless endpoints")
    return url, key


def _strict_int(value: Any, field_name: str, *, minimum: int | None = None, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{field_name} must be >= {minimum}, got {value!r}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{field_name} must be <= {maximum}, got {value!r}")
    return value


def _deep_merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dicts(merged[key], val)
        else:
            merged[key] = val
    return merged


def resolve_traj_tools_python(root: Path, runtime_cfg: dict[str, Any]) -> Path:
    """Resolve the isolated traj_store Python interpreter path from runtime config."""
    raw = str(runtime_cfg.get("traj_tools_python") or ".venvs/traj-tools/bin/python").strip()
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (root / p)
