"""Base venv inspection, residual checks, filesystem locking, and shared overlay primitives (stdlib-only)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import stat
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..fs_lock import ByteFsAdvisoryLock, bytefs_lock
from ..utils import clean_env

logger = logging.getLogger(__name__)

OVERLAY_SCHEMA_VERSION = 1
OVERLAY_MANIFEST_FILENAME = "overlay_manifest.json"
OVERLAY_BINDING_FILENAME = "overlay_binding.json"
LATEST_LINK_NAME = "LATEST"
DEFAULT_OVERLAY_ROOT_REL = ".runtime-cache/overlays"

# Only simulation-critical packages are gated in verify_packages(); dashboard & traj_store are decoupled.
SIMULATION_GATED_PACKAGES: tuple[str, ...] = ("pi_rua", "exp_runner")

# Residual self-developed packages forbidden in clean base venvs (keep both pi_rua & legacy uni_robot_agent).
MANAGED_SELF_IMPORT_NAMES: tuple[str, ...] = ("pi_rua", "uni_robot_agent", "exp_runner", "model_adapter")
MANAGED_SELF_DIST_NAMES: tuple[str, ...] = (
    "pi_rua",
    "pi_rua_runtime",
    "uni_robot_agent",
    "uni_robot_agent_runtime",
    "robot_exp_runner",
    "robot_model_adapter",
)
PLANNER_EXTRA_IMPORT_NAMES: tuple[str, ...] = ("dashboard", "viewer")
PLANNER_EXTRA_DIST_NAMES: tuple[str, ...] = ("robot_dashboard", "robot_viewer")

_SAFE_LABEL_RE = re.compile(r"[^A-Za-z0-9._-]+")
_DIST_SPLIT_RE = re.compile(r"[-_.]+")
_VERSION_SUFFIX_RE = re.compile(r"-(?:\d|py\d).*$", re.IGNORECASE)
_EDITABLE_PTH_RE = re.compile(r"^__editable__\.(.+?)(?:-\d.*)?\.pth$", re.IGNORECASE)
_BASE_ENV_PTH_NAME = "zzz_base_env.pth"
_SHEBANG_MAX_LEN = 120


class OverlayError(RuntimeError):
    """Base error for Thin Overlay Venv operations."""


class BaseVenvContaminationError(OverlayError, ValueError):
    """Raised when a base venv still contains residual self-developed packages."""

    def __init__(self, base_python: Path, site_packages: tuple[Path, ...], residuals: list[str]) -> None:
        self.base_python = base_python
        self.site_packages = site_packages
        self.residuals = list(residuals)
        joined = ", ".join(self.residuals)
        sp_str = ", ".join(str(p) for p in site_packages)
        super().__init__(
            f"Base venv {base_python} still contains residual self-developed package(s) in [{sp_str}]: {joined}. "
            f"Clean the base venv once with: "
            f"uv pip uninstall --python {base_python} pi-rua pi-rua-runtime "
            f"uni-robot-agent uni-robot-agent-runtime "
            f"robot-exp-runner robot-model-adapter robot-dashboard robot-viewer "
            f"(or pass allow_base_residuals=True / --allow-legacy-base during transition)."
        )


class OverlayIntegrityError(OverlayError, ValueError):
    """Raised when an overlay snapshot or frozen binding fails integrity or freshness checks."""


@dataclass(frozen=True)
class BaseVenvInfo:
    """Resolved runtime metadata for a base Python virtual environment."""

    python_path: Path
    real_executable: Path
    home_dir: Path
    prefix: Path
    version_info: str
    py_subdir: str
    site_packages: tuple[Path, ...]
    system_site_packages: tuple[Path, ...]
    include_system_site_packages: bool
    base_venv_sha8: str


def _clean_probe_env() -> dict[str, str]:
    """Return isolated subprocess environment via shared `exp_runner.utils.clean_env`."""
    return clean_env()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _fsync_dir_stdlib(directory: Path) -> None:
    try:
        from pi_rua.runtime.artifacts.atomic import fsync_directory

        fsync_directory(directory)
        return
    except ImportError:
        pass
    try:
        dir_fd = os.open(str(directory), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def _write_json_atomic(path: Path, value: Any) -> None:
    try:
        from pi_rua.runtime.artifacts.atomic import write_json_atomic as _canonical_write_json_atomic

        _canonical_write_json_atomic(path, value, allow_nan=False, trailing_newline=True, fsync=True)
        return
    except ImportError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex[:8]}.tmp")
    payload = (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    try:
        with tmp.open("wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        _fsync_dir_stdlib(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def _read_json_quiet(path: Path) -> dict[str, Any]:
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except (OSError, ValueError) as exc:
        logger.debug("Skipping unreadable JSON file %s: %s", path, exc)
    return {}


def _normalize_dist_name(name: str) -> str:
    return _DIST_SPLIT_RE.sub("_", name).strip("_").lower()


def _extract_dist_name_from_metadata_entry(entry_name: str) -> str:
    """Extract normalized distribution name from ``*.dist-info``, ``*.egg-info``, or ``*.egg-link``."""
    stem = entry_name
    for suffix in (".dist-info", ".egg-info", ".egg-link"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    without_ver = _VERSION_SUFFIX_RE.sub("", stem)
    return _normalize_dist_name(without_ver or stem)


def _sanitize_label(label: str) -> str:
    cleaned = _SAFE_LABEL_RE.sub("_", str(label or "native")).strip("._")
    return cleaned or "native"


def _abspath_keep_symlink(path: Path | str) -> Path:
    """Normalize `.`/`..` and expand `~` WITHOUT dereferencing symlinks (critical for venv bin/python)."""
    return Path(os.path.abspath(os.path.expanduser(str(path))))


def _resolve_path_keep_symlink(root: Path, raw: str | Path) -> Path:
    """Join relative paths to ``root`` and collapse ``..`` WITHOUT dereferencing a venv python symlink."""
    expanded = os.path.expanduser(str(raw))
    if os.path.isabs(expanded):
        return Path(os.path.abspath(expanded))
    return Path(os.path.abspath(os.path.join(str(root), expanded)))


def _chmod_strip_write(path: Path) -> None:
    try:
        st = path.lstat()
    except OSError:
        return
    if stat.S_ISLNK(st.st_mode):
        return
    new_mode = stat.S_IMODE(st.st_mode) & ~0o222
    try:
        os.chmod(path, new_mode)
    except OSError:
        pass


def _freeze_tree_readonly(path: Path) -> None:
    """Recursively remove write bits bottom-up so directories are frozen last."""
    if not path.exists() and not path.is_symlink():
        return
    if path.is_symlink():
        return
    if path.is_file():
        _chmod_strip_write(path)
        return
    for dirpath, dirnames, filenames in os.walk(path, topdown=False, followlinks=False):
        dp = Path(dirpath)
        for fn in filenames:
            _chmod_strip_write(dp / fn)
        for dn in dirnames:
            _chmod_strip_write(dp / dn)
    _chmod_strip_write(path)


def _rmtree_readonly(path: Path) -> None:
    """Remove a directory tree that may contain read-only frozen files/directories."""
    if not path.exists() and not path.is_symlink():
        return
    if path.is_symlink() or path.is_file():
        try:
            if not path.is_symlink():
                os.chmod(path, stat.S_IMODE(path.lstat().st_mode) | 0o200)
        except OSError:
            pass
        path.unlink(missing_ok=True)
        return

    for dirpath, dirnames, filenames in os.walk(path, topdown=True, followlinks=False):
        dp = Path(dirpath)
        try:
            os.chmod(dp, stat.S_IMODE(dp.lstat().st_mode) | 0o700)
        except OSError:
            pass
        for dn in dirnames:
            sub = dp / dn
            if not sub.is_symlink():
                try:
                    os.chmod(sub, stat.S_IMODE(sub.lstat().st_mode) | 0o700)
                except OSError:
                    pass
        for fn in filenames:
            f = dp / fn
            if not f.is_symlink():
                try:
                    os.chmod(f, stat.S_IMODE(f.lstat().st_mode) | 0o200)
                except OSError:
                    pass
    shutil.rmtree(path)


def _is_readonly_mode(path: Path) -> bool:
    try:
        st = path.stat()
    except OSError:
        return False
    return (stat.S_IMODE(st.st_mode) & 0o222) == 0


@contextmanager
def _flock_path(lock_path: Path, *, exclusive: bool, timeout_s: float | None = None) -> Iterator[None]:
    """Acquire a ByteFS-safe non-blocking advisory lock without ever falling back to host-local ``/tmp``."""
    mode = "exclusive" if exclusive else "shared"
    with bytefs_lock(lock_path, mode=mode, timeout_s=timeout_s):
        yield


@contextmanager
def hold_overlay_read_lock(overlay_root_or_dir: Path | str) -> Iterator[None]:
    """Hold a shared lock on ``<overlay_root>/.overlays.lock`` so ``clean_overlays()`` cannot prune mid-prepare."""
    p = Path(overlay_root_or_dir).expanduser().resolve()
    ov_root = p.parent if (p / OVERLAY_MANIFEST_FILENAME).is_file() else p
    with _flock_path(ov_root / ".overlays.lock", exclusive=False):
        yield


def _is_flock_held(lock_path: Path) -> bool:
    """Fail-closed non-blocking shared probe: returns True if held or indeterminate."""
    return ByteFsAdvisoryLock.is_held(lock_path, probe_mode="shared")


def resolve_overlay_root(root: Path, runtime_cfg: dict[str, Any] | None = None) -> Path:
    """Resolve the overlay root directory from env override > runtime.local.yaml > default."""
    raw = (
        os.environ.get("ROBOT_GPT_OVERLAY_ROOT")
        or (runtime_cfg or {}).get("overlay_root")
        or DEFAULT_OVERLAY_ROOT_REL
    )
    p = Path(str(raw)).expanduser()
    return (p if p.is_absolute() else root / p).resolve()


def resolve_latest_overlay(overlay_root: Path) -> Path | None:
    """Resolve ``<overlay_root>/LATEST`` to its concrete immutable ``build_*`` snapshot directory."""
    latest = Path(overlay_root) / LATEST_LINK_NAME
    if not latest.exists():
        return None
    resolved = latest.resolve()
    if resolved.is_dir() and (resolved / OVERLAY_MANIFEST_FILENAME).is_file():
        return resolved
    return None


def overlay_dir_for_python(python_path: Path | str) -> Path | None:
    """Return the immutable overlay snapshot root if ``python_path`` is a Thin Overlay Python."""
    py = _abspath_keep_symlink(python_path)
    venv_dir = py.parent.parent
    if not (venv_dir / OVERLAY_BINDING_FILENAME).is_file():
        return None
    for cand in (venv_dir.parent, venv_dir.parent.parent):
        if (cand / OVERLAY_MANIFEST_FILENAME).is_file():
            return cand.resolve()
    return None


def is_overlay_python(python_path: Path | str) -> bool:
    return overlay_dir_for_python(python_path) is not None


def _parse_pyvenv_cfg(prefix: Path) -> dict[str, str]:
    cfg_path = prefix / "pyvenv.cfg"
    if not cfg_path.is_file():
        return {}
    parsed: dict[str, str] = {}
    for line in cfg_path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            parsed[k.strip().lower()] = v.strip()
    return parsed


def inspect_base_venv(base_python: Path | str) -> BaseVenvInfo:
    """Inspect a base Python interpreter to gather site-packages, home, and deterministic identity."""
    py = _abspath_keep_symlink(base_python)
    if not py.exists():
        raise FileNotFoundError(f"Missing base Python interpreter: {py}")
    probe = (
        "import json, os, site, sys, sysconfig; "
        "vi = sys.version_info; "
        "print(json.dumps({"
        "'prefix': sys.prefix, "
        "'base_prefix': sys.base_prefix, "
        "'base_executable': getattr(sys, '_base_executable', None) or sys.base_executable, "
        "'real_executable': os.path.realpath(sys.executable), "
        "'version_info': f'{vi.major}.{vi.minor}.{vi.micro}', "
        "'py_subdir': f'python{vi.major}.{vi.minor}', "
        "'purelib': sysconfig.get_path('purelib'), "
        "'platlib': sysconfig.get_path('platlib'), "
        "'sitepackages': site.getsitepackages() if hasattr(site, 'getsitepackages') else [], "
        "}))"
    )
    res = subprocess.run(
        [str(py), "-c", probe],
        cwd="/",
        env=_clean_probe_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(res.stdout.strip().splitlines()[-1])
    prefix = Path(info["prefix"]).resolve()
    pyvenv_cfg = _parse_pyvenv_cfg(prefix)

    real_exec = Path(info["real_executable"]).resolve()
    base_exec_raw = info.get("base_executable")
    if base_exec_raw and Path(base_exec_raw).exists():
        candidate = Path(base_exec_raw).resolve()
        if candidate.is_file():
            real_exec = candidate
    home_dir = Path(pyvenv_cfg["home"]) if pyvenv_cfg.get("home") else real_exec.parent

    sp_list: list[Path] = []
    for key in ("purelib", "platlib"):
        raw_sp = info.get(key)
        if raw_sp:
            sp = Path(raw_sp).resolve()
            if sp not in sp_list:
                sp_list.append(sp)
    site_packages = tuple(sp_list)
    include_sys = pyvenv_cfg.get("include-system-site-packages", "false").lower() == "true"

    sys_sp_list: list[Path] = []
    if include_sys:
        for raw_sp in info.get("sitepackages") or []:
            sp = Path(raw_sp).resolve()
            if sp not in site_packages and sp not in sys_sp_list and sp.is_dir():
                sys_sp_list.append(sp)
    system_site_packages = tuple(sys_sp_list)

    sha_key = f"{prefix}|{'|'.join(str(p) for p in site_packages)}|{info['version_info']}|{include_sys}"
    base_sha8 = hashlib.sha256(sha_key.encode("utf-8")).hexdigest()[:8]

    return BaseVenvInfo(
        python_path=py,
        real_executable=real_exec,
        home_dir=home_dir,
        prefix=prefix,
        version_info=info["version_info"],
        py_subdir=info["py_subdir"],
        site_packages=site_packages,
        system_site_packages=system_site_packages,
        include_system_site_packages=include_sys,
        base_venv_sha8=base_sha8,
    )


def _dir_contains_managed_pkg(target_dir: Path, import_names: tuple[str, ...]) -> bool:
    if not target_dir.is_dir():
        return False
    for pkg in import_names:
        if (target_dir / pkg).is_dir() or (target_dir / f"{pkg}.py").is_file():
            return True
    return False


def inspect_base_venv_residuals(base_info: BaseVenvInfo, *, role: str | None = None) -> list[str]:
    """Return any residual self-developed packages or metadata inside ``base_info`` site-packages."""
    import_names = (
        MANAGED_SELF_IMPORT_NAMES + PLANNER_EXTRA_IMPORT_NAMES
        if role == "planner"
        else MANAGED_SELF_IMPORT_NAMES
    )
    dist_names = (
        MANAGED_SELF_DIST_NAMES + PLANNER_EXTRA_DIST_NAMES
        if role == "planner"
        else MANAGED_SELF_DIST_NAMES
    )

    dirs_to_scan = base_info.site_packages + (
        base_info.system_site_packages if base_info.include_system_site_packages else ()
    )
    found: set[str] = set()
    for sp in dirs_to_scan:
        if not sp.is_dir():
            continue
        for entry in sp.iterdir():
            name = entry.name
            if name in import_names or any(name == f"{pkg}.py" for pkg in import_names):
                found.add(name)
            elif name.endswith((".dist-info", ".egg-info", ".egg-link")):
                dist = _extract_dist_name_from_metadata_entry(name)
                if dist in dist_names:
                    found.add(name)
                elif name.endswith(".egg-link") and entry.is_file():
                    try:
                        first = entry.read_text(encoding="utf-8", errors="ignore").splitlines()[0].strip()
                    except (OSError, IndexError):
                        first = ""
                    if first and _dir_contains_managed_pkg(Path(first), import_names):
                        found.add(name)
            elif name.endswith(".pth") and name != _BASE_ENV_PTH_NAME:
                m = _EDITABLE_PTH_RE.match(name)
                if m and _normalize_dist_name(m.group(1)) in dist_names:
                    found.add(name)
                    continue
                if entry.is_file():
                    try:
                        lines = entry.read_text(encoding="utf-8", errors="ignore").splitlines()
                    except OSError:
                        lines = []
                    for raw_line in lines:
                        line = raw_line.strip()
                        if not line or line.startswith("#"):
                            continue
                        if line.startswith("import "):
                            for pkg in (*import_names, *dist_names):
                                if re.search(rf"\b{re.escape(pkg)}\b", line):
                                    found.add(name)
                                    break
                        else:
                            cand_dir = Path(line) if os.path.isabs(line) else (sp / line)
                            if _dir_contains_managed_pkg(cand_dir, import_names):
                                found.add(name)
                                break
    return sorted(found)


def assert_clean_base_venv(
    base_info: BaseVenvInfo,
    *,
    role: str | None = None,
    allow_base_residuals: bool = False,
) -> list[str]:
    """Assert that a base venv contains no residual self-developed packages (unless explicitly allowed)."""
    residuals = inspect_base_venv_residuals(base_info, role=role)
    if residuals and not allow_base_residuals:
        scanned = base_info.site_packages + (
            base_info.system_site_packages if base_info.include_system_site_packages else ()
        )
        raise BaseVenvContaminationError(base_info.python_path, scanned, residuals)
    return residuals
