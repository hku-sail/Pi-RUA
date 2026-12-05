"""Source hashing and O(1) integrity verification for Thin Overlay snapshots and frozen bindings (stdlib-only)."""

from __future__ import annotations

import json
import os
import tomllib
import zipfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .base_venv import (
    _BASE_ENV_PTH_NAME,
    OVERLAY_BINDING_FILENAME,
    OVERLAY_MANIFEST_FILENAME,
    OverlayIntegrityError,
    _abspath_keep_symlink,
    _bytes_sha256,
    _file_sha256,
    _is_readonly_mode,
    _json_digest,
)

_HASH_IO_WORKERS = 32


def _hash_package_tree(pkg_root: Path) -> dict[str, str]:
    pending = [pkg_root]
    found: list[Path] = []

    def _scan_dir(directory: Path) -> tuple[list[Path], list[Path]]:
        sub_dirs: list[Path] = []
        sub_files: list[Path] = []
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.name == "__pycache__":
                    continue
                if entry.is_dir(follow_symlinks=False):
                    sub_dirs.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=True):
                    if not entry.name.endswith((".pyc", ".pyo")):
                        sub_files.append(Path(entry.path))
        return sub_dirs, sub_files

    with ThreadPoolExecutor(max_workers=_HASH_IO_WORKERS) as pool:
        while pending:
            batch = pending
            pending = []
            if len(batch) == 1:
                sub_dirs, sub_files = _scan_dir(batch[0])
                pending.extend(sub_dirs)
                found.extend(sub_files)
            else:
                for sub_dirs, sub_files in pool.map(_scan_dir, batch):
                    pending.extend(sub_dirs)
                    found.extend(sub_files)

        found.sort()
        if len(found) <= 8:
            return {str(p.relative_to(pkg_root)): _file_sha256(p) for p in found}
        digests = list(pool.map(_file_sha256, found))
    return {str(p.relative_to(pkg_root)): digest for p, digest in zip(found, digests, strict=True)}


def _hash_wheel_package_tree(wheel_path: Path, pkg_name: str) -> tuple[dict[str, str], str | None]:
    """Read package file SHA256 map and wheel Metadata Version directly from a ``.whl`` zip."""
    prefix = f"{pkg_name}/"
    files: dict[str, str] = {}
    dist_version: str | None = None
    with zipfile.ZipFile(wheel_path, "r") as zf:
        for info in sorted(zf.infolist(), key=lambda i: i.filename):
            if info.is_dir():
                continue
            name = info.filename
            if name.endswith(".dist-info/METADATA") and dist_version is None:
                for line in zf.read(info).decode("utf-8", errors="ignore").splitlines():
                    if line.startswith("Version:"):
                        dist_version = line.split(":", 1)[1].strip()
                        break
            if not name.startswith(prefix):
                continue
            rel = name[len(prefix) :]
            parts = Path(rel).parts
            if not parts or "__pycache__" in parts or rel.endswith((".pyc", ".pyo")):
                continue
            files[rel] = _bytes_sha256(zf.read(info))
    return files, dist_version


def _wheel_contains_package(wheel_path: Path, package_name: str) -> bool:
    prefix = f"{package_name}/"
    with zipfile.ZipFile(wheel_path, "r") as zf:
        return any(name.startswith(prefix) for name in zf.namelist())


def compute_workspace_source_hashes(root: Path) -> dict[str, Any]:
    """Compute source-tree SHA256 hashes for simulation-gated packages only (excludes dashboard & traj_store)."""
    pi_rua_pkg = root / "src" / "pi_rua"
    pyproject_path = root / "pyproject.toml"
    if not pi_rua_pkg.is_dir():
        raise FileNotFoundError(f"Missing pi_rua package directory: {pi_rua_pkg}")
    if not pyproject_path.is_file():
        raise FileNotFoundError(f"Missing root pyproject.toml: {pyproject_path}")
    harness_version = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))["project"]["version"]
    harness_files = _hash_package_tree(pi_rua_pkg)

    result: dict[str, Any] = {
        "harness_version": harness_version,
        "harness_source_hash": _json_digest(harness_files),
        "packages": {
            "pi_rua": {
                "version": harness_version,
                "tree_sha256": _json_digest(harness_files),
                "file_count": len(harness_files),
            }
        },
    }
    exp_runner_pkg = root / "tools" / "exp_runner" / "exp_runner"
    if not exp_runner_pkg.is_dir():
        exp_runner_pkg = root / "src" / "exp_runner"
    if exp_runner_pkg.is_dir():
        files = _hash_package_tree(exp_runner_pkg)
        h = _json_digest(files)
        result["exp_runner_source_hash"] = h
        result["packages"]["exp_runner"] = {"tree_sha256": h, "file_count": len(files)}
    return result


def _verify_wheels_match_workspace_source(root: Path, wheel_paths: Sequence[Path], src_hashes: dict[str, Any]) -> None:
    """Assert built wheel archive contents match ``src/{pi_rua,exp_runner}`` before publishing."""
    by_prefix: dict[str, Path] = {}
    for wp in wheel_paths:
        lower = wp.name.lower()
        if lower.startswith("pi_rua_runtime-"):
            by_prefix["pi_rua_runtime"] = wp
        elif lower.startswith("pi_rua-"):
            by_prefix["pi_rua"] = wp
        elif lower.startswith("robot_exp_runner-"):
            by_prefix["robot_exp_runner"] = wp

    checks: list[tuple[str, str, str, str | None]] = [
        ("pi_rua", "pi_rua", src_hashes["harness_source_hash"], src_hashes["harness_version"]),
        ("pi_rua_runtime", "pi_rua", src_hashes["harness_source_hash"], src_hashes["harness_version"]),
    ]
    if "exp_runner_source_hash" in src_hashes:
        exp_key = "robot_exp_runner" if "robot_exp_runner" in by_prefix else "pi_rua"
        checks.append((exp_key, "exp_runner", src_hashes["exp_runner_source_hash"], None))

    for key, pkg_name, expected_hash, expected_ver in checks:
        wp = by_prefix.get(key)
        if wp is None:
            continue
        whl_files, whl_ver = _hash_wheel_package_tree(wp, pkg_name)
        actual_hash = _json_digest(whl_files)
        if actual_hash != expected_hash:
            raise OverlayIntegrityError(
                f"Wheel {wp.name} contents differ from live src/ for package {pkg_name!r} "
                f"(source may have been edited mid-build; re-run './exp rebuild')."
            )
        if expected_ver is not None and whl_ver != expected_ver:
            raise OverlayIntegrityError(
                f"Wheel {wp.name} version {whl_ver!r} differs from pyproject.toml version {expected_ver!r}."
            )

    runtime_wp = by_prefix.get("pi_rua_runtime")
    if runtime_wp is not None and _wheel_contains_package(runtime_wp, "exp_runner"):
        raise OverlayIntegrityError(
            f"Native runtime wheel {runtime_wp.name} must not bundle planner-only package 'exp_runner'."
        )


def verify_overlay_against_source(root: Path, overlay_dir: Path | str) -> dict[str, Any]:
    """O(1) prepare-time check comparing ``overlay_manifest.json`` against ``src/{pi_rua,exp_runner}``."""
    ov_dir = Path(overlay_dir).expanduser().resolve()
    manifest_path = ov_dir / OVERLAY_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise OverlayIntegrityError(f"Missing {OVERLAY_MANIFEST_FILENAME} in {ov_dir}; run './exp rebuild'")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    current = compute_workspace_source_hashes(root)

    drifted: list[str] = []
    if manifest.get("harness_version") != current["harness_version"]:
        drifted.append(f"pi_rua version ({manifest.get('harness_version')} != {current['harness_version']})")
    if manifest.get("harness_source_hash") != current["harness_source_hash"]:
        drifted.append("src/pi_rua")
    if "exp_runner_source_hash" in current and manifest.get("exp_runner_source_hash") != current["exp_runner_source_hash"]:
        exp_label = "tools/exp_runner" if (root / "tools" / "exp_runner" / "exp_runner").is_dir() else "src/exp_runner"
        drifted.append(exp_label)

    if drifted:
        raise OverlayIntegrityError(
            f"Thin Overlay {manifest.get('overlay_id')!r} differs from workspace source ({', '.join(drifted)}); "
            f"run './exp rebuild' to publish a fresh immutable overlay (safe while runs are active)."
        )

    wheels_dir = ov_dir / "wheels"
    for whl_name, meta in (manifest.get("wheels") or {}).items():
        wpath = wheels_dir / whl_name
        if not wpath.is_file():
            raise OverlayIntegrityError(f"Missing wheel {whl_name} in overlay {ov_dir}")
        if _file_sha256(wpath) != meta.get("sha256"):
            raise OverlayIntegrityError(f"Wheel SHA256 mismatch for {whl_name} in overlay {ov_dir}")

    return {
        "mode": "thin_overlay",
        "overlay_id": manifest["overlay_id"],
        "overlay_dir": str(ov_dir),
        "harness_version": current["harness_version"],
        "harness_source_hash": current["harness_source_hash"],
        "model_adapter_source_hash": current.get("model_adapter_source_hash"),
        "exp_runner_source_hash": current.get("exp_runner_source_hash"),
        "built_at_utc": manifest.get("built_at_utc"),
        "git_head": manifest.get("git_head"),
    }


def _verify_frozen_role_python(
    ov_dir: Path,
    actual_id: str,
    role: str,
    raw_py: Path | str,
    *,
    require_readonly: bool,
) -> str:
    py = _abspath_keep_symlink(raw_py)
    if not py.exists():
        raise OverlayIntegrityError(f"Frozen {role} overlay Python missing: {py}")
    venv_dir = py.parent.parent
    try:
        venv_resolved = venv_dir.resolve()
        if not venv_resolved.is_relative_to(ov_dir):
            raise OverlayIntegrityError(
                f"Frozen {role} overlay Python {py} does not reside inside frozen overlay {ov_dir}"
            )
    except OSError as exc:
        raise OverlayIntegrityError(f"Cannot resolve frozen {role} overlay path {py}: {exc}") from exc

    bind_path = venv_dir / OVERLAY_BINDING_FILENAME
    if not bind_path.is_file():
        raise OverlayIntegrityError(f"Frozen {role} Python is missing {OVERLAY_BINDING_FILENAME}: {py}")
    binding = json.loads(bind_path.read_text(encoding="utf-8"))
    if binding.get("overlay_id") != actual_id:
        raise OverlayIntegrityError(
            f"Frozen {role} overlay binding mismatch: expected {actual_id!r}, got {binding.get('overlay_id')!r}"
        )
    expected_bind_role = "native" if role in ("native", "worker") else role
    if binding.get("role") != expected_bind_role:
        raise OverlayIntegrityError(
            f"Frozen {role} overlay binding role mismatch: expected {expected_bind_role!r}, got {binding.get('role')!r}"
        )
    sp_dir = venv_dir / "lib" / str(binding.get("py_subdir") or "") / "site-packages"
    if not sp_dir.is_dir():
        raise OverlayIntegrityError(f"Frozen {role} overlay site-packages missing: {sp_dir}")
    pth_path = sp_dir / _BASE_ENV_PTH_NAME
    pyvenv_cfg = venv_dir / "pyvenv.cfg"
    if not pth_path.is_file() or not pyvenv_cfg.is_file():
        raise OverlayIntegrityError(f"Frozen {role} overlay missing pyvenv.cfg or {_BASE_ENV_PTH_NAME}: {venv_dir}")
    if require_readonly:
        for ro_target in (sp_dir, bind_path, pyvenv_cfg, pth_path):
            if not _is_readonly_mode(ro_target):
                raise OverlayIntegrityError(f"Frozen {role} overlay artifact is not read-only: {ro_target}")
    for base_sp in binding.get("base_site_packages") or []:
        if not Path(str(base_sp)).is_dir():
            raise OverlayIntegrityError(
                f"Underlying base site-packages missing for frozen {role} overlay: {base_sp}"
            )
    return str(py)


def verify_frozen_overlay(
    overlay_dir: Path | str,
    *,
    expected_overlay_id: str | None = None,
    role_pythons: Mapping[str, Path | str] | None = None,
    require_readonly: bool = True,
) -> dict[str, Any]:
    """Run/resume-time O(1) verification of a batch-frozen overlay; NEVER compares against live ``src/``."""
    ov_dir = Path(overlay_dir).expanduser().resolve()
    manifest_path = ov_dir / OVERLAY_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise OverlayIntegrityError(f"Frozen overlay missing {OVERLAY_MANIFEST_FILENAME}: {ov_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_id = manifest.get("overlay_id")
    if expected_overlay_id and actual_id != expected_overlay_id:
        raise OverlayIntegrityError(
            f"Frozen overlay_id mismatch: expected {expected_overlay_id!r}, found {actual_id!r} at {ov_dir}"
        )
    if require_readonly and not _is_readonly_mode(manifest_path):
        raise OverlayIntegrityError(f"Frozen overlay manifest is writable (tamper risk): {manifest_path}")

    verified_roles = {
        role: _verify_frozen_role_python(ov_dir, str(actual_id), role, raw_py, require_readonly=require_readonly)
        for role, raw_py in (role_pythons or {}).items()
    }

    return {
        "mode": "thin_overlay_frozen",
        "overlay_id": actual_id,
        "overlay_dir": str(ov_dir),
        "harness_version": manifest.get("harness_version"),
        "harness_source_hash": manifest.get("harness_source_hash"),
        "roles": verified_roles,
    }
