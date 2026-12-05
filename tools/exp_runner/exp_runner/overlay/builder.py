"""Thin Overlay Venv creation, wheel installation, role binding, and snapshot publishing (stdlib-only)."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import zipfile
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from .base_venv import (
    _BASE_ENV_PTH_NAME,
    _SHEBANG_MAX_LEN,
    LATEST_LINK_NAME,
    OVERLAY_BINDING_FILENAME,
    OVERLAY_MANIFEST_FILENAME,
    OVERLAY_SCHEMA_VERSION,
    OverlayError,
    OverlayIntegrityError,
    _abspath_keep_symlink,
    _chmod_strip_write,
    _clean_probe_env,
    _file_sha256,
    _flock_path,
    _freeze_tree_readonly,
    _fsync_dir_stdlib,
    _rmtree_readonly,
    _sanitize_label,
    _write_json_atomic,
    assert_clean_base_venv,
    inspect_base_venv,
    overlay_dir_for_python,
    resolve_overlay_root,
)
from .verify import (
    _verify_wheels_match_workspace_source,
    _wheel_contains_package,
    compute_workspace_source_hashes,
)

logger = logging.getLogger(__name__)


def atomic_replace_directory(src_dir: Path, target_dir: Path, *, fsync_parent: bool = True) -> None:
    """Atomically swap ``src_dir`` into ``target_dir``, quarantining any leftover non-empty directory first.

    Caller must hold the exclusive advisory lock guarding ``target_dir``.
    """
    if not target_dir.exists() and not target_dir.is_symlink():
        os.replace(src_dir, target_dir)
        if fsync_parent:
            _fsync_dir_stdlib(target_dir.parent)
        return

    quarantine = target_dir.parent / f".{target_dir.name}.old.{uuid4().hex[:8]}"
    os.replace(target_dir, quarantine)
    try:
        os.replace(src_dir, target_dir)
    except BaseException:
        if (quarantine.exists() or quarantine.is_symlink()) and not target_dir.exists() and not target_dir.is_symlink():
            try:
                os.replace(quarantine, target_dir)
            except OSError as rb_exc:
                logger.error(
                    "Failed to restore quarantined directory %s back to %s during rollback: %s",
                    quarantine,
                    target_dir,
                    rb_exc,
                )
        raise
    if fsync_parent:
        _fsync_dir_stdlib(target_dir.parent)
    try:
        if quarantine.is_symlink() or not quarantine.is_dir():
            quarantine.unlink(missing_ok=True)
        else:
            _rmtree_readonly(quarantine)
    except OSError as exc:
        logger.warning("Failed to remove quarantined leftover path %s after swap: %s", quarantine, exc)


_atomic_replace_directory = atomic_replace_directory


def _find_uv_binary() -> str | None:
    found = shutil.which("uv")
    if found:
        return found
    home_uv = Path.home() / ".local" / "bin" / "uv"
    if home_uv.is_file() and os.access(home_uv, os.X_OK):
        return str(home_uv)
    return None


def _format_python_shebang(python_exe: Path) -> bytes:
    """Emit a safe single-line `#!` or POSIX `#!/bin/sh` trampoline for long or space-containing paths."""
    exe_str = str(python_exe)
    if len(exe_str) > _SHEBANG_MAX_LEN or any(c.isspace() for c in exe_str):
        escaped = exe_str.replace("'", "'\"'\"'")
        return f"#!/bin/sh\n'''exec' '{escaped}' \"$0\" \"$@\"\n' '''\n".encode()
    return f"#!{exe_str}\n".encode()


def _install_wheel_pure_python(wheel_path: Path, site_packages: Path, bin_dir: Path, python_exe: Path) -> None:
    """Minimal PEP 427 pure-Python wheel unpacker fallback when ``uv`` is unavailable."""
    shebang = _format_python_shebang(python_exe)
    with zipfile.ZipFile(wheel_path, "r") as zf:
        dist_info_dirs: set[str] = set()
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = Path(info.filename)
            parts = rel.parts
            if not parts or rel.is_absolute() or ".." in parts:
                continue
            first_part = parts[0]
            if first_part.endswith(".data") and len(parts) >= 3:
                section = parts[1]
                sub_rel = Path(*parts[2:])
                if section in ("purelib", "platlib"):
                    dest = site_packages / sub_rel
                elif section == "scripts":
                    dest = bin_dir / sub_rel
                else:
                    continue
            else:
                if first_part.endswith(".dist-info"):
                    dist_info_dirs.add(first_part)
                dest = site_packages / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            data = zf.read(info)
            if dest.parent == bin_dir and data.startswith(b"#!python"):
                nl = data.find(b"\n")
                rest = data[nl + 1 :] if nl >= 0 else b""
                data = shebang + rest
            dest.write_bytes(data)
            if dest.parent == bin_dir:
                os.chmod(dest, 0o755)

        # Materialize console_scripts from entry_points.txt
        for di in dist_info_dirs:
            ep_path = site_packages / di / "entry_points.txt"
            if not ep_path.is_file():
                continue
            in_console = False
            for raw_line in ep_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("[") and line.endswith("]"):
                    in_console = line == "[console_scripts]"
                    continue
                if in_console and "=" in line:
                    script_name, target = [x.strip() for x in line.split("=", 1)]
                    mod_name, _, func_name = target.partition(":")
                    if not mod_name or not func_name:
                        continue
                    script_path = bin_dir / script_name
                    body = (
                        f"import sys\n"
                        f"from {mod_name} import {func_name}\n"
                        f"if __name__ == '__main__':\n"
                        f"    sys.exit({func_name}())\n"
                    ).encode()
                    script_path.write_bytes(shebang + body)
                    os.chmod(script_path, 0o755)


def _rewrite_bin_shebangs(bin_dir: Path, old_root: Path, new_root: Path) -> None:
    """Fix staged temp directory paths inside generated console-script headers (single-line & sh trampoline)."""
    old_prefix = str(old_root).encode("utf-8")
    new_prefix = str(new_root).encode("utf-8")
    final_py = new_root / "bin" / "python"
    for entry in bin_dir.iterdir():
        if entry.is_symlink() or not entry.is_file():
            continue
        try:
            raw = entry.read_bytes()
        except OSError:
            continue
        if not raw.startswith(b"#!"):
            continue
        lines = raw.splitlines(keepends=True)
        if not lines:
            continue
        if lines[0].strip() == b"#!/bin/sh" and len(lines) >= 2 and old_prefix in lines[1]:
            lines[1] = lines[1].replace(old_prefix, new_prefix)
            entry.write_bytes(b"".join(lines))
            continue
        if old_prefix in lines[0]:
            replaced_first = lines[0].replace(old_prefix, new_prefix)
            if len(replaced_first.strip()) > _SHEBANG_MAX_LEN + 2:
                entry.write_bytes(_format_python_shebang(final_py) + b"".join(lines[1:]))
            else:
                lines[0] = replaced_first
                entry.write_bytes(b"".join(lines))


def _install_wheels_into_venv(
    *,
    tmp_dir: Path,
    final_dir: Path,
    site_packages: Path,
    wheels: Sequence[Path],
    find_uv_fn: Callable[[], str | None] | None = None,
) -> None:
    tmp_python = tmp_dir / "bin" / "python"
    bin_dir = tmp_dir / "bin"
    uv_bin = (find_uv_fn or _find_uv_binary)()
    if uv_bin is not None:
        env = _clean_probe_env()
        env["UV_LINK_MODE"] = "copy"
        subprocess.run(
            [
                uv_bin,
                "pip",
                "install",
                "--python",
                str(tmp_python),
                "--no-deps",
                "--no-cache",
                *[str(Path(w).resolve()) for w in wheels],
            ],
            cwd="/",
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        _rewrite_bin_shebangs(bin_dir, tmp_dir, final_dir)
    else:
        for whl in wheels:
            _install_wheel_pure_python(Path(whl).resolve(), site_packages, bin_dir, final_dir / "bin" / "python")


def create_thin_overlay_venv(
    target_dir: Path,
    *,
    base_python: Path | str,
    wheels: Sequence[Path],
    role: str,
    overlay_id: str,
    allow_base_residuals: bool = False,
    find_uv_fn: Callable[[], str | None] | None = None,
) -> Path:
    """Atomically create (or reuse) a read-only frozen Thin Overlay Venv bound to ``base_python``."""
    target_dir = _abspath_keep_symlink(target_dir)
    if not wheels:
        raise OverlayError(f"No wheels provided when creating Thin Overlay Venv for role={role!r}")

    if overlay_dir_for_python(base_python) is not None:
        raise OverlayError(
            f"Refusing to chain Thin Overlay onto another Thin Overlay Python ({base_python}); "
            "pass the underlying base venv Python instead."
        )

    base_info = inspect_base_venv(base_python)
    residuals = assert_clean_base_venv(base_info, role=role, allow_base_residuals=allow_base_residuals)

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target_dir.parent / f".{target_dir.name}.lock"

    with _flock_path(lock_path, exclusive=True):
        binding_path = target_dir / OVERLAY_BINDING_FILENAME
        target_py = target_dir / "bin" / "python"
        if binding_path.is_file() and target_py.exists():
            existing = json.loads(binding_path.read_text(encoding="utf-8"))
            if (
                existing.get("overlay_id") == overlay_id
                and existing.get("base_venv_sha8") == base_info.base_venv_sha8
                and existing.get("role") == role
            ):
                return target_py
            raise OverlayIntegrityError(
                f"Existing Thin Overlay binding at {target_dir} does not match "
                f"(overlay_id={overlay_id!r}, base_venv_sha8={base_info.base_venv_sha8!r}, role={role!r})"
            )

        tmp_dir = target_dir.parent / f".{target_dir.name}.{uuid4().hex[:8]}.tmp"
        try:
            bin_dir = tmp_dir / "bin"
            bin_dir.mkdir(parents=True, exist_ok=False)
            site_packages = tmp_dir / "lib" / base_info.py_subdir / "site-packages"
            site_packages.mkdir(parents=True, exist_ok=True)
            lib64 = tmp_dir / "lib64"
            if not lib64.exists():
                os.symlink("lib", lib64)

            py_minor_name = base_info.py_subdir
            for link_name in ("python", "python3", py_minor_name):
                link_path = bin_dir / link_name
                if not link_path.exists():
                    os.symlink(str(base_info.real_executable), link_path)

            inc_sys = "true" if base_info.include_system_site_packages else "false"
            (tmp_dir / "pyvenv.cfg").write_text(
                f"home = {base_info.home_dir}\n"
                f"implementation = CPython\n"
                f"version_info = {base_info.version_info}\n"
                f"include-system-site-packages = {inc_sys}\n",
                encoding="utf-8",
            )

            _install_wheels_into_venv(
                tmp_dir=tmp_dir,
                final_dir=target_dir,
                site_packages=site_packages,
                wheels=wheels,
                find_uv_fn=find_uv_fn,
            )

            pth_lines = [f"import site; site.addsitedir({str(sp)!r})" for sp in base_info.site_packages]
            (site_packages / _BASE_ENV_PTH_NAME).write_text("\n".join(pth_lines) + "\n", encoding="utf-8")

            binding_meta = {
                "schema_version": OVERLAY_SCHEMA_VERSION,
                "overlay_id": overlay_id,
                "role": role,
                "base_python": str(base_info.python_path),
                "base_prefix": str(base_info.prefix),
                "base_site_packages": [str(sp) for sp in base_info.site_packages],
                "base_venv_sha8": base_info.base_venv_sha8,
                "version_info": base_info.version_info,
                "py_subdir": base_info.py_subdir,
                "wheels": [{"name": Path(w).name, "sha256": _file_sha256(Path(w))} for w in wheels],
                "allow_base_residuals": bool(allow_base_residuals),
                "base_residuals": residuals,
                "created_at_utc": datetime.now(UTC).isoformat(),
                "readonly_frozen": True,
            }
            _write_json_atomic(tmp_dir / OVERLAY_BINDING_FILENAME, binding_meta)

            _freeze_tree_readonly(site_packages)
            _chmod_strip_write(tmp_dir / "pyvenv.cfg")
            _chmod_strip_write(tmp_dir / OVERLAY_BINDING_FILENAME)

            _atomic_replace_directory(tmp_dir, target_dir)
        except BaseException:
            _rmtree_readonly(tmp_dir)
            raise

    return target_dir / "bin" / "python"


def _classify_wheel_role(wheel_name: str) -> str:
    lower = wheel_name.lower()
    if lower.startswith("pi_rua_runtime-"):
        return "native"
    if lower.startswith(("robot_dashboard-", "robot_viewer-")):
        return "dashboard"
    if lower.startswith(("pi_rua-", "robot_model_adapter-", "robot_exp_runner-")):
        return "planner"
    return "extra"


def _select_wheels_for_role(overlay_dir: Path, role: Literal["planner", "native"]) -> list[Path]:
    wheels_dir = overlay_dir / "wheels"
    if not wheels_dir.is_dir():
        raise OverlayIntegrityError(f"Missing wheels/ directory in overlay snapshot: {overlay_dir}")
    all_wheels = sorted(p for p in wheels_dir.glob("*.whl") if p.is_file())
    if role == "native":
        selected = [w for w in all_wheels if _classify_wheel_role(w.name) == "native"]
        if not selected:
            raise OverlayIntegrityError(f"Missing pi_rua_runtime wheel in {wheels_dir}")
        return selected
    if role == "planner":
        selected = [w for w in all_wheels if _classify_wheel_role(w.name) == "planner"]
        pi_rua_wheels = [
            w
            for w in selected
            if w.name.lower().startswith("pi_rua-") and not w.name.lower().startswith("pi_rua_runtime-")
        ]
        has_core = {
            "pi_rua": bool(pi_rua_wheels),
            "exp_runner": (
                any(_wheel_contains_package(w, "exp_runner") for w in pi_rua_wheels)
                or any(w.name.lower().startswith("robot_exp_runner-") for w in selected)
            ),
        }
        missing = [k for k, ok in has_core.items() if not ok]
        if missing:
            raise OverlayIntegrityError(f"Missing required planner wheel(s) {missing} in {wheels_dir}")
        return selected
    raise ValueError(f"Unsupported overlay role: {role!r}")


def _git_short_head(root: Path) -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short=8", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except OSError:
        pass
    return None


def _ensure_role_overlay_unlocked(
    ov_dir: Path,
    *,
    role: Literal["planner", "native"],
    base_python: Path | str,
    label: str | None = None,
    allow_base_residuals: bool = False,
    find_uv_fn: Callable[[], str | None] | None = None,
) -> Path:
    """Bind a role Thin Overlay Venv assuming caller already holds shared `.overlays.lock`."""
    manifest_path = ov_dir / OVERLAY_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise OverlayIntegrityError(f"Missing {OVERLAY_MANIFEST_FILENAME} in overlay directory: {ov_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    overlay_id = str(manifest["overlay_id"])
    wheels = _select_wheels_for_role(ov_dir, role)

    existing_ov = overlay_dir_for_python(base_python)
    if existing_ov is not None:
        if existing_ov == ov_dir:
            py_abs = _abspath_keep_symlink(base_python)
            bind_doc = json.loads((py_abs.parent.parent / OVERLAY_BINDING_FILENAME).read_text(encoding="utf-8"))
            if bind_doc.get("role") == role and bind_doc.get("overlay_id") == overlay_id:
                return py_abs
        raise OverlayError(
            f"Cannot bind Thin Overlay onto Python from another overlay ({base_python} belongs to {existing_ov}); "
            "pass the underlying base venv Python instead."
        )

    base_info = inspect_base_venv(base_python)
    if role == "planner":
        with _flock_path(ov_dir / ".planner_select.lock", exclusive=True):
            primary = ov_dir / "planner"
            primary_bind = primary / OVERLAY_BINDING_FILENAME
            if not primary.exists():
                return create_thin_overlay_venv(
                    primary,
                    base_python=base_python,
                    wheels=wheels,
                    role=role,
                    overlay_id=overlay_id,
                    allow_base_residuals=allow_base_residuals,
                    find_uv_fn=find_uv_fn,
                )
            if primary_bind.is_file():
                existing = json.loads(primary_bind.read_text(encoding="utf-8"))
                if existing.get("base_venv_sha8") == base_info.base_venv_sha8:
                    assert_clean_base_venv(base_info, role=role, allow_base_residuals=allow_base_residuals)
                    return primary / "bin" / "python"
        safe_lbl = _sanitize_label(label or "planner")
        target_dir = ov_dir / "planner_alt" / f"{safe_lbl}_{base_info.base_venv_sha8}"
        return create_thin_overlay_venv(
            target_dir,
            base_python=base_python,
            wheels=wheels,
            role=role,
            overlay_id=overlay_id,
            allow_base_residuals=allow_base_residuals,
            find_uv_fn=find_uv_fn,
        )

    safe_lbl = _sanitize_label(label or "native")
    target_dir = ov_dir / "native" / f"{safe_lbl}_{base_info.base_venv_sha8}"
    return create_thin_overlay_venv(
        target_dir,
        base_python=base_python,
        wheels=wheels,
        role=role,
        overlay_id=overlay_id,
        allow_base_residuals=allow_base_residuals,
        find_uv_fn=find_uv_fn,
    )


def publish_overlay_snapshot(
    root: Path,
    *,
    wheels: Sequence[Path],
    overlay_root: Path | None = None,
    runtime_cfg: dict[str, Any] | None = None,
    planner_base_python: Path | str | None = None,
    allow_base_residuals: bool = False,
    overlay_id: str | None = None,
    update_latest: bool = True,
    find_uv_fn: Callable[[], str | None] | None = None,
) -> dict[str, Any]:
    """Publish a new immutable overlay snapshot, optionally bind ``planner/``, and atomically flip ``LATEST``."""
    root = Path(root).resolve()
    ov_root = (
        Path(overlay_root).expanduser().resolve()
        if overlay_root is not None
        else resolve_overlay_root(root, runtime_cfg)
    )
    ov_root.mkdir(parents=True, exist_ok=True)

    wheel_paths = [Path(w).expanduser().resolve() for w in wheels]
    for wp in wheel_paths:
        if not wp.is_file():
            raise FileNotFoundError(f"Missing wheel file for overlay publish: {wp}")

    src_hashes = compute_workspace_source_hashes(root)
    _verify_wheels_match_workspace_source(root, wheel_paths, src_hashes)
    git_head = _git_short_head(root)
    short_tag = (git_head or src_hashes["harness_source_hash"][:8])[:8]

    with _flock_path(ov_root / ".overlays.lock", exclusive=False):
        with _flock_path(ov_root / ".publish.lock", exclusive=True):
            utc_now = datetime.now(UTC)
            chosen_id = overlay_id
            if chosen_id is None:
                base_id = f"build_{utc_now.strftime('%Y%m%dT%H%M%SZ')}_{short_tag}"
                chosen_id = base_id
                while (ov_root / chosen_id).exists():
                    chosen_id = f"{base_id}_{uuid4().hex[:6]}"
            final_dir = ov_root / chosen_id
            if final_dir.exists():
                raise OverlayError(f"Overlay snapshot already exists (snapshots are immutable): {final_dir}")

            stage_dir = ov_root / f".{chosen_id}.{uuid4().hex[:8]}.tmp"
            try:
                wheels_out = stage_dir / "wheels"
                wheels_out.mkdir(parents=True, exist_ok=False)
                wheel_meta: dict[str, dict[str, Any]] = {}
                for wp in sorted(wheel_paths, key=lambda p: p.name):
                    dest = wheels_out / wp.name
                    shutil.copyfile(wp, dest)
                    wheel_meta[wp.name] = {
                        "sha256": _file_sha256(dest),
                        "size_bytes": dest.stat().st_size,
                        "role": _classify_wheel_role(wp.name),
                    }

                manifest: dict[str, Any] = {
                    "schema_version": OVERLAY_SCHEMA_VERSION,
                    "overlay_id": chosen_id,
                    "built_at_utc": utc_now.isoformat(),
                    "git_head": git_head,
                    "workspace_root": str(root),
                    "harness_version": src_hashes["harness_version"],
                    "harness_source_hash": src_hashes["harness_source_hash"],
                    "model_adapter_source_hash": src_hashes.get("model_adapter_source_hash"),
                    "exp_runner_source_hash": src_hashes.get("exp_runner_source_hash"),
                    "packages": src_hashes["packages"],
                    "wheels": wheel_meta,
                }
                _write_json_atomic(stage_dir / OVERLAY_MANIFEST_FILENAME, manifest)
                _freeze_tree_readonly(wheels_out)
                _chmod_strip_write(stage_dir / OVERLAY_MANIFEST_FILENAME)
                _atomic_replace_directory(stage_dir, final_dir)
            except BaseException:
                _rmtree_readonly(stage_dir)
                raise

            planner_py: Path | None = None
            if planner_base_python is not None:
                planner_py = _ensure_role_overlay_unlocked(
                    final_dir,
                    role="planner",
                    base_python=planner_base_python,
                    allow_base_residuals=allow_base_residuals,
                    find_uv_fn=find_uv_fn,
                )

            if update_latest:
                tmp_link = ov_root / f".{LATEST_LINK_NAME}.{uuid4().hex[:8]}.tmp"
                try:
                    os.symlink(final_dir.name, tmp_link)
                    os.replace(tmp_link, ov_root / LATEST_LINK_NAME)
                finally:
                    if tmp_link.is_symlink() or tmp_link.exists():
                        tmp_link.unlink(missing_ok=True)

    return {
        "overlay_id": chosen_id,
        "overlay_dir": str(final_dir),
        "latest_link": str(ov_root / LATEST_LINK_NAME) if update_latest else None,
        "planner_python": str(planner_py) if planner_py is not None else None,
        "manifest": manifest,
    }


def ensure_role_overlay(
    overlay_dir: Path | str,
    *,
    role: Literal["planner", "native"],
    base_python: Path | str,
    label: str | None = None,
    allow_base_residuals: bool = False,
    find_uv_fn: Callable[[], str | None] | None = None,
) -> Path:
    """Lazily bind a Thin Overlay Venv for ``(role, base_venv_sha8)`` inside an immutable overlay snapshot."""
    ov_dir = Path(overlay_dir).expanduser().resolve()
    with _flock_path(ov_dir.parent / ".overlays.lock", exclusive=False):
        return _ensure_role_overlay_unlocked(
            ov_dir,
            role=role,
            base_python=base_python,
            label=label,
            allow_base_residuals=allow_base_residuals,
            find_uv_fn=find_uv_fn,
        )
