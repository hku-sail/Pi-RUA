"""Versioned runtime records; deployment never repairs an installation."""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from pi_rua.core.env import runtime_env
from pi_rua.core.version import __version__
from pi_rua.runtime.artifacts.run import write_json_atomic
from pi_rua.runtime.telemetry.logging import get_logger

from .config import Runtime, environment_options
from .process import clean_python_env

RUNTIME_SCHEMA_VERSION = 2
RUNTIME_DIR_PREFIX = "v2"
_LEGACY_CACHE_HINT_LOGGED = False


def cache_root(args) -> Path:
    global _LEGACY_CACHE_HINT_LOGGED
    path = getattr(args, 'cache_dir', None) if not isinstance(args, (str, Path)) else args
    path = path or runtime_env('CACHE_DIR')
    if path:
        return Path(path).expanduser().absolute()
    default_root = Path.home() / '.cache' / 'pi-rua'
    legacy_root = Path.home() / '.cache' / 'uni-robot-agent'
    if not default_root.exists() and legacy_root.exists():
        if not _LEGACY_CACHE_HINT_LOGGED:
            _LEGACY_CACHE_HINT_LOGGED = True
            get_logger("deployment").info(
                "Using legacy runtime cache at %s; move or migrate to %s when convenient.",
                legacy_root,
                default_root,
            )
        return legacy_root.expanduser().absolute()
    return default_root.expanduser().absolute()


def runtime_root(args, recipe) -> Path:
    """Decoupled runtime directory keyed ONLY by recipe digest (never harness minor version)."""
    return cache_root(args) / recipe.name / f'{RUNTIME_DIR_PREFIX}-{recipe.digest[:16]}'


@contextmanager
def runtime_lock(root: Path, timeout: float = 14400):
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.prepare.lock').open('a') as lock:
        # One producer publishes this immutable recipe/version; processes may read the old record.
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError as exc:
                if time.monotonic() >= deadline:
                    raise TimeoutError('Timed out waiting for another setup process') from exc
                time.sleep(.1)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def read_runtime(args, recipe) -> Runtime:
    root = runtime_root(args, recipe)
    path = root / 'runtime.json'
    if not path.is_file():
        raise ValueError(
            f'Runtime {recipe.name} is not prepared at {root}. '
            f'Run "./exp env install {recipe.settings.get("profile") or recipe.name}" or pi-rua setup.'
        )
    data = json.loads(path.read_text())
    schema_version = data.pop('schema_version', None)
    if schema_version not in (1, RUNTIME_SCHEMA_VERSION):
        raise ValueError('Unsupported runtime record version; rerun setup')
    runtime = Runtime(**{**data, 'root': Path(data['root'])})
    if runtime.recipe_digest != recipe.digest:
        raise ValueError('Runtime recipe digest mismatch; rerun setup')
    # v2 base-venv runtimes are decoupled from harness minor version bumps (UE-ADR-05).
    if schema_version == 1 and runtime.package_version != __version__:
        raise ValueError('Legacy v1 runtime version mismatch; rerun setup to upgrade to decoupled v2 base venv')
    if not Path(runtime.python).is_file():
        raise ValueError('Prepared interpreter is missing; rerun setup')
    return runtime


def runtime_for(args, recipe, adapter) -> Runtime:
    if getattr(args, 'runtime_python', None):
        python = str(Path(args.runtime_python).expanduser().absolute())
        if not Path(python).is_file():
            raise ValueError('--runtime-python must be an existing interpreter')
        data = adapter.external_data(args)
        return Runtime(recipe.name, python, recipe.digest, __version__, runtime_root(args, recipe),
                       data, environment_options(getattr(args, 'runtime_env', []) or []))
    runtime = read_runtime(args, recipe)
    if any(getattr(args, name, None) for name in ('native_root', 'assets_dir', 'checkpoint', 'worker_python')):
        raise ValueError('Runtime path overrides require --runtime-python; otherwise use the prepared manifest')
    expected = getattr(args, 'checkpoint_sha256', None)
    if expected and expected != runtime.data.get('checkpoint_sha256'):
        raise ValueError('Checkpoint SHA256 differs from the prepared runtime')
    return replace(runtime, environment={**runtime.environment, **environment_options(getattr(args, 'runtime_env', []) or [])})


def check_python(
    python,
    imports=(),
    *,
    environment=None,
    timeout: float = 120,
    require_harness: bool = True,
) -> dict[str, Any]:
    """Verify interpreter imports; skips harness version check for clean base venvs (``require_harness=False``)."""
    if require_harness:
        script = (
            'import importlib,json,sys; '
            'from pi_rua import __version__; '
            'names=json.loads(sys.argv[1]); '
            '[importlib.import_module(n) for n in names]; '
            'print(json.dumps(dict(python=sys.version.split()[0],package_version=__version__)))'
        )
        check_imports = ['pi_rua.runtime.transport.hosting', *imports]
    else:
        script = (
            'import importlib,json,sys; '
            'names=json.loads(sys.argv[1]); '
            '[importlib.import_module(n) for n in names]; '
            'print(json.dumps(dict(python=sys.version.split()[0],package_version=None)))'
        )
        check_imports = list(imports)

    env = clean_python_env(os.environ, environment)
    result = subprocess.run(
        [str(python), '-c', script, json.dumps(check_imports)],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd='/',
    )
    if result.returncode:
        raise RuntimeError(f'Runtime import check failed: {result.stderr[-3000:]}')
    info = json.loads(result.stdout.strip().splitlines()[-1])
    if require_harness and info['package_version'] != __version__:
        raise ValueError(f'Runtime needs pi-rua-runtime=={__version__}, found {info["package_version"]}')
    return info


def publish_runtime(runtime: Runtime, validation: dict[str, Any]) -> None:
    write_json_atomic(runtime.root / 'validation.json', validation)
    record = runtime.record()
    record['schema_version'] = RUNTIME_SCHEMA_VERSION
    write_json_atomic(runtime.root / 'runtime.json', record)


def query_python(python, code, *arguments, environment=None, timeout: float = 120):
    result = subprocess.run(
        [str(python), '-c', code, *map(str, arguments)],
        env=clean_python_env(os.environ, environment),
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd='/',
    )
    if result.returncode:
        raise RuntimeError(f'Runtime query failed: {result.stderr[-3000:]}')
    return json.loads(result.stdout.strip().splitlines()[-1])


def list_runtimes(cache_dir: Path | str | None = None) -> list[dict[str, Any]]:
    """Enumerate all prepared runtime records under ``cache_dir``."""
    root = cache_root(cache_dir)
    if not root.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for recipe_dir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith('.')):
        for ver_dir in sorted(p for p in recipe_dir.iterdir() if p.is_dir() and not p.name.startswith('.')):
            manifest_path = ver_dir / 'runtime.json'
            if not manifest_path.is_file():
                continue
            try:
                raw = json.loads(manifest_path.read_text(encoding='utf-8'))
            except Exception:
                continue
            if not isinstance(raw, dict):
                continue
            py_path = raw.get('python')
            py_str = py_path if isinstance(py_path, str) and py_path else None
            raw_data = raw.get('data')
            data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else {}
            entries.append(
                {
                    'name': raw.get('name') or recipe_dir.name,
                    'dir_name': ver_dir.name,
                    'root': str(ver_dir.resolve()),
                    'python': py_str,
                    'python_exists': bool(py_str and Path(py_str).is_file()),
                    'recipe_digest': raw.get('recipe_digest'),
                    'package_version': raw.get('package_version'),
                    'schema_version': raw.get('schema_version'),
                    'base_venv_only': bool(data.get('base_venv_only', False)),
                    'validation_exists': (ver_dir / 'validation.json').is_file(),
                }
            )
    return entries


def _is_under_any(path: Path, protected: set[Path]) -> bool:
    resolved = path.resolve()
    for p in protected:
        try:
            if resolved == p or p.is_relative_to(resolved) or resolved.is_relative_to(p):
                return True
        except ValueError:
            continue
    return False


def clean_unused_runtimes(
    cache_dir: Path | str | None = None,
    *,
    active_digests: set[str] | None = None,
    protected_roots: set[Path] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Remove stale runtime directories whose ``recipe_digest`` is no longer active.

    Preserves active env AND non-env service runtimes (perception), any base venv
    referenced by kept/protected Thin Overlays (``protected_roots``), and any runtime
    currently locked by ``.prepare.lock``.
    """
    root = cache_root(cache_dir)
    if active_digests is None:
        from .registry import discover_service_recipe_digests, list_env_specs
        active_digests = {spec.recipe.digest for spec in list_env_specs()} | discover_service_recipe_digests()

    prot_set = {Path(p).expanduser().resolve() for p in (protected_roots or set())}
    kept: list[str] = []
    deleted: list[str] = []
    skipped_busy: list[str] = []
    if not root.is_dir():
        return {'cache_dir': str(root), 'kept': kept, 'deleted': deleted, 'skipped_busy': skipped_busy, 'dry_run': dry_run}

    for recipe_dir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith('.')):
        for ver_dir in sorted(p for p in recipe_dir.iterdir() if p.is_dir() and not p.name.startswith('.')):
            if not (ver_dir / 'runtime.json').is_file() and not (ver_dir / 'prepare-request.json').is_file():
                continue
            raw: dict[str, Any] = {}
            if (ver_dir / 'runtime.json').is_file():
                try:
                    loaded = json.loads((ver_dir / 'runtime.json').read_text(encoding='utf-8'))
                    if isinstance(loaded, dict):
                        raw = loaded
                except Exception:
                    raw = {}
            digest_val = raw.get('recipe_digest')
            is_active = bool(digest_val and digest_val in active_digests and ver_dir.name == f'{RUNTIME_DIR_PREFIX}-{digest_val[:16]}')
            if is_active or _is_under_any(ver_dir, prot_set):
                kept.append(str(ver_dir))
                continue

            # Hold non-blocking LOCK_EX across the delete check/operation to eliminate TOCTOU race.
            lock_path = ver_dir / '.prepare.lock'
            fd = -1
            try:
                if lock_path.exists():
                    fd = os.open(str(lock_path), os.O_RDWR)
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        skipped_busy.append(str(ver_dir))
                        continue
                if not dry_run:
                    shutil.rmtree(ver_dir)
                deleted.append(str(ver_dir))
            finally:
                if fd >= 0:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    except OSError:
                        pass
                    try:
                        os.close(fd)
                    except OSError:
                        pass

    return {
        'cache_dir': str(root),
        'kept': kept,
        'deleted': deleted,
        'skipped_busy': skipped_busy,
        'dry_run': dry_run,
    }
