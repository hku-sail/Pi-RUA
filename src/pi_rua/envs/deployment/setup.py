"""Explicit installation only: never invoked from deploy or run."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from collections.abc import Callable
from email.parser import BytesParser
from fnmatch import fnmatch
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

from pi_rua.core.version import __version__
from pi_rua.runtime.artifacts.run import write_json_atomic

from .config import Runtime, SetupConfig, environment_options
from .process import OwnedProcess, clean_python_env
from .runtime import publish_runtime, read_runtime, runtime_lock, runtime_root

_PLANNER_ONLY_DEPS = frozenset({"openai-codex", "claude-agent-sdk"})
_DEFAULT_RUNTIME_THIRD_PARTY_DEPS: tuple[str, ...] = (
    "rich>=13.0.0",
    "huggingface-hub>=0.28,<2",
    "numpy>=1.24",
    "pillow>=10",
    "pydantic>=2,<3",
    "PyYAML>=6,<7",
    "jsonschema>=4.18",
    "httpx>=0.28,<1",
    "fastapi>=0.115,<1",
    "uvicorn>=0.29,<1",
)


def runtime_third_party_dependencies() -> tuple[str, ...]:
    """Return third-party packages required by ``pi-rua-runtime`` (excluding self & planner SDKs)."""
    import importlib.metadata as importlib_metadata

    for dist_name in ("pi-rua-runtime", "pi-rua"):
        try:
            reqs = importlib_metadata.requires(dist_name)
        except importlib_metadata.PackageNotFoundError:
            continue
        if not reqs:
            continue
        resolved: list[str] = []
        for req in reqs:
            if "extra==" in req.replace(" ", ""):
                continue
            base = re.split(r"[<>=!~;\[\s]", req.strip(), maxsplit=1)[0].lower().replace("_", "-")
            if not base or base in _PLANNER_ONLY_DEPS or base.startswith("pi-rua"):
                continue
            resolved.append(req.strip())
        if resolved:
            return tuple(resolved)
    return _DEFAULT_RUNTIME_THIRD_PARTY_DEPS


def find_uv_binary() -> str | None:
    """Locate ``uv`` executable for fast base-venv provisioning."""
    found = shutil.which("uv")
    if found:
        return found
    home_uv = Path.home() / ".local" / "bin" / "uv"
    if home_uv.is_file() and os.access(home_uv, os.X_OK):
        return str(home_uv)
    return None


def load_asset_mirrors(explicit: dict[str, str] | None = None) -> dict[str, str]:
    """Merge ``ROBOT_GPT_ASSET_MIRROR_MAP`` (JSON object) with explicit mirror overrides."""
    mirrors: dict[str, str] = {}
    raw_env = os.environ.get("ROBOT_GPT_ASSET_MIRROR_MAP", "").strip()
    if raw_env:
        parsed = json.loads(raw_env)
        if not isinstance(parsed, dict):
            raise ValueError("ROBOT_GPT_ASSET_MIRROR_MAP must be a JSON object mapping URL prefixes")
        for k, v in parsed.items():
            mirrors[str(k)] = str(v)
    if explicit:
        for k, v in explicit.items():
            if v is not None:
                mirrors[str(k)] = str(v)
    return mirrors


def rewrite_asset_url(url: str, mirrors: dict[str, str] | None = None) -> str:
    """Rewrite an asset or repository URL using longest-prefix match in ``mirrors``."""
    merged = load_asset_mirrors(mirrors)
    if not merged:
        return url
    for prefix in sorted(merged, key=len, reverse=True):
        if prefix and prefix != "HF_ENDPOINT" and url.startswith(prefix):
            return merged[prefix] + url[len(prefix) :]
    return url


def _resolve_local_asset_cache(args) -> Path | None:
    raw = getattr(args, "local_asset_cache", None) or os.environ.get("ROBOT_GPT_LOCAL_ASSET_CACHE")
    if not raw:
        return None
    return Path(str(raw)).expanduser().resolve()


class Preparation:
    def __init__(self, args, recipe, root, *, report=print):
        self.args, self.recipe, self.root = args, recipe, root
        self.report = report
        self.python = root / 'venv/bin/python'
        self.uv_bin = find_uv_binary()
        self.asset_mirrors = load_asset_mirrors(getattr(args, 'asset_mirrors', None))
        self.local_asset_cache = _resolve_local_asset_cache(args)
        self.environment = {
            'PYTHONNOUSERSITE': '1',
            'PYTHONSAFEPATH': '1',
            'UV_LINK_MODE': 'copy',
            **environment_options(getattr(args, 'runtime_env', []) or []),
        }
        hf_ep = (
            self.asset_mirrors.get('HF_ENDPOINT')
            or self.asset_mirrors.get('https://huggingface.co')
            or self.asset_mirrors.get('https://huggingface.co/')
        )
        if hf_ep:
            self.environment['HF_ENDPOINT'] = str(hf_ep).rstrip('/')
        self.log = root / 'setup.log'
        self.data: dict = {}
        self.wheel = getattr(args, 'wheel', None)
        self.constraints = root / 'constraints.txt'
        constraints = recipe.settings.get('constraints', [])
        if constraints:
            self.constraints.write_text('\n'.join(constraints) + '\n')
        self.deadline = time.monotonic() + float(getattr(args, 'setup_timeout_s', 14400))

    def command(self, command, *, cwd=None, environment=None):
        process = OwnedProcess(
            command,
            cwd=cwd,
            log_path=self.log,
            environment={**self.environment, **(environment or {})},
            isolate_python=True,
        )
        process.start()
        try:
            proc = process.process
            if proc is None:
                raise RuntimeError('Preparation process did not start')
            code = proc.wait(timeout=max(.01, self.deadline - time.monotonic()))
            if code:
                raise RuntimeError(f'Preparation command exited {code}; see {self.log}')
        finally:
            process.close()

    def step(self, name, operation):
        marker = self.root / 'steps' / (name + '.json')
        if marker.exists():
            return json.loads(marker.read_text())['result']
        if self.report is not None:
            self.report(f'Preparing {self.recipe.name}: {name}')
        value = operation()
        write_json_atomic(marker, dict(result=value))
        return value

    def create_python(self):
        def create():
            base = str(getattr(self.args, 'python', None) or self.recipe.settings.get('python', sys.executable))
            if self.uv_bin:
                # uv venv resolves both paths and version specifiers (e.g. "3.11" or "python3.11").
                self.command([self.uv_bin, 'venv', '--python', base, str(self.root / 'venv')])
            else:
                if not shutil.which(base) and not Path(base).is_file():
                    raise ValueError(f'Required interpreter {base} is unavailable; supply --python')
                self.command([base, '-m', 'venv', str(self.root / 'venv')])
            return str(self.python)
        self.step('venv', create)

    def pip(self, *requirements, options=()):
        constraints = ['--constraint', str(self.constraints)] if self.constraints.is_file() else []
        opt_list = list(map(str, options))
        if self.uv_bin:
            # uv defaults to first-index matching; match pip behavior when --extra-index-url is passed.
            if '--extra-index-url' in opt_list and '--index-strategy' not in opt_list:
                opt_list = ['--index-strategy', 'unsafe-best-match', *opt_list]
            self.command(
                [
                    self.uv_bin,
                    'pip',
                    'install',
                    '--python',
                    str(self.python),
                    *constraints,
                    *opt_list,
                    *map(str, requirements),
                ]
            )
        else:
            self.command([str(self.python), '-m', 'pip', 'install', *constraints, *opt_list, *map(str, requirements)])

    def check_dependencies(self):
        env = clean_python_env(os.environ, self.environment)
        cmd = (
            [self.uv_bin, 'pip', 'check', '--python', str(self.python)]
            if self.uv_bin
            else [str(self.python), '-m', 'pip', 'check']
        )
        result = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=max(.01, self.deadline - time.monotonic()),
        )
        if not result.returncode:
            return
        allowed = self.recipe.settings.get('dependency_exceptions', [])
        if self.uv_bin:
            reported = _parse_uv_check_lines(result.stdout + '\n' + result.stderr)
            if not reported or any(not _matches_dependency_exception(line, allowed) for line in reported):
                raise RuntimeError('Runtime dependencies are inconsistent: ' + result.stdout + result.stderr)
        else:
            reported = [line.strip() for line in result.stdout.splitlines() if line.strip()]
            if not reported or result.stderr or any(line not in allowed for line in reported):
                raise RuntimeError('Runtime dependencies are inconsistent: ' + result.stdout + result.stderr)
        self.data['dependency_exceptions'] = reported

    def freeze_installed(self) -> str:
        env = clean_python_env(os.environ, self.environment)
        cmd = (
            [self.uv_bin, 'pip', 'freeze', '--python', str(self.python)]
            if self.uv_bin
            else [str(self.python), '-m', 'pip', 'freeze', '--all']
        )
        return subprocess.check_output(cmd, env=env, text=True)

    def install_harness(self):
        wheel = self.wheel
        requirement = str(wheel.expanduser().absolute()) if wheel else f'pi-rua-runtime=={__version__}'
        if wheel and (not wheel.is_file() or wheel.suffix != '.whl'):
            raise ValueError('--wheel must be an existing wheel')
        self.pip(requirement)

    def install_runtime_dependencies(self):
        """Install third-party runtime dependencies needed by Thin Overlay without installing workspace code."""
        deps = runtime_third_party_dependencies()
        if deps:
            self.pip(*deps)

    def git(self, url, revision, target, *, submodules=False):
        target = Path(target)
        effective_url = rewrite_asset_url(str(url), self.asset_mirrors)
        if not (target / '.git').exists():
            self.command(['git', 'clone', '--no-checkout', effective_url, str(target)])
        else:
            # Keep origin synced when asset_mirrors changed across retries or --force runs.
            self.command(['git', '-C', str(target), 'remote', 'set-url', 'origin', effective_url])
        self.command(['git', '-C', str(target), 'fetch', 'origin', revision])
        self.command(['git', '-C', str(target), 'checkout', '--detach', revision])
        if submodules:
            self.command(['git', '-C', str(target), 'submodule', 'update', '--init', '--recursive'])
        return str(target)

    def snapshot(self, repo_id, revision, target, *, repo_type='dataset', patterns=None):
        if not revision or revision in ('main', 'master'):
            raise ValueError('Downloads require an immutable Hub revision')
        target_path = Path(target)
        # Check pre-downloaded local_asset_cache before hitting HuggingFace Hub.
        if self.local_asset_cache is not None:
            cache_slug = f"{str(repo_id).replace('/', '__')}@{revision}"
            cached_dir = self.local_asset_cache / 'hf' / cache_slug
            if cached_dir.is_dir():
                if target_path.exists():
                    shutil.rmtree(target_path)
                if patterns:
                    _copy_matching_patterns(cached_dir, target_path, patterns)
                else:
                    shutil.copytree(cached_dir, target_path)
                return str(target_path)
        payload = json.dumps(dict(repo_id=repo_id, repo_type=repo_type, revision=revision,
                                  local_dir=str(target_path), allow_patterns=patterns))
        self.command([sys.executable, '-c',
            'import json,sys; from huggingface_hub import snapshot_download; snapshot_download(**json.loads(sys.argv[1]))',
            payload])
        return str(target_path)

    def _locate_local_cached_zip(self, url: str, digest: str, asset_name: str | None = None) -> Path | None:
        if self.local_asset_cache is None or not self.local_asset_cache.is_dir():
            return None
        candidates: list[Path] = [self.local_asset_cache / f'{digest}.zip']
        if asset_name:
            candidates.append(self.local_asset_cache / f'{asset_name}_{digest[:12]}.zip')
            candidates.append(self.local_asset_cache / f'{asset_name}.zip')
        url_name = Path(urlsplit(url).path).name
        if url_name and url_name.endswith('.zip'):
            candidates.append(self.local_asset_cache / url_name)
        for cand in candidates:
            if cand.is_file():
                return cand
        return None

    def download_zip(self, url, digest, target, *, asset_name: str | None = None):
        archive = self.root / 'downloads' / (digest + '.zip')
        archive.parent.mkdir(parents=True, exist_ok=True)
        cached_local = self._locate_local_cached_zip(str(url), digest, asset_name=asset_name)
        if cached_local is not None:
            actual = file_hash(cached_local)
            if actual != digest:
                raise ValueError(
                    f'Local asset cache checksum mismatch for {cached_local}: expected {digest}, got {actual}'
                )
            source_archive = cached_local
        else:
            if not archive.exists():
                effective_url = rewrite_asset_url(str(url), self.asset_mirrors)
                partial = archive.with_suffix('.partial')
                with urllib.request.urlopen(effective_url, timeout=120) as response, partial.open('wb') as stream:
                    while chunk := response.read(8 * 1024 * 1024):
                        if time.monotonic() >= self.deadline:
                            raise TimeoutError('Setup download deadline exceeded')
                        stream.write(chunk)
                if file_hash(partial) != digest:
                    partial.unlink(missing_ok=True)
                    raise ValueError(f'Asset checksum mismatch: {effective_url}')
                partial.replace(archive)
            if file_hash(archive) != digest:
                raise ValueError(f'Cached asset checksum mismatch: {archive}')
            source_archive = archive

        destination = Path(target).resolve()
        destination.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(source_archive) as bundle:
            for member in bundle.infolist():
                if not (destination / member.filename).resolve().is_relative_to(destination):
                    raise ValueError('Asset archive contains a path outside its destination')
            if bundle.testzip() is not None:
                raise ValueError('Asset ZIP CRC check failed')
            bundle.extractall(destination)


_UV_CHECK_PREAMBLE = ("Using Python ", "Checked ", "Found ")
_UV_INCOMPAT_RE = re.compile(
    r"^The package `([^`]+)` requires `([^`]+)`, but `([^`]+)` is installed\.?$"
)
_PIP_INCOMPAT_RE = re.compile(
    r"^([^\s]+)\s+\S+\s+has requirement\s+([^,]+),\s+but you have\s+\S+\s+(\S+?)\.?$"
)


def _parse_uv_check_lines(output: str) -> list[str]:
    return [
        line.strip()
        for line in output.splitlines()
        if line.strip() and not line.strip().startswith(_UV_CHECK_PREAMBLE)
    ]


def _matches_dependency_exception(reported_line: str, allowed: list[str]) -> bool:
    if reported_line in allowed:
        return True
    m_uv = _UV_INCOMPAT_RE.match(reported_line)
    if not m_uv:
        return False
    pkg, req, actual = (x.strip().lower() for x in m_uv.groups())
    for item in allowed:
        m_pip = _PIP_INCOMPAT_RE.match(item.strip())
        if m_pip:
            a_pkg, a_req, a_act = (x.strip().lower() for x in m_pip.groups())
            if (pkg, req, actual) == (a_pkg, a_req, a_act):
                return True
    return False


def _copy_matching_patterns(src: Path, dst: Path, patterns: list[str] | tuple[str, ...]) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.rglob('*'):
        if not item.is_file():
            continue
        rel = item.relative_to(src).as_posix()
        if any(fnmatch(rel, pat) or (pat.endswith('/**') and rel.startswith(pat[:-2])) for pat in patterns):
            out = dst / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, out)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def validate_runtime_wheel(path):
    """Reject planner wheels and mismatched builds before any native installation."""
    if not path.is_file() or path.suffix != '.whl':
        raise ValueError('--wheel must be an existing pi-rua-runtime wheel')
    with zipfile.ZipFile(path) as archive:
        entries = [name for name in archive.namelist()
                   if len(name.split('/')) == 2 and name.endswith('.dist-info/METADATA')]
        if len(entries) != 1:
            raise ValueError('Runtime wheel must have exactly one distribution metadata record')
        metadata = BytesParser().parsebytes(archive.read(entries[0]))
    if metadata['Name'] != 'pi-rua-runtime' or metadata['Version'] != __version__:
        raise ValueError(f'--wheel requires pi-rua-runtime=={__version__}; '
                         f"received {metadata['Name']}=={metadata['Version']}")


def prepare(args, adapter, *, report=print):
    wheel = getattr(args, 'wheel', None)
    if wheel:
        validate_runtime_wheel(wheel)
    recipe = adapter.recipe(args)
    root = runtime_root(args, recipe)
    force = bool(getattr(args, 'force', False))
    install_harness_in_base = bool(wheel or getattr(args, 'install_harness', False))

    with runtime_lock(root, float(getattr(args, 'setup_timeout_s', 14400))):
        if force:
            for stale in (root / 'runtime.json', root / 'validation.json', root / 'prepare-request.json'):
                stale.unlink(missing_ok=True)
            for stale_dir in (root / 'steps', root / 'venv'):
                if stale_dir.exists():
                    shutil.rmtree(stale_dir)

        request: dict[str, Any] = {
            name: str(getattr(args, name)) if getattr(args, name, None) is not None else None
            for name in ('runtime_python', 'native_root', 'assets_dir', 'checkpoint', 'worker_python', 'python')
        }
        request['environment'] = environment_options(getattr(args, 'runtime_env', []) or [])
        wheel_sha256: str | None = file_hash(wheel) if wheel else None
        request['wheel_sha256'] = wheel_sha256
        request['base_venv_only'] = not install_harness_in_base
        request_file = root / 'prepare-request.json'
        if request_file.exists() and json.loads(request_file.read_text()) != request:
            raise ValueError('This cache entry was prepared with different inputs. Select another --cache-dir or pass --force.')
        write_json_atomic(request_file, request)
        if (root / 'runtime.json').exists():
            runtime = read_runtime(args, recipe)
            expected = getattr(args, 'checkpoint_sha256', None)
            if expected and expected != runtime.data.get('checkpoint_sha256'):
                raise ValueError('Checkpoint SHA256 differs from the prepared runtime')
            adapter.verify(runtime)
            if report is not None:
                report(f'Runtime ready (reused): {root}')
            return runtime
        context = Preparation(args, recipe, root, report=report)
        if wheel:
            if wheel.suffix != '.whl':
                raise ValueError('--wheel must be an existing wheel')
            if wheel_sha256 is None:
                raise ValueError('--wheel digest could not be computed')
            staged = root / 'inputs' / wheel_sha256 / wheel.name
            staged.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(wheel, staged)
            if file_hash(staged) != wheel_sha256:
                raise ValueError('Input wheel changed during preparation')
            context.wheel = staged
        started = time.time()
        try:
            if getattr(args, 'runtime_python', None):
                # Adoption records runtime metadata in the cache without installing packages.
                ext_data = dict(adapter.external_data(args))
                ext_data.setdefault('base_venv_only', False)
                runtime = Runtime(recipe.name, str(Path(args.runtime_python).expanduser().absolute()),
                    recipe.digest, __version__, root, ext_data, context.environment)
            else:
                context.create_python()
                adapter.prepare(context)
                if install_harness_in_base:
                    context.step('harness', lambda: context.install_harness())
                    context.data['base_venv_only'] = False
                    pkg_ver = __version__
                else:
                    # Base venv holds ONLY third-party dependencies (including HTTP/schema deps
                    # needed by pi-rua-runtime Thin Overlay); workspace packages come from Overlay.
                    if not recipe.settings.get('skip_runtime_deps', False):
                        context.step('runtime-deps', lambda: context.install_runtime_dependencies())
                    context.data['base_venv_only'] = True
                    pkg_ver = 'base-venv'
                runtime = Runtime(recipe.name, str(context.python), recipe.digest,
                                  pkg_ver, root, context.data, context.environment)
                context.check_dependencies()
                (root / 'installed.txt').write_text(context.freeze_installed())
            validation = adapter.verify(runtime)
            validation.update(
                preparation='external' if getattr(args, 'runtime_python', None) else 'isolated',
                base_venv_only=bool(runtime.data.get('base_venv_only', False)),
                installer='uv' if context.uv_bin else 'pip',
                elapsed_s=time.time() - started,
                gpu_verified=False,
            )
            publish_runtime(runtime, validation)
        except BaseException as error:
            write_json_atomic(root / 'setup_failure.json', dict(error=str(error), type=type(error).__name__,
                                                              elapsed_s=time.time() - started))
            raise
        if report is not None:
            report(f'Runtime ready: {root}')
        return runtime


def setup(config: SetupConfig, *, report: Callable[[str], None] | None = None) -> Runtime:
    """Prepare a runtime without changing host signal handlers or logging settings."""
    from .config import adapter_for
    args = config.resolve()
    return prepare(args, adapter_for(args), report=report)


def install_env(
    env_name: str,
    *,
    cache_dir: Path | str | None = None,
    backend: str = 'local_venv',
    python: str | None = None,
    local_asset_cache: Path | str | None = None,
    asset_mirrors: dict[str, str] | None = None,
    force: bool = False,
    install_harness: bool = False,
    docker_image: str | None = None,
    docker_bin: str | None = None,
    dockerfile_dir: Path | str | None = None,
    report: Callable[[str], None] | None = print,
) -> dict:
    """Single-source environment installer invoked by `./exp env install` and programmatic callers."""
    from .launchers import resolve_docker_binary, resolve_docker_image
    from .registry import resolve_env_spec

    if backend not in ('local_venv', 'docker'):
        raise ValueError(f"Unsupported env backend {backend!r}; expected 'local_venv' or 'docker'")

    spec = resolve_env_spec(env_name)
    if backend == 'docker':
        dbin = resolve_docker_binary(docker_bin)
        image = docker_image or resolve_docker_image(SimpleNamespace(docker_image=docker_image), spec.recipe)
        search_root = Path(dockerfile_dir).expanduser().resolve() if dockerfile_dir else Path.cwd() / 'docker'
        dockerfile = search_root / f'{spec.alias}.Dockerfile'
        if not dockerfile.is_file():
            raise FileNotFoundError(
                f"No Dockerfile found for {spec.alias!r} at {dockerfile}. "
                "Provide docker/<env>.Dockerfile or pass --backend local_venv."
            )
        build_cmd = [dbin, 'build', '-f', str(dockerfile), '-t', image]
        if force:
            build_cmd.append('--no-cache')
        build_cmd.append(str(dockerfile.parent))
        if report is not None:
            report(f'Building Docker image {image} from {dockerfile}')
        res = subprocess.run(build_cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Docker build failed ({res.returncode}): {res.stderr[-2000:]}")
        return {
            'alias': spec.alias,
            'recipe_name': spec.recipe_name,
            'integration': spec.integration,
            'runtime_profile': spec.runtime_profile,
            'backend': 'docker',
            'docker_image': image,
            'dockerfile': str(dockerfile),
            'recipe_digest': spec.recipe.digest,
        }
    cfg = SetupConfig(
        integration=spec.integration,
        runtime_profile=spec.runtime_profile,
        cache_dir=Path(cache_dir) if cache_dir is not None else None,
        python=python,
        local_asset_cache=Path(local_asset_cache) if local_asset_cache is not None else None,
        asset_mirrors=dict(asset_mirrors or {}),
        force=force,
        install_harness=install_harness,
    )
    runtime = setup(cfg, report=report)
    return {
        'alias': spec.alias,
        'recipe_name': spec.recipe_name,
        'integration': spec.integration,
        'runtime_profile': spec.runtime_profile,
        'backend': backend,
        'runtime_root': str(runtime.root),
        'python': runtime.python,
        'recipe_digest': runtime.recipe_digest,
        'base_venv_only': bool(runtime.data.get('base_venv_only', False)),
    }
