"""Launch prepared services with explicit ownership and bounded cleanup (Local & Docker)."""
from __future__ import annotations

import json
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

from pi_rua.runtime.artifacts.run import write_json_atomic

from .config import DeploymentConfig, Runtime, adapter_for
from .launchers import (
    DockerContainerLauncher,
    Launcher,
    LocalProcessLauncher,
    resolve_docker_image,
)
from .process import OwnedProcess, cancellation_signals, gpu_environment, require_free_port
from .runtime import runtime_for, runtime_root


def _docker_runtime_and_mounts(args, recipe, adapter) -> tuple[Runtime, Path | None, dict[Path, str]]:
    """Build container Runtime descriptor and read-only mounts for DockerContainerLauncher (zero host-venv path leakage)."""
    extra_ro: dict[Path, str] = {}
    container_py = str(getattr(args, "container_python", None) or "/opt/env/bin/python")
    profile = getattr(args, "runtime_profile", None) or recipe.settings.get("profile")
    data: dict = {"native_root": "/opt/native"}
    if profile:
        data["profile"] = profile
        if getattr(args, "integration", None) == "robouse" and profile not in ("mujoco", "libero"):
            data["worker_python"] = container_py

    # Explicit host --native-root is mounted read-only at /opt/native.
    if getattr(args, "native_root", None):
        nr = Path(args.native_root).expanduser().resolve()
        if nr.exists():
            extra_ro[nr] = "/opt/native"
            data["native_root"] = str(nr)

    # Mount explicit non-empty --assets-dir read-only at /opt/assets (never shadow container assets with an empty dir).
    assets_dir: Path | None = None
    if getattr(args, "assets_dir", None):
        ad = Path(args.assets_dir).expanduser().resolve()
        if ad.is_dir() and any(ad.iterdir()):
            assets_dir = ad
            data["assets_dir"] = str(ad)

    if getattr(args, "chain_file", None):
        cf = Path(args.chain_file).expanduser().resolve()
        if cf.is_file():
            extra_ro[cf] = f"/opt/chains/{cf.name}"
    if getattr(args, "task_dir", None):
        td = Path(args.task_dir).expanduser().resolve()
        if td.exists():
            extra_ro[td] = "/opt/task_dir"

    env: dict[str, str] = {"PYOPENGL_PLATFORM": "egl", "MUJOCO_GL": "egl"}
    rt = Runtime(
        recipe.name,
        container_py,
        recipe.digest,
        "docker",
        runtime_root(args, recipe),
        data,
        env,
    )
    return rt, assets_dir, extra_ro


class Deployment:
    """An owned service handle (local process or Docker container). External URLs never create this handle."""

    def __init__(self, args, adapter, output, run_id):
        self.args, self.adapter, self.output, self.run_id = args, adapter, Path(output), run_id
        self.backend = str(getattr(args, "backend", None) or "local_venv")
        self._closed = False
        self.launcher: Launcher | None = None
        self.process = None  # Backward-compatible handle for callers inspecting .process
        self.info: dict[str, Any] | None = None
        self.url: str | None = None
        self.record: dict[str, Any] = dict(run_id=run_id, state='preparing', owned=True, backend=self.backend)

    def save(self):
        write_json_atomic(self.output / 'deployment.json', self.record)

    def start(self):
        if self._closed:
            raise RuntimeError("Deployment is closed")
        if self.info is not None:
            return self
        self.output.mkdir(parents=True, exist_ok=True)
        self.save()
        deadline = time.monotonic() + self.args.startup_timeout_s
        try:
            recipe = self.adapter.recipe(self.args)
            if self.backend == "docker":
                runtime, assets_dir, extra_ro = _docker_runtime_and_mounts(self.args, recipe, self.adapter)
                plan = self.adapter.plan(self.args, runtime, self.output, self.run_id)
                self.url = plan.url
                require_free_port(plan.url)
                image = resolve_docker_image(self.args, recipe)
                overlay_path = getattr(self.args, "overlay_dir", None)
                if overlay_path is None:
                    raw_rp = getattr(self.args, "runtime_python", None)
                    if raw_rp is not None and not str(raw_rp).startswith("/opt/") and Path(raw_rp).exists():
                        overlay_path = raw_rp
                self.launcher = DockerContainerLauncher(
                    plan.command,
                    image=image,
                    url=plan.url,
                    run_id=self.run_id,
                    output_dir=self.output,
                    deploy_gpu=self.args.deploy_gpu,
                    overlay_path=overlay_path,
                    assets_dir=assets_dir,
                    extra_ro_mounts=extra_ro,
                    environment=plan.environment,
                    log_path=self.output / "service.log",
                    shutdown_timeout=self.args.shutdown_timeout_s,
                    docker_bin=getattr(self.args, "docker_bin", None),
                )
                self.process = self.launcher
                self.record.update(
                    runtime=runtime.name,
                    recipe_digest=runtime.recipe_digest,
                    docker_image=image,
                    container_name=self.launcher.pid_or_id,
                    url=plan.url,
                    expected=plan.expected,
                    state='starting',
                )
            else:
                runtime = runtime_for(self.args, recipe, self.adapter)
                self.adapter.verify(runtime)
                plan = self.adapter.plan(self.args, runtime, self.output, self.run_id)
                self.url = plan.url
                require_free_port(plan.url)
                self.record.update(
                    runtime=runtime.name,
                    recipe_digest=runtime.recipe_digest,
                    runtime_manifest=str(runtime.root / 'runtime.json'),
                    url=plan.url,
                    expected=plan.expected,
                    state='starting',
                )
                environment = {
                    **plan.environment,
                    **gpu_environment(self.args.deploy_gpu),
                }
                self.launcher = LocalProcessLauncher(
                    plan.command,
                    environment=environment,
                    cwd=plan.cwd,
                    log_path=self.output / 'service.log',
                    shutdown_timeout=self.args.shutdown_timeout_s,
                )
                self.process = self.launcher._owned
            self.save()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('Runtime validation exhausted the startup budget')
            self.launcher.start()
            self.info = self.launcher.wait_ready(plan.url, plan.expected, remaining)
            id_field = 'container_name' if self.backend == 'docker' else 'pid'
            self.record.update(state='ready', **{id_field: self.launcher.pid_or_id}, identity=self.info)
            self.save()
            return self
        except BaseException as error:
            self.record.update(state='failed', error=str(error), error_type=type(error).__name__)
            try:
                self.close()
            finally:
                self.save()
            raise

    def close(self):
        if self._closed:
            return
        if self.launcher is not None:
            self.launcher.close()
            self.record.update(
                closed=True,
                forced_cleanup=self.launcher.forced,
                service_exit_code=self.launcher.returncode,
            )
        self.save()
        self._closed = True

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()


def start_deployment(config: DeploymentConfig) -> Deployment:
    """Start a prepared local or Docker service; the caller owns close() or its context manager."""
    args = config.resolve()
    output, run_id = output_directory(args, args.service)
    return Deployment(args, adapter_for(args), output, run_id).start()


def output_directory(args, role):
    run_id = getattr(args, 'run_id', None) or f'{role}_{int(time.time())}_{uuid4().hex[:8]}'
    # An identity can be arbitrary protocol text; it must never control a filesystem path.
    output = Path(args.output_dir).expanduser().resolve() / f'{role}_{int(time.time())}_{uuid4().hex[:8]}'
    output.mkdir(parents=True, exist_ok=False)
    return output, run_id


def deploy(args, adapter):
    output, run_id = output_directory(args, args.service)
    with cancellation_signals(), Deployment(args, adapter, output, run_id) as service:
        print(json.dumps(dict(url=service.url, run_id=run_id, output_dir=str(output))), flush=True)
        if service.launcher is None:
            raise RuntimeError('Deployment launcher was not started')
        return service.launcher.wait()


def run_local(args, *, evaluator_command: Sequence[str] | None = None):
    spec = getattr(args, '_episode_run_spec', None)
    if spec is None:
        raise ValueError('run_local requires an EpisodeRunSpec-resolved configuration')
    if not evaluator_command:
        raise ValueError('run_local requires evaluator_command to be provided by the caller')
    output, run_id = output_directory(args, args.integration)
    args._session_dir = str(output)
    args.run_id = run_id
    child = None
    service = Deployment(args, adapter_for(args), output, run_id)
    status: dict[str, Any] = dict(state='deploying', episode_exit_code=None)
    code = 1
    with cancellation_signals():
        try:
            service.start()
            deployment_meta = dict(
                manifest='deployment.json',
                owned=True,
                backend=service.backend,
                runtime=service.record['runtime'],
            )
            args.env_url = service.url
            args._episode_identity = service.info
            args._deployment = deployment_meta
            child_spec = spec.model_copy(update={'env_url': service.url, 'deploy': None})
            envelope = {
                'episode_spec': child_spec.model_dump(mode='json'),
                'session_dir': str(output),
                'run_id': run_id,
                'episode_identity': service.info,
                'deployment': deployment_meta,
            }
            child = OwnedProcess(
                list(evaluator_command),
                shutdown_timeout=args.shutdown_timeout_s,
            )
            # Parent survives episode timeout to release its own environment process group or container.
            child.start(input_data=json.dumps(envelope, default=str).encode('utf-8'))
            status['state'] = 'evaluating'
            deadline = time.monotonic() + args.episode_timeout_s if args.episode_timeout_s else None
            while True:
                if service.launcher is not None and service.launcher.poll() is not None:
                    status.update(state='environment_failed', error='Owned environment exited during evaluation')
                    code = 1
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    code = 124
                    status['state'] = 'episode_timeout'
                    break
                child_proc = child.process
                if child_proc is None:
                    raise RuntimeError('Evaluator process was not started')
                try:
                    code = child_proc.wait(timeout=.1)
                    status['state'] = 'finished'
                    break
                except subprocess.TimeoutExpired:
                    continue
        except KeyboardInterrupt:
            code = 130
            status['state'] = 'cancelled'
        except (ValueError, OSError, RuntimeError, TimeoutError) as error:
            status.update(state='deployment_failed', error=str(error))
            print(f'Local deployment failed: {error}; see {output}', file=sys.stderr)
        finally:
            try:
                if child is not None:
                    child.close(sig=signal.SIGINT)
            finally:
                service.close()
                status['episode_exit_code'] = code
                write_json_atomic(output / 'supervisor.json', status)
    print(f'Run artifacts: {output}', flush=True)
    return code if code >= 0 else 128 - code
