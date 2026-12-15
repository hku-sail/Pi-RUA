"""Launch prepared services with explicit ownership and bounded cleanup (Local & Docker)."""
from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from contextlib import contextmanager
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

logger = logging.getLogger(__name__)

# Bounded supervised teardown budget (must fit strictly inside Ray's 30s
# _RUNNER_CANCEL_GRACE_SECONDS with headroom for executor cancel_grace_s <= 22s):
#   eval_grace_s (<= 4.0s: evaluator SIGINT finalization while service stays alive)
#   + parallel teardown (remaining evaluator + service.close(), <= shutdown_timeout_s)
#   + reserved post-SIGKILL reap (<= 2.0s, inside the shared join_budget_s deadline)
#   <= manager join_budget_s (<= MAX_SUPERVISED_CLEANUP_WALL_S = 18.0s)
#   <= executor.cancel_grace_s (<= 22.0s) < RAY_CANCEL_GRACE_SECONDS (30.0s).
DEFAULT_SHUTDOWN_TIMEOUT_S = 8.0
MAX_SUPERVISED_SHUTDOWN_TIMEOUT_S = 12.0
MAX_SUPERVISED_CLEANUP_WALL_S = 18.0
MAX_EVAL_FINALIZE_GRACE_S = 4.0
_POST_KILL_REAP_RESERVE_S = 2.0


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

    def __init__(self, args, adapter, output, run_id, *, shutdown_timeout_s: float | None = None):
        self.args, self.adapter, self.output, self.run_id = args, adapter, Path(output), run_id
        self.backend = str(getattr(args, "backend", None) or "local_venv")
        raw_shutdown = getattr(args, "shutdown_timeout_s", None)
        self._shutdown_timeout_s = (
            float(shutdown_timeout_s)
            if shutdown_timeout_s is not None
            else (float(raw_shutdown) if raw_shutdown is not None else DEFAULT_SHUTDOWN_TIMEOUT_S)
        )
        self._closed = False
        self._close_lock = threading.Lock()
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
                    shutdown_timeout=self._shutdown_timeout_s,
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
                # When CUDA_VISIBLE_DEVICES isolates a single GPU for a local EGL worker,
                # robosuite falls back to parsing CUDA_VISIBLE_DEVICES as the EGL device index,
                # which fails for gpu >= 1 whenever EGL exposes a single visible device (index 0).
                if (
                    environment.get("MUJOCO_GL") == "egl"
                    and "MUJOCO_EGL_DEVICE_ID" not in environment
                    and "MUJOCO_EGL_DEVICE_ID" not in os.environ
                ):
                    environment["MUJOCO_EGL_DEVICE_ID"] = "0"
                self.launcher = LocalProcessLauncher(
                    plan.command,
                    environment=environment,
                    cwd=plan.cwd,
                    log_path=self.output / 'service.log',
                    shutdown_timeout=self._shutdown_timeout_s,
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
            with _defer_cancellation_signals():
                self.record.update(state='failed', error=str(error), error_type=type(error).__name__)
                try:
                    self.close()
                finally:
                    self.save()
            raise

    def is_alive(self) -> bool:
        return bool(self.launcher is not None and self.launcher.is_alive())

    def force_kill(self) -> None:
        if self.launcher is not None:
            self.launcher.force_kill()

    def close(self):
        with self._close_lock:
            if self._closed:
                return
            launcher = self.launcher
            if launcher is not None:
                try:
                    launcher.close()
                    self.record.update(
                        closed=True,
                        forced_cleanup=launcher.forced,
                        service_exit_code=launcher.returncode,
                    )
                    # Only mark closed AFTER launcher.close() completes so an interrupted
                    # teardown cannot short-circuit retry and leak the service process group.
                    self._closed = True
                finally:
                    self.save()
            else:
                self._closed = True
                self.save()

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


def _persist_supervisor_status(output: Path, status: dict[str, Any]) -> bool:
    """Atomically write ``supervisor.json``; log warning on error without blocking cleanup."""
    try:
        write_json_atomic(output / 'supervisor.json', dict(status))
        return True
    except Exception as exc:
        logger.warning('Failed to persist supervisor.json under %s: %s', output, exc)
        return False


@contextmanager
def _defer_cancellation_signals():
    """Shield bounded teardown from duplicate SIGINT/SIGTERM so cleanup completes atomically."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous: dict[int, Any] = {}
    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous[sig] = signal.signal(sig, lambda _signum, _frame: None)
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _is_handle_alive(handle: Any) -> bool:
    """Check process/container liveness via explicit Launcher / OwnedProcess / Deployment API."""
    is_alive = getattr(handle, 'is_alive', None)
    if callable(is_alive):
        return bool(is_alive())
    launcher = getattr(handle, 'launcher', None)
    launcher_alive = getattr(launcher, 'is_alive', None) if launcher is not None else None
    if callable(launcher_alive):
        return bool(launcher_alive())
    return False


def _force_kill_handle(handle: Any) -> None:
    """Escalate to SIGKILL / docker kill via explicit Launcher / OwnedProcess / Deployment API."""
    force_kill = getattr(handle, 'force_kill', None)
    if callable(force_kill):
        try:
            force_kill()
        except Exception as exc:
            logger.debug('Best-effort force_kill failed for %r: %s', handle, exc)
        return
    launcher = getattr(handle, 'launcher', None)
    launcher_kill = getattr(launcher, 'force_kill', None) if launcher is not None else None
    if callable(launcher_kill):
        try:
            launcher_kill()
        except Exception as exc:
            logger.debug('Best-effort launcher force_kill failed for %r: %s', launcher, exc)


def _start_parallel_force_kill(handles: Sequence[tuple[str, Any]]) -> list[threading.Thread]:
    """Issue SIGKILL / docker kill across all remaining handles concurrently."""
    threads: list[threading.Thread] = []
    for label, handle in handles:
        t = threading.Thread(
            target=_force_kill_handle,
            args=(handle,),
            name=f'pi-rua-force-kill-{label}',
            daemon=True,
        )
        t.start()
        threads.append(t)
    return threads


def _shutdown_supervised_processes(
    child: OwnedProcess | None,
    service: Deployment | None,
    *,
    join_budget_s: float,
    shutdown_timeout_s: float = DEFAULT_SHUTDOWN_TIMEOUT_S,
) -> tuple[bool, list[str]]:
    """Shut down evaluator and owned service cleanly within ``join_budget_s``.

    Phase 1: Signal the evaluator with SIGINT FIRST while the service remains alive
    for a bounded finalization window (<= 4.0s) so the evaluator can reconcile pending
    actions and call ``env.finish()`` to persist ``native_outcome.json``.
    Phase 2: Close any remaining evaluator work (without sending a duplicate SIGINT)
    and ``service.close()`` in parallel within ``graceful_deadline`` (which reserves
    the post-SIGKILL reap window inside the shared ``join_budget_s`` deadline).
    If any worker outlives ``graceful_deadline``, issue SIGKILL to all remaining
    handles in parallel first and wait/reap once within ``deadline``.
    Phase 3: Verify BOTH evaluator and service process groups are dead (escalating
    in parallel if needed within ``deadline``) before reporting ``cleanup_ok=True``.
    """
    errors: list[str] = []
    errors_lock = threading.Lock()
    total_budget = max(0.1, float(join_budget_s))
    deadline = time.monotonic() + total_budget
    # Reserve post-SIGKILL reap budget INSIDE the shared shutdown deadline so escalation
    # never adds extra serial seconds on top of join_budget_s.
    reap_reserve_s = min(_POST_KILL_REAP_RESERVE_S, total_budget * 0.25)
    graceful_deadline = deadline - reap_reserve_s

    # Phase 1: Bounded evaluator finalization window while service stays alive.
    eval_signaled = False
    if child is not None and child.is_alive():
        eval_grace_s = min(
            MAX_EVAL_FINALIZE_GRACE_S,
            max(0.0, float(shutdown_timeout_s)) * 0.5,
            max(0.0, graceful_deadline - time.monotonic()),
        )
        t_eval0 = time.monotonic()
        child.send_signal(signal.SIGINT)
        eval_signaled = True
        eval_deadline = t_eval0 + eval_grace_s
        while time.monotonic() < eval_deadline:
            if not child.is_alive():
                break
            time.sleep(0.05)
        eval_elapsed = time.monotonic() - t_eval0
        child.shutdown_timeout = max(0.0, child.shutdown_timeout - eval_elapsed)

    # Phase 2: Parallel teardown of remaining evaluator work + service.close().
    workers: list[tuple[str, Any, threading.Thread]] = []

    def _run_close(label: str, fn) -> None:
        try:
            fn()
        except BaseException as exc:  # noqa: BLE001
            logger.warning('Supervised teardown error in %s: %s', label, exc)
            with errors_lock:
                errors.append(f'{label}: {type(exc).__name__}: {exc}')

    if child is not None:
        # When Phase 1 already delivered SIGINT, skip sending a second SIGINT so a
        # mid-Session.finish() evaluator is never hit by a nested KeyboardInterrupt.
        child_close_fn = (
            (lambda: child.close(sig=signal.SIGINT, send_initial_signal=False))
            if eval_signaled
            else (lambda: child.close(sig=signal.SIGINT))
        )
        t_child = threading.Thread(
            target=_run_close,
            args=('evaluator', child_close_fn),
            name='pi-rua-close-evaluator',
            daemon=True,
        )
        workers.append(('evaluator', child, t_child))
    if service is not None:
        t_service = threading.Thread(
            target=_run_close,
            args=('service', service.close),
            name='pi-rua-close-service',
            daemon=True,
        )
        workers.append(('service', service, t_service))

    for _, _, thread in workers:
        thread.start()

    for _, _, thread in workers:
        remaining = max(0.0, graceful_deadline - time.monotonic())
        thread.join(timeout=remaining)

    stuck = [(label, handle, thread) for label, handle, thread in workers if thread.is_alive()]
    if stuck:
        kill_threads = _start_parallel_force_kill([(label, handle) for label, handle, _ in stuck])
        for _, _, thread in stuck:
            remaining = max(0.0, deadline - time.monotonic())
            thread.join(timeout=remaining)
        for kt in kill_threads:
            remaining = max(0.0, deadline - time.monotonic())
            kt.join(timeout=remaining)
        for label, _, thread in stuck:
            if thread.is_alive():
                msg = f'{label}: shutdown exceeded {join_budget_s:.1f}s budget'
                logger.warning('Supervised teardown timeout: %s', msg)
                with errors_lock:
                    errors.append(msg)

    # Phase 3: Verify BOTH evaluator and service process groups are dead.
    still_alive = [
        (label, handle)
        for label, handle in (('evaluator', child), ('service', service))
        if handle is not None and _is_handle_alive(handle)
    ]
    if still_alive:
        kill_threads = _start_parallel_force_kill(still_alive)
        for kt in kill_threads:
            remaining = max(0.0, deadline - time.monotonic())
            kt.join(timeout=remaining)
        for label, _ in still_alive:
            with errors_lock:
                errors.append(f'{label}: process group still alive after teardown')

    return len(errors) == 0, errors


def _effective_supervised_shutdown_timeout(args: Any) -> float:
    raw = getattr(args, 'shutdown_timeout_s', None)
    if raw is None:
        return DEFAULT_SHUTDOWN_TIMEOUT_S
    return min(float(raw), MAX_SUPERVISED_SHUTDOWN_TIMEOUT_S)


def run_local(args, *, evaluator_command: Sequence[str] | None = None):
    spec = getattr(args, '_episode_run_spec', None)
    if spec is None:
        raise ValueError('run_local requires an EpisodeRunSpec-resolved configuration')
    if not evaluator_command:
        raise ValueError('run_local requires evaluator_command to be provided by the caller')
    output, run_id = output_directory(args, args.integration)
    args._session_dir = str(output)
    args.run_id = run_id
    shutdown_timeout_s = _effective_supervised_shutdown_timeout(args)
    # Parallel join budget leaves headroom for OwnedProcess SIGKILL/reap while
    # remaining strictly inside Ray's 30s _RUNNER_CANCEL_GRACE_SECONDS window.
    join_budget_s = min(MAX_SUPERVISED_CLEANUP_WALL_S, max(shutdown_timeout_s + 6.0, shutdown_timeout_s * 1.5))
    child: OwnedProcess | None = None
    service = Deployment(args, adapter_for(args), output, run_id, shutdown_timeout_s=shutdown_timeout_s)
    phase = 'deploying'
    status: dict[str, Any] = dict(state='deploying', phase=phase, episode_exit_code=None)
    code = 1
    cutoff_latched = False

    def _mark_cutoff(state: str, *, error: str | None = None) -> None:
        """Persist the first authoritative cutoff atomically; ignore subsequent signals."""
        nonlocal cutoff_latched
        with _defer_cancellation_signals():
            if cutoff_latched:
                return
            cutoff_latched = True
            status['state'] = state
            status['phase'] = phase
            status['cutoff_ts'] = time.time()
            if error is not None:
                status['error'] = error
            _persist_supervisor_status(output, status)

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
                shutdown_timeout=shutdown_timeout_s,
            )
            # Parent survives episode timeout to release its own environment process group or container.
            child.start(input_data=json.dumps(envelope, default=str).encode('utf-8'))
            phase = 'evaluating'
            status.update(state='evaluating', phase=phase)
            deadline = time.monotonic() + args.episode_timeout_s if args.episode_timeout_s else None
            while True:
                if service.launcher is not None and service.launcher.poll() is not None:
                    code = 1
                    # Persist cutoff metadata atomically BEFORE sending teardown signals.
                    _mark_cutoff('environment_failed', error='Owned environment exited during evaluation')
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    code = 124
                    _mark_cutoff('episode_timeout')
                    break
                child_proc = child.process
                if child_proc is None:
                    raise RuntimeError('Evaluator process was not started')
                try:
                    code = child_proc.wait(timeout=.1)
                    status.update(state='finished', phase=phase)
                    break
                except subprocess.TimeoutExpired:
                    continue
        except KeyboardInterrupt:
            with _defer_cancellation_signals():
                if not cutoff_latched and status.get('state') != 'finished':
                    code = 130
                    _mark_cutoff('cancelled')
        except (ValueError, OSError, RuntimeError, TimeoutError) as error:
            _mark_cutoff('deployment_failed', error=str(error))
            print(f'Local deployment failed: {error}; see {output}', file=sys.stderr)
        finally:
            with _defer_cancellation_signals():
                cleanup_ok, cleanup_errors = _shutdown_supervised_processes(
                    child,
                    service,
                    join_budget_s=join_budget_s,
                    shutdown_timeout_s=shutdown_timeout_s,
                )
                evaluator_exit_code = (
                    child.process.returncode
                    if child is not None and child.process is not None
                    else None
                )
                manager_exit_code = code if code >= 0 else 128 - code
                status.update(
                    phase=phase,
                    episode_exit_code=code,
                    evaluator_exit_code=evaluator_exit_code,
                    manager_exit_code=manager_exit_code,
                    cleanup_ok=cleanup_ok,
                )
                if cleanup_errors:
                    status['cleanup_errors'] = cleanup_errors
                _persist_supervisor_status(output, status)
    print(f'Run artifacts: {output}', flush=True)
    return code if code >= 0 else 128 - code
