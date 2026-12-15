"""Unified Launcher protocol for local subprocess and Docker container deployments."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import signal
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

from .process import OwnedProcess, _shield_spawn, gpu_environment, wait_for_service

logger = logging.getLogger(__name__)

_SAFE_CONTAINER_RE = re.compile(r"[^a-zA-Z0-9_.-]+")
_CONTAINER_PATH_FLAGS: frozenset[str] = frozenset(
    {
        "--output-dir",
        "--native-root",
        "--assets-dir",
        "--task-dir",
        "--layout",
        "--chain-file",
        "--scene-root",
        "--checkpoint",
    }
)


class Launcher(Protocol):
    """Minimal uniform lifecycle shared by local processes and Docker containers."""

    @property
    def pid_or_id(self) -> int | str | None: ...

    @property
    def forced(self) -> bool: ...

    @property
    def returncode(self) -> int | None: ...

    def start(self) -> Launcher: ...

    def wait_ready(self, url: str, expected: dict, timeout: float) -> dict: ...

    def poll(self) -> int | None: ...

    def wait(self) -> int: ...

    def is_alive(self) -> bool: ...

    def force_kill(self) -> None: ...

    def close(self) -> None: ...


class LocalProcessLauncher:
    """Launcher wrapping OwnedProcess for isolated local venv / Thin Overlay execution."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        environment: Mapping[str, str] | None = None,
        cwd: Path | str | None = None,
        log_path: Path | str | None = None,
        shutdown_timeout: float = 30.0,
    ) -> None:
        self._owned = OwnedProcess(
            command,
            environment=dict(environment or {}),
            cwd=cwd,
            log_path=log_path,
            shutdown_timeout=shutdown_timeout,
            isolate_python=True,
        )

    @property
    def process(self) -> subprocess.Popen | None:
        return self._owned.process

    @property
    def pid_or_id(self) -> int | None:
        return self._owned.process.pid if self._owned.process is not None else None

    @property
    def forced(self) -> bool:
        return bool(self._owned.forced)

    @property
    def returncode(self) -> int | None:
        return self._owned.process.returncode if self._owned.process is not None else None

    def start(self) -> LocalProcessLauncher:
        self._owned.start()
        return self

    def wait_ready(self, url: str, expected: dict, timeout: float) -> dict:
        return self._owned.wait_ready(url, expected, timeout)

    def poll(self) -> int | None:
        return self._owned.process.poll() if self._owned.process is not None else None

    def wait(self) -> int:
        return self._owned.wait()

    def is_alive(self) -> bool:
        return self._owned.is_alive()

    def force_kill(self) -> None:
        self._owned.force_kill()

    def close(self) -> None:
        self._owned.close()


def resolve_docker_binary(explicit: str | None = None) -> str:
    """Locate the docker CLI executable or raise FileNotFoundError."""
    if explicit:
        p = Path(explicit)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
        found = shutil.which(explicit)
        if found:
            return found
        raise FileNotFoundError(f"Configured docker binary not found or not executable: {explicit}")
    found = shutil.which("docker")
    if not found:
        raise FileNotFoundError("Docker CLI ('docker') is not installed or not in PATH")
    return found


def resolve_docker_image(args: Any, recipe: Any) -> str:
    """Resolve Docker image tag from explicit CLI/config override or recipe metadata."""
    explicit = getattr(args, "docker_image", None)
    if explicit:
        return str(explicit).strip()
    settings = getattr(recipe, "settings", {}) or {}
    if settings.get("docker_image"):
        return str(settings["docker_image"]).strip()
    slug = str(settings.get("alias") or settings.get("profile") or getattr(recipe, "name", "env")).replace("_", "-")
    return f"robot-gpt/{slug}:latest"


def sanitize_container_name(run_id: str) -> str:
    raw = str(run_id or "env")
    cleaned = _SAFE_CONTAINER_RE.sub("-", raw).strip("-.")
    if not cleaned:
        cleaned = "env"
    if len(cleaned) > 48:
        digest = hashlib.sha1(raw.encode("utf-8"), usedforsecurity=False).hexdigest()[:8]
        prefix = cleaned[:39].rstrip("-.") or "env"
        cleaned = f"{prefix}-{digest}"
    return f"robot-gpt-{cleaned}"


def resolve_overlay_site_packages(overlay_path: Path | str | None) -> Path | None:
    """Locate the read-only Thin Overlay site-packages directory to mount into /opt/overlay.

    Prefers a runtime-only ``native/*/lib/python*/site-packages`` overlay over ``planner/``.
    Fails loudly if given a snapshot directory with no bound ``site-packages``.
    """
    if not overlay_path:
        return None
    p = Path(overlay_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Configured overlay path does not exist: {p}")
    if p.name == "site-packages" and p.is_dir():
        return p
    if p.parent.name == "bin":
        for candidate in sorted((p.parent.parent / "lib").glob("python*/site-packages")):
            if candidate.is_dir():
                return candidate
    for candidate in (
        p / "site-packages",
        *sorted((p / "lib").glob("python*/site-packages")),
        *sorted((p / "native").glob("*/lib/python*/site-packages")),
        *sorted((p / "planner" / "lib").glob("python*/site-packages")),
    ):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"No Thin Overlay site-packages directory found under {p}; run './exp rebuild' first."
    )


def _is_path_like(val: str) -> bool:
    if not val or val.startswith("-"):
        return False
    if os.path.isabs(val) or Path(val).is_absolute():
        return True
    if val in {".", "..", "~"} or val.startswith(("~/", "./", "../")):
        return True
    if val.startswith("~") and os.path.expanduser(val) != val:
        return True
    if ("/" in val or (os.sep != "/" and os.sep in val)) and "://" not in val:
        try:
            p = Path(val)
            if p.exists() or p.is_symlink():
                return True
            return p.parent != Path(".") and p.parent.exists()
        except (OSError, ValueError):
            return False
    return False


def rewrite_command_for_container(
    command: Sequence[str],
    *,
    container_python: str = "/opt/env/bin/python",
    path_rewrites: Mapping[Path, str] | None = None,
) -> list[str]:
    """Translate host LaunchPlan command for in-container execution."""
    if not command:
        raise ValueError("Container command cannot be empty")
    rewrites = sorted(
        (
            (Path(src).expanduser().resolve(), str(dst).rstrip("/") or ("/" if str(dst).startswith("/") else ""))
            for src, dst in (path_rewrites or {}).items()
        ),
        key=lambda item: len(str(item[0])),
        reverse=True,
    )

    def _map_single_path(val: str, *, force_path: bool = False) -> str:
        if not val or val.startswith("-") or "://" in val:
            return val
        if not force_path and not _is_path_like(val):
            return val
        try:
            vp = Path(val).expanduser().resolve()
        except (OSError, ValueError):
            return val
        for src_root, dst_root in rewrites:
            if vp == src_root:
                return dst_root
            if vp.is_relative_to(src_root):
                rel = vp.relative_to(src_root).as_posix()
                return f"{dst_root.rstrip('/')}/{rel}"
        return val

    def _map_path(val: str) -> str:
        if val.startswith("-") and "=" in val:
            flag, raw_val = val.split("=", 1)
            return f"{flag}={_map_single_path(raw_val, force_path=flag in _CONTAINER_PATH_FLAGS)}"
        return _map_single_path(val)

    out = [container_python]
    items = list(map(str, command[1:]))
    i = 0
    while i < len(items):
        tok = items[i]
        if tok == "--host" and i + 1 < len(items):
            out.extend(["--host", "0.0.0.0"])
            i += 2
            continue
        if tok.startswith("--host="):
            out.append("--host=0.0.0.0")
            i += 1
            continue
        if tok == "--worker-python" and i + 1 < len(items):
            out.extend(["--worker-python", container_python])
            i += 2
            continue
        if tok.startswith("--worker-python="):
            out.append(f"--worker-python={container_python}")
            i += 1
            continue
        if tok in _CONTAINER_PATH_FLAGS and i + 1 < len(items):
            out.extend([tok, _map_single_path(items[i + 1], force_path=True)])
            i += 2
            continue
        out.append(_map_path(tok))
        i += 1
    return out


def build_docker_run_command(
    *,
    docker_bin: str,
    image: str,
    container_name: str,
    run_id: str,
    port: int,
    output_dir: Path,
    container_command: Sequence[str],
    gpu_device: str | None = None,
    overlay_mount_dir: Path | None = None,
    assets_dir: Path | None = None,
    extra_ro_mounts: Mapping[Path, str] | None = None,
    environment: Mapping[str, str] | None = None,
) -> list[str]:
    """Build deterministic ``docker run`` invocation with :ro overlay/assets, GPU isolation, and loopback port bind."""
    if not image or not str(image).strip():
        raise ValueError("Docker image name must be non-empty")
    if isinstance(port, bool) or not 1 <= int(port) <= 65535:
        raise ValueError(f"Container port must be in 1..65535, got {port!r}")

    out_resolved = Path(output_dir).expanduser().resolve()
    cmd: list[str] = [
        docker_bin,
        "run",
        "--rm",
        "--init",
        "--name",
        container_name,
        "--label",
        f"robot-gpt.run-id={run_id}",
        "-p",
        f"127.0.0.1:{int(port)}:{int(port)}",
    ]
    if gpu_device is not None and str(gpu_device).strip() != "":
        cmd.extend(["--gpus", f"device={gpu_device}"])

    # Writable per-episode output directory mount (exact same path inside container for artifacts/telemetry).
    cmd.extend(["-v", f"{out_resolved}:{out_resolved}:rw"])

    env_map: dict[str, str] = {
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONSAFEPATH": "1",
        **{str(k): str(v) for k, v in (environment or {}).items()},
    }

    # Read-only Thin Overlay mount: update workspace code with ZERO Docker image rebuild!
    if overlay_mount_dir is not None:
        ov_resolved = Path(overlay_mount_dir).expanduser().resolve()
        cmd.extend(["-v", f"{ov_resolved}:/opt/overlay:ro"])
        env_map["PYTHONPATH"] = "/opt/overlay"
    else:
        env_map.pop("PYTHONPATH", None)

    # Read-only assets mount
    if assets_dir is not None:
        assets_resolved = Path(assets_dir).expanduser().resolve()
        cmd.extend(["-v", f"{assets_resolved}:/opt/assets:ro"])

    for src, dst in (extra_ro_mounts or {}).items():
        src_resolved = Path(src).expanduser().resolve()
        cmd.extend(["-v", f"{src_resolved}:{dst}:ro"])

    for k in sorted(env_map):
        cmd.extend(["-e", f"{k}={env_map[k]}"])

    # Clear any image ENTRYPOINT so container_command[0] (/opt/env/bin/python) is never duplicated.
    cmd.extend(["--entrypoint", ""])
    cmd.append(str(image).strip())
    cmd.extend(map(str, container_command))
    return cmd


class DockerContainerLauncher:
    """Launcher managing one isolated Docker container with guaranteed ``docker rm -f`` zero-orphan cleanup."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        image: str,
        url: str,
        run_id: str,
        output_dir: Path | str,
        deploy_gpu: int | None = 0,
        overlay_path: Path | str | None = None,
        assets_dir: Path | str | None = None,
        extra_ro_mounts: Mapping[Path, str] | None = None,
        environment: Mapping[str, str] | None = None,
        log_path: Path | str | None = None,
        shutdown_timeout: float = 30.0,
        docker_bin: str | None = None,
        container_python: str = "/opt/env/bin/python",
    ) -> None:
        self.docker_bin = resolve_docker_binary(docker_bin)
        self.image = str(image).strip()
        self.url = url
        self.run_id = run_id
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.container_name = sanitize_container_name(run_id)
        self.log_path = Path(log_path) if log_path else None
        self.shutdown_timeout = float(shutdown_timeout)
        self.container_python = container_python

        parsed = urlsplit(url)
        if parsed.port is None:
            raise ValueError(f"Docker launcher requires explicit port in url: {url!r}")
        self.port = int(parsed.port)

        gpu_device = gpu_environment(deploy_gpu)["CUDA_VISIBLE_DEVICES"] if deploy_gpu is not None else None
        self.overlay_mount_dir = resolve_overlay_site_packages(overlay_path)
        self.assets_dir = Path(assets_dir).expanduser().resolve() if assets_dir else None
        self.extra_ro_mounts = {Path(k).expanduser().resolve(): str(v) for k, v in (extra_ro_mounts or {}).items()}

        path_rewrites: dict[Path, str] = {}
        if self.assets_dir is not None:
            path_rewrites[self.assets_dir] = "/opt/assets"
        path_rewrites.update(self.extra_ro_mounts)
        # Always pin output_dir to itself so longest-prefix matching NEVER rewrites --output-dir into a :ro mount.
        path_rewrites[self.output_dir] = str(self.output_dir)

        self.container_command = rewrite_command_for_container(
            command,
            container_python=self.container_python,
            path_rewrites=path_rewrites,
        )
        # Drop host-specific CUDA_VISIBLE_DEVICES inside container because --gpus device=N isolates the GPU.
        container_env = {k: v for k, v in (environment or {}).items() if k != "CUDA_VISIBLE_DEVICES"}
        self.docker_command = build_docker_run_command(
            docker_bin=self.docker_bin,
            image=self.image,
            container_name=self.container_name,
            run_id=self.run_id,
            port=self.port,
            output_dir=self.output_dir,
            container_command=self.container_command,
            gpu_device=gpu_device,
            overlay_mount_dir=self.overlay_mount_dir,
            assets_dir=self.assets_dir,
            extra_ro_mounts=self.extra_ro_mounts,
            environment=container_env,
        )
        self.process: subprocess.Popen | None = None
        self._log = None
        self._forced = False
        self._closed = False

    @property
    def pid_or_id(self) -> str:
        return self.container_name

    @property
    def forced(self) -> bool:
        return self._forced

    @property
    def returncode(self) -> int | None:
        return self.process.returncode if self.process is not None else None

    def start(self) -> DockerContainerLauncher:
        if self.process is not None:
            raise RuntimeError("Docker container already started")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = self.log_path.open("ab")
        try:
            with _shield_spawn():
                self.process = subprocess.Popen(
                    self.docker_command,
                    start_new_session=True,
                    stdin=subprocess.DEVNULL,
                    stdout=self._log,
                    stderr=subprocess.STDOUT if self._log else None,
                )
        except BaseException:
            if self._log is not None:
                self._log.close()
                self._log = None
            raise
        return self

    def wait_ready(self, url: str, expected: dict, timeout: float) -> dict:
        def alive():
            if self.process is not None and self.process.poll() is not None:
                raise RuntimeError(
                    f"Docker container {self.container_name} exited {self.process.returncode}; see {self.log_path}"
                )

        return wait_for_service(url, expected, timeout, check_alive=alive)

    def poll(self) -> int | None:
        return self.process.poll() if self.process is not None else None

    def wait(self) -> int:
        if self.process is None:
            raise RuntimeError("Docker container has not started")
        return self.process.wait()

    def is_alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def force_kill(self) -> None:
        self._forced = True
        kill_budget = max(1.0, min(3.0, self.shutdown_timeout * 0.5))
        deadline = time.monotonic() + kill_budget
        for cmd in (
            [self.docker_bin, "kill", self.container_name],
            [self.docker_bin, "rm", "-f", self.container_name],
        ):
            cmd_timeout = max(0.5, min(1.5, deadline - time.monotonic()))
            try:
                subprocess.run(cmd, capture_output=True, text=True, timeout=cmd_timeout, check=False)
            except Exception as exc:
                logger.debug("Best-effort docker force_kill command %r failed: %s", cmd, exc)
        if self.process is not None and self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            wait_s = max(0.2, min(0.5, deadline - time.monotonic()))
            try:
                self.process.wait(timeout=wait_s)
            except subprocess.TimeoutExpired:
                pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            # Share one monotonic deadline derived from shutdown_timeout across stop,
            # rm -f, and process wait instead of chaining ~43s of serial timeouts.
            total_budget = max(0.5, float(self.shutdown_timeout))
            deadline = time.monotonic() + total_budget
            rm_reserve = min(2.0, total_budget * 0.4)
            still_running = self.process is not None and self.process.poll() is None
            if still_running:
                stop_budget = max(0.5, deadline - time.monotonic() - rm_reserve)
                grace = max(1, min(10, int(stop_budget * 0.5))) if stop_budget >= 1.5 else 0
                try:
                    stop_res = subprocess.run(
                        [self.docker_bin, "stop", "-t", str(grace), self.container_name],
                        capture_output=True,
                        text=True,
                        timeout=stop_budget,
                        check=False,
                    )
                    if stop_res.returncode != 0:
                        self._forced = True
                except Exception:
                    self._forced = True

                # Wait briefly for clean container exit after `docker stop` before falling back to `rm -f`.
                if self.process is not None and not self._forced:
                    clean_wait = min(1.0, max(0.1, deadline - time.monotonic() - rm_reserve))
                    try:
                        self.process.wait(timeout=clean_wait)
                    except subprocess.TimeoutExpired:
                        self._forced = True

            # Always execute `docker rm -f <container_name>` as an idempotent zero-orphan guarantee.
            still_alive_before_rm = self.process is not None and self.process.poll() is None
            rm_timeout = max(0.5, min(2.0, deadline - time.monotonic()))
            try:
                subprocess.run(
                    [self.docker_bin, "rm", "-f", self.container_name],
                    capture_output=True,
                    text=True,
                    timeout=rm_timeout,
                    check=False,
                )
                if still_alive_before_rm:
                    self._forced = True
            except Exception:
                self._forced = True

            if self.process is not None and self.process.poll() is None:
                wait_s = max(0.2, min(1.0, deadline - time.monotonic()))
                try:
                    self.process.wait(timeout=wait_s)
                except subprocess.TimeoutExpired:
                    self._forced = True
                    try:
                        os.killpg(self.process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        self.process.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        pass
        finally:
            if self._log is not None:
                try:
                    self._log.close()
                finally:
                    self._log = None


__all__ = [
    "DockerContainerLauncher",
    "Launcher",
    "LocalProcessLauncher",
    "build_docker_run_command",
    "resolve_docker_binary",
    "resolve_docker_image",
    "resolve_overlay_site_packages",
    "rewrite_command_for_container",
    "sanitize_container_name",
]
