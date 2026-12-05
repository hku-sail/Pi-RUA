"""Minimal typed subprocess episode runner: `python -m pi_rua.run --episode-spec <path|->`."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from pi_rua import __version__
from pi_rua.core.episode_spec import EpisodeRunSpec
from pi_rua.interfaces.config import public_config, resolve_episode_spec


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pi-rua",
        description="Run one episode from a strict EpisodeRunSpec JSON file (or '-' for stdin)",
        allow_abbrev=False,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--episode-spec",
        required=True,
        help="Path to an EpisodeRunSpec JSON file, or '-' to read JSON from stdin",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print resolved non-secret configuration without connecting",
    )
    parser.add_argument(
        "--validate-config",
        action="store_true",
        help="Validate EpisodeRunSpec and frozen Harness v2 bundle offline without connecting",
    )
    return parser


def load_episode_spec(source: str) -> EpisodeRunSpec:
    """Read and strictly validate an EpisodeRunSpec JSON payload from a file path or stdin ('-')."""
    if source == "-":
        raw_text = sys.stdin.read()
    else:
        path = Path(source).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"EpisodeRunSpec file not found: {path}")
        raw_text = path.read_text(encoding="utf-8")
    return EpisodeRunSpec.model_validate_json(raw_text)


class _SupervisorTerminated(BaseException):
    """Internal control-flow signal raised when the timeout supervisor receives SIGTERM."""

    def __init__(self, signum: int) -> None:
        super().__init__(f"Terminated by signal {signum}")
        self.signum = signum


def _normalize_exit_code(returncode: int) -> int:
    """Map Python subprocess negative signal return codes (-N) to POSIX 128 + N."""
    return 128 + (-returncode) if returncode < 0 else returncode


def _pgrp_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _reap_child(child: subprocess.Popen[bytes], *, timeout: float) -> None:
    if child.poll() is not None:
        return
    try:
        child.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        pass


def _terminate_child_group(
    child: subprocess.Popen[bytes],
    *,
    pgid: int | None = None,
    grace_s: float = 5.0,
) -> None:
    """Ensure a child process group (including surviving grandchildren) is terminated and reaped."""
    target_pgid = pgid if pgid is not None else child.pid
    own_pgid = os.getpgrp()
    if target_pgid == own_pgid:
        if child.poll() is None:
            child.terminate()
            _reap_child(child, timeout=grace_s)
            if child.poll() is None:
                child.kill()
                _reap_child(child, timeout=5.0)
        return

    try:
        os.killpg(target_pgid, signal.SIGTERM)
    except ProcessLookupError:
        _reap_child(child, timeout=0.1)
        return
    except PermissionError:
        return

    deadline = time.monotonic() + max(0.0, grace_s)
    if child.poll() is None:
        _reap_child(child, timeout=max(0.0, deadline - time.monotonic()))

    while _pgrp_alive(target_pgid):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(0.025, remaining))

    if _pgrp_alive(target_pgid):
        try:
            os.killpg(target_pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    _reap_child(child, timeout=5.0)


def _write_stdin_payload(child: subprocess.Popen[bytes], payload: bytes) -> None:
    if child.stdin is None:
        return
    try:
        child.stdin.write(payload)
    except BrokenPipeError:
        pass
    finally:
        try:
            child.stdin.close()
        except OSError:
            pass


def _wait_with_fallback_timeout(
    child: subprocess.Popen[bytes],
    *,
    pgid: int,
    timeout_s: int,
) -> int:
    try:
        return _normalize_exit_code(child.wait(timeout=timeout_s))
    except subprocess.TimeoutExpired:
        sigint = getattr(signal, "SIGINT", 2)
        try:
            if pgid != os.getpgrp():
                os.killpg(pgid, sigint)
            else:
                child.send_signal(sigint)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            _terminate_child_group(child, pgid=pgid, grace_s=0.1)
        return 124


def _supervise_child(
    cmd: list[str],
    *,
    stdin_payload: bytes | None,
    timeout_s: int | None,
) -> int:
    """Supervise a child in its own session with SIGTERM forwarding and full pgrp teardown."""
    child = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if stdin_payload is not None else None,
        start_new_session=True,
    )
    # start_new_session=True sets the child's pgid to child.pid; save up front so grandchildren
    # can still be terminated even if the child leader exits early.
    pgid = child.pid

    prev_sigterm: Any = None
    installed_sigterm = (
        hasattr(signal, "SIGTERM") and threading.current_thread() is threading.main_thread()
    )

    def _on_sigterm(signum: int, _frame: Any) -> None:
        raise _SupervisorTerminated(signum)

    if installed_sigterm:
        prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)

    try:
        if stdin_payload is not None:
            _write_stdin_payload(child, stdin_payload)
        if timeout_s is None:
            return _normalize_exit_code(child.wait())
        return _wait_with_fallback_timeout(child, pgid=pgid, timeout_s=timeout_s)
    except _SupervisorTerminated as exc:
        return 128 + int(exc.signum)
    finally:
        try:
            _terminate_child_group(child, pgid=pgid)
        finally:
            if installed_sigterm:
                signal.signal(signal.SIGTERM, prev_sigterm)


def _run_with_timeout(spec: EpisodeRunSpec, spec_source: str, timeout_s: int) -> int:
    """Supervise an external-env episode under hard timeout (SIGINT -> 30s -> SIGKILL)."""
    timeout_bin = shutil.which("timeout")
    from_stdin = spec_source == "-"
    child_spec_arg = "-" if from_stdin else str(Path(spec_source).expanduser().resolve())
    base_cmd = [
        sys.executable,
        "-c",
        "from pi_rua.interfaces.episode_entry import main; main(_supervised=True)",
        "--episode-spec",
        child_spec_arg,
    ]
    stdin_payload = spec.model_dump_json().encode("utf-8") if from_stdin else None
    if timeout_bin is not None:
        cmd = [timeout_bin, "--signal=INT", "--kill-after=30s", str(timeout_s), *base_cmd]
        if not from_stdin:
            os.execv(timeout_bin, cmd)
        return _supervise_child(cmd, stdin_payload=stdin_payload, timeout_s=None)

    # Fallback when GNU timeout is unavailable (e.g. macOS): preserve INT -> 30s -> KILL semantics
    # and guarantee process-group cleanup on any interrupt, SIGTERM, or exception.
    return _supervise_child(base_cmd, stdin_payload=stdin_payload, timeout_s=timeout_s)


def evaluator_entry() -> None:
    """Private process entry: child receives EpisodeRunSpec envelope via stdin; secrets stay in env."""
    from pi_rua.interfaces.session import run
    from pi_rua.runtime.telemetry.logging import configure_logging

    payload = json.load(sys.stdin)
    spec = EpisodeRunSpec.model_validate(payload["episode_spec"])
    config = resolve_episode_spec(spec).with_launch(
        session_dir=Path(payload["session_dir"]),
        run_id=payload["run_id"],
        episode_identity=payload.get("episode_identity"),
        deployment=payload.get("deployment"),
    )
    configure_logging(config.launch.log_level)
    run(config)


def main(argv: list[str] | None = None, *, _supervised: bool = False) -> None:
    parser = build_parser()
    parsed = parser.parse_args(argv)
    try:
        spec = load_episode_spec(parsed.episode_spec)
        config = resolve_episode_spec(spec)
    except (ValueError, ValidationError, OSError) as error:
        parser.error(str(error))

    if parsed.print_config or parsed.validate_config:
        print(
            json.dumps(public_config(config), ensure_ascii=False, indent=2)
            if parsed.print_config
            else "Configuration valid"
        )
        return

    if spec.deploy is not None:
        from pi_rua.envs.deployment.manager import run_local
        from pi_rua.envs.deployment.process import enable_child_reaping

        enable_child_reaping()
        evaluator_cmd = [
            sys.executable,
            "-c",
            "from pi_rua.interfaces.episode_entry import evaluator_entry; evaluator_entry()",
        ]
        raise SystemExit(
            _normalize_exit_code(run_local(config.to_mutable_bridge(), evaluator_command=evaluator_cmd))
        )

    if config.launch.episode_timeout_s and not _supervised:
        raise SystemExit(
            _normalize_exit_code(
                _run_with_timeout(spec, parsed.episode_spec, int(config.launch.episode_timeout_s))
            )
        )

    from pi_rua.interfaces.session import run
    from pi_rua.runtime.telemetry.logging import configure_logging

    configure_logging(config.launch.log_level)
    run(config)
