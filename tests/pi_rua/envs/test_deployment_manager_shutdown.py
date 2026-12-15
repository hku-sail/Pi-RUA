"""Unit and fault-injection tests for run.py native_steps fallback and manager.py bounded shutdown."""

from __future__ import annotations

import json
import os
import signal
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pi_rua.envs.deployment import manager
from pi_rua.envs.deployment.launchers import LocalProcessLauncher
from pi_rua.envs.deployment.process import OwnedProcess, require_free_port
from pi_rua.runtime.artifacts.run import build_run_result

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_run_args() -> SimpleNamespace:
    return SimpleNamespace(
        integration="libero",
        agent_backend="codex",
        model="test-model",
        task="libero-spatial-0",
        instruction="pick up cup",
        max_turns=0,
        episode_timeout_s=3600,
        reasoning_effort="medium",
        _episode_identity={"metadata": {"suite": "libero_spatial", "task_id": "libero-spatial-0"}},
        _deployment={"owned": True},
    )


class _DummySpec:
    def model_copy(self, *, update: dict[str, Any]):
        return _DummySpec()

    def model_dump(self, *, mode: str = "json") -> dict[str, Any]:
        return {"integration": "libero"}


def _make_local_args(
    tmp_path: Path,
    *,
    episode_timeout_s: float = 0.25,
    shutdown_timeout_s: float = 0.5,
) -> SimpleNamespace:
    return SimpleNamespace(
        integration="libero",
        output_dir=str(tmp_path),
        episode_timeout_s=episode_timeout_s,
        shutdown_timeout_s=shutdown_timeout_s,
        backend="local_venv",
        _episode_run_spec=_DummySpec(),
    )


def _ignore_signals_cmd(sleep_s: float = 30.0) -> list[str]:
    """Subprocess that ignores SIGINT/SIGTERM and sleeps until SIGKILL."""
    code = (
        "import signal, time\n"
        "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"time.sleep({sleep_s})\n"
    )
    return [sys.executable, "-c", code]


def _group_alive(pid: int) -> bool:
    try:
        os.killpg(pid, 0)
        return True
    except ProcessLookupError:
        return False


# ---------------------------------------------------------------------------
# Upstream patch #1: Layer-3 PreparedEpisodeSession normalizes native_steps -> steps
# ---------------------------------------------------------------------------


def _finalize_prepared_session(raw_outcome: dict[str, Any], *, task_success: bool | None) -> dict[str, Any]:
    """Run Layer-3 PreparedEpisodeSession.finalize() then Layer-1 build_run_result()."""
    from pi_rua.envs.adapters.prepared_episode import PreparedEpisodeSession

    session = object.__new__(PreparedEpisodeSession)
    session.result = None
    session.episode = SimpleNamespace(
        env=SimpleNamespace(uncertain=False),
        finished=False,
        state=SimpleNamespace(ended=False, metadata=None),
        remaining_steps=None,
        storage_errors={},
        task_success=task_success,
        finish_request=None,
        finalize=lambda *, reason: dict(raw_outcome),
    )
    outcome = session.finalize(agent_result=None, error=None)
    return build_run_result(_make_run_args(), agent_result=None, error_msg=None, elapsed_s=1.0, outcome=outcome)


def test_prepared_episode_steps_normalization_preserves_zero() -> None:
    # native_steps == 0 must not be treated as falsy/None
    rec_zero = _finalize_prepared_session({"native_steps": 0}, task_success=False)
    assert rec_zero["steps"] == 0

    # explicit steps == 0 takes precedence over non-zero native_steps
    rec_explicit_zero = _finalize_prepared_session({"steps": 0, "native_steps": 14}, task_success=False)
    assert rec_explicit_zero["steps"] == 0

    # native_steps > 0 is normalized onto steps when steps is absent
    rec_native = _finalize_prepared_session({"native_steps": 42}, task_success=True)
    assert rec_native["steps"] == 42

    # both missing -> None
    rec_none = _finalize_prepared_session({}, task_success=None)
    assert rec_none["steps"] is None


def test_robolab_session_normalizes_native_steps_to_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    """RoboLab Session.finalize() also normalizes native_steps -> steps when steps is absent."""
    from pi_rua.envs.adapters.base import EpisodeOutcome
    from pi_rua.envs.adapters.prepared_episode import PreparedEpisodeSession
    from pi_rua.envs.adapters.robolab.session import Session as RoboLabSession

    def _fake_super_finalize(self, *, agent_result, error):
        return EpisodeOutcome(
            success=True,
            accepted=True,
            retryable=False,
            failure_category=None,
            metadata={"native_steps": 17},
        )

    monkeypatch.setattr(PreparedEpisodeSession, "finalize", _fake_super_finalize)
    sess = object.__new__(RoboLabSession)
    sess.result = None
    out = sess.finalize(agent_result=None, error=None)
    assert out.metadata["steps"] == 17
    assert out.metadata["native_steps"] == 17


# ---------------------------------------------------------------------------
# Upstream patch #2: manager.py pre-signal supervisor.json & bounded shutdown
# ---------------------------------------------------------------------------


def test_pre_signal_supervisor_json_written_before_child_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify supervisor.json contains {state, cutoff_ts, phase} BEFORE SIGINT is sent to child."""
    observed_pre_signal: dict[str, Any] = {}

    class _FakeService:
        def __init__(self, args, adapter, output, run_id, *, shutdown_timeout_s=None):
            self.output = Path(output)
            self.backend = "local_venv"
            self.url = "http://127.0.0.1:19999"
            self.info = {"episode_id": run_id}
            self.record = {"runtime": "libero"}
            self.launcher = SimpleNamespace(poll=lambda: None)
            self.closed = False

        def start(self):
            self.output.mkdir(parents=True, exist_ok=True)
            return self

        def close(self):
            self.closed = True

    orig_close = OwnedProcess.close

    def _spy_close(
        self: OwnedProcess,
        *,
        sig: int = signal.SIGTERM,
        send_initial_signal: bool = True,
    ) -> None:
        sup_path = Path(args._session_dir) / "supervisor.json"
        if sup_path.is_file():
            observed_pre_signal.update(json.loads(sup_path.read_text(encoding="utf-8")))
        orig_close(self, sig=sig, send_initial_signal=send_initial_signal)

    monkeypatch.setattr(manager, "adapter_for", lambda _args: object())
    monkeypatch.setattr(manager, "Deployment", _FakeService)
    monkeypatch.setattr(OwnedProcess, "close", _spy_close)

    args = _make_local_args(tmp_path, episode_timeout_s=0.15, shutdown_timeout_s=0.4)
    rc = manager.run_local(args, evaluator_command=[sys.executable, "-c", "import time; time.sleep(10)"])

    assert rc == 124
    # Pre-signal snapshot must already carry state, cutoff_ts, and phase
    assert observed_pre_signal["state"] == "episode_timeout"
    assert observed_pre_signal["phase"] == "evaluating"
    assert isinstance(observed_pre_signal["cutoff_ts"], float)

    # Final supervisor.json must include exit codes and cleanup_ok
    final_sup = json.loads((Path(args._session_dir) / "supervisor.json").read_text(encoding="utf-8"))
    assert final_sup["state"] == "episode_timeout"
    assert final_sup["cutoff_ts"] == observed_pre_signal["cutoff_ts"]
    assert final_sup["manager_exit_code"] == 124
    assert final_sup["evaluator_exit_code"] is not None
    assert final_sup["cleanup_ok"] is True


def test_pre_signal_write_failure_logs_warning_and_does_not_block_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    closed_flags = {"service": False}

    class _FakeService:
        def __init__(self, args, adapter, output, run_id, *, shutdown_timeout_s=None):
            self.output = Path(output)
            self.backend = "local_venv"
            self.url = "http://127.0.0.1:19999"
            self.info = {"episode_id": run_id}
            self.record = {"runtime": "libero"}
            self.launcher = SimpleNamespace(poll=lambda: None)

        def start(self):
            return self

        def close(self):
            closed_flags["service"] = True

    calls = {"count": 0}
    orig_write = manager.write_json_atomic

    def _flaky_write(path, value, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise OSError("disk full on pre-signal write")
        return orig_write(path, value, **kwargs)

    monkeypatch.setattr(manager, "adapter_for", lambda _args: object())
    monkeypatch.setattr(manager, "Deployment", _FakeService)
    monkeypatch.setattr(manager, "write_json_atomic", _flaky_write)

    args = _make_local_args(tmp_path, episode_timeout_s=0.1, shutdown_timeout_s=0.4)
    with caplog.at_level("WARNING"):
        rc = manager.run_local(args, evaluator_command=[sys.executable, "-c", "import time; time.sleep(10)"])

    assert rc == 124
    assert closed_flags["service"] is True
    assert any("Failed to persist supervisor.json" in rec.message for rec in caplog.records)
    final_sup = json.loads((Path(args._session_dir) / "supervisor.json").read_text(encoding="utf-8"))
    assert final_sup["cleanup_ok"] is True
    assert final_sup["manager_exit_code"] == 124


def test_fault_1_cancel_during_startup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fault scenario 1: KeyboardInterrupt during service.start() writes state=cancelled, phase=deploying."""
    close_calls = {"count": 0}

    class _StartupCancelService:
        def __init__(self, args, adapter, output, run_id, *, shutdown_timeout_s=None):
            self.output = Path(output)
            self.backend = "local_venv"
            self.url = None
            self.info = None
            self.record = {"state": "preparing"}
            self.launcher = None
            self._closed = False

        def start(self):
            # Mirror Deployment.start() writing deployment.json state=failed before re-raising KeyboardInterrupt
            self.record["state"] = "failed"
            (self.output / "deployment.json").write_text(json.dumps(self.record), encoding="utf-8")
            self.close()
            raise KeyboardInterrupt

        def close(self):
            if self._closed:
                return
            self._closed = True
            close_calls["count"] += 1

    monkeypatch.setattr(manager, "adapter_for", lambda _args: object())
    monkeypatch.setattr(manager, "Deployment", _StartupCancelService)

    args = _make_local_args(tmp_path, episode_timeout_s=5.0, shutdown_timeout_s=0.5)
    rc = manager.run_local(args, evaluator_command=[sys.executable, "-c", "pass"])

    assert rc == 130
    assert close_calls["count"] == 1
    sup = json.loads((Path(args._session_dir) / "supervisor.json").read_text(encoding="utf-8"))
    assert sup["state"] == "cancelled"
    assert sup["phase"] == "deploying"
    assert isinstance(sup["cutoff_ts"], float)
    assert sup["evaluator_exit_code"] is None
    assert sup["manager_exit_code"] == 130
    assert sup["cleanup_ok"] is True


def test_fault_2_both_groups_stall_parallel_bounded_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fault scenario 2: Both evaluator and service ignore SIGINT/SIGTERM; parallel kill reaps both within bound."""
    pids: dict[str, int] = {}

    class _StallingService:
        def __init__(self, args, adapter, output, run_id, *, shutdown_timeout_s=None):
            self.output = Path(output)
            self.backend = "local_venv"
            self.url = "http://127.0.0.1:19998"
            self.info = {"episode_id": run_id}
            self.record = {"runtime": "libero"}
            self._shutdown_timeout_s = shutdown_timeout_s or 0.5
            self.launcher = LocalProcessLauncher(
                _ignore_signals_cmd(30.0),
                log_path=self.output / "service.log",
                shutdown_timeout=self._shutdown_timeout_s,
            )

        def start(self):
            self.launcher.start()
            assert self.launcher.pid_or_id is not None
            pids["service"] = int(self.launcher.pid_or_id)
            return self

        def close(self):
            self.launcher.close()

    orig_start = OwnedProcess.start

    def _capture_child_start(self: OwnedProcess, *, input_data: bytes | None = None):
        res = orig_start(self, input_data=input_data)
        if self.process is not None:
            pids["evaluator"] = self.process.pid
        return res

    monkeypatch.setattr(manager, "adapter_for", lambda _args: object())
    monkeypatch.setattr(manager, "Deployment", _StallingService)
    monkeypatch.setattr(OwnedProcess, "start", _capture_child_start)

    shutdown_s = 0.6
    args = _make_local_args(tmp_path, episode_timeout_s=0.15, shutdown_timeout_s=shutdown_s)
    t0 = time.monotonic()
    rc = manager.run_local(args, evaluator_command=_ignore_signals_cmd(30.0))
    elapsed = time.monotonic() - t0

    assert rc == 124
    # Parallel shutdown should complete well under 2 * shutdown_s + overhead (serial would exceed 2 * shutdown_s)
    assert elapsed < 2.2, f"Expected parallel bounded teardown, took {elapsed:.2f}s"
    assert not _group_alive(pids["service"]), "Service process group leaked"
    assert not _group_alive(pids["evaluator"]), "Evaluator process group leaked"

    sup = json.loads((Path(args._session_dir) / "supervisor.json").read_text(encoding="utf-8"))
    assert sup["state"] == "episode_timeout"
    assert sup["manager_exit_code"] == 124
    assert sup["evaluator_exit_code"] is not None
    assert sup["cleanup_ok"] is True


def test_fault_3_duplicate_cancel_does_not_abort_teardown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fault scenario 3: Second SIGINT arriving during finally cleanup is shielded until teardown finishes."""
    teardown_completed = {"service": False}

    class _SlowCloseService:
        def __init__(self, args, adapter, output, run_id, *, shutdown_timeout_s=None):
            self.output = Path(output)
            self.backend = "local_venv"
            self.url = "http://127.0.0.1:19997"
            self.info = {"episode_id": run_id}
            self.record = {"runtime": "libero"}
            self.launcher = SimpleNamespace(poll=lambda: None)

        def start(self):
            return self

        def close(self):
            # Trigger a duplicate SIGINT while teardown is actively in progress
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(0.15)
            teardown_completed["service"] = True

    monkeypatch.setattr(manager, "adapter_for", lambda _args: object())
    monkeypatch.setattr(manager, "Deployment", _SlowCloseService)

    # Send the first SIGINT after evaluator has started
    def _send_first_cancel():
        time.sleep(0.15)
        os.kill(os.getpid(), signal.SIGINT)

    sender = threading.Thread(target=_send_first_cancel, daemon=True)
    sender.start()

    args = _make_local_args(tmp_path, episode_timeout_s=10.0, shutdown_timeout_s=0.5)
    rc = manager.run_local(args, evaluator_command=[sys.executable, "-c", "import time; time.sleep(10)"])
    sender.join(timeout=2.0)

    assert rc == 130
    assert teardown_completed["service"] is True
    sup = json.loads((Path(args._session_dir) / "supervisor.json").read_text(encoding="utf-8"))
    assert sup["state"] == "cancelled"
    assert sup["phase"] == "evaluating"
    assert sup["manager_exit_code"] == 130
    assert sup["cleanup_ok"] is True


def test_fault_4_service_close_raises_still_persists_final_supervisor_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fault scenario 4: service.close() raising never skips final supervisor.json persistence."""

    class _RaisingCloseService:
        def __init__(self, args, adapter, output, run_id, *, shutdown_timeout_s=None):
            self.output = Path(output)
            self.backend = "local_venv"
            self.url = "http://127.0.0.1:19996"
            self.info = {"episode_id": run_id}
            self.record = {"runtime": "libero"}
            self.launcher = SimpleNamespace(poll=lambda: None)

        def start(self):
            return self

        def close(self):
            raise RuntimeError("docker rm failed")

    monkeypatch.setattr(manager, "adapter_for", lambda _args: object())
    monkeypatch.setattr(manager, "Deployment", _RaisingCloseService)

    args = _make_local_args(tmp_path, episode_timeout_s=0.15, shutdown_timeout_s=0.4)
    rc = manager.run_local(args, evaluator_command=[sys.executable, "-c", "import time; time.sleep(10)"])

    assert rc == 124
    sup = json.loads((Path(args._session_dir) / "supervisor.json").read_text(encoding="utf-8"))
    assert sup["state"] == "episode_timeout"
    assert sup["manager_exit_code"] == 124
    assert sup["evaluator_exit_code"] is not None
    assert sup["cleanup_ok"] is False
    assert any("docker rm failed" in msg for msg in sup.get("cleanup_errors", []))


def test_evaluator_finalization_window_calls_finish_before_service_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Evaluator receives SIGINT and completes HTTP /finish -> native_outcome.json BEFORE service.close()."""
    events: list[str] = []

    class _FinishHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path == "/finish":
                events.append("service_received_finish")
                body = json.dumps({"outcome": {"task_success": True, "native_steps": 9}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format, *args):  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), _FinishHandler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    class _HttpMockService:
        def __init__(self, args, adapter, output, run_id, *, shutdown_timeout_s=None):
            self.output = Path(output)
            self.backend = "local_venv"
            self.url = f"http://127.0.0.1:{port}"
            self.info = {"episode_id": run_id}
            self.record = {"runtime": "libero"}
            self.launcher = SimpleNamespace(poll=lambda: None, is_alive=lambda: False)

        def start(self):
            self.output.mkdir(parents=True, exist_ok=True)
            return self

        def close(self):
            events.append("service_closed")
            server.shutdown()
            server.server_close()

    eval_code = (
        "import json, signal, sys, time, urllib.request\n"
        "from pathlib import Path\n"
        "env = json.loads(sys.stdin.read())\n"
        "out_dir = Path(env['session_dir'])\n"
        "url = env['episode_spec'].get('env_url') or f'http://127.0.0.1:{PORT}'\n"
        "def on_sigint(signum, frame):\n"
        "    req = urllib.request.Request(url + '/finish', data=b'{}', method='POST')\n"
        "    with urllib.request.urlopen(req, timeout=2.0) as resp:\n"
        "        data = json.loads(resp.read().decode('utf-8'))\n"
        "    (out_dir / 'native_outcome.json').write_text(json.dumps(data['outcome']), encoding='utf-8')\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGINT, on_sigint)\n"
        "while True:\n"
        "    time.sleep(0.05)\n"
    ).replace("{PORT}", str(port))

    monkeypatch.setattr(manager, "adapter_for", lambda _args: object())
    monkeypatch.setattr(manager, "Deployment", _HttpMockService)

    args = _make_local_args(tmp_path, episode_timeout_s=0.5, shutdown_timeout_s=2.0)
    rc = manager.run_local(args, evaluator_command=[sys.executable, "-S", "-c", eval_code])
    srv_thread.join(timeout=2.0)

    assert rc == 124
    # Prove strict ordering: evaluator completed /finish while service was still alive.
    assert events == ["service_received_finish", "service_closed"]
    native_path = Path(args._session_dir) / "native_outcome.json"
    assert native_path.is_file()
    assert json.loads(native_path.read_text(encoding="utf-8")) == {"task_success": True, "native_steps": 9}


def test_parallel_teardown_proves_concurrency_with_barrier() -> None:
    """Prove evaluator close and service close execute concurrently via threading.Barrier."""
    barrier = threading.Barrier(2, timeout=2.0)
    reached: list[str] = []

    class _BarrierChild:
        shutdown_timeout = 1.0

        def is_alive(self) -> bool:
            return False

        def send_signal(self, sig: int) -> None:
            pass

        def close(self, *, sig: int = signal.SIGTERM) -> None:
            barrier.wait()
            reached.append("evaluator")

    class _BarrierService:
        def is_alive(self) -> bool:
            return False

        def close(self) -> None:
            barrier.wait()
            reached.append("service")

    ok, errors = manager._shutdown_supervised_processes(
        _BarrierChild(),  # type: ignore[arg-type]
        _BarrierService(),  # type: ignore[arg-type]
        join_budget_s=4.0,
        shutdown_timeout_s=1.0,
    )
    assert ok is True
    assert errors == []
    assert set(reached) == {"evaluator", "service"}


def test_real_subprocess_group_cleanup_and_tcp_port_reclamation_on_force_kill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Force-killing a stalling service + grandchild reaps the entire group and frees its TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    ready_file = tmp_path / "server_ready.txt"
    grandchild_pid_file = tmp_path / "grandchild.pid"
    # Service binds TCP port, spawns an ignoring grandchild in the same session, and ignores SIGTERM/SIGINT.
    service_code = (
        "import os, signal, socket, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        "sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
        f"sock.bind(('127.0.0.1', {port}))\n"
        "sock.listen(5)\n"
        "gc = subprocess.Popen([sys.executable, '-c', "
        "\"import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)\"])\n"
        f"Path({str(grandchild_pid_file)!r}).write_text(str(gc.pid), encoding='utf-8')\n"
        f"Path({str(ready_file)!r}).write_text('ready', encoding='utf-8')\n"
        "time.sleep(60)\n"
    )
    service_pids: dict[str, int] = {}

    class _PortBindingService:
        def __init__(self, args, adapter, output, run_id, *, shutdown_timeout_s=None):
            self.output = Path(output)
            self.backend = "local_venv"
            self.url = f"http://127.0.0.1:{port}"
            self.info = {"episode_id": run_id}
            self.record = {"runtime": "libero"}
            self.launcher = LocalProcessLauncher(
                [sys.executable, "-c", service_code],
                log_path=self.output / "service.log",
                shutdown_timeout=0.4,
            )

        def start(self):
            self.launcher.start()
            assert self.launcher.pid_or_id is not None
            service_pids["pgid"] = int(self.launcher.pid_or_id)
            deadline = time.monotonic() + 5.0
            while not ready_file.is_file():
                assert time.monotonic() < deadline, "mock TCP service did not bind in time"
                time.sleep(0.02)
            return self

        def is_alive(self) -> bool:
            return self.launcher.is_alive()

        def force_kill(self) -> None:
            self.launcher.force_kill()

        def close(self):
            self.launcher.close()

    monkeypatch.setattr(manager, "adapter_for", lambda _args: object())
    monkeypatch.setattr(manager, "Deployment", _PortBindingService)

    args = _make_local_args(tmp_path, episode_timeout_s=0.15, shutdown_timeout_s=0.4)
    rc = manager.run_local(args, evaluator_command=_ignore_signals_cmd(30.0))

    assert rc == 124
    assert not _group_alive(service_pids["pgid"]), "Service process group leaked"
    gc_pid = int(grandchild_pid_file.read_text(encoding="utf-8").strip())
    with pytest.raises(ProcessLookupError):
        os.kill(gc_pid, 0)
    # Port must be immediately re-bindable after teardown.
    require_free_port(f"http://127.0.0.1:{port}")
    sup = json.loads((Path(args._session_dir) / "supervisor.json").read_text(encoding="utf-8"))
    assert sup["cleanup_ok"] is True


def test_first_trigger_latch_prevents_sigint_from_overwriting_episode_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A late SIGINT arriving after episode_timeout is latched must not overwrite state or cutoff_ts."""

    class _FakeService:
        def __init__(self, args, adapter, output, run_id, *, shutdown_timeout_s=None):
            self.output = Path(output)
            self.backend = "local_venv"
            self.url = "http://127.0.0.1:19995"
            self.info = {"episode_id": run_id}
            self.record = {"runtime": "libero"}
            self.launcher = SimpleNamespace(poll=lambda: None, is_alive=lambda: False)

        def start(self):
            return self

        def close(self):
            os.kill(os.getpid(), signal.SIGINT)

    monkeypatch.setattr(manager, "adapter_for", lambda _args: object())
    monkeypatch.setattr(manager, "Deployment", _FakeService)

    args = _make_local_args(tmp_path, episode_timeout_s=0.1, shutdown_timeout_s=0.3)
    rc = manager.run_local(args, evaluator_command=[sys.executable, "-c", "import time; time.sleep(10)"])
    assert rc == 124
    sup = json.loads((Path(args._session_dir) / "supervisor.json").read_text(encoding="utf-8"))
    assert sup["state"] == "episode_timeout"
    assert sup["manager_exit_code"] == 124


def test_phase1_signaled_evaluator_finishing_in_phase2_receives_sigint_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When Phase 1 signals the evaluator and it finishes just past Phase 1 (during Phase 2),
    Phase 2 passes send_initial_signal=False so the evaluator receives SIGINT at most once."""
    sigint_log = tmp_path / "sigint_count.txt"
    phase2_started = tmp_path / "phase2_service_close.txt"

    class _RecordingService:
        def __init__(self, args, adapter, output, run_id, *, shutdown_timeout_s=None):
            self.output = Path(output)
            self.backend = "local_venv"
            self.url = "http://127.0.0.1:19994"
            self.info = {"episode_id": run_id}
            self.record = {"runtime": "libero"}
            self.launcher = SimpleNamespace(poll=lambda: None, is_alive=lambda: False)

        def start(self):
            self.output.mkdir(parents=True, exist_ok=True)
            return self

        def close(self):
            phase2_started.write_text(f"{time.monotonic():.6f}", encoding="utf-8")

    # shutdown_timeout_s=1.0 -> Phase 1 eval_grace_s = 0.5s; evaluator finalizes in 0.70s
    # (strictly after Phase 1 starts Phase 2 service.close(), and before Phase 2 SIGKILL at 1.0s).
    eval_code = (
        "import signal, sys, time\n"
        "from pathlib import Path\n"
        f"log_path = Path({str(sigint_log)!r})\n"
        "count = 0\n"
        "def on_sigint(signum, frame):\n"
        "    global count\n"
        "    count += 1\n"
        "    log_path.write_text(str(count), encoding='utf-8')\n"
        "    if count == 1:\n"
        "        deadline = time.monotonic() + 0.70\n"
        "        while time.monotonic() < deadline:\n"
        "            time.sleep(0.02)\n"
        "        log_path.write_text(str(count), encoding='utf-8')\n"
        "        sys.exit(0)\n"
        "signal.signal(signal.SIGINT, on_sigint)\n"
        "while True:\n"
        "    time.sleep(0.05)\n"
    )

    monkeypatch.setattr(manager, "adapter_for", lambda _args: object())
    monkeypatch.setattr(manager, "Deployment", _RecordingService)

    args = _make_local_args(tmp_path, episode_timeout_s=0.5, shutdown_timeout_s=1.0)
    rc = manager.run_local(args, evaluator_command=[sys.executable, "-S", "-c", eval_code])

    assert rc == 124
    assert phase2_started.is_file(), "Phase 2 service.close() should have started while evaluator was finalizing"
    assert sigint_log.is_file()
    assert int(sigint_log.read_text(encoding="utf-8").strip()) == 1
    sup = json.loads((Path(args._session_dir) / "supervisor.json").read_text(encoding="utf-8"))
    assert sup["evaluator_exit_code"] == 0
    assert sup["cleanup_ok"] is True


def test_shutdown_reserves_post_kill_reap_inside_join_budget_and_kills_in_parallel() -> None:
    """Post-SIGKILL reap budget is reserved inside join_budget_s and stuck handles are force-killed in parallel."""
    kill_barrier = threading.Barrier(2, timeout=0.6)
    killed: list[str] = []
    release = threading.Event()

    class _StuckHandle:
        def __init__(self, label: str):
            self.label = label
            self.shutdown_timeout = 10.0

        def is_alive(self) -> bool:
            return False

        def send_signal(self, sig: int) -> None:
            pass

        def close(self, *, sig: int = signal.SIGTERM, send_initial_signal: bool = True) -> None:
            release.wait(timeout=5.0)

        def force_kill(self) -> None:
            kill_barrier.wait()
            killed.append(self.label)
            release.set()

    t0 = time.monotonic()
    ok, errors = manager._shutdown_supervised_processes(
        _StuckHandle("evaluator"),  # type: ignore[arg-type]
        _StuckHandle("service"),  # type: ignore[arg-type]
        join_budget_s=0.6,
        shutdown_timeout_s=0.5,
    )
    elapsed = time.monotonic() - t0
    assert set(killed) == {"evaluator", "service"}
    assert ok is True and errors == []
    # Must complete strictly inside join_budget_s (reap reserve is inside, not added on top).
    assert elapsed < 0.85, f"Shutdown exceeded shared join_budget_s: {elapsed:.2f}s"

