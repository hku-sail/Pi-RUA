import json
import threading
import time

import pytest
from i2rt_pause_gate import PauseGate
from i2rt_provider_recovery import ProviderRecovery, atomic, inspect_response
from organize_i2rt_runs import organize
from station_console.episodes import create_metadata
from station_console.recovery import checkpoint, continuation_instruction

COMPLETE = (
    b'event: response.completed\ndata: {"type":"response.completed","response":{"status":"completed","output":[]}}\n\n'
)


def test_partial_stream_not_delivered_and_operator_retry_keeps_request(tmp_path):
    gate = PauseGate(tmp_path)
    sent = []
    calls = []
    record = {}
    partial = b'data: {"type":"response.output_item.added","item":{"type":"function_call","name":"move"}}\n\n'

    def fetch(target, headers, body):
        calls.append(body)
        return (200, partial) if len(calls) == 1 else (200, COMPLETE)

    broker = ProviderRecovery(tmp_path, gate, fetch)
    t = threading.Thread(target=lambda: broker.run("url", {}, b"request", lambda: None, sent.append, record))
    try:
        t.start()
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            p = tmp_path / "provider-state.json"
            if p.exists() and json.loads(p.read_text())["status"] == "waiting_retry":
                break
            time.sleep(0.02)
        state = json.loads(p.read_text())
        assert state["status"] == "waiting_retry"
        assert not sent and len(calls) == 1
        assert gate.enter(model=False, method="POST", path="/steps") is not None
        atomic(tmp_path / "provider-command.json", dict(action="retry", request_id="stale", attempt=1))
        time.sleep(0.6)
        assert len(calls) == 1
        atomic(tmp_path / "provider-command.json", dict(action="retry", request_id=state["request_id"], attempt=1))
        t.join(3)
        assert not t.is_alive()
        assert calls == [b"request", b"request"] and sent == [COMPLETE]
        assert gate.need_capture and gate.need_model
        assert gate.enter(model=False, method="POST", path="/steps") is not None
    finally:
        gate.close()


def test_fatal_auth_not_retried(tmp_path):
    gate = PauseGate(tmp_path)
    sent = []
    try:
        b = ProviderRecovery(tmp_path, gate, lambda *_: (401, b"{}"))
        assert not b.run("url", {}, b"{}", lambda: None, sent.append, {})
        assert json.loads((tmp_path / "provider-state.json").read_text())["status"] == "failed"
        assert b"Provider failed: HTTP 401" in sent[0]
    finally:
        gate.close()


def test_provider_errors_classified():
    assert inspect_response(503, b"{}") == ("HTTP 503", True)
    assert inspect_response(200, b'data: {"type":"error","error":{"code":"server_error"}}\n') == ("server_error", True)
    assert inspect_response(200, COMPLETE) == (None, False)


def test_interrupted_checkpoint_refuses_uncertain_actions(tmp_path):
    create_metadata(tmp_path, "egg", "egg in bowl", dict(model="gpt", provider="test", id="test"), "codex")
    (tmp_path / "summary.json").write_text(json.dumps(dict(session_completed=False, dispatched_commands=1)))
    (tmp_path / "controller").mkdir()
    p = tmp_path / "controller/control.jsonl"
    p.write_text(json.dumps(dict(event="dispatch", request_id="x")) + "\n")
    with pytest.raises(ValueError, match="Unresolved"):
        checkpoint(tmp_path)
    with p.open("a") as f:
        f.write(json.dumps(dict(event="result", request_id="x", result={"ok": True})) + "\n")
    data = checkpoint(tmp_path)
    assert len(data["control_receipts"]) == 2
    text = continuation_instruction("egg", data)
    assert "capture_scene" in text and "不要重置场景" in text


def test_run_migration_preserves_legacy_paths_and_evaluation_only(tmp_path):
    (tmp_path / "old-debug").mkdir()
    (tmp_path / "old-debug/result.json").write_text("original")
    (tmp_path / "formal").mkdir()
    (tmp_path / "formal/episode.json").write_text('{"model_profile":"gpt"}')
    plan = organize(tmp_path)
    assert len(plan) == 2 and not (tmp_path / "debug").exists()
    organize(tmp_path, True)
    assert (tmp_path / "old-debug/result.json").read_text() == "original"
    assert (tmp_path / "old-debug").is_symlink()
    assert [p.name for p in (tmp_path / "evaluation").iterdir()] == ["formal"]
    assert organize(tmp_path) == []


def test_waiting_retry_can_be_paused_without_deadlock(tmp_path):
    gate = PauseGate(tmp_path)
    try:
        assert gate.enter(model=True, method="POST", path="/responses") is None
        gate.set_recovery(True)
        atomic(tmp_path / "panel-command.json", dict(epoch=1, pause=True))
        with gate.lock:
            gate.refresh()
            gate.publish()
        state = json.loads((tmp_path / "panel-gate.json").read_text())
        assert state["status"] == "paused" and state["active_requests"] == 0
        assert state["parked_model_requests"] == 1
        atomic(tmp_path / "panel-command.json", dict(epoch=2, pause=False))
        with gate.lock:
            gate.refresh()
        gate.set_recovery(False)
        gate.leave(method="POST", path="/responses", success=True)
        assert gate.need_capture and gate.need_model
        assert gate.active == 0
    finally:
        gate.close()


def test_restore_does_not_restart_or_enable(tmp_path):
    from station_console.supervisor import Supervisor

    root = tmp_path / "evaluation"
    run = root / "r1"
    run.mkdir(parents=True)
    create_metadata(run, "egg", "task", dict(model="gpt", provider="test", id="test"), "codex")
    (run / "summary.json").write_text('{"session_completed":false,"agent_error":"HTTP 503"}')
    s = Supervisor(dict(source=str(tmp_path), runs=str(root)), tmp_path / "station", demo=True)
    assert s.task["id"] == "r1" and s.task["status"] == "failed"
    assert s.controller is None and s.last["status"] == "OFF"
    assert s.state()["task"]["can_continue"]
