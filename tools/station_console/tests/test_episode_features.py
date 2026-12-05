import gzip
import json
import time

import pytest
from i2rt_model_profiles import profile
from i2rt_pause_gate import PauseGate
from station_console.episodes import annotate, create_metadata
from station_console.exports import execution_intervals


def command(root, epoch, pause, instruction=None):
    temp = root / "command.new"
    temp.write_text(json.dumps(dict(epoch=epoch, pause=pause, instruction=instruction)))
    temp.replace(root / "panel-command.json")


def test_pause_drains_and_resume_reobserves(tmp_path):
    gate = PauseGate(tmp_path)
    try:
        assert gate.enter(model=False, method="POST", path="/steps") is None
        command(tmp_path, 1, True)
        with gate.lock:
            gate.refresh()
            gate.publish()
        assert json.loads((tmp_path / "panel-gate.json").read_text())["status"] == "pausing"
        assert gate.enter(model=False, method="POST", path="/steps")
        assert gate.enter(model=True, method="POST", path="/responses") == "wait"
        gate.leave(method="POST", path="/steps", success=True)
        assert json.loads((tmp_path / "panel-gate.json").read_text())["status"] == "paused"
        command(tmp_path, 2, False, "put egg in bowl")
        assert "Updated task" in gate.enter(model=False, method="POST", path="/steps")
        assert gate.enter(model=False, method="POST", path="/steps")
        assert gate.enter(model=False, method="POST", path="/captures") is None
        gate.leave(method="POST", path="/captures", success=False)
        assert gate.enter(model=False, method="POST", path="/steps")
        assert gate.enter(model=False, method="POST", path="/captures") is None
        gate.leave(method="POST", path="/captures", success=True)
        assert gate.enter(model=False, method="POST", path="/steps")
        assert gate.enter(model=True, method="POST", path="/responses") is None
        gate.leave(method="POST", path="/responses", success=True)
        assert gate.enter(model=False, method="POST", path="/steps") is None
        gate.leave(method="POST", path="/steps", success=True)
    finally:
        gate.close()


def test_pause_during_capture_does_not_count_as_resume_observation(tmp_path):
    gate = PauseGate(tmp_path)
    try:
        gate.enter(model=False, method="POST", path="/captures")
        command(tmp_path, 1, True)
        with gate.lock:
            gate.refresh()
        gate.leave(method="POST", path="/captures", success=True)
        command(tmp_path, 2, False)
        gate.enter(model=False, method="POST", path="/steps")
        assert gate.need_capture
    finally:
        gate.close()


def test_metadata_backend_and_revisions(tmp_path):
    meta = create_metadata(tmp_path, "鸡蛋入碗", "original", profile("gpt-6.2-astra"), "codex")
    assert meta["display_name"].endswith("--gpt-6.2-astra--codex")
    updated = annotate(tmp_path, "trial2", "annotation")
    assert updated["original_task"] == "original"
    assert updated["id"] == meta["id"]
    assert updated["revisions"][0]["task"] == "original"
    with pytest.raises(ValueError):
        annotate(tmp_path, "../escape", "x")


def test_motion_intervals_do_not_include_reasoning_or_manual_control():
    records = [
        dict(event="dispatch", request_id="a", monotonic_s=10),
        dict(event="result", request_id="a", monotonic_s=12),
        dict(event="dispatch", request_id="b", monotonic_s=30),
        dict(event="rejected_or_failed", request_id="b", monotonic_s=31),
    ]
    assert execution_intervals(records, 0, 40) == [(9.85, 12.15), (29.85, 31.15)]
    with pytest.raises(ValueError, match="unresolved"):
        execution_intervals(records[:1], 0, 40)
    with pytest.raises(ValueError, match="No recorded"):
        execution_intervals([], 0, 40)


def test_unknown_model_cannot_fallback():
    with pytest.raises(ValueError):
        profile("typo")


def test_conversation_preserves_reasoning_and_exact_request(tmp_path):
    from station_console.conversation import detail, request_detail

    session = tmp_path / "agent/result/sessions/test"
    exchange = session / "codex_responses/exchange_0000"
    exchange.mkdir(parents=True)
    (session / "trajectory.jsonl").write_text("")
    req = dict(model="gpt-6.2-astra", instructions="system fact", input=[dict(role="user", content="egg")], tools=[])
    (exchange / "request.provider.json.gz").write_bytes(gzip.compress(json.dumps(req).encode()))
    response = dict(
        output=[
            dict(type="reasoning", content=[dict(type="reasoning_text", text="returned reasoning")]),
            dict(type="message", role="assistant", content=[dict(type="output_text", text="reply")]),
        ]
    )
    (exchange / "response.body.gz").write_bytes(gzip.compress(json.dumps(response).encode()))
    result = detail(tmp_path)
    assert any(m.get("thinking") == "returned reasoning" for m in result["conversation"]["messages"])
    assert request_detail(tmp_path, "exchange_0000")["request"] == req
    with pytest.raises(ValueError):
        request_detail(tmp_path, "../secret")


def test_pause_rejection_is_definitively_not_started():
    from pi_rua.core.contracts import ProtocolError
    from pi_rua.envs.services.environment.client import EnvironmentRequestError

    error = EnvironmentRequestError(
        ProtocolError(code="operator_pause", message="paused", execution_status="not_started")
    )
    assert not error.execution_uncertain


def test_stop_cancels_paused_episode(tmp_path):
    import threading

    from station_console.supervisor import Supervisor

    s = Supervisor(dict(source=str(tmp_path), runs=str(tmp_path / "runs")), tmp_path / "station", demo=True)
    s.task = dict(id="test", status="paused", cancel=threading.Event())
    s.stop("operator_lease_expired")
    assert s.task["cancel"].is_set()
    assert s.task["status"] == "finishing"


def test_resume_rejects_stale_gate(tmp_path):
    from station_console.supervisor import Supervisor

    root = tmp_path / "runs"
    run = root / "test"
    run.mkdir(parents=True)
    (run / "panel-gate.json").write_text(
        json.dumps(dict(epoch=1, status="paused", observed_monotonic_s=time.monotonic() - 10))
    )
    s = Supervisor(dict(source=str(tmp_path), runs=str(root)), tmp_path / "station", demo=True)
    s.task = dict(id="test", status="paused", gate_epoch=1)
    with pytest.raises(ValueError, match="stale"):
        s.pause_task(False)
    assert s.task["status"] == "paused"


def test_browser_derivative_preserves_original(tmp_path):
    import cv2
    import numpy as np
    from station_console.playback import prepare

    (tmp_path / "video").mkdir()
    (tmp_path / "summary.json").write_text("{}")
    originals = {}
    for name in ("head", "left_wrist", "right_wrist"):
        path = tmp_path / "video" / f"{name}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
        for _ in range(3):
            writer.write(np.full((48, 64, 3), 80, dtype=np.uint8))
        writer.release()
        originals[path] = path.read_bytes()
    job = prepare(tmp_path, 0)
    deadline = time.monotonic() + 15
    while job["status"] in ("queued", "encoding") and time.monotonic() < deadline:
        time.sleep(0.1)
        job = prepare(tmp_path, 0)
    assert job["status"] == "ready", job
    for path, data in originals.items():
        assert path.read_bytes() == data
        browser = path.with_name(path.stem + ".browser.mp4")
        cap = cv2.VideoCapture(str(browser))
        assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == 3
        cap.release()
