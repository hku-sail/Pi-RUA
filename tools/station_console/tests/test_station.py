import copy
import importlib.util
import json
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urljoin

import pytest
from fastapi.testclient import TestClient
from station_console.server import create_app
from station_console.supervisor import Supervisor

from pi_rua.envs.adapters.i2rt.control import ExecutionPolicy
from pi_rua.envs.adapters.i2rt.managed import managed_bridge

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("panel_bridge", ROOT / "scripts/deployment/i2rt_controller.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Robot:
    session_id = None
    control_period_s = 0.02

    def __init__(self):
        self.on = False
        self.q = {n: [0.0] * 6 + [1.0] for n in ("left", "right")}
        self.generation = 0
        self.calls = []
        self.entered = threading.Event()
        self.release = threading.Event()
        self.block = False
        self.planner = SimpleNamespace(plan_home=self.plan)

    def status(self, **kwargs):
        if not self.on:
            return dict(status="OFF")
        return dict(
            status="READY",
            generation=self.generation,
            arrival=dict(settled=True),
            fault=None,
            arms={
                n: dict(position=tuple(q), velocity=(0.0,) * 7, sampled_monotonic_s=time.monotonic())
                for n, q in self.q.items()
            },
            targets=copy.deepcopy(self.q),
        )

    def open(self):
        self.on = True
        self.session_id = "robot-session"

    def close(self):
        self.on = False
        self.session_id = None

    def wait_settled(self, *args):
        pass

    def observe(self):
        return dict(control_snapshot=self.status())

    def stop(self):
        self.generation += 1
        self.release.set()

    def execute(self, action, **kwargs):
        self.calls.append(action)
        self.entered.set()
        if self.block:
            self.release.wait(2)
        row = action["positions"][-1]
        self.q = dict(left=row[:7], right=row[7:])
        self.generation += 1
        return SimpleNamespace(to_record=lambda: dict(status="completed", settled=True))

    def plan(self, *args, **kwargs):
        assert kwargs["opens_grippers"] is False
        goal = self.q["left"] + self.q["right"]
        goal[5 if args[2] == "left" else 12] = 0.02
        return dict(goal_targets=goal), None


@pytest.fixture
def bridge(tmp_path):
    robot = Robot()
    policy = ExecutionPolicy([[-3.0] * 6 + [0.0]] * 2, [[3.0] * 6 + [1.0]] * 2, mode="manipulation", allow_gripper=True)
    return managed_bridge(module.Bridge)(robot, policy, tmp_path / "control.jsonl")


def begin(bridge):
    bridge.call("enable", {})
    return bridge.call("begin-run", dict(run_id="run-1"))


def move(bridge, scope):
    state = bridge.state()
    target = copy.deepcopy(state["targets"])
    target["left"][5] += 0.01
    return dict(
        **scope,
        request_id="move-1",
        session=state["controller_session"],
        generation=state["generation"],
        targets=target,
    )


def test_off_no_motor_and_no_tuple_failure(bridge):
    assert bridge.state()["status"] == "OFF"
    scope = begin(bridge)
    bridge.call("execute", move(bridge, scope))
    assert len(bridge.robot.calls) == 1


def test_stop_revokes_scope_and_reset_requires_task_end(bridge):
    scope = begin(bridge)
    body = move(bridge, scope)
    bridge.call("stop", {})
    with pytest.raises(ValueError, match="revoked"):
        bridge.call("execute", body)
    with pytest.raises(ValueError, match="finish"):
        bridge.call("reset-stop", {})
    bridge.call("end-run", dict(run_id="run-1"))
    bridge.call("reset-stop", {})
    assert not bridge.stopped and bridge.robot.on
    with pytest.raises(ValueError, match="revoked"):
        bridge.call("execute", body)


def test_state_stop_bypass_long_motion(bridge):
    scope = begin(bridge)
    bridge.robot.block = True
    thread = threading.Thread(target=bridge.call, args=("execute", move(bridge, scope)))
    thread.start()
    assert bridge.robot.entered.wait(1)
    start = time.monotonic()
    assert bridge.call("state", {})["arms"]
    bridge.call("stop", {})
    assert time.monotonic() - start < 0.5
    thread.join(3)
    assert not thread.is_alive()


def test_home_cancel_and_freshness(bridge):
    bridge.call("enable", {})
    plan = bridge.call("home-preview", dict(side="left"))
    assert not bridge.robot.calls and plan["opens_grippers"] is False
    bridge.call("home-cancel", {})
    with pytest.raises(ValueError):
        bridge.call("home-confirm", dict(plan_id=plan["plan_id"]))
    plan = bridge.call("home-preview", dict(side="left"))
    bridge.robot.q["left"][0] += 0.003
    with pytest.raises(ValueError, match="joints changed"):
        bridge.call("home-confirm", dict(plan_id=plan["plan_id"]))
    assert not bridge.robot.calls


def test_home_uses_bounded_single_arm_bridge(bridge):
    bridge.call("enable", {})
    plan = bridge.call("home-preview", dict(side="right"))
    bridge.call("home-confirm", dict(plan_id=plan["plan_id"]))
    assert bridge.robot.q["left"] == [0.0] * 6 + [1.0]
    assert bridge.robot.q["right"][5] == 0.02
    assert bridge.robot.q["right"][6] == 1.0


def test_home_stop_invalidates_plan(bridge):
    bridge.call("enable", {})
    plan = bridge.call("home-preview", dict(side="left"))
    bridge.call("stop", {})
    with pytest.raises(ValueError):
        bridge.call("home-confirm", dict(plan_id=plan["plan_id"]))
    assert not bridge.robot.calls


def test_owner_epoch_new_run(bridge):
    old = begin(bridge)
    bridge.call("end-run", dict(run_id="run-1"))
    bridge.call("reset-stop", {})
    new = bridge.call("begin-run", dict(run_id="run-2"))
    assert old["run_token"] != new["run_token"]
    with pytest.raises(ValueError):
        bridge.call("execute", move(bridge, old))
    with pytest.raises(ValueError):
        bridge.call("stop", dict(run_id="run-1"))
    assert not bridge.stopped


def station(tmp_path):
    return Supervisor(dict(source=str(ROOT), runs=str(tmp_path / "runs")), tmp_path / "session", demo=True)


def test_auth_csrf_demo_and_replay_path(tmp_path):
    s = station(tmp_path)
    with TestClient(create_app(s, "test-token")) as client:
        assert client.get("/api/station/state").status_code == 401
        assert client.post("/api/login", json=dict(token="test-token")).status_code == 403
        headers = {"X-Station": "1"}
        assert client.post("/api/login", json=dict(token="test-token"), headers=headers).status_code == 200
        assert (
            client.post("/api/station/lease", json={}, headers={**headers, "origin": "http://evil.test"}).status_code
            == 403
        )
        assert client.post("/api/station/lease", json={}, headers=headers).status_code == 200
        r = client.post("/api/station/enable", json=dict(command_id="enable"), headers=headers)
        assert r.status_code == 409 and "DEMO" in r.json()["error"]
        assert client.get("/api/runs/missing/data").status_code == 404
        assert client.get("/").status_code == 200


def test_command_id_never_replays(tmp_path):
    s = station(tmp_path)
    s.demo = False
    s.owner = "a"
    s.lease_at = time.monotonic()
    calls = []
    s._operation = lambda op, body: calls.append(op)
    body = {"command_id": "same"}
    s.submit("enable", body, "a")
    s.submit("enable", body, "a")
    for _ in range(20):
        if calls:
            break
        time.sleep(0.01)
    assert calls == ["enable"]
    with pytest.raises(ValueError):
        s.submit("disable", body, "a")


def test_lease_exclusive(tmp_path):
    s = station(tmp_path)
    s.lease("alice")
    with pytest.raises(ValueError):
        s.lease("bob")


def test_recorder_index(tmp_path):
    import numpy as np
    from station_console.media import Recorder

    record = Recorder(tmp_path / "video", 0)
    for i in range(4):
        record.put(
            "head",
            dict(
                rgb=np.zeros((48, 84, 3), dtype=np.uint8),
                frame_number=i,
                received_monotonic_s=i / 30,
                received_unix_s=100 + i / 30,
            ),
        )
    record.close()
    rows = [json.loads(line) for line in (tmp_path / "video/frames.jsonl").read_text().splitlines()]
    assert [row["video_frame_index"] for row in rows] == list(range(4))
    assert not record.error


def test_reset_rejects_in_progress_brake(bridge):
    bridge.call("enable", {})
    bridge.stopped = True
    bridge.stop_lock.acquire()
    try:
        with pytest.raises(ValueError, match="Braking"):
            bridge.call("reset-stop", {})
    finally:
        bridge.stop_lock.release()


def test_small_frame_gap_is_counted_not_hidden(tmp_path):
    import numpy as np
    from station_console.media import Recorder

    record = Recorder(tmp_path / "video", 0)
    for number in (0, 1, 3, 4):
        record.put(
            "head",
            dict(
                rgb=np.zeros((48, 84, 3), dtype=np.uint8),
                frame_number=number,
                received_monotonic_s=number / 30,
                received_unix_s=100 + number / 30,
            ),
        )
    record.close()
    assert record.frame_gaps["head"] == 1
    assert not record.error


def test_trace_route_reuses_readonly_viewer(tmp_path):
    s = station(tmp_path)
    s.config["trace_enabled"] = True
    with TestClient(create_app(s, "test-token")) as client:
        assert client.get("/trace").status_code == 401
        client.post("/api/login", json={"token": "test-token"}, headers={"X-Station": "1"})
        assert client.get("/trace").status_code == 200
        value = client.get("/api/trace-runs").json()
        assert value["readonly"] is True
        assert value["runs"] == []
        # Verify HTML assets and transitive JS imports, not only the Trace shell.
        html = client.get("/trace").text
        pending = re.findall(r'(?:src|href)="(/static/[^"?]+)(?:[^"]*)"', html)
        pending.append("/static/conversation.js")
        visited = set()
        while pending:
            url = pending.pop()
            if url in visited:
                continue
            visited.add(url)
            response = client.get(url)
            assert response.status_code == 200, url
            if url.endswith(".js"):
                assert "javascript" in response.headers["content-type"], url
                imports = re.findall(r"(?:from\s+|import\s*)['\"]([^'\"]+)['\"]", response.text)
                pending.extend(urljoin(url, source) for source in imports if source.startswith((".", "/")))
        assert "/static/shared/html.js" in visited
        assert "/static/trace/views-conversation.js" in visited


def test_camera_disconnect_reconnect_releases_owner():
    from station_console.media import Media

    class Source:
        def __init__(self):
            self.rig = None
            self.opens = 0
            self.closes = 0

        def ensure_rig(self):
            self.opens += 1
            self.rig = SimpleNamespace(lock=threading.Lock(), frames={}, check=lambda: None)

        def close(self):
            self.closes += 1
            self.rig = None

    source = Source()
    media = Media(source)
    media.start()
    assert media.status()["online"]
    media.disconnect()
    assert not media.status()["online"] and source.rig is None
    with pytest.raises(ValueError, match="disconnected"):
        media.capture()
    media.start()
    assert source.opens == 2 and media.status()["online"]
    media.disconnect()
    assert source.closes == 2


def test_camera_disconnect_rejects_recording_and_active_task(tmp_path):
    from station_console.media import Media

    source = SimpleNamespace(close=lambda: pytest.fail("Must not close camera"))
    media = Media(source)
    media.recorder = object()
    with pytest.raises(ValueError, match="recording"):
        media.disconnect()
    s = station(tmp_path)
    s.media = media
    s.task = dict(status="running")
    with pytest.raises(ValueError, match="Finish task"):
        s._operation("cameras-disconnect", {})
    assert s.camera_disconnecting is False


def test_history_page_is_separate(tmp_path):
    s = station(tmp_path)
    with TestClient(create_app(s, "test-token")) as client:
        live = client.get("/").text
        history = client.get("/history").text
        assert 'data-page="history"' in history
        assert 'id="runs"' in history and 'id="runs"' not in live
        assert 'data-op="cameras-disconnect"' in live
        assert 'class="camera-grid"' in live


def test_right_home_holds_measured_left_with_arrival_error(bridge):
    bridge.call("enable", {})
    original = bridge.robot.status
    bridge.robot.q["left"][3] = 0.0071

    def status(**kw):
        value = original(**kw)
        value["targets"]["left"][3] = 0.0
        return value

    bridge.robot.status = status
    plan = bridge.call("home-preview", dict(side="right"))
    assert plan["targets"]["left"][3] == 0.0071
    bridge.call("home-confirm", dict(plan_id=plan["plan_id"]))
    assert all(row[3] == pytest.approx(0.0071) for action in bridge.robot.calls for row in action["positions"])


def test_both_home_sequential_preserves_grippers(bridge):
    bridge.robot.q["left"][6], bridge.robot.q["right"][6] = 0.3, 0.7
    bridge.call("enable", {})
    plan = bridge.call("home-preview", dict(side="both"))
    assert plan["trajectory_limits"] == dict(velocity=0.5, acceleration=1.0, jerk=5.0, dt=0.02)
    assert [(s["kind"], s["side"]) for s in plan["steps"]] == [("move", "left"), ("move", "right")]
    bridge.call("home-confirm", dict(plan_id=plan["plan_id"]))
    assert sum(len(a["positions"]) / a["rate_hz"] for a in bridge.robot.calls) == pytest.approx(plan["duration_s"])
    assert len(bridge.robot.calls) == 2
    assert bridge.robot.calls[0]["positions"][-1][12] == 0
    assert bridge.robot.calls[1]["positions"][0][5] == 0.02
    for action in bridge.robot.calls:
        for row in action["positions"]:
            assert row[6] == 0.3 and row[13] == 0.7


def test_home_opens_only_after_both_home(bridge):
    bridge.robot.q["left"][6] = bridge.robot.q["right"][6] = 0.0
    original = bridge.robot.execute
    opened = []

    def execute(action, **kwargs):
        if action["type"] == "gripper":
            assert all(bridge.robot.q[n][5] == 0.02 for n in ("left", "right"))
            opened.append(action["side"])
            bridge.robot.q[action["side"]][6] = 1.0
            return SimpleNamespace(to_record=lambda: dict(status="completed", settled=True))
        return original(action, **kwargs)

    bridge.robot.execute = execute
    bridge.call("enable", {})
    plan = bridge.call("home-preview", dict(side="both", opens_grippers=True))
    assert not opened
    assert plan["gripper_timing"] == "after_all_home"
    bridge.call("home-confirm", dict(plan_id=plan["plan_id"]))
    assert opened == ["left", "right"]


def test_home_stop_does_not_start_next_arm(bridge):
    original = bridge.robot.execute

    def execute(*args, **kw):
        result = original(*args, **kw)
        bridge.stop("test_operator_stop")
        return result

    bridge.robot.execute = execute
    bridge.call("enable", {})
    plan = bridge.call("home-preview", dict(side="both", opens_grippers=True))
    bridge.call("home-confirm", dict(plan_id=plan["plan_id"]))
    assert len(bridge.robot.calls) == 1
    assert bridge.robot.q["right"][5] == 0


def test_home_gripper_option_requires_bool(bridge):
    bridge.call("enable", {})
    with pytest.raises(ValueError, match="boolean"):
        bridge.call("home-preview", dict(side="left", opens_grippers="false"))


def test_rollout_boundary_starts_once_on_real_session_event(tmp_path):
    s = station(tmp_path)
    s.task = dict(id="episode-1", status="running", cancel=threading.Event())
    calls = []
    s.media = SimpleNamespace(record=lambda run, **kwargs: calls.append(run))
    for row in [dict(type="ToolResult"), dict(type="ModelRequest", phase="finished"), dict(type="home_result")]:
        s._observe_model_row(s.task, row)
    assert not calls and "rollout_started_monotonic_s" not in s.task
    timestamp = time.time() - 0.1
    s._observe_model_row(s.task, dict(type="SessionStart", timestamp=timestamp))
    s._observe_model_row(s.task, dict(type="ModelRequest", phase="started", timestamp=time.time()))
    assert len(calls) == 1
    assert s.task["rollout_started_unix_s"] == timestamp
    events = s.events.after(0)["events"]
    assert len([e for e in events if e["kind"] == "rollout_started"]) == 1


def test_cancelled_start_does_not_record_rollout(tmp_path):
    s = station(tmp_path)
    s.task = dict(id="episode-1", status="starting", cancel=threading.Event())
    s.task["cancel"].set()
    s.media = SimpleNamespace(record=lambda run, **kwargs: pytest.fail("Cancelled before rollout"))
    s._observe_model_row(s.task, dict(type="SessionStart", timestamp=time.time()))
    assert "rollout_started_monotonic_s" not in s.task


def test_episode_control_excludes_manual_and_startup(tmp_path):
    s = station(tmp_path)
    s.control_file.parent.mkdir(parents=True)
    rows = [
        dict(event="home_result", run_id=None, monotonic_s=11),
        dict(event="run_started", run_id="r1", monotonic_s=9),
        dict(event="dispatch", run_id="r1", monotonic_s=12),
        dict(event="dispatch", run_id="other", monotonic_s=12),
    ]
    s.control_file.write_text("\n".join(json.dumps(r) for r in rows))
    assert s.episode_control_rows(dict(id="r1")) == []
    result = s.episode_control_rows(dict(id="r1", rollout_started_monotonic_s=10))
    assert [json.loads(r) for r in result] == [rows[2]]


def test_recording_discards_frames_before_rollout(tmp_path):
    import numpy as np
    from station_console.media import Recorder

    record = Recorder(tmp_path / "video", 0, not_before=10)
    for i, t in enumerate((9.99, 10.01)):
        record.put(
            "head",
            dict(
                rgb=np.zeros((48, 84, 3), dtype=np.uint8),
                frame_number=i,
                received_monotonic_s=t,
                received_unix_s=t + 100,
            ),
        )
    record.close()
    rows = [json.loads(r) for r in (tmp_path / "video/frames.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["received_monotonic_s"] == 10.01


def test_home_refreshes_feedback_after_planner_delay(bridge):
    original = bridge.robot.planner.plan_home

    def slow(*args, **kw):
        time.sleep(0.27)
        return original(*args, **kw)

    bridge.robot.planner.plan_home = slow
    bridge.call("enable", {})
    plan = bridge.call("home-preview", dict(side="right"))
    assert plan["side"] == "right"
    assert not bridge.robot.calls


@pytest.mark.parametrize("field", ["source", "runs"])
@pytest.mark.parametrize("value", [None, "", "   "])
def test_panel_rejects_unset_paths_before_creating_session(tmp_path, field, value):
    config = dict(source=str(ROOT), runs=str(tmp_path / "runs"))
    config[field] = value
    with pytest.raises(ValueError, match=field):
        Supervisor(config, tmp_path / "session", demo=True)
    assert not (tmp_path / "session").exists()


def test_hardware_start_requires_private_paths_before_loading_sdk(tmp_path):
    station = Supervisor(dict(source=str(ROOT), runs=str(tmp_path / "runs")), tmp_path / "session")
    assert station.default_task == ""
    with pytest.raises(ValueError, match="runtime, pear_python, controller_config, station_config"):
        station.start()
    assert station.controller is None
    assert station.worker is None
