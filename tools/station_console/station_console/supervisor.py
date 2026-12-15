"""Server-side station owner. Browser loss revokes control, never removes torque implicitly."""

import hashlib
import json
import os
import signal
import subprocess
import threading
import time
import uuid
from pathlib import Path

import httpx
import yaml
from i2rt_model_profiles import profile, public_profiles

from pi_rua.envs.adapters.i2rt.control import ControllerClient
from pi_rua.envs.adapters.i2rt.results import run_summary

from .episodes import annotate, atomic_json, create_metadata, read_metadata
from .events import Events
from .recovery import can_continue, checkpoint, continuation_instruction, provider_state


class Supervisor:
    def __init__(self, config, output, *, demo=False):
        self.config, self.output, self.demo = dict(config), Path(output), demo
        self._require_paths("source", "runs")
        self.config["source"] = str(Path(config["source"]).resolve())
        config = self.config
        task_file = config.get("task_file")
        self.default_task = Path(task_file).read_text() if task_file else ""
        self.output.mkdir(parents=True, exist_ok=False)
        self.events = Events(self.output / "events.jsonl")
        self.socket = self.output / "controller.sock"
        self.lock, self.operations_lock = threading.RLock(), threading.Lock()
        self.operations = {}
        self.controller = None
        self.streams = []
        self.owner, self.lease_at = None, 0
        self.task = None
        self.manual_recording = None
        self.camera_disconnecting = False
        self.last = dict(status="OFF", arms={})
        self.errors = []
        self.media, self.geometry = None, None
        self.closed = threading.Event()
        self.worker = None
        self.heartbeat_worker = None
        self.camera_token = uuid.uuid4().hex
        self.env = dict(
            os.environ,
            PYTHONPATH=str(Path(config["source"]) / "src"),
            PYTHONNOUSERSITE="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        self.tail_lock = threading.Lock()
        self.log_offset = 0
        self.trace_offsets = {}
        self.control_file = self.output / "controller" / "control.jsonl"
        # Restore only a finalized evaluation for inspection/explicit continuation, never launch it.
        for run in sorted(Path(config["runs"]).glob("*"), reverse=True):
            if (run / "summary.json").is_file() and (run / "episode.json").is_file():
                summary = json.loads((run / "summary.json").read_text())
                metadata = read_metadata(run)
                self.task = dict(
                    id=run.name,
                    status="finished" if summary.get("session_completed") else "failed",
                    summary=summary,
                    metadata=metadata,
                    cancel=threading.Event(),
                    model_profile=metadata.get("model_profile"),
                )
                break
        self.events.emit("station_started", demo=demo)

    def _require_paths(self, *names):
        missing = [
            name for name in names if not isinstance(self.config.get(name), str) or not self.config[name].strip()
        ]
        if missing:
            raise ValueError("Set private station configuration paths: " + ", ".join(missing))

    def call(self, operation, **body):
        with_client = ControllerClient(self.socket)
        try:
            return with_client.call(operation, **body)
        finally:
            with_client.close()

    def start(self):
        if not self.demo:
            self._require_paths("runtime", "pear_python", "controller_config", "station_config")
            from types import SimpleNamespace

            from pi_rua.envs.adapters.i2rt.backend import I2rtPreviewBackend
            from pi_rua.envs.adapters.i2rt.live_source import ControllerCaptureSource

            from .media import Media

            self.geometry = I2rtPreviewBackend(
                self.config["station_config"], SimpleNamespace(mode="recorded"), episode_id="panel-preflight"
            )
            if self.geometry.config["profile"] != dict(width=848, height=480, fps=30):
                raise ValueError("Panel requires retained 848x480@30 profile")
            # Validate the same immutable geometry and controller provenance as the CLI.
            tcp = self.geometry.kinematics.tcp
            contract = self.geometry.control_contract
            if contract is None:
                raise ValueError("Panel requires a pinned station control contract")
            contract.check_controller_config(self.config["controller_config"])
            if (
                not tcp
                or tcp["controller_config_sha256"]
                != hashlib.sha256(Path(self.config["controller_config"]).read_bytes()).hexdigest()
            ):
                raise ValueError("TCP/controller configuration mismatch")
            for name, digest in tcp["sdk_xml_sha256"].items():
                if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
                    raise ValueError("TCP dependency changed")
            client = ControllerClient(self.socket)
            source = ControllerCaptureSource(
                self.geometry.config, client, self.geometry.geometry, self.geometry.candidate
            )
            self.media = Media(source, self.config.get("minimum_free_gb", 5))
            self.controller = self.launch(
                [
                    self.config["pear_python"],
                    str(Path(self.config["source"]) / "scripts/deployment/i2rt_controller.py"),
                    "--config",
                    self.config["controller_config"],
                    "--contract",
                    str(Path(self.config["station_config"]).parent / self.geometry.config["control_contract"]["path"]),
                    "--serve-hardware",
                    "--managed",
                    "--allow-gripper",
                    "--mode",
                    "manipulation",
                    "--socket",
                    str(self.socket),
                    "--output",
                    str(self.output / "controller"),
                ],
                self.output / "controller.log",
            )
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                if self.controller.poll() is not None:
                    raise RuntimeError("Controller failed; inspect controller.log")
                try:
                    self.last = self.call("state")
                    contract.check_peer(self.last)
                    break
                except (OSError, httpx.HTTPError):
                    time.sleep(0.1)
            else:
                raise TimeoutError("Controller startup timeout")
        self.worker = threading.Thread(target=self._watch, daemon=True)
        self.worker.start()
        if not self.demo:
            self.heartbeat_worker = threading.Thread(target=self._heartbeat, daemon=True)
            self.heartbeat_worker.start()

    def _heartbeat(self):
        while not self.closed.wait(0.5):
            try:
                with self.lock:
                    expired = bool(self.owner and time.monotonic() - self.lease_at > 10)
                    if expired:
                        self.owner = None
                if expired:
                    self.stop("operator_lease_expired")
                self.call("heartbeat")
            except Exception as exc:
                self.errors = ["Controller heartbeat failed: " + str(exc)]

    def launch(self, command, log, env=None):
        stream = Path(log).open("w")
        self.streams.append(stream)
        return subprocess.Popen(
            command, env=env or self.env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
        )

    def lease(self, owner):
        with self.lock:
            if self.owner and self.owner != owner:
                raise ValueError("Another operator owns control")
            self.owner, self.lease_at = owner, time.monotonic()
        return self.state()

    def require_owner(self, owner):
        with self.lock:
            if owner != self.owner or time.monotonic() - self.lease_at > 10:
                raise ValueError("Acquire current control lease first")

    def state(self):
        with self.lock:
            task = {
                k: v
                for k, v in (self.task or {}).items()
                if k
                in (
                    "id",
                    "status",
                    "summary",
                    "reason",
                    "metadata",
                    "pause_at",
                    "activity",
                    "rollout_started_monotonic_s",
                    "rollout_started_unix_s",
                )
            }
            if task.get("id"):
                run = Path(self.config["runs"]) / task["id"]
                task["provider"] = provider_state(run)
                task["can_continue"] = can_continue(run) if task.get("summary") else False
            state = dict(self.last)
            state.pop("home_plan", None)
            now = time.monotonic()
            ages = [
                now - a["sampled_monotonic_s"] for a in state.get("arms", {}).values() if "sampled_monotonic_s" in a
            ]
            state["feedback_age_ms"] = max(ages) * 1000 if ages else None
            if state["feedback_age_ms"] is not None and state["feedback_age_ms"] > 250:
                state["feedback_stale"] = True
            return dict(
                station="i2rt",
                observed_monotonic_s=now,
                demo=self.demo,
                hardware=state,
                task=task,
                owner=hashlib.sha256(self.owner.encode()).hexdigest()[:12] if self.owner else None,
                media=self.media.status() if self.media else dict(online=False),
                errors=self.errors[-5:],
                capabilities=dict(hardware_control=not self.demo, home=not self.demo, recover=False),
                station_session=self.output.name,
                default_task=self.default_task,
                models=public_profiles(self.config.get("model_preflight")),
                agent_backend=self.agent_backend(),
            )

    def submit(self, operation, body, owner):
        command_id = body.get("command_id")
        if not isinstance(command_id, str) or not 1 <= len(command_id) <= 100:
            raise ValueError("command_id required")
        if operation != "stop":
            self.require_owner(owner)
        if self.demo and operation not in ("disconnect",):
            raise ValueError("DEMO: hardware operations disabled")
        fingerprint = json.dumps(dict(operation=operation, body=body), sort_keys=True)
        with self.operations_lock:
            previous = self.operations.get(command_id)
            if previous:
                if previous["fingerprint"] != fingerprint:
                    raise ValueError("command_id already used with different payload")
                return {k: v for k, v in previous.items() if k != "fingerprint"}
            if len(self.operations) >= 2000:
                raise ValueError("Operation journal full; restart station after disabling")
            record = dict(id=command_id, operation=operation, status="queued", fingerprint=fingerprint)
            self.operations[command_id] = record

        def work():
            try:
                record["status"] = "running"
                value = self._operation(operation, body)
                record.update(status="completed", result=value)
            except Exception as exc:
                record.update(status="failed", error=str(exc))
            self.events.emit("operation", **{k: v for k, v in record.items() if k != "fingerprint"})

        threading.Thread(target=work, daemon=True).start()
        return {k: v for k, v in record.items() if k != "fingerprint"}

    def stop(self, reason):
        with self.lock:
            task = self.task
            if task and task["status"] in ("starting", "running", "pausing", "paused", "resuming"):
                task["reason"] = reason
                task["cancel"].set()
                task["status"] = "pausing" if reason == "pause" else "finishing"
        result = self.call("stop") if not self.demo else {"stopped": True}
        self.events.emit("stop_acknowledged", reason=reason, result=result)
        return result

    def _operation(self, operation, body):
        if operation == "retry-provider":
            return self.retry_provider(body)
        if operation == "continue-task":
            return self.continue_task(body.get("run_id"))
        if operation in ("pause", "resume"):
            return self.pause_task(operation == "pause", body.get("instruction"))
        if operation in ("stop", "finish", "disconnect"):
            result = self.stop(operation)
            if operation == "disconnect":
                with self.lock:
                    self.owner = None
            return result
        if operation == "cameras":
            self.media.start()
            return self.media.status()
        if operation == "cameras-disconnect":
            with self.lock:
                active = self.task and self.task["status"] in (
                    "starting",
                    "running",
                    "pausing",
                    "paused",
                    "resuming",
                    "finishing",
                )
                if active or self.manual_recording or self.camera_disconnecting:
                    raise ValueError("Finish task and recording before disconnecting cameras")
                self.camera_disconnecting = True
            try:
                return self.media.disconnect()
            finally:
                with self.lock:
                    self.camera_disconnecting = False
        if operation == "record-start":
            with self.lock:
                if self.camera_disconnecting:
                    raise ValueError("Camera disconnect in progress")
                if (
                    self.media.recorder
                    or self.manual_recording
                    or (
                        self.task
                        and self.task["status"] in ("starting", "running", "pausing", "paused", "resuming", "finishing")
                    )
                ):
                    raise ValueError("Recording already active")
                run = Path(self.config.get("debug_runs", str(Path(self.config["runs"]).parent / "debug"))) / (
                    time.strftime("%Y%m%d-%H%M%S") + "-camera-" + uuid.uuid4().hex[:6]
                )
                run.mkdir(parents=True)
                self.manual_recording = run
            try:
                self.media.record(run)
            except Exception:
                with self.lock:
                    self.manual_recording = None
                raise
            return dict(run_id=run.name, camera_only=True)
        if operation == "record-stop":
            with self.lock:
                if not self.manual_recording:
                    raise ValueError("No camera-only recording; use task finish for a running task")
                run = self.manual_recording
            result = self.media.finish()
            (run / "summary.json").write_text(json.dumps(dict(camera_only=True, task_success=None, recording=result)))
            with self.lock:
                self.manual_recording = None
            return dict(run_id=run.name, recording=result)
        if operation == "start":
            return self.start_task(
                body.get("task", ""), body.get("episode_name", "egg-to-bowl"), body.get("model_profile", "deepseek")
            )
        if operation in ("enable", "disable", "reset-stop", "home-preview", "home-confirm", "home-cancel"):
            with self.lock:
                if self.task and self.task["status"] in (
                    "starting",
                    "running",
                    "pausing",
                    "paused",
                    "resuming",
                    "finishing",
                ):
                    raise ValueError("Task still active; stop and wait for finalization")
            return self.call(operation, **{k: v for k, v in body.items() if k != "command_id"})
        raise ValueError("Unknown operation")

    def agent_backend(self):
        path = Path(self.config["source"]) / "configs/protocols/i2rt_manipulation.yaml"
        return yaml.safe_load(path.read_text())["agent"]["backend"] if path.exists() else "codex"

    def pause_task(self, pause, instruction=None):
        with self.lock:
            task = self.task
            if not task or task["status"] != ("running" if pause else "paused"):
                raise ValueError("Task is not " + ("running" if pause else "paused"))
            run = Path(self.config["runs"]) / task["id"]
            if pause and task.get("rollout_started_monotonic_s") is None:
                raise ValueError("Wait for model rollout startup before pausing")
            if not pause:
                gate = json.loads((run / "panel-gate.json").read_text())
                if (
                    gate["epoch"] != task.get("gate_epoch")
                    or gate["status"] != "paused"
                    or time.monotonic() - gate["observed_monotonic_s"] > 2
                ):
                    raise ValueError("Pause gate acknowledgement is stale; cannot resume")
                state = self.state()["hardware"]
                if (
                    state.get("status") != "READY"
                    or state.get("stopped")
                    or state.get("feedback_stale")
                    or state.get("active_run_id") != task["id"]
                ):
                    raise ValueError("Resume requires fresh READY feedback and unchanged run ownership")
                if not self.media.status().get("online"):
                    raise ValueError("Resume requires online cameras")
                if instruction is not None and (not isinstance(instruction, str) or len(instruction) > 50000):
                    raise ValueError("Invalid revised task")
            if not pause and instruction:
                task["metadata"] = annotate(run, task["metadata"]["name"], instruction)
            task["gate_epoch"] = task.get("gate_epoch", 0) + 1
            command = dict(epoch=task["gate_epoch"], pause=pause, instruction=instruction)
            atomic_json(run / "panel-command.json", command)
            task["status"] = "pausing" if pause else "resuming"
            task["pause_at"] = time.time() if pause else task.get("pause_at")
            with (run / "operator.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(**command, time=time.time(), monotonic_s=time.monotonic())) + "\n")
            self.events.emit("pause_requested" if pause else "resume_requested", run_id=task["id"])
            return dict(run_id=task["id"], status=task["status"])

    def retry_provider(self, body):
        with self.lock:
            task = self.task
            if not task or task["status"] != "running":
                raise ValueError("Resume a paused task first; retry requires a running episode")
            run = Path(self.config["runs"]) / task["id"]
            status = provider_state(run)
            if not status or status["status"] != "waiting_retry" or status["age_s"] > 3:
                raise ValueError("No live provider request waiting for retry")
            if body.get("request_id") != status["request_id"] or body.get("attempt") != status["attempt"]:
                raise ValueError("Retry request is stale; refresh the panel")
            state = self.state()["hardware"]
            if (
                state.get("status") != "READY"
                or state.get("stopped")
                or state.get("feedback_stale")
                or state.get("active_run_id") != task["id"]
            ):
                raise ValueError("Retry requires fresh READY feedback and unchanged episode ownership")
            if not self.media.status().get("online"):
                raise ValueError("Retry requires online cameras")
            action = dict(action="retry", request_id=status["request_id"], attempt=status["attempt"], time=time.time())
            atomic_json(run / "provider-command.json", action)
            with (run / "operator.jsonl").open("a") as stream:
                stream.write(json.dumps(action) + "\n")
            self.events.emit("provider_retry_requested", run_id=task["id"], attempt=status["attempt"])
            return action

    def continue_task(self, run_id):
        root = Path(self.config["runs"]).resolve()
        if not isinstance(run_id, str) or (root / run_id).resolve().parent != root:
            raise ValueError("Invalid evaluation ID")
        run = root / run_id
        data = checkpoint(run)
        meta = read_metadata(run)
        with self.lock:
            state = self.state()["hardware"]
            if state.get("status") != "READY" or state.get("stopped") or state.get("feedback_stale"):
                raise ValueError(
                    "Continue requires READY feedback; inspect the scene and reset the stop latch explicitly"
                )
            if not self.media.status().get("online"):
                raise ValueError("Connect cameras before continuing")
            # Do not branch two continuations from the same attempt.
            if any(json.loads(p.read_text()).get("parent_run_id") == run_id for p in root.glob("*/episode.json")):
                raise ValueError("This attempt already has a continuation; select the latest linked attempt")
            return self.start_task(meta["task"], meta["name"], meta["model_profile"], continuation=data, parent=meta)

    def start_task(
        self, task_text, episode_name="egg-to-bowl", model_profile="deepseek", *, continuation=None, parent=None
    ):

        if not isinstance(task_text, str) or not task_text.strip() or len(task_text) > 50000:
            raise ValueError("Provide bounded nonempty task")
        selected_model = profile(model_profile, require_key=True)
        with self.lock:
            if self.camera_disconnecting:
                raise ValueError("Camera disconnect in progress")
            if self.manual_recording or self.media.recorder:
                raise ValueError("Finish existing recording before starting a task")
            if self.task and self.task["status"] in (
                "starting",
                "running",
                "pausing",
                "paused",
                "resuming",
                "finishing",
            ):
                raise ValueError("Task already running")
            run_id = time.strftime("%Y%m%d-%H%M%S") + "-panel-" + uuid.uuid4().hex[:6]
            run = Path(self.config["runs"]) / run_id
            run.mkdir(parents=True)
            parent_run = parent["id"] if parent else None
            metadata = create_metadata(run, episode_name, task_text, selected_model, self.agent_backend())
            metadata.update(
                category="evaluation",
                root_episode_id=(parent.get("root_episode_id", parent["id"]) if parent else run_id),
                parent_run_id=parent_run,
                attempt=(parent.get("attempt", 1) + 1 if parent else 1),
            )
            atomic_json(run / "episode.json", metadata)
            if continuation:
                atomic_json(run / "continuation.json", continuation)
            task = dict(
                id=run_id,
                status="starting",
                cancel=threading.Event(),
                reason=None,
                parent_run_id=parent_run,
                metadata=metadata,
                model_profile=model_profile,
            )
            self.task = task
        (run / "task.txt").write_text(continuation_instruction(task_text, continuation) if continuation else task_text)
        threading.Thread(target=self._task, args=(task, run, task_text), daemon=True).start()
        return dict(run_id=run_id)

    def _task(self, task, run, text):
        processes = []
        scoped = False
        began = time.monotonic()
        try:
            self.media.start()
            if task["cancel"].is_set():
                raise RuntimeError("Cancelled before task ownership")
            scope = self.call("begin-run", run_id=task["id"])
            scoped = True
            env = dict(
                self.env,
                I2RT_RUN_SCOPE=json.dumps(scope),
                I2RT_CAMERA_URL=self.config["origin"],
                I2RT_CAMERA_TOKEN=self.camera_token,
            )
            source = Path(self.config["source"])
            runtime = Path(self.config["runtime"])
            port = int(self.config.get("environment_port", 18762))
            service = self.launch(
                [
                    str(runtime / ".venv/bin/python"),
                    "-m",
                    "pi_rua.envs.adapters.i2rt.live_server",
                    "--station-config",
                    self.config["station_config"],
                    "--controller-socket",
                    str(self.socket),
                    "--output",
                    str(run / "service"),
                    "--task",
                    text,
                    "--mode",
                    "manipulation",
                    "--port",
                    str(port),
                ],
                run / "service.log",
                env,
            )
            processes.append(service)
            deadline = time.monotonic() + 120
            url = f"http://127.0.0.1:{port}"
            while time.monotonic() < deadline:
                if task["cancel"].is_set() or service.poll() is not None:
                    raise RuntimeError("Task startup cancelled or service exited")
                try:
                    with httpx.Client(timeout=1, trust_env=False) as client:
                        response = client.get(url + "/info")
                        if response.is_success and response.json().get("episode_id") == task["id"] + "-service":
                            break
                except httpx.HTTPError:
                    pass
                time.sleep(0.2)
            else:
                raise TimeoutError("Environment startup timeout")
            agent = self.launch(
                [
                    str(runtime / ".venv/bin/python"),
                    str(source / "scripts/deployment/i2rt_agent_sandbox.py"),
                    "--release",
                    str(source),
                    "--runtime",
                    str(runtime),
                    "--env-url",
                    url,
                    "--controller-socket",
                    str(self.socket),
                    "--task-file",
                    str(run / "task.txt"),
                    "--output",
                    str(run / "agent"),
                    "--model-profile",
                    task.get("model_profile", "deepseek"),
                    "--mode",
                    "manipulation",
                ],
                run / "agent-host.log",
            )
            processes.append(agent)
            task["status"] = "running"
            self.events.emit("agent_launched", run_id=task["id"])
            while agent.poll() is None:
                gate_file = run / "panel-gate.json"
                if gate_file.exists():
                    gate_state = json.loads(gate_file.read_text())
                    with self.lock:
                        if (
                            gate_state["epoch"] == task.get("gate_epoch", 0)
                            and time.monotonic() - gate_state["observed_monotonic_s"] < 2
                        ):
                            if task["status"] == "pausing" and gate_state["status"] == "paused":
                                task["status"] = "paused"
                                self.events.emit("task_paused", run_id=task["id"])
                            elif task["status"] == "resuming" and gate_state["status"] == "running":
                                task["status"] = "running"
                                self.events.emit("task_resumed", run_id=task["id"])
                if task["cancel"].wait(0.2):
                    break
                if service.poll() is not None:
                    raise RuntimeError("Environment exited during task")
                if self.media.status().get("recording_error") or self.media.error:
                    raise RuntimeError("Recording/camera failed")
            task["exit_code"] = agent.poll()
        except Exception as exc:
            task["error"] = str(exc)
            task["reason"] = task.get("reason") or "failure"
        finally:
            try:
                self._tail_control()
            except Exception as exc:
                task["error"] = str(exc)
            try:
                self.call("stop")
            except Exception as exc:
                task["error"] = str(exc)
            for process in reversed(processes):
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(5)
            if scoped:
                try:
                    self.call("end-run", run_id=task["id"])
                except Exception as exc:
                    task["error"] = str(exc)
            ended = time.monotonic()
            # Each task receives only its own control records, never lifetime station counts.
            (run / "controller").mkdir(exist_ok=True)
            rows = self.episode_control_rows(task)
            (run / "controller/control.jsonl").write_text("\n".join(rows) + "\n")
            summary = run_summary(
                run, agent_exit_code=task.get("exit_code") if task.get("exit_code") is not None else -1
            )
            summary.update(
                termination_reason=task.get("reason"),
                supervisor_error=task.get("error"),
                operator_verdict=None,
                attempt_started_monotonic_s=began,
                started_monotonic_s=task.get("rollout_started_monotonic_s"),
                episode_started=task.get("rollout_started_monotonic_s") is not None,
                ended_monotonic_s=ended,
            )
            try:
                summary["recording"] = self.media.finish()
            except Exception as exc:
                summary["recording"] = {"error": str(exc)}
            (run / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
            hashes = {
                k: hashlib.sha256(Path(self.config[k]).read_bytes()).hexdigest()
                for k in ("station_config", "controller_config")
            }
            (run / "panel-manifest.json").write_text(
                json.dumps(
                    dict(
                        schema_version=1,
                        station_session=self.output.name,
                        run_id=task["id"],
                        parent_run_id=task.get("parent_run_id"),
                        config_sha256=hashes,
                        source=self.config["source"],
                        time_basis="host receipt monotonic",
                    ),
                    indent=2,
                )
            )
            with self.lock:
                task["summary"] = summary
                task["status"] = (
                    "failed"
                    if task.get("error")
                    else "paused"
                    if task.get("reason") == "pause"
                    else "aborted"
                    if task.get("reason")
                    else "failed"
                    if task.get("error") or not summary["session_completed"] or summary["execution_blocked"]
                    else "finished"
                )
            self.events.emit("run_finished", run_id=task["id"], summary=summary, status=task["status"])

    def episode_control_rows(self, task):
        start = task.get("rollout_started_monotonic_s")
        if start is None or not self.control_file.exists():
            return []
        result = []
        for line in self.control_file.read_text().splitlines():
            try:
                row = json.loads(line)
                if row.get("run_id") == task["id"] and row.get("monotonic_s", 0) >= start:
                    result.append(line)
            except json.JSONDecodeError:
                continue
        return result

    def _observe_model_row(self, task, row):
        if row.get("type") in ("ToolCall", "ToolResult", "AgentActivity"):
            with self.lock:
                if task is self.task:
                    kind = row.get("kind")
                    if row.get("type") == "ToolCall" or kind == "tool_started":
                        task["activity"] = dict(
                            status="tool_running",
                            name=row.get("tool_name") or row.get("tool_names"),
                            started_at=row.get("timestamp", time.time()),
                        )
                    elif row.get("type") == "ToolResult" or kind in ("tool_completed", "tool_failed"):
                        task["activity"] = dict(
                            status="tool_finished", name=row.get("tool_name"), success=row.get("success")
                        )
        # SessionStart is AgentRunStarted from the shared recorder, not the operator's Start click.
        if row.get("type") not in ("SessionStart", "AgentRunStarted", "ModelRequest"):
            return
        if row.get("type") == "ModelRequest" and row.get("phase") != "started":
            return
        with self.lock:
            if task is not self.task or task.get("rollout_started_monotonic_s") is not None:
                return
            if task["cancel"].is_set() or task["status"] not in ("starting", "running"):
                return
            wall, mono = time.time(), time.monotonic()
            timestamp = float(row.get("timestamp", wall))
            self.media.record(Path(self.config["runs"]) / task["id"], not_before=mono - (wall - timestamp))
            task["rollout_started_unix_s"] = timestamp
            task["rollout_started_monotonic_s"] = mono - (wall - timestamp)
            self.events.emit(
                "rollout_started",
                run_id=task["id"],
                started_monotonic_s=task["rollout_started_monotonic_s"],
                started_unix_s=timestamp,
                recording_started_monotonic_s=mono,
                boundary_event=row["type"],
            )

    def _watch(self):
        ticks = 0
        while not self.closed.wait(0.1):
            ticks += 1
            try:
                if not self.demo:
                    state = self.call("state")
                    if self.geometry and state.get("arms"):
                        state["tcp"] = {
                            n: self.geometry.kinematics.fk(n, a["position"][:6], measured=True).model_dump(mode="json")
                            for n, a in state["arms"].items()
                        }
                    with self.lock:
                        self.last = state
                    if (
                        self.task
                        and self.task.get("rollout_started_monotonic_s") is not None
                        and self.task["status"] in ("running", "pausing", "paused", "resuming", "finishing")
                    ):
                        path = Path(self.config["runs"]) / self.task["id"] / "telemetry.jsonl"
                        with path.open("a") as stream:
                            stream.write(json.dumps(dict(monotonic_s=time.monotonic(), state=state)) + "\n")
                    self._tail_control()
                if ticks % 2 == 0:
                    self.events.emit("state", state=self.state())
            except Exception as exc:
                with self.lock:
                    self.last = dict(status="UNKNOWN", arms={})
                    self.errors = [str(exc)]
                if self.task and self.task["status"] in ("starting", "running", "pausing", "paused", "resuming"):
                    self.task["cancel"].set()

    def _tail_control(self):
        with self.tail_lock:
            self._tail_control_locked()

    def _tail_control_locked(self):
        if not self.control_file.exists():
            return
        with self.control_file.open() as stream:
            stream.seek(self.log_offset)
            while True:
                start = stream.tell()
                line = stream.readline()
                if not line or not line.endswith("\n"):
                    self.log_offset = start
                    break
                self.log_offset = stream.tell()
                row = json.loads(line)
                if row.get("event") != "feedback":
                    if row.get("event") == "trajectory" and self.geometry:
                        rows = [q for segment in row["segments"] for q in segment["positions"]]
                        shown = rows[:: max(1, len(rows) // 100)]
                        row["planned_tcp"] = {
                            n: [
                                self.geometry.kinematics.fk(n, q[offset : offset + 6], measured=True).model_dump(
                                    mode="json"
                                )["position"]
                                for q in shown
                            ]
                            for n, offset in (("left", 0), ("right", 7))
                        }
                    self.events.emit("control", record=row)
        # UI reads existing persisted RUA evidence without modifying the core recorder.
        if self.task:
            root = Path(self.config["runs"]) / self.task["id"]
            for file in (root / "agent/result").glob("sessions/*/trajectory.jsonl"):
                with file.open() as stream:
                    stream.seek(self.trace_offsets.get(str(file), 0))
                    for _ in range(100):
                        start = stream.tell()
                        line = stream.readline()
                        if not line or not line.endswith("\n"):
                            self.trace_offsets[str(file)] = start
                            break
                        self.trace_offsets[str(file)] = stream.tell()
                        row = json.loads(line)
                        self._observe_model_row(self.task, row)
                        self.events.emit("model", run_id=self.task["id"], record=row)

    def close(self):
        if not self.demo:
            try:
                self.stop("station_shutdown")
            except Exception as exc:
                self.events.emit("shutdown_stop_failed", error=str(exc))
        deadline = time.monotonic() + 35
        while (
            self.task
            and self.task["status"] in ("starting", "running", "pausing", "paused", "resuming", "finishing")
            and time.monotonic() < deadline
        ):
            time.sleep(0.1)
        self.closed.set()
        if self.worker:
            self.worker.join(5)
        try:
            if self.media:
                if self.manual_recording:
                    self._operation("record-stop", {})
                self.media.close()
        finally:
            if self.controller and self.controller.poll() is None:
                self.controller.terminate()
                try:
                    self.controller.wait(20)
                except subprocess.TimeoutExpired:
                    self.controller.kill()
                    self.controller.wait(5)
            for stream in self.streams:
                stream.close()
