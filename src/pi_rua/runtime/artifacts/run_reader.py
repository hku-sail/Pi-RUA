"""Pure append-only run readers, snapshot archive resolution, and state projection.

Zero HTTP / FastAPI dependencies; consumed by ``exp_runner.batch`` and
``tools/viewer/viewer/media.py``.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

from pi_rua.runtime.artifacts.contracts import (
    MONITOR_FRAMES_JSONL,
    RUN_METADATA_FILENAMES,
    TRAJECTORY_JSONL,
    TelemetryExtractor,
    get_default_telemetry_extractor,
)


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


class JsonLines:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.offset = 0
        self.inode = None
        self.records: list[dict] = []
        self.errors = 0

    def refresh(self) -> bool:
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            return False
        if stat.st_ino != self.inode or stat.st_size < self.offset:
            self.offset = 0
            self.records = []
            self.errors = 0
            self.inode = stat.st_ino
        changed = False
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            while line := stream.readline():
                # The writer may still be appending the last JSON record.
                if not line.endswith(b"\n"):
                    break
                self.offset = stream.tell()
                changed = True
                try:
                    value = json.loads(line)
                    if isinstance(value, dict):
                        self.records.append(value)
                    else:
                        self.errors += 1
                except (ValueError, UnicodeError):
                    self.errors += 1
        return changed


class ArchivedSnapshots:
    """Read existing environment snapshot archives inside explicitly selected directories."""

    def __init__(self, root: Path, scopes=()) -> None:
        self.root = Path(root).resolve()
        self.scopes = tuple(Path(p).resolve() for p in scopes) or (self.root,)
        self.records: list[dict] = []
        self.media: dict[str, tuple[Path, Path]] = {}
        self.loaded = False

    def load(self, events: list[dict]) -> None:
        if self.loaded:
            return
        # A shared snapshot identity establishes ownership; directory proximity does not.
        linked = {
            e["output"]["snapshot_id"]
            for e in events
            if isinstance(e.get("output"), dict) and e["output"].get("snapshot_id")
        }
        if not linked:
            return
        self.loaded = True
        candidates = set()
        for parent in (self.root, *self.root.parents):
            if not any(parent.is_relative_to(scope) for scope in self.scopes):
                continue
            for name in ("environment", "env"):
                directory = (parent / name).resolve()
                if directory.is_relative_to(parent) and (directory / "artifacts").is_dir():
                    candidates.add(directory)
        for directory in sorted(candidates):
            snapshots = []
            for meta in (directory / "artifacts").glob("*.json"):
                if not meta.resolve().is_relative_to(directory):
                    continue
                try:
                    ref = json.loads(meta.read_text())
                    if not isinstance(ref, dict) or ref.get("media_type") != "application/json":
                        continue
                    payload = meta.with_suffix("")
                    if not payload.resolve().is_relative_to(directory):
                        continue
                    item = json.loads(payload.read_text())
                    if (
                        isinstance(item, dict)
                        and item.get("artifact_type") == "environment_snapshot"
                        and item.get("schema_version") == 2
                    ):
                        snapshots.append(dict(item, snapshot_id=payload.name))
                except (OSError, ValueError, AttributeError):
                    continue
            episodes = {
                s.get("episode_id")
                for s in snapshots
                if s.get("snapshot_id") in linked and s.get("episode_id") is not None
            }
            prefix = "archived/" + hashlib.sha256(str(directory).encode()).hexdigest()[:16]
            for snapshot in snapshots:
                if snapshot.get("episode_id") not in episodes:
                    continue
                cameras = {}
                raw_cameras = snapshot.get("cameras")
                if not isinstance(raw_cameras, dict):
                    raw_cameras = {}
                for name, frame in raw_cameras.items():
                    if not isinstance(frame, dict):
                        continue
                    ref = frame.get("rgb")
                    if not isinstance(ref, dict):
                        continue
                    media_type = ref.get("media_type")
                    suffix = (
                        {
                            "image/png": ".png",
                            "image/jpeg": ".jpg",
                            "image/webp": ".webp",
                        }.get(media_type)
                        if isinstance(media_type, str)
                        else None
                    )
                    digest = ref.get("sha256") or ""
                    if not isinstance(digest, str) or not suffix or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                        continue
                    path = (directory / "images" / (digest + suffix)).resolve()
                    if not path.is_relative_to(directory) or not path.is_file():
                        continue
                    key = prefix + "/images/" + path.name
                    self.media[key] = (path, directory)
                    cameras[name] = {"path": key}
                if cameras:
                    self.records.append({**snapshot, "cameras": cameras})
        self.records.sort(key=lambda s: s.get("captured_at") or 0)

    def path(self, key: str) -> Path | None:
        entry = self.media.get(key)
        if entry is None:
            return None
        path, directory = entry
        resolved = path.resolve()
        return resolved if resolved.is_relative_to(directory) and resolved.is_file() else None


def compact(value, limit: int = 16000) -> str:
    text = json.dumps(value, ensure_ascii=False, indent=2) if not isinstance(value, str) else value
    return text if len(text) <= limit else text[:limit] + "\n… output truncated in monitor; full output remains in trajectory.jsonl"


class _RunProjection:
    """Mutable accumulator for projecting append-only trajectory events into UI state."""

    def __init__(self, meta: dict, name: str, extractor: TelemetryExtractor) -> None:
        self.extractor = extractor
        self.calls: dict[str, dict] = {}
        self.batches: dict[str, dict] = {}
        self.models: dict[str, dict] = {}
        self.frames: list[dict] = []
        self.messages: list[dict] = []
        self.telemetry: list[dict] = []
        self.queue: dict = {}
        self.started = meta.get("started_at")
        self.ended = meta.get("finished_at")
        self.task = meta.get("task") or name
        self.integration = meta.get("integration", "")
        self.model = meta.get("model", "")
        self.instruction = meta.get("instruction", "")
        self.measured_steps = None
        self.canonical = None

    def batch(self, key: str, timestamp) -> dict:
        return self.batches.setdefault(key, dict(id=key, timestamp=timestamp, call_ids=[]))

    def call(self, key: str, label: str = "", timestamp=None) -> dict:
        value = self.calls.setdefault(
            key,
            dict(id=key, name=label, status="submitted", timestamp=timestamp, batch_id="", source="agent"),
        )
        if label:
            value["name"] = label
        return value

    def apply_event(self, index: int, e: dict) -> None:
        kind, t = e.get("type"), e.get("timestamp", e.get("timestamp_unix_s"))
        if t is not None:
            self.started = min(self.started, t) if self.started is not None else t
        if kind in ("SessionStart", "AgentRunStarted", "SessionOpened"):
            self.instruction = e.get("task", e.get("instruction", self.instruction))
            self.integration = e.get("integration", self.integration)
            self.model = e.get("model", self.model)
            self.canonical = e.get("tool_event_source", self.canonical)
        if kind == "ToolCallBatch" or (kind == "AgentActivity" and e.get("kind") == "tool_batch"):
            self._apply_tool_batch(index, e, t)
        elif kind == "AgentActivity" and e.get("kind") in ("tool_started", "tool_completed", "tool_failed"):
            self._apply_agent_tool_activity(e, t)
        elif kind == "ToolExecution":
            self._apply_tool_execution(index, e, t)
        elif kind == "ToolResult":
            self._apply_tool_result(index, e, t)
        elif kind == "ToolQueueSnapshot":
            raw_queue = e.get("resources")
            self.queue = raw_queue if isinstance(raw_queue, dict) else {}
        elif kind == "ModelRequest":
            self._apply_model_request(e, t)
        elif kind in ("AssistantText", "ReasoningSummary", "ErrorEvent"):
            self.messages.append(
                dict(type=kind, timestamp=t, text=compact(e.get("text", e.get("message", "")), 6000))
            )
        elif kind == "SessionClosed":
            self.ended = t

    def _apply_tool_batch(self, index: int, e: dict, t) -> None:
        bid = e.get("batch_id") or e.get("exchange_id") or f"batch_{index}"
        b = self.batch(bid, t)
        specs = e.get("tool_calls") or []
        if isinstance(specs, list):
            for spec in specs:
                if not isinstance(spec, dict):
                    continue
                cid = spec.get("call_id")
                if not cid:
                    continue
                c = self.call(cid, spec.get("name", ""), t)
                c.update(batch_id=bid, arguments=compact(spec.get("arguments", {})))
                if cid not in b["call_ids"]:
                    b["call_ids"].append(cid)
        b["names"] = e.get("tool_names", b.get("names", []))

    def _apply_agent_tool_activity(self, e: dict, t) -> None:
        cid = e.get("item_id")
        ev_kind = e.get("kind")
        if not cid or not isinstance(ev_kind, str):
            return
        tool_names = e.get("tool_names")
        label = tool_names[0] if isinstance(tool_names, list) and tool_names else "tool"
        c = self.call(cid, label, t)
        if e.get("transport_call_id"):
            c["transport_call_id"] = e.get("transport_call_id")
        c["sdk_status"] = ev_kind.removeprefix("tool_")
        # SDK completion can merely acknowledge a queued background action.
        c["status"] = {
            "tool_started": "dispatching",
            "tool_completed": "acknowledged",
            "tool_failed": "failed",
        }.get(ev_kind, "submitted")
        ex_id = e.get("exchange_id")
        if ex_id:
            c["batch_id"] = ex_id
            b = self.batch(ex_id, t)
            if cid not in b["call_ids"]:
                b["call_ids"].append(cid)

    def _apply_tool_execution(self, index: int, e: dict, t) -> None:
        exec_id = e.get("execution_id") or f"exec_{index}"
        cid = e.get("call_id") or exec_id
        c = self.call(cid, e.get("tool_name", ""), t)
        c.update(
            source="execution",
            execution_id=exec_id,
            resource=e.get("resource", ""),
            job_id=e.get("job_id", ""),
            arguments=compact(e.get("arguments", {})),
        )
        batch_id = e.get("batch_id")
        if batch_id:
            c["batch_id"] = batch_id
            b = self.batch(batch_id, t)
            if cid not in b["call_ids"]:
                b["call_ids"].append(cid)
        phase = e.get("phase")
        status_map = {
            "queued": "queued",
            "started": "running",
            "finished": "completed" if e.get("success") else "failed",
            "cancelled": "cancelled",
        }
        if phase in status_map:
            c["execution_status"] = status_map[phase]
            c["status"] = c["execution_status"]
            ts_key = {
                "queued": "queued_at",
                "started": "started_at",
                "finished": "finished_at",
                "cancelled": "finished_at",
            }[phase]
            c[ts_key] = t
        if e.get("error"):
            c["error"] = e.get("error")

    def _apply_tool_result(self, index: int, e: dict, t) -> None:
        cid = e.get("call_id") or e.get("execution_id")
        if cid:
            c = self.call(cid, e.get("tool_name", ""), t)
        else:
            # Legacy records cannot establish identity across concurrent invocations.
            c = self.call(f"result_{index}", e.get("tool_name", ""), t)
            c["source"] = "legacy"
        output = e.get("output", {})
        c.update(output=compact(output), success=e.get("success"))
        if isinstance(output, dict):
            extracted_steps = self.extractor.extract_steps(output)
            if extracted_steps is not None:
                self.measured_steps = extracted_steps
            tool_label = e.get("tool_name", c.get("name", ""))
            telem = self.extractor.extract_point(tool_label, output)
            if isinstance(telem, dict):
                telem = dict(telem)
                telem.update(
                    timestamp=output.get("captured_at", t),
                    call_id=cid or "",
                    batch_id=c.get("batch_id", ""),
                    tool_name=tool_label,
                )
                self.telemetry.append(telem)

        if not c.get("execution_status"):
            c["status"] = "completed" if e.get("success", True) else "failed"
        if e.get("batch_id"):
            c["batch_id"] = e.get("batch_id")
        raw_images = e.get("images")
        if isinstance(raw_images, list):
            for image in raw_images:
                if isinstance(image, dict) and image.get("path"):
                    self.frames.append(
                        dict(
                            id=f"event_{index}_{len(self.frames)}",
                            timestamp=output.get("captured_at", t) if isinstance(output, dict) else t,
                            camera=image.get("name", "observation"),
                            snapshot_id=output.get("snapshot_id") if isinstance(output, dict) else None,
                            state_version=output.get("image_state_version") if isinstance(output, dict) else None,
                            path=image.get("path"),
                            batch_id=c.get("batch_id", ""),
                            call_id=cid or "",
                            association="tool output",
                        )
                    )

    def _apply_model_request(self, e: dict, t) -> None:
        ex_id = e.get("exchange_id")
        if not ex_id:
            return
        m = self.models.setdefault(ex_id, dict(id=ex_id, agent_id=e.get("agent_id", "")))
        phase = e.get("phase")
        if phase == "started":
            m["started_at"] = t
        elif phase == "finished":
            m["finished_at"] = t
            m["success"] = e.get("success")

    def merge_aliases_and_snapshots(self, snapshots) -> None:
        # A transport receipt can arrive after the background job has already completed.
        # Merge by the exact returned identity, never by names, arguments or timestamps.
        aliases = {}
        for cid, c in list(self.calls.items()):
            transport = c.get("transport_call_id")
            if transport and transport != cid and transport in self.calls:
                runtime = self.calls.pop(transport)
                c.update({k: v for k, v in runtime.items() if k not in {"id", "batch_id", "name"}})
                aliases[transport] = cid
        for item in (*self.frames, *self.telemetry):
            cid = aliases.get(item.get("call_id"), item.get("call_id"))
            if cid in self.calls:
                item["call_id"] = cid
                item["batch_id"] = self.calls[cid].get("batch_id", "")
        for c in self.calls.values():
            if c.get("execution_status"):
                c["status"] = c["execution_status"]
        for snapshot in snapshots:
            if not isinstance(snapshot, dict):
                continue
            snap_id = str(snapshot.get("snapshot_id") or "")
            raw_cams = snapshot.get("cameras")
            if not isinstance(raw_cams, dict):
                continue
            for camera, image in raw_cams.items():
                if isinstance(image, dict) and image.get("path"):
                    self.frames.append(
                        dict(
                            id=snap_id + ":" + str(camera),
                            timestamp=snapshot.get("captured_at"),
                            camera=camera,
                            path=image.get("path"),
                            snapshot_id=snapshot.get("snapshot_id"),
                            state_version=snapshot.get("state_version"),
                            association="published observation",
                            batch_id="",
                        )
                    )
        self.frames.sort(key=lambda f: f.get("timestamp") or 0)


def _resolve_status_and_timing(
    meta: dict,
    result: dict,
    native: dict,
    supervisor: dict,
    events,
    *,
    started,
    ended,
    steps,
):
    outcome = result.get("task_success")
    status = meta.get("state", "unknown")
    if result:
        status = "success" if outcome is True else "failed" if outcome is False else "finished"
        if result.get("accepted") is False or (outcome is None and result.get("error")):
            status = "error"
        if result.get("steps", native.get("steps")) is not None:
            steps = result.get("steps", native.get("steps"))
        if ended is None and started is not None and result.get("elapsed_s") is not None:
            ended = started + result["elapsed_s"]
    elif supervisor.get("state") in (
        "deployment_failed",
        "environment_failed",
        "episode_timeout",
        "cancelled",
    ):
        status = supervisor.get("state")
    elif meta.get("state") in ("starting", "deploying", "running", "finishing"):
        status = meta.get("state")
    elif not meta and events:
        status = "unknown"
    return status, outcome, ended, steps


def project(events, snapshots, records, name, *, telemetry_extractor: TelemetryExtractor | None = None):
    """Project recorded facts into UI state without guessing call or frame identity."""
    extractor = (
        telemetry_extractor
        if telemetry_extractor is not None
        else get_default_telemetry_extractor()
    )
    meta = records.get("monitor") if isinstance(records.get("monitor"), dict) else {}
    result = records.get("result") if isinstance(records.get("result"), dict) else {}
    native = records.get("native_outcome") if isinstance(records.get("native_outcome"), dict) else {}
    supervisor = records.get("supervisor") if isinstance(records.get("supervisor"), dict) else {}
    state = _RunProjection(meta, name, extractor)
    for i, e in enumerate(events):
        if isinstance(e, dict):
            state.apply_event(i, e)
    state.merge_aliases_and_snapshots(snapshots)

    latest = snapshots[-1] if snapshots and isinstance(snapshots[-1], dict) else {}
    latest_steps = extractor.extract_steps(latest) if isinstance(latest, dict) else None
    steps = latest_steps if latest_steps is not None else state.measured_steps
    raw_identity = result.get("episode_identity")
    identity = raw_identity if isinstance(raw_identity, dict) else {}
    raw_env_info = identity.get("environment")
    env_info = raw_env_info if isinstance(raw_env_info, dict) else {}
    budget = meta.get(
        "max_episode_steps",
        env_info.get("max_episode_steps", native.get("step_limit")),
    )
    task = result.get("task") or state.task
    integration = result.get("integration", state.integration)
    model = result.get("model", state.model)
    instruction = result.get("instruction") or state.instruction
    status, outcome, ended, steps = _resolve_status_and_timing(
        meta,
        result,
        native,
        supervisor,
        events,
        started=state.started,
        ended=state.ended,
        steps=steps,
    )
    # An archive with unfinished work must not animate indefinitely as a live run.
    queue = state.queue if status in ("starting", "deploying", "running", "finishing") else {}
    return dict(
        name=name,
        task=task,
        instruction=instruction,
        integration=integration,
        model=model,
        status=status,
        started_at=state.started,
        finished_at=ended,
        task_success=outcome,
        score=result.get("score", native.get("native_score")),
        steps=steps,
        max_steps=budget,
        episode_timeout_s=meta.get("episode_timeout_s", result.get("episode_timeout_s")),
        elapsed_s=result.get("elapsed_s"),
        failure_category=result.get("failure_category"),
        error=result.get("error") or meta.get("error") or supervisor.get("error"),
        canonical_tool_source=state.canonical,
        calls=list(state.calls.values())[-1000:],
        batches=list(state.batches.values())[-500:],
        models=list(state.models.values())[-1000:],
        frames=state.frames if result else state.frames[-2000:],
        telemetry=state.telemetry[-500:],
        queue=queue,
        messages=state.messages[-100:],
        total_calls=len(state.calls),
        total_frames=len(state.frames),
        total_batches=len(state.batches),
        history_limited=(
            len(state.calls) > 1000
            or (not result and len(state.frames) > 2000)
            or len(state.batches) > 500
        ),
    )


def _event_sort_key(pair: tuple[int, dict]) -> tuple[int, int]:
    idx, record = pair
    ev_seq = record.get("event_seq") if isinstance(record, dict) else None
    seq = ev_seq if isinstance(ev_seq, int) and not isinstance(ev_seq, bool) else idx + 1
    return (seq, idx)


class RunReader:
    """Incremental, restartable reader for append-only run artifacts."""

    def __init__(
        self,
        root: Path | str,
        archive_scopes=(),
        *,
        telemetry_extractor: TelemetryExtractor | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.archive = ArchivedSnapshots(self.root, archive_scopes)
        self.events = JsonLines(self.root / TRAJECTORY_JSONL)
        self.frames = JsonLines(self.root / MONITOR_FRAMES_JSONL)
        self._telemetry_extractor = telemetry_extractor
        self.lock = threading.RLock()
        self.version = 0
        self.state = None
        self.metadata = None

    def refresh(self):
        with self.lock:
            changed = self.events.refresh() | self.frames.refresh()
            metadata = {n[:-5]: read_json(self.root / n) for n in RUN_METADATA_FILENAMES}
            monitor = dict(metadata["monitor"])
            heartbeat = monitor.pop("heartbeat_at", None)
            if (
                monitor.get("state") in {"starting", "deploying", "running", "finishing"}
                and heartbeat is not None
                and time.time() - heartbeat > 15
            ):
                monitor.update(state="stale", finished_at=heartbeat)
            metadata["monitor"] = monitor
            # Heartbeats establish liveness, but must not resend megabytes of unchanged history.
            if changed or metadata != self.metadata or self.state is None:
                self.metadata = metadata
                records = self.events.records
                # Subscribers can finish out of order across emitting threads.
                records = sorted(enumerate(records), key=_event_sort_key)
                seen = set()
                ordered = []
                for _, record in records:
                    key = (record.get("session_id", ""), record.get("event_seq"))
                    if key[1] is not None and key[1] != 0 and key in seen:
                        continue
                    seen.add(key)
                    ordered.append(record)
                if metadata["result"]:
                    self.archive.load(ordered)
                snapshots = sorted(
                    self.archive.records + self.frames.records,
                    key=lambda s: s.get("captured_at") or 0,
                )
                self.state = project(
                    ordered,
                    snapshots,
                    metadata,
                    self.root.name,
                    telemetry_extractor=self._telemetry_extractor,
                )
                self.state["read_errors"] = self.events.errors + self.frames.errors
                self.version += 1
                self.state["revision"] = self.version
            return self.state
