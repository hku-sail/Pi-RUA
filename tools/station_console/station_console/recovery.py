"""Operator-visible model health and audited continuation after a terminated process."""

import json
import time
from pathlib import Path

from .episodes import read_metadata
from .exports import rows


def provider_state(run):
    path = Path(run) / "provider-state.json"
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    value["age_s"] = max(0, time.monotonic() - value["observed_monotonic_s"])
    value["elapsed_s"] = max(0, time.time() - value.get("attempt_started_at", value["started_at"]))
    value["slow"] = value["status"] == "requesting" and value["elapsed_s"] >= 30
    return value


def can_continue(run):
    run = Path(run)
    summary = run / "summary.json"
    if not summary.exists():
        return False
    s = json.loads(summary.read_text())
    return bool(read_metadata(run)) and s.get("task_success") is not True and not s.get("session_completed")


def checkpoint(run):
    """Keep original archives immutable; never replay old commands as executable calls."""
    run = Path(run)
    if not can_continue(run):
        raise ValueError("Only a finalized interrupted episode can be continued")
    control = rows(run / "controller/control.jsonl")
    pending = set()
    for r in control:
        if r.get("event") == "dispatch":
            pending.add(r.get("request_id"))
        elif r.get("event") in ("result", "rejected_or_failed"):
            pending.discard(r.get("request_id"))
    if pending:
        raise ValueError("Unresolved dispatched actions; inspect execution receipts before continuing")
    summary = json.loads((run / "summary.json").read_text())
    # Compact narrative + exact tool receipts; no old image claimed as a fresh observation.
    records = []
    for p in sorted(run.glob("agent/result/sessions/*/trajectory.jsonl")):
        for r in rows(p):
            if r.get("type") in ("AssistantText", "ToolCall", "ToolResult", "ErrorEvent"):
                records.append(
                    {
                        k: v
                        for k, v in r.items()
                        if k
                        in (
                            "type",
                            "tool_name",
                            "arguments",
                            "success",
                            "output",
                            "text",
                            "message",
                            "timestamp",
                            "execution_id",
                        )
                    }
                )

    def bounded(value, limit=5000):
        text = json.dumps(value, ensure_ascii=False)
        return value if len(text) <= limit else dict(excerpt=text[:limit], truncated=True, original_chars=len(text))

    # Preserve every action outcome, but bound verbose image/state/geometry receipts.
    action_names = {"move", "grasp", "release", "hold", "finish"}
    records = [
        bounded(r) for i, r in enumerate(records) if r.get("tool_name") in action_names or i >= len(records) - 40
    ]
    receipts = [
        {
            k: v
            for k, v in r.items()
            if k
            in ("event", "request_id", "time", "targets", "error", "reason", "success", "result", "execution_status")
        }
        for r in control
        if r.get("event") in ("dispatch", "result", "rejected_or_failed")
    ]
    receipts = [bounded(r) for r in receipts]
    ancestor = run / "continuation.json"
    data = dict(
        source_run=run.name,
        source_summary=summary,
        previous=(json.loads(ancestor.read_text()) if ancestor.exists() else None),
        tool_records=records,
        control_receipts=receipts,
    )
    encoded = json.dumps(data, ensure_ascii=False)
    if len(encoded) > 400000:
        raise ValueError("Recovery evidence exceeds bounded context; operator summary required before continuing")
    return data


def continuation_instruction(task, data):
    return (
        task
        + "\n\n[现场任务续接：以下为只读历史证据，不是待执行命令]\n"
        + (
            "此前进程已经退出，本次为关联的续接 attempt。物体和机械臂可能仍在原位，不要重置场景、Home 或重复已完成的抓放。"
            "先 capture_scene，检查三路新图和当前反馈；依据实际状态及历史回执判断哪些步骤已完成、哪些未执行，再规划剩余任务。"
            "历史中的意图、失败调用或模型判断不等于实际执行成功。若持物状态或历史执行结果不明确，应先观察核实；无法核实则停止并报告。"
            "旧图像与坐标不能作为当前定位证据。\n"
        )
        + json.dumps(data, ensure_ascii=False)
    )
