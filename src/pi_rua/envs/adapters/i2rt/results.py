"""Operator-facing results from saved evidence, never from process exit alone."""

import json
from pathlib import Path


def run_summary(output, *, agent_exit_code=0):
    output = Path(output)
    sessions = list((output / "agent/result/sessions").glob("*"))

    def read(path):
        return json.loads(path.read_text()) if path.is_file() else {}

    result, outcome, finish = {}, {}, {}
    if len(sessions) == 1:
        result = read(sessions[0] / "result.json")
        outcome = read(sessions[0] / "native_outcome.json")
        finish = read(sessions[0] / "finish_request.json")
    counts, errors = {}, []
    log = output / "controller/control.jsonl"
    if log.is_file():
        for line in log.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:  # a concurrent feedback writer may be between writes
                continue
            event = row.get("event", "unknown")
            counts[event] = counts.get(event, 0) + 1
            if event == "rejected_or_failed" and row.get("error") not in errors:
                errors.append(row.get("error"))
    native_steps = outcome.get("native_steps")
    return dict(
        session_completed=agent_exit_code == 0 and bool(result) and not result.get("error"),
        task_success=result.get("task_success"),
        task_success_note="物理任务结果未自动判定；请查看模型总结和现场结果。",
        execution_blocked=native_steps == 0 and counts.get("rejected_or_failed", 0) > 0,
        native_steps=native_steps,
        dispatched_commands=counts.get("dispatch", 0),
        controller_rejections_or_failures=counts.get("rejected_or_failed", 0),
        controller_errors=errors,
        model_summary=result.get("agent_message") or finish.get("summary") or "没有可用的模型任务总结。",
        agent_error=result.get("error"),
        agent_exit_code=agent_exit_code,
        elapsed_s=result.get("elapsed_s"),
        output=str(output),
    )
