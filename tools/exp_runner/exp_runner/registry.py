"""Unified run-level Markdown/CSV/JSON report generator and global EXPERIMENTS.md index."""

from __future__ import annotations

import csv
import os
import socket
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from pi_rua.runtime.artifacts.atomic import write_text_atomic

from .batch import BatchReader, is_dynamic_worklist_run
from .config import find_workspace_root, resolve_runtime_config_path, write_json_atomic
from .fs_lock import bytefs_lock
from .reconcile import reconcile
from .utils import format_tokens, pid_alive, read_json


def render_run_report(run_dir: Path, *, root: Path | None = None) -> dict[str, Any]:
    """Generate summary.json, RESULTS.md, and reports/{tasks.csv,usage_reconciliation.json} inside run_dir."""
    run_dir = Path(run_dir).resolve()
    ws = root or find_workspace_root(run_dir)
    live = BatchReader(run_dir).refresh()
    rows = live.get("runs", [])
    total_metrics = live.get("metrics", {})
    is_dynamic = live.get("scheduler") == "dynamic_worklist"

    if is_dynamic and isinstance(live.get("counts"), dict) and live["counts"]:
        cnt = live["counts"]
        planned = int(cnt.get("planned_jobs", len(rows)))
        valid = int(cnt.get("valid_jobs", 0))
        success = int(cnt.get("success_jobs", 0))
        task_failures = int(cnt.get("task_failure_jobs", max(0, valid - success)))
        invalid = int(cnt.get("terminal_invalid_jobs", 0))
        blocked_jobs = int(cnt.get("blocked_jobs", 0))
        interrupted_jobs = int(cnt.get("interrupted_jobs", 0))
        needs_review_jobs = int(cnt.get("needs_review_jobs", 0))
        retry_wait_jobs = int(cnt.get("retry_wait_jobs", 0))
        running = int(cnt.get("running_jobs", 0))
        pending = int(cnt.get("pending_jobs", 0))
        invalid_attempts = int(cnt.get("invalid_attempts", 0))
        archive_pending = int(cnt.get("archive_pending", 0))
    else:
        planned = len(rows)
        valid = sum(r.get("classification") in ("success", "task_failure") for r in rows)
        success = sum(r.get("classification") == "success" for r in rows)
        task_failures = sum(r.get("classification") == "task_failure" for r in rows)
        invalid = sum(r.get("classification") == "invalid" for r in rows)
        blocked_jobs = sum(r.get("job_state") == "BLOCKED" for r in rows)
        interrupted_jobs = sum(r.get("job_state") == "INTERRUPTED" for r in rows)
        needs_review_jobs = sum(r.get("job_state") == "NEEDS_REVIEW" for r in rows)
        retry_wait_jobs = sum(r.get("job_state") == "RETRY_WAIT" for r in rows)
        running = sum(r.get("state") in ("running", "deploying", "archiving") for r in rows)
        pending = sum(r.get("state") == "pending" for r in rows)
        invalid_attempts = sum(
            1
            for r in rows
            for a in (r.get("attempts") or [])
            if a.get("classification") == "invalid"
        )
        archive_pending = sum(int(r.get("archive_pending") or 0) for r in rows)

    suite_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        suite_groups[r.get("suite") or "default"].append(r)

    suites = {}
    for sname, items in suite_groups.items():
        s_valid = sum(x.get("classification") in ("success", "task_failure") for x in items)
        s_succ = sum(x.get("classification") == "success" for x in items)
        suites[sname] = {
            "planned": len(items),
            "valid": s_valid,
            "success": s_succ,
            "task_failure": sum(x.get("classification") == "task_failure" for x in items),
            "invalid": sum(x.get("classification") == "invalid" for x in items),
            "success_rate_planned": (s_succ / len(items)) if items else None,
            "success_rate_valid": (s_succ / s_valid) if s_valid else None,
        }

    if is_dynamic:
        is_finished = live.get("state") == "completed" and archive_pending == 0
        batch_state = str(live.get("state") or "prepared")
    else:
        is_finished = live.get("state") == "finished" or (
            planned > 0 and running == 0 and pending == 0 and (valid + invalid) == planned
        )
        batch_state = "finished" if is_finished else live.get("state", "prepared")

    rec = reconcile(run_dir) if is_finished else None
    reconciliation = (
        {
            "checked_attempts": len(rec.get("checks", [])),
            "mismatches": rec.get("mismatches", 0),
            "missing_raw": rec.get("missing_raw", 0),
            "unknown_usage": rec.get("unknown_usage", 0),
        }
        if rec is not None
        else None
    )

    unresolved = blocked_jobs + interrupted_jobs + needs_review_jobs + pending + retry_wait_jobs + running
    summary: dict[str, Any] = {
        "updated_at": datetime.now(UTC).isoformat(),
        "batch_name": run_dir.name,
        "batch_state": batch_state,
        "model": live.get("model"),
        "provider": live.get("provider"),
        "baseline": live.get("baseline"),
        "concurrency": live.get("client_concurrency", 1),
        "planned": planned,
        "valid": valid,
        "success": success,
        "task_failures": task_failures,
        "invalid": invalid,
        "running": running,
        "pending": pending,
        "success_rate_planned": (success / planned) if planned else None,
        "success_rate_valid": (success / valid) if valid else None,
        "invalid_or_unresolved_ratio": ((invalid + unresolved) / planned) if planned else None,
        "suites": suites,
        "usage": total_metrics,
        "reconciliation": reconciliation,
    }
    if is_dynamic:
        summary.update(
            {
                "scheduler": "dynamic_worklist",
                "layout_version": 2,
                "run_id": live.get("run_id"),
                "run_generation": live.get("run_generation"),
                "revision": live.get("revision"),
                "completed_with_invalid": bool(live.get("completed_with_invalid", False)),
                "dispatch_blocked": bool(live.get("dispatch_blocked", False)),
                "block_reason": live.get("block_reason"),
                "counts": {
                    "planned_jobs": planned,
                    "valid_jobs": valid,
                    "success_jobs": success,
                    "task_failure_jobs": task_failures,
                    "terminal_invalid_jobs": invalid,
                    "blocked_jobs": blocked_jobs,
                    "interrupted_jobs": interrupted_jobs,
                    "needs_review_jobs": needs_review_jobs,
                    "pending_jobs": pending,
                    "retry_wait_jobs": retry_wait_jobs,
                    "running_jobs": running,
                    "invalid_attempts": invalid_attempts,
                    "archive_pending": archive_pending,
                },
                "timing": live.get("timing"),
            }
        )
    write_json_atomic(run_dir / "summary.json", summary)

    # Export CSV & reconciliation when finished
    if is_finished and rec is not None:
        reports_dir = run_dir / "reports"
        reports_dir.mkdir(exist_ok=True)
        write_json_atomic(reports_dir / "summary.json", summary)
        write_json_atomic(reports_dir / "usage_reconciliation.json", rec)
        fields = [
            "task",
            "suite",
            "seed",
            "repeat",
            "state",
            "classification",
            "steps",
            "max_steps",
            "http_attempts",
            "model_rounds",
            "total_tokens",
            "input_tokens",
            "cached_tokens",
            "output_tokens",
            "reasoning_tokens",
            "unknown_attempts",
            "elapsed_s",
        ]
        with (reports_dir / "tasks.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for r in rows:
                merged = {**r, **(r.get("metrics") or {})}
                writer.writerow({k: merged.get(k) for k in fields})

    # Render RESULTS.md directly inside the run directory
    in_tok = total_metrics.get("input_tokens")
    cached_tok = total_metrics.get("cached_tokens")
    miss_tok = (in_tok - cached_tok) if (in_tok is not None and cached_tok is not None) else None
    rel_path = run_dir.relative_to(ws) if run_dir.is_relative_to(ws) else run_dir

    lines = [
        f"# 实验报告：`{run_dir.name}`\n\n",
        f"- **更新时间（UTC）**：`{summary['updated_at']}`\n",
        f"- **批次路径**：`{rel_path}`\n",
        (
            f"- **状态**：`{summary['batch_state']}`"
            f"（计划 {planned} | 有效 {valid} | 成功 {success} | 失败 {task_failures} | 终态无效 {invalid} | "
            f"阻断 {blocked_jobs} | 中断 {interrupted_jobs} | 待核验 {needs_review_jobs} | "
            f"退避重试 {retry_wait_jobs} | 运行中 {running} | 待归档 {archive_pending} | 无效尝试 {invalid_attempts}）\n"
            if is_dynamic
            else f"- **状态**：`{summary['batch_state']}`（计划 {planned} | 有效 {valid} | 成功 {success} | 失败 {task_failures} | 无效 {invalid} | 运行中 {running}）\n"
        ),
        f"- **模型与适配器**：`{live.get('model')}` · `{live.get('provider')}` · 并发度 `{summary['concurrency']}`\n",
    ]
    if is_dynamic and summary.get("timing"):
        tm = summary["timing"]
        lines.append(
            f"- **耗时拆分**：执行 `{tm.get('execution_s')}s` · 退避 `{tm.get('backoff_s')}s` · 归档 `{tm.get('archive_s')}s` · 墙钟 `{tm.get('wall_s')}s`\n"
        )
    lines.append("\n")
    if planned > 0 and valid == planned:
        lines.append(f"**最终有效成功率：{success}/{planned} ({success / planned:.1%})**\n\n")
    elif valid > 0:
        lines.append(
            f"**当前成功率（按有效分母）：{success}/{valid} ({success / valid:.1%}) · 按计划分母：{success}/{planned} ({success / planned:.1%})**\n\n"
        )

    lines.extend(
        [
            "## 1. 按套件汇总\n\n",
            "| 套件 | 计划 | 有效 | 成功 | 失败 | 无效 | 成功率 |\n",
            "|---|---:|---:|---:|---:|---:|---:|\n",
        ]
    )
    for sname, s in suites.items():
        if s["valid"] == s["planned"] and s["planned"]:
            rate = f"{s['success']}/{s['planned']} ({s['success_rate_planned']:.1%})"
        elif is_finished and s["valid"] > 0 and s["planned"]:
            rate = f"{s['success']}/{s['valid']} ({s['success_rate_valid']:.1%}) · {s['success']}/{s['planned']} ({s['success_rate_planned']:.1%})"
        elif is_finished:
            rate = f"0/{s['planned']} (无有效结果)"
        else:
            rate = f"{s['success']}/{s['valid']} (进行中)"
        lines.append(
            f"| `{sname}` | {s['planned']} | {s['valid']} | {s['success']} | {s['task_failure']} | {s['invalid']} | {rate} |\n"
        )

    lines.extend(
        [
            "\n## 2. Token 与请求用量\n\n",
            f"- **HTTP 请求 / 逻辑轮数 / 未知 usage**：`{total_metrics.get('http_attempts')}` / `{total_metrics.get('model_rounds')}` / `{total_metrics.get('unknown_attempts')}`\n",
            f"- **总 Tokens**：`{total_metrics.get('total_tokens')}`（输入 `{in_tok}`，缓存命中 `{cached_tok}`，未缓存新增 `{miss_tok}`；输出 `{total_metrics.get('output_tokens')}`，思考 `{total_metrics.get('reasoning_tokens')}`）\n",
        ]
    )
    if reconciliation is not None:
        lines.append(
            f"- **原始响应对账**：核验 `{reconciliation['checked_attempts']}` 次，差异 `{reconciliation['mismatches']}`，缺失文件 `{reconciliation['missing_raw']}`\n"
        )

    lines.extend(
        [
            "\n## 3. Episode 明细\n\n",
            "| 任务 | Seed | Repeat | 状态 | 判定 | 步数 | HTTP请求 | 总Tokens | 缓存输入 | 输出 | 耗时(s) |\n",
            "|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|\n",
        ]
    )
    for r in rows:
        rm = r.get("metrics") or {}
        steps_s = f"{r['steps']}/{r['max_steps']}" if r.get("steps") is not None else f"—/{r.get('max_steps')}"
        el_s = f"{r['elapsed_s']:.1f}" if r.get("elapsed_s") is not None else "—"
        lines.append(
            f"| `{r['task']}` | {r.get('seed', 0)} | {r.get('repeat', 0)} | {r.get('state')} | {r.get('classification') or '—'} "
            f"| {steps_s} | {rm.get('http_attempts')} | {rm.get('total_tokens')} | {rm.get('cached_tokens')} | {rm.get('output_tokens')} | {el_s} |\n"
        )

    for r in rows:
        if r.get("error"):
            lines.append(f"\n- `{r['task']}` (r={r.get('repeat', 0)}) 错误：`{r['error']}`\n")

    write_text_atomic(run_dir / "RESULTS.md", "".join(lines), fsync=True)
    return summary


def _discover_run_dirs(work_dirs: Path) -> list[Path]:
    """Find structured work_dirs/<benchmark>/<run>, work_dirs/preflights/<pf>, and any flat run dirs."""
    if not work_dirs.is_dir():
        return []
    found: list[Path] = []
    for child in sorted(work_dirs.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        if any((child / f).is_file() for f in ("experiment.json", "manifest.json", "summary.json")):
            found.append(child)
            continue
        for sub in sorted(child.iterdir()):
            if sub.is_dir() and any((sub / f).is_file() for f in ("experiment.json", "manifest.json", "summary.json")):
                found.append(sub)
    return found


def _infer_default_tag_and_note(path: Path, kind: str, state: str, valid: int) -> tuple[str, str]:
    if kind == "preflight":
        return "preflight", "API 视觉+工具闭环预检"
    if "pilot" in path.name:
        return "pilot", "单任务接入试跑 (Pilot)"
    if valid > 0:
        return "official", ""
    return state, ""


def _extract_cached_eval_summary(
    summary_json: dict[str, Any],
    exp_json: dict[str, Any],
    manifest_json: dict[str, Any],
) -> dict[str, Any] | None:
    """Fast-path extraction from summary.json when a run is inactive (avoids re-scanning thousands of JSONL lines)."""
    if not summary_json:
        return None
    # Schema A: modern exp_runner summary.json
    if "planned" in summary_json and "valid" in summary_json and "usage" in summary_json:
        usage = summary_json.get("usage") or {}
        return {
            "planned": int(summary_json["planned"]),
            "valid": int(summary_json["valid"]),
            "success": int(summary_json.get("success", 0)),
            "invalid": int(summary_json.get("invalid", 0)),
            "running": int(summary_json.get("running", 0)),
            "model": summary_json.get("model"),
            "protocol": summary_json.get("baseline"),
            "concurrency": summary_json.get("concurrency", 1),
            "total_tokens": usage.get("total_tokens"),
            "cached_tokens": usage.get("cached_tokens"),
        }
    # Schema B: legacy single-worker reporting summary.json ('overall' + 'usage')
    if isinstance(summary_json.get("overall"), dict):
        ov = summary_json["overall"]
        usage = summary_json.get("usage") or {}
        model_raw = (manifest_json or exp_json).get("model")
        model_name = model_raw.get("model") if isinstance(model_raw, dict) else model_raw
        base_raw = (manifest_json or exp_json).get("baseline")
        base_name = base_raw.get("name") if isinstance(base_raw, dict) else base_raw
        return {
            "planned": int(ov.get("planned", 0)),
            "valid": int(ov.get("valid", 0)),
            "success": int(ov.get("success", 0)),
            "invalid": int(ov.get("invalid", 0)),
            "running": 0,
            "model": model_name,
            "protocol": base_name,
            "concurrency": 1,
            "total_tokens": usage.get("total_tokens"),
            "cached_tokens": usage.get("cached_tokens"),
        }
    # Schema C: legacy concurrent script summary.json ('rows' + 'valid')
    if isinstance(summary_json.get("rows"), list) and "valid" in summary_json:
        rows = summary_json["rows"]
        tot_tok = sum((r.get("total_tokens") or 0) for r in rows) or None
        cac_tok = sum((r.get("cached_tokens") or 0) for r in rows) or None
        model_raw = (exp_json or manifest_json).get("model")
        model_name = model_raw.get("model") if isinstance(model_raw, dict) else model_raw
        base_raw = (exp_json or manifest_json).get("baseline")
        base_name = base_raw.get("name") if isinstance(base_raw, dict) else base_raw
        return {
            "planned": len(rows),
            "valid": int(summary_json.get("valid", 0)),
            "success": int(summary_json.get("success", 0)),
            "invalid": int(summary_json.get("invalid", 0)),
            "running": 0,
            "model": model_name,
            "protocol": base_name,
            "concurrency": summary_json.get("concurrency", len(exp_json.get("workers", [])) or 1),
            "total_tokens": tot_tok,
            "cached_tokens": cac_tok,
        }
    return None


def inspect_run(path: Path, ws: Path, custom_meta: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rel = str(path.relative_to(ws)) if path.is_relative_to(ws) else str(path)
    meta_override = custom_meta.get(path.name) or custom_meta.get(rel) or {}

    exp_json = read_json(path / "experiment.json")
    manifest_json = read_json(path / "manifest.json")
    summary_json = read_json(path / "summary.json")
    orch_json = read_json(path / "orchestrator.json")
    live_idx = read_json(path / "live_index.json")

    # Case 1: Preflight directory
    if not exp_json and not manifest_json and "passed" in summary_json and "requests" in summary_json:
        passed = bool(summary_json.get("passed"))
        tag, default_note = _infer_default_tag_and_note(path, "preflight", "finished", int(passed))
        return {
            "id": path.name,
            "rel_path": rel,
            "kind": "preflight",
            "benchmark": "api_gate",
            "model": summary_json.get("model", "—"),
            "protocol": summary_json.get("profile", "responses"),
            "planned": len(summary_json.get("requests", [])),
            "valid": len(summary_json.get("requests", [])) if passed else 0,
            "success": len(summary_json.get("requests", [])) if passed else 0,
            "invalid": 0 if passed else 1,
            "running": 0,
            "total_tokens": sum(
                (r.get("normalized_usage") or {}).get("total_tokens") or 0
                for r in summary_json.get("requests", [])
            )
            or None,
            "state": "passed" if passed else "failed",
            "alive": False,
            "tag": meta_override.get("tag", tag),
            "note": meta_override.get("note", default_note),
            "mtime": path.stat().st_mtime,
            "report_path": f"{rel}/summary.json",
        }

    # Check actual OS process liveness first
    is_dynamic = is_dynamic_worklist_run(exp_json, manifest_json)
    has_exit_codes = (path / "exit_codes.json").is_file()

    if is_dynamic:
        # For dynamic runs, check liveness ONLY from orchestrator.json with run_generation >= 1
        # (never fall back to live_index.json["pid"] written during prepare_dynamic_run; P1-1).
        orch_gen = orch_json.get("run_generation")
        if isinstance(orch_gen, int) and orch_gen >= 1 and orch_json.get("pid"):
            pid = orch_json.get("pid")
            proc_id = orch_json.get("process_identity")
            alive = pid_alive(pid, expected_identity=proc_id) if proc_id else pid_alive(pid)
            exit_doc = read_json(path / "exit_codes.json") if has_exit_codes else {}
            latest_exit_gen = exit_doc.get("latest_generation") if isinstance(exit_doc, dict) else None
            if alive and isinstance(latest_exit_gen, int) and latest_exit_gen >= orch_gen:
                alive = False
        else:
            alive = False

        # Dynamic worklist runs NEVER infer 'finished' solely from exit_codes.json (§8.1).
        ws_view = read_json(path / "worklist_state.json")
        rc_doc = read_json(path / "run_control.json")
        rc_gen = rc_doc.get("run_generation") if isinstance(rc_doc, dict) else None
        view_consistent = bool(
            ws_view
            and live_idx
            and ws_view.get("run_id") == manifest_json.get("run_id")
            and live_idx.get("run_id") == manifest_json.get("run_id")
            and ws_view.get("run_generation") == live_idx.get("run_generation")
            and ws_view.get("revision") == live_idx.get("revision")
            and (rc_gen is None or ws_view.get("run_generation") == rc_gen)
        )
        summary_matches_view = bool(
            view_consistent
            and summary_json
            and summary_json.get("scheduler") == "dynamic_worklist"
            and isinstance(summary_json.get("counts"), dict)
            and summary_json.get("run_generation") == ws_view.get("run_generation")
            and summary_json.get("revision") == ws_view.get("revision")
        )
        dyn_counts: dict[str, Any] = {}
        dyn_state: str = "unknown"
        completed_with_invalid = False
        if not alive and summary_matches_view:
            dyn_counts = summary_json["counts"]
            dyn_state = str(ws_view.get("run_state") or summary_json.get("batch_state") or "unknown")
            completed_with_invalid = bool(ws_view.get("completed_with_invalid", summary_json.get("completed_with_invalid", False)))
            planned = int(dyn_counts.get("planned_jobs", 0))
            valid = int(dyn_counts.get("valid_jobs", 0))
            success = int(dyn_counts.get("success_jobs", 0))
            invalid = int(dyn_counts.get("terminal_invalid_jobs", 0))
            running_cnt = int(dyn_counts.get("running_jobs", 0))
            model_disp = summary_json.get("model") or "—"
            proto_disp = summary_json.get("baseline") or "—"
            concurrency = summary_json.get("concurrency", 1)
            usage_d = summary_json.get("usage") or {}
            total_tokens = usage_d.get("total_tokens")
            cached_tokens = usage_d.get("cached_tokens")
        else:
            try:
                view = BatchReader(path).refresh()
            except Exception:
                return {
                    "id": path.name,
                    "rel_path": rel,
                    "kind": "eval",
                    "scheduler": "dynamic_worklist",
                    "benchmark": str(exp_json.get("benchmark") or "unknown"),
                    "model": "—",
                    "protocol": "—",
                    "concurrency": exp_json.get("concurrency", 1),
                    "planned": 0,
                    "valid": 0,
                    "success": 0,
                    "invalid": 0,
                    "running": 0,
                    "total_tokens": None,
                    "cached_tokens": None,
                    "state": "unknown",
                    "alive": alive,
                    "tag": meta_override.get("tag", "unknown"),
                    "note": meta_override.get("note", ""),
                    "mtime": path.stat().st_mtime,
                    "report_path": rel,
                }
            dyn_counts = view.get("counts") or {}
            dyn_state = str(view.get("state") or "unknown")
            completed_with_invalid = bool(view.get("completed_with_invalid", False))
            planned = int(dyn_counts.get("planned_jobs", len(view.get("runs", []))))
            valid = int(dyn_counts.get("valid_jobs", 0))
            success = int(dyn_counts.get("success_jobs", 0))
            invalid = int(dyn_counts.get("terminal_invalid_jobs", 0))
            running_cnt = int(dyn_counts.get("running_jobs", 0))
            model_disp = view.get("model") or "—"
            proto_disp = view.get("baseline") or "—"
            concurrency = view.get("client_concurrency", 1)
            total_tokens = (view.get("metrics") or {}).get("total_tokens")
            cached_tokens = (view.get("metrics") or {}).get("cached_tokens")

        if alive:
            state = "running"
        elif dyn_state == "running":
            # Coordinator exited without clean terminal transition
            state = "interrupted"
        else:
            state = dyn_state

        bench = (
            (exp_json.get("benchmark") or {}).get("name")
            if isinstance(exp_json.get("benchmark"), dict)
            else exp_json.get("benchmark")
            or (manifest_json.get("benchmark") or {}).get("name")
            or (path.parent.name if path.parent.name not in ("work_dirs", "preflights") else "libero")
        )
        tag, default_note = _infer_default_tag_and_note(path, "eval", state, valid)
        report_rel = (
            f"{rel}/RESULTS.md"
            if (path / "RESULTS.md").is_file()
            else (f"{rel}/summary.json" if (path / "summary.json").is_file() else rel)
        )
        dash_json = read_json(path / "dashboard.json")
        dash_url = dash_json.get("url") if dash_json else None
        if dash_url and dash_json.get("port"):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(0.05)
                if s.connect_ex(("127.0.0.1", int(dash_json["port"]))) != 0:
                    dash_url = None
        return {
            "id": path.name,
            "rel_path": rel,
            "kind": "eval",
            "scheduler": "dynamic_worklist",
            "benchmark": str(bench),
            "model": model_disp,
            "protocol": proto_disp,
            "concurrency": concurrency,
            "planned": planned,
            "valid": valid,
            "success": success,
            "invalid": invalid,
            "running": running_cnt if alive else 0,
            "blocked_jobs": int(dyn_counts.get("blocked_jobs", 0)),
            "interrupted_jobs": int(dyn_counts.get("interrupted_jobs", 0)),
            "needs_review_jobs": int(dyn_counts.get("needs_review_jobs", 0)),
            "retry_wait_jobs": int(dyn_counts.get("retry_wait_jobs", 0)),
            "archive_pending": int(dyn_counts.get("archive_pending", 0)),
            "completed_with_invalid": completed_with_invalid,
            "total_tokens": total_tokens,
            "cached_tokens": cached_tokens,
            "state": state,
            "alive": alive,
            "dashboard_url": dash_url,
            "tag": meta_override.get("tag", tag),
            "note": meta_override.get("note") or exp_json.get("description") or default_note,
            "mtime": path.stat().st_mtime,
            "report_path": report_rel,
        }

    # Legacy runs: check OS process liveness from orchestrator.json or live_index.json
    pid = orch_json.get("pid") or live_idx.get("pid")
    alive = pid_alive(pid)

    # Fast path: inactive runs with a cached summary.json or pure prepared runs without episodes
    cached = None if alive else _extract_cached_eval_summary(summary_json, exp_json, manifest_json)
    if cached is None and not alive and not (path / "episodes").is_dir() and not any(path.glob("worker_*/episodes")):
        model_raw = (exp_json or manifest_json).get("model")
        model_name = model_raw.get("model") if isinstance(model_raw, dict) else model_raw
        base_raw = (exp_json or manifest_json).get("baseline")
        base_name = base_raw.get("name") if isinstance(base_raw, dict) else base_raw
        planned_cnt = exp_json.get("planned_episodes") or len(manifest_json.get("jobs", []))
        if planned_cnt:
            cached = {
                "planned": int(planned_cnt),
                "valid": 0,
                "success": 0,
                "invalid": 0,
                "running": 0,
                "model": model_name,
                "protocol": base_name,
                "concurrency": exp_json.get("concurrency", 1),
                "total_tokens": None,
                "cached_tokens": None,
            }

    if cached is not None:
        planned = cached["planned"]
        valid = cached["valid"]
        success = cached["success"]
        invalid = cached["invalid"]
        running_cnt = cached["running"]
        model_disp = cached["model"] or "—"
        proto_disp = cached["protocol"] or "—"
        concurrency = cached["concurrency"]
        total_tokens = cached["total_tokens"]
        cached_tokens = cached["cached_tokens"]
    else:
        try:
            view = BatchReader(path).refresh()
        except Exception:
            return {
                "id": path.name,
                "rel_path": rel,
                "kind": "other",
                "benchmark": "unknown",
                "model": "—",
                "protocol": "—",
                "planned": 0,
                "valid": 0,
                "success": 0,
                "invalid": 0,
                "running": 0,
                "total_tokens": None,
                "state": "unreadable",
                "alive": False,
                "tag": meta_override.get("tag", "other"),
                "note": meta_override.get("note", ""),
                "mtime": path.stat().st_mtime,
                "report_path": rel,
            }
        rows = view.get("runs", [])
        planned = len(rows)
        valid = sum(r.get("classification") in ("success", "task_failure") for r in rows)
        success = sum(r.get("classification") == "success" for r in rows)
        invalid = sum(r.get("classification") == "invalid" for r in rows)
        running_cnt = sum(r.get("state") in ("running", "deploying", "archiving") for r in rows)
        model_disp = view.get("model") or "—"
        proto_disp = view.get("baseline") or "—"
        concurrency = view.get("client_concurrency", 1)
        total_tokens = (view.get("metrics") or {}).get("total_tokens")
        cached_tokens = (view.get("metrics") or {}).get("cached_tokens")

    if alive:
        state = "running"
    elif has_exit_codes or live_idx.get("state") == "finished" or (planned > 0 and (valid + invalid) == planned):
        state = "finished" if valid > 0 else "aborted"
    elif valid == 0 and invalid == 0 and running_cnt == 0:
        state = "prepared"
    else:
        state = "interrupted"

    bench = (
        (exp_json.get("benchmark") or {}).get("name")
        if isinstance(exp_json.get("benchmark"), dict)
        else exp_json.get("benchmark")
        or (manifest_json.get("benchmark") or {}).get("name")
        or (path.parent.name if path.parent.name not in ("work_dirs", "preflights") else "libero")
    )

    tag, default_note = _infer_default_tag_and_note(path, "eval", state, valid)
    report_rel = (
        f"{rel}/RESULTS.md"
        if (path / "RESULTS.md").is_file()
        else (f"{rel}/summary.json" if (path / "summary.json").is_file() else rel)
    )
    dash_json = read_json(path / "dashboard.json")
    dash_url = dash_json.get("url") if dash_json else None
    if dash_url and dash_json.get("port"):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.05)
            if s.connect_ex(("127.0.0.1", int(dash_json["port"]))) != 0:
                dash_url = None

    return {
        "id": path.name,
        "rel_path": rel,
        "kind": "eval",
        "benchmark": str(bench),
        "model": model_disp,
        "protocol": proto_disp,
        "concurrency": concurrency,
        "planned": planned,
        "valid": valid,
        "success": success,
        "invalid": invalid,
        "running": running_cnt if alive else 0,
        "total_tokens": total_tokens,
        "cached_tokens": cached_tokens,
        "state": state,
        "alive": alive,
        "dashboard_url": dash_url,
        "tag": meta_override.get("tag", tag),
        "note": meta_override.get("note") or exp_json.get("description") or default_note,
        "mtime": path.stat().st_mtime,
        "report_path": report_rel,
    }


def _metadata_store_path(ws: Path) -> Path:
    return ws / "work_dirs" / "registry_tags.json"


def _external_paths_store(ws: Path) -> Path:
    return ws / "work_dirs" / "registered_paths.json"


def register_run_path(run_dir: Path, *, root: Path | None = None) -> None:
    """Record custom output directories outside default work_dirs so './exp ls' always finds them."""
    ws = root or find_workspace_root()
    run_dir = Path(run_dir).resolve()
    default_wd = (ws / "work_dirs").resolve()
    if run_dir.is_relative_to(default_wd):
        return
    store_file = _external_paths_store(ws)
    with bytefs_lock(store_file.with_suffix(".lock"), mode="exclusive", timeout_s=30.0):
        existing: list[str] = read_json(store_file).get("paths", []) if store_file.is_file() else []
        s = str(run_dir)
        if s not in existing:
            existing.append(s)
            write_json_atomic(store_file, {"paths": existing})


def load_run_metadata(ws: Path) -> dict[str, dict[str, Any]]:
    p = _metadata_store_path(ws)
    return read_json(p) if p.is_file() else {}


def set_run_metadata(
    run_id: str,
    *,
    tag: str | None = None,
    note: str | None = None,
    path: str | None = None,
    root: Path | None = None,
    refresh_markdown: bool = True,
) -> dict[str, Any]:
    ws = root or find_workspace_root()
    meta_file = _metadata_store_path(ws)
    with bytefs_lock(meta_file.with_name(f"{meta_file.name}.lock"), mode="exclusive", timeout_s=30.0):
        store = load_run_metadata(ws)
        entry = dict(store.get(run_id) or {})
        if tag is not None:
            entry["tag"] = tag
        if note is not None:
            entry["note"] = note
        if path is not None and not Path(path).resolve().is_relative_to((ws / "work_dirs").resolve()):
            entry["path"] = path
        entry["updated_at"] = datetime.now(UTC).isoformat()
        store[run_id] = entry
        write_json_atomic(meta_file, store)
    if refresh_markdown:
        render_experiments_markdown(root=ws)
    return entry


def scan_all_runs(*, root: Path | None = None) -> list[dict[str, Any]]:
    ws = root or find_workspace_root()
    runtime_yaml = resolve_runtime_config_path(ws)
    work_root_raw = "work_dirs"
    if runtime_yaml.is_file():
        work_root_raw = (yaml.safe_load(runtime_yaml.read_text()) or {}).get("work_dirs", "work_dirs")
    work_p = Path(work_root_raw).expanduser()
    work_dirs = (work_p if work_p.is_absolute() else ws / work_p).resolve()

    discovered = _discover_run_dirs(work_dirs)
    if work_dirs != (ws / "work_dirs").resolve() and (ws / "work_dirs").is_dir():
        discovered.extend(_discover_run_dirs((ws / "work_dirs").resolve()))

    ext_file = _external_paths_store(ws)
    if ext_file.is_file():
        for raw_p in read_json(ext_file).get("paths", []):
            cp = Path(raw_p)
            if cp.is_dir():
                discovered.append(cp.resolve())

    unique_dirs = list(dict.fromkeys(p.resolve() for p in discovered))
    custom_meta = load_run_metadata(ws)
    items = [inspect_run(p, ws, custom_meta) for p in unique_dirs]
    items.sort(key=lambda x: x["mtime"], reverse=True)
    return items


def render_experiments_markdown(*, root: Path | None = None) -> Path:
    """Write the top-level EXPERIMENTS.md catalog from live disk scan + custom tags."""
    ws = root or find_workspace_root()
    runs = scan_all_runs(root=ws)
    now_str = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")

    eval_runs = [r for r in runs if r["kind"] == "eval"]
    active_or_official = [r for r in eval_runs if r["tag"] in ("official", "running") or r["alive"]]
    secondary = [r for r in eval_runs if r not in active_or_official]
    preflights = [r for r in runs if r["kind"] == "preflight"]

    exp_root = ws / "configs" / "experiments"
    if not exp_root.is_dir():
        exp_root = ws / "experiments"
    exp_specs = sorted(exp_root.rglob("*.yaml")) if exp_root.is_dir() else []

    lines = [
        "# 全局实验台账与启动总览 (`work_dirs/EXPERIMENTS.md`)\n\n",
        f"> 自动生成时间：`{now_str}`（运行 `./exp ls` 或 `./exp sync` 随时刷新本表）\n\n",
        "## 1. 快速操作指南（统一入口 `./exp`）\n\n",
        "```bash\n",
        "# 1. 查看所有已配置实验配方 & 历史运行状态\n",
        "./exp recipes\n",
        "./exp ls\n\n",
        "# 2. 新模型上线预检（双图 + 工具调用 + 历史反馈 SSE 校验，不启仿真器）\n",
        "./exp preflight --model deepseek_official\n\n",
        "# 3. 启动前干跑检查（校验 YAML、wheel 哈希、task SHA256 与端口池，0 成本）\n",
        "./exp plan configs/experiments/libero/deepseek_libero_managed_demo.yaml\n\n",
        "# 4. 一键后台启动新实验（自动冻结目录 + 独立 tmux 守护 + 周期生成 RESULTS.md）\n",
        "./exp launch configs/experiments/libero/deepseek_libero_managed_demo.yaml --bg\n\n",
        "# 5. 打开实时/归档 Web 监控面板（原生支持单 Worker 与多 Worker 并发目录）\n",
        "./exp dashboard libero12_deepseek-official_c12_r2_20261116T172500Z --port 8768\n\n",
        "# 6. 给实验打标签或写备注（如 official / pilot / aborted）\n",
        './exp tag <run_id> --tag aborted --note "原因说明"\n',
        "```\n\n",
        "---\n\n",
        "## 2. 可用实验配方库（`configs/experiments/**/*.yaml`）\n\n",
        "| 配方路径 | Benchmark | Taskset | Protocol | Model | 并发 × Repeat | 说明 |\n",
        "|---|---|---|---|---|---|---|\n",
    ]

    for sp in exp_specs:
        d = yaml.safe_load(sp.read_text()) or {}
        ex = d.get("execution") or {}
        rel_sp = sp.relative_to(ws)
        lines.append(
            f"| `{rel_sp}` | `{d.get('benchmark')}` | `{d.get('taskset')}` | `{d.get('protocol')}` "
            f"| `{d.get('model')}` | `{ex.get('concurrency', 1)} × r{ex.get('repeats', 1)}` | {d.get('description', '')} |\n"
        )

    lines.extend(
        [
            "\n---\n\n",
            "## 3. 正式与在跑实验批次（Official & Active Runs）\n\n",
            "| Run ID | Benchmark | 模型 | 并发 | 状态 | 有效进度 | 成功率 (成功/有效) | 已知总 Tokens | 看板 / 报告 | 备注 |\n",
            "|---|---|---|---:|---|---|---|---|---|---|\n",
        ]
    )
    for r in active_or_official:
        arch_note = f" [arch_pending:{r['archive_pending']}]" if r.get("archive_pending") else ""
        if r["alive"]:
            badge = f"🟢 running{arch_note}"
        elif r["state"] in ("finished", "completed"):
            badge = ("✅ completed (with invalid)" if r.get("completed_with_invalid") else f"✅ {r['state']}") + arch_note
        else:
            badge = f"⚠️ {r['state']}{arch_note}"
        prog = f"{r['valid']}/{r['planned']}" + (f" (invalid:{r['invalid']})" if r["invalid"] else "")
        rate = f"**{r['success']}/{r['valid']} ({r['success'] / r['valid']:.1%})**" if r["valid"] else "—"
        target = ws / "work_dirs" / "EXPERIMENTS.md"
        rep_abs = Path(r["report_path"])
        if not rep_abs.is_absolute():
            rep_abs = ws / rep_abs
        rel_link = os.path.relpath(rep_abs, target.parent)
        links = f"[{rep_abs.name}]({rel_link})"
        if r.get("dashboard_url"):
            links = f"`{r['dashboard_url']}` · " + links
        lines.append(
            f"| `{r['id']}` | `{r['benchmark']}` | `{r['model']}` | {r['concurrency']} | {badge} "
            f"| {prog} | {rate} | {format_tokens(r['total_tokens'], none_str='—')} | {links} | {r['note']} |\n"
        )

    lines.extend(
        [
            "\n---\n\n",
            "<details>\n<summary><strong>4. 试跑、仅冻结与早期中断批次（Pilots / Prepared / Aborted，点击展开）</strong></summary>\n\n",
            "| Run ID | 标签 | 状态 | 有效/计划 | 成功 | 总 Tokens | 说明 |\n",
            "|---|---|---|---|---:|---:|---|\n",
        ]
    )
    for r in secondary:
        lines.append(
            f"| `{r['id']}` | `{r['tag']}` | `{r['state']}` | {r['valid']}/{r['planned']} "
            f"| {r['success']} | {format_tokens(r['total_tokens'], none_str='—')} | {r['note']} |\n"
        )
    lines.append("\n</details>\n\n")

    lines.extend(
        [
            "<details>\n<summary><strong>5. 模型接口预检记录（API Preflights，点击展开）</strong></summary>\n\n",
            "| Preflight ID | 模型 | 状态 | Tokens | 路径 |\n",
            "|---|---|---|---:|---|\n",
        ]
    )
    for r in preflights:
        lines.append(
            f"| `{r['id']}` | `{r['model']}` | `{r['state']}` | {format_tokens(r['total_tokens'], none_str='—')} | `{r['rel_path']}` |\n"
        )
    lines.append("\n</details>\n")

    target = ws / "work_dirs" / "EXPERIMENTS.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(target, "".join(lines), fsync=True)
    return target
