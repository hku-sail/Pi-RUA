"""Cross-run comparison engine and reusable YAML comparison template renderer.

Aligns multiple evaluation runs (across different models, protocols/harnesses, and repeat counts)
by Suite and Task, summarizing valid accuracy, episode-average token usage, model rounds, and steps.
"""

from __future__ import annotations

import csv
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from pi_rua.runtime.artifacts.atomic import write_text_atomic

from .batch import BatchReader, is_dynamic_worklist_run
from .config import read_yaml, resolve_runtime_config_path, write_json_atomic
from .registry import _discover_run_dirs, _external_paths_store
from .utils import format_tokens, read_json


@dataclass
class EpisodeRecord:
    task: str
    suite: str
    seed: int
    repeat: int
    state: str
    classification: str | None
    steps: int | None
    max_steps: int | None
    http_attempts: int | None
    model_rounds: int | None
    tool_calls: int | None
    total_tokens: int | None
    input_tokens: int | None
    cached_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    elapsed_s: float | None

    @property
    def is_valid(self) -> bool:
        return self.classification in ("success", "task_failure")

    @property
    def is_success(self) -> bool:
        return self.classification == "success"

    @property
    def is_invalid(self) -> bool:
        return self.classification == "invalid"


@dataclass
class RunDataset:
    label: str
    run_id: str
    run_dir: Path
    model: str
    provider: str
    harness: str
    benchmark: str
    taskset: str
    repeats: int
    concurrency: int
    state: str
    notes: str = ""
    episodes: list[EpisodeRecord] = field(default_factory=list)
    harness_summary: dict[str, Any] = field(default_factory=dict)
    oracle_assisted: bool = False


def _int_or_none(val: Any) -> int | None:
    if val is None or val == "" or isinstance(val, bool):
        return None
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


def _float_or_none(val: Any) -> float | None:
    if val is None or val == "" or isinstance(val, bool):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _mean(values: list[int | float | None]) -> float | None:
    nums = [float(v) for v in values if v is not None]
    return (sum(nums) / len(nums)) if nums else None


def resolve_run_path(ws: Path, identifier: str | Path) -> Path:
    raw = str(identifier)
    direct = Path(raw).expanduser()
    if direct.is_dir():
        return direct.resolve()
    if (ws / raw).is_dir():
        return (ws / raw).resolve()

    pool = _discover_run_dirs(ws / "work_dirs")
    runtime_yaml = resolve_runtime_config_path(ws)
    if runtime_yaml.is_file():
        work_root_raw = (yaml.safe_load(runtime_yaml.read_text()) or {}).get("work_dirs", "work_dirs")
        wp = Path(work_root_raw).expanduser()
        wdir = (wp if wp.is_absolute() else ws / wp).resolve()
        if wdir != (ws / "work_dirs").resolve() and wdir.is_dir():
            pool.extend(_discover_run_dirs(wdir))

    ext_file = _external_paths_store(ws)
    if ext_file.is_file():
        for raw_p in read_json(ext_file).get("paths", []):
            cp = Path(raw_p)
            if cp.is_dir():
                pool.append(cp.resolve())

    unique_pool = list(dict.fromkeys(p.resolve() for p in pool))
    exact = [p for p in unique_pool if p.name == raw]
    if len(exact) == 1:
        return exact[0].resolve()
    candidates = [p for p in unique_pool if raw in p.name or raw in str(p)]
    if len(candidates) == 1:
        return candidates[0].resolve()
    if len(candidates) > 1:
        names = ", ".join(str(c) for c in candidates)
        raise ValueError(f"Ambiguous run identifier {raw!r}; matches: {names}")
    raise FileNotFoundError(f"No tracked run directory matching {raw!r}")


def _resolve_fallback_backend(raw_agent: Any, raw_model: Any) -> str:
    model_backend = raw_model.get("agent_backend") if isinstance(raw_model, dict) else None
    if isinstance(raw_agent, dict):
        declared = str(raw_agent.get("backend") or "")
        return str(model_backend or "codex") if not declared or declared == "auto" else declared
    if raw_agent:
        return str(raw_agent)
    return str(model_backend or "codex")


def _infer_harness_label(
    exp_json: dict[str, Any],
    manifest_json: dict[str, Any],
    *,
    resolved_backend: str | None = None,
) -> str:
    meta = exp_json or manifest_json
    proto = meta.get("protocol")
    proto_name = proto.get("name") if isinstance(proto, dict) else proto
    raw_base = meta.get("baseline")
    base: dict[str, Any] = raw_base if isinstance(raw_base, dict) else {}
    raw_agent = base.get("agent") or (proto.get("agent") if isinstance(proto, dict) else None)
    if resolved_backend and resolved_backend != "—":
        agent = str(resolved_backend)
    else:
        agent = _resolve_fallback_backend(raw_agent, meta.get("model"))
    action_prof = base.get("action_profile") or (proto.get("action_profile") if isinstance(proto, dict) else None)
    if proto_name:
        return f"{agent}/{proto_name}"
    if base.get("name"):
        parts = [agent]
        if action_prof:
            parts.append(str(action_prof))
        if base.get("depth"):
            parts.append("rgbd")
        else:
            parts.append("rgb")
        if base.get("hint"):
            parts.append("hint")
        return "/".join(parts)
    return str(agent)


def _extract_harness_summary(
    run_dir: Path,
    exp_json: dict[str, Any],
    manifest_json: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Extract separate resolved (declared intent) and effective (observed runtime) harness summaries."""
    resolved_path = run_dir / "resolved_harness.json"
    bundle = read_json(resolved_path) if resolved_path.is_file() else {}
    resolved_view: dict[str, Any]
    oracle_assisted = False

    if bundle and isinstance(bundle.get("resolved"), dict):
        res = bundle["resolved"]
        agent = res.get("agent") or {}
        bp = res.get("backend_policy") or {}
        sensors = res.get("sensors") or {}
        mcp = res.get("mcp_tools") or {}
        skills = res.get("skills") or {}
        pres = res.get("presentation") or {}
        exe = res.get("execution") or {}
        gr = res.get("guardrails") or {}
        oracle_assisted = bool(gr.get("oracle_require_native_ended"))
        resolved_view = {
            "schema_version": "v2",
            "harness_sha256": str(bundle.get("harness_sha256") or "")[:12] or "—",
            "backend": str(agent.get("backend") or "—"),
            "interaction_mode": str(agent.get("interaction_mode") or "—"),
            "sdk_tools_mode": str(bp.get("sdk_tools_mode") or (agent.get("sdk_tools") or {}).get("mode") or "—"),
            "tool_return_mode": str(exe.get("tool_return_mode") or "—"),
            "image_size": str(sensors.get("image_size") if sensors.get("image_size") is not None else "—"),
            "depth": str(bool(sensors.get("depth"))).lower(),
            "crop_zoom": str(
                bool(mcp["crop_zoom"].get("enabled"))
                if isinstance(mcp.get("crop_zoom"), dict)
                else bool(mcp.get("crop_zoom"))
            ).lower(),
            "skills_mode": (
                str(skills.get("disclosure_mode") or "—") if skills.get("enabled", True) else "disabled"
            ),
            "presentation": (
                f"{pres.get('mode', 'compact')}/short_id={str(bool(pres.get('short_snapshot_ids'))).lower()}"
            ),
            "oracle_assisted": "yes" if oracle_assisted else "no",
        }
    else:
        meta = exp_json or manifest_json
        raw_base = meta.get("baseline")
        base: dict[str, Any] = raw_base if isinstance(raw_base, dict) else {}
        raw_proto = meta.get("protocol")
        proto: dict[str, Any] = raw_proto if isinstance(raw_proto, dict) else {}
        src = {**proto, **base}
        shell_enabled = src.get("codex_shell_tools", True)
        resolved_view = {
            "schema_version": "v1",
            "harness_sha256": "legacy",
            "backend": _resolve_fallback_backend(src.get("agent"), meta.get("model")),
            "interaction_mode": str(src.get("interaction_mode") or "tool_calling"),
            "sdk_tools_mode": "unrestricted" if shell_enabled else "noshell_legacy",
            "tool_return_mode": str(src.get("tool_return_mode") or "background"),
            "image_size": "320 (implicit)",
            "depth": str(bool(src.get("depth", False))).lower(),
            "crop_zoom": str(bool(src.get("crop_zoom", False))).lower(),
            "skills_mode": "legacy_list",
            "presentation": "v1_legacy",
            "oracle_assisted": "no",
        }

    # Scan session-level effective_harness.json files without conflating with run-root summary view.
    eff_files = [p for p in sorted(run_dir.rglob("effective_harness.json")) if p.parent != run_dir]
    tools_hashes: set[str] = set()
    skills_sets: set[str] = set()
    eff_oracle = False
    oracle_badges: set[str] = set()
    for ef in eff_files:
        data = read_json(ef)
        if not data:
            continue
        if data.get("effective_tools_sha256"):
            tools_hashes.add(str(data["effective_tools_sha256"])[:12])
        if isinstance(data.get("effective_skills"), list):
            skills_sets.add(",".join(sorted(str(s) for s in data["effective_skills"])) or "(none)")
        if data.get("oracle_assisted"):
            eff_oracle = True
        badge = (data.get("provenance") or {}).get("oracle_badge") if isinstance(data.get("provenance"), dict) else None
        if badge:
            oracle_badges.add(str(badge))
    for nat_file in sorted(run_dir.rglob("native_outcome.json")):
        ndata = read_json(nat_file)
        if isinstance(ndata, dict) and ndata.get("oracle_assisted"):
            eff_oracle = True
            if ndata.get("oracle_badge"):
                oracle_badges.add(str(ndata["oracle_badge"]))

    oracle_assisted = oracle_assisted or eff_oracle
    oracle_label = " ".join(sorted(oracle_badges)) if oracle_badges else ("yes" if eff_oracle else "no")
    if eff_files or oracle_badges:
        effective_view = {
            "observed_sessions": str(len(eff_files)),
            "effective_tools_sha256": ", ".join(sorted(tools_hashes)) if tools_hashes else "—",
            "effective_skills": "; ".join(sorted(skills_sets)) if skills_sets else "—",
            "oracle_assisted": oracle_label,
        }
    else:
        effective_view = {
            "observed_sessions": "0 (unprobed/legacy)",
            "effective_tools_sha256": "—",
            "effective_skills": "—",
            "oracle_assisted": "—",
        }

    return {"resolved": resolved_view, "effective": effective_view}, oracle_assisted


def _build_harness_diff(datasets: list[RunDataset]) -> list[dict[str, Any]]:
    """Build per-field comparison rows strictly separating [Resolved] intent and [Effective] runtime facts."""
    rows: list[dict[str, Any]] = []
    resolved_keys = (
        "schema_version",
        "harness_sha256",
        "backend",
        "interaction_mode",
        "sdk_tools_mode",
        "tool_return_mode",
        "image_size",
        "depth",
        "crop_zoom",
        "skills_mode",
        "presentation",
        "oracle_assisted",
    )
    for key in resolved_keys:
        vals = [str((ds.harness_summary.get("resolved") or {}).get(key, "—")) for ds in datasets]
        rows.append({"plane": "Resolved", "field": key, "values": vals, "differs": len(set(vals)) > 1})

    effective_keys = ("observed_sessions", "effective_tools_sha256", "effective_skills", "oracle_assisted")
    for key in effective_keys:
        vals = [str((ds.harness_summary.get("effective") or {}).get(key, "—")) for ds in datasets]
        rows.append({"plane": "Effective", "field": key, "values": vals, "differs": len(set(vals)) > 1})
    return rows


def load_run_dataset(
    run_dir: Path,
    *,
    label: str | None = None,
    harness_override: str | None = None,
    notes: str = "",
) -> RunDataset:
    run_dir = Path(run_dir).resolve()
    exp_json = read_json(run_dir / "experiment.json")
    manifest_json = read_json(run_dir / "manifest.json")
    summary_json = read_json(run_dir / "summary.json")
    meta = exp_json or manifest_json

    model_raw = meta.get("model")
    model_name = (
        (model_raw.get("model") if isinstance(model_raw, dict) else model_raw)
        or summary_json.get("model")
        or "unknown"
    )
    provider = (
        (model_raw.get("provider_profile") if isinstance(model_raw, dict) else None)
        or summary_json.get("provider")
        or "—"
    )
    harness_summary, oracle_assisted = _extract_harness_summary(run_dir, exp_json, manifest_json)
    resolved_backend = (harness_summary.get("resolved") or {}).get("backend")
    harness = harness_override or _infer_harness_label(
        exp_json, manifest_json, resolved_backend=resolved_backend
    )
    bench_raw = meta.get("benchmark")
    benchmark = (
        (bench_raw.get("name") if isinstance(bench_raw, dict) else bench_raw)
        or (run_dir.parent.name if run_dir.parent.name not in ("work_dirs", "preflights") else "libero")
    )
    ts_raw = meta.get("taskset")
    taskset = (ts_raw.get("name") if isinstance(ts_raw, dict) else ts_raw) or "—"
    repeats = int(meta.get("repeats") or (meta.get("baseline") or {}).get("repeats") or 1)
    concurrency = int(meta.get("concurrency") or summary_json.get("concurrency") or 1)

    csv_path = run_dir / "reports" / "tasks.csv"
    is_dynamic = is_dynamic_worklist_run(exp_json, manifest_json)
    if is_dynamic:
        ws_view = read_json(run_dir / "worklist_state.json")
        li_view = read_json(run_dir / "live_index.json")
        rc_doc = read_json(run_dir / "run_control.json")
        rc_gen = rc_doc.get("run_generation")
        fresh_completed = bool(
            summary_json.get("batch_state") == "completed"
            and ws_view.get("run_state") == "completed"
            and ws_view.get("run_generation") == li_view.get("run_generation")
            and ws_view.get("revision") == li_view.get("revision")
            and (rc_gen is None or ws_view.get("run_generation") == rc_gen)
            and summary_json.get("run_generation") == ws_view.get("run_generation")
            and summary_json.get("revision") == ws_view.get("revision")
            and not ((ws_view.get("counts") or {}).get("archive_pending"))
        )
        is_finished = fresh_completed
    else:
        is_finished = (run_dir / "exit_codes.json").is_file() or summary_json.get("batch_state") == "finished"

    episodes: list[EpisodeRecord] = []
    if is_finished and csv_path.is_file():
        with csv_path.open(newline="") as f:
            for row in csv.DictReader(f):
                episodes.append(
                    EpisodeRecord(
                        task=row.get("task") or "",
                        suite=row.get("suite") or "default",
                        seed=_int_or_none(row.get("seed")) or 0,
                        repeat=_int_or_none(row.get("repeat")) or 0,
                        state=row.get("state") or "completed",
                        classification=row.get("classification") or None,
                        steps=_int_or_none(row.get("steps")),
                        max_steps=_int_or_none(row.get("max_steps")),
                        http_attempts=_int_or_none(row.get("http_attempts")),
                        model_rounds=_int_or_none(row.get("model_rounds")),
                        tool_calls=_int_or_none(row.get("tool_calls")),
                        total_tokens=_int_or_none(row.get("total_tokens")),
                        input_tokens=_int_or_none(row.get("input_tokens")),
                        cached_tokens=_int_or_none(row.get("cached_tokens")),
                        output_tokens=_int_or_none(row.get("output_tokens")),
                        reasoning_tokens=_int_or_none(row.get("reasoning_tokens")),
                        elapsed_s=_float_or_none(row.get("elapsed_s")),
                    )
                )
        state = "completed" if is_dynamic else "finished"
    else:
        live = BatchReader(run_dir).refresh()
        state = str(live.get("state") or summary_json.get("batch_state") or "unknown")
        for r in live.get("runs", []):
            rm = r.get("metrics") or {}
            episodes.append(
                EpisodeRecord(
                    task=str(r.get("task") or ""),
                    suite=str(r.get("suite") or "default"),
                    seed=_int_or_none(r.get("seed")) or 0,
                    repeat=_int_or_none(r.get("repeat")) or 0,
                    state=str(r.get("state") or "pending"),
                    classification=r.get("classification") or None,
                    steps=_int_or_none(r.get("steps")),
                    max_steps=_int_or_none(r.get("max_steps")),
                    http_attempts=_int_or_none(rm.get("http_attempts")),
                    model_rounds=_int_or_none(rm.get("model_rounds")),
                    tool_calls=_int_or_none(r.get("tool_calls")),
                    total_tokens=_int_or_none(rm.get("total_tokens")),
                    input_tokens=_int_or_none(rm.get("input_tokens")),
                    cached_tokens=_int_or_none(rm.get("cached_tokens")),
                    output_tokens=_int_or_none(rm.get("output_tokens")),
                    reasoning_tokens=_int_or_none(rm.get("reasoning_tokens")),
                    elapsed_s=_float_or_none(r.get("elapsed_s")),
                )
            )

    default_label = f"{model_name} (r{repeats})"
    return RunDataset(
        label=label or default_label,
        run_id=run_dir.name,
        run_dir=run_dir,
        model=str(model_name),
        provider=str(provider),
        harness=harness,
        benchmark=str(benchmark),
        taskset=str(taskset),
        repeats=repeats,
        concurrency=concurrency,
        state=state,
        notes=notes,
        episodes=episodes,
        harness_summary=harness_summary,
        oracle_assisted=oracle_assisted,
    )


def summarize_records(records: list[EpisodeRecord]) -> dict[str, Any]:
    planned = len(records)
    valid_recs = [r for r in records if r.is_valid]
    succ_recs = [r for r in valid_recs if r.is_success]
    invalid_cnt = sum(r.is_invalid for r in records)
    valid = len(valid_recs)
    success = len(succ_recs)

    # Compute per-episode averages primarily over valid completed episodes (fallback to all completed with metrics)
    metric_pool = valid_recs if valid_recs else [r for r in records if r.total_tokens is not None or r.model_rounds is not None]
    sum_total_tokens = sum(r.total_tokens for r in records if r.total_tokens is not None)
    has_any_tokens = any(r.total_tokens is not None for r in records)
    sum_in = sum(r.input_tokens for r in records if r.input_tokens is not None)
    sum_cached = sum(r.cached_tokens for r in records if r.cached_tokens is not None)

    return {
        "planned": planned,
        "valid": valid,
        "success": success,
        "invalid": invalid_cnt,
        "success_rate": (success / valid) if valid else None,
        "total_tokens_sum": sum_total_tokens if has_any_tokens else None,
        "cache_hit_ratio": (sum_cached / sum_in) if sum_in > 0 else None,
        "avg_tokens": _mean([r.total_tokens for r in metric_pool]),
        "avg_input_tokens": _mean([r.input_tokens for r in metric_pool]),
        "avg_cached_tokens": _mean([r.cached_tokens for r in metric_pool]),
        "avg_output_tokens": _mean([r.output_tokens for r in metric_pool]),
        "avg_reasoning_tokens": _mean([r.reasoning_tokens for r in metric_pool]),
        "avg_rounds": _mean([r.model_rounds for r in metric_pool]),
        "avg_http_attempts": _mean([r.http_attempts for r in metric_pool]),
        "avg_steps": _mean([r.steps for r in metric_pool]),
        "avg_succ_steps": _mean([r.steps for r in succ_recs]),
        "avg_elapsed_s": _mean([r.elapsed_s for r in metric_pool]),
    }


def _load_canonical_task_order(ws: Path, datasets: list[RunDataset]) -> list[tuple[str, str]]:
    """Preserve canonical task ordering from configs/tasksets if matched, then append any extra tasks."""
    ordered: OrderedDict[str, str] = OrderedDict()
    for ds in datasets:
        if ds.taskset and ds.taskset != "—":
            ts_file = ws / "configs" / "tasksets" / f"{ds.taskset}.yaml"
            if ts_file.is_file():
                ts_cfg = read_yaml(ts_file)
                for t in ts_cfg.get("tasks") or []:
                    tid = str(t.get("id") or t.get("name") or "")
                    if tid and tid not in ordered:
                        ordered[tid] = str(t.get("suite") or "default")
    # Fallback: check libero/baseline_12 if tasks match
    if not ordered:
        b12 = ws / "configs" / "tasksets" / "libero" / "baseline_12.yaml"
        if b12.is_file():
            b12_tasks = {str(t["id"]): str(t.get("suite") or "default") for t in (read_yaml(b12).get("tasks") or [])}
            seen_tasks = {ep.task for ds in datasets for ep in ds.episodes}
            if seen_tasks and seen_tasks.issubset(set(b12_tasks.keys())):
                for tid, sname in b12_tasks.items():
                    if tid in seen_tasks:
                        ordered[tid] = sname

    for ds in datasets:
        for ep in ds.episodes:
            if ep.task and ep.task not in ordered:
                ordered[ep.task] = ep.suite or "default"
    return list(ordered.items())


def build_comparison(
    datasets: list[RunDataset],
    *,
    ws: Path,
    title: str = "多模型 / 多 Harness 评测结果对比汇总",
    description: str = "",
) -> dict[str, Any]:
    if not datasets:
        raise ValueError("At least one run is required for comparison")

    # Ensure unique labels across columns
    seen_labels: dict[str, int] = {}
    for ds in datasets:
        cnt = seen_labels.get(ds.label, 0) + 1
        seen_labels[ds.label] = cnt
        if cnt > 1:
            ds.label = f"{ds.label} #{cnt}"

    task_order = _load_canonical_task_order(ws, datasets)
    suite_order: list[str] = list(dict.fromkeys(suite for _, suite in task_order))

    overall_by_run = [summarize_records(ds.episodes) for ds in datasets]

    suites_matrix: list[dict[str, Any]] = []
    for sname in suite_order:
        cells = []
        for ds in datasets:
            s_recs = [ep for ep in ds.episodes if (ep.suite or "default") == sname]
            cells.append(summarize_records(s_recs))
        suites_matrix.append({"suite": sname, "runs": cells})

    tasks_matrix: list[dict[str, Any]] = []
    # Pairwise/shared-valid subset: tasks where EVERY compared run has >= 1 valid episode
    shared_valid_tasks: set[str] = set()
    for task_id, sname in task_order:
        cells = []
        max_steps = None
        for ds in datasets:
            t_recs = [ep for ep in ds.episodes if ep.task == task_id]
            for r in t_recs:
                if r.max_steps is not None:
                    max_steps = r.max_steps
            cells.append(summarize_records(t_recs))
        if all(c["valid"] > 0 for c in cells):
            shared_valid_tasks.add(task_id)
        tasks_matrix.append(
            {
                "task": task_id,
                "suite": sname,
                "max_steps": max_steps,
                "shared_valid": task_id in shared_valid_tasks,
                "runs": cells,
            }
        )

    # Shared-task macro accuracy (unweighted mean of task pass rates across tasks valid in ALL runs)
    shared_summary = []
    for idx in range(len(datasets)):
        rates = [
            t["runs"][idx]["success_rate"]
            for t in tasks_matrix
            if t["task"] in shared_valid_tasks and t["runs"][idx]["success_rate"] is not None
        ]
        full_wins = sum(
            1
            for t in tasks_matrix
            if t["task"] in shared_valid_tasks and (t["runs"][idx]["success_rate"] or 0.0) > 0.0
        )
        shared_summary.append(
            {
                "shared_tasks": len(shared_valid_tasks),
                "macro_success_rate": _mean(rates),
                "tasks_any_success": full_wins,
            }
        )

    return {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "title": title,
        "description": description,
        "runs_meta": [
            {
                "label": ds.label,
                "run_id": ds.run_id,
                "run_dir": str(ds.run_dir.relative_to(ws)) if ds.run_dir.is_relative_to(ws) else str(ds.run_dir),
                "model": ds.model,
                "provider": ds.provider,
                "harness": ds.harness,
                "benchmark": ds.benchmark,
                "taskset": ds.taskset,
                "repeats": ds.repeats,
                "concurrency": ds.concurrency,
                "state": ds.state,
                "notes": ds.notes,
                "harness_summary": ds.harness_summary,
                "oracle_assisted": ds.oracle_assisted,
            }
            for ds in datasets
        ],
        "harness_diff": _build_harness_diff(datasets),
        "overall": overall_by_run,
        "shared": shared_summary,
        "suites": suites_matrix,
        "tasks": tasks_matrix,
    }


def _fmt_rate(cell: dict[str, Any], *, bold_win: bool = False) -> str:
    if cell["valid"] == 0:
        if cell["invalid"] > 0:
            return f"invalid ({cell['invalid']})"
        return "—"
    pct = f"{cell['success']}/{cell['valid']} ({cell['success_rate']:.1%})"
    if cell["invalid"] > 0:
        pct += f" [inv:{cell['invalid']}]"
    return f"**{pct}**" if bold_win else pct


def _fmt_task_outcome_short(cell: dict[str, Any]) -> str:
    if cell["valid"] == 0:
        return "⚠️ inv" if cell["invalid"] > 0 else "—"
    rate = cell["success_rate"] or 0.0
    icon = "✅" if rate == 1.0 else ("🟡" if rate > 0.0 else "❌")
    base = f"{icon} {cell['success']}/{cell['valid']} ({rate:.0%})"
    if cell["invalid"] > 0:
        base += "*"
    return base


def _fmt_num(val: float | None, decimals: int = 1, none_str: str = "—") -> str:
    if val is None:
        return none_str
    return f"{val:.{decimals}f}"


def _fmt_tok_float(val: float | None) -> str:
    if val is None:
        return "—"
    return format_tokens(int(round(val)), none_str="—")


def render_comparison_markdown(comp: dict[str, Any]) -> str:
    runs = comp["runs_meta"]
    overall = comp["overall"]
    shared = comp["shared"]
    n_runs = len(runs)

    lines: list[str] = [
        f"# {comp['title']}\n\n",
        f"> 生成时间：`{comp['generated_at']}`\n",
    ]
    if comp.get("description"):
        lines.append(f"> 说明：{comp['description']}\n")
    lines.append("\n")

    # Section 1: Overall Executive Summary
    has_mixed_oracle = any(m.get("oracle_assisted") for m in runs) and any(not m.get("oracle_assisted") for m in runs)
    lines.append("## 1. 全局核心指标总览（Overall Summary）\n\n")
    if has_mixed_oracle:
        lines.append(
            "> ⚠️ **不可混排警示**：本次对比同时包含 `[Step-Oracle-Advance]` / `Oracle-Assisted` 组与标准非 Oracle 组，"
            "二者口径不可比，已禁止将 Oracle 组计入胜出排名。\n\n"
        )
    lines.extend(
        [
            "| 对比组 (Label) | 模型 (Model) | Harness / 协议 | 配置 | 有效成功率 (Valid Acc) | 共同有效任务宏平均 | 单集均 Tokens | 单集输出(含思考) | 缓存命中 | 单集均轮数 | 单集均步数 | 单集均耗时 |\n",
            "|---|---|---|---|---|---|---|---|---:|---:|---:|---:|\n",
        ]
    )
    non_oracle_rates = [o["success_rate"] for m, o in zip(runs, overall, strict=True) if not m.get("oracle_assisted") and o["success_rate"] is not None]
    best_rate = max(non_oracle_rates) if non_oracle_rates else max((o["success_rate"] or -1.0) for o in overall)
    for m, o, sh in zip(runs, overall, shared, strict=True):
        is_best = (
            not (has_mixed_oracle and m.get("oracle_assisted"))
            and o["success_rate"] is not None
            and o["success_rate"] == best_rate
            and n_runs > 1
        )
        acc_str = _fmt_rate(o, bold_win=is_best)
        sh_str = (
            f"{sh['macro_success_rate']:.1%} ({sh['shared_tasks']} tasks)"
            if sh["macro_success_rate"] is not None and sh["shared_tasks"] > 0
            else "—"
        )
        out_str = _fmt_tok_float(o["avg_output_tokens"])
        if o["avg_reasoning_tokens"] is not None:
            out_str += f" ({_fmt_tok_float(o['avg_reasoning_tokens'])})"
        cache_str = f"{o['cache_hit_ratio']:.1%}" if o["cache_hit_ratio"] is not None else "—"
        cfg_str = f"`c{m['concurrency']}×r{m['repeats']}`"
        dur_str = f"{o['avg_elapsed_s'] / 60:.1f}m" if o["avg_elapsed_s"] is not None else "—"
        eff_oracle_txt = str(((m.get("harness_summary") or {}).get("effective") or {}).get("oracle_assisted") or "")
        badge_suffix = ""
        if m.get("oracle_assisted"):
            badge_suffix = f" **{eff_oracle_txt}**" if "[" in eff_oracle_txt else " **[Oracle-Assisted]**"
        harness_col = f"`{m['harness']}`" + badge_suffix
        lines.append(
            f"| **{m['label']}** | `{m['model']}` | {harness_col} | {cfg_str} "
            f"| {acc_str} | {sh_str} | {_fmt_tok_float(o['avg_tokens'])} | {out_str} "
            f"| {cache_str} | {_fmt_num(o['avg_rounds'], 1)} | {_fmt_num(o['avg_steps'], 1)} | {dur_str} |\n"
        )

    lines.append(
        "\n> **口径说明**：\n"
        "> - **有效成功率**：`成功 / (成功 + 任务失败)`，环境或网络异常导致的 `invalid` 不计入分母（单独标注 `[inv:N]`）；\n"
        "> - **共同有效任务宏平均**：仅在所有对比组均至少有 1 次有效结果的任务子集上，先算各组单任务通过率再求等权平均（消除不同 `repeats` 或个别 `invalid` 带来的样本偏置）；\n"
        "> - **单集均值（Avg/Ep）**：有效已完成 Episode 的单次平均 `总 Tokens`（含上下文重复历史输入）、`模型逻辑轮数 (model_rounds)` 与 `仿真步数 (steps)`。\n\n"
    )

    # Section 1.5: Harness Configuration & Effective Runtime Diff Matrix
    harness_diff = comp.get("harness_diff") or []
    if harness_diff and (n_runs > 1 or any(m.get("oracle_assisted") for m in runs)):
        lines.append("## 1.5 Harness 配置与运行态差异矩阵（Harness Diff · Resolved vs Effective）\n\n")
        h_headers = ["平面 (Plane)", "维度 (Field)", "差异"] + [m["label"] for m in runs]
        lines.append("| " + " | ".join(h_headers) + " |\n")
        lines.append("|---" * len(h_headers) + "|\n")
        for row in harness_diff:
            mark = "**DIFF**" if row["differs"] else "="
            vals = []
            for v in row["values"]:
                escaped = v.replace("|", "\\|")
                vals.append(f"**`{escaped}`**" if row["differs"] else f"`{escaped}`")
            lines.append(f"| `{row['plane']}` | `{row['field']}` | {mark} | " + " | ".join(vals) + " |\n")
        lines.append("\n")

    # Section 2: Per-Suite Accuracy & Efficiency Breakdown
    lines.append("## 2. 按任务套件拆解（Suite Breakdown）\n\n")
    s_headers = ["套件 (Suite)"]
    for m in runs:
        s_headers.extend([f"{m['label']} 成功率", f"{m['label']} 均Tokens / 均轮数"])
    lines.append("| " + " | ".join(s_headers) + " |\n")
    lines.append("|---" + "|---" * (len(s_headers) - 1) + "|\n")
    for srow in comp["suites"]:
        cols = [f"`{srow['suite']}`"]
        non_oracle_srs = [
            c["success_rate"]
            for m, c in zip(runs, srow["runs"], strict=True)
            if not (has_mixed_oracle and m.get("oracle_assisted")) and c["success_rate"] is not None
        ]
        max_sr = max(non_oracle_srs) if non_oracle_srs else max((c["success_rate"] or -1.0) for c in srow["runs"])
        for m, c in zip(runs, srow["runs"], strict=True):
            win = (
                not (has_mixed_oracle and m.get("oracle_assisted"))
                and c["success_rate"] is not None
                and c["success_rate"] == max_sr
                and max_sr > 0
                and n_runs > 1
            )
            cols.append(_fmt_rate(c, bold_win=win))
            cols.append(f"{_fmt_tok_float(c['avg_tokens'])} / {_fmt_num(c['avg_rounds'], 1)}r")
        lines.append("| " + " | ".join(cols) + " |\n")
    lines.append("\n")

    # Section 3: Per-Task Head-to-Head Matrix
    lines.append("## 3. 逐任务对齐明细表（Per-Task Head-to-Head）\n\n")
    t_headers = ["任务 (Task)", "套件", "步数上限"]
    for m in runs:
        t_headers.extend(
            [
                f"{m['label']} 结果",
                f"{m['label']} 均Tokens",
                f"{m['label']} 均轮数",
                f"{m['label']} 均步数",
            ]
        )
    lines.append("| " + " | ".join(t_headers) + " |\n")
    align = ["---", "---", "---:"] + ["---", "---:", "---:", "---:"] * n_runs
    lines.append("| " + " | ".join(align) + " |\n")

    for trow in comp["tasks"]:
        cols = [
            f"`{trow['task']}`",
            f"`{trow['suite']}`",
            str(trow["max_steps"]) if trow["max_steps"] is not None else "—",
        ]
        for c in trow["runs"]:
            cols.extend(
                [
                    _fmt_task_outcome_short(c),
                    _fmt_tok_float(c["avg_tokens"]),
                    _fmt_num(c["avg_rounds"], 1),
                    _fmt_num(c["avg_steps"], 0),
                ]
            )
        lines.append("| " + " | ".join(cols) + " |\n")

    lines.append("\n> 图例：`✅` 全部成功 (100%) · `🟡` 部分成功 (0% < rate < 100%) · `❌` 全部失败 (0%) · `⚠️ inv` 无有效结果（含 `*` 表示该任务另有 invalid 尝试被剔除）。\n\n")

    # Section 4: Provenance & Run Directory Metadata
    lines.extend(
        [
            "## 4. 实验批次溯源信息（Run Provenance）\n\n",
            "| 对比组 (Label) | 状态 | 总消耗 Tokens | Provider | Run ID / 目录 | 备注 |\n",
            "|---|---|---:|---|---|---|\n",
        ]
    )
    for m, o in zip(runs, overall, strict=True):
        tot_tok = format_tokens(o["total_tokens_sum"], none_str="—")
        lines.append(
            f"| **{m['label']}** | `{m['state']}` | {tot_tok} | `{m['provider']}` "
            f"| `{m['run_dir']}` | {m['notes'] or '—'} |\n"
        )

    return "".join(lines)


def write_comparison_csv(comp: dict[str, Any], csv_path: Path) -> None:
    runs = comp["runs_meta"]
    slugs = [re.sub(r"[^a-zA-Z0-9]+", "_", m["label"]).strip("_").lower() or f"run{i}" for i, m in enumerate(runs)]
    fieldnames = ["task", "suite", "max_steps", "shared_valid"]
    for slug in slugs:
        fieldnames.extend(
            [
                f"{slug}_valid",
                f"{slug}_success",
                f"{slug}_invalid",
                f"{slug}_success_rate",
                f"{slug}_avg_tokens",
                f"{slug}_avg_output_tokens",
                f"{slug}_avg_rounds",
                f"{slug}_avg_steps",
                f"{slug}_avg_elapsed_s",
            ]
        )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for trow in comp["tasks"]:
            row: dict[str, Any] = {
                "task": trow["task"],
                "suite": trow["suite"],
                "max_steps": trow["max_steps"],
                "shared_valid": trow["shared_valid"],
            }
            for slug, c in zip(slugs, trow["runs"], strict=True):
                row[f"{slug}_valid"] = c["valid"]
                row[f"{slug}_success"] = c["success"]
                row[f"{slug}_invalid"] = c["invalid"]
                row[f"{slug}_success_rate"] = round(c["success_rate"], 4) if c["success_rate"] is not None else None
                row[f"{slug}_avg_tokens"] = round(c["avg_tokens"], 1) if c["avg_tokens"] is not None else None
                row[f"{slug}_avg_output_tokens"] = (
                    round(c["avg_output_tokens"], 1) if c["avg_output_tokens"] is not None else None
                )
                row[f"{slug}_avg_rounds"] = round(c["avg_rounds"], 2) if c["avg_rounds"] is not None else None
                row[f"{slug}_avg_steps"] = round(c["avg_steps"], 1) if c["avg_steps"] is not None else None
                row[f"{slug}_avg_elapsed_s"] = round(c["avg_elapsed_s"], 1) if c["avg_elapsed_s"] is not None else None
            writer.writerow(row)


def render_terminal_summary(comp: dict[str, Any]) -> str:
    runs = comp["runs_meta"]
    overall = comp["overall"]
    shared = comp["shared"]
    lines = [
        f"=== {comp['title']} ({comp['generated_at']}) ===",
        f"{'LABEL':28s} {'MODEL':26s} {'HARNESS':24s} {'VALID ACC':16s} {'SHARED ACC':12s} {'AVG TOK':9s} {'AVG RND':8s} {'AVG STEP':8s}",
        "-" * 138,
    ]
    for m, o, sh in zip(runs, overall, shared, strict=True):
        acc = f"{o['success']}/{o['valid']} ({o['success_rate']:.1%})" if o["valid"] else "—"
        sh_acc = f"{sh['macro_success_rate']:.1%}" if sh["macro_success_rate"] is not None else "—"
        eff_oracle_txt = str(((m.get("harness_summary") or {}).get("effective") or {}).get("oracle_assisted") or "")
        badge = f" {eff_oracle_txt}" if (m.get("oracle_assisted") and "[" in eff_oracle_txt) else (" [Oracle]" if m.get("oracle_assisted") else "")
        harness_txt = m["harness"] + badge
        lines.append(
            f"{m['label'][:27]:28s} {m['model'][:25]:26s} {harness_txt:24s} "
            f"{acc:16s} {sh_acc:12s} {_fmt_tok_float(o['avg_tokens']):9s} "
            f"{_fmt_num(o['avg_rounds'], 1):8s} {_fmt_num(o['avg_steps'], 1):8s}"
        )

    lines.append("")
    col_w = 24
    header = f"{'TASK':22s} {'SUITE':15s}" + "".join(f" | {m['label'][:col_w - 1]:{col_w}s}" for m in runs)
    lines.append(header)
    lines.append("-" * len(header))
    for trow in comp["tasks"]:
        row_str = f"{trow['task'][:21]:22s} {trow['suite'][:14]:15s}"
        for c in trow["runs"]:
            if c["valid"] == 0:
                cell_s = "inv" if c["invalid"] else "—"
            else:
                mark = "PASS" if c["success_rate"] == 1.0 else ("PART" if (c["success_rate"] or 0) > 0 else "FAIL")
                cell_s = f"{mark} {c['success']}/{c['valid']} {_fmt_tok_float(c['avg_tokens'])} {_fmt_num(c['avg_rounds'], 0)}r"
            row_str += f" | {cell_s:{col_w}s}"
        lines.append(row_str)
    return "\n".join(lines)


def load_comparison_spec(spec_path: Path, *, ws: Path) -> tuple[list[RunDataset], dict[str, Any]]:
    cfg = read_yaml(spec_path)
    entries = cfg.get("runs") or []
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Comparison YAML {spec_path} must define a non-empty 'runs' list")

    datasets: list[RunDataset] = []
    for item in entries:
        if isinstance(item, str):
            rpath = resolve_run_path(ws, item)
            datasets.append(load_run_dataset(rpath))
        elif isinstance(item, dict):
            ident = item.get("run") or item.get("id") or item.get("path")
            if not ident:
                raise ValueError(f"Each entry in 'runs' must specify 'run' (got {item!r})")
            rpath = resolve_run_path(ws, str(ident))
            datasets.append(
                load_run_dataset(
                    rpath,
                    label=item.get("label"),
                    harness_override=item.get("harness"),
                    notes=str(item.get("notes") or ""),
                )
            )
        else:
            raise ValueError(f"Invalid run entry {item!r} in {spec_path}")
    return datasets, cfg


def save_comparison_outputs(comp: dict[str, Any], out_md: Path) -> dict[str, str]:
    out_md = out_md.resolve()
    out_md.parent.mkdir(parents=True, exist_ok=True)
    md_text = render_comparison_markdown(comp)
    write_text_atomic(out_md, md_text, fsync=True)

    csv_path = out_md.with_suffix(".csv")
    json_path = out_md.with_suffix(".json")
    write_comparison_csv(comp, csv_path)
    write_json_atomic(json_path, comp)
    return {
        "markdown": str(out_md),
        "csv": str(csv_path),
        "json": str(json_path),
    }
