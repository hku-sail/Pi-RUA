"""Multi-worker concurrent batch preparation, config snapshotting, live logging, and tmux hosting."""

from __future__ import annotations

import hashlib
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import time
import traceback
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from pi_rua.runtime.artifacts.atomic import write_text_atomic

from .config import (
    ResolvedExperiment,
    compute_output_dir,
    file_hash,
    find_workspace_root,
    read_json_strict,
    resolve_interpreter_path,
    resolve_model_credentials,
    resolve_runtime_config_path,
    resolve_traj_tools_python,
    sanitize_model_config,
    verify_packages,
    write_json_atomic,
)
from .log_utils import log_line
from .overlay import (
    OverlayIntegrityError,
    ensure_role_overlay,
    hold_overlay_read_lock,
    resolve_latest_overlay,
    resolve_overlay_root,
    verify_frozen_overlay,
)
from .registry import register_run_path, render_experiments_markdown, render_run_report, set_run_metadata
from .utils import (
    allocate_free_ports,
    format_tokens,
    read_json_optional,
)
from .utils import (
    ensure_free_port as ensure_free_port,
)
from .worker import prepare_worker_dir


def _orch_log(msg: str) -> None:
    log_line("orchestrator", msg)


_TMUX_UNSAFE_RE = re.compile(r"[^A-Za-z0-9_-]+")


def sanitize_tmux_session_name(raw: str, *, max_len: int = 96) -> str:
    """Strictly sanitize a tmux session name, replacing '.', ':', spaces, and special chars with '_'."""
    cleaned = _TMUX_UNSAFE_RE.sub("_", str(raw)).strip("_-")
    if not cleaned:
        cleaned = "session"
    if len(cleaned) <= max_len:
        return cleaned
    suffix = hashlib.sha256(str(raw).encode("utf-8")).hexdigest()[:8]
    prefix_len = max(1, max_len - len(suffix) - 1)
    prefix = cleaned[:prefix_len].rstrip("_-") or "s"
    return f"{prefix}_{suffix}"


def _terminate_process_safely(proc: subprocess.Popen[Any] | None, *, grace_s: float = 3.0) -> None:
    """Terminate a spawned subprocess cleanly, escalating to SIGKILL if it fails to exit within grace_s."""
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        return
    try:
        proc.wait(timeout=max(0.1, float(grace_s)))
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        proc.kill()
    except OSError:
        return
    try:
        proc.wait(timeout=max(0.1, float(grace_s)))
    except subprocess.TimeoutExpired:
        pass


def _partition_units(units: list[dict[str, Any]], concurrency: int) -> list[list[dict[str, Any]]]:
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(concurrency)]
    for idx, unit in enumerate(units):
        buckets[idx % concurrency].append(unit)
    return [b for b in buckets if b]


def _resolve_latest_or_runtime_planner(ws: Path, runtime_cfg: dict[str, Any]) -> str:
    if runtime_cfg.get("use_overlays", True):
        latest = resolve_latest_overlay(resolve_overlay_root(ws, runtime_cfg))
        if latest is not None:
            cand = latest / "planner" / "bin" / "python"
            if cand.exists():
                return str(cand)
    return str(resolve_interpreter_path(ws, runtime_cfg["planner_python"]))


def _resolve_run_planner_python(run_dir: Path, ws: Path) -> str:
    """Resolve the batch-frozen planner Python (NEVER upgrades an overlay-frozen run to LATEST)."""
    exp_doc = read_json_optional(run_dir / "experiment.json")
    man_doc = read_json_optional(run_dir / "manifest.json")
    raw_rt = man_doc.get("runtime")
    rt_doc: dict[str, Any] = raw_rt if isinstance(raw_rt, dict) else {}

    frozen_overlay_dir = rt_doc.get("overlay_dir") or exp_doc.get("overlay_dir")
    frozen_overlay_id = rt_doc.get("overlay_id") or exp_doc.get("overlay_id")
    frozen_raw: str | None = rt_doc.get("planner_python") or exp_doc.get("planner_python")

    if not frozen_raw or not frozen_overlay_dir:
        for wdir in sorted(run_dir.glob("worker_*")):
            wman = read_json_optional(wdir / "manifest.json")
            raw_wrt = wman.get("runtime")
            wrt: dict[str, Any] = raw_wrt if isinstance(raw_wrt, dict) else {}
            if not frozen_overlay_dir and wrt.get("overlay_dir"):
                frozen_overlay_dir = wrt.get("overlay_dir")
            if not frozen_overlay_id and wrt.get("overlay_id"):
                frozen_overlay_id = wrt.get("overlay_id")
            if not frozen_raw and wrt.get("planner_python"):
                frozen_raw = wrt.get("planner_python")

    if frozen_overlay_dir or frozen_overlay_id:
        if not frozen_overlay_dir or not frozen_raw:
            raise OverlayIntegrityError(
                f"Run {run_dir} records frozen overlay_id={frozen_overlay_id!r} "
                f"but is missing overlay_dir or planner_python; refusing to fall back to LATEST."
            )
        frozen_py = resolve_interpreter_path(ws, frozen_raw)
        verify_frozen_overlay(
            frozen_overlay_dir,
            expected_overlay_id=frozen_overlay_id,
            role_pythons={"planner": frozen_py},
        )
        return str(frozen_py)

    if isinstance(frozen_raw, str) and frozen_raw:
        py = resolve_interpreter_path(ws, frozen_raw)
        if py.exists():
            return str(py)
        raise FileNotFoundError(f"Frozen planner_python for run {run_dir} does not exist: {py}")

    runtime = yaml.safe_load(resolve_runtime_config_path(ws).read_text()) or {}
    return _resolve_latest_or_runtime_planner(ws, runtime)


def _probe_git_metadata(ws: Path) -> dict[str, Any]:
    """Best-effort git commit and dirty-state probe for override_manifest.json."""
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ws,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        commit = rev.stdout.strip() if rev.returncode == 0 and rev.stdout.strip() else None
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=ws,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def _write_effective_harness_view(
    output_dir: Path,
    resolved_harness: Any,
    frozen_bundle: Any,
    *,
    workspace_root: Path,
) -> Path:
    """Write lightweight effective_harness.json summary referencing authoritative resolved_harness.json."""
    from pi_rua.runtime.artifacts.assets import RESOLVED_HARNESS_FILENAME

    from .harness import preview_harness_plan

    doc = {
        "schema_version": 1,
        "resolved_harness_file": RESOLVED_HARNESS_FILENAME,
        "harness_sha256": frozen_bundle.harness_sha256,
        "summary": preview_harness_plan(
            resolved_harness,
            workspace_root=workspace_root,
            pre_frozen_bundle=frozen_bundle,
        ),
    }
    target = output_dir / "effective_harness.json"
    write_json_atomic(target, doc)
    return target


def _write_override_manifest(
    resolved: ResolvedExperiment,
    output_dir: Path,
    *,
    resolved_config_sha256: str,
    harness_sha256: str | None,
) -> str:
    """Atomically write override_manifest.json audit ledger and return its SHA-256."""
    ws = resolved.root
    if resolved.inheritance_audit is not None:
        source_recipe = resolved.inheritance_audit.to_source_recipe_dict()
        extends_parent = resolved.inheritance_audit.to_extends_parent_dict()
    else:
        rel = (
            str(resolved.spec_path.relative_to(ws))
            if resolved.spec_path.is_relative_to(ws)
            else str(resolved.spec_path)
        )
        source_recipe = {
            "path": rel,
            "sha256": file_hash(resolved.spec_path) if resolved.spec_path.is_file() else "",
        }
        extends_parent = None

    manifest_doc: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "source_recipe": source_recipe,
        "extends_parent": extends_parent,
        "cli_overrides": (
            resolved.cli_overrides.to_manifest_dict() if resolved.cli_overrides is not None else {}
        ),
        "filter_remaining_audit": resolved.filter_remaining_audit,
        "resolved_config_sha256": resolved_config_sha256,
        "harness_sha256": harness_sha256,
        "git": _probe_git_metadata(ws),
    }
    target = output_dir / "override_manifest.json"
    write_json_atomic(target, manifest_doc)
    return file_hash(target)


def _write_config_snapshots(
    resolved: ResolvedExperiment,
    output_dir: Path,
    ports: list[int],
    evidence: dict[str, Any],
    *,
    runtime_override: dict[str, Any] | None = None,
    benchmark_override: dict[str, Any] | None = None,
) -> str:
    """Copy source YAML files AND emit standalone re-runnable resolved_config.yaml; return its SHA-256."""
    ws = resolved.root
    cfg_dir = output_dir / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    # 1. Exact copies of the user's original YAML files (with comments intact)
    shutil.copyfile(resolved.spec_path, cfg_dir / "experiment.yaml")
    if resolved.inheritance_audit and resolved.inheritance_audit.extends_parent_path:
        parent_cand = Path(resolved.inheritance_audit.extends_parent_path)
        if not parent_cand.is_absolute():
            parent_cand = ws / parent_cand
        if parent_cand.is_file():
            shutil.copyfile(parent_cand, cfg_dir / "experiment_parent.yaml")
    shutil.copyfile(resolve_runtime_config_path(ws), cfg_dir / "runtime.local.yaml")
    shutil.copyfile(ws / "configs" / "benchmarks" / f"{resolved.experiment['benchmark']}.yaml", cfg_dir / "benchmark.yaml")
    taskset_src = ws / "configs" / "tasksets" / f"{resolved.experiment['taskset']}.yaml"
    shutil.copyfile(taskset_src, cfg_dir / "taskset.yaml")
    shutil.copyfile(ws / "configs" / "protocols" / f"{resolved.experiment['protocol']}.yaml", cfg_dir / "protocol.yaml")
    shutil.copyfile(ws / "configs" / "models" / f"{resolved.experiment['model']}.yaml", cfg_dir / "model.yaml")

    # 2. Standalone, self-contained, re-runnable experiment YAML (no extends:/tags_append:, zero secrets)
    safe_model = sanitize_model_config(resolved.model)
    execution_doc: dict[str, Any] = {
        "scheduler": resolved.scheduler,
        "repeats": resolved.repeats,
        "concurrency": resolved.requested_concurrency,
        "gpus": list(resolved.gpus),
        "base_port": resolved.base_port,
        "stop_on_invalid": resolved.stop_on_invalid,
    }
    if resolved.scheduler == "dynamic_worklist":
        execution_doc.update(
            {
                "schedule_order": resolved.schedule_order,
                "max_retries_per_job": resolved.max_retries_per_job,
                "retry_backoff_s": list(resolved.retry_backoff_s),
                "max_consecutive_invalid": resolved.max_consecutive_invalid,
                "max_slot_failures": resolved.max_slot_failures,
            }
        )

    standalone_doc: dict[str, Any] = {
        "name": resolved.experiment["name"],
        "description": resolved.experiment.get("description", ""),
        "benchmark": resolved.experiment["benchmark"],
        "taskset": resolved.experiment["taskset"],
        "protocol": resolved.experiment["protocol"],
        "model": resolved.experiment["model"],
        "execution": execution_doc,
    }
    if resolved.harness_overrides is not None:
        standalone_doc["harness_overrides"] = resolved.harness_overrides
    if resolved.experiment.get("tags"):
        standalone_doc["tags"] = list(resolved.experiment["tags"])
    if isinstance(resolved.experiment.get("dashboard"), dict):
        standalone_doc["dashboard"] = dict(resolved.experiment["dashboard"])
    if resolved.trajectory_store.get("enabled") or "trajectory_store" in resolved.experiment:
        standalone_doc["trajectory_store"] = dict(resolved.trajectory_store)
    if resolved.task_filter is not None:
        standalone_doc["task_filter"] = list(resolved.task_filter)
    if resolved.output_dir_template:
        standalone_doc["output_dir"] = resolved.output_dir_template
    if resolved.output_root:
        standalone_doc["output_root"] = resolved.output_root

    standalone_doc["_frozen_snapshot"] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "source_recipe": (
            str(resolved.spec_path.relative_to(ws))
            if resolved.spec_path.is_relative_to(ws)
            else str(resolved.spec_path)
        ),
        "output_dir": str(output_dir),
        "planned_units": len(resolved.units),
        "planned_episodes": len(resolved.units) * resolved.repeats,
        "effective_concurrency": resolved.concurrency if resolved.scheduler == "dynamic_worklist" else len(ports),
        "initial_worker_ports": ports,
        "runtime": runtime_override if runtime_override is not None else resolved.runtime,
        "benchmark": benchmark_override if benchmark_override is not None else resolved.benchmark,
        "model_sanitized": safe_model,
        "package_evidence": {
            k: v
            for k, v in evidence.items()
            if k
            in (
                "mode",
                "overlay_id",
                "overlay_dir",
                "planner_python",
                "native_python",
                "worker_python",
                "harness_version",
                "harness_source_hash",
                "model_adapter_source_hash",
                "exp_runner_source_hash",
            )
        },
    }
    resolved_cfg_path = output_dir / "resolved_config.yaml"
    rendered_yaml = yaml.safe_dump(standalone_doc, sort_keys=False, allow_unicode=True)
    write_text_atomic(resolved_cfg_path, rendered_yaml, fsync=True)
    return file_hash(resolved_cfg_path)


def prepare_experiment(
    resolved: ResolvedExperiment,
    *,
    output_dir: Path | None = None,
    output_root: Path | None = None,
) -> Path:
    ws = resolved.root
    _orch_log(f"Verifying simulation packages (pi_rua / exp_runner) for '{resolved.experiment['name']}' ...")
    # Hold shared overlay lock across verification, lazy binding, and manifest persistence so
    # clean_overlays() cannot prune an overlay in the window before manifest.json lands on disk.
    with ExitStack() as stack:
        if resolved.runtime.get("use_overlays", True):
            ov_lock_root = (
                Path(str(resolved.runtime["overlay_dir"])).expanduser().resolve().parent
                if resolved.runtime.get("overlay_dir")
                else resolve_overlay_root(ws, resolved.runtime)
            )
            if ov_lock_root.is_dir():
                stack.enter_context(hold_overlay_read_lock(ov_lock_root))

        evidence = verify_packages(ws, resolved.runtime, resolved.benchmark)
        frozen_runtime = dict(resolved.runtime)
        frozen_benchmark = dict(resolved.benchmark)
        if evidence.get("mode") == "thin_overlay":
            ov_dir = Path(str(evidence["overlay_dir"])).resolve()
            ov_id = str(evidence["overlay_id"])
            allow_legacy_base = bool(resolved.runtime.get("overlay_allow_legacy_base", False))
            base_planner = resolve_interpreter_path(ws, resolved.runtime["planner_python"])
            frozen_planner = ensure_role_overlay(
                ov_dir,
                role="planner",
                base_python=base_planner,
                allow_base_residuals=allow_legacy_base,
            )
            frozen_runtime["planner_python"] = str(frozen_planner)
            frozen_runtime["base_planner_python"] = str(base_planner)
            frozen_runtime["overlay_id"] = ov_id
            frozen_runtime["overlay_dir"] = str(ov_dir)
            evidence["planner_python"] = str(frozen_planner)

            is_docker_bench = resolved.benchmark.get("backend") == "docker"
            bench_label = str(resolved.benchmark.get("name") or resolved.benchmark.get("integration") or "native")
            if not is_docker_bench and resolved.benchmark.get("verify_native_harness", True) and resolved.benchmark.get("native_python"):
                base_native = resolve_interpreter_path(ws, resolved.benchmark["native_python"])
                frozen_native = ensure_role_overlay(
                    ov_dir,
                    role="native",
                    base_python=base_native,
                    label=bench_label,
                    allow_base_residuals=allow_legacy_base,
                )
                frozen_benchmark["native_python"] = str(frozen_native)
                frozen_benchmark["base_native_python"] = str(base_native)
                evidence["native_python"] = str(frozen_native)

            if not is_docker_bench and resolved.benchmark.get("verify_native_harness", True) and resolved.benchmark.get("worker_python"):
                base_worker = resolve_interpreter_path(ws, resolved.benchmark["worker_python"])
                if (
                    frozen_benchmark.get("native_python")
                    and frozen_benchmark.get("base_native_python")
                    and os.path.abspath(str(base_worker)) == os.path.abspath(str(frozen_benchmark["base_native_python"]))
                ):
                    frozen_worker = Path(frozen_benchmark["native_python"])
                else:
                    frozen_worker = ensure_role_overlay(
                        ov_dir,
                        role="native",
                        base_python=base_worker,
                        label=f"{bench_label}_worker",
                        allow_base_residuals=allow_legacy_base,
                    )
                frozen_benchmark["worker_python"] = str(frozen_worker)
                frozen_benchmark["base_worker_python"] = str(base_worker)
                evidence["worker_python"] = str(frozen_worker)
            _orch_log(f"Bound batch to immutable Thin Overlay '{ov_id}'")

        bench_name = frozen_benchmark["name"]
        exp_name = resolved.experiment["name"]

        output_dir = compute_output_dir(
            resolved,
            cli_output=output_dir,
            cli_output_root=output_root,
        )

        from .harness import freeze_experiment_harness, resolve_experiment_harness

        # Validate v2 harness BEFORE creating output_dir so invalid recipes never leave orphan runs.
        resolved_harness = resolve_experiment_harness(
            benchmark_cfg=frozen_benchmark,
            protocol_cfg=resolved.protocol,
            model_cfg=resolved.model,
            harness_overrides=resolved.harness_overrides,
        )

        traj_cfg = resolved.trajectory_store or {}
        if traj_cfg.get("enabled") and "atif" in (traj_cfg.get("outputs") or []):
            if resolved.scheduler != "dynamic_worklist":
                raise ValueError(
                    "trajectory_store online ATIF archiving requires execution.scheduler: dynamic_worklist"
                )
            traj_py = resolve_traj_tools_python(ws, frozen_runtime)
            if not traj_py.is_file() or not os.access(traj_py, os.X_OK):
                raise FileNotFoundError(
                    f"trajectory_store is enabled but traj_tools_python is missing or not executable: {traj_py}. "
                    f"Run: bash scripts/setup_traj_tools.sh"
                )

        if resolved.scheduler == "dynamic_worklist":
            from .run_store import AttemptStore, ManifestIntegrityError, query_harness_outcome_contract_version

            if query_harness_outcome_contract_version() < 2:
                raise ManifestIntegrityError(
                    "Installed Harness outcome contract version is < 2; cannot prepare dynamic_worklist run (§4.1)."
                )

        output_dir.mkdir(parents=True, exist_ok=False)

        if resolved.scheduler == "dynamic_worklist":
            from .run_store import AttemptStore

            resolved_config_sha256 = _write_config_snapshots(
                resolved,
                output_dir,
                [],
                evidence,
                runtime_override=frozen_runtime,
                benchmark_override=frozen_benchmark,
            )
            _orch_log(
                f"Saved source YAML copies to {output_dir / 'configs'} and full snapshot to {output_dir / 'resolved_config.yaml'}"
            )

            harness_bundle_path = None
            harness_sha256 = None
            if resolved_harness is not None:
                frozen_bundle, harness_bundle_path = freeze_experiment_harness(
                    resolved_harness,
                    workspace_root=ws,
                    run_dir=output_dir,
                )
                harness_sha256 = frozen_bundle.harness_sha256
                _write_effective_harness_view(
                    output_dir,
                    resolved_harness,
                    frozen_bundle,
                    workspace_root=ws,
                )
                _orch_log(f"Froze Harness v2 bundle ({harness_sha256[:12]}) -> {harness_bundle_path}")

            override_manifest_sha256 = _write_override_manifest(
                resolved,
                output_dir,
                resolved_config_sha256=resolved_config_sha256,
                harness_sha256=harness_sha256,
            )

            worklist_cfg = resolved.to_worklist_config()
            AttemptStore.prepare_dynamic_run(
                run_dir=output_dir,
                exp_name=exp_name,
                description=resolved.experiment.get("description", ""),
                tags=list(resolved.experiment.get("tags", [])),
                runtime_cfg=frozen_runtime,
                benchmark_cfg=frozen_benchmark,
                taskset_cfg=resolved.taskset,
                protocol_cfg=resolved.protocol,
                model_cfg=resolved.model,
                units=resolved.units,
                repeats=resolved.repeats,
                gpus=resolved.gpus,
                base_port=resolved.base_port,
                requested_concurrency=resolved.requested_concurrency,
                worklist_config=worklist_cfg,
                evidence=evidence,
                harness_bundle_path=harness_bundle_path,
                harness_sha256=harness_sha256,
                trajectory_store=traj_cfg if traj_cfg.get("enabled") else None,
                resolved_config_sha256=resolved_config_sha256,
                override_manifest_sha256=override_manifest_sha256,
            )

            tags = resolved.experiment.get("tags") or []
            primary_tag = "official" if "official" in tags else (tags[0] if tags else "official")
            register_run_path(output_dir, root=ws)
            set_run_metadata(
                output_dir.name,
                tag=primary_tag,
                note=resolved.experiment.get("description", ""),
                path=str(output_dir),
                root=ws,
                refresh_markdown=False,
            )
            render_run_report(output_dir, root=ws)
            _orch_log(
                f"Prepared dynamic_worklist run with {worklist_cfg.concurrency} slot(s) "
                f"({len(resolved.units) * resolved.repeats} planned jobs) -> {output_dir}"
            )
            return output_dir

        buckets = _partition_units(resolved.units, resolved.concurrency)
        ports = allocate_free_ports(resolved.base_port, len(buckets))
        if ports and ports[0] != resolved.base_port:
            _orch_log(f"Base port {resolved.base_port} occupied; shifted initial port pool to {ports[0]}..{ports[-1]}")

        resolved_config_sha256 = _write_config_snapshots(
            resolved,
            output_dir,
            ports,
            evidence,
            runtime_override=frozen_runtime,
            benchmark_override=frozen_benchmark,
        )
        _orch_log(f"Saved source YAML copies to {output_dir / 'configs'} and full snapshot to {output_dir / 'resolved_config.yaml'}")

        harness_bundle_path: Path | None = None
        harness_sha256: str | None = None
        if resolved_harness is not None:
            frozen_bundle, harness_bundle_path = freeze_experiment_harness(
                resolved_harness,
                workspace_root=ws,
                run_dir=output_dir,
            )
            harness_sha256 = frozen_bundle.harness_sha256
            _write_effective_harness_view(
                output_dir,
                resolved_harness,
                frozen_bundle,
                workspace_root=ws,
            )
            _orch_log(f"Froze Harness v2 bundle ({harness_sha256[:12]}) -> {harness_bundle_path}")

        _write_override_manifest(
            resolved,
            output_dir,
            resolved_config_sha256=resolved_config_sha256,
            harness_sha256=harness_sha256,
        )

        scratch_base = f"{frozen_runtime.get('scratch_root', '/tmp/robot-gpt-runs')}/{output_dir.name}"

        workers = []
        for idx, (bucket, port) in enumerate(zip(buckets, ports, strict=True)):
            gpu = resolved.gpus[idx % len(resolved.gpus)]
            suffix = bucket[0]["unit_key"] if len(bucket) == 1 else f"{len(bucket)}units"
            wdir = output_dir / f"worker_{idx:02d}_{suffix}"
            prepare_worker_dir(
                worker_dir=wdir,
                runtime_cfg=frozen_runtime,
                benchmark_cfg=frozen_benchmark,
                protocol_cfg=resolved.protocol,
                model_cfg=resolved.model,
                units=bucket,
                repeats=resolved.repeats,
                gpu=gpu,
                port=port,
                scratch_root=scratch_base,
                stop_on_invalid=resolved.stop_on_invalid,
                evidence=evidence,
                harness_bundle_path=harness_bundle_path,
                harness_sha256=harness_sha256,
            )
            workers.append(
                {
                    "index": idx,
                    "directory": str(wdir),
                    "unit_keys": [u["unit_key"] for u in bucket],
                    "port": port,
                    "gpu": gpu,
                }
            )

        safe_model = sanitize_model_config(resolved.model)
        experiment_record = {
            "schema_version": 2,
            "name": exp_name,
            "description": resolved.experiment.get("description", ""),
            "benchmark": bench_name,
            "taskset": resolved.taskset["name"],
            "protocol": resolved.protocol["name"],
            "concurrency": len(workers),
            "repeats": resolved.repeats,
            "planned_episodes": len(resolved.units) * resolved.repeats,
            "workers": workers,
            "model": safe_model,
            "baseline": {
                **resolved.protocol,
                "name": f"{bench_name}-{resolved.protocol['name']}",
                "repeats": resolved.repeats,
                "stop_on_invalid": resolved.stop_on_invalid,
            },
            "tags": resolved.experiment.get("tags", []),
        }
        if frozen_runtime.get("overlay_id"):
            experiment_record["overlay_id"] = frozen_runtime["overlay_id"]
            experiment_record["overlay_dir"] = frozen_runtime.get("overlay_dir")
            experiment_record["planner_python"] = frozen_runtime.get("planner_python")
            if frozen_benchmark.get("native_python"):
                experiment_record["native_python"] = frozen_benchmark["native_python"]
            if frozen_benchmark.get("worker_python"):
                experiment_record["worker_python"] = frozen_benchmark["worker_python"]
        if harness_bundle_path is not None:
            experiment_record["resolved_harness_path"] = str(harness_bundle_path)
            experiment_record["harness_sha256"] = harness_sha256
        write_json_atomic(output_dir / "experiment.json", experiment_record)

        tags = resolved.experiment.get("tags") or []
        primary_tag = "official" if "official" in tags else (tags[0] if tags else "official")
        register_run_path(output_dir, root=ws)
        set_run_metadata(
            output_dir.name,
            tag=primary_tag,
            note=resolved.experiment.get("description", ""),
            path=str(output_dir),
            root=ws,
            refresh_markdown=False,
        )
        render_run_report(output_dir, root=ws)
        _orch_log(
            f"Prepared {len(workers)} worker(s) ({len(resolved.units) * resolved.repeats} planned episodes) -> {output_dir}"
        )
        return output_dir


def _safe_refresh(run_dir: Path, ws: Path) -> dict[str, Any] | None:
    try:
        summary = render_run_report(run_dir, root=ws)
        render_experiments_markdown(root=ws)
        return summary
    except Exception:
        _orch_log("Observer report refresh failed; workers continue.")
        traceback.print_exc()
        return None


def run_prepared_experiment(run_dir: Path, *, root: Path | None = None) -> dict[str, Any]:
    run_dir = Path(run_dir).resolve()
    ws = root or find_workspace_root(run_dir)
    exp = read_json_strict(run_dir / "experiment.json")
    if exp.get("scheduler") == "dynamic_worklist" and exp.get("layout_version") == 2:
        from .slot_runner import run_dynamic_experiment

        return run_dynamic_experiment(run_dir, root=ws, resume_mode=False)

    resolve_model_credentials(exp["model"], offline=False)

    planner_py = _resolve_run_planner_python(run_dir, ws)
    processes: list[subprocess.Popen] = []
    started_mono = time.monotonic()

    _orch_log(
        f"Starting batch '{run_dir.name}' | model={exp['model'].get('model')} | "
        f"workers={len(exp['workers'])} | planned_episodes={exp.get('planned_episodes')}"
    )

    def handle_stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, handle_stop)
    try:
        for worker in exp["workers"]:
            wdir = Path(worker["directory"])
            if not wdir.is_dir():
                wdir = run_dir / Path(worker["directory"]).name
            log_file = (wdir / "runner.log").open("a")
            try:
                proc = subprocess.Popen(
                    [planner_py, "-m", "exp_runner", "run-worker", "--worker-dir", str(wdir)],
                    cwd=ws,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )
            finally:
                log_file.close()
            processes.append(proc)
            _orch_log(f"Spawned {wdir.name} (pid={proc.pid}, port={worker['port']}, gpu={worker['gpu']}) -> {wdir.name}/runner.log")

        write_json_atomic(
            run_dir / "orchestrator.json",
            {"pid": os.getpid(), "worker_pids": [p.pid for p in processes], "started_at": time.time()},
        )
        while any(p.poll() is None for p in processes):
            summary = _safe_refresh(run_dir, ws)
            alive_workers = sum(p.poll() is None for p in processes)
            dash_meta = read_json_optional(run_dir / "dashboard.json")
            dash_hint = f" | dashboard={dash_meta['url']}" if dash_meta.get("url") else ""
            if summary:
                usage = summary.get("usage") or {}
                _orch_log(
                    f"Batch heartbeat | workers_alive={alive_workers}/{len(processes)} | "
                    f"episodes: running={summary['running']}, completed_valid={summary['valid']}/{summary['planned']} "
                    f"(success={summary['success']}, fail={summary['task_failures']}, invalid={summary['invalid']}), "
                    f"pending={summary['pending']} | "
                    f"rounds={usage.get('model_rounds') or 0} (http={usage.get('http_attempts') or 0}) | "
                    f"tokens={format_tokens(usage.get('total_tokens'))} "
                    f"(cached={format_tokens(usage.get('cached_tokens'))}, out={format_tokens(usage.get('output_tokens'))}) | "
                    f"elapsed={time.monotonic() - started_mono:.0f}s{dash_hint}"
                )
            time.sleep(20)
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
        for proc in processes:
            proc.wait()
        codes = [p.returncode for p in processes]
        write_json_atomic(run_dir / "exit_codes.json", codes)
        final_summary = _safe_refresh(run_dir, ws) or read_json_optional(run_dir / "summary.json")
        usage = final_summary.get("usage") or {}
        _orch_log(
            f"Batch FINISHED '{run_dir.name}' in {time.monotonic() - started_mono:.1f}s | "
            f"valid={final_summary.get('valid')}/{final_summary.get('planned')} | "
            f"success={final_summary.get('success')} | "
            f"total_tokens={format_tokens(usage.get('total_tokens'))} | "
            f"report={run_dir / 'RESULTS.md'}"
        )

    return final_summary


def start_dashboard_for_run(
    run_dir: Path,
    *,
    host: str | None = None,
    port: int | None = None,
    use_tmux: bool = True,
    root: Path | None = None,
) -> dict[str, Any]:
    """Start an isolated read-only Web dashboard for run_dir, with port-collision retry fallback."""
    ws = root or find_workspace_root(run_dir)
    runtime = yaml.safe_load(resolve_runtime_config_path(ws).read_text()) or {}
    planner_py = _resolve_latest_or_runtime_planner(ws, runtime)
    bind_host = host or runtime.get("default_dashboard_host", "127.0.0.1")
    if bind_host not in ("127.0.0.1", "::1", "localhost"):
        raise RuntimeError(
            f"Refusing to start auto-launched run viewer on non-loopback host {bind_host!r} without --auth. "
            "Use 127.0.0.1/::1/localhost or start './exp viewer --host ... --auth' manually."
        )
    base_port = int(port if port is not None else runtime.get("default_dashboard_port", 8765))
    log_path = run_dir / "dashboard.log"
    tmux_bin = shutil.which("tmux") if use_tmux else None
    display_host = f"[{bind_host}]" if ":" in bind_host and not bind_host.startswith("[") else bind_host
    viewer_src = ws / "tools" / "viewer"
    traj_src = ws / "tools" / "traj_store"
    extra_pp = ":".join(str(p) for p in (viewer_src, traj_src) if p.is_dir())

    tried_ports: set[int] = set()
    info: dict[str, Any] = {}
    for _ in range(5):
        chosen_port = allocate_free_ports(base_port, 1, host=bind_host, exclude=tried_ports)[0]
        tried_ports.add(chosen_port)
        url = f"http://{display_host}:{chosen_port}"
        proc: subprocess.Popen[Any] | None = None

        if tmux_bin:
            socket_name = runtime.get("tmux_socket", "robot-exp")
            session_name = sanitize_tmux_session_name(f"dash_{run_dir.name}", max_len=48)
            subprocess.run([tmux_bin, "-L", socket_name, "kill-session", "-t", session_name], capture_output=True, check=False)
            pp_prefix = f'PYTHONPATH={shlex.quote(extra_pp)}${{PYTHONPATH:+:"$PYTHONPATH"}} ' if extra_pp else ""
            cmd = (
                f"cd {shlex.quote(str(ws))} && {pp_prefix}exec {shlex.quote(planner_py)} -m viewer "
                f"--run-dir {shlex.quote(str(run_dir))} --host {shlex.quote(bind_host)} --port {chosen_port} >> {shlex.quote(str(log_path))} 2>&1"
            )
            subprocess.run(
                [tmux_bin, "-L", socket_name, "new-session", "-d", "-s", session_name, "bash", "-lc", cmd],
                check=True,
            )
            info = {
                "url": url,
                "host": bind_host,
                "port": chosen_port,
                "mode": "tmux",
                "tmux_socket": socket_name,
                "tmux_session": session_name,
                "log": str(log_path),
                "stop_cmd": f"tmux -L {socket_name} kill-session -t {session_name}",
            }
        else:
            log_fh = log_path.open("a")
            proc_env = os.environ.copy()
            if extra_pp:
                existing_pp = proc_env.get("PYTHONPATH", "")
                proc_env["PYTHONPATH"] = f"{extra_pp}:{existing_pp}" if existing_pp else extra_pp
            try:
                proc = subprocess.Popen(
                    [
                        planner_py,
                        "-m",
                        "viewer",
                        "--run-dir",
                        str(run_dir),
                        "--host",
                        bind_host,
                        "--port",
                        str(chosen_port),
                    ],
                    cwd=ws,
                    env=proc_env,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )
            finally:
                log_fh.close()
            info = {
                "url": url,
                "host": bind_host,
                "port": chosen_port,
                "mode": "process",
                "pid": proc.pid,
                "log": str(log_path),
                "stop_cmd": f"kill {proc.pid}",
            }

        listening = False
        try:
            for _ in range(15):
                try:
                    with socket.create_connection((bind_host, chosen_port), timeout=0.1):
                        listening = True
                        break
                except OSError:
                    pass
                time.sleep(0.1)
        except BaseException:
            _terminate_process_safely(proc, grace_s=3.0)
            raise
        if listening:
            if chosen_port != base_port:
                _orch_log(f"Port {base_port} was in use; Dashboard bound to fallback port {chosen_port} ({url})")
            else:
                _orch_log(f"Live Dashboard listening at {url}")
            break
        _terminate_process_safely(proc, grace_s=3.0)
        base_port = chosen_port + 1

    write_json_atomic(run_dir / "dashboard.json", info)
    return info


def launch_in_tmux(run_dir: Path, *, root: Path | None = None) -> dict[str, str]:
    ws = root or find_workspace_root(run_dir)
    tmux_bin = shutil.which("tmux")
    if not tmux_bin:
        raise RuntimeError("tmux is not installed; run without --bg")
    runtime = yaml.safe_load(resolve_runtime_config_path(ws).read_text()) or {}
    socket_name = runtime.get("tmux_socket", "robot-exp")
    planner_py = _resolve_run_planner_python(run_dir, ws)
    session_name = sanitize_tmux_session_name(run_dir.name, max_len=48)
    log_path = run_dir / "background.log"

    cmd = (
        f"cd {shlex.quote(str(ws))} && exec {shlex.quote(planner_py)} -m exp_runner run-prepared "
        f"--run-dir {shlex.quote(str(run_dir))} >> {shlex.quote(str(log_path))} 2>&1"
    )
    subprocess.run(
        [tmux_bin, "-L", socket_name, "new-session", "-d", "-s", session_name, "bash", "-lc", cmd],
        check=True,
    )
    info = {
        "tmux_socket": socket_name,
        "tmux_session": session_name,
        "run_dir": str(run_dir),
        "log": str(log_path),
        "tail_cmd": f"./exp logs {run_dir.name} -f",
        "inspect_cmd": f"tmux -L {socket_name} ls",
    }
    write_json_atomic(run_dir / "tmux_host.json", info)
    return info


def resume_in_tmux(
    run_dir: Path,
    *,
    root: Path | None = None,
    extra_args: list[str] | None = None,
) -> dict[str, str]:
    """Launch `./exp resume` for a dynamic_worklist run inside a background tmux session without killing live owners."""
    from uuid import uuid4

    ws = root or find_workspace_root(run_dir)
    tmux_bin = shutil.which("tmux")
    if not tmux_bin:
        raise RuntimeError("tmux is not installed; run without --bg")
    runtime = yaml.safe_load(resolve_runtime_config_path(ws).read_text()) or {}
    socket_name = runtime.get("tmux_socket", "robot-exp")
    planner_py = _resolve_run_planner_python(run_dir, ws)
    # Never kill an existing tmux session: use a unique session name so RunOwner's flock
    # cleanly rejects concurrent resume attempts without disturbing a live coordinator (§5.1).
    session_name = sanitize_tmux_session_name(f"res_{run_dir.name}_{uuid4().hex[:6]}", max_len=48)
    log_path = run_dir / "background.log"
    extra_str = " ".join(shlex.quote(a) for a in (extra_args or []))
    cmd = (
        f"cd {shlex.quote(str(ws))} && exec {shlex.quote(planner_py)} -m exp_runner resume "
        f"{shlex.quote(str(run_dir))} {extra_str} >> {shlex.quote(str(log_path))} 2>&1"
    )
    subprocess.run(
        [tmux_bin, "-L", socket_name, "new-session", "-d", "-s", session_name, "bash", "-lc", cmd],
        check=True,
    )
    info = {
        "tmux_socket": socket_name,
        "tmux_session": session_name,
        "run_dir": str(run_dir),
        "log": str(log_path),
        "tail_cmd": f"./exp logs {run_dir.name} -f",
        "inspect_cmd": f"tmux -L {socket_name} ls",
    }
    write_json_atomic(run_dir / "tmux_host.json", info)
    return info
