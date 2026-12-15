"""Single-worker serial execution with frozen manifests, live progress logging, and archiving."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .config import (
    build_episode_command,
    digest,
    file_hash,
    find_workspace_root,
    load_env_file_vars,
    read_json_strict,
    resolve_interpreter_path,
    resolve_model_credentials,
    sanitize_model_config,
    write_json_atomic,
)
from .fs_lock import ByteFsAdvisoryLock, LockOptions
from .log_utils import log_line
from .metrics import summarize_attempts
from .slot_runner.cleanup import send_pgid_signal_safe
from .utils import (
    JsonLines,
    build_no_proxy,
    clean_env,
    ensure_free_port,
    filter_clean_env_vars,
    format_tokens,
    process_identity,
)
from .worklist.models import next_attempt_id, parse_attempt_number

logger = logging.getLogger(__name__)


class _WorkerSigtermInterrupt(BaseException):
    """Controlled interruption raised when legacy worker receives SIGTERM."""


def _log(worker_tag: str, msg: str) -> None:
    log_line(worker_tag, msg)


def _read_live_session_stats(local_scratch: Path) -> dict[str, Any]:
    """Read live token, round, tool-call, and native step progress from active scratch directory."""
    sessions = sorted((local_scratch / "runs").glob("*")) if (local_scratch / "runs").is_dir() else []
    sessions = [p for p in sessions if p.is_dir()]
    if not sessions:
        return {
            "has_session": False,
            "rounds": 0,
            "http_attempts": 0,
            "in_progress": 0,
            "total_tokens": None,
            "cached_tokens": None,
            "output_tokens": None,
            "tool_calls": 0,
            "steps": None,
        }

    session = sessions[-1]
    events = []
    ledger_file = session / "model_metrics.jsonl"
    if ledger_file.is_file():
        jl = JsonLines(ledger_file)
        jl.refresh()
        events = jl.records
    m = summarize_attempts(events)

    tool_calls = 0
    steps = None
    traj_file = session / "trajectory.jsonl"
    if traj_file.is_file():
        tjl = JsonLines(traj_file)
        tjl.refresh()
        for ev in tjl.records:
            if ev.get("type") == "ToolExecution" and ev.get("phase") == "started":
                tool_calls += 1
            elif ev.get("type") == "ToolResult" and isinstance(ev.get("output"), dict):
                ns = (ev["output"].get("state") or {}).get("native_steps")
                if ns is not None:
                    steps = ns
    outcome_file = session / "native_outcome.json"
    if outcome_file.is_file():
        try:
            ns = json.loads(outcome_file.read_text()).get("native_steps")
            if ns is not None:
                steps = ns
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            logger.debug("Skipping unreadable native_outcome.json %s: %s", outcome_file, exc)

    return {
        "has_session": True,
        "rounds": m.get("model_rounds") or 0,
        "http_attempts": m.get("http_attempts") or 0,
        "in_progress": m.get("in_progress_exchanges") or 0,
        "total_tokens": m.get("total_tokens"),
        "input_tokens": m.get("input_tokens"),
        "cached_tokens": m.get("cached_tokens"),
        "output_tokens": m.get("output_tokens"),
        "tool_calls": tool_calls,
        "steps": steps,
    }


def classify_result(record: dict[str, Any]) -> str:
    if (
        record.get("accepted") is True
        and type(record.get("task_success")) is bool
        and not record.get("error")
        and record.get("failure_category") not in ("provider_transport", "agent_error")
    ):
        return "success" if record["task_success"] else "task_failure"
    return "invalid"


def jobs_for_units(units: list[dict[str, Any]], repeats: int) -> list[dict[str, Any]]:
    return [
        {
            "id": f"{u['unit_key']}_repeat{r:02d}",
            "task": u["unit_key"],
            "raw_task_id": u["id"],
            "suite": u.get("suite", "default"),
            "seed": u.get("seed", 0),
            "repeat": r,
        }
        for r in range(repeats)
        for u in units
    ]


def prepare_worker_dir(
    *,
    worker_dir: Path,
    runtime_cfg: dict[str, Any],
    benchmark_cfg: dict[str, Any],
    protocol_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    units: list[dict[str, Any]],
    repeats: int,
    gpu: int,
    port: int,
    scratch_root: str,
    stop_on_invalid: bool,
    evidence: dict[str, Any],
    harness_bundle_path: Path | None = None,
    harness_sha256: str | None = None,
) -> dict[str, Any]:
    worker_dir = worker_dir.resolve()
    worker_dir.mkdir(parents=True, exist_ok=False)

    frozen_units: list[dict[str, Any]] = []
    for u in units:
        copy_u = dict(u)
        if u.get("task_dir"):
            target = worker_dir / "frozen_tasks" / u["unit_key"]
            target.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(u["task_dir"]) / "task.md", target / "task.md")
            copy_u["task_dir"] = str(target)
        frozen_units.append(copy_u)

    safe_model = sanitize_model_config(model_cfg)
    baseline_view = {
        **protocol_cfg,
        "name": f"{benchmark_cfg['name']}-{protocol_cfg['name']}",
        "repeats": repeats,
        "stop_on_invalid": stop_on_invalid,
    }
    worker_runtime = {**runtime_cfg, "gpu": gpu, "port": port, "scratch_root": scratch_root}
    jobs = jobs_for_units(frozen_units, repeats)
    dashboard_tasks = [{**u, "id": u["unit_key"]} for u in frozen_units]
    manifest = {
        "schema_version": 2,
        "benchmark": benchmark_cfg,
        "baseline": baseline_view,
        "protocol": protocol_cfg,
        "model": safe_model,
        "runtime": worker_runtime,
        "runtime_evidence": evidence,
        "tasks": dashboard_tasks,
        "units": frozen_units,
        "jobs": jobs,
    }
    if harness_bundle_path is not None:
        manifest["harness_bundle_path"] = str(Path(harness_bundle_path).resolve())
        manifest["harness_sha256"] = harness_sha256
    manifest["fingerprint"] = digest({k: v for k, v in manifest.items() if k != "fingerprint"})
    write_json_atomic(worker_dir / "manifest.json", manifest)
    write_json_atomic(
        worker_dir / "live_index.json",
        {
            "state": "prepared",
            "heartbeat": time.time(),
            "pid": os.getpid(),
            "jobs": {j["id"]: {"state": "pending", "attempts": []} for j in jobs},
        },
    )
    return manifest


_ATTEMPT_DIR_RE = re.compile(r"^attempt_(\d+)$")


def _list_attempt_dirs_ordered(task_root: Path) -> list[Path]:
    if not task_root.is_dir():
        return []
    dirs = [p for p in task_root.iterdir() if p.is_dir() and _ATTEMPT_DIR_RE.match(p.name)]
    return sorted(dirs, key=lambda p: (parse_attempt_number(p.name), p.name))


def _allocate_next_attempt_dir(task_root: Path) -> Path:
    """Allocate a strictly monotonic attempt directory using ``next_attempt_id``."""
    existing_ids = [p.name for p in _list_attempt_dirs_ordered(task_root)]
    attempt = task_root / next_attempt_id(existing_ids)
    attempt.mkdir()
    return attempt


def _verify_worker_frozen_assets(
    worker_dir: Path,
    ws: Path,
    manifest: dict[str, Any],
) -> tuple[Path | None, Any]:
    runtime_cfg = manifest["runtime"]
    benchmark_cfg = manifest["benchmark"]
    protocol_cfg = manifest["protocol"]

    for u in manifest["units"]:
        if u.get("task_dir") and u.get("task_sha256"):
            if file_hash(Path(u["task_dir"]) / "task.md") != u["task_sha256"]:
                raise ValueError(f"Frozen task.md drift detected in {u['unit_key']}")

    if runtime_cfg.get("overlay_dir") or runtime_cfg.get("overlay_id"):
        from .overlay import OverlayIntegrityError, verify_frozen_overlay

        if not runtime_cfg.get("overlay_dir") or not runtime_cfg.get("planner_python"):
            raise OverlayIntegrityError("Frozen worker manifest is missing overlay_dir or planner_python")
        role_pythons: dict[str, Path] = {
            "planner": resolve_interpreter_path(ws, runtime_cfg["planner_python"]),
        }
        if benchmark_cfg.get("backend") != "docker" and benchmark_cfg.get("verify_native_harness", True):
            if benchmark_cfg.get("native_python"):
                role_pythons["native"] = resolve_interpreter_path(ws, benchmark_cfg["native_python"])
            if benchmark_cfg.get("worker_python"):
                role_pythons["worker"] = resolve_interpreter_path(ws, benchmark_cfg["worker_python"])
        verify_frozen_overlay(
            runtime_cfg["overlay_dir"],
            expected_overlay_id=runtime_cfg.get("overlay_id"),
            role_pythons=role_pythons,
        )

    from pi_rua.runtime.artifacts.assets import RESOLVED_HARNESS_FILENAME

    from .harness import is_v2_protocol, verify_experiment_harness

    if not (manifest.get("harness_bundle_path") or is_v2_protocol(protocol_cfg)):
        return None, None

    raw_bp = manifest.get("harness_bundle_path")
    if not raw_bp:
        raise ValueError(
            f"schema_version: 2 worker manifest is missing harness_bundle_path: {worker_dir / 'manifest.json'}"
        )
    harness_bundle_path = Path(raw_bp)
    if not harness_bundle_path.is_file():
        relocated = worker_dir.parent / RESOLVED_HARNESS_FILENAME
        if relocated.is_file():
            harness_bundle_path = relocated
    verified_bundle = verify_experiment_harness(harness_bundle_path)
    if manifest.get("harness_sha256") and verified_bundle.harness_sha256 != manifest["harness_sha256"]:
        raise ValueError(
            f"Frozen harness bundle drift detected: manifest={manifest['harness_sha256']!r}, "
            f"bundle={verified_bundle.harness_sha256!r}"
        )
    return harness_bundle_path, verified_bundle


def _build_worker_env(
    runtime_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    api_key: str,
) -> dict[str, str]:
    env = clean_env()
    for k, v in filter_clean_env_vars(load_env_file_vars(model_cfg.get("env_file"))).items():
        env.setdefault(k, v)
    for k, v in (model_cfg.get("provider_env") or {}).items():
        env.setdefault(str(k), str(v))
    if runtime_cfg.get("provider_proxy"):
        px = runtime_cfg["provider_proxy"]
        existing_no_px = ",".join(v for v in (env.get("NO_PROXY"), env.get("no_proxy")) if v) or None
        no_px = build_no_proxy(existing_no_px, runtime_cfg=runtime_cfg)
        env.update(
            HTTP_PROXY=px,
            HTTPS_PROXY=px,
            http_proxy=px,
            https_proxy=px,
            NO_PROXY=no_px,
            no_proxy=no_px,
        )
    env["PI_RUA_API_KEY"] = api_key
    return env


def _publish_worker_live_index(worker_dir: Path, manifest: dict[str, Any], state: str = "running") -> None:
    jobs_map = {}
    for job in manifest["jobs"]:
        versions = _list_attempt_dirs_ordered(worker_dir / "episodes" / job["id"])
        entries = []
        for v in versions:
            rec = read_json_strict(v / "status.json")
            art_root = v / "artifacts" if rec.get("archived") else Path(rec["scratch"])
            rec.update(
                attempt_id=v.name,
                session_paths=[str(p) for p in (art_root / "runs").glob("*") if p.is_dir()],
            )
            entries.append(rec)
        jobs_map[job["id"]] = {"state": entries[-1]["state"] if entries else "pending", "attempts": entries}
    write_json_atomic(
        worker_dir / "live_index.json",
        {"state": state, "heartbeat": time.time(), "pid": os.getpid(), "jobs": jobs_map},
    )


def _terminate_child_pgid_safely(process: subprocess.Popen[Any] | None, *, grace_s: float = 45.0) -> None:
    if process is None or process.poll() is not None:
        return
    term_res = send_pgid_signal_safe(process.pid, signal.SIGTERM)
    if term_res == "refused_protected":
        logger.warning("Refused to signal protected pgid=%s during worker interruption", process.pid)
        return
    try:
        process.wait(timeout=grace_s)
        return
    except subprocess.TimeoutExpired:
        pass
    kill_res = send_pgid_signal_safe(process.pid, signal.SIGKILL)
    if kill_res != "refused_protected":
        try:
            process.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            pass


@contextmanager
def _install_sigterm_handler():
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        raise _WorkerSigtermInterrupt("SIGTERM")

    previous = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _poll_worker_process(
    *,
    process: subprocess.Popen[Any],
    args: list[str],
    local: Path,
    attempt: Path,
    status: dict[str, Any],
    job_id: str,
    job_idx: int,
    total_jobs: int,
    max_steps: Any,
    wtag: str,
    started: float,
    timeout_budget: int,
    publish_fn: Callable[[str], None],
) -> int:
    announced_collection = False
    last_logged_sig: tuple[Any, ...] | None = None
    last_log_time = started
    deadline = time.monotonic() + timeout_budget + 1200

    while process.poll() is None:
        now_mono = time.monotonic()
        status["heartbeat"] = time.time()
        if list(local.glob("runs/*/trajectory.jsonl")):
            status["state"] = "running"
            deploy_s = status.setdefault("deployment_s", now_mono - started)
            if not announced_collection:
                announced_collection = True
                _log(
                    wtag,
                    f"[{job_idx}/{total_jobs}] Environment ready in {deploy_s:.1f}s -> "
                    f"Rollout collection STARTED for '{job_id}' (budget={max_steps} steps)",
                )

        if announced_collection:
            live_stats = _read_live_session_stats(local)
            sig = (live_stats["rounds"], live_stats["tool_calls"], live_stats["steps"])
            if (sig != last_logged_sig and live_stats["rounds"] > 0) or (now_mono - last_log_time >= 30.0):
                last_logged_sig = sig
                last_log_time = now_mono
                elapsed_now = now_mono - started
                steps_disp = f"{live_stats['steps'] if live_stats['steps'] is not None else 0}/{max_steps}"
                gen_flag = " [waiting LLM...]" if live_stats["in_progress"] > 0 else ""
                _log(
                    wtag,
                    f"[{job_idx}/{total_jobs}] Progress '{job_id}' | "
                    f"steps={steps_disp} | rounds={live_stats['rounds']} (http={live_stats['http_attempts']}) | "
                    f"tools={live_stats['tool_calls']} | "
                    f"tokens={format_tokens(live_stats['total_tokens'])} "
                    f"(cached={format_tokens(live_stats['cached_tokens'])}, out={format_tokens(live_stats['output_tokens'])}) | "
                    f"elapsed={elapsed_now:.0f}s{gen_flag}",
                )
        elif now_mono - last_log_time >= 20.0:
            last_log_time = now_mono
            _log(
                wtag,
                f"[{job_idx}/{total_jobs}] Still initializing simulator environment for '{job_id}' ({now_mono - started:.0f}s) ...",
            )

        write_json_atomic(attempt / "status.json", status)
        publish_fn("running")
        remaining = deadline - now_mono
        if remaining <= 0:
            raise subprocess.TimeoutExpired(args, timeout_budget + 1200)
        try:
            process.wait(timeout=min(1.0, remaining))
        except subprocess.TimeoutExpired:
            continue
    return int(process.returncode)


def _archive_worker_attempt(
    *,
    worker_dir: Path,
    attempt: Path,
    local: Path,
    job_id: str,
    job_idx: int,
    total_jobs: int,
    wtag: str,
    started: float,
    status: dict[str, Any],
    publish_fn: Callable[[str], None],
) -> dict[str, Any]:
    status["elapsed_s"] = time.monotonic() - started
    final_stats = _read_live_session_stats(local)
    results = sorted(local.glob("runs/*/result.json"))
    if len(results) == 1:
        try:
            native = read_json_strict(results[0])
            status.update(native_result=native, classification=classify_result(native))
        except (ValueError, OSError) as error:
            status.update(classification="invalid", result_error=str(error))
    else:
        status["classification"] = "invalid"
        status["result_error"] = f"Expected one result.json; found {len(results)}"

    final_state = status["state"]
    status["state"] = "archiving"
    write_json_atomic(attempt / "status.json", status)
    publish_fn("running")
    _log(wtag, f"[{job_idx}/{total_jobs}] Archiving artifacts for '{job_id}' -> {attempt.relative_to(worker_dir)}/artifacts ...")
    archive_start = time.monotonic()
    try:
        shutil.copytree(local, attempt / "artifacts")
        status["archived"] = True
    except OSError as error:
        status.update(archived=False, archive_error=str(error))
    status.update(
        state=final_state,
        archive_s=time.monotonic() - archive_start,
        heartbeat=time.time(),
    )
    write_json_atomic(attempt / "status.json", status)
    publish_fn("running")
    if status.get("archived"):
        shutil.rmtree(local, ignore_errors=True)
    return final_stats


def _execute_unit_attempt(
    *,
    ws: Path,
    worker_dir: Path,
    manifest: dict[str, Any],
    model_cfg: dict[str, Any],
    env: dict[str, str],
    job: dict[str, Any],
    unit: dict[str, Any],
    job_idx: int,
    total_jobs: int,
    wtag: str,
    scratch_root: Path,
    timeout_budget: int,
    harness_bundle_path: Path | None,
    verified_bundle: Any,
    publish_fn: Callable[[str], None],
) -> dict[str, Any] | None:
    runtime_cfg = manifest["runtime"]
    benchmark_cfg = manifest["benchmark"]
    protocol_cfg = manifest["protocol"]

    task_root = worker_dir / "episodes" / job["id"]
    task_root.mkdir(parents=True, exist_ok=True)
    previous = _list_attempt_dirs_ordered(task_root)
    if previous:
        last = read_json_strict(previous[-1] / "status.json")
        if last.get("state") == "completed":
            _log(wtag, f"[{job_idx}/{total_jobs}] Skipping already completed job {job['id']} ({last.get('classification')})")
            return None
        if (
            last.get("pid")
            and last.get("process_identity")
            and process_identity(last["pid"]) == last["process_identity"]
        ):
            raise RuntimeError("Previous episode process is still alive; stop it before resuming")

    preferred_port = int(runtime_cfg["port"])
    active_port = ensure_free_port(preferred_port)
    if active_port != preferred_port:
        _log(wtag, f"Port {preferred_port} busy; automatically switched to fallback free port {active_port}")

    attempt = _allocate_next_attempt_dir(task_root)
    scratch_root.mkdir(parents=True, exist_ok=True)
    local = Path(tempfile.mkdtemp(prefix=job["id"] + "-", dir=scratch_root))
    max_steps = unit.get("max_steps") or "?"
    args = build_episode_command(
        root=ws,
        runtime_cfg=runtime_cfg,
        benchmark_cfg=benchmark_cfg,
        protocol_cfg=protocol_cfg,
        model_cfg=model_cfg,
        unit=unit,
        gpu=int(runtime_cfg["gpu"]),
        port=active_port,
        output_runs_dir=local / "runs",
        harness_bundle_path=harness_bundle_path,
        verified_bundle=verified_bundle,
    )
    write_json_atomic(attempt / "command.json", args)
    status: dict[str, Any] = {
        "state": "deploying",
        "port": active_port,
        "scratch": str(local),
        "started_at": time.time(),
        "heartbeat": time.time(),
    }
    write_json_atomic(attempt / "status.json", status)
    publish_fn("running")

    _log(
        wtag,
        f"[{job_idx}/{total_jobs}] Initializing simulator environment for '{job['id']}' "
        f"(seed={job.get('seed', 0)}, repeat={job['repeat']}, port={active_port}, scratch={local.name}) ...",
    )

    attempt_env = {
        **env,
        "ROBOT_EXP_RUN_ID": worker_dir.name,
        "ROBOT_EXP_JOB_ID": job["id"],
        "ROBOT_EXP_ATTEMPT_ID": attempt.name,
        "PI_RUA_RUN_ID": worker_dir.name,
        "PI_RUA_JOB_ID": job["id"],
        "PI_RUA_ATTEMPT_ID": attempt.name,
    }
    started = time.monotonic()
    process: subprocess.Popen[Any] | None = None
    final_stats: dict[str, Any] = {}

    try:
        with (local / "launcher.log").open("w") as log:
            process = subprocess.Popen(
                args,
                cwd=local,
                env=attempt_env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            status.update(pid=process.pid, process_identity=process_identity(process.pid))
            write_json_atomic(attempt / "status.json", status)
            code = _poll_worker_process(
                process=process,
                args=args,
                local=local,
                attempt=attempt,
                status=status,
                job_id=job["id"],
                job_idx=job_idx,
                total_jobs=total_jobs,
                max_steps=max_steps,
                wtag=wtag,
                started=started,
                timeout_budget=timeout_budget,
                publish_fn=publish_fn,
            )
        status.update(state="completed", exit_code=code)
    except (KeyboardInterrupt, _WorkerSigtermInterrupt, subprocess.TimeoutExpired) as error:
        err_name = "SIGTERM" if isinstance(error, _WorkerSigtermInterrupt) else type(error).__name__
        status.update(state="interrupted", error=err_name)
        _log(wtag, f"[{job_idx}/{total_jobs}] Episode '{job['id']}' INTERRUPTED ({err_name}); terminating child process group...")
        _terminate_child_pgid_safely(process)
        if isinstance(error, KeyboardInterrupt):
            raise
    except Exception as error:
        status.update(state="completed", error=f"{type(error).__name__}: {error}")
    finally:
        final_stats = _archive_worker_attempt(
            worker_dir=worker_dir,
            attempt=attempt,
            local=local,
            job_id=job["id"],
            job_idx=job_idx,
            total_jobs=total_jobs,
            wtag=wtag,
            started=started,
            status=status,
            publish_fn=publish_fn,
        )

    verdict = (status.get("classification") or "unknown").upper()
    err_suffix = (
        f" | error={status.get('error') or status.get('result_error')}"
        if status.get("error") or status.get("result_error")
        else ""
    )
    _log(
        wtag,
        f"[{job_idx}/{total_jobs}] Episode FINISHED '{job['id']}' => {verdict} | "
        f"steps={final_stats.get('steps')}/{max_steps} | rounds={final_stats.get('rounds')} | "
        f"tokens={format_tokens(final_stats.get('total_tokens'))} "
        f"(cached={format_tokens(final_stats.get('cached_tokens'))}, out={format_tokens(final_stats.get('output_tokens'))}) | "
        f"elapsed={status['elapsed_s']:.1f}s (archive={status.get('archive_s', 0):.1f}s){err_suffix}",
    )
    return status


def _finalize_worker_state(worker_dir: Path, scratch_root: Path, wtag: str, state: str, publish_fn: Callable[[str], None]) -> dict[str, Any]:
    publish_fn(state)
    try:
        if scratch_root.is_dir() and not any(scratch_root.iterdir()):
            scratch_root.rmdir()
    except OSError:
        pass
    _log(wtag, f"Worker {state}.")
    return {"worker_dir": str(worker_dir), "state": state}


def run_prepared_worker(worker_dir: Path, *, root: Path | None = None) -> dict[str, Any]:
    ws = root or find_workspace_root(worker_dir)
    worker_dir = worker_dir.resolve()
    wtag = worker_dir.name
    manifest = read_json_strict(worker_dir / "manifest.json")
    runtime_cfg = manifest["runtime"]
    benchmark_cfg = manifest["benchmark"]
    protocol_cfg = manifest["protocol"]
    baseline_cfg = manifest["baseline"]
    units_by_key = {u["unit_key"]: u for u in manifest["units"]}

    harness_bundle_path, verified_bundle = _verify_worker_frozen_assets(worker_dir, ws, manifest)
    url, api_key = resolve_model_credentials(manifest["model"], offline=False)
    model_cfg = {**manifest["model"], "provider_url": url}

    total_jobs = len(manifest["jobs"])
    _log(
        wtag,
        f"Worker starting (pid={os.getpid()}) | benchmark={benchmark_cfg['name']} | "
        f"model={model_cfg.get('model')} | jobs={total_jobs} | gpu={runtime_cfg['gpu']}",
    )

    def publish(state: str = "running") -> None:
        _publish_worker_live_index(worker_dir, manifest, state=state)

    with (
        ByteFsAdvisoryLock(worker_dir / ".lock", options=LockOptions(mode="exclusive", timeout_s=0.0)),
        _install_sigterm_handler(),
    ):
        publish("running")
        env = _build_worker_env(runtime_cfg, model_cfg, api_key)
        scratch_root = Path(runtime_cfg["scratch_root"])
        scratch_root.mkdir(parents=True, exist_ok=True)
        timeout_budget = (
            int(verified_bundle.resolved.execution.episode_timeout_s)
            if verified_bundle is not None
            else int((protocol_cfg.get("execution") or {}).get("episode_timeout_s", protocol_cfg.get("episode_timeout_s", 10800)))
        )

        interrupted = False
        for job_idx, job in enumerate(manifest["jobs"], start=1):
            status = _execute_unit_attempt(
                ws=ws,
                worker_dir=worker_dir,
                manifest=manifest,
                model_cfg=model_cfg,
                env=env,
                job=job,
                unit=units_by_key[job["task"]],
                job_idx=job_idx,
                total_jobs=total_jobs,
                wtag=wtag,
                scratch_root=scratch_root,
                timeout_budget=timeout_budget,
                harness_bundle_path=harness_bundle_path,
                verified_bundle=verified_bundle,
                publish_fn=publish,
            )
            if status is None:
                continue
            if baseline_cfg.get("stop_on_invalid") and status["classification"] == "invalid":
                _log(wtag, "Stopping worker early due to stop_on_invalid=true and invalid episode outcome.")
                return _finalize_worker_state(worker_dir, scratch_root, wtag, "blocked_on_infrastructure_error", publish)
            if status["state"] == "interrupted":
                interrupted = True
                break

        final_worker_state = "interrupted" if interrupted else "finished"
        return _finalize_worker_state(worker_dir, scratch_root, wtag, final_worker_state, publish)
