"""Phase D tests: Downstream adapters (BatchReader, registry, reconcile, compare, Dashboard, Trace Viewer, CLI) and M1b traj_store archiver compatibility (§8.1, §8.2, §9.2)."""

from __future__ import annotations

import asyncio
import gzip
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from exp_runner.archive import (
    CompositeAttemptArchiver,
    FinishedAttempt,
    OutputArchiveReceipt,
    locate_attempt_artifact_root,
)
from exp_runner.batch import BatchReader
from exp_runner.cli import main as cli_main
from exp_runner.compare import load_run_dataset
from exp_runner.reconcile import reconcile
from exp_runner.registry import inspect_run, render_run_report
from exp_runner.run_store import AttemptStore, write_json_durable
from exp_runner.slot_runner import (
    AttemptContext,
    CleanupResult,
    DynamicBatchRunner,
    ExecutionEvent,
    RawOutcome,
    SlotHandle,
    SlotSpec,
)
from exp_runner.utils import read_json_strict
from exp_runner.worklist import WorklistConfig

_TOOLS_VIEWER = Path(__file__).resolve().parents[2] / "tools" / "viewer"
if _TOOLS_VIEWER.is_dir() and str(_TOOLS_VIEWER) not in sys.path:
    sys.path.insert(0, str(_TOOLS_VIEWER))


def _write_session_with_usage(
    scratch_dir: Path,
    *,
    sess_name: str,
    task: str,
    seed: int,
    accepted: bool,
    task_success: bool | None,
    retryable: bool,
    failure_category: str | None,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
    steps: int = 12,
    integration: str = "robouse",
) -> Path:
    sdir = scratch_dir / "runs" / sess_name
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "trajectory.jsonl").write_text(
        json.dumps({"type": "SessionOpened", "timestamp": 100.0}) + "\n",
        encoding="utf-8",
    )
    (sdir / "native_outcome.json").write_text(
        json.dumps({"native_steps": steps, "task_success": task_success}),
        encoding="utf-8",
    )
    (sdir / ".codex").mkdir(exist_ok=True)
    (sdir / ".codex" / "state.sqlite").write_bytes(b"codex-raw-sqlite-bytes")

    usage = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "input_tokens_details": {"cached_tokens": cached_tokens},
    }
    ledger_lines = [
        json.dumps(
            {
                "event_type": "request_started",
                "exchange_id": "exchange_0001",
                "provider_attempt_id": "exchange_0001:1",
                "request_started": 100.0,
            }
        ),
        json.dumps(
            {
                "event_type": "request_finished",
                "exchange_id": "exchange_0001",
                "provider_attempt_id": "exchange_0001:1",
                "status": "ok",
                "http_status": 200,
                "elapsed_s": 1.5,
                "raw_usage": usage,
            }
        ),
        json.dumps(
            {
                "event_type": "exchange_finished",
                "exchange_id": "exchange_0001",
                "complete": True,
                "error": None,
            }
        ),
    ]
    (sdir / "model_metrics.jsonl").write_text("\n".join(ledger_lines) + "\n", encoding="utf-8")

    # Write matching gzipped provider response so reconcile() can audit raw bytes!
    ex_dir = sdir / "codex_responses" / "exchange_0001"
    ex_dir.mkdir(parents=True, exist_ok=True)
    resp_payload = json.dumps({"status": "completed", "usage": usage}).encode("utf-8")
    with gzip.open(ex_dir / "attempt_001.response.gz", "wb") as gz:
        gz.write(resp_payload)

    rec = {
        "outcome_contract_version": 2,
        "accepted": accepted,
        "task_success": task_success,
        "retryable": retryable,
        "failure_category": failure_category,
        "stop_reason": "completion_claimed" if task_success else failure_category,
        "task": task,
        "seed": seed,
        "steps": steps,
        "integration": integration,
        "model": "deepseek-chat",
    }
    (sdir / "result.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return sdir


def _prepare_dyn(
    tmp: Path,
    *,
    units: list[dict],
    repeats: int = 1,
    concurrency: int = 2,
    max_retries_per_job: int = 2,
    retry_backoff_s: tuple[float, ...] = (0.01, 0.02),
    required_archive_outputs: tuple[str, ...] = ("raw",),
) -> tuple[AttemptStore, Path]:
    run_dir = tmp / "run_d"
    lock_dir = tmp / "locks"
    scratch_root = tmp / "scratch"
    wc = WorklistConfig(
        scheduler="dynamic_worklist",
        concurrency=concurrency,
        max_retries_per_job=max_retries_per_job,
        retry_backoff_s=retry_backoff_s,
        required_archive_outputs=required_archive_outputs,
    )
    store, _, _ = AttemptStore.prepare_dynamic_run(
        run_dir=run_dir,
        exp_name="phase_d_test",
        description="phase d downstream test",
        tags=["official"],
        runtime_cfg={"scratch_root": str(scratch_root), "lock_dir": str(lock_dir), "planner_python": sys.executable},
        benchmark_cfg={"name": "libero", "integration": "robouse", "native_python": sys.executable},
        taskset_cfg={"name": "ts_d", "mode": "pinned_task_dirs"},
        protocol_cfg={"name": "direct_rgb_nohint"},
        model_cfg={"model": "deepseek-chat", "provider_profile": "passthrough.responses", "api_key_env": "TEST_KEY"},
        units=units,
        repeats=repeats,
        gpus=[0],
        base_port=24500,
        requested_concurrency=concurrency,
        worklist_config=wc,
        evidence={"harness_version": "test"},
        allow_automatic_retry_override=True,
        lock_dir=lock_dir,
    )
    return store, run_dir


class _ScriptedExec:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[tuple[str, str, str]] = []

    async def open_slot(self, spec: SlotSpec) -> SlotHandle:
        return SlotHandle(slot_id=spec.slot_id, slot_index=spec.slot_index, gpu=spec.gpu, log_path=spec.log_path)

    async def run_attempt(self, slot: SlotHandle, attempt: AttemptContext, on_event) -> RawOutcome:
        self.calls.append((slot.slot_id, attempt.job_id, attempt.attempt_id))
        return await self._handler(slot, attempt, on_event)

    async def cancel_attempt(self, slot: SlotHandle, *, reason: str, escalate: bool = False) -> CleanupResult:
        return CleanupResult(confirmed=True)

    async def close_slot(self, slot: SlotHandle) -> CleanupResult:
        return CleanupResult(confirmed=True)


class PhaseDDownstreamAndCliTests(unittest.TestCase):
    def test_batch_reader_registry_reconcile_compare_dashboard_and_stale_view_reconstruction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            units = [
                {"unit_key": "u0", "id": "u0", "suite": "suite_a", "seed": 0, "max_steps": 100},
                {"unit_key": "u1", "id": "u1", "suite": "suite_a", "seed": 1, "max_steps": 100},
            ]
            # u0 fails attempt_001 (1000+200=1200 tokens, retryable) -> succeeds attempt_002 (2000+400=2400 tokens)
            # u1 gets interrupted (500+100=600 tokens)
            store, run_dir = _prepare_dyn(tmp, units=units, repeats=1, concurrency=1, max_retries_per_job=1, retry_backoff_s=(0.01,))

            async def _handler(slot, att, on_ev):
                await on_ev(ExecutionEvent(kind="spawning", port=24500))
                await on_ev(ExecutionEvent(kind="started", pid=os.getpid(), pgid=os.getpid(), process_identity="fake"))
                if att.unit_key == "u0" and att.attempt_number == 1:
                    _write_session_with_usage(
                        att.scratch_dir, sess_name="robouse_a1", task="u0", seed=0,
                        accepted=False, task_success=None, retryable=True, failure_category="provider_transport",
                        input_tokens=1000, output_tokens=200, cached_tokens=500, steps=5,
                    )
                    return RawOutcome(exit_code=75, cleanup_confirmed=True, elapsed_s=3.0)
                if att.unit_key == "u0" and att.attempt_number == 2:
                    _write_session_with_usage(
                        att.scratch_dir, sess_name="robouse_a2", task="u0", seed=0,
                        accepted=True, task_success=True, retryable=False, failure_category=None,
                        input_tokens=2000, output_tokens=400, cached_tokens=1500, steps=42,
                    )
                    return RawOutcome(exit_code=0, cleanup_confirmed=True, elapsed_s=8.0)
                # u1 interrupted -> leaves exit_codes.json on disk, yet run is NOT finished!
                _write_session_with_usage(
                    att.scratch_dir, sess_name="robouse_u1", task="u1", seed=1,
                    accepted=False, task_success=None, retryable=False, failure_category="user_interrupted",
                    input_tokens=500, output_tokens=100, cached_tokens=0, steps=2,
                )
                return RawOutcome(exit_code=130, cancelled=True, cleanup_confirmed=True, elapsed_s=2.0)

            snap = asyncio.run(DynamicBatchRunner(store=store, executor=_ScriptedExec(_handler), random_source=lambda: 0.5).run())
            self.assertEqual(snap["run_state"], "interrupted")
            self.assertTrue((run_dir / "exit_codes.json").is_file())

            # 1. BatchReader: exit_codes.json MUST NOT cause state == 'finished'/'completed'!
            #    Scoring selects attempt_002 ONCE; usage sums ALL attempts (1200 + 2400 + 600 = 4200 tokens)!
            live = BatchReader(run_dir).refresh()
            self.assertEqual(live["scheduler"], "dynamic_worklist")
            self.assertEqual(live["state"], "interrupted")
            self.assertFalse(live["reconstructed_from_facts"])
            self.assertEqual(live["metrics"]["total_tokens"], 4200)
            self.assertEqual(live["metrics"]["http_attempts"], 3)

            r_u0 = next(r for r in live["runs"] if r["task"] == "u0")
            r_u1 = next(r for r in live["runs"] if r["task"] == "u1")
            self.assertEqual(r_u0["job_state"], "COMPLETED_VALID")
            self.assertEqual(r_u0["selected_attempt"], "attempt_002")
            self.assertEqual(r_u0["classification"], "success")
            self.assertEqual(r_u0["steps"], 42)
            self.assertEqual(len(r_u0["attempts"]), 2)
            self.assertEqual(r_u0["metrics"]["total_tokens"], 3600)
            self.assertEqual(r_u1["job_state"], "INTERRUPTED")
            self.assertIsNone(r_u1["classification"])  # Interrupted is NOT terminal invalid!

            # 2. Simulate live RETRY_WAIT view: RETRY_WAIT MUST NEVER display as terminal invalid!
            ws_saved = read_json_strict(run_dir / "worklist_state.json")
            exit_saved = (run_dir / "exit_codes.json").read_text(encoding="utf-8")
            (run_dir / "exit_codes.json").unlink()
            try:
                ws_retry = json.loads(json.dumps(ws_saved))
                ws_retry["jobs"]["u1_repeat00"]["state"] = "RETRY_WAIT"
                ws_retry["counts"]["interrupted_jobs"] = 0
                ws_retry["counts"]["retry_wait_jobs"] = 1
                ws_retry["run_state"] = "running"
                write_json_durable(run_dir / "worklist_state.json", ws_retry)
                live_rw = BatchReader(run_dir).refresh()
                r_u1_rw = next(r for r in live_rw["runs"] if r["task"] == "u1")
                self.assertEqual(r_u1_rw["job_state"], "RETRY_WAIT")
                self.assertEqual(r_u1_rw["state"], "retry_wait")
                self.assertIsNone(r_u1_rw["classification"])
                self.assertIsNone(r_u1_rw["accepted"])
            finally:
                # Restore original view and exit_codes.json
                (run_dir / "exit_codes.json").write_text(exit_saved, encoding="utf-8")
                write_json_durable(run_dir / "worklist_state.json", ws_saved)

            # 3. Mismatched generation/revision between worklist_state.json and live_index.json -> reconstruct from facts!
            li_bad = read_json_strict(run_dir / "live_index.json")
            li_bad["revision"] = 99999
            write_json_durable(run_dir / "live_index.json", li_bad)
            live_rec = BatchReader(run_dir).refresh()
            self.assertTrue(live_rec["reconstructed_from_facts"])
            self.assertEqual(live_rec["state"], "interrupted")
            self.assertEqual(live_rec["counts"]["valid_jobs"], 1)
            self.assertEqual(live_rec["counts"]["interrupted_jobs"], 1)
            # Restore revision match
            li_bad["revision"] = ws_saved["revision"]
            write_json_durable(run_dir / "live_index.json", li_bad)

            # 4. registry.render_run_report & inspect_run: explicit counts + dual denominators + exit_codes NOT finished!
            summary = render_run_report(run_dir, root=tmp)
            self.assertEqual(summary["batch_state"], "interrupted")
            self.assertEqual(summary["counts"]["planned_jobs"], 2)
            self.assertEqual(summary["counts"]["valid_jobs"], 1)
            self.assertEqual(summary["counts"]["success_jobs"], 1)
            self.assertEqual(summary["counts"]["terminal_invalid_jobs"], 0)
            self.assertEqual(summary["counts"]["interrupted_jobs"], 1)
            self.assertEqual(summary["counts"]["invalid_attempts"], 1)
            self.assertAlmostEqual(summary["success_rate_valid"], 1.0)
            self.assertAlmostEqual(summary["success_rate_planned"], 0.5)
            self.assertIn("执行", (run_dir / "RESULTS.md").read_text(encoding="utf-8"))

            insp = inspect_run(run_dir, tmp, {})
            self.assertEqual(insp["state"], "interrupted")
            self.assertEqual(insp["interrupted_jobs"], 1)
            self.assertEqual(insp["valid"], 1)

            # 5. reconcile() audits ALL 3 attempts (attempt_001 failed + attempt_002 selected + u1 attempt_001)!
            rec_res = reconcile(run_dir)
            self.assertEqual(len(rec_res["checks"]), 3)
            self.assertEqual(rec_res["mismatches"], 0)
            self.assertEqual(rec_res["missing_raw"], 0)
            sel_checks = [c for c in rec_res["checks"] if c.get("selected") is True]
            self.assertEqual(len(sel_checks), 1)
            self.assertEqual((sel_checks[0]["job"], sel_checks[0]["attempt"]), ("u0_repeat00", "attempt_002"))

            # 6. compare.load_run_dataset reads dynamic run accurately without false finished from exit_codes.json
            ds = load_run_dataset(run_dir)
            self.assertEqual(ds.state, "interrupted")
            self.assertEqual(len(ds.episodes), 2)

            # 7. Dashboard FastAPI endpoints (/api/batches and /api/evaluation)
            from fastapi.testclient import TestClient
            from viewer.server import create_app

            client = TestClient(create_app(run_dir))
            batches_resp = client.get("/api/batches")
            self.assertEqual(batches_resp.status_code, 200)
            b_item = batches_resp.json()[0]
            self.assertEqual(b_item["state"], "interrupted")
            eval_resp = client.get("/api/evaluation")
            self.assertEqual(eval_resp.status_code, 200)
            ev_json = eval_resp.json()
            self.assertEqual(ev_json["state"], "interrupted")
            self.assertEqual(ev_json["counts"]["invalid_attempts"], 1)

    def test_trace_viewer_dynamic_selected_attempt_numeric_sort_and_historical_switch(self) -> None:
        ws = Path(__file__).resolve().parents[2]
        for extra_path in (str(ws / "tools" / "viewer"), str(ws / "tools" / "traj_store")):
            if extra_path not in sys.path:
                sys.path.insert(0, extra_path)
        from viewer.trace_data import build_workdir_episode_detail, build_workdir_study, is_work_dir

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            units = [
                {"unit_key": "t_sel", "id": "t_sel", "suite": "s", "seed": 0, "max_steps": 100},
                {"unit_key": "t_num", "id": "t_num", "suite": "s", "seed": 1, "max_steps": 100},
            ]
            store, run_dir = _prepare_dyn(tmp, units=units, repeats=1, concurrency=1, max_retries_per_job=12)

            # t_sel: attempt_001 failed, attempt_002 selected success, attempt_003 stale invalid -> MUST default to attempt_002!
            # t_num: no selected attempt yet, has attempt_002, attempt_009, attempt_010 -> MUST default to attempt_010 (numeric sort, not attempt_009)!
            for jid, aid, succ, acc, steps in (
                ("t_sel_repeat00", "attempt_001", None, False, 3),
                ("t_sel_repeat00", "attempt_002", True, True, 77),
                ("t_sel_repeat00", "attempt_003", None, False, 9),
                ("t_num_repeat00", "attempt_002", None, False, 20),
                ("t_num_repeat00", "attempt_009", None, False, 90),
                ("t_num_repeat00", "attempt_010", None, False, 100),
            ):
                adir = run_dir / "episodes" / jid / aid
                art = adir / "artifacts"
                _write_session_with_usage(
                    art, sess_name=f"robouse_{aid}", task=jid.split("_repeat")[0], seed=0,
                    accepted=acc, task_success=succ, retryable=not acc,
                    failure_category=None if succ else "provider_transport",
                    input_tokens=100, output_tokens=20, steps=steps,
                )
                write_json_durable(adir / "status.json", {"state": "finished", "archived": True, "classification": "success" if succ else "invalid"})
                write_json_durable(
                    adir / "outcome.json",
                    {
                        "decision": {
                            "classification": "success" if succ else "invalid",
                            "retry_permission": "deny" if succ else "allow",
                        }
                    },
                )
                write_json_durable(
                    adir / "archive_commit.json",
                    {
                        "all_required_committed": True,
                        "outputs": {"raw": {"state": "committed", "artifact_dir": str(art)}},
                    },
                )

            # Update worklist_state & live_index consistently
            ws_doc = read_json_strict(run_dir / "worklist_state.json")
            ws_doc["jobs"]["t_sel_repeat00"]["state"] = "COMPLETED_VALID"
            ws_doc["jobs"]["t_sel_repeat00"]["selected_attempt_id"] = "attempt_002"
            ws_doc["jobs"]["t_num_repeat00"]["state"] = "RETRY_WAIT"
            ws_doc["jobs"]["t_num_repeat00"]["selected_attempt_id"] = None
            write_json_durable(run_dir / "worklist_state.json", ws_doc)

            self.assertTrue(is_work_dir(run_dir))
            study, entry_map = build_workdir_study(run_dir, "dyn-test")
            ep_sel = next(e for e in study["episodes"] if e["job_id"] == "t_sel_repeat00")
            ep_num = next(e for e in study["episodes"] if e["job_id"] == "t_num_repeat00")
            hist_ep = build_workdir_episode_detail(
                entry_map["t_sel_repeat00__attempt_001"],
                {**ep_sel, "episode": "t_sel_repeat00__attempt_001", "orig_episode": "t_sel_repeat00__attempt_001"},
            )
            self.assertEqual(ep_sel["attempt_id"], "attempt_002")
            self.assertEqual(ep_sel["steps"], 77)
            self.assertEqual([a["attempt_id"] for a in ep_sel["attempts"]], ["attempt_001", "attempt_002", "attempt_003"])
            self.assertEqual(ep_num["attempt_id"], "attempt_010")
            self.assertEqual(ep_num["steps"], 100)
            self.assertEqual([a["attempt_id"] for a in ep_num["attempts"]], ["attempt_002", "attempt_009", "attempt_010"])
            self.assertEqual(hist_ep["run_summary"]["steps"], 3)

    def test_m1b_composite_archiver_partial_success_required_missing_lock_conflict_and_locator(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            units = [{"unit_key": "u0", "id": "u0", "suite": "s", "seed": 0, "max_steps": 100}]

            # 1. raw required + optional atif fails with store lock conflict -> raw commits, scratch cleans, valid outcome kept!
            store1, run_dir1 = _prepare_dyn(tmp / "m1b_opt", units=units, concurrency=1, required_archive_outputs=("raw",))

            def _locked_atif(_attempt: FinishedAttempt) -> OutputArchiveReceipt:
                raise BlockingIOError("data/.store.lock held by offline compact/gc")

            arch1 = CompositeAttemptArchiver(extra_handlers={"atif": _locked_atif})

            async def _ok_exec(slot, att, on_ev):
                await on_ev(ExecutionEvent(kind="spawning", port=24600))
                await on_ev(ExecutionEvent(kind="started", pid=os.getpid(), pgid=os.getpid(), process_identity="fake"))
                _write_session_with_usage(
                    att.scratch_dir, sess_name="robouse_m1b", task="u0", seed=0,
                    accepted=True, task_success=True, retryable=False, failure_category=None,
                    input_tokens=300, output_tokens=50,
                )
                return RawOutcome(exit_code=0, cleanup_confirmed=True)

            try:
                snap1 = asyncio.run(DynamicBatchRunner(store=store1, executor=_ScriptedExec(_ok_exec), archiver=arch1).run())
                self.assertEqual(snap1["run_state"], "completed")
                self.assertEqual(snap1["counts"]["success_jobs"], 1)
                self.assertEqual(snap1["counts"]["archive_pending"], 0)
                adir1 = run_dir1 / "episodes" / "u0_repeat00" / "attempt_001"
                ac1 = read_json_strict(adir1 / "archive_commit.json")
                self.assertEqual(ac1["outputs"]["raw"]["state"], "committed")
                self.assertEqual(ac1["outputs"]["atif"]["state"], "failed")
                self.assertIn("store_lock_conflict", ac1["outputs"]["atif"]["error"])
                # Raw completeness preserves .codex/!
                self.assertTrue((adir1 / "artifacts" / "runs" / "robouse_m1b" / ".codex" / "state.sqlite").is_file())
                # Scratch cleaned because only 'raw' was required
                st1 = read_json_strict(adir1 / "status.json")
                self.assertTrue(st1["scratch_cleaned"])
            finally:
                arch1.close()

            # 2. BOTH raw & atif required, atif fails -> raw stays committed, scratch NOT deleted, archive_pending=1, job stays COMPLETED_VALID!
            store2, run_dir2 = _prepare_dyn(tmp / "m1b_req", units=units, concurrency=1, required_archive_outputs=("raw", "atif"))
            arch2 = CompositeAttemptArchiver(extra_handlers={"atif": _locked_atif})
            try:
                snap2 = asyncio.run(DynamicBatchRunner(store=store2, executor=_ScriptedExec(_ok_exec), archiver=arch2).run())
                self.assertEqual(snap2["counts"]["valid_jobs"], 1)
                self.assertEqual(snap2["counts"]["archive_pending"], 1)
                self.assertEqual(snap2["run_state"], "blocked")
                adir2 = run_dir2 / "episodes" / "u0_repeat00" / "attempt_001"
                st2 = read_json_strict(adir2 / "status.json")
                self.assertFalse(st2["scratch_cleaned"])
                self.assertTrue(Path(st2["scratch"]).is_dir())
            finally:
                arch2.close()

            # 3. Artifact locator compat when raw is moved to custom `raw/` directory recorded in archive_commit.json
            custom_raw = adir1 / "raw"
            shutil.move(str(adir1 / "artifacts"), str(custom_raw))
            ac1["outputs"]["raw"]["artifact_dir"] = str(custom_raw)
            write_json_durable(adir1 / "archive_commit.json", ac1)
            located = locate_attempt_artifact_root(adir1, status=st1, archive_commit=ac1)
            self.assertEqual(located, custom_raw)
            live_custom = BatchReader(run_dir1).refresh()
            self.assertEqual(live_custom["metrics"]["total_tokens"], 350)
            rec_custom = reconcile(run_dir1)
            self.assertEqual(len(rec_custom["checks"]), 1)
            self.assertEqual(rec_custom["mismatches"], 0)

    def test_cli_plan_and_resume_subcommands(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 1. ./exp plan surfaces scheduler & worklist fields for dynamic_worklist recipe
            dyn_yaml = tmp / "dyn_plan.yaml"
            dyn_yaml.write_text(
                yaml.safe_dump(
                    {
                        "name": "dyn_plan",
                        "benchmark": "libero",
                        "taskset": "libero/demo_goal7",
                        "protocol": "direct_rgb_compact_v2",
                        "model": "deepseek_official",
                        "execution": {
                            "scheduler": "dynamic_worklist",
                            "repeats": 4,
                            "concurrency": 4,
                            "gpus": [0],
                            "base_port": 19690,
                            "schedule_order": "repeat_longest_first",
                            "max_retries_per_job": 2,
                            "retry_backoff_s": [10, 30],
                            "max_consecutive_invalid": 6,
                        },
                    }
                )
            )
            buf = io.StringIO()
            with patch("sys.stdout", buf):
                rc = cli_main(["plan", str(dyn_yaml)])
            self.assertEqual(rc, 0)
            plan_out = json.loads(buf.getvalue())
            self.assertEqual(plan_out["scheduler"], "dynamic_worklist")
            self.assertEqual(plan_out["concurrency"], 4)
            self.assertEqual(plan_out["worklist"]["max_retries_per_job"], 2)

            # 2. ./exp resume --archive-only on a prepared dynamic_worklist run
            units = [{"unit_key": "u0", "id": "u0", "suite": "s", "seed": 0, "max_steps": 100}]
            _, run_dir = _prepare_dyn(tmp / "cli_res", units=units, repeats=1, concurrency=1)
            buf2 = io.StringIO()
            with patch("sys.stdout", buf2):
                rc2 = cli_main(["resume", str(run_dir), "--archive-only"])
            self.assertEqual(rc2, 0)
            res_out = json.loads(buf2.getvalue())
            self.assertEqual(res_out["run_state"], "prepared")

            # 3. ./exp resume rejects legacy_static run directory cleanly with exit code 2
            legacy_dir = tmp / "legacy_run"
            legacy_dir.mkdir()
            (legacy_dir / "experiment.json").write_text(json.dumps({"workers": [], "concurrency": 1}))
            err_buf = io.StringIO()
            with patch("sys.stderr", err_buf):
                rc3 = cli_main(["resume", str(legacy_dir)])
            self.assertEqual(rc3, 2)
            self.assertIn("dynamic_worklist", err_buf.getvalue())

            # 4. ./exp resume upfront validation (including --bg, negative --add-attempts, conflicting flags, unknown job)
            for bad_argv in (
                ["resume", str(run_dir), "--jobs", "u0_repeat00", "--add-attempts", "-2"],
                ["resume", str(run_dir), "--bg", "--add-attempts", "1"],
                ["resume", str(run_dir), "--bg", "--retry-blocked"],
                ["resume", str(run_dir), "--archive-only", "--add-attempts", "1", "--jobs", "u0_repeat00"],
                ["resume", str(run_dir), "--jobs", "u0_repeat00"],
                ["resume", str(run_dir), "--bg", "--jobs", "nonexistent_job", "--add-attempts", "1"],
            ):
                eb = io.StringIO()
                with patch("sys.stderr", eb):
                    bad_rc = cli_main(bad_argv)
                self.assertEqual(bad_rc, 2, f"Expected exit 2 for {bad_argv}, got {bad_rc} (stderr={eb.getvalue()!r})")

            # 5. Locked run directory returns exit 1 cleanly without unhandled traceback
            st_lock = AttemptStore(run_dir, lock_dir=tmp / "cli_res" / "locks")
            with st_lock.acquire_owner():
                eb_lock = io.StringIO()
                with patch("sys.stderr", eb_lock):
                    rc_lock = cli_main(["resume", str(run_dir), "--archive-only"])
                self.assertEqual(rc_lock, 1)
                self.assertIn("exclusive lock", eb_lock.getvalue())

    def test_phase_d_review_regressions_composite_drain_readonly_reconstruct_claude_reconcile_and_trace_http(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            units = [
                {"unit_key": "u0", "id": "u0", "suite": "s", "seed": 0, "max_steps": 100},
                {"unit_key": "u1", "id": "u1", "suite": "s", "seed": 1, "max_steps": 100},
            ]

            # P0-1: CompositeAttemptArchiver tracks extra_handlers (atif) in-flight & blocks clean_scratch until done!
            import threading
            atif_entered = threading.Event()
            release_atif = threading.Event()
            atif_done = threading.Event()

            def _slow_atif(attempt: FinishedAttempt) -> OutputArchiveReceipt:
                atif_entered.set()
                release_atif.wait(timeout=5.0)
                atif_done.set()
                return OutputArchiveReceipt(output_type="atif", state="committed")

            sc_comp = tmp / "comp_sc"
            _write_session_with_usage(
                sc_comp, sess_name="robouse_c", task="u0", seed=0,
                accepted=True, task_success=True, retryable=False, failure_category=None,
                input_tokens=100, output_tokens=20,
            )
            adir_comp = tmp / "comp_att"
            fin_comp = FinishedAttempt(run_id="r", job_id="u0", attempt_id="attempt_001", slot_id="slot_00", attempt_dir=adir_comp, scratch_dir=sc_comp)
            comp_arch = CompositeAttemptArchiver(extra_handlers={"atif": _slow_atif})
            try:
                async def _test_comp_cancel():
                    t = asyncio.create_task(comp_arch.archive(fin_comp, ("raw",)))
                    loop = asyncio.get_running_loop()
                    await loop.run_in_executor(None, lambda: atif_entered.wait(timeout=5.0))
                    t.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await t
                    # Extra handler is STILL active -> is_copy_in_flight True & clean_scratch MUST refuse!
                    self.assertTrue(comp_arch.is_copy_in_flight("u0", "attempt_001"))
                    self.assertFalse(await comp_arch.clean_scratch(fin_comp, archive_commit_verified=True))
                    self.assertTrue(sc_comp.is_dir())
                    release_atif.set()
                    self.assertTrue(comp_arch.wait_for_all_idle(timeout_s=5.0))
                    self.assertTrue(atif_done.is_set())

                asyncio.run(_test_comp_cancel())
            finally:
                comp_arch.close()

            # P0-3 & P1-1 & P1-3 & P1-5:
            # 1. Freshly prepared dynamic run -> inspect_run MUST report state="prepared", alive=False;
            #    row has experiment_run_id (NOT colliding with replay run_id!)
            store, run_dir = _prepare_dyn(tmp / "p03", units=units, repeats=1, concurrency=1)
            insp_prep = inspect_run(run_dir, tmp, {})
            self.assertEqual(insp_prep["state"], "prepared")
            self.assertFalse(insp_prep["alive"])
            live_prep = BatchReader(run_dir).refresh()
            self.assertIsNone(live_prep["runs"][0].get("run_id"))
            self.assertEqual(live_prep["runs"][0]["experiment_run_id"], live_prep["run_id"])

            # 2. Corrupt status.json/outcome.json + run_control generation bump ahead of views -> NEEDS_REVIEW (never RUNNING!)
            bad_adir = run_dir / "episodes" / "u0_repeat00" / "attempt_001"
            bad_adir.mkdir(parents=True)
            (bad_adir / "status.json").write_text("{truncated-json", encoding="utf-8")
            rc_doc = read_json_strict(run_dir / "run_control.json")
            rc_doc["run_generation"] = 5
            write_json_durable(run_dir / "run_control.json", rc_doc)
            live_corrupt = BatchReader(run_dir).refresh()
            self.assertTrue(live_corrupt["reconstructed_from_facts"])
            self.assertEqual(live_corrupt["runs"][0]["job_state"], "NEEDS_REVIEW")
            self.assertEqual(live_corrupt["state"], "needs_review")

            # Dashboard /api/batches MUST NOT trust stale live_index.json ("prepared") when run_control bumped!
            from fastapi.testclient import TestClient
            from viewer.server import create_app

            client = TestClient(create_app(run_dir))
            self.assertEqual(client.get("/api/batches").json()[0]["state"], "needs_review")

            # Stale summary.json (missing/old revision) MUST NOT be spliced with fresh worklist_state.json in inspect_run
            write_json_durable(
                run_dir / "summary.json",
                {"scheduler": "dynamic_worklist", "run_generation": 0, "revision": 0, "counts": {"planned_jobs": 2, "valid_jobs": 0}, "usage": {}},
            )
            insp_stale = inspect_run(run_dir, tmp, {})
            self.assertEqual(insp_stale["state"], "needs_review")
            self.assertEqual(insp_stale["needs_review_jobs"], 1)

            # P1-2: reconcile() handles streaming Anthropic claude_messages SSE & corrupt .response.gz without crashing!
            store_cl, run_dir_cl = _prepare_dyn(tmp / "claude_rec", units=units[:1], repeats=1, concurrency=1)
            adir_cl = run_dir_cl / "episodes" / "u0_repeat00" / "attempt_001"
            sdir_cl = adir_cl / "artifacts" / "runs" / "robouse_claude"
            sdir_cl.mkdir(parents=True)
            cl_usage = {"input_tokens": 500, "cache_read_input_tokens": 300, "output_tokens": 80}
            (sdir_cl / "model_metrics.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"event_type": "request_finished", "exchange_id": "exchange_0001", "provider_attempt_id": "exchange_0001:1", "status": "ok", "http_status": 200, "raw_usage": cl_usage}),
                        json.dumps({"event_type": "request_finished", "exchange_id": "exchange_0002", "provider_attempt_id": "exchange_0002:1", "status": "error", "http_status": 500, "raw_usage": None}),
                    ]
                ) + "\n",
                encoding="utf-8",
            )
            ex1_cl = sdir_cl / "claude_messages" / "exchange_0001"
            ex1_cl.mkdir(parents=True)
            sse_payload = (
                b'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"usage":{"input_tokens":500,"cache_read_input_tokens":300,"output_tokens":1}}}\n\n'
                b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":80}}\n\n'
                b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
            )
            with gzip.open(ex1_cl / "attempt_001.response.gz", "wb") as gz:
                gz.write(sse_payload)
            ex2_cl = sdir_cl / "claude_messages" / "exchange_0002"
            ex2_cl.mkdir(parents=True)
            (ex2_cl / "attempt_001.response.gz").write_bytes(b"NOT_VALID_GZIP_BYTES")
            write_json_durable(adir_cl / "status.json", {"state": "finished", "archived": True})
            write_json_durable(adir_cl / "outcome.json", {"decision": {"classification": "success", "retry_permission": "deny"}})
            write_json_durable(adir_cl / "archive_commit.json", {"all_required_committed": True, "outputs": {"raw": {"state": "committed", "artifact_dir": str(adir_cl / "artifacts")}}})
            # Delete worklist_state.json to prove reconcile derives selected=True directly from outcome.json!
            (run_dir_cl / "worklist_state.json").unlink()
            rec_cl = reconcile(run_dir_cl)
            self.assertEqual(len(rec_cl["checks"]), 2)
            c1 = next(c for c in rec_cl["checks"] if c["provider_attempt"] == "exchange_0001:1")
            c2 = next(c for c in rec_cl["checks"] if c["provider_attempt"] == "exchange_0002:1")
            self.assertTrue(c1["match"], f"Streaming Claude SSE usage should match: {c1}")
            self.assertTrue(c1["selected"])
            self.assertTrue(c2["raw_corrupt"])
            self.assertFalse(c2["match"])

            # P0-2 & P1-6: Trace Viewer incomplete run (u1 unstarted), stale view with conflicting valid outcomes & RETRY_WAIT,
            # plus historical attempt header fields!
            ws = Path(__file__).resolve().parents[2]
            for extra_path in (str(ws / "tools" / "viewer"), str(ws / "tools" / "traj_store")):
                if extra_path not in sys.path:
                    sys.path.insert(0, extra_path)
            from viewer.trace_data import build_workdir_episode_detail, build_workdir_study

            store_tv, run_dir_tv = _prepare_dyn(tmp / "tv_p02", units=units, repeats=1, concurrency=1, max_retries_per_job=2)
            # u0 has TWO conflicting valid outcomes (attempt_001 task_failure, attempt_002 success); u1 has 0 attempts!
            for aid, succ, steps in (("attempt_001", False, 15), ("attempt_002", True, 45)):
                adir_tv = run_dir_tv / "episodes" / "u0_repeat00" / aid
                _write_session_with_usage(
                    adir_tv / "artifacts", sess_name=f"robouse_{aid}", task="u0", seed=0,
                    accepted=True, task_success=succ, retryable=False,
                    failure_category=None if succ else "agent_stopped_early",
                    input_tokens=100, output_tokens=20, steps=steps,
                )
                write_json_durable(adir_tv / "status.json", {"state": "finished", "archived": True, "classification": "success" if succ else "task_failure"})
                write_json_durable(adir_tv / "outcome.json", {"decision": {"classification": "success" if succ else "task_failure", "retry_permission": "deny"}})
                write_json_durable(adir_tv / "archive_commit.json", {"all_required_committed": True, "outputs": {"raw": {"state": "committed", "artifact_dir": str(adir_tv / "artifacts")}}})
            # Corrupt live_index revision so consistentView is null (forcing fact reconstruction!)
            li_tv = read_json_strict(run_dir_tv / "live_index.json")
            li_tv["revision"] = 9999
            write_json_durable(run_dir_tv / "live_index.json", li_tv)

            study_tv, entry_map_tv = build_workdir_study(run_dir_tv, "tv-p02")
            ep0 = next(e for e in study_tv["episodes"] if e["job_id"] == "u0_repeat00")
            hist1 = build_workdir_episode_detail(
                entry_map_tv["u0_repeat00__attempt_001"],
                {**ep0, "episode": "u0_repeat00__attempt_001", "orig_episode": "u0_repeat00__attempt_001"},
            )
            self.assertFalse(study_tv["complete"], "Run with unstarted u1 and NEEDS_REVIEW u0 MUST NOT be complete!")
            self.assertEqual(ep0["job_state"], "NEEDS_REVIEW")
            self.assertFalse(ep0["completed"])
            self.assertFalse(ep0["success"], "Conflicting valid outcomes MUST NOT pick the successful attempt!")
            self.assertEqual(hist1["attempt_id"], "attempt_001")
            self.assertEqual(hist1["steps"], 15)
            self.assertFalse(hist1["success"])


if __name__ == "__main__":
    unittest.main()
