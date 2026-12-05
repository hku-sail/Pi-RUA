"""Phase 4 (D4 §5 & §6.3) test suite: config/ subpackage, extends:, CLI overrides, freeze chain, resume topology."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import yaml
from exp_runner.cli import build_parser, cmd_preflight
from exp_runner.cli import main as cli_main
from exp_runner.config import (
    CliExperimentOverrides,
    ConfigInheritanceError,
    expand_workspace_placeholders,
    file_hash,
    find_workspace_root,
    load_experiment_yaml_with_inheritance,
    parse_env_file,
    parse_tasks_override_arg,
    resolve_experiment,
    write_json_atomic,
)
from exp_runner.harness import freeze_experiment_harness, resolve_experiment_harness
from exp_runner.orchestrator import prepare_experiment
from exp_runner.outcome import OutcomeDecision
from exp_runner.run_store.errors import ManifestIntegrityError
from exp_runner.run_store.store import AttemptStore
from exp_runner.slot_runner.runner import run_dynamic_experiment


def _write_attempt_outcome(
    attempt_dir: Path,
    *,
    classification: str,
    retry_permission: str,
    commit_seq: int,
    failure_code: str | None = None,
    failure_scope: str | None = None,
    attempt_state: str = "finished",
) -> None:
    attempt_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        attempt_dir / "status.json",
        {
            "schema_version": 1,
            "state": attempt_state,
            "cleanup_confirmed": True,
            "has_execution_activity": True,
            "archived": True,
        },
    )
    write_json_atomic(
        attempt_dir / "archive_commit.json",
        {
            "schema_version": 1,
            "outputs": {"raw": {"output_type": "raw", "state": "committed", "artifact_dir": str(attempt_dir)}},
        },
    )
    dec = OutcomeDecision(
        classification=classification,  # type: ignore[arg-type]
        retry_permission=retry_permission,  # type: ignore[arg-type]
        failure_code=failure_code,
        failure_scope=failure_scope,  # type: ignore[arg-type]
    )
    write_json_atomic(
        attempt_dir / "outcome.json",
        {
            "schema_version": 2,
            "policy_version": "outcome_v2",
            "commit_seq": commit_seq,
            "attempt_state": attempt_state,
            "cleanup_confirmed": True,
            "has_execution_activity": True,
            "decision": dec.to_dict(),
        },
    )


def _create_mini_workspace(tmp_root: Path) -> Path:
    """Create a minimal standalone workspace mirroring configs/ structure for fast hermetic tests."""
    ws = tmp_root / "ws"
    for rel in (
        "src/pi_rua",
        "configs/benchmarks",
        "configs/tasksets",
        "configs/protocols",
        "configs/models",
        "configs/experiments/demo",
        "configs/local",
    ):
        (ws / rel).mkdir(parents=True, exist_ok=True)

    # Copy real runtime.example.yaml base shape (minimal)
    import sys

    (ws / "configs" / "runtime.local.yaml").write_text(
        yaml.safe_dump(
            {
                "planner_python": sys.executable,
                "cache_dir": str(ws / ".runtime-cache" / "envs"),
                "scratch_root": str(tmp_root / "scratch"),
                "lock_dir": str(tmp_root / "locks"),
                "work_dirs": str(ws / "work_dirs"),
                "use_overlays": False,
                "default_scheduler": "dynamic_worklist",
                "default_gpus": [0],
                "default_base_port": 21000,
                "auto_start_dashboard": False,
            },
            sort_keys=False,
        )
    )
    (ws / "configs" / "benchmarks" / "bench_a.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "bench_a",
                "integration": "libero_plus",
                "native_python": sys.executable,
                "verify_native_harness": False,
                "cameras": ["agentview"],
                "image_size": 256,
            },
            sort_keys=False,
        )
    )
    (ws / "configs" / "benchmarks" / "bench_b.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "bench_b",
                "integration": "libero_plus",
                "native_python": sys.executable,
                "verify_native_harness": False,
                "cameras": ["agentview"],
                "image_size": 256,
            },
            sort_keys=False,
        )
    )
    (ws / "configs" / "tasksets" / "ts_a.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "ts_a",
                "benchmark": "bench_a",
                "mode": "seed_grid",
                "seeds": [0],
                "tasks": [
                    {"id": "t0", "suite": "s1", "max_steps": 100},
                    {"id": "t1", "suite": "s1", "max_steps": 100},
                    {"id": "t2", "suite": "s1", "max_steps": 100},
                    {"id": "t3", "suite": "s1", "max_steps": 100},
                ],
            },
            sort_keys=False,
        )
    )
    (ws / "configs" / "tasksets" / "ts_a_small.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "ts_a_small",
                "benchmark": "bench_a",
                "mode": "seed_grid",
                "seeds": [0],
                "tasks": [
                    {"id": "t0", "suite": "s1", "max_steps": 100},
                    {"id": "t1", "suite": "s1", "max_steps": 100},
                ],
            },
            sort_keys=False,
        )
    )
    (ws / "configs" / "tasksets" / "ts_b.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "ts_b",
                "benchmark": "bench_b",
                "mode": "seed_grid",
                "seeds": [0],
                "tasks": [{"id": "b0", "suite": "sb"}],
            },
            sort_keys=False,
        )
    )

    real_ws = find_workspace_root()
    if (real_ws / "context").is_dir() and not (ws / "context").exists():
        os.symlink(real_ws / "context", ws / "context")
    proto_src = real_ws / "configs" / "protocols" / "direct_rgb_compact_v2.yaml"
    proto_doc = yaml.safe_load(proto_src.read_text())
    proto_doc.setdefault("mcp_tools", {})["locate"] = {"enabled": False, "methods": "auto", "sam3": False}
    (ws / "configs" / "protocols" / "proto_v2.yaml").write_text(yaml.safe_dump(proto_doc, sort_keys=False))

    (ws / "configs" / "models" / "model_a.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "model_a",
                "model": "gpt-demo-a",
                "provider_profile": "passthrough.responses",
                "provider_url": "https://api.example.test/v1",
                "api_key_env": "DEMO_API_KEY",
                "api_key_default": "EMPTY",
            },
            sort_keys=False,
        )
    )
    (ws / "configs" / "models" / "model_b.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "model_b",
                "model": "gpt-demo-b",
                "provider_profile": "passthrough.responses",
                "provider_url": "https://api.example.test/v1",
                "api_key_env": "DEMO_API_KEY",
                "api_key_default": "EMPTY",
                "provider_env": {"CUSTOM_PREFLIGHT_PROBE": "isolated_val"},
            },
            sort_keys=False,
        )
    )

    (ws / "configs" / "experiments" / "demo" / "base.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "base_exp",
                "description": "Base experiment",
                "benchmark": "bench_a",
                "taskset": "ts_a",
                "protocol": "proto_v2",
                "model": "model_a",
                "harness_overrides": {
                    "execution": {
                        "max_turns": 20,
                        "episode_timeout_s": 600,
                    },
                },
                "execution": {
                    "scheduler": "dynamic_worklist",
                    "repeats": 1,
                    "concurrency": 2,
                    "gpus": [0, 1],
                    "base_port": 22000,
                },
                "tags": ["canonical", "baseline"],
            },
            sort_keys=False,
        )
    )
    return ws


class TestPurePythonEnvAndPlaceholders(unittest.TestCase):
    def test_parse_env_file_pure_python_and_no_command_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pwn_marker = Path(tmp) / "pwned"
            env_file = Path(tmp) / "test.env"
            env_file.write_text(
                f"""
                # Comment line
                export API_KEY="secret-value-123" # trailing comment
                SINGLE='literal $API_KEY # not a comment'
                DOUBLE="prefix-${{API_KEY}}-end"
                UNQUOTED=plain_val   # inline comment
                INJECT=$(touch {pwn_marker})
                """
            )
            parsed = parse_env_file(env_file)
            self.assertEqual(parsed["API_KEY"], "secret-value-123")
            self.assertEqual(parsed["SINGLE"], "literal $API_KEY # not a comment")
            self.assertEqual(parsed["DOUBLE"], "prefix-secret-value-123-end")
            self.assertEqual(parsed["UNQUOTED"], "plain_val")
            # Shell command substitution MUST NEVER execute!
            self.assertFalse(pwn_marker.exists())
            self.assertIn("$(touch", parsed["INJECT"])

    def test_expand_workspace_placeholders_preserves_json_braces(self) -> None:
        raw = '{"cfg": "{workspace_root}/assets", "alt": "${workspace_root}/bin", "other": "{keep_me}"}'
        out = expand_workspace_placeholders(raw, workspace_root="/tmp/demo_ws")
        self.assertIn('"/tmp/demo_ws/assets"', out)
        self.assertIn('"/tmp/demo_ws/bin"', out)
        self.assertIn('"{keep_me}"', out)


class TestConfigInheritanceAndOverrides(unittest.TestCase):
    def test_single_level_extends_merge_and_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = _create_mini_workspace(Path(tmp))
            exp_dir = ws / "configs" / "experiments" / "demo"

            # Valid single-level child
            child_path = exp_dir / "child.yaml"
            child_path.write_text(
                yaml.safe_dump(
                    {
                        "name": "child_exp",
                        "extends": "./base.yaml",
                        "model": "model_b",
                        "harness_overrides": {"execution": {"max_turns": 40}},
                        "execution": {"concurrency": 4, "base_port": 23000},
                        "tags_append": ["baseline", "ablation_a"],
                    },
                    sort_keys=False,
                )
            )
            merged, audit = load_experiment_yaml_with_inheritance(child_path, workspace_root=ws)
            self.assertEqual(merged["name"], "child_exp")
            self.assertEqual(merged["model"], "model_b")
            self.assertEqual(merged["benchmark"], "bench_a")
            self.assertEqual(merged["harness_overrides"]["execution"]["max_turns"], 40)
            self.assertEqual(merged["harness_overrides"]["execution"]["episode_timeout_s"], 600)
            self.assertEqual(merged["execution"]["concurrency"], 4)
            self.assertEqual(merged["execution"]["base_port"], 23000)
            self.assertEqual(merged["execution"]["gpus"], [0, 1])
            self.assertEqual(merged["tags"], ["canonical", "baseline", "ablation_a"])
            self.assertNotIn("extends", merged)
            self.assertNotIn("tags_append", merged)
            self.assertIsNotNone(audit.extends_parent_path)
            self.assertIsNotNone(audit.extends_parent_sha256)

            # Reject depth-2 chaining
            grandchild = exp_dir / "grandchild.yaml"
            grandchild.write_text(yaml.safe_dump({"name": "gc", "extends": "./child.yaml"}))
            with self.assertRaisesRegex(ConfigInheritanceError, "depth > 1"):
                load_experiment_yaml_with_inheritance(grandchild, workspace_root=ws)

            # Reject self-reference
            self_ref = exp_dir / "self.yaml"
            self_ref.write_text(yaml.safe_dump({"name": "self", "extends": "./self.yaml"}))
            with self.assertRaisesRegex(ConfigInheritanceError, "Self-referencing"):
                load_experiment_yaml_with_inheritance(self_ref, workspace_root=ws)

            # Reject missing explicit name in child
            no_name = exp_dir / "no_name.yaml"
            no_name.write_text(yaml.safe_dump({"extends": "./base.yaml"}))
            with self.assertRaisesRegex(ConfigInheritanceError, "name"):
                load_experiment_yaml_with_inheritance(no_name, workspace_root=ws)

            # Reject both tags and tags_append
            both_tags = exp_dir / "both_tags.yaml"
            both_tags.write_text(yaml.safe_dump({"name": "bt", "extends": "./base.yaml", "tags": ["a"], "tags_append": ["b"]}))
            with self.assertRaisesRegex(ConfigInheritanceError, "mutually exclusive"):
                load_experiment_yaml_with_inheritance(both_tags, workspace_root=ws)

            # Reject sandbox escape outside configs/
            outside = Path(tmp) / "outside.yaml"
            outside.write_text(yaml.safe_dump({"name": "outside", "benchmark": "bench_a"}))
            escape = exp_dir / "escape.yaml"
            escape.write_text(yaml.safe_dump({"name": "esc", "extends": str(outside)}))
            with self.assertRaisesRegex(ConfigInheritanceError, "sandbox"):
                load_experiment_yaml_with_inheritance(escape, workspace_root=ws)

    def test_local_priority_cli_overrides_tasks_override_and_filter_remaining(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = _create_mini_workspace(Path(tmp))
            # configs/local/ takes priority over configs/experiments/ for same relative path
            (ws / "configs" / "local" / "demo").mkdir(parents=True, exist_ok=True)
            (ws / "configs" / "local" / "demo" / "base.yaml").write_text(
                yaml.safe_dump(
                    {
                        "name": "local_shadow",
                        "extends": "../../experiments/demo/base.yaml",
                        "tags_append": ["local_only"],
                    },
                    sort_keys=False,
                )
            )
            res_local = resolve_experiment("demo/base.yaml", offline=True, root=ws)
            self.assertEqual(res_local.experiment["name"], "local_shadow")
            self.assertIn("local_only", res_local.experiment["tags"])

            # CLI overrides + @file tasks-override + fail-fast unknown ID
            tfile = Path(tmp) / "tasks.txt"
            tfile.write_text("# subset\nt1\nt3\n")
            ov = CliExperimentOverrides(
                name="custom_cli_run",
                gpus=(2, 3),
                workers=2,
                base_port=24500,
                repeats=2,
                model="model_b",
                tasks_override=parse_tasks_override_arg(f"@{tfile}"),
                extra_tags=("cli_tag",),
            )
            res_ov = resolve_experiment(
                ws / "configs" / "experiments" / "demo" / "base.yaml",
                offline=True,
                root=ws,
                overrides=ov,
            )
            self.assertEqual(res_ov.experiment["name"], "custom_cli_run")
            self.assertEqual(res_ov.model["name"], "model_b")
            self.assertEqual(res_ov.gpus, [2, 3])
            self.assertEqual(res_ov.base_port, 24500)
            self.assertEqual(res_ov.repeats, 2)
            self.assertEqual([u["unit_key"] for u in res_ov.units], ["t1", "t3"])
            self.assertIn("cli_tag", res_ov.experiment["tags"])

            with self.assertRaisesRegex(ValueError, "Unknown task"):
                resolve_experiment(
                    ws / "configs" / "experiments" / "demo" / "base.yaml",
                    offline=True,
                    root=ws,
                    overrides=CliExperimentOverrides(tasks_override=("t0", "nonexistent_task")),
                )

            # Build a prior dynamic_worklist run with t0 & t2 COMPLETED_VALID, t1 INTERRUPTED, t3 PENDING
            prior_dir = ws / "work_dirs" / "bench_a" / "prior_run_001"
            store, _manifest, _rc = AttemptStore.prepare_dynamic_run(
                run_dir=prior_dir,
                exp_name="prior_run",
                description="prior",
                tags=[],
                runtime_cfg=res_local.runtime,
                benchmark_cfg=res_local.benchmark,
                taskset_cfg=res_local.taskset,
                protocol_cfg=res_local.protocol,
                model_cfg=res_local.model,
                units=res_local.units,
                repeats=1,
                gpus=[0],
                base_port=22000,
                requested_concurrency=1,
                worklist_config=res_local.to_worklist_config(),
                evidence={"mode": "inplace"},
                allow_automatic_retry_override=True,
                allow_unadapted_harness=True,
                lock_dir=Path(tmp) / "locks",
            )
            del store
            for seq, uk in enumerate(("t0", "t2"), start=1):
                _write_attempt_outcome(
                    prior_dir / "episodes" / f"{uk}_repeat00" / "attempt_001",
                    classification="success",
                    retry_permission="deny",
                    commit_seq=seq,
                )
            _write_attempt_outcome(
                prior_dir / "episodes" / "t1_repeat00" / "attempt_001",
                classification="interrupted",
                retry_permission="allow",
                commit_seq=3,
                failure_code="user_interrupted",
                failure_scope="job",
                attempt_state="interrupted",
            )
            (prior_dir / "worklist_state.json").unlink(missing_ok=True)
            (prior_dir / "live_index.json").unlink(missing_ok=True)

            # Default --filter-remaining-from excludes t0 & t2 (COMPLETED_VALID), keeps t1 & t3
            res_rem = resolve_experiment(
                ws / "configs" / "experiments" / "demo" / "base.yaml",
                offline=True,
                root=ws,
                overrides=CliExperimentOverrides(filter_remaining_from="prior_run_001"),
            )
            self.assertEqual([u["unit_key"] for u in res_rem.units], ["t1", "t3"])
            self.assertIsNotNone(res_rem.filter_remaining_audit)
            assert res_rem.filter_remaining_audit is not None
            self.assertEqual(res_rem.filter_remaining_audit["excluded_completed_valid"], 2)
            self.assertEqual(res_rem.filter_remaining_audit["retained_unit_keys"], ["t1", "t3"])

            # --filter-states INTERRUPTED selects ONLY t1
            res_int = resolve_experiment(
                ws / "configs" / "experiments" / "demo" / "base.yaml",
                offline=True,
                root=ws,
                overrides=CliExperimentOverrides(
                    filter_remaining_from=prior_dir,
                    filter_remaining_states=("INTERRUPTED",),
                ),
            )
            self.assertEqual([u["unit_key"] for u in res_int.units], ["t1"])

            # Benchmark mismatch fails fast
            bench_b_exp = ws / "configs" / "experiments" / "demo" / "b_exp.yaml"
            bench_b_exp.write_text(
                yaml.safe_dump(
                    {
                        "name": "b_exp",
                        "benchmark": "bench_b",
                        "taskset": "ts_b",
                        "protocol": "proto_v2",
                        "model": "model_a",
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "benchmark mismatch"):
                resolve_experiment(
                    bench_b_exp,
                    offline=True,
                    root=ws,
                    overrides=CliExperimentOverrides(filter_remaining_from=prior_dir),
                )

            # Mutual exclusion & --filter-states without --filter-remaining-from
            with self.assertRaisesRegex(ValueError, "mutually exclusive"):
                CliExperimentOverrides(tasks_override=("t0",), filter_remaining_from=prior_dir).validate()
            with self.assertRaisesRegex(ValueError, "requires --filter-remaining-from"):
                CliExperimentOverrides(filter_remaining_states=("INTERRUPTED",)).validate()


class TestFreezeChainRerunEquivalenceAndResumeTopology(unittest.TestCase):
    def test_freeze_artifacts_hash_chain_and_resolved_config_rerun_equivalence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = _create_mini_workspace(Path(tmp))
            child_path = ws / "configs" / "experiments" / "demo" / "ablation.yaml"
            child_path.write_text(
                yaml.safe_dump(
                    {
                        "name": "ablation_v1",
                        "extends": "./base.yaml",
                        "harness_overrides": {"execution": {"max_turns": 33}},
                        "tags_append": ["ablation"],
                    },
                    sort_keys=False,
                )
            )
            overrides = CliExperimentOverrides(
                gpus=(0, 2),
                workers=2,
                base_port=24100,
                tasks_override=("t0", "t2"),
                extra_tags=("cli_extra",),
            )
            resolved = resolve_experiment(child_path, offline=False, root=ws, overrides=overrides)
            run_dir = ws / "work_dirs" / "bench_a" / "frozen_run_001"
            with (
                patch("exp_runner.orchestrator.verify_packages", return_value={"mode": "inplace", "harness_version": "test"}),
                patch("exp_runner.run_store.store.query_harness_outcome_contract_version", return_value=2),
                patch("exp_runner.run_store.ownership.query_harness_outcome_contract_version", return_value=2),
                patch("exp_runner.orchestrator.render_run_report", return_value={}),
                patch("exp_runner.orchestrator.render_experiments_markdown", return_value=None),
            ):
                out_dir = prepare_experiment(resolved, output_dir=run_dir)

            self.assertEqual(out_dir, run_dir.resolve())
            for fname in ("resolved_config.yaml", "resolved_harness.json", "effective_harness.json", "override_manifest.json", "manifest.json"):
                self.assertTrue((out_dir / fname).is_file(), f"Missing frozen artifact {fname}")

            man = json.loads((out_dir / "manifest.json").read_text())
            eff = json.loads((out_dir / "effective_harness.json").read_text())
            om = json.loads((out_dir / "override_manifest.json").read_text())
            rc_doc = yaml.safe_load((out_dir / "resolved_config.yaml").read_text())

            # Four-file hash chain consistency
            self.assertEqual(eff["harness_sha256"], man["harness_sha256"])
            self.assertEqual(om["harness_sha256"], man["harness_sha256"])
            self.assertEqual(om["resolved_config_sha256"], man["resolved_config_sha256"])
            self.assertEqual(file_hash(out_dir / "resolved_config.yaml"), man["resolved_config_sha256"])
            self.assertEqual(file_hash(out_dir / "override_manifest.json"), man["override_manifest_sha256"])
            self.assertIsNotNone(om["extends_parent"])
            self.assertEqual(om["cli_overrides"]["gpus"], [0, 2])
            self.assertEqual(om["cli_overrides"]["tasks_override"], ["t0", "t2"])
            self.assertNotIn("extends", rc_doc)
            self.assertNotIn("tags_append", rc_doc)

            # Re-run equivalence: resolving <run_dir>/resolved_config.yaml directly produces identical units + harness_sha256
            rerun_resolved = resolve_experiment(out_dir / "resolved_config.yaml", offline=True, root=ws)
            self.assertEqual([u["unit_key"] for u in rerun_resolved.units], [u["unit_key"] for u in resolved.units])
            self.assertEqual(rerun_resolved.gpus, resolved.gpus)
            self.assertEqual(rerun_resolved.base_port, resolved.base_port)
            self.assertEqual(rerun_resolved.requested_concurrency, resolved.requested_concurrency)
            rerun_harness = resolve_experiment_harness(
                benchmark_cfg=rerun_resolved.benchmark,
                protocol_cfg=rerun_resolved.protocol,
                model_cfg=rerun_resolved.model,
                harness_overrides=rerun_resolved.harness_overrides,
            )
            with tempfile.TemporaryDirectory() as tmp2:
                rerun_bundle, _ = freeze_experiment_harness(rerun_harness, workspace_root=ws, run_dir=Path(tmp2))
            self.assertEqual(rerun_bundle.harness_sha256, man["harness_sha256"])

            # AttemptStore._verify_frozen_assets passes cleanly before tamper
            store = AttemptStore(out_dir, lock_dir=Path(tmp) / "locks")
            store._verify_frozen_assets(man)

            # Tampering resolved_config.yaml fails verification
            orig_rc = (out_dir / "resolved_config.yaml").read_bytes()
            (out_dir / "resolved_config.yaml").write_bytes(orig_rc + b"# tamper\n")
            with self.assertRaisesRegex(ManifestIntegrityError, "resolved_config.yaml"):
                store._verify_frozen_assets(man)
            (out_dir / "resolved_config.yaml").write_bytes(orig_rc)

            # Tampering override_manifest.json fails verification
            orig_om = (out_dir / "override_manifest.json").read_bytes()
            (out_dir / "override_manifest.json").write_bytes(orig_om + b" ")
            with self.assertRaisesRegex(ManifestIntegrityError, "override_manifest.json"):
                store._verify_frozen_assets(man)
            (out_dir / "override_manifest.json").write_bytes(orig_om)

            # Tampering effective_harness.json harness_sha256 fails verification
            eff_tampered = {**eff, "harness_sha256": "0" * 64}
            write_json_atomic(out_dir / "effective_harness.json", eff_tampered)
            with self.assertRaisesRegex(ManifestIntegrityError, "effective_harness.json"):
                store._verify_frozen_assets(man)

    def test_resume_parser_only_accepts_topology_overrides_and_records_topology_updated(self) -> None:
        parser = build_parser()
        # Allowed topology overrides on resume
        ns = parser.parse_args(["resume", "my_run", "--gpus", "2,3", "--workers", "4", "--base-port", "29000"])
        self.assertEqual(ns.gpus, "2,3")
        self.assertEqual(ns.workers, 4)
        self.assertEqual(ns.base_port, 29000)

        # Forbidden scientific overrides on resume MUST be rejected by argparse
        for bad_flag in ("--model", "--taskset", "--tasks-override", "--filter-remaining-from", "--repeats"):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parser.parse_args(["resume", "my_run", bad_flag, "x"])

        # Dead `rebuild` subcommand removed from Python CLI parser
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parser.parse_args(["rebuild"])

        # Verify topology override on resume records topology_updated in run_control.json without mutating manifest.json
        with tempfile.TemporaryDirectory() as tmp:
            ws = _create_mini_workspace(Path(tmp))
            res = resolve_experiment(ws / "configs" / "experiments" / "demo" / "base.yaml", offline=True, root=ws)
            run_dir = ws / "work_dirs" / "bench_a" / "resume_topo_run"
            store, man, _ = AttemptStore.prepare_dynamic_run(
                run_dir=run_dir,
                exp_name="resume_topo",
                description="",
                tags=[],
                runtime_cfg=res.runtime,
                benchmark_cfg=res.benchmark,
                taskset_cfg=res.taskset,
                protocol_cfg={**res.protocol, "schema_version": 1},
                model_cfg=res.model,
                units=res.units[:2],
                repeats=1,
                gpus=[0, 1],
                base_port=22000,
                requested_concurrency=2,
                worklist_config=res.to_worklist_config(),
                evidence={"mode": "inplace"},
                allow_automatic_retry_override=True,
                allow_unadapted_harness=True,
                lock_dir=Path(tmp) / "locks",
            )
            del store
            man_sha_before = file_hash(run_dir / "manifest.json")
            # Mark all jobs completed so archive_only/resume finishes immediately after recording topology op
            for seq, j in enumerate(man["jobs"], start=1):
                _write_attempt_outcome(
                    run_dir / "episodes" / j["id"] / "attempt_001",
                    classification="success",
                    retry_permission="deny",
                    commit_seq=seq,
                )
            (run_dir / "worklist_state.json").unlink(missing_ok=True)
            (run_dir / "live_index.json").unlink(missing_ok=True)

            with (
                patch("exp_runner.registry.render_run_report", return_value={}),
                patch("exp_runner.registry.render_experiments_markdown", return_value=None),
            ):
                run_dynamic_experiment(
                    run_dir,
                    root=ws,
                    resume_mode=True,
                    archive_only=False,
                    concurrency_override=1,
                    gpus_override=(3,),
                    base_port_override=29100,
                    lock_dir=Path(tmp) / "locks",
                )
            # Immutable manifest.json MUST be untouched!
            self.assertEqual(file_hash(run_dir / "manifest.json"), man_sha_before)
            rc = json.loads((run_dir / "run_control.json").read_text())
            topo_ops = [op for op in rc["operations"] if op.get("kind") == "topology_updated"]
            self.assertEqual(len(topo_ops), 1)
            topo_extra = topo_ops[0]["extra"]
            self.assertEqual(topo_extra["concurrency"], 1)
            self.assertEqual(topo_extra["gpus"], [3])
            self.assertEqual(topo_extra["base_port"], 29100)


class TestPreflightZeroEnvMutationAndExpWrapper(unittest.TestCase):
    def test_cmd_preflight_never_mutates_global_os_environ(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = _create_mini_workspace(Path(tmp))
            baseline = dict(os.environ)
            mutations_observed: list[dict[str, str]] = []
            stop_flag = threading.Event()
            captured: dict[str, Any] = {}

            def observer() -> None:
                while not stop_flag.is_set():
                    if "CUSTOM_PREFLIGHT_PROBE" in os.environ or len(os.environ) != len(baseline):
                        mutations_observed.append(dict(os.environ))
                        break

            def fake_preflight(**kwargs: Any) -> dict[str, Any]:
                captured.update(kwargs)
                return {"passed": True, "requests": []}

            t = threading.Thread(target=observer, daemon=True)
            t.start()
            try:
                buf = io.StringIO()
                with (
                    patch("exp_runner.cli.tool_cmds.render_experiments_markdown", return_value=None),
                    contextlib.redirect_stdout(buf),
                ):
                    rc = cmd_preflight(ws, "model_b", Path(tmp) / "pf_out", preflight_fn=fake_preflight)
            finally:
                stop_flag.set()
                t.join(timeout=2.0)

            self.assertEqual(rc, 0)
            self.assertEqual(mutations_observed, [])
            self.assertEqual(captured.get("extra_env"), {"CUSTOM_PREFLIGHT_PROBE": "isolated_val"})
            self.assertNotIn("CUSTOM_PREFLIGHT_PROBE", os.environ)

    def test_exp_shell_yaml_scalar_reader_handles_quotes_and_comments(self) -> None:
        ws = find_workspace_root()
        exp_script = ws / "exp"
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "runtime.yaml"
            sample.write_text(
                'planner_python: "/opt/py#1/bin/python" # trailing comment\n'
                "overlay_root: '.runtime-cache/ov#2' # single quoted\n"
                "use_overlays: false # unquoted bool\n"
            )
            # Extract and test read_yaml_scalar directly from ./exp
            cmd = (
                f'eval "$(awk \'/^read_yaml_scalar\\(\\) \\{{/,/^\\}}/\' {exp_script})"; '
                f'printf "%s\\n%s\\n%s\\n" '
                f'"$(read_yaml_scalar planner_python {sample})" '
                f'"$(read_yaml_scalar overlay_root {sample})" '
                f'"$(read_yaml_scalar use_overlays {sample})"'
            )
            proc = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=True)
            lines = proc.stdout.splitlines()
            self.assertEqual(lines, ["/opt/py#1/bin/python", ".runtime-cache/ov#2", "false"])

    def test_plan_cli_with_overrides_outputs_json_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = _create_mini_workspace(Path(tmp))
            buf = io.StringIO()
            with (
                patch("exp_runner.cli.main.find_workspace_root", return_value=ws),
                contextlib.redirect_stdout(buf),
            ):
                rc = cli_main(
                    [
                        "plan",
                        "demo/base.yaml",
                        "--gpus",
                        "0,3",
                        "--workers",
                        "2",
                        "--tasks-override",
                        "t0,t2",
                        "--name",
                        "cli_plan_demo",
                    ]
                )
            self.assertEqual(rc, 0)
            plan = json.loads(buf.getvalue())
            self.assertEqual(plan["name"], "cli_plan_demo")
            self.assertEqual(plan["gpus"], [0, 3])
            self.assertEqual(plan["units_count"], 2)
            self.assertEqual(plan["cli_overrides"]["tasks_override"], ["t0", "t2"])


if __name__ == "__main__":
    unittest.main()
