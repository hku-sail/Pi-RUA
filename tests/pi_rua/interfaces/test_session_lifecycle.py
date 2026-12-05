"""Unit tests for Session lifecycle, pure prompt caching, single-pass tool assembly, CLI exit codes, and episode_entry."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from pi_rua.core.episode_spec import EpisodeRunSpec, ModelEndpointSpec
from pi_rua.core.integration_contracts import EpisodeOutcome, IntegrationSpec
from pi_rua.core.resolver import resolve_harness
from pi_rua.core.tool_contracts import ToolOutput, ToolProvider, tool
from pi_rua.embodied.registry import default_tool_config_registry
from pi_rua.interfaces import assembly as assembly_mod
from pi_rua.interfaces import episode_entry
from pi_rua.interfaces import session as session_mod
from pi_rua.interfaces.config import SessionConfig
from pi_rua.runtime.artifacts.assets import RESOLVED_HARNESS_FILENAME, freeze_assets
from pi_rua.runtime.artifacts.records import RunResult
from pi_rua.runtime.context.prompt import Prompt


class _CountingProvider(ToolProvider):
    provider_id = "counting"
    group = "@skills"

    def __init__(self) -> None:
        self.get_tools_calls = 0

    def get_tools(self):  # type: ignore[override]
        self.get_tools_calls += 1
        return super().get_tools()

    @tool(description="Observe scene", readonly=True)
    def capture_scene(self) -> ToolOutput:
        return ToolOutput(extra={"ok": True})


class _FakeEpisode:
    def __init__(self) -> None:
        self.instruction = "default fake instruction"
        self.description = None


class _FakeIntegrationSession:
    def __init__(self, provider: _CountingProvider) -> None:
        self._provider = provider
        self.episode = _FakeEpisode()
        self.started = False
        self.closed = False
        self.finalize_calls = 0

    @property
    def tool_providers(self) -> tuple[ToolProvider, ...]:
        return (self._provider,)

    def task_succeeded(self) -> bool | None:
        return True

    def start(self) -> None:
        self.started = True

    def finalize(self, *, agent_result: object, error: str | None) -> EpisodeOutcome:
        self.finalize_calls += 1
        return EpisodeOutcome(success=True, accepted=True)

    def close(self) -> None:
        self.closed = True


def _make_bundle(root: Path, *, enable_workspace: bool = False) -> Path:
    ws = root / "ws"
    (ws / "context" / "prompts").mkdir(parents=True, exist_ok=True)
    (ws / "context" / "prompts" / "core.md").write_text("# Core\n", encoding="utf-8")
    mcp_tools: dict[str, object] = {
        "view_env_state": False,
        "capture_scene": True,
        "locate": False,
        "move": False,
        "grasp": False,
        "release": False,
        "hold": False,
        "finish": False,
    }
    if enable_workspace:
        mcp_tools["read_text_file"] = True
    raw = {
        "schema_version": 2,
        "name": "lifecycle_test",
        "agent": {"backend": "codex", "sdk_tools": {"mode": "mcp_only"}},
        "prompts": {"core_file": "context/prompts/core.md", "system_files": []},
        "skills": {"enabled": False},
        "mcp_tools": mcp_tools,
        "sensors": {
            "cameras": ["agentview"],
            "image_size": 256,
            "depth": False,
            "calibration": {"intrinsics": False, "extrinsics": False},
        },
        "telemetry": {"level": "off", "save_exchanges": False, "strict_startup_audit": False},
    }
    reg = default_tool_config_registry()
    resolved = resolve_harness(
        raw,
        benchmark={"cameras": ["agentview"], "image_size": 256},
        model={"model": "test-model", "provider_profile": "passthrough.responses"},
        tool_registry=reg,
    )
    bundle_dir = root / f"bundle_ws_{enable_workspace}"
    freeze_assets(resolved, workspace_root=ws, run_dir=bundle_dir)
    return bundle_dir / RESOLVED_HARNESS_FILENAME


class SessionLifecycleAndCliTests(unittest.TestCase):
    def test_session_start_pure_prompt_single_get_tools_conditional_workspace_and_idempotent_close(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle_path = _make_bundle(root, enable_workspace=False)
            provider = _CountingProvider()
            fake_int_session = _FakeIntegrationSession(provider)
            fake_spec = IntegrationSpec(
                name="robouse",
                create_session=lambda _ctx: fake_int_session,
            )

            class _FakeMod:
                @staticmethod
                def get_integration_spec() -> IntegrationSpec:
                    return fake_spec

            audit_calls = 0
            prompt_builds = 0

            def fake_audit(**kwargs: object) -> None:
                nonlocal audit_calls
                audit_calls += 1

            def fake_prompt_builder(_ctx: object) -> Prompt:
                nonlocal prompt_builds
                prompt_builds += 1
                return Prompt(system="sys", user="usr")

            sc = SessionConfig(
                integration="robouse",
                harness_spec=bundle_path,
                env_url="http://127.0.0.1:18780",
                agent=None,
                output_dir=root / "out",
            )
            resolved = sc.resolve()
            sess = session_mod.Session(resolved)
            self.assertFalse(sess.events.history_enabled)

            with (
                patch.object(assembly_mod, "load_integration", return_value=_FakeMod()),
                patch.object(assembly_mod, "get_prompt_builder", return_value=fake_prompt_builder),
                patch.object(assembly_mod, "_write_effective_audit_artifacts", side_effect=fake_audit),
            ):
                sess.start()

            # 1. Provider.get_tools() called ONCE during assembly; WorkspaceProvider NOT registered.
            self.assertEqual(provider.get_tools_calls, 1)
            assert sess._assembly is not None
            provider_ids = [p.provider_id for p, _ in sess._assembly.cached_provider_tools]
            self.assertNotIn("workspace", provider_ids)

            # 2. Startup built prompt ONCE and audited ONCE after attaching EventJsonlSubscriber.
            self.assertEqual(prompt_builds, 1)
            self.assertEqual(audit_calls, 1)

            # 3. Repeated session.prompt reads are 100% pure (zero re-build, zero re-audit, zero re-write).
            effective_prompt_file = sess.session_dir / "effective_prompt.md"
            mtime_before = effective_prompt_file.stat().st_mtime_ns if effective_prompt_file.exists() else None
            p1 = sess.prompt
            p2 = sess.prompt
            p3 = sess.prompt
            self.assertIs(p1, p2)
            self.assertIs(p2, p3)
            self.assertEqual(prompt_builds, 1)
            self.assertEqual(audit_calls, 1)
            if mtime_before is not None:
                self.assertEqual(effective_prompt_file.stat().st_mtime_ns, mtime_before)

            # 4. Events persisted to trajectory.jsonl include SessionOpened.
            sess.close()
            sess.close()  # Strictly idempotent!
            self.assertEqual(fake_int_session.finalize_calls, 1)
            events_path = sess.session_dir / "trajectory.jsonl"
            self.assertTrue(events_path.is_file())
            event_types = [
                json.loads(line)["type"]
                for line in events_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertIn("SessionOpened", event_types)

    def test_run_cli_preserves_exit_code_and_sigint_130(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle_path = _make_bundle(root, enable_workspace=False)
            resolved = SessionConfig(
                integration="robouse",
                harness_spec=bundle_path,
                env_url="http://127.0.0.1:18780",
                agent=None,
                output_dir=root / "out",
            ).resolve()

            # Case 1: KeyboardInterrupt during run_agent with result=None exits 130 (never 0!).
            class _InterruptSession:
                result: RunResult | None = None

                def start(self) -> None:
                    return None

                def run_agent(self) -> RunResult:
                    raise KeyboardInterrupt()

                def finish(self, *, error: str | None = None) -> None:
                    return None

            with (
                patch.object(session_mod.Session, "_from_resolved", return_value=_InterruptSession()),
                self.assertRaises(SystemExit) as ctx,
            ):
                session_mod._run_cli(resolved)
            self.assertEqual(ctx.exception.code, 130)

            # Case 2: Non-zero exit_code from startup failure result is preserved.
            fake_fail_result = RunResult(
                session_dir=root,
                record={
                    "task_success": None,
                    "accepted": False,
                    "retryable": False,
                    "agent_finished": False,
                    "failure_category": "session_start_failed",
                    "error": "boom",
                },
                exit_code=42,
            )

            class _StartFailSession:
                result: RunResult | None = fake_fail_result

                def start(self) -> None:
                    raise RuntimeError("boom")

            with (
                patch.object(session_mod.Session, "_from_resolved", return_value=_StartFailSession()),
                self.assertRaises(SystemExit) as ctx2,
            ):
                session_mod._run_cli(resolved)
            self.assertEqual(ctx2.exception.code, 42)

    def test_episode_entry_narrow_parser_error_and_timeout_fallback_pgid_cleanup(self) -> None:
        # Internal TypeError must NOT be swallowed by parser.error() (exit code 2).
        with (
            patch.object(episode_entry, "load_episode_spec", side_effect=TypeError("internal bug")),
            self.assertRaisesRegex(TypeError, "internal bug"),
        ):
            episode_entry.main(["--episode-spec", "fake.json"])

        # Missing file IS mapped cleanly to parser.error() -> SystemExit(2).
        with self.assertRaises(SystemExit) as ctx:
            episode_entry.main(["--episode-spec", "/nonexistent/path/episode_spec.json"])
        self.assertEqual(ctx.exception.code, 2)

        # Fallback _run_with_timeout survives BrokenPipeError when child exits before reading stdin.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle_path = _make_bundle(root)
            spec = EpisodeRunSpec(
                harness_bundle_path=str(bundle_path),
                integration="robouse",
                task="t",
                output_dir=str(root / "out"),
                env_url="http://127.0.0.1:18780",
                model=ModelEndpointSpec(model="test-model", provider_url="http://127.0.0.1:9999"),
            )

            class _BrokenPipeStdin:
                def write(self, _data: bytes) -> int:
                    raise BrokenPipeError("child exited early")

                def close(self) -> None:
                    return None

            class _FakeChild:
                pid = 999999
                stdin = _BrokenPipeStdin()

                def wait(self, timeout: float | None = None) -> int:
                    return 7

                def poll(self) -> int:
                    return 7

            with (
                patch.object(episode_entry.shutil, "which", return_value=None),
                patch.object(episode_entry.subprocess, "Popen", return_value=_FakeChild()),
            ):
                rc = episode_entry._run_with_timeout(spec, "-", timeout_s=5)
            self.assertEqual(rc, 7)

            # Verify fallback real subprocess exits cleanly with 124 on timeout without leaking child.
            orig_popen = episode_entry.subprocess.Popen

            def _spawn_sleeper(*_args: object, **_kwargs: object) -> object:
                return orig_popen(
                    [sys.executable, "-c", "import time; time.sleep(60)"],
                    start_new_session=True,
                )

            with (
                patch.object(episode_entry.shutil, "which", return_value=None),
                patch.object(episode_entry.subprocess, "Popen", side_effect=_spawn_sleeper),
            ):
                rc_timeout = episode_entry._run_with_timeout(spec, str(bundle_path), timeout_s=1)
            self.assertEqual(rc_timeout, 124)

    def test_episode_entry_sigterm_stdin_supervision_grandchild_reap_exit_codes_and_permission_error(self) -> None:
        # R1 #22: PermissionError maps cleanly to parser.error() -> SystemExit(2).
        with (
            patch.object(episode_entry, "load_episode_spec", side_effect=PermissionError("access denied")),
            self.assertRaises(SystemExit) as perm_ctx,
        ):
            episode_entry.main(["--episode-spec", "unreadable.json"])
        self.assertEqual(perm_ctx.exception.code, 2)

        # R1 #10: Negative signal exit codes map to POSIX 128 + N.
        self.assertEqual(episode_entry._normalize_exit_code(0), 0)
        self.assertEqual(episode_entry._normalize_exit_code(124), 124)
        self.assertEqual(episode_entry._normalize_exit_code(-2), 130)
        self.assertEqual(episode_entry._normalize_exit_code(-9), 137)
        self.assertEqual(episode_entry._normalize_exit_code(-15), 143)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle_path = _make_bundle(root)
            spec = EpisodeRunSpec(
                harness_bundle_path=str(bundle_path),
                integration="robouse",
                task="t",
                output_dir=str(root / "out"),
                env_url="http://127.0.0.1:18780",
                model=ModelEndpointSpec(model="test-model", provider_url="http://127.0.0.1:9999"),
            )

            # R1 #10: from_stdin=True with GNU timeout uses Popen(start_new_session=True), NOT subprocess.run,
            # and normalizes negative return codes.
            class _SignalKilledChild:
                pid = 999998
                stdin = None

                def wait(self, timeout: float | None = None) -> int:
                    return -signal.SIGKILL

                def poll(self) -> int:
                    return -signal.SIGKILL

            popen_kwargs: dict[str, object] = {}

            def _fake_popen(*_args: object, **kwargs: object) -> object:
                popen_kwargs.update(kwargs)
                return _SignalKilledChild()

            with (
                patch.object(episode_entry.shutil, "which", return_value="/usr/bin/timeout"),
                patch.object(episode_entry.subprocess, "Popen", side_effect=_fake_popen),
                patch.object(episode_entry.subprocess, "run", side_effect=AssertionError("subprocess.run forbidden")),
            ):
                rc_sig = episode_entry._run_with_timeout(spec, "-", timeout_s=5)
            self.assertEqual(rc_sig, 128 + int(signal.SIGKILL))
            self.assertTrue(popen_kwargs.get("start_new_session"))

            # R1 #10: _terminate_child_group kills surviving grandchildren even AFTER child leader exits.
            grandchild_pid_file = root / "grandchild.pid"
            child_script = (
                "import pathlib, subprocess, sys; "
                "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                f"pathlib.Path({str(grandchild_pid_file)!r}).write_text(str(p.pid), encoding='utf-8')"
            )
            leader = subprocess.Popen([sys.executable, "-c", child_script], start_new_session=True)
            saved_pgid = leader.pid
            leader.wait(timeout=5)
            self.assertIsNotNone(leader.poll())
            gc_pid = int(grandchild_pid_file.read_text(encoding="utf-8").strip())
            # Grandchild is alive right now despite leader having exited!
            os.kill(gc_pid, 0)
            episode_entry._terminate_child_group(leader, pgid=saved_pgid, grace_s=1.0)
            # Poll briefly until kernel finishes reaping the killed grandchild.
            deadline = time.monotonic() + 2.0
            alive = True
            while time.monotonic() < deadline:
                try:
                    os.kill(gc_pid, 0)
                except ProcessLookupError:
                    alive = False
                    break
                time.sleep(0.02)
            self.assertFalse(alive, f"Surviving grandchild pid={gc_pid} was not terminated")

            # R1 #10: SIGTERM sent to _run_with_timeout tears down child pgrp and returns 143.
            child_pid_box: list[int] = []
            orig_popen = subprocess.Popen

            def _spawn_sleeper_record(*_args: object, **_kwargs: object) -> subprocess.Popen[bytes]:
                p = orig_popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
                child_pid_box.append(p.pid)
                return p

            def _send_sigterm_shortly() -> None:
                while not child_pid_box:
                    time.sleep(0.01)
                time.sleep(0.05)
                os.kill(os.getpid(), signal.SIGTERM)

            prev_handler = signal.getsignal(signal.SIGTERM)
            sender = threading.Thread(target=_send_sigterm_shortly, daemon=True)
            sender.start()
            try:
                with (
                    patch.object(episode_entry.shutil, "which", return_value=None),
                    patch.object(episode_entry.subprocess, "Popen", side_effect=_spawn_sleeper_record),
                ):
                    rc_term = episode_entry._run_with_timeout(spec, str(bundle_path), timeout_s=30)
            finally:
                sender.join(timeout=2.0)
            self.assertEqual(rc_term, 128 + int(signal.SIGTERM))
            self.assertEqual(signal.getsignal(signal.SIGTERM), prev_handler)
            self.assertEqual(len(child_pid_box), 1)
            with self.assertRaises(ProcessLookupError):
                os.kill(child_pid_box[0], 0)

    def test_session_start_keyboard_interrupt_and_assembly_startup_bridge_and_instruction_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle_path = _make_bundle(root, enable_workspace=False)

            # R1 #13 & R1 #14: KeyboardInterrupt after assembly -> user_interrupted / exit code 130,
            # AND backfilled instruction is mirrored onto assembly.resolved_config!
            captured_errors: list[str | None] = []

            class _InterruptAwareSession(_FakeIntegrationSession):
                def finalize(self, *, agent_result: object, error: str | None) -> EpisodeOutcome:
                    self.finalize_calls += 1
                    captured_errors.append(error)
                    if error == "Interrupted by user (Ctrl-C)":
                        return EpisodeOutcome(
                            success=None,
                            accepted=False,
                            failure_category="user_interrupted",
                        )
                    return EpisodeOutcome(success=None, accepted=False, failure_category="agent_error")

            provider = _CountingProvider()
            int_sess = _InterruptAwareSession(provider)
            fake_spec = IntegrationSpec(name="robouse", create_session=lambda _ctx: int_sess)

            class _FakeMod:
                @staticmethod
                def get_integration_spec() -> IntegrationSpec:
                    return fake_spec

            resolved = SessionConfig(
                integration="robouse",
                harness_spec=bundle_path,
                env_url="http://127.0.0.1:18780",
                agent=None,
                output_dir=root / "out_ki",
            ).resolve()
            sess = session_mod.Session(resolved)

            def _interrupt_on_audit(**_kwargs: object) -> None:
                raise KeyboardInterrupt()

            with (
                patch.object(assembly_mod, "load_integration", return_value=_FakeMod()),
                patch.object(assembly_mod, "get_prompt_builder", return_value=lambda _ctx: Prompt(system="s", user="u")),
                patch.object(assembly_mod, "_write_effective_audit_artifacts", side_effect=_interrupt_on_audit),
                self.assertRaises(KeyboardInterrupt),
            ):
                sess.start()

            self.assertEqual(captured_errors, ["Interrupted by user (Ctrl-C)"])
            assert sess.result is not None
            self.assertEqual(sess.result.exit_code, 130)
            self.assertEqual(sess.result.record["failure_category"], "user_interrupted")
            self.assertEqual(sess.result.record["error"], "Interrupted by user (Ctrl-C)")
            assert sess._assembly is not None
            self.assertEqual(sess._assembly.resolved_config.instruction, "default fake instruction")

            # R1 #14: assembly.py except BaseException preserves bridge mutations (_episode_identity, camera_depth_enabled)
            # in result.json when startup fails after session.start()!
            class _MutatingThenFailSession(_FakeIntegrationSession):
                def __init__(self, prov: _CountingProvider, args_obj: object) -> None:
                    super().__init__(prov)
                    self._args_obj = args_obj

                def start(self) -> None:
                    super().start()
                    self._args_obj._episode_identity = {"episode_id": "ep_from_bridge", "task_id": "t7"}  # type: ignore[attr-defined]
                    self._args_obj.camera_depth_enabled = {"front": True}  # type: ignore[attr-defined]
                    raise RuntimeError("post-connect boom")

            fail_spec = IntegrationSpec(
                name="robouse",
                create_session=lambda ctx: _MutatingThenFailSession(_CountingProvider(), ctx.args),
            )

            class _FailMod:
                @staticmethod
                def get_integration_spec() -> IntegrationSpec:
                    return fail_spec

            fail_out = root / "out_fail"
            fail_cfg = SessionConfig(
                integration="robouse",
                harness_spec=bundle_path,
                env_url="http://127.0.0.1:18780",
                agent=None,
                output_dir=fail_out,
            ).resolve()
            with (
                patch.object(assembly_mod, "load_integration", return_value=_FailMod()),
                self.assertRaisesRegex(RuntimeError, "post-connect boom"),
            ):
                assembly_mod.assemble_session(fail_cfg)

            result_files = list(fail_out.glob("*/result.json"))
            self.assertEqual(len(result_files), 1)
            fail_record = json.loads(result_files[0].read_text(encoding="utf-8"))
            self.assertEqual(fail_record["episode_identity"], {"episode_id": "ep_from_bridge", "task_id": "t7"})
            self.assertEqual(
                fail_record["config"]["launch"]["camera_depth_enabled"],
                {"front": True},
            )

            # R1 #13: KeyboardInterrupt inside assemble_session writes failure_category="user_interrupted".
            class _KiStartSession(_FakeIntegrationSession):
                def start(self) -> None:
                    raise KeyboardInterrupt()

            ki_spec = IntegrationSpec(
                name="robouse",
                create_session=lambda _ctx: _KiStartSession(_CountingProvider()),
            )

            class _KiMod:
                @staticmethod
                def get_integration_spec() -> IntegrationSpec:
                    return ki_spec

            ki_out = root / "out_assemble_ki"
            ki_cfg = SessionConfig(
                integration="robouse",
                harness_spec=bundle_path,
                env_url="http://127.0.0.1:18780",
                agent=None,
                output_dir=ki_out,
            ).resolve()
            with (
                patch.object(assembly_mod, "load_integration", return_value=_KiMod()),
                self.assertRaises(KeyboardInterrupt),
            ):
                assembly_mod.assemble_session(ki_cfg)
            ki_results = list(ki_out.glob("*/result.json"))
            self.assertEqual(len(ki_results), 1)
            ki_record = json.loads(ki_results[0].read_text(encoding="utf-8"))
            self.assertEqual(ki_record["failure_category"], "user_interrupted")
            self.assertEqual(ki_record["error"], "Interrupted by user (Ctrl-C)")


if __name__ == "__main__":
    unittest.main()
