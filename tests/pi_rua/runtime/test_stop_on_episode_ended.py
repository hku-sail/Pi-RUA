"""Tests for ExecutionPolicy.stop_on_episode_ended across config, Codex, Claude, and artifacts."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pi_rua.core.spec import ExecutionPolicy
from pi_rua.interfaces.config import _base_runtime_defaults, apply_frozen_bundle_to_args
from pi_rua.runtime.agents.claude_code.agent import ClaudeCodeAgent
from pi_rua.runtime.agents.claude_code.artifacts import (
    finalize_model_records as finalize_claude_records,
)
from pi_rua.runtime.agents.claude_code.config import ClaudeConfig
from pi_rua.runtime.agents.claude_code.events import tool_result_reports_episode_ended
from pi_rua.runtime.agents.codex.agent import _consume_main_turn
from pi_rua.runtime.agents.codex.artifacts import (
    finalize_model_records as finalize_codex_records,
)
from pi_rua.runtime.agents.codex.config import CodexConfig
from pi_rua.runtime.agents.codex.events import CodexAgentEventAdapter
from pi_rua.runtime.agents.contracts import AgentResult
from pi_rua.runtime.context.prompt import Prompt


class _FakeTurn:
    def __init__(self, events, *, raise_after_interrupt: bool = False):
        self._events = list(events)
        self._raise_after_interrupt = raise_after_interrupt
        self.interrupted = False
        self.consumed = 0

    def interrupt(self):
        self.interrupted = True

    def stream(self):
        for ev in self._events:
            self.consumed += 1
            yield ev
            if self.interrupted and self._raise_after_interrupt:
                raise RuntimeError("stream closed after interrupt")


class _FakeGateway:
    def __init__(self, records):
        self.trace_records = list(records)
        self.reports = []

    def persist_report(self, report):
        self.reports.append(report)


def _mcp_tool_event(
    tool: str,
    payload: dict,
    *,
    arguments: dict | None = None,
    thread_id: str = "main_thread",
) -> dict:
    return {
        "method": "item/completed",
        "payload": {
            "thread_id": thread_id,
            "item": {
                "type": "mcpToolCall",
                "tool": tool,
                "status": "completed",
                "arguments": arguments or {},
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload)}],
                    "isError": False,
                },
            },
        },
    }


def _turn_completed_event(status: str = "completed") -> dict:
    return {
        "method": "turn/completed",
        "payload": {"turn": {"status": status, "error": None}},
    }


class StopOnEpisodeEndedConfigTests(unittest.TestCase):
    def test_execution_policy_defaults_and_serialization_invariance(self):
        default_exec = ExecutionPolicy()
        self.assertFalse(default_exec.stop_on_episode_ended)
        self.assertNotIn("stop_on_episode_ended", default_exec.model_dump(mode="json"))

        enabled_exec = ExecutionPolicy(stop_on_episode_ended=True)
        self.assertTrue(enabled_exec.stop_on_episode_ended)
        self.assertIs(enabled_exec.model_dump(mode="json")["stop_on_episode_ended"], True)

    def test_config_options_propagate_stop_on_episode_ended(self):
        args = SimpleNamespace(**_base_runtime_defaults())
        args.model = "deepseek"
        args.provider_url = "http://127.0.0.1:9999/v1"
        self.assertFalse(CodexConfig.config_options(args)["stop_on_episode_ended"])
        self.assertFalse(ClaudeConfig.config_options(args)["stop_on_episode_ended"])

        args.stop_on_episode_ended = True
        self.assertTrue(CodexConfig.config_options(args)["stop_on_episode_ended"])
        self.assertTrue(ClaudeConfig.config_options(args)["stop_on_episode_ended"])

    def test_apply_frozen_bundle_sets_stop_on_episode_ended(self):
        from pi_rua.core.resolver import resolve_harness
        from pi_rua.runtime.artifacts.assets import RESOLVED_HARNESS_FILENAME, freeze_assets, load_and_verify_bundle

        base_proto = {
            "schema_version": 2,
            "name": "test_stop_proto",
            "agent": {"backend": "codex", "sdk_tools": {"mode": "mcp_only"}},
            "prompts": {"system_files": ["prompts/core.md"]},
            "skills": {"enabled": False},
            "mcp_tools": {"capture_scene": True, "locate": False, "move": True, "finish": True},
            "sensors": {"cameras": ["agentview"], "depth": False},
            "presentation": {"mode": "compact"},
            "execution": {"context_policy": "identity"},
        }
        bench = {
            "name": "libero",
            "integration": "libero",
            "cameras": ["agentview"],
            "depth": False,
        }
        model = {"agent_backend": "codex", "model": "deepseek"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            (ws / "prompts").mkdir(parents=True)
            (ws / "prompts" / "core.md").write_text("core prompt\n", encoding="utf-8")

            r_omitted = resolve_harness(base_proto, benchmark=bench, model=model)
            r_false = resolve_harness(
                base_proto,
                benchmark=bench,
                model=model,
                harness_overrides={"execution": {"stop_on_episode_ended": False}},
            )
            r_true = resolve_harness(
                base_proto,
                benchmark=bench,
                model=model,
                harness_overrides={"execution": {"stop_on_episode_ended": True}},
            )
            b_omitted = freeze_assets(r_omitted, workspace_root=ws, run_dir=root / "run_omitted")
            b_false = freeze_assets(r_false, workspace_root=ws, run_dir=root / "run_false")
            b_true = freeze_assets(r_true, workspace_root=ws, run_dir=root / "run_true")

            self.assertEqual(b_omitted.harness_sha256, b_false.harness_sha256)
            self.assertNotEqual(b_true.harness_sha256, b_omitted.harness_sha256)

            reloaded_true = load_and_verify_bundle(root / "run_true" / RESOLVED_HARNESS_FILENAME)
            self.assertTrue(reloaded_true.resolved.execution.stop_on_episode_ended)

            args = SimpleNamespace(**_base_runtime_defaults())
            apply_frozen_bundle_to_args(reloaded_true, root / "run_true" / RESOLVED_HARNESS_FILENAME, args)
            self.assertTrue(args.stop_on_episode_ended)


class CodexStopOnEpisodeEndedTests(unittest.TestCase):
    def _make_state(self):
        return {
            "texts": [],
            "turns": 0,
            "tool_calls": 0,
            "steps": 0,
            "finish_request": None,
            "episode_ended": False,
            "continuations": 0,
            "pending_reasoning": False,
        }

    def test_disabled_keeps_consuming_after_episode_ended(self):
        adapter = CodexAgentEventAdapter()
        adapter.set_main_agent("main_thread")
        state = self._make_state()
        turn = _FakeTurn(
            [
                _mcp_tool_event("move", {"call_ok": True, "state": {"ended": True}}),
                _mcp_tool_event("release", {"call_ok": False, "error": "The episode is not available"}),
                _turn_completed_event(),
            ]
        )
        _consume_main_turn(turn, state, state["texts"], 0, None, adapter, stop_on_episode_ended=False)
        self.assertTrue(state["episode_ended"])
        self.assertIsNone(state.get("stop_reason"))
        self.assertFalse(turn.interrupted)
        self.assertEqual(turn.consumed, 3)

    def test_enabled_interrupts_immediately_on_native_episode_end(self):
        adapter = CodexAgentEventAdapter()
        adapter.set_main_agent("main_thread")
        state = self._make_state()
        turn = _FakeTurn(
            [
                _mcp_tool_event(
                    "move",
                    {"call_ok": True, "state": {"ended": True}, "feedback": {"stop_reason": "native_end"}},
                ),
                _mcp_tool_event("release", {"call_ok": False, "error": "The episode is not available"}),
                _turn_completed_event(),
            ]
        )
        _consume_main_turn(turn, state, state["texts"], 0, None, adapter, stop_on_episode_ended=True)
        self.assertTrue(state["episode_ended"])
        self.assertEqual(state["stop_reason"], "episode_ended")
        self.assertTrue(turn.interrupted)
        self.assertEqual(turn.consumed, 1)
        self.assertEqual(state["tool_calls"], 1)

    def test_enabled_does_not_interrupt_finish_or_terminal_submit_subtask(self):
        adapter = CodexAgentEventAdapter()
        adapter.set_main_agent("main_thread")
        state = self._make_state()
        turn = _FakeTurn(
            [
                _mcp_tool_event(
                    "submit_subtask",
                    {"call_ok": True, "ended": True, "submitted": True},
                    arguments={"summary": "chain done"},
                ),
                _turn_completed_event(),
            ]
        )
        _consume_main_turn(turn, state, state["texts"], 0, None, adapter, stop_on_episode_ended=True)
        self.assertTrue(state["episode_ended"])
        self.assertEqual(state["finish_request"], {"summary": "chain done"})
        self.assertIsNone(state.get("stop_reason"))
        self.assertFalse(turn.interrupted)

    def test_codex_artifacts_ignores_aborted_tail_exchange_on_episode_ended(self):
        records = [
            {
                "index": 0,
                "thread_id": "t_main",
                "status": 200,
                "complete": True,
                "started_at": 1.0,
                "finished_at": 2.0,
            },
            {
                # Raced next request interrupted by turn.interrupt()
                "index": 1,
                "thread_id": "t_main",
                "status": None,
                "complete": False,
                "started_at": 2.1,
                "finished_at": None,
                "error": None,
            },
        ]
        gw = _FakeGateway(records)
        res = AgentResult(success=True, stop_reason="episode_ended", main_thread_id="t_main")
        with tempfile.TemporaryDirectory() as tmp:
            finalize_codex_records(gw, res, Path(tmp), None)
        self.assertIsNone(res.provider_error)
        self.assertIsNone(res.error)

    def test_codex_artifacts_still_reports_real_provider_error(self):
        records = [
            {
                "index": 0,
                "thread_id": "t_main",
                "status": 500,
                "complete": False,
                "started_at": 1.0,
                "finished_at": 2.0,
                "error": "upstream 500",
            },
        ]
        gw = _FakeGateway(records)
        res = AgentResult(success=True, stop_reason="episode_ended", main_thread_id="t_main")
        with tempfile.TemporaryDirectory() as tmp:
            finalize_codex_records(gw, res, Path(tmp), None)
        self.assertIsNotNone(res.provider_error)
        self.assertEqual(res.provider_http_status, 500)


class ClaudeStopOnEpisodeEndedTests(unittest.TestCase):
    def test_tool_result_reports_episode_ended_variants(self):
        self.assertTrue(
            tool_result_reports_episode_ended(
                {"is_error": False, "content": [{"type": "text", "text": json.dumps({"call_ok": True, "state": {"ended": True}})}]}
            )
        )
        self.assertTrue(
            tool_result_reports_episode_ended(
                {"is_error": False, "content": json.dumps({"call_ok": True, "remaining_steps": 0})}
            )
        )
        self.assertTrue(
            tool_result_reports_episode_ended(
                {
                    "is_error": False,
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(
                                {
                                    "call_ok": True,
                                    "results": [
                                        {"output": {"call_ok": True, "feedback": {"stop_reason": "native_end"}}}
                                    ],
                                }
                            ),
                        }
                    ],
                }
            )
        )
        self.assertFalse(
            tool_result_reports_episode_ended(
                {"is_error": True, "content": [{"type": "text", "text": json.dumps({"call_ok": True, "ended": True})}]}
            )
        )
        self.assertFalse(
            tool_result_reports_episode_ended(
                {"is_error": False, "content": [{"type": "text", "text": json.dumps({"call_ok": False, "ended": True})}]}
            )
        )

    def test_claude_agent_breaks_early_when_stop_on_episode_ended_enabled(self):
        class _FakeBinding:
            thread_id = "claude_main"
            tool_names = set()
            main_agent_only_tools = frozenset()

            def tool_result(self, call_id, failed=False):
                return None

            def cancel(self):
                return None

        class _FakeExecutor:
            def get_tool_schemas(self):
                return [{"name": "move", "description": "move", "input_schema": {"type": "object"}}]

            def get_tool_metadata(self):
                return {}

        stream_yielded = []

        async def _fake_query(*, prompt, options):
            msgs = [
                {
                    "type": "AssistantMessage",
                    "message_id": "m1",
                    "content": [{"type": "ToolUseBlock", "id": "tu_1", "name": "mcp__pi_rua__move", "input": {}}],
                },
                {
                    "type": "UserMessage",
                    "content": [
                        {
                            "type": "ToolResultBlock",
                            "tool_use_id": "tu_1",
                            "is_error": False,
                            "content": [{"type": "text", "text": json.dumps({"call_ok": True, "state": {"ended": True}})}],
                        }
                    ],
                },
                {
                    "type": "AssistantMessage",
                    "message_id": "m2",
                    "content": [{"type": "ToolUseBlock", "id": "tu_2", "name": "mcp__pi_rua__release", "input": {}}],
                },
                {"type": "ResultMessage", "subtype": "success", "is_error": False, "terminal_reason": "completed"},
            ]
            for m in msgs:
                stream_yielded.append(m["type"])
                yield m

        fake_sdk = types.ModuleType("claude_agent_sdk")
        fake_sdk.ClaudeAgentOptions = lambda **kw: SimpleNamespace(**kw)
        fake_sdk.HookMatcher = lambda **kw: SimpleNamespace(**kw)
        fake_sdk.query = _fake_query
        fake_sdk.tool = lambda name, desc, schema: (lambda fn: fn)
        fake_sdk.create_sdk_mcp_server = lambda **kw: SimpleNamespace(**kw)

        agent = ClaudeCodeAgent(model="sonnet", stop_on_episode_ended=True)
        agent._binding = _FakeBinding()
        with (
            patch.dict(sys.modules, {"claude_agent_sdk": fake_sdk}),
            patch("pi_rua.runtime.agents.claude_code.tools.ClaudeTools.server", return_value={"type": "sdk"}),
        ):
            res = asyncio.run(
                agent._run_async(
                    Prompt(system="sys", user="usr"),
                    "task",
                    _FakeExecutor(),
                    0,
                    None,
                    None,
                    None,
                )
            )
        self.assertIsNone(res.error)
        self.assertTrue(res.success)
        self.assertEqual(res.stop_reason, "episode_ended")
        self.assertEqual(res.tool_calls, 1)
        self.assertEqual(stream_yielded, ["AssistantMessage", "UserMessage"])

    def test_claude_artifacts_ignores_aborted_tail_exchange_on_episode_ended(self):
        records = [
            {
                "index": 0,
                "status": 200,
                "complete": True,
                "started_at": 1.0,
                "finished_at": 2.0,
            },
            {
                "index": 1,
                "status": 200,
                "complete": False,
                "client_disconnected": True,
                "provider_complete": True,
                "response_error": None,
                "error": None,
                "started_at": 2.1,
                "finished_at": 2.2,
            },
        ]
        gw = _FakeGateway(records)
        res = AgentResult(success=True, stop_reason="episode_ended", main_thread_id="claude_main")
        with tempfile.TemporaryDirectory() as tmp:
            finalize_claude_records(gw, res, Path(tmp), None)
        self.assertIsNone(res.provider_error)
        self.assertIsNone(res.error)


if __name__ == "__main__":
    unittest.main()
