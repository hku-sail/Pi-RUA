"""Unit and live subprocess integration tests for the Pi Coding Agent (`pi_agent`) backend."""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import tempfile
import threading
import unittest
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from PIL import Image

from pi_rua.core.constants import CONTINUATION_NUDGE_PREFIX, MCP_CALL_ID_META_KEY, MCP_TOOL_PREFIX
from pi_rua.core.events import (
    AgentActivity,
    AgentRunStarted,
    AssistantText,
    ContextCompacted,
    ErrorEvent,
    ReasoningSummary,
    ToolCall,
    ToolCallBatch,
    ToolResult,
)
from pi_rua.core.harness_spec import AgentPolicy, SdkToolsPolicy
from pi_rua.core.tool_contracts import (
    TOOL_TAG_COMPLETION,
    ImageAttachment,
    ToolDef,
    ToolMetadata,
    ToolOutput,
)
from pi_rua.runtime.agents import create_agent, get_agent_backend
from pi_rua.runtime.agents.contracts import AgentResult
from pi_rua.runtime.agents.pi_agent import (
    PI_AGENT_ENV_STRIP_EXACT,
    PiAgent,
    PiAgentConfig,
    PiAgentEventAdapter,
    PiAgentResponsesBinding,
    PiRunState,
    bare_tool_name,
    build_isolated_env,
    discover_completion_tools,
    extract_responses_tool_calls,
    finalize_model_records,
    normalize_pi_responses_request,
    normalize_tool_call_id,
    parse_lf_jsonl_buffer,
    resolve_pi_binary,
    strip_trailing_cwd,
    tool_result_completed_ok,
    tool_result_reports_episode_ended,
    validate_pi_binary,
)
from pi_rua.runtime.agents.policy import resolve_backend_policy
from pi_rua.runtime.artifacts.store import ArtifactStore
from pi_rua.runtime.context.prompt import Prompt
from pi_rua.runtime.events import EventBus
from pi_rua.runtime.execution import ParallelToolExecutor, connect_execution_events
from pi_rua.runtime.provider.gateway import ProviderGateway
from pi_rua.runtime.tools.toolkit import Toolkit


def _find_live_pi_binary() -> str | None:
    try:
        return resolve_pi_binary()
    except (FileNotFoundError, ValueError):
        return shutil.which("pi")


def _make_tool_def(
    name: str,
    description: str,
    input_schema: dict[str, Any],
    handler: Callable[..., ToolOutput],
    *,
    metadata: ToolMetadata | None = None,
) -> ToolDef:
    return ToolDef(
        name=name,
        spec={"name": name, "description": description, "input_schema": input_schema},
        handler=handler,
        metadata=metadata or ToolMetadata(),
    )


def _make_png_bytes(color: tuple[int, int, int] = (255, 0, 0)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _sse_response_bytes(
    *,
    response_id: str,
    model: str,
    output_items: list[dict[str, Any]],
    usage: dict[str, Any] | None = None,
    status: str = "completed",
) -> bytes:
    """Encode an OpenAI Responses SSE event stream accepted by `pi-coding-agent` 1.8.0."""
    effective_usage = usage or {
        "input_tokens": 120,
        "output_tokens": 35,
        "total_tokens": 155,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 5},
    }
    events: list[dict[str, Any]] = [
        {
            "type": "response.created",
            "response": {"id": response_id, "object": "response", "status": "in_progress", "model": model},
        }
    ]
    for idx, item in enumerate(output_items):
        item_type = item.get("type")
        if item_type == "reasoning":
            events.append({"type": "response.output_item.added", "output_index": idx, "item": {**item, "summary": []}})
            for part in item.get("summary") or ():
                if isinstance(part, dict) and part.get("text"):
                    events.append(
                        {
                            "type": "response.reasoning_summary_text.delta",
                            "output_index": idx,
                            "delta": part["text"],
                        }
                    )
            events.append({"type": "response.output_item.done", "output_index": idx, "item": item})
        elif item_type == "message":
            events.append(
                {
                    "type": "response.output_item.added",
                    "output_index": idx,
                    "item": {**item, "content": [], "status": "in_progress"},
                }
            )
            for part in item.get("content") or ():
                if isinstance(part, dict) and part.get("text"):
                    events.append(
                        {
                            "type": "response.output_text.delta",
                            "output_index": idx,
                            "delta": part["text"],
                        }
                    )
            events.append({"type": "response.output_item.done", "output_index": idx, "item": item})
        elif item_type == "function_call":
            args_str = item.get("arguments", "{}")
            events.append(
                {
                    "type": "response.output_item.added",
                    "output_index": idx,
                    "item": {**item, "arguments": "", "status": "in_progress"},
                }
            )
            if args_str:
                events.append(
                    {
                        "type": "response.function_call_arguments.delta",
                        "output_index": idx,
                        "delta": args_str,
                    }
                )
            events.append(
                {
                    "type": "response.function_call_arguments.done",
                    "output_index": idx,
                    "arguments": args_str,
                }
            )
            events.append({"type": "response.output_item.done", "output_index": idx, "item": item})
        else:
            events.append({"type": "response.output_item.done", "output_index": idx, "item": item})

    events.append(
        {
            "type": "response.completed",
            "response": {
                "id": response_id,
                "object": "response",
                "status": status,
                "model": model,
                "output": output_items,
                "usage": effective_usage,
            },
        }
    )

    chunks = [f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n" for ev in events]
    return "".join(chunks).encode("utf-8")


class _MockResponsesServer:
    """Local threaded mock OpenAI Responses HTTP/SSE server for live `pi` integration tests."""

    def __init__(
        self,
        handler: Callable[[int, dict[str, Any], dict[str, str]], bytes],
    ) -> None:
        self._handler = handler
        self.requests: list[dict[str, Any]] = []
        self.headers: list[dict[str, str]] = []
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/v1"

    def start(self) -> str:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                with parent._lock:
                    turn_index = len(parent.requests)
                    parent.requests.append(payload)
                    parent.headers.append(hdrs)
                body = parent._handler(turn_index, payload, hdrs)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None


class _FakeGateway:
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.trace_records = list(records)
        self.reports: list[dict[str, Any]] = []

    def persist_report(self, report: dict[str, Any]) -> None:
        self.reports.append(report)


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


class TestPiAgentConfig(unittest.TestCase):
    def test_registry_resolves_pi_agent_and_protocol(self) -> None:
        backend_cls = get_agent_backend("pi_agent")
        self.assertIs(backend_cls, PiAgent)
        self.assertEqual(backend_cls.model_protocol, "responses")
        agent = create_agent("pi_agent", model="test-model", thinking_level="medium")
        self.assertIsInstance(agent, PiAgent)

    def test_cli_arguments_and_resolve_defaults(self) -> None:
        parser = argparse.ArgumentParser()
        PiAgentConfig.add_cli_arguments(parser)
        parsed = parser.parse_args(
            [
                "--pi-thinking-level",
                "high",
                "--pi-startup-timeout-s",
                "30",
                "--pi-mcp-timeout-s",
                "900",
                "--no-pi-auto-compaction",
            ]
        )
        parsed.reasoning_effort = None
        parsed.provider_url = "http://127.0.0.1:8000/v1"
        PiAgentConfig.resolve_defaults(parsed)
        self.assertEqual(parsed.pi_thinking_level, "high")
        self.assertEqual(parsed.pi_startup_timeout_s, 30.0)
        self.assertEqual(parsed.pi_mcp_timeout_s, 900)
        self.assertIs(parsed.pi_auto_compaction, False)

        # Fallback mapping from reasoning_effort when pi_thinking_level is unset.
        ns = SimpleNamespace(reasoning_effort="xhigh", provider_url="http://127.0.0.1:8000/v1")
        PiAgentConfig.resolve_defaults(ns)
        self.assertEqual(ns.pi_thinking_level, "xhigh")
        self.assertEqual(ns.pi_startup_timeout_s, 60.0)
        self.assertEqual(ns.pi_mcp_timeout_s, 10800)

    def test_validate_config_rejects_invalid_inputs(self) -> None:
        def make_args(**overrides: Any) -> SimpleNamespace:
            base: dict[str, Any] = {
                "pi_thinking_level": "off",
                "pi_binary": None,
                "pi_startup_timeout_s": 60.0,
                "pi_mcp_timeout_s": 10800,
                "pi_auto_compaction": None,
                "context_policy": "identity",
                "provider_url": "http://127.0.0.1:8080/v1",
            }
            base.update(overrides)
            return SimpleNamespace(**base)

        # Valid config passes.
        PiAgentConfig.validate_config(make_args(), set())

        with self.assertRaisesRegex(ValueError, "Codex-specific"):
            PiAgentConfig.validate_config(make_args(), {"--codex-base-prompt"})
        with self.assertRaisesRegex(ValueError, "Claude Code"):
            PiAgentConfig.validate_config(make_args(), {"--claude-effort"})
        with self.assertRaisesRegex(ValueError, "thinking-level"):
            PiAgentConfig.validate_config(make_args(pi_thinking_level="turbo"), set())
        with self.assertRaisesRegex(ValueError, "context_policy"):
            PiAgentConfig.validate_config(make_args(context_policy="memory"), set())
        with self.assertRaisesRegex(ValueError, "provider-url"):
            PiAgentConfig.validate_config(make_args(provider_url=None), set())
        with self.assertRaisesRegex(ValueError, "HTTP or HTTPS"):
            PiAgentConfig.validate_config(make_args(provider_url="ftp://127.0.0.1/v1"), set())
        with self.assertRaisesRegex(ValueError, "startup-timeout"):
            PiAgentConfig.validate_config(make_args(pi_startup_timeout_s=-1.0), set())
        with self.assertRaisesRegex(ValueError, "mcp-timeout"):
            PiAgentConfig.validate_config(make_args(pi_mcp_timeout_s=0), set())
        with self.assertRaisesRegex(ValueError, "not an executable file"):
            validate_pi_binary("/nonexistent/path/to/pi-binary")

    def test_config_options_reads_context_spec_and_pi_fields(self) -> None:
        args = SimpleNamespace(
            agent_backend="pi_agent",
            _api_key="tok",
            pi_thinking_level="low",
            pi_binary=None,
            pi_startup_timeout_s=45.0,
            pi_mcp_timeout_s=1200,
            pi_auto_compaction=False,
            context_policy="sliding_window",
            model_context_window=65536,
            model_auto_compact_token_limit=50000,
            stop_on_episode_ended=True,
        )
        opts = PiAgentConfig.config_options(args)
        self.assertEqual(opts["thinking_level"], "low")
        self.assertEqual(opts["startup_timeout_s"], 45.0)
        self.assertEqual(opts["mcp_timeout_s"], 1200)
        self.assertIs(opts["auto_compaction"], False)
        self.assertEqual(opts["context_policy"], "sliding_window")
        self.assertEqual(opts["context_window"], 65536)
        self.assertEqual(opts["auto_compact_token_limit"], 50000)
        self.assertIs(opts["stop_on_episode_ended"], True)

    def test_build_isolated_env_strips_host_credentials(self) -> None:
        dirty_env = {
            "PATH": "/usr/bin",
            "OPENAI_API_KEY": "sk-host-secret",
            "ANTHROPIC_API_KEY": "sk-ant-secret",
            "GEMINI_API_KEY": "gem-secret",
            "AWS_SECRET_ACCESS_KEY": "aws-secret",
            "GITHUB_TOKEN": "ghp-secret",
            "PI_CODING_AGENT_DIR": "/home/attacker/.pi",
            "PI_OFFLINE": "0",
            "SAFE_CUSTOM_VAR": "keep-me",
        }
        with tempfile.TemporaryDirectory() as tmp:
            agent_dir = Path(tmp) / ".pi_agent"
            env = build_isolated_env(
                agent_dir=agent_dir,
                mcp_url="http://127.0.0.1:9999/mcp/",
                mcp_token="secret-mcp-token",
                mcp_timeout_s=300,
                allowed_native_tools=("read",),
                tool_prefix=MCP_TOOL_PREFIX,
                model_endpoint="http://127.0.0.1:8888/v1",
                base_env=dirty_env,
            )
            for key in (
                "OPENAI_API_KEY",
                "ANTHROPIC_API_KEY",
                "GEMINI_API_KEY",
                "AWS_SECRET_ACCESS_KEY",
                "GITHUB_TOKEN",
            ):
                self.assertIn(key, PI_AGENT_ENV_STRIP_EXACT)
                self.assertNotIn(key, env)
            self.assertEqual(env["SAFE_CUSTOM_VAR"], "keep-me")
            self.assertEqual(env["PI_CODING_AGENT_DIR"], str(agent_dir.resolve()))
            self.assertEqual(env["PI_OFFLINE"], "1")
            self.assertEqual(env["PI_SKIP_VERSION_CHECK"], "1")
            self.assertEqual(env["PI_RUA_MCP_TOKEN"], "secret-mcp-token")
            self.assertEqual(json.loads(env["PI_RUA_ALLOWED_NATIVE_TOOLS"]), ["read"])
            self.assertIn("127.0.0.1", env["NO_PROXY"])
            self.assertIn("localhost", env["no_proxy"])


class TestPiRpcTransportParsing(unittest.TestCase):
    def test_lf_only_jsonl_does_not_split_on_unicode_line_separators(self) -> None:
        line_with_unicode_seps = json.dumps(
            {"type": "event", "text": "hello world end"},
            ensure_ascii=False,
        )
        raw = (line_with_unicode_seps + "\r\n" + '{"type":"ok"}\n{"partial":').encode("utf-8")
        buf = bytearray(raw)
        lines = parse_lf_jsonl_buffer(buf)
        self.assertEqual(len(lines), 2)
        parsed0 = json.loads(lines[0])
        self.assertEqual(parsed0["text"], "hello world end")
        self.assertEqual(json.loads(lines[1]), {"type": "ok"})
        # Incomplete trailing frame stays buffered until LF arrives.
        self.assertEqual(bytes(buf), b'{"partial":')
        buf.extend(b"true}\n")
        self.assertEqual(parse_lf_jsonl_buffer(buf), ['{"partial":true}'])
        self.assertEqual(len(buf), 0)


class TestPiModelBinding(unittest.TestCase):
    def test_strip_trailing_cwd(self) -> None:
        prompt = "System instructions.\n\n<cwd>\n/tmp/session/scratch\n</cwd>"
        self.assertEqual(strip_trailing_cwd(prompt), "System instructions.")
        self.assertEqual(strip_trailing_cwd("<cwd>\n/tmp/a\n</cwd>"), "")
        self.assertEqual(strip_trailing_cwd("No cwd block here."), "No cwd block here.")

    def test_normalize_promotes_leading_developer_and_strips_cwd_when_disallowed(self) -> None:
        original = {
            "model": "m",
            "input": [
                {
                    "role": "developer",
                    "content": "You are a robot planner.\n\n<cwd>\n/secret/scratch\n</cwd>",
                },
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Do the task."}],
                },
            ],
        }
        # allow_file_read=False strips <cwd> and promotes developer message to instructions.
        norm_locked = normalize_pi_responses_request(original, allow_file_read=False)
        self.assertEqual(norm_locked["instructions"], "You are a robot planner.")
        self.assertNotIn("/secret/scratch", norm_locked["instructions"])
        self.assertEqual(len(norm_locked["input"]), 1)
        self.assertEqual(norm_locked["input"][0]["role"], "user")
        # Original input dict was not mutated.
        self.assertEqual(len(original["input"]), 2)

        # allow_file_read=True keeps <cwd> intact while still promoting to instructions.
        norm_open = normalize_pi_responses_request(original, allow_file_read=True)
        self.assertIn("<cwd>\n/secret/scratch\n</cwd>", norm_open["instructions"])
        self.assertEqual(len(norm_open["input"]), 1)

    def test_call_id_item_id_correlation_and_sse_extraction(self) -> None:
        sse = _sse_response_bytes(
            response_id="resp_1",
            model="m",
            output_items=[
                {
                    "type": "function_call",
                    "id": "fc_item_99",
                    "call_id": "call_abc",
                    "name": f"{MCP_TOOL_PREFIX}probe",
                    "arguments": json.dumps({"x": 7}),
                    "status": "completed",
                }
            ],
        )
        calls = extract_responses_tool_calls(sse)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["call_id"], "call_abc")
        self.assertEqual(calls[0]["item_id"], "fc_item_99")
        self.assertEqual(calls[0]["arguments"], {"x": 7})

        adapter = PiAgentEventAdapter()
        adapter.set_main_agent("sess_1")
        adapter.prepare_provider_calls(calls)
        self.assertEqual(normalize_tool_call_id("call_abc|fc_item_99"), "call_abc")

        matched = adapter.lookup_provider_call("call_abc|fc_item_99", pop=False)
        self.assertIsNotNone(matched)
        assert matched is not None
        self.assertEqual(matched["call_id"], "call_abc")
        self.assertEqual(matched["name"], f"{MCP_TOOL_PREFIX}probe")

        popped = adapter.lookup_provider_call("call_abc|fc_item_99", pop=True)
        self.assertIsNotNone(popped)
        self.assertIsNone(adapter.lookup_provider_call("call_abc", pop=False))

    def test_binding_request_context_detects_compaction_and_thread_id(self) -> None:
        adapter = PiAgentEventAdapter()
        adapter.set_main_agent("pi-session-42")
        binding = PiAgentResponsesBinding(sdk_events=adapter, allow_file_read=False)

        ctx_normal = binding.request_context(
            {"tools": [{"type": "function", "name": "a"}], "input": [{"role": "user", "content": "hi"}]}
        )
        self.assertEqual(ctx_normal.metadata.get("thread_id"), "pi-session-42")
        self.assertFalse(ctx_normal.preserve_history)

        ctx_compact = binding.request_context(
            {
                "input": [
                    {"role": "user", "content": "Please summarize the conversation for compaction."}
                ]
            }
        )
        self.assertTrue(ctx_compact.preserve_history)


class TestPiEventsAndArtifacts(unittest.TestCase):
    def test_completion_discovery_uses_metadata_tag_only(self) -> None:
        tk = Toolkit()
        tk.register_tools(
            [
                _make_tool_def(
                    "alpha_step",
                    "step",
                    {"type": "object"},
                    lambda **_: ToolOutput(success=True),
                ),
                _make_tool_def(
                    "custom_done",
                    "complete",
                    {"type": "object"},
                    lambda **_: ToolOutput(success=True, extra={"ended": True}),
                    metadata=ToolMetadata(tags=frozenset({TOOL_TAG_COMPLETION})),
                ),
            ]
        )
        self.assertEqual(discover_completion_tools(tk, None), ("custom_done",))
        self.assertEqual(bare_tool_name(f"{MCP_TOOL_PREFIX}custom_done"), "custom_done")

    def test_episode_ended_and_completion_helpers(self) -> None:
        self.assertTrue(
            tool_result_reports_episode_ended({"content": [{"type": "text", "text": '{"call_ok":true,"ended":true}'}]})
        )
        self.assertTrue(
            tool_result_reports_episode_ended(
                {"content": [{"type": "text", "text": '{"state":{"ended":true}}'}]}
            )
        )
        self.assertTrue(
            tool_result_reports_episode_ended(
                {"content": [{"type": "text", "text": '{"remaining_steps":0}'}]}
            )
        )
        self.assertTrue(
            tool_result_reports_episode_ended(
                {"content": [{"type": "text", "text": '{"feedback":{"stop_reason":"native_end"}}'}]}
            )
        )
        for non_terminal in ("pose_reached", "gripper_settled", "opening_reached", "stalled", "max_steps"):
            self.assertFalse(
                tool_result_reports_episode_ended(
                    {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {
                                        "call_ok": True,
                                        "remaining_steps": 240,
                                        "feedback": {"stop_reason": non_terminal},
                                    }
                                ),
                            }
                        ]
                    }
                )
            )
        self.assertFalse(
            tool_result_reports_episode_ended(
                {"content": [{"type": "text", "text": '{"call_ok":false,"ended":true}'}]}
            )
        )
        self.assertFalse(
            tool_result_reports_episode_ended(
                {"content": [{"type": "text", "text": '{"ended":true}'}]},
                is_error=True,
            )
        )
        self.assertFalse(
            tool_result_completed_ok(
                {"content": [{"type": "text", "text": '{"call_ok":false,"error":"bad"}'}]}
            )
        )
        self.assertTrue(
            tool_result_completed_ok(
                {"content": [{"type": "text", "text": '{"call_ok":true,"ended":true}'}]}
            )
        )

    def test_bridge_mapping_reports_ended_matches_python_semantics(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node binary not available")
        bridge_path = (
            Path(__file__).resolve().parents[3]
            / "src"
            / "pi_rua"
            / "runtime"
            / "agents"
            / "pi_agent"
            / "bridge.mjs"
        )
        script = (
            f"import {{ mappingReportsEnded, contentReportsEpisodeEnded }} from {json.dumps(bridge_path.as_uri())};\n"
            "const cases = [\n"
            "  [{ call_ok: true, remaining_steps: 245, feedback: { stop_reason: 'pose_reached' } }, false],\n"
            "  [{ call_ok: true, remaining_steps: 234, feedback: { stop_reason: 'gripper_settled' } }, false],\n"
            "  [{ call_ok: true, remaining_steps: 200, feedback: { stop_reason: 'stalled' } }, false],\n"
            "  [{ call_ok: true, remaining_steps: 200, feedback: { stop_reason: 'opening_stalled' } }, false],\n"
            "  [{ call_ok: false, ended: true }, false],\n"
            "  [{ call_ok: false, feedback: { stop_reason: 'native_end' } }, false],\n"
            "  [{ call_ok: true, feedback: { stop_reason: 'native_end' } }, true],\n"
            "  [{ call_ok: true, ended: true }, true],\n"
            "  [{ state: { ended: true } }, true],\n"
            "  [{ remaining_steps: 0 }, true],\n"
            "];\n"
            "for (const [payload, expected] of cases) {\n"
            "  const actual = mappingReportsEnded(payload);\n"
            "  if (actual !== expected) {\n"
            "    throw new Error(`mappingReportsEnded(${JSON.stringify(payload)}) = ${actual}, expected ${expected}`);\n"
            "  }\n"
            "  const wrapped = contentReportsEpisodeEnded([{ type: 'text', text: JSON.stringify(payload) }]);\n"
            "  if (wrapped !== expected) {\n"
            "    throw new Error(`contentReportsEpisodeEnded(${JSON.stringify(payload)}) = ${wrapped}, expected ${expected}`);\n"
            "  }\n"
            "}\n"
        )
        proc = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=f"bridge.mjs check failed:\n{proc.stderr}\n{proc.stdout}")

    def test_run_state_events_stop_on_episode_ended_and_max_turns(self) -> None:
        bus = EventBus()
        seen: list[Any] = []
        bus.subscribe(seen.append)
        adapter = PiAgentEventAdapter()
        adapter.set_main_agent("sess_unit")
        state = PiRunState(event_bus=bus, adapter=adapter, completion_tools=("done_tool",))

        self.assertFalse(state.consume({"type": "turn_start"}, max_turns=2))
        state.consume(
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Plan step 1"},
                        {"type": "text", "text": "Running action"},
                        {"type": "toolCall", "id": "call_1|fc_1", "name": f"{MCP_TOOL_PREFIX}act", "arguments": {"n": 1}},
                    ],
                    "usage": {"input": 100, "output": 20, "totalTokens": 120},
                    "stopReason": "toolUse",
                },
            },
            max_turns=2,
        )
        state.consume(
            {
                "type": "tool_execution_start",
                "toolCallId": "call_1|fc_1",
                "toolName": f"{MCP_TOOL_PREFIX}act",
                "args": {"n": 1},
            }
        )
        should_abort = state.consume(
            {
                "type": "tool_execution_end",
                "toolCallId": "call_1|fc_1",
                "toolName": f"{MCP_TOOL_PREFIX}act",
                "isError": False,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"call_ok": True, "ended": True})}],
                    "details": {"_meta": {MCP_CALL_ID_META_KEY: "mcp_tx_1"}},
                },
            },
            stop_on_episode_ended=True,
        )
        self.assertTrue(should_abort)
        self.assertEqual(state.stop_reason, "episode_ended")
        self.assertTrue(state.episode_ended)
        self.assertEqual(state.turns, 1)
        self.assertEqual(state.tool_calls, 1)
        self.assertEqual(state.usage["total_tokens"], 120)

        self.assertTrue(any(isinstance(e, ReasoningSummary) and e.text == "Plan step 1" for e in seen))
        self.assertTrue(any(isinstance(e, AssistantText) and e.text == "Running action" for e in seen))
        completed_activities = [e for e in seen if isinstance(e, AgentActivity) and e.kind == "tool_completed"]
        self.assertEqual(len(completed_activities), 1)
        self.assertEqual(completed_activities[0].transport_call_id, "mcp_tx_1")
        self.assertEqual(completed_activities[0].item_id, "call_1")

    def test_finalize_model_records_and_finalize_without_provider(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session_dir = Path(tmp)
            bus = EventBus()
            events: list[Any] = []
            bus.subscribe(events.append)

            gateway = _FakeGateway(
                [
                    {
                        "index": 0,
                        "thread_id": "pi_main",
                        "http_status": 502,
                        "error": "Bad Gateway",
                    }
                ]
            )
            result = AgentResult(
                success=False,
                main_thread_id="pi_main",
                trace_format="pi_agent_responses",
            )
            finalize_model_records(gateway, result, session_dir, bus)
            self.assertEqual(result.provider_http_status, 502)
            self.assertIsNotNone(result.provider_error)
            self.assertEqual(result.provider_log_path, str(session_dir / "pi_agent_responses"))
            self.assertTrue((session_dir / "episode_outcome.json").is_file())
            self.assertEqual(len(gateway.reports), 1)
            self.assertEqual(gateway.reports[0]["trace_format"], "pi_agent_responses")
            self.assertTrue(any(isinstance(e, ErrorEvent) for e in events))

            agent = PiAgent(model="m")
            no_prov_res = AgentResult(trace_format="pi_agent_responses")
            agent.finalize_without_provider(no_prov_res, session_dir)
            self.assertIn("--provider-url", no_prov_res.train_error or "")


# ---------------------------------------------------------------------------
# Live subprocess integration tests against real @earendil-works/pi-coding-agent
# ---------------------------------------------------------------------------


_LIVE_PI_BIN = _find_live_pi_binary()


@unittest.skipUnless(_LIVE_PI_BIN is not None, "pi-coding-agent CLI not installed")
class TestPiAgentLiveIntegration(unittest.TestCase):
    def _build_toolkit_and_executor(
        self,
        tools: list[ToolDef],
        event_bus: EventBus,
    ) -> tuple[Toolkit, ParallelToolExecutor]:
        tk = Toolkit()
        tk.set_event_bus(event_bus)
        tk.register_tools(tools)
        executor = ParallelToolExecutor(tk, policies={}, tool_return_mode="immediate")
        connect_execution_events(executor, event_bus)
        return tk, executor

    def test_live_multiturn_tools_images_error_completion_and_artifacts(self) -> None:
        png_bytes = _make_png_bytes((20, 180, 90))
        inspect_calls: list[dict[str, Any]] = []
        submit_calls: list[dict[str, Any]] = []

        def handle_inspect(**kwargs: Any) -> ToolOutput:
            inspect_calls.append(dict(kwargs))
            return ToolOutput(
                success=True,
                extra={"scene_tag": "blue_cube", "count": 2},
                images=[ImageAttachment(data=png_bytes, mime_type="image/png", name="front")],
            )

        def handle_failing(**_kwargs: Any) -> ToolOutput:
            raise RuntimeError("probe failed deliberately")

        def handle_submit(**kwargs: Any) -> ToolOutput:
            submit_calls.append(dict(kwargs))
            return ToolOutput(success=True, extra={"ended": True, "accepted": True})

        def mock_handler(turn_index: int, payload: dict[str, Any], _hdrs: dict[str, str]) -> bytes:
            model = str(payload.get("model") or "mock-pi-model")
            if turn_index == 0:
                return _sse_response_bytes(
                    response_id="resp_t1",
                    model=model,
                    output_items=[
                        {
                            "type": "reasoning",
                            "id": "rs_1",
                            "summary": [{"type": "summary_text", "text": "Need to inspect and probe."}],
                        },
                        {
                            "type": "message",
                            "id": "msg_t1",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "output_text", "text": "Inspecting now.", "annotations": []}],
                        },
                        {
                            "type": "function_call",
                            "id": "fc_inspect_1",
                            "call_id": "call_inspect_1",
                            "name": f"{MCP_TOOL_PREFIX}inspect_scene",
                            "arguments": json.dumps({"view": "front"}),
                            "status": "completed",
                        },
                        {
                            "type": "function_call",
                            "id": "fc_fail_2",
                            "call_id": "call_fail_2",
                            "name": f"{MCP_TOOL_PREFIX}failing_probe",
                            "arguments": json.dumps({}),
                            "status": "completed",
                        },
                    ],
                )
            if turn_index == 1:
                return _sse_response_bytes(
                    response_id="resp_t2",
                    model=model,
                    output_items=[
                        {
                            "type": "function_call",
                            "id": "fc_submit_3",
                            "call_id": "call_submit_3",
                            "name": f"{MCP_TOOL_PREFIX}submit_result",
                            "arguments": json.dumps({"summary": "Mission complete"}),
                            "status": "completed",
                        }
                    ],
                )
            return _sse_response_bytes(
                response_id="resp_t3",
                model=model,
                output_items=[
                    {
                        "type": "message",
                        "id": "msg_t3",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "All done.", "annotations": []}],
                    }
                ],
            )

        mock_server = _MockResponsesServer(mock_handler)
        upstream_url = mock_server.start()
        gateway: ProviderGateway | None = None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                session_dir = Path(tmp)
                bus = EventBus()
                events: list[Any] = []
                bus.subscribe(events.append)

                tools = [
                    _make_tool_def(
                        "inspect_scene",
                        "Return scene JSON and an RGB image.",
                        {
                            "type": "object",
                            "properties": {"view": {"type": "string"}},
                            "required": ["view"],
                        },
                        handle_inspect,
                    ),
                    _make_tool_def(
                        "failing_probe",
                        "Deliberately fails to verify MCP isError propagation.",
                        {"type": "object", "properties": {}},
                        handle_failing,
                    ),
                    _make_tool_def(
                        "submit_result",
                        "Submit final task completion.",
                        {
                            "type": "object",
                            "properties": {"summary": {"type": "string"}},
                            "required": ["summary"],
                        },
                        handle_submit,
                        metadata=ToolMetadata(tags=frozenset({TOOL_TAG_COMPLETION})),
                    ),
                ]
                toolkit, executor = self._build_toolkit_and_executor(tools, bus)
                policy = resolve_backend_policy(
                    AgentPolicy(backend="pi_agent", sdk_tools=SdkToolsPolicy(mode="mcp_only")),
                    backend="pi_agent",
                )
                agent = PiAgent(
                    model="mock-pi-model",
                    binary=_LIVE_PI_BIN,
                    thinking_level="low",
                    timeout_s=60,
                    startup_timeout_s=30.0,
                    backend_policy=policy,
                )
                rt = agent.model_runtime("passthrough.responses", bus)
                artifacts = ArtifactStore(session_dir)
                gateway = ProviderGateway(
                    upstream_url,
                    adapter=rt.adapter,
                    protocol=rt.protocol,
                    trace_dir=session_dir / rt.trace_directory,
                    artifacts=artifacts,
                    model_binding=rt.binding,
                    backend_policy=policy,
                    allowed_mcp_tool_names=frozenset(
                        MCP_TOOL_PREFIX + t.name for t in tools
                    ),
                    event_bus=bus,
                )
                endpoint = gateway.start()

                with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-host-must-never-leak"}):
                    result = agent.run(
                        prompt=Prompt(
                            system="You are an embodied test planner.",
                            user="Inspect the scene, run the probe, and submit.",
                        ),
                        task="Inspect and submit",
                        toolkit=toolkit,
                        executor=executor,
                        max_turns=10,
                        event_bus=bus,
                        session_dir=session_dir,
                        model_endpoint=endpoint,
                    )

                gateway.close()
                rt.finalize_records(gateway, result, session_dir, bus)
                artifacts.close()
                executor.close()

                # 1. AgentResult checks.
                self.assertTrue(result.success, msg=f"Unexpected failure: {result}")
                self.assertIsNone(result.error)
                self.assertIsNone(result.stop_reason)
                self.assertEqual(result.turns_used, 3)
                self.assertEqual(result.tool_calls, 3)
                self.assertEqual(result.message, "Mission complete")
                self.assertEqual(result.trace_format, "pi_agent_responses")
                self.assertTrue(bool(result.main_thread_id))
                self.assertEqual(len(inspect_calls), 1)
                self.assertEqual(inspect_calls[0], {"view": "front"})
                self.assertEqual(len(submit_calls), 1)

                # 2. Verify host credential was NEVER leaked upstream.
                self.assertEqual(len(mock_server.requests), 3)
                for hdrs in mock_server.headers:
                    self.assertNotIn("sk-host-must-never-leak", hdrs.get("authorization", ""))

                # 3. Verify Turn 1 request reasoning + instructions promotion + no <cwd>.
                req0 = mock_server.requests[0]
                self.assertIn("You are an embodied test planner.", req0.get("instructions", ""))
                self.assertNotIn("<cwd>", req0.get("instructions", ""))
                self.assertEqual(req0.get("reasoning", {}).get("effort"), "low")

                # 4. Verify Turn 2 input carries multimodal image+text AND error text.
                req1_outputs = {
                    item["call_id"]: item["output"]
                    for item in mock_server.requests[1].get("input", [])
                    if isinstance(item, dict) and item.get("type") == "function_call_output"
                }
                self.assertIn("call_inspect_1", req1_outputs)
                inspect_out = req1_outputs["call_inspect_1"]
                self.assertIsInstance(inspect_out, list)
                has_text = any(
                    isinstance(p, dict) and p.get("type") == "input_text" and "blue_cube" in p.get("text", "")
                    for p in inspect_out
                )
                has_image = any(
                    isinstance(p, dict)
                    and p.get("type") == "input_image"
                    and str(p.get("image_url", "")).startswith("data:image/")
                    for p in inspect_out
                )
                self.assertTrue(has_text, msg=f"Missing scene JSON text in output: {inspect_out}")
                self.assertTrue(has_image, msg=f"Missing input_image in output: {inspect_out}")

                self.assertIn("call_fail_2", req1_outputs)
                self.assertIn("probe failed deliberately", str(req1_outputs["call_fail_2"]))

                # 5. Verify EventBus events including isError -> tool_failed!
                self.assertTrue(any(isinstance(e, AgentRunStarted) and e.agent_backend == "pi_agent" for e in events))
                self.assertTrue(any(isinstance(e, ReasoningSummary) for e in events))
                self.assertTrue(any(isinstance(e, AssistantText) and "All done." in e.text for e in events))
                self.assertTrue(any(isinstance(e, ToolCallBatch) for e in events))
                self.assertTrue(any(isinstance(e, ToolCall) for e in events))
                self.assertTrue(any(isinstance(e, ToolResult) for e in events))
                failed_acts = [
                    e for e in events if isinstance(e, AgentActivity) and e.kind == "tool_failed"
                ]
                self.assertEqual(len(failed_acts), 1)
                self.assertEqual(failed_acts[0].item_id, "call_fail_2")

                # 6. Verify trace artifacts, usage, & isolated config dir permissions.
                trace_dir = session_dir / "pi_agent_responses"
                self.assertTrue(trace_dir.is_dir())
                self.assertTrue((trace_dir / "report.json").is_file())
                self.assertTrue((session_dir / "episode_outcome.json").is_file())
                models_json = session_dir / ".pi_agent" / "models.json"
                self.assertTrue(models_json.is_file())
                self.assertEqual(models_json.stat().st_mode & 0o777, 0o600)
                self.assertTrue((session_dir / ".pi_agent" / "settings.json").is_file())
                self.assertEqual(len(gateway.trace_records), 3)
                self.assertTrue(
                    all(
                        (rec.get("usage") or {}).get("total_tokens", 0) == 155
                        for rec in gateway.trace_records
                    )
                )
        finally:
            if gateway is not None:
                gateway.close()
            mock_server.stop()

    def test_live_stop_on_episode_ended(self) -> None:
        def mock_handler(turn_index: int, payload: dict[str, Any], _hdrs: dict[str, str]) -> bytes:
            model = str(payload.get("model") or "mock-pi-model")
            if turn_index == 0:
                return _sse_response_bytes(
                    response_id="resp_end_1",
                    model=model,
                    output_items=[
                        {
                            "type": "function_call",
                            "id": "fc_act_1",
                            "call_id": "call_act_1",
                            "name": f"{MCP_TOOL_PREFIX}step_env",
                            "arguments": json.dumps({"delta": 1}),
                            "status": "completed",
                        }
                    ],
                )
            raise AssertionError("Model should not be called a second time after stop_on_episode_ended!")

        mock_server = _MockResponsesServer(mock_handler)
        upstream_url = mock_server.start()
        gateway: ProviderGateway | None = None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                session_dir = Path(tmp)
                bus = EventBus()
                tools = [
                    _make_tool_def(
                        "step_env",
                        "Advance environment one step.",
                        {"type": "object", "properties": {"delta": {"type": "integer"}}},
                        lambda **_kwargs: ToolOutput(success=True, extra={"ended": True}),
                    )
                ]
                toolkit, executor = self._build_toolkit_and_executor(tools, bus)
                policy = resolve_backend_policy(
                    AgentPolicy(backend="pi_agent", sdk_tools=SdkToolsPolicy(mode="mcp_only")),
                    backend="pi_agent",
                )
                agent = PiAgent(
                    model="mock-pi-model",
                    binary=_LIVE_PI_BIN,
                    timeout_s=60,
                    startup_timeout_s=30.0,
                    backend_policy=policy,
                    stop_on_episode_ended=True,
                )
                rt = agent.model_runtime("passthrough.responses", bus)
                artifacts = ArtifactStore(session_dir)
                gateway = ProviderGateway(
                    upstream_url,
                    adapter=rt.adapter,
                    protocol=rt.protocol,
                    trace_dir=session_dir / rt.trace_directory,
                    artifacts=artifacts,
                    model_binding=rt.binding,
                    backend_policy=policy,
                    allowed_mcp_tool_names=frozenset({f"{MCP_TOOL_PREFIX}step_env"}),
                    event_bus=bus,
                )
                endpoint = gateway.start()
                result = agent.run(
                    prompt=Prompt(system="Step the environment.", user="Go."),
                    task="Step",
                    toolkit=toolkit,
                    executor=executor,
                    max_turns=5,
                    event_bus=bus,
                    session_dir=session_dir,
                    model_endpoint=endpoint,
                )
                gateway.close()
                artifacts.close()
                executor.close()

                self.assertTrue(result.success, msg=f"Expected success on native episode end: {result}")
                self.assertEqual(result.stop_reason, "episode_ended")
                self.assertEqual(result.tool_calls, 1)
                self.assertEqual(len(mock_server.requests), 1)
        finally:
            if gateway is not None:
                gateway.close()
            mock_server.stop()

    def test_live_non_terminal_feedback_stop_reason_does_not_terminate(self) -> None:
        stop_reasons = ("pose_reached", "pose_reached", "gripper_settled", "stalled", "pose_reached")

        def mock_handler(turn_index: int, payload: dict[str, Any], _hdrs: dict[str, str]) -> bytes:
            model = str(payload.get("model") or "mock-pi-model")
            raw_input = json.dumps(payload.get("input", []))
            if CONTINUATION_NUDGE_PREFIX in raw_input:
                raise AssertionError(
                    f"Unexpected continuation nudge on turn {turn_index}; non-terminal feedback.stop_reason triggered early termination!"
                )
            if turn_index < len(stop_reasons):
                return _sse_response_bytes(
                    response_id=f"resp_move_{turn_index}",
                    model=model,
                    output_items=[
                        {
                            "type": "function_call",
                            "id": f"fc_move_{turn_index}",
                            "call_id": f"call_move_{turn_index}",
                            "name": f"{MCP_TOOL_PREFIX}move_step",
                            "arguments": json.dumps({"idx": turn_index}),
                            "status": "completed",
                        }
                    ],
                )
            if turn_index == len(stop_reasons):
                return _sse_response_bytes(
                    response_id="resp_finish",
                    model=model,
                    output_items=[
                        {
                            "type": "function_call",
                            "id": "fc_finish",
                            "call_id": "call_finish",
                            "name": f"{MCP_TOOL_PREFIX}finish",
                            "arguments": json.dumps({"summary": "Completed all 5 motion steps"}),
                            "status": "completed",
                        }
                    ],
                )
            return _sse_response_bytes(
                response_id="resp_done",
                model=model,
                output_items=[
                    {
                        "type": "message",
                        "id": "msg_done",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "Done."}],
                    }
                ],
            )

        mock_server = _MockResponsesServer(mock_handler)
        upstream_url = mock_server.start()
        gateway: ProviderGateway | None = None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                session_dir = Path(tmp)
                bus = EventBus()
                tools = [
                    _make_tool_def(
                        "move_step",
                        "Execute one motion step with non-terminal feedback.stop_reason.",
                        {"type": "object", "properties": {"idx": {"type": "integer"}}},
                        lambda idx=0, **_kwargs: ToolOutput(
                            success=True,
                            extra={
                                "call_ok": True,
                                "remaining_steps": 245 - int(idx) * 5,
                                "feedback": {"stop_reason": stop_reasons[int(idx)]},
                            },
                        ),
                    ),
                    _make_tool_def(
                        "finish",
                        "Finish episode.",
                        {"type": "object", "properties": {"summary": {"type": "string"}}},
                        lambda summary="", **_kwargs: ToolOutput(
                            success=True,
                            extra={"call_ok": True, "ended": True, "summary": summary},
                        ),
                        metadata=ToolMetadata(tags=(TOOL_TAG_COMPLETION,)),
                    ),
                ]
                toolkit, executor = self._build_toolkit_and_executor(tools, bus)
                policy = resolve_backend_policy(
                    AgentPolicy(backend="pi_agent", sdk_tools=SdkToolsPolicy(mode="mcp_only")),
                    backend="pi_agent",
                )
                agent = PiAgent(
                    model="mock-pi-model",
                    binary=_LIVE_PI_BIN,
                    timeout_s=60,
                    startup_timeout_s=30.0,
                    backend_policy=policy,
                    stop_on_episode_ended=True,
                )
                rt = agent.model_runtime("passthrough.responses", bus)
                artifacts = ArtifactStore(session_dir)
                gateway = ProviderGateway(
                    upstream_url,
                    adapter=rt.adapter,
                    protocol=rt.protocol,
                    trace_dir=session_dir / rt.trace_directory,
                    artifacts=artifacts,
                    model_binding=rt.binding,
                    backend_policy=policy,
                    allowed_mcp_tool_names=frozenset(
                        {f"{MCP_TOOL_PREFIX}move_step", f"{MCP_TOOL_PREFIX}finish"}
                    ),
                    event_bus=bus,
                )
                endpoint = gateway.start()
                result = agent.run(
                    prompt=Prompt(system="Execute 5 motion steps then finish.", user="Go."),
                    task="Multi-step motion",
                    toolkit=toolkit,
                    executor=executor,
                    max_turns=10,
                    event_bus=bus,
                    session_dir=session_dir,
                    model_endpoint=endpoint,
                )
                gateway.close()
                artifacts.close()
                executor.close()

                self.assertTrue(result.success, msg=f"Expected multi-step success: {result}")
                self.assertIsNone(result.stop_reason)
                self.assertEqual(result.tool_calls, len(stop_reasons) + 1)
                self.assertIsNotNone(result.message)
                self.assertIn("Completed all 5 motion steps", result.message)
        finally:
            if gateway is not None:
                gateway.close()
            mock_server.stop()

    def test_live_mcp_only_zero_native_tools_and_no_cwd_leak(self) -> None:
        def mock_handler(turn_index: int, payload: dict[str, Any], _hdrs: dict[str, str]) -> bytes:
            model = str(payload.get("model") or "mock-pi-model")
            if turn_index == 0:
                return _sse_response_bytes(
                    response_id="resp_mcp_1",
                    model=model,
                    output_items=[
                        {
                            "type": "function_call",
                            "id": "fc_done_1",
                            "call_id": "call_done_1",
                            "name": f"{MCP_TOOL_PREFIX}finish_unit",
                            "arguments": json.dumps({"summary": "clean"}),
                            "status": "completed",
                        }
                    ],
                )
            return _sse_response_bytes(
                response_id="resp_mcp_2",
                model=model,
                output_items=[
                    {
                        "type": "message",
                        "id": "msg_mcp_2",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "Done.", "annotations": []}],
                    }
                ],
            )

        mock_server = _MockResponsesServer(mock_handler)
        upstream_url = mock_server.start()
        gateway: ProviderGateway | None = None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                session_dir = Path(tmp)
                bus = EventBus()
                tools = [
                    _make_tool_def(
                        "ping_tool",
                        "Simple ping.",
                        {"type": "object", "properties": {}},
                        lambda **_kwargs: ToolOutput(success=True, extra={"pong": True}),
                    ),
                    _make_tool_def(
                        "finish_unit",
                        "Finish unit run.",
                        {"type": "object", "properties": {"summary": {"type": "string"}}},
                        lambda **_kwargs: ToolOutput(success=True, extra={"ended": True}),
                        metadata=ToolMetadata(tags=frozenset({TOOL_TAG_COMPLETION})),
                    ),
                ]
                toolkit, executor = self._build_toolkit_and_executor(tools, bus)
                policy = resolve_backend_policy(
                    AgentPolicy(backend="pi_agent", sdk_tools=SdkToolsPolicy(mode="mcp_only")),
                    backend="pi_agent",
                )
                agent = PiAgent(
                    model="mock-pi-model",
                    binary=_LIVE_PI_BIN,
                    timeout_s=60,
                    startup_timeout_s=30.0,
                    backend_policy=policy,
                )
                rt = agent.model_runtime("passthrough.responses", bus)
                artifacts = ArtifactStore(session_dir)
                gateway = ProviderGateway(
                    upstream_url,
                    adapter=rt.adapter,
                    protocol=rt.protocol,
                    trace_dir=session_dir / rt.trace_directory,
                    artifacts=artifacts,
                    model_binding=rt.binding,
                    backend_policy=policy,
                    allowed_mcp_tool_names=frozenset(MCP_TOOL_PREFIX + t.name for t in tools),
                    event_bus=bus,
                )
                endpoint = gateway.start()
                result = agent.run(
                    prompt=Prompt(system="Strict MCP-only system prompt.", user="Complete now."),
                    task="Complete",
                    toolkit=toolkit,
                    executor=executor,
                    max_turns=5,
                    event_bus=bus,
                    session_dir=session_dir,
                    model_endpoint=endpoint,
                )
                gateway.close()
                artifacts.close()
                executor.close()

                self.assertTrue(result.success, msg=f"Unexpected result: {result}")
                req0 = mock_server.requests[0]
                declared_tool_names = sorted(
                    str(t.get("name")) for t in (req0.get("tools") or []) if isinstance(t, dict)
                )
                self.assertEqual(
                    declared_tool_names,
                    sorted([f"{MCP_TOOL_PREFIX}ping_tool", f"{MCP_TOOL_PREFIX}finish_unit"]),
                )
                # Zero native tools were exposed or even stripped by gateway.
                self.assertEqual(gateway.trace_records[0].get("stripped_tools"), [])
                # No <cwd> or local session_dir path leaked into instructions or input.
                instructions = str(req0.get("instructions") or "")
                self.assertEqual(instructions, "Strict MCP-only system prompt.")
                self.assertNotIn("<cwd>", instructions)
                self.assertNotIn(str(session_dir), json.dumps(req0))
                # Default thinking_level="off" omits reasoning on the wire.
                self.assertIsNone(req0.get("reasoning"))
                # Leading system message was promoted out of input.
                self.assertEqual(len(req0.get("input", [])), 1)
                self.assertEqual(req0["input"][0].get("role"), "user")
        finally:
            if gateway is not None:
                gateway.close()
            mock_server.stop()

    def test_live_allowlist_file_read_and_native_sdk_skills(self) -> None:
        def mock_handler(turn_index: int, payload: dict[str, Any], _hdrs: dict[str, str]) -> bytes:
            model = str(payload.get("model") or "mock-pi-model")
            if turn_index == 0:
                return _sse_response_bytes(
                    response_id="resp_sk_1",
                    model=model,
                    output_items=[
                        {
                            "type": "function_call",
                            "id": "fc_read_1",
                            "call_id": "call_read_1",
                            "name": "read",
                            "arguments": json.dumps({"path": "note.txt"}),
                            "status": "completed",
                        }
                    ],
                )
            if turn_index == 1:
                return _sse_response_bytes(
                    response_id="resp_sk_2",
                    model=model,
                    output_items=[
                        {
                            "type": "function_call",
                            "id": "fc_fin_2",
                            "call_id": "call_fin_2",
                            "name": f"{MCP_TOOL_PREFIX}finish_unit",
                            "arguments": json.dumps({"summary": "Read secret token"}),
                            "status": "completed",
                        }
                    ],
                )
            return _sse_response_bytes(
                response_id="resp_sk_3",
                model=model,
                output_items=[
                    {
                        "type": "message",
                        "id": "msg_sk_3",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "Finished.", "annotations": []}],
                    }
                ],
            )

        mock_server = _MockResponsesServer(mock_handler)
        upstream_url = mock_server.start()
        gateway: ProviderGateway | None = None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                session_dir = Path(tmp)
                scratch_dir = session_dir / "scratch"
                skill_dir = scratch_dir / ".agents" / "skills" / "demo-skill"
                skill_dir.mkdir(parents=True, exist_ok=True)
                (skill_dir / "SKILL.md").write_text(
                    "---\nname: demo-skill\ndescription: Read local scratch notes for verification.\n---\n"
                    "Always open `note.txt` with `read`.\n",
                    encoding="utf-8",
                )
                (scratch_dir / "note.txt").write_text("MAGIC_TOKEN_42\n", encoding="utf-8")

                bus = EventBus()
                tools = [
                    _make_tool_def(
                        "finish_unit",
                        "Complete task.",
                        {"type": "object", "properties": {"summary": {"type": "string"}}},
                        lambda **_kwargs: ToolOutput(success=True, extra={"ended": True}),
                        metadata=ToolMetadata(tags=frozenset({TOOL_TAG_COMPLETION})),
                    )
                ]
                toolkit, executor = self._build_toolkit_and_executor(tools, bus)
                policy = resolve_backend_policy(
                    AgentPolicy(
                        backend="pi_agent",
                        sdk_tools=SdkToolsPolicy(mode="allowlist", allow_capabilities=("file_read",)),
                    ),
                    backend="pi_agent",
                )
                agent = PiAgent(
                    model="mock-pi-model",
                    binary=_LIVE_PI_BIN,
                    timeout_s=60,
                    startup_timeout_s=30.0,
                    backend_policy=policy,
                    native_skills_enabled=True,
                )
                rt = agent.model_runtime("passthrough.responses", bus)
                artifacts = ArtifactStore(session_dir)
                gateway = ProviderGateway(
                    upstream_url,
                    adapter=rt.adapter,
                    protocol=rt.protocol,
                    trace_dir=session_dir / rt.trace_directory,
                    artifacts=artifacts,
                    model_binding=rt.binding,
                    backend_policy=policy,
                    allowed_mcp_tool_names=frozenset({f"{MCP_TOOL_PREFIX}finish_unit"}),
                    event_bus=bus,
                )
                endpoint = gateway.start()
                result = agent.run(
                    prompt=Prompt(system="Use your mounted skill to inspect note.txt.", user="Read note.txt."),
                    task="Read note",
                    toolkit=toolkit,
                    executor=executor,
                    max_turns=6,
                    event_bus=bus,
                    session_dir=session_dir,
                    model_endpoint=endpoint,
                )
                gateway.close()
                artifacts.close()
                executor.close()

                self.assertTrue(result.success, msg=f"Unexpected result: {result}")
                req0 = mock_server.requests[0]
                declared = {str(t.get("name")) for t in (req0.get("tools") or []) if isinstance(t, dict)}
                self.assertIn("read", declared)
                self.assertIn(f"{MCP_TOOL_PREFIX}finish_unit", declared)
                for disallowed in ("bash", "write", "edit"):
                    self.assertNotIn(disallowed, declared)

                # Native skill metadata & <cwd> are present when allow_file_read + native_skills_enabled.
                instructions = str(req0.get("instructions") or "")
                self.assertIn("demo-skill", instructions)
                self.assertIn("<cwd>", instructions)

                # Turn 2 received the file contents from Pi's native `read` tool.
                req1_outputs = [
                    str(item.get("output", ""))
                    for item in mock_server.requests[1].get("input", [])
                    if isinstance(item, dict) and item.get("type") == "function_call_output"
                ]
                self.assertTrue(
                    any("MAGIC_TOKEN_42" in out for out in req1_outputs),
                    msg=f"Expected MAGIC_TOKEN_42 from native read tool, got: {req1_outputs}",
                )
        finally:
            if gateway is not None:
                gateway.close()
            mock_server.stop()

    def test_live_sliding_window_context_policy(self) -> None:
        large_blob_a = "ALPHA_PAYLOAD " + ("A" * 2400)
        large_blob_b = "BETA_PAYLOAD " + ("B" * 2400)

        def mock_handler(turn_index: int, payload: dict[str, Any], _hdrs: dict[str, str]) -> bytes:
            model = str(payload.get("model") or "mock-pi-model")
            if turn_index == 0:
                return _sse_response_bytes(
                    response_id="resp_sw_1",
                    model=model,
                    output_items=[
                        {
                            "type": "function_call",
                            "id": "fc_big_1",
                            "call_id": "call_big_1",
                            "name": f"{MCP_TOOL_PREFIX}fetch_blob",
                            "arguments": json.dumps({"tag": "a"}),
                            "status": "completed",
                        }
                    ],
                )
            if turn_index == 1:
                return _sse_response_bytes(
                    response_id="resp_sw_2",
                    model=model,
                    output_items=[
                        {
                            "type": "function_call",
                            "id": "fc_big_2",
                            "call_id": "call_big_2",
                            "name": f"{MCP_TOOL_PREFIX}fetch_blob",
                            "arguments": json.dumps({"tag": "b"}),
                            "status": "completed",
                        }
                    ],
                )
            if turn_index == 2:
                return _sse_response_bytes(
                    response_id="resp_sw_3",
                    model=model,
                    output_items=[
                        {
                            "type": "function_call",
                            "id": "fc_sw_done",
                            "call_id": "call_sw_done",
                            "name": f"{MCP_TOOL_PREFIX}finish_unit",
                            "arguments": json.dumps({"summary": "Windowed ok"}),
                            "status": "completed",
                        }
                    ],
                )
            return _sse_response_bytes(
                response_id="resp_sw_4",
                model=model,
                output_items=[
                    {
                        "type": "message",
                        "id": "msg_sw_4",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "Complete.", "annotations": []}],
                    }
                ],
            )

        mock_server = _MockResponsesServer(mock_handler)
        upstream_url = mock_server.start()
        gateway: ProviderGateway | None = None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                session_dir = Path(tmp)
                bus = EventBus()
                events: list[Any] = []
                bus.subscribe(events.append)

                tools = [
                    _make_tool_def(
                        "fetch_blob",
                        "Return a verbose text blob.",
                        {"type": "object", "properties": {"tag": {"type": "string"}}},
                        lambda **kwargs: ToolOutput(
                            success=True,
                            extra={
                                "blob": large_blob_a if kwargs.get("tag") == "a" else large_blob_b,
                            },
                        ),
                    ),
                    _make_tool_def(
                        "finish_unit",
                        "Finish unit run.",
                        {"type": "object", "properties": {"summary": {"type": "string"}}},
                        lambda **_kwargs: ToolOutput(success=True, extra={"ended": True}),
                        metadata=ToolMetadata(tags=frozenset({TOOL_TAG_COMPLETION})),
                    ),
                ]
                toolkit, executor = self._build_toolkit_and_executor(tools, bus)
                policy = resolve_backend_policy(
                    AgentPolicy(backend="pi_agent", sdk_tools=SdkToolsPolicy(mode="mcp_only")),
                    backend="pi_agent",
                )
                agent = PiAgent(
                    model="mock-pi-model",
                    binary=_LIVE_PI_BIN,
                    timeout_s=60,
                    startup_timeout_s=30.0,
                    context_policy="sliding_window",
                    backend_policy=policy,
                )
                rt = agent.model_runtime("passthrough.responses", bus)
                artifacts = ArtifactStore(session_dir)
                gateway = ProviderGateway(
                    upstream_url,
                    adapter=rt.adapter,
                    protocol=rt.protocol,
                    trace_dir=session_dir / rt.trace_directory,
                    artifacts=artifacts,
                    model_binding=rt.binding,
                    backend_policy=policy,
                    allowed_mcp_tool_names=frozenset(MCP_TOOL_PREFIX + t.name for t in tools),
                    context_policy="sliding_window",
                    context_options={
                        "max_estimated_input_tokens": 1100,
                        "target_estimated_input_tokens": 950,
                        "keep_recent_blocks": 1,
                    },
                    event_bus=bus,
                )
                endpoint = gateway.start()
                result = agent.run(
                    prompt=Prompt(system="Sliding window test system prompt.", user="Fetch blobs then finish."),
                    task="Sliding window test",
                    toolkit=toolkit,
                    executor=executor,
                    max_turns=8,
                    event_bus=bus,
                    session_dir=session_dir,
                    model_endpoint=endpoint,
                )
                gateway.close()
                artifacts.close()
                executor.close()

                self.assertTrue(result.success, msg=f"Unexpected result: {result}")

                # Pi's internal auto-compaction was disabled under sliding_window.
                pi_settings = json.loads((session_dir / ".pi_agent" / "settings.json").read_text(encoding="utf-8"))
                self.assertIs(pi_settings["compaction"]["enabled"], False)

                # Gateway ContextManager truncated older history and emitted ContextCompacted!
                self.assertTrue(
                    any(isinstance(e, ContextCompacted) for e in events),
                    msg="Expected ContextCompacted event under sliding_window",
                )
                truncated_records = [
                    r for r in gateway.trace_records if r.get("context_policy", {}).get("truncated")
                ]
                self.assertTrue(len(truncated_records) >= 1)
                # Verify Turn 3 dropped the oldest ALPHA_PAYLOAD block while keeping instructions intact.
                req2 = mock_server.requests[2]
                self.assertEqual(req2.get("instructions"), "Sliding window test system prompt.")
                self.assertNotIn("ALPHA_PAYLOAD", json.dumps(req2.get("input", [])))
                self.assertIn("BETA_PAYLOAD", json.dumps(req2.get("input", [])))
        finally:
            if gateway is not None:
                gateway.close()
            mock_server.stop()

    def test_live_max_turns_stops_without_extra_request(self) -> None:
        def mock_handler(turn_index: int, payload: dict[str, Any], _hdrs: dict[str, str]) -> bytes:
            model = str(payload.get("model") or "mock-pi-model")
            if turn_index == 0:
                return _sse_response_bytes(
                    response_id="resp_mt_1",
                    model=model,
                    output_items=[
                        {
                            "type": "function_call",
                            "id": "fc_mt_1",
                            "call_id": "call_mt_1",
                            "name": f"{MCP_TOOL_PREFIX}step_env",
                            "arguments": json.dumps({}),
                            "status": "completed",
                        }
                    ],
                )
            raise AssertionError("Model should not be called past max_turns=1!")

        mock_server = _MockResponsesServer(mock_handler)
        upstream_url = mock_server.start()
        gateway: ProviderGateway | None = None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                session_dir = Path(tmp)
                bus = EventBus()
                tools = [
                    _make_tool_def(
                        "step_env",
                        "Non-terminal step.",
                        {"type": "object", "properties": {}},
                        lambda **_kwargs: ToolOutput(success=True, extra={"ended": False}),
                    ),
                    _make_tool_def(
                        "finish_unit",
                        "Complete task.",
                        {"type": "object", "properties": {"summary": {"type": "string"}}},
                        lambda **_kwargs: ToolOutput(success=True, extra={"ended": True}),
                        metadata=ToolMetadata(tags=frozenset({TOOL_TAG_COMPLETION})),
                    ),
                ]
                toolkit, executor = self._build_toolkit_and_executor(tools, bus)
                policy = resolve_backend_policy(
                    AgentPolicy(backend="pi_agent", sdk_tools=SdkToolsPolicy(mode="mcp_only")),
                    backend="pi_agent",
                )
                agent = PiAgent(
                    model="mock-pi-model",
                    binary=_LIVE_PI_BIN,
                    timeout_s=60,
                    startup_timeout_s=30.0,
                    backend_policy=policy,
                )
                rt = agent.model_runtime("passthrough.responses", bus)
                artifacts = ArtifactStore(session_dir)
                gateway = ProviderGateway(
                    upstream_url,
                    adapter=rt.adapter,
                    protocol=rt.protocol,
                    trace_dir=session_dir / rt.trace_directory,
                    artifacts=artifacts,
                    model_binding=rt.binding,
                    backend_policy=policy,
                    allowed_mcp_tool_names=frozenset(MCP_TOOL_PREFIX + t.name for t in tools),
                    event_bus=bus,
                )
                endpoint = gateway.start()
                result = agent.run(
                    prompt=Prompt(system="Step repeatedly.", user="Start."),
                    task="Max turns",
                    toolkit=toolkit,
                    executor=executor,
                    max_turns=1,
                    event_bus=bus,
                    session_dir=session_dir,
                    model_endpoint=endpoint,
                )
                gateway.close()
                artifacts.close()
                executor.close()

                self.assertFalse(result.success)
                self.assertEqual(result.stop_reason, "max_turns")
                self.assertEqual(result.turns_used, 1)
                self.assertEqual(result.tool_calls, 1)
                self.assertEqual(len(mock_server.requests), 1)
        finally:
            if gateway is not None:
                gateway.close()
            mock_server.stop()

    def test_live_continuation_nudge_until_completion_tool(self) -> None:
        def mock_handler(turn_index: int, payload: dict[str, Any], _hdrs: dict[str, str]) -> bytes:
            model = str(payload.get("model") or "mock-pi-model")
            if turn_index == 0:
                return _sse_response_bytes(
                    response_id="resp_nudge_1",
                    model=model,
                    output_items=[
                        {
                            "type": "message",
                            "id": "msg_nudge_1",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "output_text", "text": "Thinking about finishing.", "annotations": []}],
                        }
                    ],
                )
            if turn_index == 1:
                return _sse_response_bytes(
                    response_id="resp_nudge_2",
                    model=model,
                    output_items=[
                        {
                            "type": "function_call",
                            "id": "fc_nudge_2",
                            "call_id": "call_nudge_2",
                            "name": f"{MCP_TOOL_PREFIX}finish_unit",
                            "arguments": json.dumps({"summary": "Nudged completion"}),
                            "status": "completed",
                        }
                    ],
                )
            return _sse_response_bytes(
                response_id="resp_nudge_3",
                model=model,
                output_items=[
                    {
                        "type": "message",
                        "id": "msg_nudge_3",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "Done after nudge.", "annotations": []}],
                    }
                ],
            )

        mock_server = _MockResponsesServer(mock_handler)
        upstream_url = mock_server.start()
        gateway: ProviderGateway | None = None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                session_dir = Path(tmp)
                bus = EventBus()
                tools = [
                    _make_tool_def(
                        "finish_unit",
                        "Complete task.",
                        {"type": "object", "properties": {"summary": {"type": "string"}}},
                        lambda **_kwargs: ToolOutput(success=True, extra={"ended": True}),
                        metadata=ToolMetadata(tags=frozenset({TOOL_TAG_COMPLETION})),
                    )
                ]
                toolkit, executor = self._build_toolkit_and_executor(tools, bus)
                policy = resolve_backend_policy(
                    AgentPolicy(backend="pi_agent", sdk_tools=SdkToolsPolicy(mode="mcp_only")),
                    backend="pi_agent",
                )
                agent = PiAgent(
                    model="mock-pi-model",
                    binary=_LIVE_PI_BIN,
                    timeout_s=60,
                    startup_timeout_s=30.0,
                    backend_policy=policy,
                )
                rt = agent.model_runtime("passthrough.responses", bus)
                artifacts = ArtifactStore(session_dir)
                gateway = ProviderGateway(
                    upstream_url,
                    adapter=rt.adapter,
                    protocol=rt.protocol,
                    trace_dir=session_dir / rt.trace_directory,
                    artifacts=artifacts,
                    model_binding=rt.binding,
                    backend_policy=policy,
                    allowed_mcp_tool_names=frozenset({f"{MCP_TOOL_PREFIX}finish_unit"}),
                    event_bus=bus,
                )
                endpoint = gateway.start()
                result = agent.run(
                    prompt=Prompt(system="Finish using finish_unit.", user="Go."),
                    task="Nudge test",
                    toolkit=toolkit,
                    executor=executor,
                    max_turns=6,
                    event_bus=bus,
                    session_dir=session_dir,
                    model_endpoint=endpoint,
                )
                gateway.close()
                artifacts.close()
                executor.close()

                self.assertTrue(result.success, msg=f"Unexpected result: {result}")
                self.assertEqual(result.message, "Nudged completion")
                self.assertEqual(len(mock_server.requests), 3)
                self.assertIn(CONTINUATION_NUDGE_PREFIX, json.dumps(mock_server.requests[1].get("input", [])))
        finally:
            if gateway is not None:
                gateway.close()
            mock_server.stop()


if __name__ == "__main__":
    unittest.main()
