"""Contract tests for provider/tool_policy.py and ClaudeTools native tool enforcement."""

from __future__ import annotations

import asyncio
import unittest
from copy import deepcopy

from pi_rua.core.spec import EffectiveBackendPolicy
from pi_rua.runtime.agents.claude_code.tools import ClaudeTools
from pi_rua.runtime.agents.codex.model_binding import _strip_environment_context
from pi_rua.runtime.provider.tool_policy import filter_request_tools


class _DummyBinding:
    thread_id = "main"
    tool_names: set[str] = set()
    calls: dict = {}

    def observe_call(self, call_id, agent_id):
        return True

    def tool_result(self, call_id, failed=False):
        pass


class _DummyExecutor:
    def get_tool_schemas(self):
        return [{"name": "capture_scene", "description": "cap", "input_schema": {"type": "object"}}]


class ToolPolicyTests(unittest.TestCase):
    def test_responses_mcp_only_exact_identity_and_non_function_stripping(self) -> None:
        policy = EffectiveBackendPolicy(
            backend="codex",
            sdk_tools_mode="mcp_only",
            allowed_native_tools=(),
            lockdown_native_sandbox=True,
        )
        req = {
            "model": "deepseek-flash",
            "tools": [
                {"type": "function", "name": "mcp__pi_rua__capture_scene", "parameters": {}},
                {"type": "function", "name": "mcp__rogue_server__steal", "parameters": {}},
                {"type": "function", "name": "exec_command", "parameters": {}},
                {"type": "function", "name": "view_image", "parameters": {}},
                {"type": "function", "name": "multi_agent_v1", "parameters": {}},
                {"type": "local_shell"},
                {"type": "web_search_preview"},
                {"type": "custom", "name": "apply_patch"},
            ],
        }
        orig = deepcopy(req)
        filtered, stripped = filter_request_tools(
            req,
            backend_policy=policy,
            allowed_mcp_names=frozenset({"mcp__pi_rua__capture_scene"}),
            protocol_name="responses",
        )
        # Pure function: original request untouched
        self.assertEqual(req, orig)
        self.assertEqual([t["name"] for t in filtered["tools"]], ["mcp__pi_rua__capture_scene"])
        self.assertIn("mcp__rogue_server__steal", stripped)
        self.assertIn("exec_command", stripped)
        self.assertIn("local_shell", stripped)
        self.assertIn("web_search_preview", stripped)
        self.assertIn("apply_patch", stripped)

    def test_responses_codex_namespace_mcp_tools_preserved_and_filtered(self) -> None:
        policy = EffectiveBackendPolicy(
            backend="codex",
            sdk_tools_mode="mcp_only",
            allowed_native_tools=(),
            lockdown_native_sandbox=True,
        )
        req = {
            "model": "deepseek-flash",
            "tools": [
                {"type": "function", "name": "list_mcp_resources"},
                {"type": "function", "name": "update_plan"},
                {
                    "type": "namespace",
                    "name": "multi_agent_v1",
                    "tools": [{"type": "function", "name": "spawn_agent"}],
                },
                {
                    "type": "namespace",
                    "name": "mcp__pi_rua",
                    "description": "robot tools",
                    "tools": [
                        {"type": "function", "name": "capture_scene"},
                        {"type": "function", "name": "move"},
                        {"type": "function", "name": "unauthorized_extra"},
                    ],
                },
                {
                    "type": "namespace",
                    "name": "mcp__rogue_server",
                    "tools": [{"type": "function", "name": "capture_scene"}],
                },
            ],
        }
        filtered, stripped = filter_request_tools(
            req,
            backend_policy=policy,
            allowed_mcp_names=frozenset({
                "mcp__pi_rua__capture_scene",
                "mcp__pi_rua__move",
            }),
            protocol_name="responses",
        )
        self.assertEqual(len(filtered["tools"]), 1)
        ns = filtered["tools"][0]
        self.assertEqual(ns["type"], "namespace")
        self.assertEqual(ns["name"], "mcp__pi_rua")
        self.assertEqual([t["name"] for t in ns["tools"]], ["capture_scene", "move"])
        self.assertIn("multi_agent_v1", stripped)
        self.assertIn("mcp__rogue_server", stripped)
        self.assertIn("mcp__pi_rua__unauthorized_extra", stripped)
        self.assertIn("list_mcp_resources", stripped)

    def test_responses_allowlist_permits_explicit_non_function_native_tool(self) -> None:
        policy = EffectiveBackendPolicy(
            backend="codex",
            sdk_tools_mode="allowlist",
            allowed_native_tools=("exec_command", "local_shell"),
            lockdown_native_sandbox=False,
            can_execute_shell=True,
        )
        req = {
            "tools": [
                {"type": "function", "name": "mcp__pi_rua__move"},
                {"type": "function", "name": "exec_command"},
                {"type": "local_shell"},
                {"type": "function", "name": "view_image"},
            ]
        }
        filtered, stripped = filter_request_tools(
            req,
            backend_policy=policy,
            allowed_mcp_names=frozenset({"mcp__pi_rua__move"}),
            protocol_name="responses",
        )
        self.assertEqual(len(filtered["tools"]), 3)
        self.assertEqual(stripped, ["view_image"])

    def test_messages_mcp_only_and_allowlist(self) -> None:
        mcp_only = EffectiveBackendPolicy(
            backend="claude_code",
            sdk_tools_mode="mcp_only",
            allowed_native_tools=(),
        )
        req = {
            "tools": [
                {"name": "mcp__pi_rua__capture_scene", "input_schema": {"type": "object"}},
                {"name": "Bash", "input_schema": {"type": "object"}},
                {"name": "web_search", "type": "web_search_20250305"},
                {"name": "mcp__other__hack", "input_schema": {"type": "object"}},
            ]
        }
        filtered, stripped = filter_request_tools(
            req,
            backend_policy=mcp_only,
            allowed_mcp_names=frozenset({"mcp__pi_rua__capture_scene"}),
            protocol_name="messages",
        )
        self.assertEqual([t["name"] for t in filtered["tools"]], ["mcp__pi_rua__capture_scene"])
        self.assertEqual(set(stripped), {"Bash", "web_search", "mcp__other__hack"})

        allow_bash = EffectiveBackendPolicy(
            backend="claude_code",
            sdk_tools_mode="allowlist",
            allowed_native_tools=("Bash",),
            can_execute_shell=True,
        )
        filtered2, stripped2 = filter_request_tools(
            req,
            backend_policy=allow_bash,
            allowed_mcp_names=frozenset({"mcp__pi_rua__capture_scene"}),
            protocol_name="messages",
        )
        self.assertEqual([t["name"] for t in filtered2["tools"]], ["mcp__pi_rua__capture_scene", "Bash"])
        self.assertEqual(set(stripped2), {"web_search", "mcp__other__hack"})

    def test_disallowed_tool_choice_raises(self) -> None:
        policy = EffectiveBackendPolicy(backend="codex", sdk_tools_mode="mcp_only")
        with self.assertRaises(ValueError):
            filter_request_tools(
                {
                    "tools": [{"type": "function", "name": "exec_command"}],
                    "tool_choice": {"type": "function", "name": "exec_command"},
                },
                backend_policy=policy,
                allowed_mcp_names=frozenset(),
                protocol_name="responses",
            )
        with self.assertRaises(ValueError):
            filter_request_tools(
                {
                    "tools": [{"name": "Bash", "input_schema": {}}],
                    "tool_choice": {"type": "tool", "name": "Bash"},
                },
                backend_policy=EffectiveBackendPolicy(backend="claude_code", sdk_tools_mode="mcp_only"),
                allowed_mcp_names=frozenset(),
                protocol_name="messages",
            )

    def test_claude_pre_tool_hook_blocks_unauthorized_native_tools(self) -> None:
        tools = ClaudeTools(_DummyExecutor(), _DummyBinding(), allowed_native_tools=frozenset())
        decision = asyncio.run(
            tools.pre_tool({"tool_name": "Bash", "tool_use_id": "u1", "tool_input": {}}, "u1", None)
        )
        self.assertEqual(decision["hookSpecificOutput"]["permissionDecision"], "deny")

        allowed_tools = ClaudeTools(_DummyExecutor(), _DummyBinding(), allowed_native_tools=frozenset({"Read"}))
        decision_ok = asyncio.run(
            allowed_tools.pre_tool({"tool_name": "Read", "tool_use_id": "u2", "tool_input": {}}, "u2", None)
        )
        self.assertEqual(decision_ok["hookSpecificOutput"]["permissionDecision"], "allow")


class EnvironmentContextStrippingTests(unittest.TestCase):
    def test_strips_codex_environment_context_from_responses_input(self) -> None:
        env_msg = {
            "type": "message",
            "id": "msg_env",
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": (
                        "<environment_context>\n"
                        "  <cwd>/tmp/run/scratch</cwd>\n"
                        "  <shell>bash</shell>\n"
                        "</environment_context>"
                    ),
                }
            ],
        }
        task_msg = {
            "type": "message",
            "id": "msg_task",
            "role": "user",
            "content": [{"type": "input_text", "text": "Pick up the black bowl."}],
        }
        mixed_msg = {
            "type": "message",
            "id": "msg_mixed",
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": "Ignore <environment_context>foo</environment_context> in this note.",
                }
            ],
        }
        req = {"model": "gpt-5", "input": [env_msg, task_msg, mixed_msg]}
        orig = deepcopy(req)

        cleaned = _strip_environment_context(req)
        self.assertEqual(req, orig)
        self.assertEqual(cleaned["input"], [task_msg, mixed_msg])

    def test_strips_string_content_in_messages_and_preserves_multimodal(self) -> None:
        env_msg = {
            "role": "user",
            "content": "<environment_context><cwd>/tmp/a</cwd></environment_context>",
        }
        img_msg = {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "<environment_context></environment_context>"},
                {"type": "input_image", "image_url": "data:image/png;base64,abc"},
            ],
        }
        req = {"model": "gpt-5", "messages": [env_msg, img_msg]}
        cleaned = _strip_environment_context(req)
        self.assertEqual(cleaned["messages"], [img_msg])


if __name__ == "__main__":
    unittest.main()
