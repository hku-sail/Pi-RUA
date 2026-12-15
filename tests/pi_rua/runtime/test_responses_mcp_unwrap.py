"""Tests for unwrapping Codex's JSON-stringified text-only MCP tool outputs."""

from __future__ import annotations

import copy
import json
import unittest

from pi_rua.runtime.provider.backends.deepseek.chat_completions import (
    DeepSeekChatCompletionsAdapter,
)
from pi_rua.runtime.provider.backends.passthrough import PassthroughAdapter
from pi_rua.runtime.provider.client import ModelClient
from pi_rua.runtime.provider.protocols.responses import (
    ResponsesProtocol,
    unwrap_mcp_text_output,
    unwrap_mcp_text_outputs,
)


class ResponsesMcpUnwrapTests(unittest.TestCase):
    def test_unwraps_codex_wall_time_and_bare_mcp_text_envelopes(self):
        payload = json.dumps(
            {
                "call_ok": True,
                "path": "general/index.md",
                "content": "---\nname: general-index\n---\nBody",
            },
            ensure_ascii=False,
        )
        envelope = json.dumps([{"type": "text", "text": payload}], ensure_ascii=False, separators=(",", ":"))
        wrapped = f"Wall time: 0.4133 seconds\nOutput:\n{envelope}"

        self.assertEqual(
            unwrap_mcp_text_output(wrapped),
            f"Wall time: 0.4133 seconds\nOutput:\n{payload}",
        )
        self.assertEqual(unwrap_mcp_text_output(envelope), payload)

        multi = json.dumps(
            [{"type": "text", "text": "line1"}, {"type": "text", "text": "line2"}],
            separators=(",", ":"),
        )
        self.assertEqual(unwrap_mcp_text_output(multi), "line1\nline2")

    def test_preserves_shell_multimodal_extra_metadata_and_plain_outputs(self):
        envelope = json.dumps([{"type": "text", "text": '{"call_ok": true}'}], separators=(",", ":"))
        shell_output = (
            "Chunk ID: 6d5ab9\nWall time: 0.0000 seconds\n"
            f"Process exited with code 0\nOutput:\n{envelope}"
        )
        self.assertEqual(unwrap_mcp_text_output(shell_output), shell_output)

        extra_key = json.dumps([{"type": "text", "text": "hi", "annotations": []}])
        self.assertEqual(unwrap_mcp_text_output(extra_key), extra_key)

        non_text = json.dumps([{"type": "image", "data": "abc"}])
        self.assertEqual(unwrap_mcp_text_output(non_text), non_text)

        self.assertEqual(unwrap_mcp_text_output("[]"), "[]")
        self.assertEqual(unwrap_mcp_text_output("plain text"), "plain text")

        multimodal = [
            {"type": "input_text", "text": "Wall time: 0.06s\nOutput:"},
            {"type": "input_image", "image_url": "data:image/png;base64,AA=="},
            {"type": "input_text", "text": '{"call_ok": true}'},
        ]
        self.assertIs(unwrap_mcp_text_output(multimodal), multimodal)

    def test_generation_request_does_not_mutate_client_request_or_user_messages(self):
        inner = '{"call_ok": true, "paths": ["general", "robouse"]}'
        envelope = json.dumps([{"type": "text", "text": inner}], separators=(",", ":"))
        raw_request = {
            "model": "test-model",
            "instructions": "system instructions",
            "input": [
                {"type": "message", "role": "user", "content": envelope},
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "mcp__pi_rua__list_skills",
                    "arguments": "{}",
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": f"Wall time: 0.0479 seconds\nOutput:\n{envelope}",
                },
            ],
        }
        snapshot = copy.deepcopy(raw_request)

        protocol = ResponsesProtocol()
        cleaned = protocol.generation_request(raw_request, parallel_tool_calls=True)

        # Raw client request must stay untouched for request.codex.json.gz auditing.
        self.assertEqual(raw_request, snapshot)
        # User message content must never be unwrapped.
        self.assertEqual(cleaned["input"][0]["content"], envelope)
        # Tool output is unwrapped cleanly.
        self.assertEqual(
            cleaned["input"][2]["output"],
            f"Wall time: 0.0479 seconds\nOutput:\n{inner}",
        )

    def test_flows_into_responses_chat_and_training_export(self):
        inner = '{"call_ok": true, "entries": ["general/SKILL.md"]}'
        envelope = json.dumps([{"type": "text", "text": inner}], separators=(",", ":"))
        raw_request = {
            "model": "deepseek-chat",
            "instructions": "You are a robot planner.",
            "input": [
                {"type": "message", "role": "user", "content": "Inspect skills."},
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "mcp__pi_rua__list_skills",
                    "arguments": "{}",
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": f"Wall time: 0.1000 seconds\nOutput:\n{envelope}",
                },
            ],
        }
        protocol = ResponsesProtocol()
        source = protocol.generation_request(raw_request, parallel_tool_calls=True)

        # 1. Passthrough Responses adapter (GPT / OpenAI Responses)
        resp_client = ModelClient(
            "https://fixture.test/v1",
            adapter=PassthroughAdapter("responses"),
            protocol=protocol,
        )
        try:
            prepared, encoded = resp_client.prepare_request(source)
            expected_output = f"Wall time: 0.1000 seconds\nOutput:\n{inner}"
            self.assertEqual(prepared.effective["input"][2]["output"], expected_output)
            self.assertEqual(encoded.body["input"][2]["output"], expected_output)
            self.assertEqual(encoded.training_body["input"][2]["output"], expected_output)
        finally:
            resp_client.close()

        # 2. Chat Completions adapter (DeepSeek / Qwen / etc.)
        chat_client = ModelClient(
            "https://fixture.test/v1",
            adapter=DeepSeekChatCompletionsAdapter(),
            protocol=protocol,
        )
        try:
            _, chat_encoded = chat_client.prepare_request(source)
            tool_msg = [m for m in chat_encoded.body["messages"] if m["role"] == "tool"][0]
            self.assertEqual(tool_msg["content"], expected_output)
            self.assertEqual(chat_encoded.training_body["input"][2]["output"], expected_output)
        finally:
            chat_client.close()

    def test_unwrap_mcp_text_outputs_noop_when_nothing_changes(self):
        request = {
            "input": [{"type": "function_call_output", "call_id": "c1", "output": "ok"}]
        }
        self.assertIs(unwrap_mcp_text_outputs(request), request)


if __name__ == "__main__":
    unittest.main()
