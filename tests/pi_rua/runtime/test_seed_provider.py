"""Offline regression checks for the Seed text-tool boundary."""

from __future__ import annotations

import importlib.util
import json
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch

import pytest

from pi_rua.runtime.provider.backends.seed.chat_completions import SeedChatCompletionsAdapter

_HAS_ZTI_HELPER = importlib.util.find_spec("ztijwthelper") is not None


class SeedProviderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.adapter = SeedChatCompletionsAdapter()
        self.request = {
            "model": "fixture",
            "input": [{"role": "user", "content": "Observe."}],
            "tools": [
                {
                    "type": "function",
                    "name": "move",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pose": {"type": "array", "items": {"type": "number"}},
                            "label": {"type": "string"},
                        },
                        "required": ["pose"],
                        "additionalProperties": False,
                    },
                }
            ],
        }
        self.encoded = self.adapter.encode_request(self.request)

    def decode(self, content: str, reason: str = "stop") -> dict:
        body = {"id": "fixture", "choices": [{"finish_reason": reason, "message": {"content": content}}]}
        return json.loads(self.adapter.decode_response(json.dumps(body).encode(), self.encoded.decode_state).body)

    def test_tools_are_explicit_and_input_is_unchanged(self) -> None:
        self.assertIn("move", self.encoded.body["messages"][0]["content"])
        self.assertNotIn("tools", self.encoded.body)
        self.assertEqual(len(self.request["input"]), 1)

    def test_reasoning_cannot_execute_tools(self) -> None:
        reply = self.decode(
            '<think_never_used_test><seed:tool_call><function name="move"/></seed:tool_call></think_never_used_test>Done'
        )
        self.assertEqual([x["type"] for x in reply["output"]], ["message"])

    def test_cache_usage_is_preserved(self) -> None:
        body = {
            "choices": [{"finish_reason": "stop", "message": {"content": "OK"}}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 1,
                "total_tokens": 101,
                "num_cache_hit_tokens": 90,
            },
        }
        reply = json.loads(self.adapter.decode_response(json.dumps(body).encode(), self.encoded.decode_state).body)
        self.assertEqual(reply["usage"]["input_tokens_details"]["cached_tokens"], 90)

    def test_typed_arguments_and_escaping(self) -> None:
        reply = self.decode(
            '<seed:tool_call><function name="move"><parameter name="pose">[1,2,3]</parameter>'
            '<parameter name="label">A &amp; B</parameter></function></seed:tool_call>'
        )
        call = reply["output"][0]
        self.assertEqual(json.loads(call["arguments"]), {"pose": [1, 2, 3], "label": "A & B"})
        self.request["input"] += reply["output"] + [
            {"type": "function_call_output", "call_id": call["call_id"], "output": "ack"}
        ]
        history = self.adapter.encode_request(self.request).body["messages"]
        self.assertIn("A &amp; B", history[-2]["content"])
        self.assertIn(call["call_id"], history[-1]["content"])

    def test_observed_parameter_delimiter_typo(self) -> None:
        reply = self.decode(
            '<seed:tool_call><function name="move"><parameter name="pose":">[1,2,3]</parameter></function></seed:tool_call>'
        )
        self.assertEqual(json.loads(reply["output"][0]["arguments"]), {"pose": [1, 2, 3]})
        # Similar-looking malformed attributes must not receive speculative repairs.
        with self.assertRaises((ValueError, ET.ParseError)):
            self.decode(
                '<seed:tool_call><function name="move">'
                '<parameter name="pose" unexpected:>[1,2,3]</parameter></function></seed:tool_call>'
            )

    def test_rejects_unknown_duplicate_missing_wrong_type_and_truncated(self) -> None:
        import jsonschema

        cases = [
            '<function name="undeclared"/>',
            '<function name="move"><parameter name="pose">[1]</parameter><parameter name="pose">[2]</parameter></function>',
            '<function name="move"/>',
            '<function name="move"><parameter name="pose">"bad"</parameter></function>',
        ]
        for xml in cases:
            with self.subTest(xml=xml), self.assertRaises((ValueError, jsonschema.ValidationError)):
                self.decode("<seed:tool_call>" + xml + "</seed:tool_call>")
        with self.assertRaises(ValueError):
            self.decode(
                '<seed:tool_call><function name="move"><parameter name="pose">[1]</parameter></function></seed:tool_call>',
                "length",
            )
        with self.assertRaises(ValueError):
            self.decode("<seed:tool_call><function")

    @pytest.mark.internal
    @unittest.skipUnless(_HAS_ZTI_HELPER, "optional ztijwthelper SDK not installed")
    def test_session_header_is_stable_and_not_logged(self) -> None:
        with patch("ztijwthelper.ZTIJwtHelper") as helper:
            helper.return_value.get_jwt_svid.return_value = "secret-test-token"
            session = self.adapter.open_session(None, "")
            first: dict[str, str] = {}
            second: dict[str, str] = {}
            exchange: dict[str, object] = {}
            session.prepare_request({}, first, exchange)
            session.prepare_request({}, second, exchange)
            self.assertEqual(first["x-xperf-session-id"], second["x-xperf-session-id"])
            self.assertNotIn("secret-test-token", json.dumps(exchange))


if __name__ == "__main__":
    unittest.main()
