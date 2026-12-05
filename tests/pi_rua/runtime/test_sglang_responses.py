"""Validate namespace identity across SGLang Responses JSON and SSE boundaries."""

from __future__ import annotations

import copy
import json
import unittest

from pi_rua.runtime.provider.protocols.sse import decode_events, encode_events
from pi_rua.runtime.provider.registry import build_provider_adapter


class RoutingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.adapter = build_provider_adapter("sglang.responses", client_protocol="responses")
        self.request = {
            "tools": [
                {
                    "type": "namespace",
                    "name": "robot",
                    "tools": [{"type": "function", "name": "observe", "parameters": {"type": "object"}}],
                }
            ],
            "input": [
                {"type": "function_call", "namespace": "robot", "name": "observe", "arguments": "{}", "call_id": "c1"},
                {"type": "function_call_output", "call_id": "c1", "output": "unchanged"},
                {"role": "user", "content": [{"type": "input_image", "image_url": "data:image/png;base64,AAAA"}]},
            ],
            "tool_choice": {"type": "function", "namespace": "robot", "name": "observe"},
        }

    def test_request_identity_and_images(self) -> None:
        original = copy.deepcopy(self.request)
        body = self.adapter.encode_request(self.request).body
        self.assertEqual(self.request, original)
        self.assertEqual(body["tools"][0]["name"], "robot__observe")
        self.assertEqual(body["input"][0]["name"], "robot__observe")
        self.assertEqual(body["tool_choice"]["name"], "robot__observe")
        self.assertEqual(body["input"][1:], original["input"][1:])

    def test_json_and_sse_restore_calls(self) -> None:
        state = self.adapter.encode_request(self.request).decode_state
        item = {"type": "function_call", "name": "robot__observe", "arguments": "{}", "call_id": "c2"}
        response = {"output": [item]}
        restored = json.loads(self.adapter.decode_response(json.dumps(response).encode(), state).body)
        expected = dict(item, name="observe", namespace="robot")
        self.assertEqual(restored["output"][0], expected)
        stream = encode_events(
            [
                {"type": "response.output_item.added", "item": item},
                {"type": "response.completed", "response": response},
            ],
            has_done=True,
        )
        events, done = decode_events(self.adapter.decode_response(stream, state).body)
        self.assertTrue(done)
        self.assertEqual(events[0]["item"], expected)
        self.assertEqual(events[1]["response"]["output"][0], expected)

    def test_qwen_history_does_not_split_reasoning_from_calls(self) -> None:
        adapter = build_provider_adapter("sglang.qwen_responses", client_protocol="responses")
        request = copy.deepcopy(self.request)
        request["input"][:0] = [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Plan"}]},
            {
                "type": "message",
                "role": "assistant",
                "phase": "commentary",
                "content": [{"type": "output_text", "text": "Observe first"}],
            },
        ]
        original = copy.deepcopy(request)
        encoded = adapter.encode_request(request)
        self.assertEqual(request, original)
        self.assertEqual(encoded.body["input"][0], original["input"][0])
        self.assertNotIn("phase", encoded.body["input"][1])
        self.assertEqual(encoded.body["input"][1]["content"], original["input"][1]["content"])
        self.assertEqual(encoded.body["input"][2]["name"], "robot__observe")
        self.assertEqual(encoded.body["input"][3:], original["input"][3:])
        self.assertEqual(self.adapter.encode_request(request).body["input"][1]["phase"], "commentary")
        response = {"output": [original["input"][1]]}
        restored = adapter.decode_response(json.dumps(response).encode(), encoded.decode_state)
        self.assertEqual(json.loads(restored.body), response)
        self.assertEqual(adapter.encode_request({"input": "hello"}).body["input"], "hello")


if __name__ == "__main__":
    unittest.main()
