"""Offline checks for Claude's Seed Messages boundary."""

from __future__ import annotations

import copy
import json
import unittest

from pi_rua.runtime.provider.backends.seed.messages import SeedMessagesAdapter
from pi_rua.runtime.provider.protocols.messages import message_response


class MessagesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.adapter = SeedMessagesAdapter()
        self.request = {
            "model": "fixture",
            "stream": True,
            "messages": [{"role": "user", "content": "Observe"}],
            "tools": [{"name": "observe", "input_schema": {"type": "object", "properties": {}}}],
        }

    def reply(self, content: str, reason: str = "stop") -> dict:
        encoded = self.adapter.encode_request(self.request)
        body = {
            "choices": [{"finish_reason": reason, "message": {"content": content}}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 5,
                "total_tokens": 105,
                "num_cache_hit_tokens": 80,
            },
        }
        return message_response(self.adapter.decode_response(json.dumps(body).encode(), encoded.decode_state).body)

    def test_stream_and_json_roundtrip(self) -> None:
        for streaming in (True, False):
            self.request["stream"] = streaming
            reply = self.reply("Done")
            self.assertEqual(reply["content"], [{"type": "text", "text": "Done"}])
            self.assertEqual(reply["stop_reason"], "end_turn")
            self.assertEqual(reply["usage"]["input_tokens"], 20)
            self.assertEqual(reply["usage"]["cache_read_input_tokens"], 80)
            self.assertEqual(self.reply("Partial", "length")["stop_reason"], "max_tokens")

    def test_parallel_calls_images_identity_and_immutable_request(self) -> None:
        reply = self.reply('<seed:tool_call><function name="observe"/><function name="observe"/></seed:tool_call>')
        self.assertEqual(reply["stop_reason"], "tool_use")
        calls = reply["content"]
        self.assertNotEqual(calls[0]["id"], calls[1]["id"])
        self.request["messages"] += [
            {"role": "assistant", "content": calls},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": c["id"],
                        "content": [
                            {
                                "type": "image",
                                "source": {"type": "base64", "media_type": "image/png", "data": "AA=="},
                            },
                            {"type": "text", "text": "observed"},
                        ],
                    }
                    for c in calls
                ],
            },
        ]
        original = copy.deepcopy(self.request)
        encoded = self.adapter.encode_request(self.request)
        self.assertEqual(original, self.request)
        for message, call in zip(encoded.body["messages"][-2:], calls, strict=True):
            self.assertIn(call["id"], message["content"][0]["text"])
            self.assertEqual(message["content"][1]["image_url"]["url"], "data:image/png;base64,AA==")

    def test_unsupported_and_malformed_fail_closed(self) -> None:
        for kind in ("document", "thinking", "tool_reference"):
            with self.assertRaises(ValueError):
                self.adapter.encode_request(
                    {"model": "fixture", "messages": [{"role": "user", "content": [{"type": kind}]}]}
                )
        with self.assertRaises(ValueError):
            self.reply("<think_never_used_test>unfinished")
        with self.assertRaises(ValueError):
            self.reply('<seed:tool_call><function name="unknown"/></seed:tool_call>')


if __name__ == "__main__":
    unittest.main()
