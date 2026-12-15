"""Unit tests for Layer-1 SubloopModelClient protocol and RuntimeSubloopModelClient."""
from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from typing import Any

from pi_rua.runtime.provider.subloop_client import (
    RuntimeSubloopModelClient,
    SubloopModelClient,
    SubloopToolCall,
    SubloopTurnError,
    SubloopTurnRequest,
    SubloopTurnResponse,
    create_runtime_subloop_client,
)


def _sse_response_bytes(event_type: str, response_payload: dict[str, Any]) -> bytes:
    body = f"event: {event_type}\ndata: {json.dumps({'type': event_type, 'response': response_payload})}\n\n"
    return body.encode("utf-8")


class _FakeTransportClient:
    """Deterministic stub mimicking ModelClient.request() / close()."""

    def __init__(self, replies: list[tuple[int, bytes, dict[str, Any] | None]]) -> None:
        self._replies = list(replies)
        self.requests: list[dict[str, Any]] = []
        self.closed = False

    def request(
        self,
        body: dict[str, Any],
        *,
        headers: dict[str, str],
        request_path: str,
        attempts: list[dict[str, Any]],
    ) -> Any:
        self.requests.append({"body": dict(body), "headers": dict(headers), "path": request_path})
        if not self._replies:
            raise AssertionError("Unexpected extra call to _FakeTransportClient.request")
        status, raw_bytes, raw_usage = self._replies.pop(0)
        if raw_usage is not None:
            attempts.append({"raw_usage": raw_usage})
        return SimpleNamespace(status=status, body=raw_bytes)

    def close(self) -> None:
        self.closed = True


class RuntimeSubloopModelClientTests(unittest.TestCase):
    def test_conforms_to_subloop_model_client_protocol(self) -> None:
        fake = _FakeTransportClient([])
        client = create_runtime_subloop_client(
            model="test-model",
            provider="passthrough.responses",
            client=fake,
        )
        self.assertIsInstance(client, SubloopModelClient)
        self.assertIsInstance(client, RuntimeSubloopModelClient)

    def test_parses_text_tool_calls_headers_reasoning_and_usage(self) -> None:
        payload = {
            "id": "resp_1",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "Calling helper tool."}],
                },
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "inspect_region",
                    "arguments": json.dumps({"region": [0, 0, 100, 100]}),
                },
            ],
            "usage": {"input_tokens": 120, "output_tokens": 35, "total_tokens": 155},
        }
        fake = _FakeTransportClient([(200, _sse_response_bytes("response.completed", payload), None)])
        client = RuntimeSubloopModelClient(
            model="test-model",
            client=fake,
            api_key="sk-secret",
            reasoning_effort="medium",
            owns_client=False,
        )
        req = SubloopTurnRequest(
            instructions="Locate feature.",
            input_items=[{"role": "user", "content": [{"type": "input_text", "text": "find it"}]}],
            tools=[{"type": "function", "name": "inspect_region", "parameters": {"type": "object"}}],
            tool_choice="auto",
            max_output_tokens=512,
            previous_response_id="resp_prev",
        )
        resp = client.complete_turn(req)
        self.assertIsInstance(resp, SubloopTurnResponse)
        self.assertEqual(resp.response_id, "resp_1")
        self.assertEqual(resp.assistant_text, "Calling helper tool.")
        self.assertEqual(
            resp.tool_calls,
            (SubloopToolCall(call_id="call_1", name="inspect_region", arguments_json='{"region": [0, 0, 100, 100]}'),),
        )
        self.assertEqual(resp.usage["input_tokens"], 120)
        self.assertEqual(resp.usage["output_tokens"], 35)
        self.assertEqual(resp.usage["exchanges"], 1)
        self.assertEqual(len(resp.output_items), 2)

        sent = fake.requests[0]
        self.assertEqual(sent["path"], "/v1/responses")
        self.assertEqual(sent["headers"]["Authorization"], "Bearer sk-secret")
        self.assertEqual(sent["body"]["model"], "test-model")
        self.assertEqual(sent["body"]["tool_choice"], "auto")
        self.assertEqual(sent["body"]["previous_response_id"], "resp_prev")
        self.assertEqual(sent["body"]["reasoning"], {"effort": "medium"})

    def test_tool_choice_none_and_dict_arguments_serialization(self) -> None:
        payload = {
            "id": "resp_2",
            "status": "completed",
            "output": [
                {
                    "type": "function_call",
                    "call_id": "call_dict",
                    "name": "tool_a",
                    "arguments": {"x": 1},
                },
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": '{"status": "ok"}'}],
                },
            ],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
        fake = _FakeTransportClient([(200, _sse_response_bytes("response.completed", payload), None)])
        client = RuntimeSubloopModelClient(model="test-model", client=fake, owns_client=False)
        resp = client.complete_turn(
            SubloopTurnRequest(
                instructions="Synthesize.",
                input_items=[],
                tools=[{"type": "function", "name": "tool_a", "parameters": {"type": "object"}}],
                tool_choice="none",
                max_output_tokens=256,
            )
        )
        self.assertEqual(fake.requests[0]["body"]["tool_choice"], "none")
        self.assertEqual(json.loads(resp.tool_calls[0].arguments_json), {"x": 1})
        self.assertEqual(resp.assistant_text, '{"status": "ok"}')

    def test_incomplete_and_http_error_raise_subloop_turn_error_preserving_usage(self) -> None:
        inc_payload = {
            "id": "resp_inc",
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [],
            "usage": {"input_tokens": 400, "output_tokens": 2048},
        }
        fake = _FakeTransportClient(
            [
                (200, _sse_response_bytes("response.incomplete", inc_payload), None),
                (500, b"upstream timeout", {"input_tokens": 25, "output_tokens": 0}),
            ]
        )
        client = RuntimeSubloopModelClient(model="test-model", client=fake, owns_client=False)
        req = SubloopTurnRequest(
            instructions="Locate.",
            input_items=[],
            tools=[],
            tool_choice="auto",
            max_output_tokens=1024,
        )
        with self.assertRaises(SubloopTurnError) as ctx_inc:
            client.complete_turn(req)
        self.assertEqual(ctx_inc.exception.usage["input_tokens"], 400)
        self.assertEqual(ctx_inc.exception.usage["output_tokens"], 2048)
        self.assertEqual(ctx_inc.exception.incomplete_details, {"reason": "max_output_tokens"})

        with self.assertRaises(SubloopTurnError) as ctx_http:
            client.complete_turn(req)
        self.assertIn("HTTP 500", str(ctx_http.exception))
        self.assertEqual(ctx_http.exception.usage["input_tokens"], 25)

    def test_close_respects_ownership(self) -> None:
        injected = _FakeTransportClient([])
        client_unowned = RuntimeSubloopModelClient(model="m", client=injected, owns_client=False)
        client_unowned.close()
        self.assertFalse(injected.closed)

        owned = _FakeTransportClient([])
        client_owned = RuntimeSubloopModelClient(model="m", client=owned, owns_client=True)
        client_owned.close()
        client_owned.close()
        self.assertTrue(owned.closed)


if __name__ == "__main__":
    unittest.main()
