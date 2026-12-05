"""Provider SSE timing, retry isolation, and transport stream tests."""

import asyncio
import json
import unittest
from unittest.mock import patch

import httpx

from pi_rua.runtime.provider.backends.passthrough import PassthroughAdapter
from pi_rua.runtime.provider.client import ModelClient, _rate_limit_delay_s
from pi_rua.runtime.provider.timing import ContentTiming
from pi_rua.runtime.provider.transport import ModelTransport


class TimingAndTransportTests(unittest.TestCase):
    def test_chunk_boundaries_heartbeats_and_content(self):
        record = {}
        observer = ContentTiming(record)
        observer.feed(b': ping\n\ndata: {"type":"response.created"}\n\n', 0.1)
        self.assertNotIn("first_content_s", record)
        event = b'data: {"type":"response.reasoning_summary_text.delta","delta":"hello"}\r\n\r\n'
        for piece in (event[:20], event[20:60], event[60:]):
            observer.feed(piece, 0.3)
        observer.feed(b'data: {"type":"response.output_text.delta","delta":"answer"}\n\n', 0.7)
        self.assertEqual(record["first_content_s"], 0.3)
        self.assertEqual(record["first_text_s"], 0.7)
        self.assertEqual(record["content_events"], 2)
        self.assertNotIn("hello", str(record))

    def test_unknown_events_do_not_break_transport(self):
        record = {}
        observer = ContentTiming(record)
        for obj in [
            {"type": 9},
            {"choices": 5},
            {"choices": [None, {"delta": 3}]},
            {"choices": [{"delta": {"tool_calls": [5, {"function": 3}]}}]},
        ]:
            observer.feed(b"data: " + json.dumps(obj).encode() + b"\n\n", 0.5)
        self.assertEqual(record, {"last_event_s": 0.5})
        self.assertNotIn("first_content_s", record)

    def test_retry_timing_is_per_attempt(self):
        client = ModelClient(
            "https://fixture.test/v1",
            adapter=PassthroughAdapter("responses"),
            max_retries=1,
            retry_backoff_initial_s=0,
        )
        seen = []

        def send(*args, timing=None, **kwargs):
            timing["headers_s"] = len(seen) + 1
            seen.append(timing)
            if len(seen) == 1:
                raise httpx.ConnectError("fixture failure")
            return 200, {}, b'{"status":"completed","output":[]}'

        try:
            with patch("pi_rua.runtime.provider.client._send_provider_request", side_effect=send):
                response = client.request({"input": "x"}, headers={})
            self.assertEqual(len(response.attempts), 2)
            self.assertEqual(response.attempts[0]["timing"]["headers_s"], 1)
            self.assertEqual(response.attempts[1]["timing"]["headers_s"], 2)
            self.assertIn("error", response.attempts[0])
            self.assertIsNot(seen[0], seen[1])
        finally:
            client.close()

    def test_chat_tools_and_empty_deltas(self):
        record = {}
        observer = ContentTiming(record)
        observer.feed(b'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}\n\n', 0.1)
        observer.feed(
            b'data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"{}"}}]}}]}\n\n',
            0.5,
        )
        self.assertEqual(record["first_tool_s"], 0.5)
        self.assertNotIn("first_text_s", record)

    def test_transport_preserves_bytes_and_cancellation(self):
        async def check():
            raw = b'data: {"type":"response.output_text.delta","delta":"ok"}\n\n'

            class Stream(httpx.AsyncByteStream):
                async def __aiter__(self):
                    yield raw[:10]
                    await asyncio.sleep(0.01)
                    yield raw[10:]

            transport = ModelTransport(timeout_s=1)
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(
                    lambda r: httpx.Response(
                        200, headers={"content-type": "text/event-stream"}, stream=Stream()
                    )
                )
            ) as client:
                transport._client = client
                timing = {}
                response = await transport._request(
                    "POST", "https://fixture.test", {"content": b"", "headers": {}}, timing
                )
                self.assertEqual(response.content, raw)
                self.assertGreaterEqual(timing["first_text_s"], 0.005)
                self.assertGreaterEqual(timing["response_end_s"], timing["first_content_s"])
                self.assertFalse(transport._tasks)
                task = asyncio.create_task(
                    transport._request("POST", "https://fixture.test", {"content": b"", "headers": {}}, {})
                )
                await asyncio.sleep(0.001)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertFalse(transport._tasks)

        asyncio.run(check())

    def test_truncated_stream_is_not_delivered(self):
        async def check():
            class Stream(httpx.AsyncByteStream):
                async def __aiter__(self):
                    yield b"data: partial"
                    raise httpx.RemoteProtocolError("truncated fixture")

            transport = ModelTransport(timeout_s=1)
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(lambda r: httpx.Response(200, stream=Stream()))
            ) as client:
                transport._client = client
                with self.assertRaises(httpx.RemoteProtocolError):
                    await transport._request(
                        "POST", "https://fixture.test", {"content": b"", "headers": {}}, {}
                    )
                self.assertFalse(transport._tasks)

        asyncio.run(check())

    def test_rate_limit_header_sleep_and_429_retries(self):
        import time as _time

        self.assertEqual(_rate_limit_delay_s({"Retry-After": "12"}), 12.0)
        future_epoch = str(int(_time.time()) + 20)
        self.assertGreaterEqual(_rate_limit_delay_s({"X-Ratelimit-Reset": future_epoch}), 18.0)

        client = ModelClient(
            "https://fixture.test/v1",
            adapter=PassthroughAdapter("responses"),
            max_retries=4,
            retry_backoff_initial_s=5,
        )
        replies = [
            (429, {"Retry-After": "7"}, b'{"error":{"code":"rpm_rate_limited","message":"Retry after 7s"}}'),
            (429, {"Retry-After": "3"}, b'{"error":{"code":"tpm_rate_limited","message":"Retry after 3s"}}'),
            (200, {}, b'{"status":"completed","output":[]}'),
        ]
        waits: list[float] = []
        try:
            with (
                patch("pi_rua.runtime.provider.client._send_provider_request", side_effect=replies),
                patch.object(client._cancelled, "wait", side_effect=lambda s: (waits.append(s), False)[1]),
            ):
                resp = client.request({"input": "x"}, headers={})
            self.assertEqual(resp.status, 200)
            self.assertEqual(len(resp.attempts), 3)
            # First retry honors Retry-After=7 (> base 5) + jitter; second retry uses base 10 (> Retry-After=3) + jitter
            self.assertGreaterEqual(waits[0], 7.0)
            self.assertGreaterEqual(waits[1], 10.0)
        finally:
            client.close()

    def test_anthropic_messages_sse_timing_and_client_usage(self):
        from pi_rua.runtime.provider.protocols.messages import MessagesProtocol

        sse = (
            b'event: message_start\n'
            b'data: {"type":"message_start","message":{"id":"msg_01","type":"message","role":"assistant","content":[],"stop_reason":null,"usage":{"input_tokens":1200,"cache_read_input_tokens":5000,"cache_creation_input_tokens":0,"output_tokens":0}}}\n\n'
            b'event: content_block_start\n'
            b'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}\n\n'
            b'event: content_block_delta\n'
            b'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"plan"}}\n\n'
            b'event: content_block_stop\n'
            b'data: {"type":"content_block_stop","index":0}\n\n'
            b'event: content_block_start\n'
            b'data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"call_1","name":"mcp__pi_rua__capture_scene","input":{}}}\n\n'
            b'event: content_block_delta\n'
            b'data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{}"}}\n\n'
            b'event: content_block_stop\n'
            b'data: {"type":"content_block_stop","index":1}\n\n'
            b'event: message_delta\n'
            b'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":96,"output_tokens_details":{"thinking_tokens":20}}}\n\n'
            b'event: message_stop\n'
            b'data: {"type":"message_stop"}\n\n'
        )
        record = {}
        observer = ContentTiming(record)
        observer.feed(sse, 0.4)
        self.assertEqual(record["provider_response_id"], "msg_01")
        self.assertEqual(record["first_reasoning_s"], 0.4)
        self.assertEqual(record["first_tool_s"], 0.4)
        self.assertEqual(record["raw_usage"]["input_tokens"], 1200)
        self.assertEqual(record["raw_usage"]["cache_read_input_tokens"], 5000)
        self.assertEqual(record["raw_usage"]["output_tokens"], 96)

        client = ModelClient(
            "https://fixture.test/anthropic",
            adapter=PassthroughAdapter("messages"),
            protocol=MessagesProtocol(),
            max_retries=0,
        )
        try:
            with patch(
                "pi_rua.runtime.provider.client._send_provider_request",
                return_value=(200, {}, sse),
            ):
                resp = client.request({"model": "deepseek-flash", "messages": [{"role": "user", "content": "hi"}]}, headers={})
            self.assertTrue(resp.attempts[0]["usage_available"])
            self.assertEqual(resp.attempts[0]["raw_usage"]["input_tokens"], 1200)
            self.assertEqual(resp.attempts[0]["raw_usage"]["cache_read_input_tokens"], 5000)
            self.assertEqual(resp.attempts[0]["raw_usage"]["output_tokens"], 96)
        finally:
            client.close()


if __name__ == "__main__":
    unittest.main()
