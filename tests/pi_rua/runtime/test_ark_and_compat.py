"""Tests for preflight usage normalization and recorded-request replay."""

import base64
import gzip
import json
import tempfile
import unittest
from pathlib import Path

from pi_rua.runtime.provider.backends import (
    SGLangChatCompletionsAdapter,
)
from pi_rua.runtime.provider.backends.sglang.chat_completions import (
    SGLangChatCompletionsAdapter as CanonicalSGLangAdapter,
)
from pi_rua.runtime.provider.preflight import (
    extract_terminal_response,
    load_recorded_request,
    normalize_usage,
)
from pi_rua.runtime.provider.registry import list_provider_profiles


class ArkAdapterTests(unittest.TestCase):
    def test_canonical_exports(self):
        self.assertIs(SGLangChatCompletionsAdapter, CanonicalSGLangAdapter)

    def test_registry_builtin_profiles(self):
        profiles = list_provider_profiles(client_protocol="responses")
        self.assertIn("qwen.responses", profiles)
        self.assertIn("sglang.chat_completions", profiles)

    def test_extract_terminal_response_sse_and_json(self):
        sse = b'data: {"type":"response.completed","response":{"id":"r1","status":"completed","usage":{"total_tokens":42}}}\n\n'
        self.assertEqual(extract_terminal_response(sse), {"id": "r1", "status": "completed", "usage": {"total_tokens": 42}})
        plain = b'{"id":"r2","status":"incomplete"}'
        self.assertEqual(extract_terminal_response(plain), {"id": "r2", "status": "incomplete"})

    def test_preflight_normalize_usage_and_replay_hydration(self):
        u = normalize_usage(
            {
                "input_tokens": 100,
                "output_tokens": 25,
                "input_tokens_details": {"cached_tokens": 64},
                "output_tokens_details": {"reasoning_tokens": 10},
            }
        )
        self.assertEqual(u["total_tokens"], 125)
        self.assertEqual(u["total_tokens_source"], "input_plus_output")
        self.assertEqual(u["cached_tokens"], 64)
        self.assertEqual(u["reasoning_tokens"], 10)

        # Anthropic Messages usage: input_tokens is uncached only, cache_* are top-level.
        au = normalize_usage(
            {
                "input_tokens": 975,
                "cache_creation_input_tokens": 125,
                "cache_read_input_tokens": 18944,
                "output_tokens": 401,
                "output_tokens_details": {"thinking_tokens": 253},
            }
        )
        self.assertEqual(au["input_tokens"], 20044)
        self.assertEqual(au["cached_tokens"], 18944)
        self.assertEqual(au["cache_write_tokens"], 125)
        self.assertEqual(au["output_tokens"], 401)
        self.assertEqual(au["total_tokens"], 20445)
        self.assertEqual(au["reasoning_tokens"], 253)

        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            images = session / "images"
            exchange = session / "codex_responses" / "exchange_0000"
            images.mkdir(parents=True)
            exchange.mkdir(parents=True)
            raw_bytes = b"\x89PNG\r\n"
            (images / "cam.png").write_bytes(raw_bytes)
            req_file = exchange / "request.json"
            req_file.write_text(
                json.dumps(
                    {
                        "image": {
                            "$uni_robot_agent_image": "images/cam.png",
                            "media_type": "image/png",
                            "size": len(raw_bytes),
                        }
                    }
                )
            )
            restored = load_recorded_request(req_file)
            self.assertTrue(restored["image"].startswith("data:image/png;base64,"))

    def test_load_recorded_request_dual_read_and_guards(self):
        raw_bytes = b"\x89PNG\r\n\x1a\nfake-image-bytes"
        expected_uri = "data:image/png;base64," + base64.b64encode(raw_bytes).decode()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / "session"
            images = session / "images"
            exchange = session / "codex_responses" / "exchange_0000"
            images.mkdir(parents=True)
            exchange.mkdir(parents=True)
            (images / "cam.png").write_bytes(raw_bytes)
            outside = root / "outside.png"
            outside.write_bytes(raw_bytes)

            for ref_key in ("$uni_robot_agent_image", "$pi_rua_image"):
                payload = {
                    "model": "Qwen/Qwen3.8-Flash-Next",
                    "stream": False,
                    "input": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": "Inspect"},
                                {
                                    "type": "input_image",
                                    "image_url": {
                                        ref_key: "images/cam.png",
                                        "media_type": "image/png",
                                        "size": len(raw_bytes),
                                    },
                                },
                            ],
                        }
                    ],
                }
                with self.subTest(ref_key=ref_key, format="json"):
                    req_file = exchange / "request.json"
                    req_file.write_text(json.dumps(payload))
                    restored = load_recorded_request(req_file)
                    self.assertEqual(
                        restored["input"][0]["content"][1]["image_url"],
                        expected_uri,
                    )
                    encoded = SGLangChatCompletionsAdapter().encode_request(restored).body
                    self.assertEqual(
                        encoded["messages"][0]["content"][1]["image_url"]["url"],
                        expected_uri,
                    )

                with self.subTest(ref_key=ref_key, format="gz"):
                    gz_file = exchange / "request.json.gz"
                    gz_file.write_bytes(gzip.compress(json.dumps(payload).encode()))
                    restored = load_recorded_request(gz_file)
                    self.assertEqual(
                        restored["input"][0]["content"][1]["image_url"],
                        expected_uri,
                    )

                for bad_path in ("../outside.png", str(outside)):
                    with self.subTest(ref_key=ref_key, escape=bad_path):
                        escape_file = exchange / "escape.json"
                        escape_file.write_text(
                            json.dumps(
                                {
                                    "image": {
                                        ref_key: bad_path,
                                        "media_type": "image/png",
                                        "size": len(raw_bytes),
                                    }
                                }
                            )
                        )
                        with self.assertRaisesRegex(ValueError, "escapes"):
                            load_recorded_request(escape_file)

                with self.subTest(ref_key=ref_key, guard="size_mismatch"):
                    size_file = exchange / "bad_size.json"
                    size_file.write_text(
                        json.dumps(
                            {
                                "image": {
                                    ref_key: "images/cam.png",
                                    "media_type": "image/png",
                                    "size": len(raw_bytes) + 1,
                                }
                            }
                        )
                    )
                    with self.assertRaisesRegex(ValueError, "size mismatch"):
                        load_recorded_request(size_file)

            mixed_file = exchange / "mixed.json"
            mixed_file.write_text(
                json.dumps(
                    {
                        "images": [
                            {
                                "$uni_robot_agent_image": "images/cam.png",
                                "media_type": "image/png",
                                "size": len(raw_bytes),
                            },
                            {
                                "$pi_rua_image": "images/cam.png",
                                "media_type": "image/png",
                                "size": len(raw_bytes),
                            },
                        ]
                    }
                )
            )
            self.assertEqual(load_recorded_request(mixed_file)["images"], [expected_uri, expected_uri])


if __name__ == "__main__":
    unittest.main()
