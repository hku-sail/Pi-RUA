"""Tests for lazy provider registry, directory prefix mapping, FlatResponsesAdapter, and profile smoke tests."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

import pi_rua.runtime.provider.backends as backends_pkg
from pi_rua.runtime.provider.backends._responses_common import FlatResponsesAdapter
from pi_rua.runtime.provider.contracts import DecodedResponse, EncodedRequest
from pi_rua.runtime.provider.registry import (
    _BUILTIN_PROFILES,
    _PROFILES,
    ProviderProfile,
    build_provider_adapter,
    list_provider_profiles,
    register_provider_profile,
    validate_provider_profile,
)


def _sample_request(client_protocol: str) -> dict:
    if client_protocol == "responses":
        return {
            "model": "test-model",
            "stream": False,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": "hello"}]}],
        }
    if client_protocol == "messages":
        return {
            "model": "test-model",
            "max_tokens": 64,
            "stream": False,
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
        }
    if client_protocol == "gemini":
        return {
            "model": "test-model",
            "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
        }
    raise AssertionError(f"Unexpected client_protocol: {client_protocol}")


def _sample_upstream_response(upstream_protocol: str) -> bytes:
    if upstream_protocol == "responses":
        return json.dumps(
            {
                "id": "resp_1",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "ok"}],
                    }
                ],
                "usage": {"input_tokens": 4, "output_tokens": 2, "total_tokens": 6},
            }
        ).encode()
    if upstream_protocol == "chat_completions":
        return json.dumps(
            {
                "id": "chat_1",
                "model": "test-model",
                "created": 1,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "ok"},
                    }
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
            }
        ).encode()
    if upstream_protocol == "messages":
        return json.dumps(
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 4, "output_tokens": 2},
            }
        ).encode()
    raise AssertionError(f"Unexpected upstream_protocol: {upstream_protocol}")


class ProviderRegistryTests(unittest.TestCase):
    def test_lazy_import_loads_no_vendor_modules_until_build(self) -> None:
        script = r"""
import json, sys
import pi_rua.runtime.provider.registry as reg

prefix = "pi_rua.runtime.provider.backends."
before = sorted(m for m in sys.modules if m.startswith(prefix))

reg.build_provider_adapter("tencent.responses", client_protocol="responses")
after_tencent = sorted(m for m in sys.modules if m.startswith(prefix))

reg.build_provider_adapter("qwen.responses", client_protocol="responses")
after_qwen = sorted(m for m in sys.modules if m.startswith(prefix))

print(json.dumps({
    "before": before,
    "after_tencent": after_tencent,
    "after_qwen": after_qwen,
}))
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertEqual(data["before"], [])

        shared = {
            "pi_rua.runtime.provider.backends.passthrough",
            "pi_rua.runtime.provider.backends._responses_common",
            "pi_rua.runtime.provider.backends._chat_common",
        }
        tencent_vendors = {
            m.split(".")[4]
            for m in data["after_tencent"]
            if m not in shared
        }
        self.assertEqual(tencent_vendors, {"tencent"})

        qwen_vendors = {
            m.split(".")[4]
            for m in data["after_qwen"]
            if m not in shared
        }
        # Qwen must not pull in Volcengine or any other unrelated vendor.
        self.assertEqual(qwen_vendors, {"tencent", "qwen"})

    def test_all_profiles_instantiate_match_directory_prefix_and_smoke_codec(self) -> None:
        profiles = tuple(p.name for p in _BUILTIN_PROFILES)
        self.assertGreaterEqual(len(profiles), 11)

        for name in profiles:
            with self.subTest(profile=name):
                profile = _PROFILES[name]
                adapter = build_provider_adapter(name, client_protocol=profile.client_protocol)
                self.assertEqual(adapter.profile_name, name)

                vendor = name.split(".", 1)[0]
                module_name = type(adapter).__module__
                if vendor == "passthrough":
                    self.assertEqual(module_name, "pi_rua.runtime.provider.backends.passthrough")
                else:
                    self.assertTrue(
                        module_name.startswith(f"pi_rua.runtime.provider.backends.{vendor}."),
                        f"Profile {name!r} resolved to {module_name!r}, expected prefix {vendor!r}",
                    )

                encoded = adapter.encode_request(_sample_request(profile.client_protocol))
                self.assertIsInstance(encoded, EncodedRequest)
                decoded = adapter.decode_response(
                    _sample_upstream_response(profile.upstream_protocol),
                    encoded.decode_state,
                )
                self.assertIsInstance(decoded, DecodedResponse)
                self.assertTrue(decoded.body)

    def test_flat_responses_adapters_share_vendor_neutral_base(self) -> None:
        flat_profiles = (
            "sglang.responses",
            "sglang.qwen_responses",
            "qwen.responses",
        )
        for name in flat_profiles:
            with self.subTest(profile=name):
                adapter = build_provider_adapter(name, client_protocol="responses")
                self.assertIsInstance(adapter, FlatResponsesAdapter)

    def test_backends_top_level_directory_layout(self) -> None:
        backends_dir = Path(backends_pkg.__file__).resolve().parent
        top_py_files = sorted(p.name for p in backends_dir.glob("*.py"))
        self.assertEqual(
            top_py_files,
            ["__init__.py", "_chat_common.py", "_responses_common.py", "passthrough.py"],
        )
        vendor_dirs = {
            p.name
            for p in backends_dir.iterdir()
            if p.is_dir() and p.name != "__pycache__"
        }
        profile_vendors = {
            profile.name.split(".", 1)[0]
            for profile in _BUILTIN_PROFILES
            if not profile.name.startswith("passthrough.")
        }
        self.assertEqual(vendor_dirs, profile_vendors)

    def test_register_provider_profile_programmatic_and_replace(self) -> None:
        class _DummyAdapter:
            def __init__(self, *, tag: str = "v1") -> None:
                self.profile_name = "custom_test.responses"
                self.tag = tag

            def target_url(self, upstream_base_url: str, request_path: str) -> str:
                return upstream_base_url + request_path

            def encode_request(self, request: dict) -> EncodedRequest:
                return EncodedRequest(request, {}, request)

            def decode_response(self, response: bytes, decode_state: dict) -> DecodedResponse:
                return DecodedResponse(response, response)

        name = "custom_test.responses"
        try:
            register_provider_profile(
                ProviderProfile(
                    name,
                    "responses",
                    "responses",
                    _DummyAdapter,
                    {"tag": "v1"},
                )
            )
            self.assertIn(name, list_provider_profiles(client_protocol="responses"))
            adapter = build_provider_adapter(name, client_protocol="responses")
            self.assertEqual(adapter.tag, "v1")

            with self.assertRaises(ValueError):
                register_provider_profile(
                    ProviderProfile(name, "responses", "responses", _DummyAdapter)
                )

            register_provider_profile(
                ProviderProfile(
                    name,
                    "responses",
                    "responses",
                    _DummyAdapter,
                    {"tag": "v2"},
                ),
                replace=True,
            )
            replaced = build_provider_adapter(name, client_protocol="responses")
            self.assertEqual(replaced.tag, "v2")
            self.assertEqual(
                validate_provider_profile(name, client_protocol="responses").name, name
            )
        finally:
            _PROFILES.pop(name, None)

    def test_provider_profile_validation_kwargs_immutability_and_string_target(self) -> None:
        with self.assertRaises(ValueError):
            ProviderProfile("", "responses", "responses", "pi_rua.runtime.provider.backends.passthrough:PassthroughAdapter")
        with self.assertRaises(ValueError):
            ProviderProfile("   ", "responses", "responses", "pi_rua.runtime.provider.backends.passthrough:PassthroughAdapter")
        with self.assertRaises(ValueError):
            ProviderProfile("bad.profile", "", "responses", "pi_rua.runtime.provider.backends.passthrough:PassthroughAdapter")
        with self.assertRaises(ValueError):
            ProviderProfile("bad.profile", "responses", "", "pi_rua.runtime.provider.backends.passthrough:PassthroughAdapter")
        for bad_target in ("no_colon", ":ClsOnly", "pkg.mod:", ":"):
            with self.subTest(bad_target=bad_target), self.assertRaises(ValueError):
                ProviderProfile("bad.profile", "responses", "responses", bad_target)
        with self.assertRaises(TypeError):
            ProviderProfile("bad.profile", "responses", "responses", 123)  # type: ignore[arg-type]

        passthrough = validate_provider_profile("passthrough.responses", client_protocol="responses")
        with self.assertRaises(TypeError):
            passthrough.kwargs["protocol"] = "messages"  # type: ignore[index]

        name = "custom_string.responses"
        try:
            register_provider_profile(
                ProviderProfile(
                    name,
                    "responses",
                    "responses",
                    "pi_rua.runtime.provider.backends.passthrough:PassthroughAdapter",
                    {"protocol": "responses"},
                )
            )
            adapter = build_provider_adapter(name, client_protocol="responses")
            self.assertEqual(adapter.profile_name, "passthrough.responses")
        finally:
            _PROFILES.pop(name, None)

    def test_flat_responses_adapter_web_search_lossless_and_sse_roundtrip(self) -> None:
        import copy
        from unittest.mock import patch

        from pi_rua.runtime.provider.protocols.sse import decode_events, encode_events

        request = {
            "model": "test-model",
            "tools": [
                {
                    "type": "namespace",
                    "name": "arm",
                    "tools": [{"type": "function", "name": "move", "parameters": {"type": "object"}}],
                },
                {"type": "web_search"},
            ],
            "tool_choice": {"type": "web_search"},
            "input": [
                {
                    "role": "user",
                    "content": [{"type": "input_image", "image_url": "data:image/jpeg;base64,AAAA"}],
                },
                {"type": "additional_tools", "tools": [{"type": "web_search"}]},
            ],
        }
        original = copy.deepcopy(request)

        # convert_web_search=False preserves native web_search declaration and choice
        plain = FlatResponsesAdapter(lossless_images=False, convert_web_search=False)
        enc_plain = plain.encode_request(request)
        self.assertEqual(request, original)
        self.assertEqual(enc_plain.body["tools"][0]["name"], "arm__move")
        self.assertEqual(enc_plain.body["tools"][1]["type"], "web_search")
        self.assertEqual(enc_plain.body["tool_choice"], {"type": "web_search"})

        # convert_web_search=True + lossless_images=True converts both web_search and images
        ark_style = FlatResponsesAdapter(lossless_images=True, convert_web_search=True)
        with patch(
            "pi_rua.runtime.provider.backends._responses_common.lossless_image_url",
            return_value="data:image/png;base64,LOSSLESS",
        ) as mock_lossless:
            enc_ark = ark_style.encode_request(request)
        self.assertEqual(request, original)
        mock_lossless.assert_called_once_with("data:image/jpeg;base64,AAAA")
        self.assertEqual(enc_ark.body["input"][0]["content"][0]["image_url"], "data:image/png;base64,LOSSLESS")
        self.assertEqual(enc_ark.body["tools"][1]["type"], "function")
        self.assertEqual(enc_ark.body["tools"][1]["name"], "web_search")
        self.assertEqual(enc_ark.body["input"][1]["tools"][0]["type"], "function")
        self.assertEqual(enc_ark.body["tool_choice"], {"type": "function", "name": "web_search"})

        # JSON decode restores namespaced tool calls
        json_reply = json.dumps(
            {
                "id": "r1",
                "output": [{"type": "function_call", "call_id": "c1", "name": "arm__move", "arguments": "{}"}],
            }
        ).encode()
        decoded_json = json.loads(plain.decode_response(json_reply, enc_plain.decode_state).body)
        self.assertEqual(
            (decoded_json["output"][0]["namespace"], decoded_json["output"][0]["name"]),
            ("arm", "move"),
        )

        # SSE decode restores namespaced tool calls and preserves [DONE]
        sse_reply = encode_events(
            [
                {
                    "type": "response.completed",
                    "response": {
                        "id": "r2",
                        "output": [{"type": "function_call", "call_id": "c2", "name": "arm__move", "arguments": "{}"}],
                    },
                }
            ],
            has_done=True,
        )
        decoded_sse = plain.decode_response(sse_reply, enc_plain.decode_state)
        events, has_done = decode_events(decoded_sse.body)
        self.assertTrue(has_done)
        call = events[0]["response"]["output"][0]
        self.assertEqual((call["namespace"], call["name"]), ("arm", "move"))

    def test_backends_package_lazy_getattr_and_unknown_attr(self) -> None:
        self.assertEqual(backends_pkg.QwenResponsesAdapter.profile_name, "qwen.responses")
        missing_attr = "NoSuchBackendAdapter"
        with self.assertRaises(AttributeError):
            _ = getattr(backends_pkg, missing_attr)


if __name__ == "__main__":
    unittest.main()
