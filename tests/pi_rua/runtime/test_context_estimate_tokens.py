"""Regression tests for multimodal token estimation in context policies."""

from __future__ import annotations

import copy
import json
import unittest

from pi_rua.runtime.context.history import (
    DEFAULT_IMAGE_TOKENS,
    ContextRequest,
    estimate_tokens,
)
from pi_rua.runtime.context.policies.sliding_window import SlidingWindowPolicy


def _fake_b64(length: int = 130_000) -> str:
    return "A" * length


class TestEstimateTokens(unittest.TestCase):
    def test_text_only_matches_byte_quarter_formula(self) -> None:
        payload = {
            "instructions": "You are a robot controller.",
            "input": [{"type": "message", "role": "user", "content": "Pick up the bowl."}],
        }
        expected = (
            len(json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str).encode())
            + 3
        ) // 4
        self.assertEqual(estimate_tokens(payload), expected)

    def test_base64_image_not_charged_as_text_across_protocols(self) -> None:
        b64 = _fake_b64(130_000)  # ~97 KB PNG (~32.5k bogus tokens under naive len//4)
        variants = [
            # OpenAI Responses string data URL
            {"type": "input_image", "image_url": f"data:image/png;base64,{b64}", "detail": "high"},
            # OpenAI Responses nested url dict
            {"type": "input_image", "image_url": {"url": f"data:image/webp;base64,{b64}"}},
            # OpenAI Responses externalized artifact ref
            {
                "type": "input_image",
                "image_url": {
                    "$pi_rua_image": "images/abc.png",
                    "media_type": "image/png",
                    "size": 97226,
                },
                "detail": "high",
            },
            # OpenAI Chat Completions
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"}},
            # Anthropic Messages base64
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
            # Anthropic Messages URL
            {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}},
            # Raw base64 data URL string
            f"data:image/png;base64,{b64}",
        ]
        for variant in variants:
            before = copy.deepcopy(variant)
            tokens = estimate_tokens(variant)
            self.assertEqual(tokens, DEFAULT_IMAGE_TOKENS, msg=f"Failed for variant: {type(variant)}")
            self.assertEqual(variant, before)

    def test_gemini_inline_and_externalized_images_match(self) -> None:
        b64 = _fake_b64(130_000)
        inline_part = {"role": "user", "parts": [{"inlineData": {"mimeType": "image/png", "data": b64}}]}
        ext_part = {
            "role": "user",
            "parts": [
                {
                    "inlineData": {
                        "mimeType": "image/png",
                        "image_url": {
                            "$pi_rua_image": "images/abc.png",
                            "media_type": "image/png",
                            "size": 97226,
                        },
                    }
                }
            ],
        }
        before = copy.deepcopy(inline_part)
        self.assertEqual(estimate_tokens(inline_part), estimate_tokens(ext_part))
        self.assertLess(estimate_tokens(inline_part), DEFAULT_IMAGE_TOKENS + 50)
        self.assertEqual(inline_part, before)

    def test_non_image_dicts_and_strings_not_misclassified(self) -> None:
        non_image = {
            "schema": {"type": "image", "description": "not an image payload"},
            "note": "prefix data:image/png without base64 payload",
        }
        expected = (
            len(json.dumps(non_image, ensure_ascii=False, separators=(",", ":")).encode()) + 3
        ) // 4
        self.assertEqual(estimate_tokens(non_image), expected)

    def test_negative_image_tokens_rejected(self) -> None:
        with self.assertRaises(ValueError):
            estimate_tokens({"text": "hi"}, image_tokens=-1)

    def test_sliding_window_does_not_false_trigger_on_base64_pngs(self) -> None:
        b64 = _fake_b64(130_000)
        items = [
            {"type": "message", "role": "user", "content": "Open the drawer."},
        ]
        # 5 tool turns × 2 PNG images = 10 images (under batch_size=20 so stage 1 evicts 0 images)
        for i in range(5):
            call_id = f"call_{i}"
            items.append(
                {
                    "type": "function_call",
                    "call_id": call_id,
                    "name": "mcp__pi_rua__capture_scene",
                    "arguments": "{}",
                }
            )
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": [
                        {"type": "input_text", "text": json.dumps({"snapshot_id": f"s{i + 1}"})},
                        {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"},
                        {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"},
                    ],
                }
            )

        policy = SlidingWindowPolicy(
            max_estimated_input_tokens=64_000,
            target_estimated_input_tokens=48_000,
            keep_recent_blocks=2,
            min_recent_tool_images=3,
            image_eviction_batch_size=20,
        )
        decision = policy.select(ContextRequest(body={"input": items}, wire_format="responses"))

        # Previously 10 × 130KB base64 PNGs estimated ~325k tokens and crashed/truncated text blocks.
        self.assertFalse(decision.truncated)
        self.assertEqual(decision.reason, "under_budget")
        self.assertEqual(decision.dropped_item_ids, ())
        self.assertLess(decision.estimated_tokens_before, 10_000)

    def test_sliding_window_image_eviction_reduces_estimated_tokens(self) -> None:
        b64 = _fake_b64(130_000)
        items = [{"type": "message", "role": "user", "content": "Grasp the mug."}]
        # 12 turns × 2 images = 24 images -> with keep_n=3, batch_size=20, evicts 20 images
        for i in range(12):
            call_id = f"call_{i}"
            items.append(
                {
                    "type": "function_call",
                    "call_id": call_id,
                    "name": "mcp__pi_rua__capture_scene",
                    "arguments": "{}",
                }
            )
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": [
                        {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"},
                        {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"},
                    ],
                }
            )

        policy = SlidingWindowPolicy(
            max_estimated_input_tokens=64_000,
            target_estimated_input_tokens=48_000,
            min_recent_tool_images=3,
            image_eviction_batch_size=20,
        )
        decision = policy.select(ContextRequest(body={"input": items}, wire_format="responses"))

        self.assertTrue(decision.truncated)
        self.assertEqual(decision.reason, "image_window")
        self.assertEqual(decision.dropped_item_ids, ())
        # 24 images (24 * 320 ≈ 7.7k) -> 4 images (4 * 320 ≈ 1.3k) + 20 short placeholders
        self.assertGreater(decision.estimated_tokens_before, 24 * DEFAULT_IMAGE_TOKENS)
        self.assertLess(decision.estimated_tokens_after, 4 * DEFAULT_IMAGE_TOKENS + 1_500)
        self.assertLess(decision.estimated_tokens_after, decision.estimated_tokens_before)


if __name__ == "__main__":
    unittest.main()
