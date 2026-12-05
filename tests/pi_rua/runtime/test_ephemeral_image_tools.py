"""Tests for cache-preserving trailing-tool ephemeral probe images."""

from __future__ import annotations

import json
import unittest

from pi_rua.core.spec import ContextWindowOptions
from pi_rua.runtime.context.history import ContextRequest, create_context_policy
from pi_rua.runtime.provider.conversions import responses_chat


def _img(tag: str) -> dict:
    return {"type": "input_image", "image_url": f"data:image/png;base64,{tag}"}


def _txt(text: str) -> dict:
    return {"type": "input_text", "text": text}


class EphemeralImageToolsTests(unittest.TestCase):
    def test_trailing_tool_append_no_synthetic_user_and_prefix_invariance(self) -> None:
        policy = create_context_policy(
            "sliding_window",
            max_estimated_input_tokens=400000,
            target_estimated_input_tokens=300000,
            min_recent_tool_images=120,
            image_eviction_batch_size=60,
            min_recent_reasoning_items=None,
            ephemeral_image_tools=("crop_zoom", "locate"),
        )

        # Turn 1: parallel [crop_zoom (c1), capture_scene (c2)] -> c1 image moved to tail of c2!
        turn1_items = [
            {"type": "message", "role": "user", "content": [_txt("Stack blocks")]},
            {"id": "rs_1", "type": "reasoning", "summary": [{"type": "summary_text", "text": "Inspect scene"}]},
            {"id": "fc_1", "type": "function_call", "call_id": "c1", "name": "mcp__robot__crop_zoom", "arguments": '{"camera":"head_camera"}'},
            {"id": "fc_2", "type": "function_call", "call_id": "c2", "name": "mcp__robot__capture_scene", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": [_txt("Wall time 0.1s"), _img("CROP_1"), _txt('{"box":[0,0,100,100]}')]},
            {"type": "function_call_output", "call_id": "c2", "output": [_txt('{"snapshot":"s1"}'), _img("KEYFRAME_1")]},
        ]
        dec1 = policy.select(ContextRequest.from_dict({"model": "ds", "instructions": "SYS", "input": turn1_items, "tools": []}))
        chat1 = responses_chat.encode_request(dec1.request.body).body["messages"]

        # ZERO synthetic user messages! Only the initial user prompt exists.
        self.assertEqual(sum(1 for m in chat1 if m["role"] == "user"), 1)
        self.assertEqual(len(dec1.kept_item_ids), len(turn1_items))
        # Reasoning rs_1 is preserved (interleaved thinking intact).
        self.assertEqual(chat1[2]["reasoning_content"], "Inspect scene")
        # c1 has merged single text without CROP_1; c2 ends with [text, KEYFRAME_1, CROP_1, notice].
        self.assertEqual(chat1[3]["role"], "tool")
        self.assertIsInstance(chat1[3]["content"], str)
        self.assertNotIn("CROP_1", chat1[3]["content"])
        self.assertEqual(chat1[4]["role"], "tool")
        self.assertIn("KEYFRAME_1", json.dumps(chat1[4]["content"][1]))
        self.assertIn("CROP_1", json.dumps(chat1[4]["content"][2]))

        # Turn 2: single probe tool locate(epipolar) (c3) -> text-only base + ephemeral image at tail
        turn2_items = turn1_items + [
            {"id": "rs_2", "type": "reasoning", "summary": [{"type": "summary_text", "text": "Read [45, 120]"}]},
            {"id": "fc_3", "type": "function_call", "call_id": "c3", "name": "mcp__robot__locate", "arguments": '{"method":"epipolar"}'},
            {"type": "function_call_output", "call_id": "c3", "output": [_txt("Wall time 0.2s"), _img("EPIPOLAR_2"), _txt('{"samples":[[0.1,0.2,0.75]]}')]},
        ]
        dec2 = policy.select(ContextRequest.from_dict({"model": "ds", "instructions": "SYS", "input": turn2_items, "tools": []}))
        chat2 = responses_chat.encode_request(dec2.request.body).body["messages"]

        self.assertEqual(sum(1 for m in chat2 if m["role"] == "user"), 1)
        # Everything BEFORE c2 is byte-for-byte identical, and c2's persistent [text, KEYFRAME_1] prefix is identical!
        self.assertEqual(chat1[:4], chat2[:4])
        self.assertEqual(chat1[4]["content"][:2], chat2[4]["content"])
        # CROP_1 is gone forever; EPIPOLAR_2 sits strictly after merged single text part T in c3.
        self.assertNotIn("CROP_1", json.dumps(chat2))
        c3_msg_turn2 = chat2[-1]
        self.assertEqual(c3_msg_turn2["role"], "tool")
        self.assertEqual(c3_msg_turn2["content"][0]["type"], "text")
        c3_text_turn2 = c3_msg_turn2["content"][0]["text"]
        self.assertIn("EPIPOLAR_2", json.dumps(c3_msg_turn2["content"][1]))

        # Turn 3: move (no images) -> c3 collapses to plain str T, EXACTLY matching c3_text_turn2!
        turn3_items = turn2_items + [
            {"id": "rs_3", "type": "reasoning", "summary": [{"type": "summary_text", "text": "Move to target"}]},
            {"id": "fc_4", "type": "function_call", "call_id": "c4", "name": "mcp__robot__move", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c4", "output": [_txt('{"ok":true}')]},
        ]
        dec3 = policy.select(ContextRequest.from_dict({"model": "ds", "instructions": "SYS", "input": turn3_items, "tools": []}))
        chat3 = responses_chat.encode_request(dec3.request.body).body["messages"]

        self.assertEqual(sum(1 for m in chat3 if m["role"] == "user"), 1)
        self.assertEqual(chat2[:-1], chat3[: len(chat2) - 1])
        # Exact character-for-character equality between Turn 2's leading text part and Turn 3's committed str!
        self.assertEqual(chat3[len(chat2) - 1]["content"], c3_text_turn2)
        self.assertNotIn("EPIPOLAR_2", json.dumps(chat3))

    def test_preserve_history_skips_ephemeral_mutation(self) -> None:
        policy = create_context_policy(
            "sliding_window",
            max_estimated_input_tokens=400000,
            target_estimated_input_tokens=300000,
            min_recent_tool_images=120,
            image_eviction_batch_size=60,
            ephemeral_image_tools=("crop_zoom",),
        )
        items = [
            {"type": "message", "role": "user", "content": [_txt("Task")]},
            {"id": "fc_1", "type": "function_call", "call_id": "c1", "name": "crop_zoom", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": [_txt("meta"), _img("CROP_1")]},
            {"type": "message", "role": "user", "content": [_txt("CONTEXT CHECKPOINT COMPACTION")]},
        ]
        req = ContextRequest(body={"model": "ds", "input": items, "tools": []}, preserve_history=True)
        dec = policy.select(req)
        self.assertFalse(dec.truncated)
        self.assertEqual(dec.reason, "preserve_history")
        self.assertIn("CROP_1", json.dumps(dec.request.body["input"][2]))

    def test_empty_ephemeral_tools_preserves_fingerprint(self) -> None:
        opts = ContextWindowOptions(max_input_tokens=400000, target_input_tokens=300000)
        dumped = opts.model_dump()
        self.assertNotIn("ephemeral_image_tools", dumped)

        opts_set = ContextWindowOptions(
            max_input_tokens=400000,
            target_input_tokens=300000,
            ephemeral_image_tools=("crop_zoom", "locate"),
        )
        dumped_set = opts_set.model_dump()
        self.assertEqual(dumped_set["ephemeral_image_tools"], ("crop_zoom", "locate"))
        self.assertNotIn("ephemeral_image_scope", dumped_set)

        opts_sv = ContextWindowOptions(
            max_input_tokens=400000,
            target_input_tokens=300000,
            ephemeral_image_tools=("crop_zoom", "locate"),
            ephemeral_image_scope="state_version",
        )
        self.assertEqual(opts_sv.model_dump()["ephemeral_image_scope"], "state_version")

        with self.assertRaises(ValueError):
            ContextWindowOptions(
                max_input_tokens=400000,
                target_input_tokens=300000,
                ephemeral_image_scope="state_version",
            )

    def test_state_version_scope_retains_same_state_and_evicts_on_advance(self) -> None:
        policy = create_context_policy(
            "sliding_window",
            max_estimated_input_tokens=900000,
            target_estimated_input_tokens=800000,
            min_recent_tool_images=1000,
            image_eviction_batch_size=200,
            min_recent_reasoning_items=None,
            ephemeral_image_tools=("crop_zoom", "locate"),
            ephemeral_image_scope="state_version",
        )
        self.assertEqual(policy.options.get("ephemeral_image_scope"), "state_version")

        # Turn 1: capture_scene(sv=0) + crop_zoom(sv=0)
        t1_items = [
            {"type": "message", "role": "user", "content": [_txt("Place mug")]},
            {"id": "rs_1", "type": "reasoning", "summary": [{"type": "summary_text", "text": "Capture scene"}]},
            {"id": "fc_1", "type": "function_call", "call_id": "c1", "name": "mcp__robot__capture_scene", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": [_txt('{"call_ok":true,"snapshot_id":"s1","state_version":0}'), _img("KEYFRAME_S1")]},
            {"id": "rs_2", "type": "reasoning", "summary": [{"type": "summary_text", "text": "Zoom target"}]},
            {"id": "fc_2", "type": "function_call", "call_id": "c2", "name": "mcp__robot__crop_zoom", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c2", "output": [_txt("Wall time: 0.1s\nOutput:"), _txt('{"call_ok":true,"snapshot_id":"s1","state_version":0}'), _img("CROP_SV0_A")]},
        ]
        dec1 = policy.select(ContextRequest.from_dict({"model": "ds", "instructions": "SYS", "input": t1_items, "tools": []}))
        chat1 = responses_chat.encode_request(dec1.request.body).body["messages"]
        self.assertFalse(dec1.truncated)
        self.assertIn("KEYFRAME_S1", json.dumps(chat1))
        self.assertIn("CROP_SV0_A", json.dumps(chat1))
        self.assertEqual(sum(1 for m in chat1 if m["role"] == "user"), 1)

        # Turn 2: second probe locate(sv=0) + read_skill containing "state_version": 999 in text
        t2_items = t1_items + [
            {"id": "rs_3", "type": "reasoning", "summary": [{"type": "summary_text", "text": "Run epipolar"}]},
            {"id": "fc_3", "type": "function_call", "call_id": "c3", "name": "mcp__robot__locate", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c3", "output": [_txt('{"call_ok":true,"snapshot_id":"s1","state_version":0}'), _img("LOCATE_SV0_B")]},
            {"id": "rs_4", "type": "reasoning", "summary": [{"type": "summary_text", "text": "Read skill"}]},
            {"id": "fc_4", "type": "function_call", "call_id": "c4", "name": "mcp__robot__read_skill", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c4", "output": 'Wall time: 0.01s\nOutput:\n[{"type":"text","text":"{\\"call_ok\\": true, \\"content\\": \\"example {\\\\\\"state_version\\\\\\": 999}\\"}"}]'},
        ]
        dec2 = policy.select(ContextRequest.from_dict({"model": "ds", "instructions": "SYS", "input": t2_items, "tools": []}))
        chat2 = responses_chat.encode_request(dec2.request.body).body["messages"]
        # Pure append-only KV cache invariance within sv=0!
        self.assertFalse(dec2.truncated)
        self.assertEqual(chat1, chat2[: len(chat1)])
        self.assertIn("CROP_SV0_A", json.dumps(chat2))
        self.assertIn("LOCATE_SV0_B", json.dumps(chat2))

        # Turn 3: move advances state_version 0 -> 21 -> both sv=0 probes stripped in-place, KEYFRAME_S1 & MOVE_SV21 preserved!
        t3_items = t2_items + [
            {"id": "rs_5", "type": "reasoning", "summary": [{"type": "summary_text", "text": "Move arm"}]},
            {"id": "fc_5", "type": "function_call", "call_id": "c5", "name": "mcp__robot__move", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c5", "output": [_txt('{"call_ok":true,"state":{"state_version":21}}'), _img("MOVE_SV21")]},
        ]
        dec3 = policy.select(ContextRequest.from_dict({"model": "ds", "instructions": "SYS", "input": t3_items, "tools": []}))
        chat3 = responses_chat.encode_request(dec3.request.body).body["messages"]
        self.assertTrue(dec3.truncated)
        self.assertEqual(dec3.reason, "ephemeral_image_tools")
        self.assertEqual(len(dec3.dropped_item_ids), 0)
        self.assertEqual(sum(1 for m in chat3 if m["role"] == "user"), 1)
        self.assertIn("KEYFRAME_S1", json.dumps(chat3))
        self.assertIn("MOVE_SV21", json.dumps(chat3))
        self.assertNotIn("CROP_SV0_A", json.dumps(chat3))
        self.assertNotIn("LOCATE_SV0_B", json.dumps(chat3))
        self.assertIn("[ephemeral probe image omitted: tool=crop_zoom, call_id=c2, image=1]", json.dumps(chat3))
        self.assertIn("[ephemeral probe image omitted: tool=locate, call_id=c3, image=1]", json.dumps(chat3))

        # Turn 4: historical crop_zoom on s1 (payload state_version=0) while running_sv=21 -> MUST STAY VISIBLE!
        t4_items = t3_items + [
            {"id": "rs_6", "type": "reasoning", "summary": [{"type": "summary_text", "text": "Re-check s1"}]},
            {"id": "fc_6", "type": "function_call", "call_id": "c6", "name": "mcp__robot__crop_zoom", "arguments": '{"snapshot_id":"s1"}'},
            {"type": "function_call_output", "call_id": "c6", "output": [_txt('{"call_ok":true,"snapshot_id":"s1","state_version":0}'), _img("CROP_HIST_S1_AT_SV21")]},
        ]
        dec4 = policy.select(ContextRequest.from_dict({"model": "ds", "instructions": "SYS", "input": t4_items, "tools": []}))
        chat4 = responses_chat.encode_request(dec4.request.body).body["messages"]
        # Prefix through Turn 3 is 100% byte-for-byte cache-invariant!
        self.assertEqual(chat3, chat4[: len(chat3)])
        self.assertIn("CROP_HIST_S1_AT_SV21", json.dumps(chat4))

        # Turn 5: failed move (no_execution, no state_version) -> CROP_HIST_S1_AT_SV21 still kept!
        t5_items = t4_items + [
            {"id": "rs_7", "type": "reasoning", "summary": [{"type": "summary_text", "text": "Retry move"}]},
            {"id": "fc_7", "type": "function_call", "call_id": "c7", "name": "mcp__robot__move", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c7", "output": [_txt('{"call_ok":false,"no_execution":true}')]},
        ]
        dec5 = policy.select(ContextRequest.from_dict({"model": "ds", "instructions": "SYS", "input": t5_items, "tools": []}))
        chat5 = responses_chat.encode_request(dec5.request.body).body["messages"]
        self.assertEqual(chat4, chat5[: len(chat4)])
        self.assertIn("CROP_HIST_S1_AT_SV21", json.dumps(chat5))

        # Turn 6: next move advances 21 -> 43 -> CROP_HIST_S1_AT_SV21 stripped, prefix through Turn 3 STILL invariant!
        t6_items = t5_items + [
            {"id": "rs_8", "type": "reasoning", "summary": [{"type": "summary_text", "text": "Advance move"}]},
            {"id": "fc_8", "type": "function_call", "call_id": "c8", "name": "mcp__robot__move", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c8", "output": [_txt('{"call_ok":true,"state":{"state_version":43}}'), _img("MOVE_SV43")]},
        ]
        dec6 = policy.select(ContextRequest.from_dict({"model": "ds", "instructions": "SYS", "input": t6_items, "tools": []}))
        chat6 = responses_chat.encode_request(dec6.request.body).body["messages"]
        self.assertEqual(chat3, chat6[: len(chat3)])
        self.assertNotIn("CROP_HIST_S1_AT_SV21", json.dumps(chat6))
        self.assertIn("MOVE_SV43", json.dumps(chat6))
        self.assertIn("KEYFRAME_S1", json.dumps(chat6))

    def test_state_version_scope_preserve_history_and_no_state_version(self) -> None:
        policy = create_context_policy(
            "sliding_window",
            max_estimated_input_tokens=900000,
            target_estimated_input_tokens=800000,
            min_recent_tool_images=1000,
            image_eviction_batch_size=200,
            ephemeral_image_tools=("crop_zoom",),
            ephemeral_image_scope="state_version",
        )
        # No state_version anywhere -> kept untouched
        no_sv_items = [
            {"type": "message", "role": "user", "content": [_txt("Task")]},
            {"id": "fc_1", "type": "function_call", "call_id": "c1", "name": "crop_zoom", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": [_txt('{"call_ok":true}'), _img("CROP_1")]},
        ]
        dec_nosv = policy.select(ContextRequest.from_dict({"model": "ds", "input": no_sv_items, "tools": []}))
        self.assertFalse(dec_nosv.truncated)
        self.assertIn("CROP_1", json.dumps(dec_nosv.request.body))

        # preserve_history=True skips stripping even when state_version advanced
        adv_items = [
            {"type": "message", "role": "user", "content": [_txt("Task")]},
            {"id": "fc_1", "type": "function_call", "call_id": "c1", "name": "crop_zoom", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": [_txt('{"state_version":0}'), _img("CROP_1")]},
            {"id": "fc_2", "type": "function_call", "call_id": "c2", "name": "move", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c2", "output": [_txt('{"state":{"state_version":10}}')]},
        ]
        dec_pres = policy.select(ContextRequest(body={"model": "ds", "input": adv_items, "tools": []}, preserve_history=True))
        self.assertFalse(dec_pres.truncated)
        self.assertEqual(dec_pres.reason, "preserve_history")
        self.assertIn("CROP_1", json.dumps(dec_pres.request.body))

    def test_config_and_harness_wiring_for_state_version_scope(self) -> None:
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace

        from pi_rua.core.resolver import resolve_harness
        from pi_rua.interfaces.config import apply_frozen_bundle_to_args, resolve_context_config
        from pi_rua.runtime.artifacts.assets import freeze_assets, load_and_verify_bundle

        bench = {"cameras": ["agentview", "robot0_eye_in_hand"], "image_size": 320}
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1. Verify frozen bundle round-trip + CLI config wiring for state_version scope
            resolved_sv = resolve_harness(
                {
                    "name": "c2_sv_test",
                    "execution": {
                        "context_policy": "sliding_window",
                        "context_options": {
                            "max_input_tokens": 900000,
                            "target_input_tokens": 800000,
                            "min_recent_tool_images": 1000,
                            "image_eviction_batch_size": 200,
                            "ephemeral_image_tools": ["crop_zoom", "locate"],
                            "ephemeral_image_scope": "state_version",
                        },
                    },
                },
                benchmark=bench,
            )
            run_sv = tmp_path / "sv_run"
            freeze_assets(resolved_sv, workspace_root=Path.cwd(), run_dir=run_sv)
            bpath_sv = run_sv / "resolved_harness.json"
            verified_sv = load_and_verify_bundle(bpath_sv)
            args = SimpleNamespace(deploy="local", sam3_url=None)
            apply_frozen_bundle_to_args(verified_sv, bpath_sv, args)
            self.assertEqual(args.context_ephemeral_image_scope, "state_version")
            cfg = resolve_context_config(args)
            self.assertEqual(cfg["context_options"]["ephemeral_image_scope"], "state_version")
            policy = create_context_policy(cfg["context_policy"], **cfg["context_options"])
            self.assertEqual(policy.options["ephemeral_image_scope"], "state_version")

            # 2. Verify identical frozen harness_sha256 when ephemeral_image_scope="turn" is omitted vs defaulted
            r_omitted = resolve_harness(
                {
                    "name": "c2_turn_fp",
                    "execution": {
                        "context_policy": "sliding_window",
                        "context_options": {
                            "max_input_tokens": 400000,
                            "target_input_tokens": 300000,
                            "ephemeral_image_tools": ["crop_zoom"],
                        },
                    },
                },
                benchmark=bench,
            )
            r_explicit = resolve_harness(
                {
                    "name": "c2_turn_fp",
                    "execution": {
                        "context_policy": "sliding_window",
                        "context_options": {
                            "max_input_tokens": 400000,
                            "target_input_tokens": 300000,
                            "ephemeral_image_tools": ["crop_zoom"],
                            "ephemeral_image_scope": "turn",
                        },
                    },
                },
                benchmark=bench,
            )
            b1 = freeze_assets(r_omitted, workspace_root=Path.cwd(), run_dir=tmp_path / "omitted")
            b2 = freeze_assets(r_explicit, workspace_root=Path.cwd(), run_dir=tmp_path / "explicit")
            self.assertEqual(b1.harness_sha256, b2.harness_sha256)

        # 3. Resolver rejects state_version scope when context_policy != sliding_window
        with self.assertRaises(ValueError):
            resolve_harness(
                {
                    "name": "bad_identity_sv",
                    "execution": {
                        "context_policy": "identity",
                        "context_options": {
                            "ephemeral_image_tools": ["crop_zoom"],
                            "ephemeral_image_scope": "state_version",
                        },
                    },
                },
                benchmark=bench,
            )

    def test_state_version_parallel_batch_order_independence(self) -> None:
        policy = create_context_policy(
            "sliding_window",
            max_estimated_input_tokens=900000,
            target_estimated_input_tokens=800000,
            min_recent_tool_images=1000,
            image_eviction_batch_size=200,
            ephemeral_image_tools=("crop_zoom",),
            ephemeral_image_scope="state_version",
        )
        base = [
            {"type": "message", "role": "user", "content": [_txt("Task")]},
            {"id": "fc_0", "type": "function_call", "call_id": "c0", "name": "capture_scene", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c0", "output": [_txt('{"state_version":0}'), _img("S1")]},
        ]
        # Order A: [crop_zoom(sv=0), move(sv=21)] in same parallel batch -> crop_zoom MUST remain visible this turn
        items_a = base + [
            {"id": "fc_1", "type": "function_call", "call_id": "c1", "name": "crop_zoom", "arguments": "{}"},
            {"id": "fc_2", "type": "function_call", "call_id": "c2", "name": "move", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": [_txt('{"state_version":0}'), _img("CROP_BATCH")]},
            {"type": "function_call_output", "call_id": "c2", "output": [_txt('{"state":{"state_version":21}}'), _img("MOVE_21")]},
        ]
        dec_a = policy.select(ContextRequest.from_dict({"model": "ds", "input": items_a, "tools": []}))
        self.assertFalse(dec_a.truncated)
        self.assertIn("CROP_BATCH", json.dumps(dec_a.request.body))

        # Order B: [move(sv=21), crop_zoom(sv=0)] in same parallel batch -> identical retention
        items_b = base + [
            {"id": "fc_2", "type": "function_call", "call_id": "c2", "name": "move", "arguments": "{}"},
            {"id": "fc_1", "type": "function_call", "call_id": "c1", "name": "crop_zoom", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c2", "output": [_txt('{"state":{"state_version":21}}'), _img("MOVE_21")]},
            {"type": "function_call_output", "call_id": "c1", "output": [_txt('{"state_version":0}'), _img("CROP_BATCH")]},
        ]
        dec_b = policy.select(ContextRequest.from_dict({"model": "ds", "input": items_b, "tools": []}))
        self.assertFalse(dec_b.truncated)
        self.assertIn("CROP_BATCH", json.dumps(dec_b.request.body))

        # Next turn advances to sv=43 -> CROP_BATCH is evicted in BOTH orders
        next_move = [
            {"id": "fc_3", "type": "function_call", "call_id": "c3", "name": "move", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c3", "output": [_txt('{"state":{"state_version":43}}'), _img("MOVE_43")]},
        ]
        dec_a2 = policy.select(ContextRequest.from_dict({"model": "ds", "input": items_a + next_move, "tools": []}))
        dec_b2 = policy.select(ContextRequest.from_dict({"model": "ds", "input": items_b + next_move, "tools": []}))
        self.assertTrue(dec_a2.truncated)
        self.assertTrue(dec_b2.truncated)
        self.assertNotIn("CROP_BATCH", json.dumps(dec_a2.request.body))
        self.assertNotIn("CROP_BATCH", json.dumps(dec_b2.request.body))

    def test_state_version_malformed_values_gemini_noop_and_window_interactions(self) -> None:
        # Unhashable scope raises ValueError (not TypeError)
        with self.assertRaises(ValueError):
            create_context_policy(
                "sliding_window",
                max_estimated_input_tokens=400000,
                target_estimated_input_tokens=300000,
                ephemeral_image_tools=("crop_zoom",),
                ephemeral_image_scope=["state_version"],  # type: ignore[arg-type]
            )

        policy = create_context_policy(
            "sliding_window",
            max_estimated_input_tokens=900000,
            target_estimated_input_tokens=800000,
            min_recent_tool_images=2,
            image_eviction_batch_size=1,
            min_recent_reasoning_items=1,
            reasoning_eviction_batch_size=1,
            ephemeral_image_tools=("crop_zoom",),
            ephemeral_image_scope="state_version",
        )

        # Malformed state_version values (bool, negative, string) + unanchored "Example Output:" must NOT trigger eviction
        malformed_items = [
            {"type": "message", "role": "user", "content": [_txt("Task")]},
            {"id": "fc_1", "type": "function_call", "call_id": "c1", "name": "crop_zoom", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": [_txt('{"state_version":0}'), _img("CROP_KEEP")]},
            {"id": "fc_2", "type": "function_call", "call_id": "c2", "name": "move", "arguments": "{}"},
            {
                "type": "function_call_output",
                "call_id": "c2",
                "output": [
                    _txt('{"state_version":true,"state":{"state_version":-5}}'),
                    _txt('{"state_version":"99"}'),
                    _txt('Note Example Output:\n{"state_version": 999}'),
                ],
            },
        ]
        dec_mal = policy.select(ContextRequest.from_dict({"model": "ds", "input": malformed_items, "tools": []}))
        self.assertIn("CROP_KEEP", json.dumps(dec_mal.request.body))

        # Bare JSON-array MCP envelope advances state_version properly AND composes cleanly with image+reasoning eviction
        comp_items = [
            {"type": "message", "role": "user", "content": [_txt("Task")]},
            {"id": "rs_1", "type": "reasoning", "summary": [{"type": "summary_text", "text": "r1"}]},
            {"id": "fc_1", "type": "function_call", "call_id": "c1", "name": "capture_scene", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": [_txt('{"state_version":0}'), _img("KF1")]},
            {"id": "fc_2", "type": "function_call", "call_id": "c2", "name": "crop_zoom", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c2", "output": [_txt('{"state_version":0}'), _img("CROP_OLD")]},
            {"id": "rs_2", "type": "reasoning", "summary": [{"type": "summary_text", "text": "r2"}]},
            {"id": "fc_3", "type": "function_call", "call_id": "c3", "name": "move", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c3", "output": [_txt('[{"type":"text","text":"{\\"state\\":{\\"state_version\\":15}}"}]'), _img("KF2"), _img("KF3")]},
        ]
        dec_comp = policy.select(ContextRequest.from_dict({"model": "ds", "input": comp_items, "tools": []}))
        self.assertTrue(dec_comp.truncated)
        self.assertIn("ephemeral_image_tools", dec_comp.reason)
        self.assertIn("image_window", dec_comp.reason)
        self.assertIn("reasoning_window", dec_comp.reason)
        self.assertNotIn("CROP_OLD", json.dumps(dec_comp.request.body))
        self.assertNotIn("KF1", json.dumps(dec_comp.request.body))
        self.assertIn("KF2", json.dumps(dec_comp.request.body))
        self.assertIn("KF3", json.dumps(dec_comp.request.body))
        self.assertEqual(len(dec_comp.kept_item_ids), len(dec_comp.request.items))

        # Gemini wire format no-op (ephemeral stripping is Responses-only)
        gemini_req = ContextRequest(
            body={
                "contents": [
                    {"role": "user", "parts": [{"text": "Task"}]},
                    {"role": "model", "parts": [{"functionCall": {"id": "g1", "name": "crop_zoom", "args": {}}}]},
                    {"role": "user", "parts": [{"functionResponse": {"id": "g1", "name": "crop_zoom", "response": {"state_version": 0}}}]},
                ]
            },
            wire_format="gemini",
        )
        dec_gem = policy.select(gemini_req)
        self.assertFalse(dec_gem.truncated)


if __name__ == "__main__":
    unittest.main()
