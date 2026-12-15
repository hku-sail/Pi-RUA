"""Unit tests for Track 3: M2 v2 schema, usage feedback, endgame guard, and dev-30 configs."""
from __future__ import annotations

import base64
import json
import math
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Thread
from unittest.mock import patch

import httpx
import yaml

from pi_rua.core.resolver import merge_harness_dicts, resolve_harness
from pi_rua.core.spec import ExecutionPolicy, HarnessSpec, MemoryOptions
from pi_rua.embodied.manipulation.memory import (
    ManipulationMemoryAdapter,
    inspect_manipulation_liveness,
)
from pi_rua.runtime.artifacts.assets import (
    RESOLVED_HARNESS_FILENAME,
    freeze_assets,
    load_and_verify_bundle,
)
from pi_rua.runtime.artifacts.store import ArtifactStore
from pi_rua.runtime.context.history import (
    ContextManager,
    ContextRequest,
    create_context_policy,
    estimate_tokens,
)
from pi_rua.runtime.context.policies.memory import MemoryPolicy
from pi_rua.runtime.provider.gateway import ProviderGateway


def _latest_step_budget(items, start):
    lv = inspect_manipulation_liveness(items, start)
    return (lv.remaining_steps, lv.total_steps)


REPO_ROOT = Path(__file__).resolve().parents[3]


def _img_part(tag: str) -> dict:
    b64 = base64.b64encode(tag.encode("utf-8")).decode("ascii")
    return {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"}


def _make_round(
    round_idx: int,
    tool: str,
    args: dict,
    payload: dict,
    *,
    images: list[dict] | None = None,
) -> list[dict]:
    cid = f"call_{round_idx}_1"
    out_parts: list[dict] = list(images or [])
    out_parts.append({"type": "input_text", "text": json.dumps(payload)})
    return [
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": f"r{round_idx}"}]},
        {"type": "function_call", "name": f"mcp__pi_rua__{tool}", "arguments": json.dumps(args), "call_id": cid},
        {"type": "function_call_output", "call_id": cid, "output": out_parts},
    ]


def _build_rounds_with_budget(
    n_rounds: int,
    *,
    remaining_steps: int | None,
    native_steps: int | None = 200,
    boundary_round: int = 8,
    filler_chars: int = 8_000,
    trailing_exploratory: int = 0,
) -> list[dict]:
    items: list[dict] = [{"role": "user", "content": "Complete manipulation task."}]
    filler = "x" * filler_chars
    for r in range(1, n_rounds + 1):
        if r > n_rounds - trailing_exploratory:
            # Exploratory tool call without remaining_steps
            tool = "crop_zoom" if r % 2 == 0 else "locate"
            payload = {
                "call_ok": True,
                "snapshot_id": f"s{r}",
                "note": filler,
                "image_cameras": ["agentview"],
            }
        elif r == boundary_round:
            payload = {
                "call_ok": True,
                "snapshot_id": f"s{r}",
                "note": filler,
                "state": {
                    "state_version": 1,
                    "arms": {"arm": {"control_pose": {"position": [0.1, 0.2, 0.7]}, "gripper": 0.99}},
                },
                "feedback": {
                    "action": "release",
                    "stop_reason": "gripper_settled",
                    "arms": {"arm": {"opening_status": "reached"}},
                },
                "image_cameras": ["agentview"],
            }
            if remaining_steps is not None:
                payload["remaining_steps"] = remaining_steps + (n_rounds - r) * 2
            if native_steps is not None:
                payload["state"]["native_steps"] = max(0, native_steps - (n_rounds - r) * 2)
            tool = "release"
        else:
            payload = {
                "call_ok": True,
                "snapshot_id": f"s{r}",
                "note": filler,
                "state": {
                    "state_version": 0,
                    "arms": {"arm": {"control_pose": {"position": [0.0, 0.0, 0.8]}, "gripper": 0.1, "gripper_command": 0.0}},
                },
                "feedback": {"stop_reason": "stalled", "pose_reached": False},
                "image_cameras": ["agentview"],
            }
            if remaining_steps is not None:
                # Latest physical round gets exact remaining_steps / native_steps
                physical_last = n_rounds - trailing_exploratory
                delta_r = max(0, physical_last - r)
                payload["remaining_steps"] = remaining_steps + delta_r * 2
                if native_steps is not None:
                    payload["state"]["native_steps"] = max(0, native_steps - delta_r * 2)
            tool = "move"
        items.extend(_make_round(r, tool, {"r": r}, payload, images=[_img_part(f"img_{r}")]))
    return items


class TestMemoryV2SchemaAndHashInvariance(unittest.TestCase):
    def test_new_fields_default_omitted_and_hash_invariant(self) -> None:
        legacy = MemoryOptions(mode="facts").model_dump()
        self.assertNotIn("min_remaining_steps_for_handoff", legacy)
        self.assertNotIn("min_remaining_ratio_for_handoff", legacy)
        self.assertNotIn("max_milestone_keyframes", legacy)

        explicit = MemoryOptions(
            mode="facts",
            min_remaining_steps_for_handoff=0,
            min_remaining_ratio_for_handoff=0.0,
            max_milestone_keyframes=0,
        ).model_dump()
        self.assertEqual(legacy, explicit)

        enabled = MemoryOptions(
            mode="structured_facts",
            trigger_policy="high_water_mark",
            soft_input_tokens=170_000,
            hard_input_tokens=210_000,
            soft_images=96,
            hard_images=128,
            preserve_initial_frame=True,
            max_keyframes=10,
            max_milestone_keyframes=4,
            min_remaining_steps_for_handoff=100,
            min_remaining_ratio_for_handoff=0.30,
        ).model_dump()
        self.assertEqual(enabled["max_milestone_keyframes"], 4)
        self.assertEqual(enabled["min_remaining_steps_for_handoff"], 100)
        self.assertAlmostEqual(enabled["min_remaining_ratio_for_handoff"], 0.30)

        # Freeze bundle hash invariance
        benchmark = {"name": "libero", "cameras": ["agentview"], "default_image_size": 320}
        model = {"name": "deepseek", "provider_profile": "passthrough.responses"}
        base_spec = HarnessSpec(
            name="m2_v2_hash_test",
            skills={"enabled": False},
            mcp_tools={"locate": {"enabled": False}},
            execution=ExecutionPolicy(context_policy="memory", memory=MemoryOptions(mode="facts")),
        )
        explicit_spec = HarnessSpec(
            name="m2_v2_hash_test",
            skills={"enabled": False},
            mcp_tools={"locate": {"enabled": False}},
            execution=ExecutionPolicy(
                context_policy="memory",
                memory=MemoryOptions(
                    mode="facts",
                    min_remaining_steps_for_handoff=0,
                    min_remaining_ratio_for_handoff=0.0,
                    max_milestone_keyframes=0,
                ),
            ),
        )
        enabled_spec = HarnessSpec(
            name="m2_v2_hash_test",
            skills={"enabled": False},
            mcp_tools={"locate": {"enabled": False}},
            execution=ExecutionPolicy(
                context_policy="memory",
                memory=MemoryOptions(
                    mode="structured_facts",
                    trigger_policy="high_water_mark",
                    min_remaining_steps_for_handoff=100,
                    min_remaining_ratio_for_handoff=0.30,
                    max_milestone_keyframes=4,
                ),
            ),
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            ws.mkdir()
            b_base = freeze_assets(
                resolve_harness(base_spec, benchmark=benchmark, model=model),
                workspace_root=ws,
                run_dir=root / "base",
            )
            b_exp = freeze_assets(
                resolve_harness(explicit_spec, benchmark=benchmark, model=model),
                workspace_root=ws,
                run_dir=root / "exp",
            )
            b_en = freeze_assets(
                resolve_harness(enabled_spec, benchmark=benchmark, model=model),
                workspace_root=ws,
                run_dir=root / "en",
            )
            self.assertEqual(b_base.harness_sha256, b_exp.harness_sha256)
            self.assertNotEqual(b_base.harness_sha256, b_en.harness_sha256)
            reloaded = load_and_verify_bundle(root / "en" / RESOLVED_HARNESS_FILENAME)
            self.assertEqual(reloaded.resolved.execution.memory.min_remaining_steps_for_handoff, 100)
            self.assertAlmostEqual(reloaded.resolved.execution.memory.min_remaining_ratio_for_handoff, 0.30)
            self.assertEqual(reloaded.resolved.execution.memory.max_milestone_keyframes, 4)

    def test_new_fields_validation_rejects_invalid_values(self) -> None:
        for bad in (True, False, -1):
            with self.assertRaises(ValueError):
                MemoryOptions(mode="facts", min_remaining_steps_for_handoff=bad)
            with self.assertRaises(ValueError):
                MemoryOptions(mode="facts", max_milestone_keyframes=bad)
        for bad_ratio in (True, False, -0.1, 1.0, 1.5, math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                MemoryOptions(mode="facts", min_remaining_ratio_for_handoff=bad_ratio)


class TestUsageFeedbackHookAndPrefixDigest(unittest.TestCase):
    def test_usage_delta_match_mismatch_and_identity_isolation(self) -> None:
        # 1. IdentityContextPolicy is 100% unaffected by observe_response_usage.
        id_policy = create_context_policy("identity")
        id_cm = ContextManager(id_policy)
        body_1 = {"model": "actor", "input": [{"role": "user", "content": "Hello"}]}
        prep_1 = id_cm.prepare(body_1, thread_id="t_id")
        self.assertEqual(prep_1.decision.options, {})
        self.assertEqual(prep_1.effective, body_1)
        id_cm.observe_response_usage(thread_id="t_id", prepared=prep_1, input_tokens=99_999)
        prep_2 = id_cm.prepare(body_1, thread_id="t_id")
        self.assertEqual(prep_2.decision.options, {})
        self.assertEqual(prep_2.effective, body_1)

        # 2. MemoryPolicy uses last_actual + delta on exact prefix digest match,
        #    and falls back to estimate_tokens on prefix mismatch or different thread.
        items_14 = _build_rounds_with_budget(14, remaining_steps=200, native_steps=100, filler_chars=4_000)
        items_13 = items_14[:-3]
        delta_items = items_14[-3:]
        expected_delta = estimate_tokens(delta_items)

        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=170_000,
                hard_input_tokens=210_000,
                soft_images=96,
                hard_images=128,
                keep_recent=4,
                min_rounds_between_handoffs=6,
            )
            self.assertEqual(policy.version, "2.1")
            cm = ContextManager(policy)

            # Turn 13: no usage observed yet -> estimate
            prep13 = cm.prepare({"model": "actor", "input": items_13}, thread_id="t1")
            self.assertEqual(prep13.decision.options["token_source"], "estimate")
            self.assertFalse(prep13.decision.truncated)

            # Feed back actual provider input_tokens = 169_500 (higher than heuristic estimate!)
            cm.observe_response_usage(thread_id="t1", prepared=prep13, input_tokens=169_500)

            # Exact same prefix (empty delta) must add 0, NOT 1!
            prep13_repeat = cm.prepare({"model": "actor", "input": items_13}, thread_id="t1")
            self.assertEqual(prep13_repeat.decision.options["token_source"], "usage_delta")
            self.assertEqual(prep13_repeat.decision.options["projected_tokens_before"], 169_500)

            # Different thread must not see t1's usage
            prep_other = cm.prepare({"model": "actor", "input": items_13}, thread_id="t_other")
            self.assertEqual(prep_other.decision.options["token_source"], "estimate")

            # Turn 14 on t1: 169_500 + delta crosses soft=170_000 -> triggers handoff at round 8 release!
            req14 = ContextRequest({"model": "actor", "input": items_14}, thread_id="t1")
            with ThreadPoolExecutor(2) as pool:
                d1, d2 = list(pool.map(policy.select, [req14, req14]))
            self.assertEqual(d1, d2)
            for decision in (d1, d2):
                self.assertEqual(decision.request, d1.request)
                self.assertTrue(decision.truncated)
                self.assertEqual(decision.options["token_source"], "usage_delta")
                self.assertEqual(decision.options["projected_tokens_before"], 169_500 + expected_delta)
                self.assertEqual(decision.options["projected_images_before"], 14)
                self.assertLess(decision.options["projected_images_after"], 14)
                self.assertEqual(decision.estimated_tokens_after, estimate_tokens(decision.request.body))
                self.assertEqual(decision.options["cutoff"], 8)
                self.assertEqual(decision.options["boundary_kind"], "release")

            # Now on turn 15 (still epoch 1), current_items begins with [user, handoff_msg, ...]
            # which does NOT match pre-handoff items_13 -> MUST fall back to estimate and NOT
            # reuse round 14's pre-handoff projected_tokens_before / projected_images_before!
            items_15 = [*items_14, *_make_round(15, "move", {"r": 15}, {"call_ok": True, "snapshot_id": "s15"})]
            prep15 = cm.prepare({"model": "actor", "input": items_15}, thread_id="t1")
            self.assertEqual(prep15.decision.options["token_source"], "estimate")
            self.assertEqual(prep15.decision.options["epoch"], 1)
            self.assertEqual(
                prep15.decision.options["projected_tokens_before"],
                estimate_tokens(prep15.decision.request.body),
            )
            self.assertNotEqual(
                prep15.decision.options["projected_tokens_before"],
                169_500 + expected_delta,
            )
            self.assertEqual(
                prep15.decision.options["projected_images_before"],
                prep15.decision.options["projected_images_after"],
            )

            # Feed back actual post-handoff usage for epoch 1; turn 16 should match epoch 1 prefix!
            cm.observe_response_usage(thread_id="t1", prepared=prep15, input_tokens=42_000)
            round16 = _make_round(16, "move", {"r": 16}, {"call_ok": True, "snapshot_id": "s16"})
            items_16 = [*items_15, *round16]
            prep16 = cm.prepare({"model": "actor", "input": items_16}, thread_id="t1")
            self.assertEqual(prep16.decision.options["token_source"], "usage_delta")
            self.assertEqual(
                prep16.decision.options["projected_tokens_before"],
                42_000 + estimate_tokens(round16),
            )
            self.assertEqual(prep16.decision.options["epoch"], 1)

            # Mutated prefix (developer reset or modified item) falls back cleanly to estimate
            mutated = [{"role": "user", "content": "Different prompt"}, *items_13[1:]]
            prep_mut = cm.prepare({"model": "actor", "input": mutated}, thread_id="t1")
            self.assertEqual(prep_mut.decision.options["token_source"], "estimate")

    def test_same_round_retry_and_concurrent_handoff_are_idempotent(self) -> None:
        items_14 = _build_rounds_with_budget(14, remaining_steps=200, native_steps=100, filler_chars=4_000)
        items_13 = items_14[:-3]
        items_15 = [*items_14, *_make_round(15, "move", {"r": 15}, {"call_ok": True, "snapshot_id": "s15"})]
        expected_delta = estimate_tokens(items_14[-3:])
        expected_tokens_before = 169_500 + expected_delta
        common_opts = dict(
            mode="structured_facts",
            trigger_policy="high_water_mark",
            soft_input_tokens=170_000,
            hard_input_tokens=210_000,
            soft_images=96,
            hard_images=128,
            keep_recent=4,
            min_rounds_between_handoffs=6,
        )

        # 1. Deterministic sequential retry (before and after post-handoff usage observation)
        #    and normal behavior on subsequent round count + 1.
        with TemporaryDirectory() as directory:
            policy = create_context_policy("memory", domain_adapter=ManipulationMemoryAdapter(), directory=directory, **common_opts)
            cm = ContextManager(policy)
            prep13 = cm.prepare({"model": "actor", "input": items_13}, thread_id="t1")
            cm.observe_response_usage(thread_id="t1", prepared=prep13, input_tokens=169_500)

            req14 = ContextRequest({"model": "actor", "input": items_14}, thread_id="t1")
            d_first = policy.select(req14)
            d_retry = policy.select(req14)
            self.assertEqual(d_first, d_retry)
            expected_after = estimate_tokens(d_first.request.body)
            self.assertTrue(d_retry.truncated)
            self.assertEqual(d_retry.options["token_source"], "usage_delta")
            self.assertEqual(d_retry.options["projected_tokens_before"], expected_tokens_before)
            self.assertEqual(d_retry.options["projected_images_before"], 14)
            self.assertLess(d_retry.options["projected_images_after"], 14)
            self.assertEqual(d_retry.estimated_tokens_after, expected_after)
            self.assertEqual(d_retry.options["cutoff"], 8)
            self.assertEqual(d_retry.options["boundary_kind"], "release")

            # Subsequent round (count + 1) must NOT reuse round 14's pre-handoff metrics or usage_delta.
            d_round15 = policy.select(ContextRequest({"model": "actor", "input": items_15}, thread_id="t1"))
            self.assertTrue(d_round15.truncated)
            self.assertEqual(d_round15.options["epoch"], 1)
            self.assertEqual(d_round15.options["token_source"], "estimate")
            self.assertEqual(
                d_round15.options["projected_tokens_before"],
                estimate_tokens(d_round15.request.body),
            )
            self.assertNotEqual(d_round15.options["projected_tokens_before"], expected_tokens_before)
            self.assertEqual(
                d_round15.options["projected_images_before"],
                d_round15.options["projected_images_after"],
            )

            # Even if post-handoff usage has been observed, retrying the trigger round stays idempotent.
            policy.observe_response_usage(
                thread_id="t1",
                effective_items=d_first.request.items,
                input_tokens=42_000,
            )
            d_retry_after_usage = policy.select(req14)
            self.assertEqual(d_retry_after_usage, d_first)
            self.assertEqual(d_retry_after_usage.estimated_tokens_after, expected_after)

        # 2. Endgame hard safety-valve trigger + same-round retry must not spuriously attach
        #    handoff_suppressed even when post-handoff tokens still exceed soft_input_tokens.
        items_hard_endgame = _build_rounds_with_budget(
            14, remaining_steps=50, native_steps=250, boundary_round=8, filler_chars=18_000
        )
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=20_000,
                hard_input_tokens=60_000,
                soft_images=40,
                hard_images=60,
                keep_recent=4,
                min_rounds_between_handoffs=6,
                min_remaining_steps_for_handoff=100,
                min_remaining_ratio_for_handoff=0.30,
            )
            req_eg = ContextRequest({"model": "actor", "input": items_hard_endgame}, thread_id="t_eg")
            d_eg_first = policy.select(req_eg)
            d_eg_retry = policy.select(req_eg)
            self.assertTrue(d_eg_first.truncated)
            self.assertGreaterEqual(d_eg_first.estimated_tokens_after, 20_000)
            self.assertNotIn("handoff_suppressed", d_eg_first.options)
            self.assertEqual(d_eg_first, d_eg_retry)

        # 3. Multi-iteration concurrency stress test: both threads must get identical decisions
        #    regardless of which thread wins the lock first.
        for _ in range(20):
            with TemporaryDirectory() as directory:
                policy = create_context_policy("memory", domain_adapter=ManipulationMemoryAdapter(), directory=directory, **common_opts)
                cm = ContextManager(policy)
                prep13 = cm.prepare({"model": "actor", "input": items_13}, thread_id="t1")
                cm.observe_response_usage(thread_id="t1", prepared=prep13, input_tokens=169_500)

                req14 = ContextRequest({"model": "actor", "input": items_14}, thread_id="t1")
                barrier = Barrier(2)

                def _run_select(_: int, _b=barrier, _p=policy, _r=req14):
                    _b.wait()
                    return _p.select(_r)

                with ThreadPoolExecutor(2) as pool:
                    d1, d2 = list(pool.map(_run_select, (0, 1)))

                self.assertEqual(d1, d2)
                for decision in (d1, d2):
                    self.assertEqual(decision.request, d1.request)
                    self.assertTrue(decision.truncated)
                    self.assertEqual(decision.options["token_source"], "usage_delta")
                    self.assertEqual(decision.options["projected_tokens_before"], expected_tokens_before)
                    self.assertEqual(decision.options["projected_images_before"], 14)
                    self.assertLess(decision.options["projected_images_after"], 14)
                    self.assertEqual(decision.estimated_tokens_after, estimate_tokens(decision.request.body))
                    self.assertEqual(decision.options["cutoff"], 8)
                    self.assertEqual(decision.options["boundary_kind"], "release")

    def test_gateway_forwards_response_usage_to_context_manager(self) -> None:
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                _ = self.rfile.read(int(self.headers["Content-Length"]))
                body = json.dumps({
                    "id": "resp_1",
                    "status": "completed",
                    "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]}],
                    "usage": {"input_tokens": 169_800, "output_tokens": 20},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        items_14 = _build_rounds_with_budget(14, remaining_steps=200, native_steps=100, filler_chars=4_000)
        items_13 = items_14[:-3]

        with TemporaryDirectory() as directory, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as upstream:
            server = Thread(target=upstream.serve_forever, daemon=True)
            server.start()
            artifacts = ArtifactStore(directory)
            gateway = ProviderGateway(
                f"http://127.0.0.1:{upstream.server_port}",
                artifacts=artifacts,
                trace_dir=Path(directory) / "codex_responses",
                context_policy="memory",
                context_domain_adapter=ManipulationMemoryAdapter(),
                context_options={
                    "mode": "structured_facts",
                    "trigger_policy": "high_water_mark",
                    "soft_input_tokens": 170_000,
                    "hard_input_tokens": 210_000,
                    "soft_images": 96,
                    "hard_images": 128,
                    "keep_recent": 4,
                    "min_rounds_between_handoffs": 6,
                },
                request_timeout_s=5,
            )
            try:
                url = gateway.start() + "/responses"
                with httpx.Client(trust_env=False) as client:
                    r1 = client.post(url, json={"model": "actor", "input": items_13, "stream": False})
                    self.assertEqual(r1.status_code, 200, r1.text)
                    r2 = client.post(url, json={"model": "actor", "input": items_14, "stream": False})
                    self.assertEqual(r2.status_code, 200, r2.text)

                records = gateway.trace_records
                self.assertEqual(len(records), 2)
                self.assertEqual(records[0]["context_policy"]["options"]["token_source"], "estimate")
                self.assertFalse(records[0]["context_policy"]["truncated"])
                # Second call saw actual 169_800 + delta > 170_000 and triggered handoff!
                self.assertEqual(records[1]["context_policy"]["options"]["token_source"], "usage_delta")
                self.assertTrue(records[1]["context_policy"]["truncated"])
                self.assertEqual(records[1]["context_policy"]["options"]["cutoff"], 8)
            finally:
                gateway.stop()
                artifacts.close()
                upstream.shutdown()
                server.join()


class TestEndgameHandoffSuppressionAndMilestoneForwarding(unittest.TestCase):
    def test_latest_step_budget_backward_scan_skips_exploratory_calls(self) -> None:
        items = _build_rounds_with_budget(
            10,
            remaining_steps=65,
            native_steps=235,
            filler_chars=200,
            trailing_exploratory=3,
        )
        rem, total = _latest_step_budget(items, 1)
        self.assertEqual(rem, 65)
        self.assertEqual(total, 300)

        # Top-level "step" fallback when state.native_steps is absent
        alt_items = [
            {"role": "user", "content": "Go"},
            *_make_round(1, "move", {}, {"call_ok": True, "remaining_steps": 80, "step": 120}),
            *_make_round(2, "locate", {}, {"call_ok": True, "method": "project"}),
        ]
        self.assertEqual(_latest_step_budget(alt_items, 1), (80, 200))

        # Absent remaining_steps -> (None, None)
        no_budget = _build_rounds_with_budget(4, remaining_steps=None, filler_chars=200)
        self.assertEqual(_latest_step_budget(no_budget, 1), (None, None))

    def test_endgame_suppresses_soft_respects_ratio_and_hard_safety_valve(self) -> None:
        common = dict(
            mode="structured_facts",
            trigger_policy="high_water_mark",
            soft_input_tokens=20_000,
            hard_input_tokens=60_000,
            soft_images=40,
            hard_images=60,
            keep_recent=4,
            min_rounds_between_handoffs=6,
            min_remaining_steps_for_handoff=100,
            min_remaining_ratio_for_handoff=0.30,
        )

        # 1. Soft crossed (~34k), remaining_steps=75 (<100) after 3 trailing exploratory calls -> SUPPRESSED
        items_low_steps = _build_rounds_with_budget(
            14, remaining_steps=75, native_steps=225, boundary_round=8, filler_chars=8_000, trailing_exploratory=3
        )
        with TemporaryDirectory() as directory:
            p = create_context_policy("memory", domain_adapter=ManipulationMemoryAdapter(), directory=directory, **common)
            d = p.select(ContextRequest({"input": items_low_steps}))
            self.assertFalse(d.truncated)
            self.assertEqual(d.reason, "endgame_handoff_suppressed")

        # 2. Soft crossed, remaining_steps=120 (>=100), total=500 (ratio=0.24 < 0.30) -> SUPPRESSED by ratio
        items_low_ratio = _build_rounds_with_budget(
            14, remaining_steps=120, native_steps=380, boundary_round=8, filler_chars=8_000, trailing_exploratory=2
        )
        with TemporaryDirectory() as directory:
            p = create_context_policy("memory", domain_adapter=ManipulationMemoryAdapter(), directory=directory, **common)
            d = p.select(ContextRequest({"input": items_low_ratio}))
            self.assertFalse(d.truncated)
            self.assertEqual(d.reason, "endgame_handoff_suppressed")

        # 3. Soft crossed, remaining_steps=120 (>=100), total=300 (ratio=0.40 >= 0.30) -> ALLOWED
        items_ample = _build_rounds_with_budget(
            14, remaining_steps=120, native_steps=180, boundary_round=8, filler_chars=8_000, trailing_exploratory=2
        )
        with TemporaryDirectory() as directory:
            p = create_context_policy("memory", domain_adapter=ManipulationMemoryAdapter(), directory=directory, **common)
            d = p.select(ContextRequest({"input": items_ample}))
            self.assertTrue(d.truncated)
            self.assertEqual(d.reason, "memory_handoff")
            self.assertEqual(d.options["cutoff"], 8)

        # 4. Hard crossed (~68k), remaining_steps=50 (>30) -> hard safety valve ALLOWED!
        items_hard_mid = _build_rounds_with_budget(
            14, remaining_steps=50, native_steps=250, boundary_round=8, filler_chars=18_000
        )
        with TemporaryDirectory() as directory:
            p = create_context_policy("memory", domain_adapter=ManipulationMemoryAdapter(), directory=directory, **common)
            d = p.select(ContextRequest({"input": items_hard_mid}))
            self.assertTrue(d.truncated)
            self.assertEqual(d.reason, "memory_handoff")

        # 5. Hard crossed (~62k, below emergency 67.5k), remaining_steps=30 (<=30, extreme endgame) -> SUPPRESSED!
        items_hard_extreme = _build_rounds_with_budget(
            14, remaining_steps=30, native_steps=270, boundary_round=8, filler_chars=16_500
        )
        with TemporaryDirectory() as directory:
            p = create_context_policy("memory", domain_adapter=ManipulationMemoryAdapter(), directory=directory, **common)
            d = p.select(ContextRequest({"input": items_hard_extreme}))
            self.assertFalse(d.truncated)
            self.assertEqual(d.reason, "endgame_handoff_suppressed")

        # 5b. Emergency ceiling crossed (~82k >= 67.5k), remaining_steps=5 (<=30) -> OVERRIDES extreme endgame!
        items_emergency = _build_rounds_with_budget(
            14, remaining_steps=5, native_steps=295, boundary_round=8, filler_chars=22_000
        )
        with TemporaryDirectory() as directory:
            p = create_context_policy("memory", domain_adapter=ManipulationMemoryAdapter(), directory=directory, **common)
            d = p.select(ContextRequest({"input": items_emergency}))
            self.assertTrue(d.truncated)
            self.assertEqual(d.reason, "memory_handoff")
            self.assertTrue(d.options.get("emergency_override"))
            # Same-round retry stays strictly idempotent with emergency_override preserved
            d_retry = p.select(ContextRequest({"input": items_emergency}))
            self.assertEqual(d, d_retry)

        # 6. Absent remaining_steps -> fail-open (ALLOWED)
        items_no_rem = _build_rounds_with_budget(
            14, remaining_steps=None, boundary_round=8, filler_chars=8_000
        )
        with TemporaryDirectory() as directory:
            p = create_context_policy("memory", domain_adapter=ManipulationMemoryAdapter(), directory=directory, **common)
            d = p.select(ContextRequest({"input": items_no_rem}))
            self.assertTrue(d.truncated)
            self.assertEqual(d.reason, "memory_handoff")

        # 7. Latched Epoch 1 is reused byte-identically when Epoch 2 would fire in endgame
        with TemporaryDirectory() as directory:
            p = create_context_policy("memory", domain_adapter=ManipulationMemoryAdapter(), directory=directory, **common)
            items_e1 = _build_rounds_with_budget(
                14, remaining_steps=200, native_steps=100, boundary_round=8, filler_chars=8_000
            )
            d1 = p.select(ContextRequest({"input": items_e1}))
            self.assertTrue(d1.truncated)
            self.assertEqual(d1.options["epoch"], 1)
            e1_msg_bytes = json.dumps(d1.request.items[1], sort_keys=True, ensure_ascii=False)

            # Append 12 more rounds (enough for Epoch 2 soft trigger + release boundary at r=20)
            # with remaining_steps=60 (<100 endgame)
            extra: list[dict] = []
            for r in range(15, 27):
                if r == 20:
                    payload = {
                        "call_ok": True,
                        "snapshot_id": f"s{r}",
                        "remaining_steps": 72,
                        "note": "z" * 8_000,
                        "state": {"native_steps": 228, "state_version": 2, "arms": {"arm": {"control_pose": {"position": [0.1, 0.2, 0.7]}, "gripper": 0.99}}},
                        "feedback": {"action": "release", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "reached"}}},
                        "image_cameras": ["agentview"],
                    }
                    extra.extend(_make_round(r, "release", {"r": r}, payload, images=[_img_part(f"e2_{r}")]))
                else:
                    payload = {
                        "call_ok": True,
                        "snapshot_id": f"s{r}",
                        "remaining_steps": max(60, 80 - (r - 15) * 2),
                        "note": "z" * 8_000,
                        "state": {"native_steps": 240, "state_version": 2, "arms": {"arm": {"control_pose": {"position": [0.0, 0.0, 0.8]}, "gripper": 0.1, "gripper_command": 0.0}}},
                        "feedback": {"stop_reason": "stalled", "pose_reached": False},
                        "image_cameras": ["agentview"],
                    }
                    extra.extend(_make_round(r, "move", {"r": r}, payload, images=[_img_part(f"e2_{r}")]))
            d2 = p.select(ContextRequest({"input": [*items_e1, *extra]}))
            self.assertTrue(d2.truncated)
            self.assertEqual(d2.options["epoch"], 1)
            self.assertEqual(d2.options.get("handoff_suppressed"), "endgame_handoff_suppressed")
            self.assertEqual(
                json.dumps(d2.request.items[1], sort_keys=True, ensure_ascii=False),
                e1_msg_bytes,
            )

    def test_select_keyframes_forwards_max_milestone_keyframes(self) -> None:
        with TemporaryDirectory() as directory:
            adapter_zero = ManipulationMemoryAdapter()
            adapter_four = ManipulationMemoryAdapter()
            p_zero = MemoryPolicy(
                directory=directory,
                domain_adapter=adapter_zero,
                mode="structured_facts",
                preserve_initial_frame=True,
                max_keyframes=6,
                max_milestone_keyframes=0,
            )
            p_four = MemoryPolicy(
                directory=directory,
                domain_adapter=adapter_four,
                mode="structured_facts",
                preserve_initial_frame=True,
                max_keyframes=10,
                max_milestone_keyframes=4,
            )
            with patch.object(adapter_zero, "select_keyframes", return_value=()) as mock_kf0:
                p_zero._select_keyframe_records([])
                mock_kf0.assert_called_once_with(
                    [],
                    max_keyframes=6,
                    preserve_initial_frame=True,
                    max_milestone_keyframes=0,
                    pinned_frame_keys=frozenset(),
                    legacy=False,
                )
            with patch.object(adapter_four, "select_keyframes", return_value=()) as mock_kf4:
                p_four._select_keyframe_records([])
                mock_kf4.assert_called_once_with(
                    [],
                    max_keyframes=10,
                    preserve_initial_frame=True,
                    max_milestone_keyframes=4,
                    pinned_frame_keys=frozenset(),
                    legacy=False,
                )


class TestDev30MemoryV2Configs(unittest.TestCase):
    def test_all_six_m2_and_m1_m2_yaml_configs_validate_cleanly(self) -> None:
        protocol_path = REPO_ROOT / "configs" / "protocols" / "direct_rgb_compact_v2.yaml"
        protocol_raw = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))

        memory_opts = {
            "mode": "structured_facts",
            "trigger_policy": "high_water_mark",
            "keep_recent": 8,
            "soft_input_tokens": 170_000,
            "hard_input_tokens": 210_000,
            "soft_images": 96,
            "hard_images": 128,
            "min_rounds_between_handoffs": 12,
            "preserve_initial_frame": True,
            "max_keyframes": 10,
            "max_milestone_keyframes": 4,
            "min_remaining_steps_for_handoff": 100,
            "min_remaining_ratio_for_handoff": 0.30,
        }
        targets = [
            ("libero", False, ["agentview", "eye_in_hand"]),
            ("libero", True, ["agentview", "eye_in_hand"]),
            ("robotwin", False, ["head_camera", "left_camera", "right_camera"]),
            ("robotwin", True, ["head_camera", "left_camera", "right_camera"]),
            ("robocasa", False, ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]),
            ("robocasa", True, ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]),
        ]

        for benchmark, expected_ws, cameras in targets:
            with self.subTest(benchmark=benchmark, working_state=expected_ws):
                overrides = {
                    "execution": {
                        "context_policy": "memory",
                        "working_state": expected_ws,
                        "memory": dict(memory_opts),
                    }
                }
                merged = merge_harness_dicts(protocol_raw, overrides)
                spec = HarnessSpec.model_validate(merged)
                resolved = resolve_harness(
                    spec,
                    benchmark={"name": benchmark, "cameras": cameras, "default_image_size": 320},
                    model={"name": "deepseek_official", "provider_profile": "passthrough.responses"},
                )
                self.assertEqual(resolved.execution.context_policy, "memory")
                self.assertEqual(resolved.execution.working_state, expected_ws)
                mem = resolved.execution.memory
                self.assertIsNotNone(mem)
                self.assertEqual(mem.mode, "structured_facts")
                self.assertEqual(mem.trigger_policy, "high_water_mark")
                self.assertEqual(mem.soft_input_tokens, 170_000)
                self.assertEqual(mem.hard_input_tokens, 210_000)
                self.assertEqual(mem.soft_images, 96)
                self.assertEqual(mem.hard_images, 128)
                self.assertEqual(mem.min_rounds_between_handoffs, 12)
                self.assertTrue(mem.preserve_initial_frame)
                self.assertEqual(mem.max_keyframes, 10)
                self.assertEqual(mem.max_milestone_keyframes, 4)
                self.assertEqual(mem.min_remaining_steps_for_handoff, 100)
                self.assertAlmostEqual(mem.min_remaining_ratio_for_handoff, 0.30)


if __name__ == "__main__":
    unittest.main()
