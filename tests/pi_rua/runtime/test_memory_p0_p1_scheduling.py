"""Unit tests for Track A: P0-2 EpisodeLiveness & P1-1 Monotonic Token-Budget Cutoff Solver."""
from __future__ import annotations

import base64
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import ValidationError

from pi_rua.core.resolver import resolve_harness
from pi_rua.core.spec import ExecutionPolicy, HarnessSpec, MemoryOptions
from pi_rua.embodied.manipulation.memory import (
    ManipulationMemoryAdapter,
    inspect_manipulation_liveness,
)
from pi_rua.runtime.artifacts.assets import freeze_assets
from pi_rua.runtime.context.history import (
    ContextRequest,
    create_context_policy,
    estimate_tokens,
)


def _inspect_episode_liveness(items, start):
    return inspect_manipulation_liveness(items, start)


def _latest_step_budget(items, start):
    lv = inspect_manipulation_liveness(items, start)
    return (lv.remaining_steps, lv.total_steps)


def _liveness_triple(lv):
    return (lv.phase, lv.remaining_steps, lv.total_steps)


def _img_part(tag: str) -> dict:
    b64 = base64.b64encode(tag.encode("utf-8")).decode("ascii")
    return {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"}


def _make_round(
    round_idx: int,
    tool: str,
    args: dict,
    payload: dict | str,
    *,
    images: list[dict] | None = None,
    call_id: str | None = None,
    output_extra: dict | None = None,
) -> list[dict]:
    cid = call_id or f"call_{round_idx}_1"
    out_parts: list[dict] = list(images or [])
    text = payload if isinstance(payload, str) else json.dumps(payload)
    out_parts.append({"type": "input_text", "text": text})
    out_item: dict = {"type": "function_call_output", "call_id": cid, "output": out_parts}
    if output_extra:
        out_item.update(output_extra)
    return [
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": f"r{round_idx}"}]},
        {
            "type": "function_call",
            "name": f"mcp__pi_rua__{tool}",
            "arguments": json.dumps(args),
            "call_id": cid,
        },
        out_item,
    ]


def _make_move_round(
    round_idx: int,
    *,
    filler_chars: int = 200,
    remaining_steps: int | None = 200,
    native_steps: int | None = 50,
    stop_reason: str = "stalled",
    ended: bool | None = None,
    state_ended: bool | None = None,
    images: list[dict] | None = None,
) -> list[dict]:
    state: dict = {
        "state_version": round_idx,
        "arms": {
            "arm": {
                "control_pose": {"position": [0.0, 0.0, 0.8]},
                "gripper": 0.1,
                "gripper_command": 0.0,
            }
        },
    }
    if native_steps is not None:
        state["native_steps"] = native_steps
    if state_ended is not None:
        state["ended"] = state_ended
    payload: dict = {
        "call_ok": True,
        "snapshot_id": f"s{round_idx}",
        "note": "x" * filler_chars,
        "state": state,
        "feedback": {"stop_reason": stop_reason, "pose_reached": False},
        "image_cameras": ["agentview"],
    }
    if remaining_steps is not None:
        payload["remaining_steps"] = remaining_steps
    if ended is not None:
        payload["ended"] = ended
    imgs = [_img_part(f"img_{round_idx}")] if images is None else images
    return _make_round(round_idx, "move", {"r": round_idx}, payload, images=imgs)


def _make_release_round(
    round_idx: int,
    *,
    filler_chars: int = 200,
    remaining_steps: int | None = 200,
    native_steps: int | None = 50,
    images: list[dict] | None = None,
) -> list[dict]:
    state: dict = {
        "state_version": round_idx,
        "arms": {
            "arm": {
                "control_pose": {"position": [0.1, 0.2, 0.7]},
                "gripper": 0.99,
                "gripper_command": 1.0,
            }
        },
    }
    if native_steps is not None:
        state["native_steps"] = native_steps
    payload: dict = {
        "call_ok": True,
        "snapshot_id": f"s{round_idx}",
        "note": "x" * filler_chars,
        "state": state,
        "feedback": {
            "action": "release",
            "stop_reason": "gripper_settled",
            "arms": {"arm": {"opening_status": "reached"}},
        },
        "image_cameras": ["agentview"],
    }
    if remaining_steps is not None:
        payload["remaining_steps"] = remaining_steps
    imgs = [_img_part(f"rel_{round_idx}")] if images is None else images
    return _make_round(round_idx, "release", {"r": round_idx}, payload, images=imgs)


def _make_clear_transit_round(
    round_idx: int,
    *,
    filler_chars: int = 200,
    remaining_steps: int | None = 200,
    native_steps: int | None = 50,
    images: list[dict] | None = None,
) -> list[dict]:
    state: dict = {
        "state_version": round_idx,
        "arms": {
            "arm": {
                "control_pose": {"position": [0.0, 0.0, 0.8]},
                "gripper": 0.99,
                "gripper_command": 1.0,
            }
        },
    }
    if native_steps is not None:
        state["native_steps"] = native_steps
    payload: dict = {
        "call_ok": True,
        "snapshot_id": f"s{round_idx}",
        "note": "x" * filler_chars,
        "state": state,
        "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
        "image_cameras": ["agentview"],
    }
    if remaining_steps is not None:
        payload["remaining_steps"] = remaining_steps
    imgs = [_img_part(f"ct_{round_idx}")] if images is None else images
    return _make_round(round_idx, "move", {"r": round_idx}, payload, images=imgs)


class TestMemoryOptionsTokenBudgetSchema(unittest.TestCase):
    def test_defaults_omitted_and_harness_sha256_invariant(self) -> None:
        legacy = MemoryOptions(mode="facts").model_dump()
        self.assertNotIn("keep_recent_max_tokens", legacy)
        self.assertNotIn("min_keep_recent", legacy)

        explicit_default = MemoryOptions(
            mode="facts",
            keep_recent_max_tokens=0,
            min_keep_recent=3,
        ).model_dump()
        self.assertEqual(legacy, explicit_default)

        # HarnessSpec bundle hash must be identical with or without explicit default fields.
        benchmark = {"name": "libero", "cameras": ["agentview"], "default_image_size": 320}
        model = {"name": "deepseek", "provider_profile": "passthrough.responses"}
        base_spec = HarnessSpec(
            name="mem-default-a",
            skills={"enabled": False},
            mcp_tools={"locate": {"enabled": False}},
            execution=ExecutionPolicy(
                context_policy="memory",
                memory=MemoryOptions(mode="structured_facts", trigger_policy="high_water_mark"),
            ),
        )
        explicit_spec = HarnessSpec(
            name="mem-default-a",
            skills={"enabled": False},
            mcp_tools={"locate": {"enabled": False}},
            execution=ExecutionPolicy(
                context_policy="memory",
                memory=MemoryOptions(
                    mode="structured_facts",
                    trigger_policy="high_water_mark",
                    keep_recent_max_tokens=0,
                    min_keep_recent=3,
                ),
            ),
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            ws.mkdir()
            b1 = freeze_assets(
                resolve_harness(base_spec, benchmark=benchmark, model=model),
                workspace_root=ws,
                run_dir=root / "base",
            )
            b2 = freeze_assets(
                resolve_harness(explicit_spec, benchmark=benchmark, model=model),
                workspace_root=ws,
                run_dir=root / "exp",
            )
            self.assertEqual(b1.harness_sha256, b2.harness_sha256)

    def test_keep_recent_below_default_min_keep_recent_still_valid_when_disabled(self) -> None:
        # Existing tests construct MemoryOptions(keep_recent=2, ...) with keep_recent_max_tokens=0.
        opts = MemoryOptions(mode="facts", keep_recent=2)
        self.assertEqual(opts.keep_recent, 2)
        self.assertEqual(opts.keep_recent_max_tokens, 0)
        self.assertEqual(opts.min_keep_recent, 3)
        dumped = opts.model_dump()
        self.assertNotIn("keep_recent_max_tokens", dumped)
        self.assertNotIn("min_keep_recent", dumped)

        hwm_opts = MemoryOptions(
            mode="structured_facts",
            trigger_policy="high_water_mark",
            keep_recent=2,
        )
        self.assertEqual(hwm_opts.keep_recent, 2)

    def test_validation_rules(self) -> None:
        # Valid enabled config with default min_keep_recent=3
        valid = MemoryOptions(
            mode="structured_facts",
            trigger_policy="high_water_mark",
            soft_input_tokens=140_000,
            hard_input_tokens=180_000,
            keep_recent=8,
            keep_recent_max_tokens=45_000,
        )
        dumped = valid.model_dump()
        self.assertEqual(dumped["keep_recent_max_tokens"], 45_000)
        self.assertNotIn("min_keep_recent", dumped)

        # Valid enabled config with custom min_keep_recent
        valid_custom = MemoryOptions(
            mode="structured_facts",
            trigger_policy="high_water_mark",
            soft_input_tokens=140_000,
            hard_input_tokens=180_000,
            keep_recent=8,
            keep_recent_max_tokens=45_000,
            min_keep_recent=4,
        )
        self.assertEqual(valid_custom.model_dump()["min_keep_recent"], 4)

        # Valid edge: min_keep_recent == keep_recent
        valid_eq = MemoryOptions(
            mode="structured_facts",
            trigger_policy="high_water_mark",
            keep_recent=4,
            keep_recent_max_tokens=45_000,
            min_keep_recent=4,
        )
        self.assertEqual(valid_eq.min_keep_recent, 4)

        # Rejected: keep_recent_max_tokens > 0 with fixed_round
        with self.assertRaises(ValidationError):
            MemoryOptions(
                mode="structured_facts",
                trigger_policy="fixed_round",
                keep_recent_max_tokens=40_000,
            )

        # Rejected: min_keep_recent > keep_recent when keep_recent_max_tokens > 0
        with self.assertRaises(ValidationError):
            MemoryOptions(
                mode="structured_facts",
                trigger_policy="high_water_mark",
                keep_recent=2,
                keep_recent_max_tokens=40_000,
            )
        with self.assertRaises(ValidationError):
            MemoryOptions(
                mode="structured_facts",
                trigger_policy="high_water_mark",
                keep_recent=4,
                keep_recent_max_tokens=40_000,
                min_keep_recent=5,
            )

        # Rejected: keep_recent_max_tokens >= soft_input_tokens
        with self.assertRaises(ValidationError):
            MemoryOptions(
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=50_000,
                hard_input_tokens=80_000,
                keep_recent_max_tokens=50_000,
            )
        with self.assertRaises(ValidationError):
            MemoryOptions(
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=50_000,
                hard_input_tokens=80_000,
                keep_recent_max_tokens=60_000,
            )

        # Rejected: non-default min_keep_recent when keep_recent_max_tokens == 0
        with self.assertRaises(ValidationError):
            MemoryOptions(
                mode="structured_facts",
                trigger_policy="high_water_mark",
                keep_recent_max_tokens=0,
                min_keep_recent=4,
            )
        with self.assertRaises(ValidationError):
            MemoryOptions(
                mode="structured_facts",
                trigger_policy="high_water_mark",
                keep_recent_max_tokens=0,
                min_keep_recent=2,
            )

        # Rejected: invalid types / bounds
        with self.assertRaises(ValidationError):
            MemoryOptions(
                mode="structured_facts",
                trigger_policy="high_water_mark",
                keep_recent_max_tokens=-1,
            )
        with self.assertRaises(ValidationError):
            MemoryOptions(
                mode="structured_facts",
                trigger_policy="high_water_mark",
                keep_recent_max_tokens=10_000,
                min_keep_recent=0,
            )
        with self.assertRaises(ValidationError):
            MemoryOptions(
                mode="structured_facts",
                trigger_policy="high_water_mark",
                keep_recent_max_tokens=True,  # type: ignore[arg-type]
            )


class TestEpisodeLiveness(unittest.TestCase):
    def test_active_and_backward_compat_shim(self) -> None:
        items = [
            {"role": "user", "content": "Complete the task."},
            *_make_move_round(1, remaining_steps=180, native_steps=20),
            *_make_round(2, "locate", {}, {"call_ok": True, "method": "project"}),
        ]
        liveness = _inspect_episode_liveness(items, 1)
        self.assertEqual(_liveness_triple(liveness), ("active", 180, 200))
        self.assertEqual(_latest_step_budget(items, 1), (180, 200))

    def test_finish_submitted_marks_finalized(self) -> None:
        items = [
            {"role": "user", "content": "Complete the task."},
            *_make_move_round(1, remaining_steps=95, native_steps=105),
            *_make_round(2, "finish", {"status": "success", "summary": "done"}, {"call_ok": True, "submitted": True}),
        ]
        liveness = _inspect_episode_liveness(items, 1)
        self.assertEqual(liveness.phase, "finalized")

    def test_rejected_finish_stays_active(self) -> None:
        items = [
            {"role": "user", "content": "Complete the task."},
            *_make_move_round(1, remaining_steps=120, native_steps=80),
            *_make_round(
                2,
                "finish",
                {"status": "success", "summary": "done"},
                {"call_ok": False, "error": "RequestRejected: observe first", "submitted": True},
            ),
            *_make_round(
                3,
                "finish",
                {"status": "success", "summary": "done"},
                {"isError": True, "submitted": True},
            ),
            *_make_round(
                4,
                "finish",
                {"status": "success", "summary": "done"},
                "Error: RequestRejected: cannot finish yet",
            ),
        ]
        liveness = _inspect_episode_liveness(items, 1)
        self.assertEqual(_liveness_triple(liveness), ("active", 120, 200))

    def test_stray_capture_scene_after_finish_still_finalized(self) -> None:
        items = [
            {"role": "user", "content": "Complete the task."},
            *_make_move_round(1, remaining_steps=100, native_steps=100),
            *_make_round(2, "finish", {"status": "success", "summary": "done"}, {"call_ok": True, "submitted": True}),
            *_make_round(
                3,
                "capture_scene",
                {},
                {"call_ok": True, "remaining_steps": 100, "state": {"native_steps": 100}},
            ),
        ]
        liveness = _inspect_episode_liveness(items, 1)
        self.assertEqual(_liveness_triple(liveness), ("finalized", 100, 200))

    def test_submit_subtask_ended_true_marks_finalized(self) -> None:
        items = [
            {"role": "user", "content": "Complete chain."},
            *_make_move_round(1, remaining_steps=40, native_steps=60),
            *_make_round(
                2,
                "submit_subtask",
                {"summary": "all subtasks done"},
                {
                    "call_ok": True,
                    "submitted": True,
                    "ended": True,
                    "remaining_subtask_steps": 0,
                },
            ),
        ]
        liveness = _inspect_episode_liveness(items, 1)
        self.assertEqual(liveness.phase, "finalized")

    def test_submit_subtask_ended_false_isolates_previous_subtask_ended_state(self) -> None:
        items = [
            {"role": "user", "content": "Complete chain."},
            # Previous subtask exhausted its step budget and ended natively
            *_make_move_round(1, remaining_steps=0, native_steps=50, ended=True, state_ended=True),
            # Subtask submitted -> advances to next subtask with fresh 18 steps
            *_make_round(
                2,
                "submit_subtask",
                {"summary": "subtask 1 done"},
                {
                    "call_ok": True,
                    "submitted": True,
                    "ended": False,
                    "remaining_subtask_steps": 18,
                    "max_subtask_steps": 50,
                },
            ),
            # Exploratory call without remaining_steps
            *_make_round(3, "capture_scene", {}, {"call_ok": True, "snapshot_id": "s3"}),
        ]
        liveness = _inspect_episode_liveness(items, 1)
        self.assertEqual(_liveness_triple(liveness), ("active", 18, 50))
        self.assertEqual(_latest_step_budget(items, 1), (18, 50))

        # After a physical move in the new subtask, the new move's budget takes precedence
        items_after_move = [
            *items,
            *_make_move_round(4, remaining_steps=14, native_steps=54),
        ]
        liveness2 = _inspect_episode_liveness(items_after_move, 1)
        self.assertEqual(_liveness_triple(liveness2), ("active", 14, 68))

    def test_env_ended_variants(self) -> None:
        # 1. remaining_steps == 0
        items_zero = [
            {"role": "user", "content": "Go"},
            *_make_move_round(1, remaining_steps=0, native_steps=200),
        ]
        self.assertEqual(_liveness_triple(_inspect_episode_liveness(items_zero, 1)), ("env_ended", 0, 200))

        # 2. feedback.stop_reason == "native_end"
        items_native = [
            {"role": "user", "content": "Go"},
            *_make_move_round(1, remaining_steps=5, native_steps=195, stop_reason="native_end"),
        ]
        self.assertEqual(
            _liveness_triple(_inspect_episode_liveness(items_native, 1)),
            ("env_ended", 5, 200),
        )

        # 3. top-level ended=True without remaining_steps
        items_ended = [
            {"role": "user", "content": "Go"},
            *_make_move_round(1, remaining_steps=None, native_steps=None, ended=True),
        ]
        self.assertEqual(
            _liveness_triple(_inspect_episode_liveness(items_ended, 1)),
            ("env_ended", None, None),
        )

        # 4. nested state.ended=True
        items_state_ended = [
            {"role": "user", "content": "Go"},
            *_make_move_round(1, remaining_steps=10, native_steps=90, state_ended=True),
        ]
        self.assertEqual(
            _liveness_triple(_inspect_episode_liveness(items_state_ended, 1)),
            ("env_ended", 10, 100),
        )

    def test_wait_for_tools_nested_results(self) -> None:
        items = [
            {"role": "user", "content": "Go"},
            *_make_move_round(1, remaining_steps=50, native_steps=50),
            *_make_round(
                2,
                "wait_for_tools",
                {"job_ids": ["j1", "j2"]},
                {
                    "call_ok": False,
                    "all_done": True,
                    "results": [
                        {
                            "job_id": "j1",
                            "tool_name": "mcp__pi_rua__finish",
                            "output": {"call_ok": True, "submitted": True},
                        },
                        {
                            "job_id": "j2",
                            "tool_name": "mcp__pi_rua__locate",
                            "error": "failed",
                            "output": {"call_ok": False, "error": "failed"},
                        },
                    ],
                },
            ),
        ]
        liveness = _inspect_episode_liveness(items, 1)
        self.assertEqual(liveness.phase, "finalized")


class TestTerminalHandoffSuppression(unittest.TestCase):
    def _build_rounds(
        self,
        n_rounds: int,
        *,
        filler_chars: int,
        boundary_round: int = 8,
        remaining_steps: int | None = 150,
    ) -> list[dict]:
        items: list[dict] = [{"role": "user", "content": "Complete task."}]
        for r in range(1, n_rounds + 1):
            if r == boundary_round:
                items.extend(
                    _make_release_round(
                        r,
                        filler_chars=filler_chars,
                        remaining_steps=remaining_steps,
                    )
                )
            else:
                items.extend(
                    _make_move_round(
                        r,
                        filler_chars=filler_chars,
                        remaining_steps=remaining_steps,
                    )
                )
        return items

    def test_finalized_suppressed_even_at_emergency_and_without_endgame_cfg(self) -> None:
        # Tokens well above emergency (soft=20k, hard=40k, emergency=45k; 14 * ~6k = ~84k)
        # Note: min_remaining_steps_for_handoff=0 (default)!
        items = self._build_rounds(13, filler_chars=22_000, boundary_round=8, remaining_steps=200)
        items.extend(
            _make_round(
                14,
                "finish",
                {"status": "success", "summary": "verified"},
                {"call_ok": True, "submitted": True},
            )
        )
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=20_000,
                hard_input_tokens=40_000,
                soft_images=40,
                hard_images=60,
                keep_recent=4,
                min_rounds_between_handoffs=6,
                min_remaining_steps_for_handoff=0,
            )
            decision = policy.select(ContextRequest({"input": items}))
            self.assertFalse(decision.truncated)
            self.assertEqual(decision.reason, "terminal_handoff_suppressed")

    def test_env_ended_suppressed_at_soft_and_hard_but_overridden_at_emergency(self) -> None:
        common = dict(
            mode="structured_facts",
            trigger_policy="high_water_mark",
            soft_input_tokens=20_000,
            hard_input_tokens=60_000,
            soft_images=40,
            hard_images=60,
            keep_recent=4,
            min_rounds_between_handoffs=6,
            min_remaining_steps_for_handoff=0,
        )

        # 1. Soft crossed (~34k), remaining_steps=0 -> suppressed
        items_soft = self._build_rounds(13, filler_chars=8_000, boundary_round=8, remaining_steps=10)
        items_soft.extend(_make_move_round(14, filler_chars=8_000, remaining_steps=0, native_steps=200))
        with TemporaryDirectory() as directory:
            policy = create_context_policy("memory", domain_adapter=ManipulationMemoryAdapter(), directory=directory, **common)
            d_soft = policy.select(ContextRequest({"input": items_soft}))
            self.assertFalse(d_soft.truncated)
            self.assertEqual(d_soft.reason, "terminal_handoff_suppressed")

        # 2. Hard crossed (~62k < emergency 67.5k), native_end -> suppressed
        items_hard = self._build_rounds(13, filler_chars=16_500, boundary_round=8, remaining_steps=10)
        items_hard.extend(
            _make_move_round(14, filler_chars=16_500, remaining_steps=2, native_steps=198, stop_reason="native_end")
        )
        with TemporaryDirectory() as directory:
            policy = create_context_policy("memory", domain_adapter=ManipulationMemoryAdapter(), directory=directory, **common)
            d_hard = policy.select(ContextRequest({"input": items_hard}))
            self.assertFalse(d_hard.truncated)
            self.assertEqual(d_hard.reason, "terminal_handoff_suppressed")

        # 3. Emergency crossed (~82k >= 67.5k), remaining_steps=0 -> overridden with emergency_override=True
        items_emerg = self._build_rounds(13, filler_chars=22_000, boundary_round=8, remaining_steps=10)
        items_emerg.extend(_make_move_round(14, filler_chars=22_000, remaining_steps=0, native_steps=200))
        with TemporaryDirectory() as directory:
            policy = create_context_policy("memory", domain_adapter=ManipulationMemoryAdapter(), directory=directory, **common)
            req = ContextRequest({"input": items_emerg})
            d_emerg = policy.select(req)
            self.assertTrue(d_emerg.truncated)
            self.assertEqual(d_emerg.reason, "memory_handoff")
            self.assertTrue(d_emerg.options.get("emergency_override"))
            # Same-round retry stays strictly idempotent
            self.assertEqual(d_emerg, policy.select(req))

    def test_active_epoch_reuse_marks_terminal_handoff_suppressed(self) -> None:
        common = dict(
            mode="structured_facts",
            trigger_policy="high_water_mark",
            soft_input_tokens=20_000,
            hard_input_tokens=60_000,
            soft_images=40,
            hard_images=60,
            keep_recent=4,
            min_rounds_between_handoffs=6,
            min_remaining_steps_for_handoff=0,
        )
        with TemporaryDirectory() as directory:
            policy = create_context_policy("memory", domain_adapter=ManipulationMemoryAdapter(), directory=directory, **common)
            items_e1 = self._build_rounds(14, filler_chars=8_000, boundary_round=8, remaining_steps=200)
            d1 = policy.select(ContextRequest({"input": items_e1}))
            self.assertTrue(d1.truncated)
            self.assertEqual(d1.options["epoch"], 1)
            e1_card_bytes = json.dumps(d1.request.items[1], sort_keys=True, ensure_ascii=False)

            # Grow enough for Epoch 2 soft trigger, then finish(submitted=True)
            items_e2 = list(items_e1)
            for r in range(15, 25):
                if r == 20:
                    items_e2.extend(_make_release_round(r, filler_chars=8_000, remaining_steps=100))
                else:
                    items_e2.extend(_make_move_round(r, filler_chars=8_000, remaining_steps=100))
            items_e2.extend(
                _make_round(
                    25,
                    "finish",
                    {"status": "success", "summary": "done"},
                    {"call_ok": True, "submitted": True},
                )
            )
            d2 = policy.select(ContextRequest({"input": items_e2}))
            self.assertTrue(d2.truncated)
            self.assertEqual(d2.options["epoch"], 1)
            self.assertEqual(d2.options.get("handoff_suppressed"), "terminal_handoff_suppressed")
            self.assertEqual(
                json.dumps(d2.request.items[1], sort_keys=True, ensure_ascii=False),
                e1_card_bytes,
            )

    def test_submit_subtask_continuation_not_falsely_suppressed(self) -> None:
        items = self._build_rounds(12, filler_chars=8_000, boundary_round=8, remaining_steps=0)
        items.extend(
            _make_round(
                13,
                "submit_subtask",
                {"summary": "subtask 1 complete"},
                {
                    "call_ok": True,
                    "submitted": True,
                    "ended": False,
                    "remaining_subtask_steps": 200,
                    "max_subtask_steps": 200,
                },
            )
        )
        items.extend(_make_round(14, "capture_scene", {}, {"call_ok": True, "snapshot_id": "s14"}))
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
            )
            d = policy.select(ContextRequest({"input": items}))
            self.assertTrue(d.truncated)
            self.assertEqual(d.reason, "memory_handoff")


class TestMonotonicTokenBudgetCutoffSolver(unittest.TestCase):
    def _build_custom_rounds(
        self,
        per_round_chars: list[int],
        *,
        release_rounds: set[int] = frozenset(),
        clear_transit_rounds: set[int] = frozenset(),
    ) -> list[dict]:
        items: list[dict] = [{"role": "user", "content": "Complete task."}]
        for r, chars in enumerate(per_round_chars, 1):
            if r in release_rounds:
                items.extend(_make_release_round(r, filler_chars=chars, remaining_steps=300 - r))
            elif r in clear_transit_rounds:
                items.extend(_make_clear_transit_round(r, filler_chars=chars, remaining_steps=300 - r))
            else:
                items.extend(_make_move_round(r, filler_chars=chars, remaining_steps=300 - r))
        return items

    def test_heavy_tail_soft_trigger_cuts_at_semantic_boundary_in_shrunk_range(self) -> None:
        # 16 rounds, keep_recent=8 (max_cutoff=8), min_keep_recent=3 (hard_hi=13).
        # Each round ~4.5k tokens (16_000 chars ~ 4k text + 1 image 320 + overhead ~ 4.5k).
        # Nominal tail (rounds 9..16 = 8 rounds) ~ 35.9k > keep_recent_max_tokens=25_000.
        # 5 rounds ~ 22.4k <= 25_000 -> r_star = 11!
        # Put release boundaries at r=9 (below r_star, MUST NOT be picked) and r=12 (in [11, 13]).
        items = self._build_custom_rounds([16_000] * 16, release_rounds={9, 12})
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=50_000,
                hard_input_tokens=120_000,
                soft_images=64,
                hard_images=96,
                keep_recent=8,
                keep_recent_max_tokens=25_000,
                min_keep_recent=3,
                min_rounds_between_handoffs=6,
            )
            req = ContextRequest({"input": items})
            d = policy.select(req)
            self.assertTrue(d.truncated)
            self.assertEqual(d.reason, "memory_handoff")
            self.assertEqual(d.options["cutoff"], 12)
            self.assertEqual(d.options["boundary_kind"], "release")
            self.assertIn("tail_tokens_after", d.options)
            self.assertIsInstance(d.options["tail_tokens_after"], int)
            self.assertLessEqual(d.options["tail_tokens_after"], 25_000)
            # Same-round retry must be strictly idempotent including tail_tokens_after
            self.assertEqual(d, policy.select(req))

    def test_heavy_tail_soft_trigger_without_boundary_in_shrunk_range_falls_back_to_tail_token_cap(
        self,
    ) -> None:
        """Case 2 soft trigger with no semantic boundary in [search_lo, hard_hi] falls back
        to tail_token_cap at search_lo rather than stalling until hard_input_tokens."""
        # Same setup, semantic boundary ONLY at r=9 (below r_star=11) -> Case 2 soft falls back
        # to search_lo=11 with boundary_kind="tail_token_cap".
        items = self._build_custom_rounds([16_000] * 16, release_rounds={9})
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=50_000,
                hard_input_tokens=120_000,
                soft_images=64,
                hard_images=96,
                keep_recent=8,
                keep_recent_max_tokens=25_000,
                min_keep_recent=3,
                min_rounds_between_handoffs=6,
            )
            d = policy.select(ContextRequest({"input": items}))
            self.assertTrue(d.truncated)
            self.assertEqual(d.reason, "memory_handoff")
            self.assertEqual(d.options["cutoff"], 11)
            self.assertEqual(d.options["boundary_kind"], "tail_token_cap")
            self.assertLessEqual(d.options["tail_tokens_after"], 25_000)

    def test_heavy_tail_hard_trigger_falls_back_to_tail_token_cap(self) -> None:
        # 16 rounds (~4.5k each -> ~71.7k total >= hard=65k), NO semantic boundary in [r_star=11, 13].
        items = self._build_custom_rounds([16_000] * 16, release_rounds={9})
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=50_000,
                hard_input_tokens=65_000,
                soft_images=64,
                hard_images=96,
                keep_recent=8,
                keep_recent_max_tokens=25_000,
                min_keep_recent=3,
                min_rounds_between_handoffs=6,
            )
            d = policy.select(ContextRequest({"input": items}))
            self.assertTrue(d.truncated)
            self.assertEqual(d.reason, "memory_handoff")
            self.assertEqual(d.options["boundary_kind"], "tail_token_cap")
            self.assertEqual(d.options["cutoff"], 11)
            self.assertLessEqual(d.options["tail_tokens_after"], 25_000)

    def test_heavy_tail_clamps_at_min_keep_recent_when_no_cutoff_fits(self) -> None:
        # Each round is ~11k tokens (40_000 chars + 1 img), so even 3 rounds (~33k) > 20k budget.
        # Hard trigger must clamp at hard_hi = count - min_keep_recent = 16 - 3 = 13 with tail_token_cap.
        items = self._build_custom_rounds([40_000] * 16, release_rounds=set())
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=50_000,
                hard_input_tokens=80_000,
                soft_images=64,
                hard_images=96,
                keep_recent=8,
                keep_recent_max_tokens=20_000,
                min_keep_recent=3,
                min_rounds_between_handoffs=6,
            )
            d = policy.select(ContextRequest({"input": items}))
            self.assertTrue(d.truncated)
            self.assertEqual(d.options["cutoff"], 13)
            self.assertEqual(d.options["boundary_kind"], "tail_token_cap")
            self.assertGreater(d.options["tail_tokens_after"], 20_000)

    def test_light_tail_soft_trigger_tightens_lookback_to_respect_token_cap(self) -> None:
        # 16 rounds, keep_recent=8 (max_cutoff=8), keep_recent_max_tokens=25_000.
        # Rounds 1..5: 10_000 chars (~3.1k each)
        # Round 6: 24_000 chars (~6.6k) -> makes tail(5) = rounds 6..16 ~ 29k > 25k!
        # Rounds 7..16: 7_500 chars (~2.5k each) -> tail(8) = rounds 9..16 ~ 20k <= 25k (Case 1!)
        # Release at r=5 (would leave tail(5) > 25k -> MUST BE EXCLUDED by lo tightening!)
        # Release at r=7 (leaves tail(7) = 9 rounds * 2.5k = 22.5k <= 25k -> MUST BE PICKED!)
        per_round = [10_000] * 5 + [24_000] + [7_500] * 10
        items = self._build_custom_rounds(per_round, release_rounds={5, 7})
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=30_000,
                hard_input_tokens=120_000,
                soft_images=64,
                hard_images=96,
                keep_recent=8,
                keep_recent_max_tokens=25_000,
                min_keep_recent=3,
                min_rounds_between_handoffs=6,
            )
            d = policy.select(ContextRequest({"input": items}))
            self.assertTrue(d.truncated)
            self.assertEqual(d.options["cutoff"], 7)
            self.assertEqual(d.options["boundary_kind"], "release")
            self.assertLessEqual(d.options["tail_tokens_after"], 25_000)

        # If ONLY r=5 has a boundary (violates keep_recent_max_tokens), soft MUST wait!
        items_only_r5 = self._build_custom_rounds(per_round, release_rounds={5})
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=30_000,
                hard_input_tokens=120_000,
                soft_images=64,
                hard_images=96,
                keep_recent=8,
                keep_recent_max_tokens=25_000,
                min_keep_recent=3,
                min_rounds_between_handoffs=6,
            )
            d_wait = policy.select(ContextRequest({"input": items_only_r5}))
            self.assertFalse(d_wait.truncated)
            self.assertEqual(d_wait.reason, "awaiting_semantic_boundary")

    def test_count_le_keep_recent_with_heavy_tail_no_negative_index_or_prefix_error(self) -> None:
        # count=6 <= keep_recent=8 (so max_cutoff = -2 <= 0!), min_keep_recent=3 (hard_hi = 3).
        # Each round is ~16k tokens (60_000 chars) -> total ~96k >= hard=70k.
        # keep_recent_max_tokens=35_000 -> 2 rounds ~ 32k, 3 rounds ~ 48k > 35k -> r_star=hard_hi=3.
        # Must NOT negative-index history.ends or raise IndexError on prefix!
        items = self._build_custom_rounds([60_000] * 6, release_rounds=set())
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=50_000,
                hard_input_tokens=70_000,
                soft_images=64,
                hard_images=96,
                keep_recent=8,
                keep_recent_max_tokens=35_000,
                min_keep_recent=3,
                min_rounds_between_handoffs=4,
            )
            # Need since_last (6) >= normal_hard_cooldown (max(4, 8)=8) OR at_emergency (min_hard_cooldown=2)!
            # With hard=70k, emergency = 70k + 8.75k = 78.75k; total ~96k >= emergency!
            d = policy.select(ContextRequest({"input": items}))
            self.assertTrue(d.truncated)
            self.assertEqual(d.options["cutoff"], 3)
            self.assertEqual(d.options["boundary_kind"], "tail_token_cap")
            self.assertIn("tail_tokens_after", d.options)

        # Also test soft mode when count=6 <= keep_recent=8 and r=3 IS a release boundary
        # (total ~72k in [soft=50k, hard=120k], since_last=6 >= min_rounds_between_handoffs=4).
        items_soft = self._build_custom_rounds([44_000] * 6, release_rounds={3})
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=50_000,
                hard_input_tokens=120_000,
                soft_images=64,
                hard_images=96,
                keep_recent=8,
                keep_recent_max_tokens=40_000,
                min_keep_recent=3,
                min_rounds_between_handoffs=4,
            )
            d_soft = policy.select(ContextRequest({"input": items_soft}))
            self.assertTrue(d_soft.truncated)
            self.assertEqual(d_soft.options["cutoff"], 3)
            self.assertEqual(d_soft.options["boundary_kind"], "release")
            self.assertLessEqual(d_soft.options["tail_tokens_after"], 40_000)

        # And when count=6 <= keep_recent=8 and tail is LIGHT (<= keep_recent_max_tokens),
        # returns below_water_mark cleanly (no negative indexing).
        items_light = self._build_custom_rounds([2_000] * 6, release_rounds={3})
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=50_000,
                hard_input_tokens=120_000,
                soft_images=4,  # triggers soft by image count (6 >= 4) while tokens are small
                hard_images=20,
                keep_recent=8,
                keep_recent_max_tokens=40_000,
                min_keep_recent=3,
                min_rounds_between_handoffs=4,
            )
            d_light = policy.select(ContextRequest({"input": items_light}))
            self.assertFalse(d_light.truncated)
            self.assertEqual(d_light.reason, "below_water_mark")

    def test_active_epoch_reuse_emits_updated_tail_tokens_after(self) -> None:
        items_16 = self._build_custom_rounds([16_000] * 16, release_rounds={12})
        items_17 = [*items_16, *_make_move_round(17, filler_chars=8_000, remaining_steps=280)]
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=50_000,
                hard_input_tokens=120_000,
                soft_images=64,
                hard_images=96,
                keep_recent=8,
                keep_recent_max_tokens=25_000,
                min_keep_recent=3,
                min_rounds_between_handoffs=6,
            )
            d16 = policy.select(ContextRequest({"input": items_16}))
            self.assertTrue(d16.truncated)
            self.assertEqual(d16.options["epoch"], 1)
            self.assertEqual(d16.options["cutoff"], 12)
            t16 = d16.options["tail_tokens_after"]
            self.assertEqual(t16, estimate_tokens(items_16[1 + 12 * 3:]))

            d17 = policy.select(ContextRequest({"input": items_17}))
            self.assertTrue(d17.truncated)
            self.assertEqual(d17.options["epoch"], 1)
            self.assertEqual(d17.options["cutoff"], 12)
            t17 = d17.options["tail_tokens_after"]
            self.assertGreater(t17, t16)
            self.assertEqual(t17, estimate_tokens(items_17[1 + 12 * 3:]))

    def test_case2_hard_rescues_semantic_boundary_between_r_star_and_min_cutoff(self) -> None:
        # floor_round=10 (epoch 1 cut at 10), count=18, keep_recent=8, min_keep_recent=3 -> hard_hi=15
        # min_cutoff = floor_round + 4 = 14. Each round is ~4.5k tokens; with keep_recent_max_tokens=28k
        # r_star=12 fits (6 rounds ~26.9k <= 28k, 7 rounds ~31.4k > 28k). Release boundary is at r=13 (< min_cutoff=14).
        # At hard_input_tokens=30k (8 active rounds ~35.9k > 30k), hard cut must rescue r=13
        # instead of falling back earlier to r=12 with "tail_token_cap".
        items_18 = self._build_custom_rounds([16_000] * 18, release_rounds={10, 13})
        items_15 = items_18[: 1 + 15 * 3]
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=29_000,
                hard_input_tokens=30_000,
                soft_images=64,
                hard_images=96,
                keep_recent=8,
                keep_recent_max_tokens=28_000,
                min_keep_recent=3,
                min_rounds_between_handoffs=6,
            )
            d15 = policy.select(ContextRequest({"input": items_15}))
            self.assertTrue(d15.truncated)
            self.assertEqual(d15.options["cutoff"], 10)

            d18 = policy.select(ContextRequest({"input": items_18}))
            self.assertTrue(d18.truncated)
            self.assertEqual(d18.options["epoch"], 2)
            self.assertEqual(d18.options["cutoff"], 13)
            self.assertEqual(d18.options["boundary_kind"], "release")

    def test_case2_prefers_earliest_boundary_closest_to_r_star(self) -> None:
        """Reproduces robocasa-turn-off-stove-kitchen2: Case 2 picks the earliest valid semantic
        boundary closest to r_star (clear_transit keeping 7 rounds) rather than jumping to a
        higher-priority release boundary at hard_hi (collapsing tail to min_keep_recent=3)."""
        # 16 rounds (~4.5k each -> ~71.7k total), keep_recent=8 (nom=8), min_keep_recent=3 (hard_hi=13).
        # keep_recent_max_tokens=32_000: tail(8) ~35.9k > 32k (Case 2), tail(9) ~31.4k <= 32k -> r_star=9.
        # clear_transit at r=9 (closest to r_star), release at r=13 (hard_hi).
        items = self._build_custom_rounds(
            [16_000] * 16,
            clear_transit_rounds={9},
            release_rounds={13},
        )
        for label, hard_tokens in (("soft", 120_000), ("hard", 65_000)):
            with self.subTest(trigger=label), TemporaryDirectory() as directory:
                policy = create_context_policy(
                    "memory",
                    domain_adapter=ManipulationMemoryAdapter(),
                    directory=directory,
                    mode="structured_facts",
                    trigger_policy="high_water_mark",
                    soft_input_tokens=50_000,
                    hard_input_tokens=hard_tokens,
                    soft_images=64,
                    hard_images=96,
                    keep_recent=8,
                    keep_recent_max_tokens=32_000,
                    min_keep_recent=3,
                    min_rounds_between_handoffs=6,
                )
                d = policy.select(ContextRequest({"input": items}))
                self.assertTrue(d.truncated)
                self.assertEqual(d.reason, "memory_handoff")
                self.assertEqual(d.options["cutoff"], 9)
                self.assertEqual(d.options["boundary_kind"], "clear_transit")
                self.assertLessEqual(d.options["tail_tokens_after"], 32_000)

    def test_case2_soft_fallback_respects_min_cutoff_when_r_star_below_min_cutoff(self) -> None:
        """When r_star < min_cutoff <= hard_hi and no semantic boundary exists in [search_lo, hard_hi],
        Case 2 soft fallback cuts at search_lo = max(r_star, min_cutoff) with tail_token_cap,
        never violating min_cutoff or min_keep_recent."""
        # Epoch 1 at count=14 cuts at release r=10 (floor_round=10).
        # At count=18 (since_last=4 >= 4): active tokens ~36k in [soft=30k, hard=120k) -> soft trigger.
        # nom=10 (tail ~35.9k > 28k -> Case 2), r_star=12 (tail ~26.9k <= 28k),
        # min_cutoff=floor_round+4=14, hard_hi=18-3=15 -> r_star(12) < min_cutoff(14) <= hard_hi(15).
        # Release at r=13 is below min_cutoff=14 and must NOT be picked by soft trigger;
        # soft fallback must land at search_lo=14 with "tail_token_cap" (tail=4 >= min_keep_recent=3).
        items_18 = self._build_custom_rounds([16_000] * 18, release_rounds={10, 13})
        items_14 = items_18[: 1 + 14 * 3]
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=30_000,
                hard_input_tokens=120_000,
                soft_images=64,
                hard_images=96,
                keep_recent=8,
                keep_recent_max_tokens=28_000,
                min_keep_recent=3,
                min_rounds_between_handoffs=4,
            )
            d14 = policy.select(ContextRequest({"input": items_14}))
            self.assertTrue(d14.truncated)
            self.assertEqual(d14.options["epoch"], 1)
            self.assertEqual(d14.options["cutoff"], 10)
            self.assertEqual(d14.options["boundary_kind"], "release")

            d18 = policy.select(ContextRequest({"input": items_18}))
            self.assertTrue(d18.truncated)
            self.assertEqual(d18.reason, "memory_handoff")
            self.assertEqual(d18.options["epoch"], 2)
            self.assertEqual(d18.options["cutoff"], 14)
            self.assertEqual(d18.options["boundary_kind"], "tail_token_cap")
            self.assertGreaterEqual(18 - d18.options["cutoff"], 3)
            self.assertLessEqual(d18.options["tail_tokens_after"], 28_000)

    def test_non_wait_for_tools_results_field_does_not_drop_env_liveness(self) -> None:
        items = [
            {"role": "user", "content": "goal"},
            {
                "type": "function_call",
                "call_id": "c1",
                "name": "batch_locate",
                "arguments": "{}",
            },
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": json.dumps(
                    {
                        "call_ok": True,
                        "results": [{"label": "cup", "pos": [0.1, 0.2, 0.3]}],
                        "remaining_steps": 0,
                        "ended": True,
                    }
                ),
            },
        ]
        liveness = _inspect_episode_liveness(items, 1)
        self.assertEqual(liveness.phase, "env_ended")
        self.assertEqual(liveness.remaining_steps, 0)


if __name__ == "__main__":
    unittest.main()
