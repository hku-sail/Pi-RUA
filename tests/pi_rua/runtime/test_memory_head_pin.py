"""Unit tests for Stage 1-4 Head-Pinned Memory (M2.5: capture_scene -> first crop_zoom)."""
from __future__ import annotations

import base64
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import patch

import yaml

from pi_rua.core.constants import CONTINUATION_NUDGE_PREFIX
from pi_rua.core.resolver import merge_harness_dicts, resolve_harness
from pi_rua.core.spec import ExecutionPolicy, HarnessSpec, MemoryOptions
from pi_rua.embodied.manipulation.memory import (
    INITIAL_SCENE_TOOLS,
    ManipulationMemoryAdapter,
    extract_round,
    keyframes_v2,
    render_structured_facts,
)
from pi_rua.runtime.artifacts.assets import (
    RESOLVED_HARNESS_FILENAME,
    freeze_assets,
    load_and_verify_bundle,
)
from pi_rua.runtime.context.history import (
    ContextManager,
    ContextRequest,
    create_context_policy,
    estimate_tokens,
)
from pi_rua.runtime.context.memory.checkpoints import Checkpoints
from pi_rua.runtime.context.memory.rounds import CALLS, OUTPUTS, digest
from pi_rua.runtime.context.policies.memory import (
    MemoryPolicy,
    _split_rounds_hwm,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve_head_rounds(items: list[dict], history, cfg: MemoryOptions) -> int:
    policy = MemoryPolicy(
        directory="/tmp/head_pin_resolve",
        domain_adapter=ManipulationMemoryAdapter(),
        **cfg.model_dump(),
    )
    return policy._resolve_head_rounds(items, history, thread_id="t_resolve")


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
    reasoning_text: str | None = None,
    call_type: str = "function_call",
    name_prefix: str = "mcp__pi_rua__",
) -> list[dict]:
    cid = f"call_{round_idx}_1"
    out_type = "custom_tool_call_output" if call_type == "custom_tool_call" else "function_call_output"
    out_parts: list[dict] = list(images or [])
    out_parts.append({"type": "input_text", "text": json.dumps(payload)})
    call_item: dict = {
        "type": call_type,
        "name": f"{name_prefix}{tool}",
        "call_id": cid,
    }
    if call_type == "custom_tool_call":
        call_item["input"] = json.dumps(args)
    else:
        call_item["arguments"] = json.dumps(args)
    return [
        {
            "type": "reasoning",
            "content": [{"type": "reasoning_text", "text": reasoning_text or f"r{round_idx}"}],
        },
        call_item,
        {"type": out_type, "call_id": cid, "output": out_parts},
    ]


def _capture_scene_round(
    round_idx: int,
    *,
    snapshot_id: str = "s1",
    filler: str = "",
    reasoning_text: str | None = None,
    name_prefix: str = "mcp__pi_rua__",
    remaining_steps: int = 240,
    native_steps: int = 0,
) -> list[dict]:
    payload = {
        "call_ok": True,
        "snapshot_id": snapshot_id,
        "remaining_steps": remaining_steps,
        "state": {"native_steps": native_steps, "state_version": 0},
        "image_cameras": ["agentview", "eye_in_hand"],
    }
    if filler:
        payload["note"] = filler
    return _make_round(
        round_idx,
        "capture_scene",
        {},
        payload,
        images=[_img_part(f"{snapshot_id}_agentview"), _img_part(f"{snapshot_id}_eye_in_hand")],
        reasoning_text=reasoning_text,
        name_prefix=name_prefix,
    )


def _crop_zoom_round(
    round_idx: int,
    *,
    snapshot_id: str = "s2",
    filler: str = "",
    reasoning_text: str | None = None,
    call_type: str = "function_call",
    name_prefix: str = "mcp__pi_rua__",
) -> list[dict]:
    payload = {
        "call_ok": True,
        "snapshot_id": snapshot_id,
        "image_cameras": ["agentview"],
    }
    if filler:
        payload["note"] = filler
    return _make_round(
        round_idx,
        "crop_zoom",
        {"camera": "agentview", "bbox": [0.1, 0.1, 0.5, 0.5]},
        payload,
        images=[_img_part(f"{snapshot_id}_crop_{round_idx}")],
        reasoning_text=reasoning_text,
        call_type=call_type,
        name_prefix=name_prefix,
    )


def _locate_round(
    round_idx: int,
    *,
    snapshot_id: str = "s_loc",
    filler: str = "",
    reasoning_text: str | None = None,
) -> list[dict]:
    payload = {
        "call_ok": True,
        "method": "project",
        "snapshot_id": snapshot_id,
        "points_xyz": [[0.1, 0.2, 0.5]],
        "projections": {
            "agentview": [{"id": 1, "in_front": True, "in_bounds": True}],
        },
        "image_cameras": ["agentview"],
    }
    if filler:
        payload["note"] = filler
    return _make_round(
        round_idx,
        "locate",
        {"method": "project", "points_xyz": [[0.1, 0.2, 0.5]]},
        payload,
        images=[_img_part(f"{snapshot_id}_locate_{round_idx}")],
        reasoning_text=reasoning_text,
    )


def _release_round(
    round_idx: int,
    *,
    snapshot_id: str,
    remaining_steps: int = 200,
    native_steps: int = 100,
    filler: str = "",
    reasoning_text: str | None = None,
) -> list[dict]:
    payload = {
        "call_ok": True,
        "snapshot_id": snapshot_id,
        "remaining_steps": remaining_steps,
        "state": {
            "native_steps": native_steps,
            "state_version": round_idx,
            "arms": {"arm": {"control_pose": {"position": [0.1, 0.2, 0.7]}, "gripper": 0.99}},
        },
        "feedback": {
            "action": "release",
            "stop_reason": "gripper_settled",
            "steps_executed": 4,
            "arms": {"arm": {"opening_status": "reached"}},
        },
        "image_cameras": ["agentview"],
    }
    if filler:
        payload["note"] = filler
    return _make_round(
        round_idx,
        "release",
        {"arm": "arm"},
        payload,
        images=[_img_part(f"{snapshot_id}_rel_{round_idx}")],
        reasoning_text=reasoning_text,
    )


def _move_round(
    round_idx: int,
    *,
    snapshot_id: str,
    remaining_steps: int = 200,
    native_steps: int = 100,
    filler: str = "",
    reasoning_text: str | None = None,
) -> list[dict]:
    payload = {
        "call_ok": True,
        "snapshot_id": snapshot_id,
        "remaining_steps": remaining_steps,
        "state": {
            "native_steps": native_steps,
            "state_version": round_idx,
            "arms": {
                "arm": {
                    "control_pose": {"position": [0.0, 0.0, 0.8]},
                    "gripper": 0.1,
                    "gripper_command": 0.0,
                }
            },
        },
        "feedback": {"stop_reason": "stalled", "pose_reached": False},
        "image_cameras": ["agentview"],
    }
    if filler:
        payload["note"] = filler
    return _make_round(
        round_idx,
        "move",
        {"r": round_idx},
        payload,
        images=[_img_part(f"{snapshot_id}_move_{round_idx}")],
        reasoning_text=reasoning_text,
    )


def _assert_no_duplicate_or_orphan_calls(
    tc: unittest.TestCase,
    items: tuple[dict, ...] | list[dict],
) -> None:
    pending: set[str] = set()
    seen: set[str] = set()
    for item in items:
        kind = item.get("type")
        if kind in CALLS:
            cid = item["call_id"]
            tc.assertNotIn(cid, seen, f"Duplicate call_id={cid}")
            seen.add(cid)
            pending.add(cid)
        elif kind in OUTPUTS:
            cid = item["call_id"]
            tc.assertIn(cid, pending, f"Orphaned output call_id={cid}")
            pending.remove(cid)
    tc.assertEqual(pending, set(), f"Unpaired calls remaining: {sorted(pending)}")


def _build_head_crop_episode(
    n_rounds: int,
    *,
    boundary_rounds: tuple[int, ...] = (6,),
    filler_chars: int = 4_000,
    head_filler_chars: int = 100,
    reasoning_prefix: str | None = None,
) -> list[dict]:
    items: list[dict] = [{"role": "user", "content": "Complete manipulation task."}]
    for r in range(1, n_rounds + 1):
        rtext = f"{reasoning_prefix}{r}" if reasoning_prefix else None
        if r == 1:
            items.extend(
                _capture_scene_round(
                    1,
                    snapshot_id="s1",
                    filler="h" * head_filler_chars,
                    reasoning_text=rtext,
                )
            )
        elif r == 2:
            items.extend(
                _crop_zoom_round(
                    2,
                    snapshot_id="s2",
                    filler="h" * head_filler_chars,
                    reasoning_text=rtext,
                )
            )
        elif r in boundary_rounds:
            items.extend(
                _release_round(
                    r,
                    snapshot_id=f"s{r}",
                    remaining_steps=max(120, 240 - r * 2),
                    native_steps=r * 2,
                    filler="x" * filler_chars,
                    reasoning_text=rtext,
                )
            )
        else:
            items.extend(
                _move_round(
                    r,
                    snapshot_id=f"s{r}",
                    remaining_steps=max(120, 240 - r * 2),
                    native_steps=r * 2,
                    filler="x" * filler_chars,
                    reasoning_text=rtext,
                )
            )
    return items


class TestHeadPinSchemaAndHashInvariance(unittest.TestCase):
    def test_default_off_omitted_and_harness_sha256_invariant(self) -> None:
        legacy_facts = MemoryOptions(mode="facts").model_dump()
        for key in ("pin_head_until_tool", "pin_head_max_rounds", "pin_head_max_tokens"):
            self.assertNotIn(key, legacy_facts)

        hwm_default = MemoryOptions(
            mode="structured_facts",
            trigger_policy="high_water_mark",
        ).model_dump()
        hwm_explicit_off = MemoryOptions(
            mode="structured_facts",
            trigger_policy="high_water_mark",
            pin_head_until_tool=None,
            pin_head_max_rounds=0,
            pin_head_max_tokens=0,
        ).model_dump()
        self.assertEqual(hwm_default, hwm_explicit_off)
        for key in ("pin_head_until_tool", "pin_head_max_rounds", "pin_head_max_tokens"):
            self.assertNotIn(key, hwm_default)

        enabled = MemoryOptions(
            mode="structured_facts",
            trigger_policy="high_water_mark",
            soft_input_tokens=170_000,
            hard_input_tokens=210_000,
            pin_head_until_tool="crop_zoom",
            pin_head_max_rounds=2,
            pin_head_max_tokens=10_000,
        ).model_dump()
        self.assertEqual(enabled["pin_head_until_tool"], "crop_zoom")
        self.assertEqual(enabled["pin_head_max_rounds"], 2)
        self.assertEqual(enabled["pin_head_max_tokens"], 10_000)

        benchmark = {"name": "libero", "cameras": ["agentview"], "default_image_size": 320}
        model = {"name": "deepseek", "provider_profile": "passthrough.responses"}
        base_spec = HarnessSpec(
            name="m2_head_pin_hash_test",
            skills={"enabled": False},
            mcp_tools={"locate": {"enabled": False}},
            execution=ExecutionPolicy(
                context_policy="memory",
                memory=MemoryOptions(mode="structured_facts", trigger_policy="high_water_mark"),
            ),
        )
        explicit_off_spec = HarnessSpec(
            name="m2_head_pin_hash_test",
            skills={"enabled": False},
            mcp_tools={"locate": {"enabled": False}},
            execution=ExecutionPolicy(
                context_policy="memory",
                memory=MemoryOptions(
                    mode="structured_facts",
                    trigger_policy="high_water_mark",
                    pin_head_until_tool=None,
                    pin_head_max_rounds=0,
                    pin_head_max_tokens=0,
                ),
            ),
        )
        enabled_spec = HarnessSpec(
            name="m2_head_pin_hash_test",
            skills={"enabled": False},
            mcp_tools={"locate": {"enabled": False}},
            execution=ExecutionPolicy(
                context_policy="memory",
                memory=MemoryOptions(
                    mode="structured_facts",
                    trigger_policy="high_water_mark",
                    pin_head_until_tool="crop_zoom",
                    pin_head_max_rounds=2,
                    pin_head_max_tokens=10_000,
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
            b_off = freeze_assets(
                resolve_harness(explicit_off_spec, benchmark=benchmark, model=model),
                workspace_root=ws,
                run_dir=root / "off",
            )
            b_en = freeze_assets(
                resolve_harness(enabled_spec, benchmark=benchmark, model=model),
                workspace_root=ws,
                run_dir=root / "en",
            )
            self.assertEqual(b_base.harness_sha256, b_off.harness_sha256)
            self.assertNotEqual(b_base.harness_sha256, b_en.harness_sha256)
            reloaded = load_and_verify_bundle(root / "en" / RESOLVED_HARNESS_FILENAME)
            self.assertEqual(reloaded.resolved.execution.memory.pin_head_until_tool, "crop_zoom")
            self.assertEqual(reloaded.resolved.execution.memory.pin_head_max_rounds, 2)
            self.assertEqual(reloaded.resolved.execution.memory.pin_head_max_tokens, 10_000)

    def test_validation_rejects_all_invalid_combos_and_accepts_boundaries(self) -> None:
        # fixed_round rejected when pin_head_max_rounds > 0 or pin_head_until_tool is set
        with self.assertRaises(ValueError):
            MemoryOptions(mode="facts", trigger_policy="fixed_round", pin_head_max_rounds=2)
        with self.assertRaises(ValueError):
            MemoryOptions(
                mode="facts",
                trigger_policy="fixed_round",
                pin_head_until_tool="crop_zoom",
                pin_head_max_rounds=2,
            )

        # mode="notes" rejected (both under fixed_round and high_water_mark)
        with self.assertRaises(ValueError):
            MemoryOptions(mode="notes", trigger_policy="fixed_round", pin_head_max_rounds=2)
        with self.assertRaises(ValueError):
            MemoryOptions(mode="notes", trigger_policy="high_water_mark", pin_head_max_rounds=2)

        # pin_head_until_tool with max_rounds=0 accepted (pure adaptive mode)
        ok_adaptive = MemoryOptions(
            mode="structured_facts",
            trigger_policy="high_water_mark",
            pin_head_until_tool="crop_zoom",
            pin_head_max_rounds=0,
            pin_head_max_tokens=12_000,
        )
        self.assertEqual(ok_adaptive.pin_head_until_tool, "crop_zoom")
        self.assertEqual(ok_adaptive.pin_head_max_rounds, 0)
        self.assertEqual(ok_adaptive.pin_head_max_tokens, 12_000)

        # Blank/whitespace tool name rejected (Layer 0 accepts domain-agnostic non-empty tool names)
        with self.assertRaises(ValueError):
            MemoryOptions(
                mode="structured_facts",
                trigger_policy="high_water_mark",
                pin_head_until_tool="   ",
                pin_head_max_rounds=2,
            )

        # pin_head_max_tokens > 0 with neither until_tool nor max_rounds rejected
        with self.assertRaises(ValueError):
            MemoryOptions(
                mode="structured_facts",
                trigger_policy="high_water_mark",
                pin_head_until_tool=None,
                pin_head_max_rounds=0,
                pin_head_max_tokens=5_000,
            )

        # pin_head_max_rounds > 8 rejected; == 8 accepted
        with self.assertRaises(ValueError):
            MemoryOptions(
                mode="structured_facts",
                trigger_policy="high_water_mark",
                pin_head_max_rounds=9,
            )
        ok_eight = MemoryOptions(
            mode="structured_facts",
            trigger_policy="high_water_mark",
            pin_head_max_rounds=8,
        )
        self.assertEqual(ok_eight.pin_head_max_rounds, 8)

        # pin_head_max_tokens == soft_input_tokens // 2 rejected; soft_input_tokens // 2 - 1 accepted
        with self.assertRaises(ValueError):
            MemoryOptions(
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=140_000,
                hard_input_tokens=180_000,
                pin_head_max_rounds=2,
                pin_head_max_tokens=70_000,
            )
        with self.assertRaises(ValueError):
            MemoryOptions(
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=140_000,
                hard_input_tokens=180_000,
                pin_head_max_rounds=2,
                pin_head_max_tokens=70_001,
            )
        ok_boundary = MemoryOptions(
            mode="structured_facts",
            trigger_policy="high_water_mark",
            soft_input_tokens=140_000,
            hard_input_tokens=180_000,
            pin_head_max_rounds=2,
            pin_head_max_tokens=69_999,
        )
        self.assertEqual(ok_boundary.pin_head_max_tokens, 69_999)

        # bool and negative int rejection on pin_head_max_rounds & pin_head_max_tokens
        for bad in (True, False, -1):
            with self.assertRaises(ValueError):
                MemoryOptions(
                    mode="structured_facts",
                    trigger_policy="high_water_mark",
                    pin_head_max_rounds=bad,  # type: ignore[arg-type]
                )
            with self.assertRaises(ValueError):
                MemoryOptions(
                    mode="structured_facts",
                    trigger_policy="high_water_mark",
                    pin_head_max_rounds=2,
                    pin_head_max_tokens=bad,  # type: ignore[arg-type]
                )


class TestResolveHeadRounds(unittest.TestCase):
    def _cfg(
        self,
        *,
        until_tool: str | None = "crop_zoom",
        max_rounds: int = 2,
        max_tokens: int = 0,
        soft_input_tokens: int = 170_000,
    ) -> MemoryOptions:
        return MemoryOptions(
            mode="structured_facts",
            trigger_policy="high_water_mark",
            soft_input_tokens=soft_input_tokens,
            hard_input_tokens=soft_input_tokens + 40_000,
            pin_head_until_tool=until_tool,  # type: ignore[arg-type]
            pin_head_max_rounds=max_rounds,
            pin_head_max_tokens=max_tokens,
        )

    def test_capture_scene_then_crop_zoom_bare_mcp_and_custom_tool_call(self) -> None:
        cfg = self._cfg(until_tool="crop_zoom", max_rounds=2)
        variants = (
            ("bare_function_call", "function_call", ""),
            ("mcp_prefixed_function_call", "function_call", "mcp__pi_rua__"),
            ("bare_custom_tool_call", "custom_tool_call", ""),
            ("mcp_custom_tool_call", "custom_tool_call", "mcp__pi_rua__"),
        )
        for label, call_type, prefix in variants:
            with self.subTest(variant=label):
                items = [
                    {"role": "user", "content": "Task"},
                    *_capture_scene_round(1, name_prefix=prefix),
                    *_crop_zoom_round(2, call_type=call_type, name_prefix=prefix),
                    *_move_round(3, snapshot_id="s3"),
                ]
                history = _split_rounds_hwm(items)
                self.assertEqual(_resolve_head_rounds(items, history, cfg), 2)

    def test_no_crop_zoom_fallback_initial_scene_vs_move(self) -> None:
        cfg = self._cfg(until_tool="crop_zoom", max_rounds=2)
        self.assertIn("capture_scene", INITIAL_SCENE_TOOLS)
        self.assertIn("view_env_state", INITIAL_SCENE_TOOLS)

        # r1=capture_scene, r2=move (no crop_zoom) -> fallback 1
        items_cap = [
            {"role": "user", "content": "Task"},
            *_capture_scene_round(1),
            *_move_round(2, snapshot_id="s2"),
            *_move_round(3, snapshot_id="s3"),
        ]
        self.assertEqual(_resolve_head_rounds(items_cap, _split_rounds_hwm(items_cap), cfg), 1)

        # r1=view_env_state, r2=locate -> fallback 1
        items_view = [
            {"role": "user", "content": "Task"},
            *_make_round(
                1,
                "view_env_state",
                {},
                {"call_ok": True, "snapshot_id": "s1", "image_cameras": ["agentview"]},
                images=[_img_part("view_s1")],
            ),
            *_locate_round(2),
        ]
        self.assertEqual(_resolve_head_rounds(items_view, _split_rounds_hwm(items_view), cfg), 1)

        # r1=move, r2=move -> fallback 0
        items_move = [
            {"role": "user", "content": "Task"},
            *_move_round(1, snapshot_id="s1"),
            *_move_round(2, snapshot_id="s2"),
        ]
        self.assertEqual(_resolve_head_rounds(items_move, _split_rounds_hwm(items_move), cfg), 0)

    def test_pin_head_max_tokens_shrinks_2_to_1_to_0(self) -> None:
        items = [
            {"role": "user", "content": "Task"},
            *_capture_scene_round(1, filler="a" * 2_000),
            *_crop_zoom_round(2, filler="b" * 4_000),
            *_move_round(3, snapshot_id="s3"),
        ]
        history = _split_rounds_hwm(items)
        t1 = estimate_tokens(items[history.start : history.ends[0]])
        t2 = estimate_tokens(items[history.start : history.ends[1]])
        self.assertGreater(t1, 10)
        self.assertGreater(t2, t1)

        # Fits r1..r2 -> 2
        cfg_fit2 = self._cfg(until_tool="crop_zoom", max_rounds=2, max_tokens=t2)
        self.assertEqual(_resolve_head_rounds(items, history, cfg_fit2), 2)

        # Exceeds r1..r2 but fits r1 -> shrinks to 1
        cfg_fit1 = self._cfg(until_tool="crop_zoom", max_rounds=2, max_tokens=t2 - 1)
        self.assertGreaterEqual(t2 - 1, t1)
        self.assertEqual(_resolve_head_rounds(items, history, cfg_fit1), 1)

        # Even r1 exceeds budget -> shrinks to 0
        cfg_fit0 = self._cfg(until_tool="crop_zoom", max_rounds=2, max_tokens=t1 - 1)
        self.assertEqual(_resolve_head_rounds(items, history, cfg_fit0), 0)

    def test_pure_pin_head_max_rounds_without_until_tool_and_disabled_edge(self) -> None:
        items = [
            {"role": "user", "content": "Task"},
            *_move_round(1, snapshot_id="s1"),
            *_move_round(2, snapshot_id="s2"),
            *_move_round(3, snapshot_id="s3"),
        ]
        history = _split_rounds_hwm(items)

        cfg_pure2 = self._cfg(until_tool=None, max_rounds=2)
        self.assertEqual(_resolve_head_rounds(items, history, cfg_pure2), 2)

        # Capped by available rounds when max_rounds > len(history.ends)
        cfg_pure4 = self._cfg(until_tool=None, max_rounds=4)
        self.assertEqual(_resolve_head_rounds(items, history, cfg_pure4), 3)

        # Disabled (max_rounds=0) -> 0
        cfg_off = self._cfg(until_tool=None, max_rounds=0)
        self.assertEqual(_resolve_head_rounds(items, history, cfg_off), 0)

        # Empty history -> 0
        empty_items = [{"role": "user", "content": "Task"}]
        self.assertEqual(
            _resolve_head_rounds(empty_items, _split_rounds_hwm(empty_items), cfg_pure2),
            0,
        )


class TestHeadPinStateMachineAndAntiOverlap(unittest.TestCase):
    def test_at_hard_anti_overlap_boundary_and_clean_trigger_next_round(self) -> None:
        # head_rounds=2, keep_recent=4 -> count=6 MUST NOT overlap; count=7 triggers cleanly at cutoff=3.
        items_7 = _build_head_crop_episode(
            7,
            boundary_rounds=(),
            filler_chars=8_000,
            head_filler_chars=200,
        )
        items_6 = items_7[:-3]
        hist_7 = _split_rounds_hwm(items_7)

        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=4_000,
                hard_input_tokens=6_000,
                soft_images=40,
                hard_images=60,
                keep_recent=4,
                min_rounds_between_handoffs=6,
                pin_head_until_tool="crop_zoom",
                pin_head_max_rounds=2,
            )

            # At count == head_rounds + keep_recent == 6: at_hard is True, but max_cutoff == 2 <= head_rounds == 2.
            d6 = policy.select(ContextRequest({"model": "actor", "input": items_6}, thread_id="t_hard"))
            self.assertFalse(d6.truncated)
            self.assertEqual(d6.options["epoch"], 0)
            _assert_no_duplicate_or_orphan_calls(self, d6.request.items)

            # At count == head_rounds + keep_recent + 1 == 7: triggers cleanly at cutoff=3 with head_rounds=2.
            d7 = policy.select(ContextRequest({"model": "actor", "input": items_7}, thread_id="t_hard"))
            self.assertTrue(d7.truncated)
            self.assertEqual(d7.reason, "memory_handoff")
            self.assertEqual(d7.options["epoch"], 1)
            self.assertEqual(d7.options["head_rounds"], 2)
            self.assertEqual(d7.options["cutoff"], 3)
            self.assertEqual(d7.options["segment_start_item"], hist_7.start)
            self.assertEqual(d7.options["handoff_item_index"], hist_7.ends[1])
            _assert_no_duplicate_or_orphan_calls(self, d7.request.items)

            head_end = hist_7.ends[1]
            cut_end = hist_7.ends[2]
            self.assertEqual(list(d7.request.items[:head_end]), items_7[:head_end])
            self.assertEqual(list(d7.request.items[head_end + 1 :]), items_7[cut_end:])
            handoff_text = d7.request.items[head_end]["content"][0]["text"]
            self.assertIn("rounds 1..2 also preserved verbatim above", handoff_text)

    def test_soft_branch_does_not_prematurely_latch_head_rounds_zero_before_max_rounds(self) -> None:
        # keep_recent=2, min_rounds_between_handoffs=2, pin_head_max_rounds=4:
        # r1..r3 are non-physical exploratory rounds (read_skill + capture_scene + view_env_state);
        # at count=3, soft+boundary at r1 would fire prematurely if not guarded by count < pin_head_max_rounds!
        items_3 = [
            {"role": "user", "content": "Task"},
            *_make_round(1, "read_skill", {"name": "demo"}, {"call_ok": True, "text": "x" * 6_000}),
            *_capture_scene_round(2, snapshot_id="s1", filler="x" * 6_000),
            *_make_round(3, "view_env_state", {}, {"call_ok": True, "snapshot_id": "s1", "note": "x" * 6_000}),
        ]
        # Then r4=crop_zoom arrives, followed by r5..r7=move, r8=release, r9..r10=move -> head_rounds resolves to 4!
        items_10 = [
            *items_3,
            *_crop_zoom_round(4, snapshot_id="s1", filler="h" * 200),
            *_move_round(5, snapshot_id="s5", filler="x" * 4_000),
            *_move_round(6, snapshot_id="s6", filler="x" * 4_000),
            *_move_round(7, snapshot_id="s7", filler="x" * 4_000),
            *_release_round(8, snapshot_id="s8", filler="x" * 4_000),
            *_move_round(9, snapshot_id="s9", filler="x" * 4_000),
            *_move_round(10, snapshot_id="s10", filler="x" * 4_000),
        ]

        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=2_000,
                hard_input_tokens=200_000,
                soft_images=40,
                hard_images=60,
                keep_recent=2,
                min_rounds_between_handoffs=2,
                pin_head_until_tool="crop_zoom",
                pin_head_max_rounds=4,
            )
            d3 = policy.select(ContextRequest({"model": "actor", "input": items_3}, thread_id="t_soft"))
            self.assertFalse(d3.truncated)
            self.assertEqual(d3.options["epoch"], 0)

            d10 = policy.select(ContextRequest({"model": "actor", "input": items_10}, thread_id="t_soft"))
            self.assertTrue(d10.truncated)
            self.assertEqual(d10.options["epoch"], 1)
            self.assertEqual(d10.options["head_rounds"], 4)
            self.assertEqual(d10.options["cutoff"], 8)
            hist_10 = _split_rounds_hwm(items_10)
            self.assertEqual(d10.options["handoff_item_index"], hist_10.ends[3])
            self.assertEqual(list(d10.request.items[: hist_10.ends[3]]), items_10[: hist_10.ends[3]])
            _assert_no_duplicate_or_orphan_calls(self, d10.request.items)

    def test_epoch1_to_epoch2_latches_head_rounds_and_digest_with_usage_delta(self) -> None:
        items_16 = _build_head_crop_episode(
            16,
            boundary_rounds=(6, 12),
            filler_chars=1_200,
            head_filler_chars=100,
        )
        hist_16 = _split_rounds_hwm(items_16)
        items_9 = items_16[: hist_16.ends[8]]
        items_10 = items_16[: hist_16.ends[9]]
        items_11 = items_16[: hist_16.ends[10]]
        items_12 = items_16[: hist_16.ends[11]]

        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=30_000,
                hard_input_tokens=100_000,
                soft_images=96,
                hard_images=128,
                keep_recent=4,
                min_rounds_between_handoffs=4,
                pin_head_until_tool="crop_zoom",
                pin_head_max_rounds=2,
                pin_head_max_tokens=10_000,
            )
            cm = ContextManager(policy)

            # E0 round 9 -> below soft; report real usage near soft threshold
            prep9 = cm.prepare({"model": "actor", "input": items_9}, thread_id="t_ep")
            self.assertFalse(prep9.decision.truncated)
            self.assertEqual(prep9.decision.options["token_source"], "estimate")
            cm.observe_response_usage(thread_id="t_ep", prepared=prep9, input_tokens=29_500)

            # E0 -> E1 trigger at round 10 via usage_delta (cutoff=6, head_rounds=2)
            prep10 = cm.prepare({"model": "actor", "input": items_10}, thread_id="t_ep")
            d_e1 = prep10.decision
            self.assertTrue(d_e1.truncated)
            self.assertEqual(d_e1.options["epoch"], 1)
            self.assertEqual(d_e1.options["cutoff"], 6)
            self.assertEqual(d_e1.options["head_rounds"], 2)
            self.assertEqual(d_e1.options["handoff_item_index"], hist_16.ends[1])
            self.assertEqual(d_e1.options["segment_start_item"], hist_16.start)
            self.assertEqual(d_e1.options["token_source"], "usage_delta")
            _assert_no_duplicate_or_orphan_calls(self, d_e1.request.items)
            e1_prefix = list(d_e1.request.items[: d_e1.options["handoff_item_index"] + 1])
            e1_head_prefix = list(d_e1.request.items[: d_e1.options["handoff_item_index"]])

            # Round 11 reuses E1 byte-identically; feed back E1 post-handoff usage
            prep11 = cm.prepare({"model": "actor", "input": items_11}, thread_id="t_ep")
            d11 = prep11.decision
            self.assertEqual(d11.options["epoch"], 1)
            self.assertEqual(d11.options["head_rounds"], 2)
            self.assertEqual(d11.options["handoff_item_index"], hist_16.ends[1])
            self.assertEqual(list(d11.request.items[: d11.options["handoff_item_index"] + 1]), e1_prefix)
            cm.observe_response_usage(thread_id="t_ep", prepared=prep11, input_tokens=29_500)

            # Round 12 matches E1 head-pinned prefix via usage_delta (since_last=2 < 4 so still E1)
            prep12 = cm.prepare({"model": "actor", "input": items_12}, thread_id="t_ep")
            self.assertEqual(prep12.decision.options["epoch"], 1)
            self.assertEqual(prep12.decision.options["token_source"], "usage_delta")
            self.assertEqual(prep12.decision.options["head_rounds"], 2)

            # Round 16 triggers E2 (since_last=6 >= 4, cutoff=12) via usage_delta with zero head drift!
            prep16 = cm.prepare({"model": "actor", "input": items_16}, thread_id="t_ep")
            d_e2 = prep16.decision
            self.assertTrue(d_e2.truncated)
            self.assertEqual(d_e2.options["epoch"], 2)
            self.assertEqual(d_e2.options["cutoff"], 12)
            self.assertEqual(d_e2.options["head_rounds"], 2)
            self.assertEqual(d_e2.options["handoff_item_index"], hist_16.ends[1])
            self.assertEqual(d_e2.options["token_source"], "usage_delta")
            self.assertEqual(
                list(d_e2.request.items[: d_e2.options["handoff_item_index"]]),
                e1_head_prefix,
            )
            _assert_no_duplicate_or_orphan_calls(self, d_e2.request.items)

            # Persisted epoch_schedule stores latched head_rounds and head_digest on both epochs
            schedule = Checkpoints(Path(directory) / d_e2.options["scope"]).read("epoch_schedule")
            self.assertEqual(len(schedule["epochs"]), 2)
            for ep_entry in schedule["epochs"]:
                self.assertEqual(ep_entry["head_rounds"], 2)
                self.assertEqual(ep_entry["head_digest"], hist_16.digests[1])

    def test_malformed_epoch_schedule_entries_rejected_safely_without_index_error(self) -> None:
        items_10 = _build_head_crop_episode(
            10,
            boundary_rounds=(6,),
            filler_chars=400,
            head_filler_chars=100,
        )
        hist_10 = _split_rounds_hwm(items_10)

        malformed_cases = (
            (
                "bool_head_rounds",
                {
                    "epoch": 1,
                    "triggered_at_round": 10,
                    "cutoff_round": 6,
                    "cutoff_digest": hist_10.digests[5],
                    "boundary_kind": "release",
                    "head_rounds": True,
                    "head_digest": hist_10.digests[0],
                },
            ),
            (
                "head_rounds_eq_cutoff",
                {
                    "epoch": 1,
                    "triggered_at_round": 10,
                    "cutoff_round": 6,
                    "cutoff_digest": hist_10.digests[5],
                    "boundary_kind": "release",
                    "head_rounds": 6,
                    "head_digest": hist_10.digests[5],
                },
            ),
            (
                "head_rounds_gt_len_digests",
                {
                    "epoch": 1,
                    "triggered_at_round": 10,
                    "cutoff_round": 6,
                    "cutoff_digest": hist_10.digests[5],
                    "boundary_kind": "release",
                    "head_rounds": 99,
                    "head_digest": "bogus",
                },
            ),
            (
                "cutoff_out_of_range_with_head_rounds",
                {
                    "epoch": 1,
                    "triggered_at_round": 100,
                    "cutoff_round": 99,
                    "cutoff_digest": "bogus",
                    "boundary_kind": "release",
                    "head_rounds": 2,
                    "head_digest": hist_10.digests[1],
                },
            ),
            (
                "mismatched_head_digest",
                {
                    "epoch": 1,
                    "triggered_at_round": 10,
                    "cutoff_round": 6,
                    "cutoff_digest": hist_10.digests[5],
                    "boundary_kind": "release",
                    "head_rounds": 2,
                    "head_digest": "0" * 64,
                },
            ),
            (
                "head_rounds_zero_with_nonempty_head_digest",
                {
                    "epoch": 1,
                    "triggered_at_round": 10,
                    "cutoff_round": 6,
                    "cutoff_digest": hist_10.digests[5],
                    "boundary_kind": "release",
                    "head_rounds": 0,
                    "head_digest": hist_10.digests[1],
                },
            ),
            (
                "negative_head_rounds",
                {
                    "epoch": 1,
                    "triggered_at_round": 10,
                    "cutoff_round": 6,
                    "cutoff_digest": hist_10.digests[5],
                    "boundary_kind": "release",
                    "head_rounds": -1,
                    "head_digest": hist_10.digests[1],
                },
            ),
        )

        for label, bad_entry in malformed_cases:
            with self.subTest(case=label), TemporaryDirectory() as directory:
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
                    pin_head_until_tool="crop_zoom",
                    pin_head_max_rounds=2,
                    pin_head_max_tokens=10_000,
                )
                req = ContextRequest({"model": "actor", "input": items_10}, thread_id="t_bad")
                scope = digest((policy.version, policy.options, req.thread_id, req.items[: hist_10.start]))
                Checkpoints(Path(directory) / scope).save("epoch_schedule", {"epochs": [bad_entry]})

                dec = policy.select(req)
                self.assertFalse(dec.truncated)
                self.assertEqual(dec.options["epoch"], 0)
                self.assertNotIn("head_rounds", dec.options)


class TestHeadPinIdempotency(unittest.TestCase):
    def _run_idempotency_suite(
        self,
        *,
        pin_head_max_tokens: int,
        expect_head_rounds: int,
    ) -> None:
        items_14 = _build_head_crop_episode(
            14,
            boundary_rounds=(8,),
            filler_chars=4_000,
            head_filler_chars=100,
        )
        hist_14 = _split_rounds_hwm(items_14)
        items_13 = items_14[: hist_14.ends[12]]
        items_15 = [
            *items_14,
            *_move_round(15, snapshot_id="s15", filler="x" * 200),
        ]

        common_opts = dict(
            mode="structured_facts",
            trigger_policy="high_water_mark",
            soft_input_tokens=170_000,
            hard_input_tokens=210_000,
            soft_images=96,
            hard_images=128,
            keep_recent=4,
            min_rounds_between_handoffs=6,
            pin_head_until_tool="crop_zoom",
            pin_head_max_rounds=2,
            pin_head_max_tokens=pin_head_max_tokens,
        )

        # 1. Sequential same-round retry before & after observe_response_usage + next round reuse
        with TemporaryDirectory() as directory:
            policy = create_context_policy("memory", domain_adapter=ManipulationMemoryAdapter(), directory=directory, **common_opts)
            cm = ContextManager(policy)
            prep13 = cm.prepare({"model": "actor", "input": items_13}, thread_id="t_idem")
            cm.observe_response_usage(thread_id="t_idem", prepared=prep13, input_tokens=169_500)

            req14 = ContextRequest({"model": "actor", "input": items_14}, thread_id="t_idem")
            d_first = policy.select(req14)
            d_retry = policy.select(req14)
            self.assertEqual(d_first, d_retry)
            self.assertTrue(d_first.truncated)
            self.assertEqual(d_first.options["token_source"], "usage_delta")
            self.assertEqual(d_first.options["cutoff"], 8)
            self.assertEqual(d_first.options["segment_start_item"], hist_14.start)
            if expect_head_rounds > 0:
                self.assertEqual(d_first.options["head_rounds"], expect_head_rounds)
                self.assertEqual(d_first.options["handoff_item_index"], hist_14.ends[expect_head_rounds - 1])
            else:
                self.assertNotIn("head_rounds", d_first.options)
                self.assertNotIn("handoff_item_index", d_first.options)

            # Retry remains identical even after observing post-handoff usage
            policy.observe_response_usage(
                thread_id="t_idem",
                effective_items=d_first.request.items,
                input_tokens=42_000,
            )
            d_retry_after_usage = policy.select(req14)
            self.assertEqual(d_retry_after_usage, d_first)

            # Subsequent round (count + 1) reuses latched head_rounds symmetrically
            d_next = policy.select(ContextRequest({"model": "actor", "input": items_15}, thread_id="t_idem"))
            self.assertTrue(d_next.truncated)
            self.assertEqual(d_next.options["epoch"], 1)
            if expect_head_rounds > 0:
                self.assertEqual(d_next.options["head_rounds"], expect_head_rounds)
                self.assertEqual(d_next.options["handoff_item_index"], hist_14.ends[expect_head_rounds - 1])
            else:
                self.assertNotIn("head_rounds", d_next.options)
                self.assertNotIn("handoff_item_index", d_next.options)

        # 2. Concurrent ThreadPoolExecutor(2) stress test (both threads get full identical ContextDecision)
        for _ in range(10):
            with TemporaryDirectory() as directory:
                policy = create_context_policy("memory", domain_adapter=ManipulationMemoryAdapter(), directory=directory, **common_opts)
                cm = ContextManager(policy)
                prep13 = cm.prepare({"model": "actor", "input": items_13}, thread_id="t_idem")
                cm.observe_response_usage(thread_id="t_idem", prepared=prep13, input_tokens=169_500)

                req14 = ContextRequest({"model": "actor", "input": items_14}, thread_id="t_idem")
                barrier = Barrier(2)

                def _run_select(
                    _: int,
                    _barrier=barrier,
                    _policy=policy,
                    _req14=req14,
                ):
                    _barrier.wait()
                    return _policy.select(_req14)

                with ThreadPoolExecutor(2) as pool:
                    d1, d2 = list(pool.map(_run_select, (0, 1)))

                self.assertEqual(d1, d2)
                if expect_head_rounds > 0:
                    self.assertEqual(d1.options["head_rounds"], expect_head_rounds)
                    self.assertEqual(d1.options["handoff_item_index"], hist_14.ends[expect_head_rounds - 1])
                else:
                    self.assertNotIn("head_rounds", d1.options)
                    self.assertNotIn("handoff_item_index", d1.options)

    def test_idempotency_with_head_rounds_two(self) -> None:
        self._run_idempotency_suite(pin_head_max_tokens=10_000, expect_head_rounds=2)

    def test_idempotency_with_budget_shrunk_latched_head_rounds_zero(self) -> None:
        # Budget of 10 tokens forces _resolve_head_rounds -> 0 (budget-shrunk latch)
        self._run_idempotency_suite(pin_head_max_tokens=10, expect_head_rounds=0)


class TestKeyframesV2PinnedDedup(unittest.TestCase):
    @staticmethod
    def _extract_rounds(round_lists: list[list[dict]]):
        return [extract_round(r_items, idx) for idx, r_items in enumerate(round_lists, 1)]

    def test_capture_scene_only_in_r1_absent_from_slot1_and_slot3(self) -> None:
        ev = self._extract_rounds([
            _capture_scene_round(1, snapshot_id="s1"),
            _crop_zoom_round(2, snapshot_id="s2"),
            _move_round(3, snapshot_id="s3"),
            _move_round(4, snapshot_id="s4"),
            _move_round(5, snapshot_id="s5"),
            _move_round(6, snapshot_id="s6"),
        ])
        pinned = {kf.dedup_key for e in ev[:2] for kf in e.keyframes}
        self.assertGreaterEqual(len(pinned), 3)

        # Control: without pinned_frame_keys, r1 (s1) IS present
        ctrl_labels, _ = keyframes_v2(
            ev, preserve_initial_frame=True, max_keyframes=10, max_milestone_keyframes=4
        )
        self.assertTrue(any(lbl["snapshot"] == "s1" for lbl in ctrl_labels))

        # With pinned_frame_keys: r1 absent from BOTH Slot 1 AND Slot 3 (latest_multiview)
        labels, _ = keyframes_v2(
            ev,
            preserve_initial_frame=True,
            max_keyframes=10,
            max_milestone_keyframes=4,
            pinned_frame_keys=pinned,
        )
        for lbl in labels:
            self.assertNotEqual(lbl["snapshot"], "s1")
            self.assertFalse(lbl["id"].startswith("r1."))
            self.assertFalse(lbl["id"].startswith("r2."))
        # Slot 4 cutoff state (s6) is preserved
        self.assertTrue(any(lbl["snapshot"] == "s6" for lbl in labels))

    def test_exploration_only_r3_to_cutoff_excludes_r1_from_slot4(self) -> None:
        # r3..r5 contain only exploratory tools -> latest_cutoff_state still points to r1!
        ev = self._extract_rounds([
            _capture_scene_round(1, snapshot_id="s1"),
            _crop_zoom_round(2, snapshot_id="s2"),
            _crop_zoom_round(3, snapshot_id="s3"),
            _locate_round(4, snapshot_id="s4"),
            _make_round(5, "read_skill", {"name": "rgb-grounding"}, {"call_ok": True, "text": "guide"}),
        ])
        pinned = {kf.dedup_key for e in ev[:2] for kf in e.keyframes}

        labels, _ = keyframes_v2(
            ev,
            preserve_initial_frame=True,
            max_keyframes=10,
            max_milestone_keyframes=4,
            pinned_frame_keys=pinned,
        )
        for lbl in labels:
            self.assertNotEqual(lbl["snapshot"], "s1")
            self.assertFalse(lbl["id"].startswith("r1."))
            self.assertFalse(lbl["id"].startswith("r2."))
        # r4 locate (Slot 2) is kept
        self.assertTrue(any(lbl["id"] == "r4.1" for lbl in labels))

        # Boundary safety: when NO frames exist outside pinned r1..r2, slot4_unique is empty -> returns ([], [])
        ev_empty_tail = self._extract_rounds([
            _capture_scene_round(1, snapshot_id="s1"),
            _crop_zoom_round(2, snapshot_id="s2"),
            _make_round(3, "read_skill", {"name": "rgb-grounding"}, {"call_ok": True, "text": "guide"}),
        ])
        pinned_empty = {kf.dedup_key for e in ev_empty_tail[:2] for kf in e.keyframes}
        labels_empty, parts_empty = keyframes_v2(
            ev_empty_tail,
            preserve_initial_frame=True,
            max_keyframes=10,
            max_milestone_keyframes=4,
            pinned_frame_keys=pinned_empty,
        )
        self.assertEqual(labels_empty, [])
        self.assertEqual(parts_empty, [])

    def test_r2_locate_absent_from_slot2_when_pinned(self) -> None:
        ev = self._extract_rounds([
            _capture_scene_round(1, snapshot_id="s1"),
            _locate_round(2, snapshot_id="s2_loc"),
            _move_round(3, snapshot_id="s3"),
            _move_round(4, snapshot_id="s4"),
        ])
        pinned = {kf.dedup_key for e in ev[:2] for kf in e.keyframes}

        ctrl_labels, _ = keyframes_v2(ev, preserve_initial_frame=True, max_keyframes=10)
        self.assertTrue(any(lbl["id"] == "r2.1" for lbl in ctrl_labels))

        labels, _ = keyframes_v2(
            ev,
            preserve_initial_frame=True,
            max_keyframes=10,
            pinned_frame_keys=pinned,
        )
        self.assertFalse(any(lbl["id"] == "r2.1" for lbl in labels))
        self.assertFalse(any(lbl["snapshot"] == "s1" for lbl in labels))
        self.assertTrue(any(lbl["snapshot"] == "s4" for lbl in labels))

    def test_r1_error_no_image_keeps_slot1_when_s1_arrives_in_r3(self) -> None:
        ev = self._extract_rounds([
            _make_round(1, "capture_scene", {}, {"call_ok": False, "error": "camera_busy"}, images=[]),
            _crop_zoom_round(2, snapshot_id="s_crop"),
            _capture_scene_round(3, snapshot_id="s1"),
            _move_round(4, snapshot_id="s2"),
            _move_round(5, snapshot_id="s3"),
        ])
        pinned = {kf.dedup_key for e in ev[:2] for kf in e.keyframes}

        labels, _ = keyframes_v2(
            ev,
            preserve_initial_frame=True,
            max_keyframes=10,
            max_milestone_keyframes=4,
            pinned_frame_keys=pinned,
        )
        # s1 arrived in r3 (unpinned) -> Slot 1 MUST keep it!
        self.assertTrue(any(lbl["snapshot"] == "s1" and lbl["id"] == "r3.1" for lbl in labels))
        self.assertFalse(any(lbl["id"] == "r2.1" for lbl in labels))

    def test_slot_m_excludes_r1_r2_frames(self) -> None:
        r2_grasp = _make_round(
            2,
            "grasp",
            {"arm": "arm"},
            {
                "call_ok": True,
                "snapshot_id": "s2_ms",
                "remaining_steps": 200,
                "state": {
                    "native_steps": 100,
                    "state_version": 2,
                    "arms": {"arm": {"control_pose": {"position": [0.1, 0.2, 0.7]}, "gripper": 0.45}},
                },
                "feedback": {
                    "action": "grasp",
                    "stop_reason": "gripper_settled",
                    "steps_executed": 4,
                    "arms": {"arm": {"opening_status": "stalled"}},
                },
                "image_cameras": ["agentview"],
            },
            images=[_img_part("s2_ms_grasp_2")],
        )
        ev = self._extract_rounds([
            _capture_scene_round(1, snapshot_id="s1"),
            r2_grasp,
            _move_round(3, snapshot_id="s3"),
            _release_round(4, snapshot_id="s4_ms"),
            _move_round(5, snapshot_id="s5"),
            _move_round(6, snapshot_id="s6"),
        ])
        pinned = {kf.dedup_key for e in ev[:2] for kf in e.keyframes}

        # Control: without pinned_frame_keys, both r2 and r4 milestones are included
        ctrl_labels, _ = keyframes_v2(
            ev, preserve_initial_frame=True, max_keyframes=10, max_milestone_keyframes=4
        )
        self.assertTrue(any(lbl["id"] == "r2.1" for lbl in ctrl_labels))
        self.assertTrue(any(lbl["id"] == "r4.1" for lbl in ctrl_labels))

        # With pinned_frame_keys: r2 milestone excluded from Slot M, r4 milestone kept
        labels, _ = keyframes_v2(
            ev,
            preserve_initial_frame=True,
            max_keyframes=10,
            max_milestone_keyframes=4,
            pinned_frame_keys=pinned,
        )
        self.assertFalse(any(lbl["id"].startswith("r1.") for lbl in labels))
        self.assertFalse(any(lbl["id"].startswith("r2.") for lbl in labels))
        self.assertTrue(any(lbl["id"] == "r4.1" for lbl in labels))
        self.assertTrue(any(lbl["snapshot"] == "s6" for lbl in labels))

    def test_select_keyframes_exact_kwargs_when_head_rounds_zero_and_forwards_when_positive(self) -> None:
        ev = self._extract_rounds([
            _capture_scene_round(1, snapshot_id="s1"),
            _crop_zoom_round(2, snapshot_id="s2"),
            _move_round(3, snapshot_id="s3"),
        ])
        expected_pinned = {kf.dedup_key for e in ev[:2] for kf in e.keyframes}

        with TemporaryDirectory() as directory:
            adapter = ManipulationMemoryAdapter()
            p_m2 = MemoryPolicy(
                directory=directory,
                domain_adapter=adapter,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                preserve_initial_frame=True,
                max_keyframes=6,
                max_milestone_keyframes=0,
            )
            p_legacy_flags = MemoryPolicy(
                directory=directory,
                domain_adapter=adapter,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                preserve_initial_frame=False,
                max_keyframes=None,
                max_milestone_keyframes=0,
                pin_head_max_rounds=2,
            )

            with patch.object(adapter, "select_keyframes", return_value=()) as mock_kf2:
                # head_rounds == 0 (default and explicit) -> empty pinned_frame_keys
                p_m2._select_keyframe_records(ev)
                mock_kf2.assert_called_once_with(
                    ev,
                    max_keyframes=6,
                    preserve_initial_frame=True,
                    max_milestone_keyframes=0,
                    pinned_frame_keys=frozenset(),
                    legacy=False,
                )
                mock_kf2.reset_mock()

                p_m2._select_keyframe_records(ev, head_rounds=0)
                mock_kf2.assert_called_once_with(
                    ev,
                    max_keyframes=6,
                    preserve_initial_frame=True,
                    max_milestone_keyframes=0,
                    pinned_frame_keys=frozenset(),
                    legacy=False,
                )
                mock_kf2.reset_mock()

                # head_rounds == 2 -> enters v2 selection even when preserve_initial_frame=False,
                # max_keyframes=None, max_milestone_keyframes=0, and forwards pinned_frame_keys
                p_legacy_flags._select_keyframe_records(ev, head_rounds=2)
                self.assertEqual(mock_kf2.call_count, 1)
                args, kwargs = mock_kf2.call_args
                self.assertEqual(args, (ev,))
                self.assertFalse(kwargs["legacy"])
                self.assertIn("pinned_frame_keys", kwargs)
                self.assertEqual(set(kwargs["pinned_frame_keys"]), expected_pinned)


class TestHeadPinPrivacyInvariant(unittest.TestCase):
    def test_private_reasoning_never_leaks_into_handoff_memory_text(self) -> None:
        items = _build_head_crop_episode(
            10,
            boundary_rounds=(6,),
            filler_chars=5_000,
            head_filler_chars=100,
            reasoning_prefix="SECRET_PRIVATE_REASONING_R",
        )
        hist = _split_rounds_hwm(items)

        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=8_000,
                hard_input_tokens=80_000,
                soft_images=40,
                hard_images=60,
                keep_recent=4,
                min_rounds_between_handoffs=4,
                pin_head_until_tool="crop_zoom",
                pin_head_max_rounds=2,
                pin_head_max_tokens=3_000,
            )
            dec = policy.select(ContextRequest({"model": "actor", "input": items}, thread_id="t_priv"))
            self.assertTrue(dec.truncated)
            self.assertEqual(dec.options["head_rounds"], 2)
            self.assertEqual(dec.options["cutoff"], 6)
            head_end = dec.options["handoff_item_index"]
            self.assertEqual(head_end, hist.ends[1])

            # Handoff memory message MUST NOT contain any private reasoning from r1..r10
            handoff_serialized = json.dumps(dec.request.items[head_end], ensure_ascii=False)
            for r in range(1, 11):
                self.assertNotIn(f"SECRET_PRIVATE_REASONING_R{r}", handoff_serialized)

            # Verbatim r1..r2 stays intact in items[:head_end]
            head_serialized = json.dumps(list(dec.request.items[:head_end]), ensure_ascii=False)
            self.assertIn("SECRET_PRIVATE_REASONING_R1", head_serialized)
            self.assertIn("SECRET_PRIVATE_REASONING_R2", head_serialized)

            # Dropped middle rounds r3..r6 are absent from the entire projected request
            full_serialized = json.dumps(list(dec.request.items), ensure_ascii=False)
            for r in range(3, 7):
                self.assertNotIn(f"SECRET_PRIVATE_REASONING_R{r}", full_serialized)


class TestAuditHardeningEdgeCases(unittest.TestCase):
    def test_kept_and_dropped_item_ids_partition_and_endgame_suppression(self) -> None:
        items = [
            *_build_head_crop_episode(
                11,
                boundary_rounds=(6,),
                filler_chars=5_000,
                head_filler_chars=100,
            ),
            *_move_round(12, snapshot_id="s12", remaining_steps=60, native_steps=240, filler="x" * 5_000),
        ]
        indexes = tuple(f"item_{i:04d}" for i in range(len(items)))

        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=8_000,
                hard_input_tokens=80_000,
                soft_images=40,
                hard_images=60,
                keep_recent=4,
                min_rounds_between_handoffs=4,
                min_remaining_steps_for_handoff=100,
                min_remaining_ratio_for_handoff=0.30,
                pin_head_until_tool="crop_zoom",
                pin_head_max_rounds=2,
                pin_head_max_tokens=3_000,
            )
            # Soft trigger suppressed in endgame -> unchanged, full kept_item_ids
            req = ContextRequest({"model": "actor", "input": items}, thread_id="t_eg")
            d_sup = policy.select(req)
            self.assertFalse(d_sup.truncated)
            self.assertEqual(d_sup.reason, "endgame_handoff_suppressed")
            self.assertEqual(d_sup.kept_item_ids, indexes)
            self.assertEqual(d_sup.dropped_item_ids, ())

        # Non-endgame trigger verifies exact kept/dropped partition around head_end..cut_end
        items_active = _build_head_crop_episode(
            12,
            boundary_rounds=(8,),
            filler_chars=5_000,
            head_filler_chars=100,
        )
        hist_a = _split_rounds_hwm(items_active)
        idx_a = tuple(f"item_{i:04d}" for i in range(len(items_active)))
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=8_000,
                hard_input_tokens=80_000,
                soft_images=40,
                hard_images=60,
                keep_recent=4,
                min_rounds_between_handoffs=4,
                pin_head_until_tool="crop_zoom",
                pin_head_max_rounds=2,
                pin_head_max_tokens=3_000,
            )
            d1 = policy.select(ContextRequest({"model": "actor", "input": items_active}, thread_id="t_part"))
            self.assertTrue(d1.truncated)
            head_end = hist_a.ends[1]
            cut_end = hist_a.ends[d1.options["cutoff"] - 1]
            self.assertEqual(d1.kept_item_ids, idx_a[:head_end] + idx_a[cut_end:])
            self.assertEqual(d1.dropped_item_ids, idx_a[head_end:cut_end])
            self.assertEqual(len(d1.kept_item_ids) + len(d1.dropped_item_ids), len(items_active))

            # Same-round retry and Epoch 1 endgame suppression keep identical head partition
            d1_retry = policy.select(ContextRequest({"model": "actor", "input": items_active}, thread_id="t_part"))
            self.assertEqual(d1, d1_retry)

    def test_resolve_head_rounds_parallel_r1_and_late_r3_crop_zoom(self) -> None:
        # Parallel capture_scene + crop_zoom in r1 -> resolves to 1
        items_par = [
            {"role": "user", "content": "task"},
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "r1"}]},
            {"type": "function_call", "name": "capture_scene", "arguments": "{}", "call_id": "c1a"},
            {"type": "function_call", "name": "crop_zoom", "arguments": "{}", "call_id": "c1b"},
            {"type": "function_call_output", "call_id": "c1a", "output": [{"type": "input_text", "text": json.dumps({"call_ok": True, "snapshot_id": "s1"})}]},
            {"type": "function_call_output", "call_id": "c1b", "output": [{"type": "input_text", "text": json.dumps({"call_ok": True, "snapshot_id": "s1"})}]},
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "r2"}]},
            {"type": "function_call", "name": "move", "arguments": "{}", "call_id": "c2"},
            {"type": "function_call_output", "call_id": "c2", "output": [{"type": "input_text", "text": json.dumps({"call_ok": True, "snapshot_id": "s2"})}]},
        ]
        cfg = MemoryOptions(
            mode="structured_facts",
            trigger_policy="high_water_mark",
            pin_head_until_tool="crop_zoom",
            pin_head_max_rounds=2,
            pin_head_max_tokens=10_000,
        )
        self.assertEqual(_resolve_head_rounds(items_par, _split_rounds_hwm(items_par), cfg), 1)

        # crop_zoom in r3 (beyond pin_head_max_rounds=2) -> falls back to r1 (1)
        items_r3 = [
            {"role": "user", "content": "task"},
            {"type": "function_call", "name": "capture_scene", "arguments": "{}", "call_id": "c1"},
            {"type": "function_call_output", "call_id": "c1", "output": [{"type": "input_text", "text": json.dumps({"call_ok": True, "snapshot_id": "s1"})}]},
            {"type": "function_call", "name": "move", "arguments": "{}", "call_id": "c2"},
            {"type": "function_call_output", "call_id": "c2", "output": [{"type": "input_text", "text": json.dumps({"call_ok": True, "snapshot_id": "s2"})}]},
            {"type": "function_call", "name": "crop_zoom", "arguments": "{}", "call_id": "c3"},
            {"type": "function_call_output", "call_id": "c3", "output": [{"type": "input_text", "text": json.dumps({"call_ok": True, "snapshot_id": "s2"})}]},
        ]
        self.assertEqual(_resolve_head_rounds(items_r3, _split_rounds_hwm(items_r3), cfg), 1)

    def test_keyframes_v2_small_cap_and_r3_project_on_s1_survives_dedup(self) -> None:
        r1 = extract_round(
            _make_round(
                1,
                "capture_scene",
                {},
                {"call_ok": True, "snapshot_id": "s1", "image_cameras": ["agentview"]},
                images=[_img_part("r1_s1_agentview")],
            ),
            1,
        )
        r3 = extract_round(
            _make_round(
                3,
                "locate",
                {"method": "project", "snapshot_id": "s1", "points_xyz": [[0.1, 0.2, 0.8]]},
                {
                    "call_ok": True,
                    "method": "project",
                    "snapshot_id": "s1",
                    "image_cameras": ["project_agentview"],
                    "points_xyz": [[0.1, 0.2, 0.8]],
                    "projections": {
                        "agentview": [{"id": 1, "in_front": True, "in_bounds": True}],
                    },
                },
                images=[_img_part("r3_proj_s1_overlay")],
            ),
            3,
        )
        r4 = extract_round(
            _make_round(
                4,
                "move",
                {"arm": "arm"},
                {"call_ok": True, "snapshot_id": "s2", "image_cameras": ["agentview", "eye_in_hand"]},
                images=[_img_part("r4_s2_agentview"), _img_part("r4_s2_eye")],
            ),
            4,
        )
        pinned = {kf.dedup_key for kf in r1.keyframes}
        for cap in (1, 2, 3):
            labels, _ = keyframes_v2(
                [r1, r3, r4],
                preserve_initial_frame=True,
                max_keyframes=cap,
                max_milestone_keyframes=2,
                pinned_frame_keys=pinned,
            )
            self.assertEqual(len(labels), cap)
            self.assertTrue(all(lbl["id"] != "r1.1" for lbl in labels))
            if cap >= 2:
                # r3 locate(project, snapshot_id="s1") has distinct camera+sha256 and MUST survive!
                self.assertTrue(any(lbl["id"] == "r3.1" for lbl in labels))

    def test_budget_shrunk_zero_latches_across_epoch_1_to_epoch_2(self) -> None:
        items_10 = _build_head_crop_episode(
            10,
            boundary_rounds=(6,),
            filler_chars=5_000,
            head_filler_chars=4_000,
        )
        items_18 = _build_head_crop_episode(
            18,
            boundary_rounds=(6, 14),
            filler_chars=5_000,
            head_filler_chars=4_000,
        )
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=8_000,
                hard_input_tokens=40_000,
                soft_images=40,
                hard_images=60,
                keep_recent=4,
                min_rounds_between_handoffs=4,
                pin_head_until_tool="crop_zoom",
                pin_head_max_rounds=2,
                pin_head_max_tokens=100,  # Forces head_rounds=0 latch
            )
            d1 = policy.select(ContextRequest({"model": "actor", "input": items_10}, thread_id="t_z2"))
            self.assertTrue(d1.truncated)
            self.assertEqual(d1.options["epoch"], 1)
            self.assertNotIn("head_rounds", d1.options)

            d2 = policy.select(ContextRequest({"model": "actor", "input": items_18}, thread_id="t_z2"))
            self.assertTrue(d2.truncated)
            self.assertEqual(d2.options["epoch"], 2)
            self.assertNotIn("head_rounds", d2.options)
            self.assertNotIn("handoff_item_index", d2.options)


class TestDev30HeadCropYamlConfigs(unittest.TestCase):
    def test_all_three_m2_head_crop_yaml_configs_resolve_cleanly(self) -> None:
        protocol_path = REPO_ROOT / "configs" / "protocols" / "direct_rgb_compact_v2.yaml"
        protocol_raw = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))

        overrides = {
            "execution": {
                "context_policy": "memory",
                "working_state": False,
                "memory": {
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
                    "pin_head_until_tool": "crop_zoom",
                    "pin_head_max_tokens": 12_000,
                },
            }
        }
        targets = [
            ("libero", ["agentview", "eye_in_hand"]),
            ("robocasa", ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]),
            ("robotwin", ["head_camera", "left_camera", "right_camera"]),
        ]

        for benchmark, cameras in targets:
            with self.subTest(benchmark=benchmark):
                merged = merge_harness_dicts(protocol_raw, overrides)
                spec = HarnessSpec.model_validate(merged)
                resolved = resolve_harness(
                    spec,
                    benchmark={"name": benchmark, "cameras": cameras, "default_image_size": 320},
                    model={"name": "deepseek_official", "provider_profile": "passthrough.responses"},
                )
                self.assertEqual(resolved.execution.context_policy, "memory")
                self.assertFalse(resolved.execution.working_state)
                mem = resolved.execution.memory
                self.assertIsNotNone(mem)
                self.assertEqual(mem.mode, "structured_facts")
                self.assertEqual(mem.trigger_policy, "high_water_mark")
                self.assertEqual(mem.keep_recent, 8)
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
                self.assertEqual(mem.pin_head_until_tool, "crop_zoom")
                self.assertEqual(mem.pin_head_max_rounds, 0)
                self.assertEqual(mem.pin_head_max_tokens, 12_000)


class TestHardeningAdaptiveAndEmergency(unittest.TestCase):
    def test_adaptive_resolve_head_rounds_matrix(self) -> None:
        cfg = MemoryOptions(
            mode="structured_facts",
            trigger_policy="high_water_mark",
            pin_head_until_tool="crop_zoom",
            pin_head_max_rounds=0,
            pin_head_max_tokens=12_000,
        )

        # 1. r1=capture_scene -> r2=view_env_state -> r3=crop_zoom -> pins 3
        items_rc = [
            {"role": "user", "content": "Task"},
            *_capture_scene_round(1, snapshot_id="s1"),
            *_make_round(2, "view_env_state", {}, {"call_ok": True, "snapshot_id": "s1"}, images=[_img_part("v1")]),
            *_crop_zoom_round(3, snapshot_id="s1"),
            *_move_round(4, snapshot_id="s2"),
        ]
        self.assertEqual(_resolve_head_rounds(items_rc, _split_rounds_hwm(items_rc), cfg), 3)

        # 2. r1=read_skill -> r2=capture_scene -> r3=crop_zoom -> pins 3
        items_sk = [
            {"role": "user", "content": "Task"},
            *_make_round(1, "read_skill", {"name": "s"}, {"call_ok": True, "content": "skill"}),
            *_capture_scene_round(2, snapshot_id="s1"),
            *_crop_zoom_round(3, snapshot_id="s1"),
        ]
        self.assertEqual(_resolve_head_rounds(items_sk, _split_rounds_hwm(items_sk), cfg), 3)

        # 3. r1=read_skill -> r2=capture_scene -> r3=move -> brakes on move, falls back to r2 (not 0)
        items_sk_mv = [
            {"role": "user", "content": "Task"},
            *_make_round(1, "read_skill", {"name": "s"}, {"call_ok": True, "content": "skill"}),
            *_capture_scene_round(2, snapshot_id="s1"),
            *_move_round(3, snapshot_id="s2"),
            *_crop_zoom_round(4, snapshot_id="s2"),
        ]
        self.assertEqual(_resolve_head_rounds(items_sk_mv, _split_rounds_hwm(items_sk_mv), cfg), 2)

        # 4. Failed r2 crop_zoom (call_ok=False, 0 imgs) skipped; valid r3 crop_zoom picked!
        items_fail_cz = [
            {"role": "user", "content": "Task"},
            *_capture_scene_round(1, snapshot_id="s1"),
            *_make_round(2, "crop_zoom", {"box_xyxy": [0, 0, 0, 0]}, {"call_ok": False, "error": "invalid box"}),
            *_crop_zoom_round(3, snapshot_id="s1"),
            *_move_round(4, snapshot_id="s2"),
        ]
        self.assertEqual(_resolve_head_rounds(items_fail_cz, _split_rounds_hwm(items_fail_cz), cfg), 3)

        # 5. r1=view_env_state (0 imgs) -> r2=capture_scene (with imgs) -> r3=move -> prefers r2 (with imgs)
        items_0img = [
            {"role": "user", "content": "Task"},
            *_make_round(1, "view_env_state", {}, {"call_ok": True, "snapshot_id": "s1"}),
            *_capture_scene_round(2, snapshot_id="s1"),
            *_move_round(3, snapshot_id="s2"),
        ]
        self.assertEqual(_resolve_head_rounds(items_0img, _split_rounds_hwm(items_0img), cfg), 2)

        # 6. r1=capture_scene -> r2=move -> r3=crop_zoom -> brakes on r2 move, falls back to r1
        items_mv2 = [
            {"role": "user", "content": "Task"},
            *_capture_scene_round(1, snapshot_id="s1"),
            *_move_round(2, snapshot_id="s2"),
            *_crop_zoom_round(3, snapshot_id="s2"),
        ]
        self.assertEqual(_resolve_head_rounds(items_mv2, _split_rounds_hwm(items_mv2), cfg), 1)

        # 7. Pure exploratory loop beyond _ADAPTIVE_HEAD_SCAN_CAP (8) does not scan past 8
        items_cap = [{"role": "user", "content": "Task"}, *_capture_scene_round(1, snapshot_id="s1")]
        for r in range(2, 10):
            items_cap.extend(_make_round(r, "read_skill", {"name": f"sk{r}"}, {"call_ok": True}))
        items_cap.extend(_crop_zoom_round(10, snapshot_id="s1"))
        self.assertEqual(_resolve_head_rounds(items_cap, _split_rounds_hwm(items_cap), cfg), 1)

    def test_singular_header_wording_when_head_rounds_is_one(self) -> None:
        items = [
            {"role": "user", "content": "Task"},
            *_capture_scene_round(1, snapshot_id="s1", filler="h" * 100),
            *_move_round(2, snapshot_id="s2", filler="x" * 5_000),
            *_move_round(3, snapshot_id="s3", filler="x" * 5_000),
            *_move_round(4, snapshot_id="s4", filler="x" * 5_000),
            *_release_round(5, snapshot_id="s5", filler="x" * 5_000),
            *_move_round(6, snapshot_id="s6", filler="x" * 5_000),
            *_move_round(7, snapshot_id="s7", filler="x" * 5_000),
            *_move_round(8, snapshot_id="s8", filler="x" * 5_000),
            *_move_round(9, snapshot_id="s9", filler="x" * 5_000),
        ]
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=8_000,
                hard_input_tokens=80_000,
                soft_images=40,
                hard_images=60,
                keep_recent=4,
                min_rounds_between_handoffs=4,
                pin_head_until_tool="crop_zoom",
                pin_head_max_rounds=0,
                pin_head_max_tokens=3_000,
            )
            dec = policy.select(ContextRequest({"model": "actor", "input": items}, thread_id="t_sing"))
            self.assertTrue(dec.truncated)
            self.assertEqual(dec.options["head_rounds"], 1)
            ho_text = dec.request.items[dec.options["handoff_item_index"]]["content"][0]["text"]
            self.assertIn("round 1 also preserved verbatim above", ho_text)
            self.assertNotIn("rounds 1..1", ho_text)

    def test_keyframes_v2_chronological_order_across_crossing_slots(self) -> None:
        # r1=capture_scene (Slot 1), r2=locate project (Slot 2), r4=release milestone (Slot M),
        # r6=multiview capture_scene (Slot 3), r8=cutoff move (Slot 4)
        # Note r2 (Slot 2) < r4 (Slot M) < r6 (Slot 3) < r8 (Slot 4) — old slot concat emitted [r1, r4, r2, r6, r8]!
        r1 = extract_round(_capture_scene_round(1, snapshot_id="s1"), 1)
        r2 = extract_round(
            _make_round(
                2,
                "locate",
                {"method": "project", "snapshot_id": "s1", "points_xyz": [[0.1, 0.2, 0.7]]},
                {
                    "call_ok": True,
                    "method": "project",
                    "snapshot_id": "s1",
                    "image_cameras": ["project_agentview"],
                    "points_xyz": [[0.1, 0.2, 0.7]],
                    "projections": {"agentview": [{"id": 1, "in_front": True, "in_bounds": True}]},
                },
                images=[_img_part("r2_proj")],
            ),
            2,
        )
        r3 = extract_round(
            _make_round(
                3,
                "grasp",
                {"arm": "arm"},
                {
                    "call_ok": True,
                    "snapshot_id": "s3",
                    "state": {"native_steps": 30, "state_version": 3, "arms": {"arm": {"gripper": 0.45}}},
                    "feedback": {
                        "action": "grasp",
                        "stop_reason": "gripper_settled",
                        "arms": {"arm": {"opening_status": "stalled"}},
                    },
                    "image_cameras": ["agentview"],
                },
                images=[_img_part("r3_grasp")],
            ),
            3,
        )
        r4 = extract_round(_release_round(4, snapshot_id="s4"), 4)
        r6 = extract_round(_capture_scene_round(6, snapshot_id="s6"), 6)
        r8 = extract_round(_move_round(8, snapshot_id="s8"), 8)
        labels, _ = keyframes_v2([r1, r2, r3, r4, r6, r8], preserve_initial_frame=True, max_keyframes=10, max_milestone_keyframes=4)
        rounds = [int(lbl["id"].split(".")[0][1:]) for lbl in labels]
        self.assertEqual(rounds, sorted(rounds))
        self.assertIn(2, rounds)
        self.assertIn(4, rounds)
        self.assertLess(rounds.index(2), rounds.index(4))

    def test_section5_skips_pinned_head_notes_and_extract_clears_pre_nudge_refusal(self) -> None:
        # M3: r1/r2 have measured-fact assistant notes -> skipped when skip_note_rounds=range(1, 3)
        r1_items = [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Initial table z=0.512m confirmed at 320x320."}]},
            *_capture_scene_round(1, snapshot_id="s1"),
        ]
        r2_items = [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Zoom confirms handle x=0.140m y=-0.020m."}]},
            *_crop_zoom_round(2, snapshot_id="s1"),
        ]
        r4_items = [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Offset bias is 0.008m toward +y on approach."}]},
            *_move_round(4, snapshot_id="s4"),
        ]
        prefix = [extract_round(r1_items, 1), extract_round(r2_items, 2), extract_round(r4_items, 4)]
        text_all, _ = render_structured_facts(prefix)
        text_skip, _ = render_structured_facts(prefix, skip_note_rounds=range(1, 3))
        self.assertIn("Initial table z=0.512m", text_all)
        self.assertNotIn("Initial table z=0.512m", text_skip)
        self.assertNotIn("Zoom confirms handle x=0.140m", text_skip)
        self.assertIn("Offset bias is 0.008m", text_skip)

        # M4: pre-nudge long refusal cleared; post-nudge real note preserved cleanly
        nudge_round = [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "REFUSAL_SHOULD_BE_DROPPED " + ("z" * 400)}]},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": CONTINUATION_NUDGE_PREFIX + " Continue."}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "REAL_POST_NUDGE_NOTE x=0.22m"}]},
            *_move_round(5, snapshot_id="s5"),
        ]
        ev5 = extract_round(nudge_round, 5)
        self.assertIsNotNone(ev5.assistant_note)
        self.assertIn("REAL_POST_NUDGE_NOTE", ev5.assistant_note)
        self.assertNotIn("REFUSAL_SHOULD_BE_DROPPED", ev5.assistant_note)

    def test_same_trigger_round_distinguishes_continuation_nudge_from_retry(self) -> None:
        items = _build_head_crop_episode(10, boundary_rounds=(6,), filler_chars=4_000, head_filler_chars=100)
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=8_000,
                hard_input_tokens=80_000,
                soft_images=40,
                hard_images=60,
                keep_recent=4,
                min_rounds_between_handoffs=4,
                pin_head_until_tool="crop_zoom",
                pin_head_max_rounds=0,
                pin_head_max_tokens=3_000,
            )
            d1 = policy.select(ContextRequest({"model": "actor", "input": items}, thread_id="t_nudge"))
            self.assertTrue(d1.truncated)
            self.assertEqual(d1.options["epoch"], 1)
            # True retry (identical items) -> bit-identical decision
            d1_retry = policy.select(ContextRequest({"model": "actor", "input": items}, thread_id="t_nudge"))
            self.assertEqual(d1, d1_retry)

            # Observe real response usage for E1 trigger exchange, then append text-only + continuation nudge
            policy.observe_response_usage(thread_id="t_nudge", effective_items=d1.request.items, input_tokens=9_500)
            items_nudged = [
                *items,
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "I think I am done."}]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": CONTINUATION_NUDGE_PREFIX + " Continue."}]},
            ]
            d_nudge = policy.select(ContextRequest({"model": "actor", "input": items_nudged}, thread_id="t_nudge"))
            self.assertTrue(d_nudge.truncated)
            self.assertEqual(d_nudge.options["epoch"], 1)
            # Must NOT fall into same_trigger_round stale-retry telemetry; should reflect live usage_delta
            self.assertEqual(d_nudge.options["token_source"], "usage_delta")
            self.assertGreater(d_nudge.options["projected_tokens_before"], 9_500)

    def test_emergency_ceiling_relaxes_cooldown_to_two_rounds(self) -> None:
        # Build E1 at r12 (satisfies min_rounds_between_handoffs=12), then 2 massive endgame rounds (r13..r14)
        # exceeding emergency ceiling (20k + 2.5k = 22.5k) -> E2 fires despite cooldown=12 and rem=8 <= 30!
        items_12 = _build_head_crop_episode(12, boundary_rounds=(8,), filler_chars=4_000, head_filler_chars=100)
        items_14 = [
            *items_12,
            *_move_round(13, snapshot_id="s13", filler="m" * 40_000, remaining_steps=10, native_steps=290),
            *_move_round(14, snapshot_id="s14", filler="m" * 40_000, remaining_steps=8, native_steps=292),
        ]
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=8_000,
                hard_input_tokens=20_000,
                soft_images=40,
                hard_images=60,
                keep_recent=2,
                min_rounds_between_handoffs=12,
                min_remaining_steps_for_handoff=100,
                min_remaining_ratio_for_handoff=0.30,
                pin_head_until_tool="crop_zoom",
                pin_head_max_rounds=0,
                pin_head_max_tokens=3_000,
            )
            d1 = policy.select(ContextRequest({"model": "actor", "input": items_12}, thread_id="t_em"))
            self.assertTrue(d1.truncated)
            self.assertEqual(d1.options["epoch"], 1)
            self.assertNotIn("emergency_override", d1.options)

            d2 = policy.select(ContextRequest({"model": "actor", "input": items_14}, thread_id="t_em"))
            self.assertTrue(d2.truncated)
            self.assertEqual(d2.options["epoch"], 2)
            self.assertTrue(d2.options.get("emergency_override"))
            self.assertEqual(policy.select(ContextRequest({"model": "actor", "input": items_14}, thread_id="t_em")), d2)

            # Next round (count + 1) in E2 MUST NOT leak emergency_override
            items_15 = [*items_14, *_move_round(15, snapshot_id="s15", filler="x" * 200, remaining_steps=7, native_steps=293)]
            d3 = policy.select(ContextRequest({"model": "actor", "input": items_15}, thread_id="t_em"))
            self.assertEqual(d3.options["epoch"], 2)
            self.assertNotIn("emergency_override", d3.options)

    def test_audit_fixes_budget_trim_intra_call_order_and_nudge_silent_round(self) -> None:
        # Finding 2a: token-budget trim skips non-scene r1 (read_skill) when r2+r3 exceed budget -> returns 0, NOT 1
        items_sk_big = [
            {"role": "user", "content": "Task"},
            *_make_round(1, "read_skill", {"name": "s"}, {"call_ok": True, "text": "a" * 400}),
            *_capture_scene_round(2, snapshot_id="s1", filler="b" * 16_000),
            *_crop_zoom_round(3, snapshot_id="s1", filler="c" * 4_000),
        ]
        cfg_trim = MemoryOptions(
            mode="structured_facts",
            trigger_policy="high_water_mark",
            pin_head_until_tool="crop_zoom",
            pin_head_max_rounds=0,
            pin_head_max_tokens=2_000,
        )
        self.assertEqual(_resolve_head_rounds(items_sk_big, _split_rounds_hwm(items_sk_big), cfg_trim), 0)

        # Finding 2b: failed r2 crop_zoom skipped on token-budget trim -> falls back to r1 (capture_scene), NOT r2
        items_fail_trim = [
            {"role": "user", "content": "Task"},
            *_capture_scene_round(1, snapshot_id="s1", filler="h" * 100),
            *_make_round(2, "crop_zoom", {"box_xyxy": [0, 0, 0, 0]}, {"call_ok": False, "error": "invalid box"}),
            *_crop_zoom_round(3, snapshot_id="s1", filler="z" * 20_000),
        ]
        cfg_trim2 = MemoryOptions(
            mode="structured_facts",
            trigger_policy="high_water_mark",
            pin_head_until_tool="crop_zoom",
            pin_head_max_rounds=0,
            pin_head_max_tokens=4_000,
        )
        self.assertEqual(_resolve_head_rounds(items_fail_trim, _split_rounds_hwm(items_fail_trim), cfg_trim2), 1)

        # Plain-text error crop_zoom and 0-image crop_zoom are skipped; mixed [crop_zoom, move] triggers physical brake
        items_plain_err = [
            {"role": "user", "content": "Task"},
            *_capture_scene_round(1, snapshot_id="s1"),
            {"type": "function_call", "name": "crop_zoom", "arguments": "{}", "call_id": "cz_plain"},
            {"type": "function_call_output", "call_id": "cz_plain", "output": [{"type": "input_text", "text": "Error: crop failed"}]},
            *_make_round(3, "crop_zoom", {"box_xyxy": [0, 0, 10, 10]}, {"call_ok": True, "snapshot_id": "s1"}),  # 0 imgs
            *_crop_zoom_round(4, snapshot_id="s1"),
        ]
        cfg_ad = MemoryOptions(
            mode="structured_facts",
            trigger_policy="high_water_mark",
            pin_head_until_tool="crop_zoom",
            pin_head_max_rounds=0,
            pin_head_max_tokens=12_000,
        )
        self.assertEqual(_resolve_head_rounds(items_plain_err, _split_rounds_hwm(items_plain_err), cfg_ad), 4)

        items_mixed_par = [
            {"role": "user", "content": "Task"},
            *_capture_scene_round(1, snapshot_id="s1"),
            {"type": "function_call", "name": "crop_zoom", "arguments": "{}", "call_id": "m1"},
            {"type": "function_call", "name": "move", "arguments": "{}", "call_id": "m2"},
            {"type": "function_call_output", "call_id": "m1", "output": [{"type": "input_text", "text": json.dumps({"call_ok": True})}, _img_part("cz_m")]},
            {"type": "function_call_output", "call_id": "m2", "output": [{"type": "input_text", "text": json.dumps({"call_ok": True})}]},
        ]
        self.assertEqual(_resolve_head_rounds(items_mixed_par, _split_rounds_hwm(items_mixed_par), cfg_ad), 1)

        # Finding 3: keyframes_v2 preserves _order_cutoff_frames [primary, wrist, other] within same tool call
        r1 = extract_round(_capture_scene_round(1, snapshot_id="s1"), 1)
        r4_rc = extract_round(
            _make_round(
                4,
                "move",
                {"arm": "arm"},
                {
                    "call_ok": True,
                    "snapshot_id": "s4",
                    "image_cameras": ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"],
                },
                images=[_img_part("rc_l"), _img_part("rc_r"), _img_part("rc_w")],
            ),
            4,
        )
        labels, _ = keyframes_v2([r1, r4_rc], preserve_initial_frame=True, max_keyframes=10)
        r4_cams = [lbl["camera"] for lbl in labels if lbl["id"] == "r4.1"]
        self.assertEqual(r4_cams, ["robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right"])

        # Finding 7 (M4 silent post-nudge): continuation nudge followed by silent tool call -> assistant_note is None
        silent_nudge = [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "LONG_REFUSAL_TEXT"}]},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": CONTINUATION_NUDGE_PREFIX}]},
            *_move_round(6, snapshot_id="s6"),
        ]
        self.assertIsNone(extract_round(silent_nudge, 6).assistant_note)

    def test_emergency_override_not_flagged_for_mid_endgame_and_works_on_images(self) -> None:
        # Finding 4: remaining_steps=50 (>30) with since_last >= normal_hard_cooldown -> normal at_hard, NOT emergency_override
        items_mid = [
            *_build_head_crop_episode(11, boundary_rounds=(7,), filler_chars=6_000, head_filler_chars=100),
            *_move_round(12, snapshot_id="s12", filler="m" * 40_000, remaining_steps=50, native_steps=250),
        ]
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=8_000,
                hard_input_tokens=20_000,
                soft_images=40,
                hard_images=60,
                keep_recent=4,
                min_rounds_between_handoffs=4,
                min_remaining_steps_for_handoff=100,
                min_remaining_ratio_for_handoff=0.30,
                pin_head_until_tool="crop_zoom",
                pin_head_max_rounds=0,
                pin_head_max_tokens=3_000,
            )
            d = policy.select(ContextRequest({"model": "actor", "input": items_mid}, thread_id="t_mid"))
            self.assertTrue(d.truncated)
            self.assertNotIn("emergency_override", d.options)

        # Finding 7: image-ceiling trigger overrides extreme endgame (remaining_steps=5 <= 30)
        items_img = [
            {"role": "user", "content": "Task"},
            *_capture_scene_round(1, snapshot_id="s1"),
            *_crop_zoom_round(2, snapshot_id="s1"),
        ]
        for r in range(3, 13):
            items_img.extend(
                _make_round(
                    r,
                    "move",
                    {"arm": "arm"},
                    {"call_ok": True, "snapshot_id": f"s{r}", "remaining_steps": 5, "state": {"native_steps": 295}},
                    images=[_img_part(f"r{r}_a"), _img_part(f"r{r}_b")],
                )
            )
        # 23 images total >= hard_images(12) + min(16, max(4, 12//8))=16 -> triggers image emergency ceiling!
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=170_000,
                hard_input_tokens=210_000,
                soft_images=8,
                hard_images=12,
                keep_recent=4,
                min_rounds_between_handoffs=4,
                min_remaining_steps_for_handoff=100,
                min_remaining_ratio_for_handoff=0.30,
                pin_head_until_tool="crop_zoom",
                pin_head_max_rounds=0,
                pin_head_max_tokens=12_000,
            )
            d_img = policy.select(ContextRequest({"model": "actor", "input": items_img}, thread_id="t_img"))
            self.assertTrue(d_img.truncated)
            self.assertTrue(d_img.options.get("emergency_override"))


if __name__ == "__main__":
    unittest.main()
