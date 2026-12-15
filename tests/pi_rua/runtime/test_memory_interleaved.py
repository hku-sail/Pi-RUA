"""Unit tests for Route B native multimodal interleaved handoff cards (card_layout='interleaved_timeline')."""
from __future__ import annotations

import base64
import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pydantic import ValidationError

from pi_rua.core.resolver import resolve_harness
from pi_rua.core.spec import ExecutionPolicy, HarnessSpec, MemoryOptions
from pi_rua.embodied.manipulation.memory import (
    ManipulationMemoryAdapter,
    extract_round,
    keyframes_legacy,
    keyframes_v2,
    render_interleaved,
    render_structured_facts,
    select_keyframes_legacy,
    select_keyframes_v2,
)
from pi_rua.runtime.artifacts.assets import (
    RESOLVED_HARNESS_FILENAME,
    freeze_assets,
    load_and_verify_bundle,
)
from pi_rua.runtime.context.history import (
    ContextManager,
    ContextRequest,
    MemoryPolicyError,
    create_context_policy,
)
from pi_rua.runtime.context.memory.checkpoints import Checkpoints
from pi_rua.runtime.context.memory.contracts import KeyframeCandidate
from pi_rua.runtime.context.memory.evidence import compact
from pi_rua.runtime.context.memory.rounds import CALLS, OUTPUTS
from pi_rua.runtime.context.policies.memory import _split_rounds_hwm
from pi_rua.runtime.context.responses_items import text_part
from pi_rua.runtime.provider.conversions import responses_chat

_SHA256_HEX_RE = re.compile(r"\b[0-9a-f]{64}\b")


def _img_part(tag: str) -> dict:
    b64 = base64.b64encode(tag.encode("utf-8")).decode("ascii")
    return {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"}


def _assistant_msg(text: str) -> dict:
    return {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
    }


def _make_call_pair(
    round_idx: int,
    call_idx: int,
    tool: str,
    args: dict,
    payload: dict,
    *,
    images: list[dict] | None = None,
) -> list[dict]:
    cid = f"call_{round_idx}_{call_idx}"
    out_parts: list[dict] = list(images or [])
    out_parts.append({"type": "input_text", "text": json.dumps(payload)})
    return [
        {
            "type": "function_call",
            "name": f"mcp__pi_rua__{tool}",
            "arguments": json.dumps(args),
            "call_id": cid,
        },
        {"type": "function_call_output", "call_id": cid, "output": out_parts},
    ]


def _make_round(
    round_idx: int,
    tool: str,
    args: dict,
    payload: dict,
    *,
    images: list[dict] | None = None,
    assistant_text: str | None = None,
    reasoning_text: str | None = None,
) -> list[dict]:
    items: list[dict] = [
        {
            "type": "reasoning",
            "content": [{"type": "reasoning_text", "text": reasoning_text or f"r{round_idx}"}],
        }
    ]
    if assistant_text:
        items.append(_assistant_msg(assistant_text))
    items.extend(_make_call_pair(round_idx, 1, tool, args, payload, images=images))
    return items


def _capture_scene_round(
    round_idx: int,
    *,
    snapshot_id: str,
    cameras: tuple[str, ...] = ("head_camera", "left_camera"),
    native_steps: int = 0,
    remaining_steps: int = 240,
    state_version: int = 0,
    filler: str = "",
    assistant_text: str | None = None,
) -> list[dict]:
    payload: dict = {
        "call_ok": True,
        "snapshot_id": snapshot_id,
        "remaining_steps": remaining_steps,
        "state": {
            "native_steps": native_steps,
            "state_version": state_version,
            "arms": {"left": {"control_pose": {"position": [-0.21, 0.14, 0.92]}, "gripper": 0.99}},
        },
        "image_cameras": list(cameras),
    }
    if filler:
        payload["note"] = filler
    imgs = [_img_part(f"{snapshot_id}_r{round_idx}_{cam}") for cam in cameras]
    return _make_round(
        round_idx,
        "capture_scene",
        {},
        payload,
        images=imgs,
        assistant_text=assistant_text,
    )


def _crop_zoom_round(
    round_idx: int,
    *,
    snapshot_id: str,
    camera: str = "head_camera",
    filler: str = "",
    assistant_text: str | None = None,
) -> list[dict]:
    payload: dict = {
        "call_ok": True,
        "snapshot_id": snapshot_id,
        "image_cameras": [camera],
    }
    if filler:
        payload["note"] = filler
    return _make_round(
        round_idx,
        "crop_zoom",
        {"camera": camera, "bbox": [0.1, 0.1, 0.5, 0.5]},
        payload,
        images=[_img_part(f"{snapshot_id}_crop_{round_idx}")],
        assistant_text=assistant_text,
    )


def _locate_project_round(
    round_idx: int,
    *,
    snapshot_id: str,
    point_xyz: list[float] | None = None,
    camera: str = "project_head_camera",
    filler: str = "",
    assistant_text: str | None = None,
) -> list[dict]:
    pt = point_xyz or [0.169, 0.015, 0.764]
    payload: dict = {
        "call_ok": True,
        "method": "project",
        "snapshot_id": snapshot_id,
        "points_xyz": [pt],
        "projections": {
            "head_camera": [{"id": 1, "in_front": True, "in_bounds": True}],
        },
        "image_cameras": [camera],
    }
    if filler:
        payload["note"] = filler
    return _make_round(
        round_idx,
        "locate",
        {"method": "project", "snapshot_id": snapshot_id, "points_xyz": [pt]},
        payload,
        images=[_img_part(f"{snapshot_id}_proj_{round_idx}")],
        assistant_text=assistant_text,
    )


def _grasp_round(
    round_idx: int,
    *,
    snapshot_id: str,
    native_steps: int = 35,
    remaining_steps: int = 205,
    state_version: int = 5,
    with_image: bool = True,
    filler: str = "",
    assistant_text: str | None = None,
) -> list[dict]:
    payload: dict = {
        "call_ok": True,
        "snapshot_id": snapshot_id,
        "remaining_steps": remaining_steps,
        "state": {
            "native_steps": native_steps,
            "state_version": state_version,
            "arms": {"left": {"control_pose": {"position": [0.169, 0.015, 0.764]}, "gripper": 0.42}},
        },
        "feedback": {
            "action": "grasp",
            "stop_reason": "gripper_settled",
            "steps_executed": 5,
            "arms": {"left": {"opening_status": "stalled"}},
        },
        "image_cameras": ["head_camera"] if with_image else [],
    }
    if filler:
        payload["note"] = filler
    imgs = [_img_part(f"{snapshot_id}_grasp_{round_idx}")] if with_image else []
    return _make_round(
        round_idx,
        "grasp",
        {"arm": "left"},
        payload,
        images=imgs,
        assistant_text=assistant_text,
    )


def _release_round(
    round_idx: int,
    *,
    snapshot_id: str,
    native_steps: int = 70,
    remaining_steps: int = 170,
    state_version: int = 9,
    with_image: bool = True,
    filler: str = "",
    assistant_text: str | None = None,
) -> list[dict]:
    payload: dict = {
        "call_ok": True,
        "snapshot_id": snapshot_id,
        "remaining_steps": remaining_steps,
        "state": {
            "native_steps": native_steps,
            "state_version": state_version,
            "arms": {"left": {"control_pose": {"position": [0.18, 0.02, 0.78]}, "gripper": 0.99}},
        },
        "feedback": {
            "action": "release",
            "stop_reason": "gripper_settled",
            "steps_executed": 4,
            "arms": {"left": {"opening_status": "reached"}},
        },
        "image_cameras": ["head_camera"] if with_image else [],
    }
    if filler:
        payload["note"] = filler
    imgs = [_img_part(f"{snapshot_id}_release_{round_idx}")] if with_image else []
    return _make_round(
        round_idx,
        "release",
        {"arm": "left"},
        payload,
        images=imgs,
        assistant_text=assistant_text,
    )


def _move_round(
    round_idx: int,
    *,
    snapshot_id: str,
    cameras: tuple[str, ...] = ("head_camera",),
    native_steps: int = 50,
    remaining_steps: int = 190,
    state_version: int = 4,
    pos: list[float] | None = None,
    stalled: bool = False,
    filler: str = "",
    assistant_text: str | None = None,
) -> list[dict]:
    xyz = pos or [0.165, 0.018, 0.812]
    feedback: dict = (
        {
            "stop_reason": "stalled",
            "pose_reached": False,
            "position_error_m": 0.042,
            "hint": "joint_limit",
        }
        if stalled
        else {"stop_reason": "pose_reached", "pose_reached": True}
    )
    payload: dict = {
        "call_ok": True,
        "snapshot_id": snapshot_id,
        "remaining_steps": remaining_steps,
        "state": {
            "native_steps": native_steps,
            "state_version": state_version,
            "arms": {"left": {"control_pose": {"position": xyz}, "gripper": 0.42}},
        },
        "feedback": feedback,
        "image_cameras": list(cameras),
    }
    if filler:
        payload["note"] = filler
    imgs = [_img_part(f"{snapshot_id}_move_r{round_idx}_{cam}") for cam in cameras]
    return _make_round(
        round_idx,
        "move",
        {"arm": "left", "position": xyz},
        payload,
        images=imgs,
        assistant_text=assistant_text,
    )


def _assert_no_orphans(tc: unittest.TestCase, items: tuple[dict, ...] | list[dict]) -> None:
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


def _assert_strictly_alternating_content(tc: unittest.TestCase, content: list[dict]) -> None:
    tc.assertIsInstance(content, list)
    tc.assertGreaterEqual(len(content), 1)
    tc.assertEqual(content[0].get("type"), "input_text")
    prev_type: str | None = None
    for idx, part in enumerate(content):
        ptype = part.get("type")
        tc.assertIn(ptype, ("input_text", "input_image"), f"Unexpected part type at {idx}: {ptype}")
        if ptype == "input_text":
            txt = part.get("text", "")
            tc.assertIsInstance(txt, str)
            tc.assertTrue(txt.strip(), f"Empty input_text block at index {idx}")
            tc.assertNotEqual(prev_type, "input_text", f"Adjacent input_text blocks at index {idx}")
        else:
            tc.assertEqual(prev_type, "input_text", f"input_image at index {idx} not preceded by input_text")
        prev_type = ptype


class TestInterleavedMemoryOptions(unittest.TestCase):
    def test_default_card_layout_omitted_and_harness_sha256_invariant(self) -> None:
        facts_dump = MemoryOptions(mode="facts").model_dump()
        self.assertNotIn("card_layout", facts_dump)

        hwm_omitted = MemoryOptions(
            mode="structured_facts",
            trigger_policy="high_water_mark",
        ).model_dump()
        hwm_explicit = MemoryOptions(
            mode="structured_facts",
            trigger_policy="high_water_mark",
            card_layout="text_then_frames",
        ).model_dump()
        self.assertEqual(hwm_omitted, hwm_explicit)
        self.assertNotIn("card_layout", hwm_omitted)

        hwm_interleaved = MemoryOptions(
            mode="structured_facts",
            trigger_policy="high_water_mark",
            card_layout="interleaved_timeline",
        ).model_dump()
        self.assertEqual(hwm_interleaved["card_layout"], "interleaved_timeline")

        benchmark = {"name": "libero", "cameras": ["agentview"], "default_image_size": 320}
        model = {"name": "deepseek", "provider_profile": "passthrough.responses"}

        def _spec(mem: MemoryOptions) -> HarnessSpec:
            return HarnessSpec(
                name="interleaved_hash_test",
                skills={"enabled": False},
                mcp_tools={"locate": {"enabled": False}},
                execution=ExecutionPolicy(context_policy="memory", memory=mem),
            )

        spec_omitted = _spec(
            MemoryOptions(mode="structured_facts", trigger_policy="high_water_mark")
        )
        spec_explicit = _spec(
            MemoryOptions(
                mode="structured_facts",
                trigger_policy="high_water_mark",
                card_layout="text_then_frames",
            )
        )
        spec_interleaved = _spec(
            MemoryOptions(
                mode="structured_facts",
                trigger_policy="high_water_mark",
                card_layout="interleaved_timeline",
            )
        )

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            ws.mkdir()
            b_omitted = freeze_assets(
                resolve_harness(spec_omitted, benchmark=benchmark, model=model),
                workspace_root=ws,
                run_dir=root / "omitted",
            )
            b_explicit = freeze_assets(
                resolve_harness(spec_explicit, benchmark=benchmark, model=model),
                workspace_root=ws,
                run_dir=root / "explicit",
            )
            b_interleaved = freeze_assets(
                resolve_harness(spec_interleaved, benchmark=benchmark, model=model),
                workspace_root=ws,
                run_dir=root / "interleaved",
            )
            self.assertEqual(b_omitted.harness_sha256, b_explicit.harness_sha256)
            self.assertNotEqual(b_omitted.harness_sha256, b_interleaved.harness_sha256)

            reloaded = load_and_verify_bundle(root / "interleaved" / RESOLVED_HARNESS_FILENAME)
            self.assertEqual(
                reloaded.resolved.execution.memory.card_layout,
                "interleaved_timeline",
            )

    def test_interleaved_timeline_requires_structured_facts_mode(self) -> None:
        for bad_mode in ("facts", "notes", "summary"):
            with self.subTest(mode=bad_mode), self.assertRaises(ValidationError):
                MemoryOptions(
                    mode=bad_mode,  # type: ignore[arg-type]
                    card_layout="interleaved_timeline",
                )

        with self.assertRaises(ValidationError):
            MemoryOptions(
                mode="structured_facts",
                card_layout="invalid_layout",  # type: ignore[arg-type]
            )

        ok_fixed = MemoryOptions(
            mode="structured_facts",
            trigger_policy="fixed_round",
            card_layout="interleaved_timeline",
        )
        self.assertEqual(ok_fixed.card_layout, "interleaved_timeline")


class TestSelectKeyframesParity(unittest.TestCase):
    def _build_all_slots_evidence(self):
        rounds = [
            (1, _capture_scene_round(1, snapshot_id="s1", cameras=("head_camera", "left_camera"))),
            (2, _locate_project_round(2, snapshot_id="s1")),
            (3, _grasp_round(3, snapshot_id="s3", with_image=False)),
            (4, _capture_scene_round(4, snapshot_id="s4", cameras=("head_camera",), native_steps=40, state_version=4)),
            (5, _release_round(5, snapshot_id="s5", with_image=True)),
            (6, _capture_scene_round(6, snapshot_id="s6", cameras=("head_camera", "left_camera"), native_steps=80, state_version=6)),
            (8, _move_round(8, snapshot_id="s8", cameras=("head_camera", "left_camera"), native_steps=110, state_version=8)),
        ]
        return [extract_round(r_items, r_num) for r_num, r_items in rounds]

    def test_select_keyframes_v2_matches_keyframes_v2_and_tracks_slots_and_fallback(self) -> None:
        ev = self._build_all_slots_evidence()
        kwargs = dict(preserve_initial_frame=True, max_keyframes=10, max_milestone_keyframes=4)

        selected = select_keyframes_v2(ev, **kwargs)
        labels, parts = keyframes_v2(ev, **kwargs)

        self.assertTrue(all(isinstance(sf, KeyframeCandidate) for sf in selected))
        self.assertEqual([sf.label for sf in selected], labels)
        expected_parts = [
            p for sf in selected for p in (text_part(compact(sf.label)), sf.image_block)
        ]
        self.assertEqual(parts, expected_parts)
        self.assertEqual(parts[1::2], [sf.image_block for sf in selected])

        slots = {sf.slot for sf in selected}
        self.assertEqual(slots, {"initial", "locate", "milestone", "multiview", "cutoff"})

        by_id = {}
        for sf in selected:
            by_id.setdefault(sf.label["id"], []).append(sf)

        self.assertTrue(all(sf.slot == "initial" for sf in by_id["r1.1"]))
        self.assertEqual(by_id["r2.1"][0].slot, "locate")
        self.assertEqual(by_id["r4.1"][0].slot, "milestone")
        self.assertEqual(by_id["r4.1"][0].trigger_eid, "r3.1")
        self.assertEqual(by_id["r5.1"][0].slot, "milestone")
        self.assertIsNone(by_id["r5.1"][0].trigger_eid)
        self.assertTrue(all(sf.slot == "multiview" for sf in by_id["r6.1"]))
        self.assertTrue(all(sf.slot == "cutoff" for sf in by_id["r8.1"]))

        # Also check exact parity when pinned_frame_keys excludes r1
        pinned = {kf.dedup_key for kf in ev[0].keyframes}
        sel_pin = select_keyframes_v2(ev, pinned_frame_keys=pinned, **kwargs)
        lbl_pin, parts_pin = keyframes_v2(ev, pinned_frame_keys=pinned, **kwargs)
        self.assertEqual([sf.label for sf in sel_pin], lbl_pin)
        self.assertEqual(parts_pin[1::2], [sf.image_block for sf in sel_pin])
        self.assertFalse(any(sf.label["id"] == "r1.1" for sf in sel_pin))

    def test_select_keyframes_legacy_matches_keyframes(self) -> None:
        ev = self._build_all_slots_evidence()
        selected = select_keyframes_legacy(ev)
        labels, parts = keyframes_legacy(ev)

        self.assertTrue(all(isinstance(sf, KeyframeCandidate) for sf in selected))
        self.assertEqual([sf.label for sf in selected], labels)
        expected_parts = [
            p for sf in selected for p in (text_part(compact(sf.label)), sf.image_block)
        ]
        self.assertEqual(parts, expected_parts)
        self.assertEqual(parts[1::2], [sf.image_block for sf in selected])


class TestRenderInterleaved(unittest.TestCase):
    def _build_full_timeline_prefix(self):
        # r5 contains 3 calls so locate:project gets eid r5.3
        r5_items: list[dict] = [
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "r5"}]},
            *_make_call_pair(
                5,
                1,
                "read_skill",
                {"name": "motion_recovery"},
                {"call_ok": True, "skill": "motion_recovery", "content": "Retract cleanly."},
            ),
            *_make_call_pair(
                5,
                2,
                "crop_zoom",
                {"camera": "head_camera", "bbox": [0.1, 0.1, 0.4, 0.4]},
                {"call_ok": True, "snapshot_id": "s1", "image_cameras": ["head_camera"]},
                images=[_img_part("r5_crop")],
            ),
            *_make_call_pair(
                5,
                3,
                "locate",
                {"method": "project", "snapshot_id": "s1", "points_xyz": [[0.169, 0.015, 0.764]]},
                {
                    "call_ok": True,
                    "method": "project",
                    "snapshot_id": "s1",
                    "points_xyz": [[0.169, 0.015, 0.764]],
                    "projections": {"head_camera": [{"id": 1, "in_front": True, "in_bounds": True}]},
                    "image_cameras": ["project_head_camera"],
                },
                images=[_img_part("r5_3_project")],
            ),
        ]

        rounds = [
            (
                1,
                _capture_scene_round(
                    1,
                    snapshot_id="s1",
                    cameras=("head_camera", "left_camera"),
                    native_steps=0,
                    remaining_steps=260,
                    state_version=0,
                ),
            ),
            (5, r5_items),
            (
                6,
                _move_round(
                    6,
                    snapshot_id="s6",
                    native_steps=12,
                    remaining_steps=248,
                    state_version=2,
                    pos=[-0.120, 0.230, 0.910],
                    stalled=True,
                    assistant_text="Verified: grasp point lands on the handle center.",
                ),
            ),
            (
                10,
                _move_round(
                    10,
                    snapshot_id="s10",
                    native_steps=20,
                    remaining_steps=240,
                    state_version=3,
                    pos=[-0.120, 0.230, 0.910],
                    stalled=True,
                    assistant_text="Wrist limit hit under cabinet overhang; retracting to safe z=0.880m.",
                ),
            ),
            (
                15,
                _grasp_round(
                    15,
                    snapshot_id="s15",
                    native_steps=35,
                    remaining_steps=225,
                    state_version=5,
                    with_image=True,
                ),
            ),
            (
                16,
                _move_round(
                    16,
                    snapshot_id="s16",
                    native_steps=45,
                    remaining_steps=215,
                    state_version=6,
                    pos=[0.170, 0.020, 0.850],
                    stalled=False,
                    assistant_text="Grasp succeeded, handle held firmly in gripper.",
                ),
            ),
            (
                18,
                _release_round(
                    18,
                    snapshot_id="s18",
                    native_steps=70,
                    remaining_steps=190,
                    state_version=9,
                    with_image=False,
                ),
            ),
            (
                19,
                _capture_scene_round(
                    19,
                    snapshot_id="s19",
                    cameras=("head_camera",),
                    native_steps=70,
                    remaining_steps=190,
                    state_version=9,
                ),
            ),
            (
                22,
                _capture_scene_round(
                    22,
                    snapshot_id="s22",
                    cameras=("head_camera", "left_camera"),
                    native_steps=98,
                    remaining_steps=162,
                    state_version=14,
                ),
            ),
            (
                25,
                _move_round(
                    25,
                    snapshot_id="s25",
                    cameras=("head_camera", "left_camera"),
                    native_steps=142,
                    remaining_steps=118,
                    state_version=18,
                    pos=[0.165, 0.018, 0.812],
                    stalled=False,
                ),
            ),
        ]
        return [extract_round(r_items, r_num) for r_num, r_items in rounds]

    def test_full_trajectory_sections_captions_causal_order_and_legacy_untouched(self) -> None:
        prefix = self._build_full_timeline_prefix()
        selected = select_keyframes_v2(
            prefix,
            preserve_initial_frame=True,
            max_keyframes=10,
            max_milestone_keyframes=4,
        )
        segments, plain_text, cited = render_interleaved(prefix, selected)

        # 1. All four interleaved sections appear in order
        s1_idx = plain_text.index("[1. Robot State Snapshot]")
        s2_idx = plain_text.index("[2. Spatial Anchors")
        s3_idx = plain_text.index("[3. Failure / Taboo Ledger")
        s4_idx = plain_text.index("[4. Archived Key Timeline")
        self.assertLess(s1_idx, s2_idx)
        self.assertLess(s2_idx, s3_idx)
        self.assertLess(s3_idx, s4_idx)
        self.assertIn("motion_recovery", plain_text)
        self.assertTrue(cited)

        # 2. NO sha256 hex string leaks anywhere in plain_text or segments
        self.assertIsNone(_SHA256_HEX_RE.search(plain_text))
        for sf in selected:
            self.assertNotIn(sf.label["sha256"], plain_text)
        for seg in segments:
            if seg.get("kind") == "text":
                self.assertIsNone(_SHA256_HEX_RE.search(seg["text"]))
            elif seg.get("kind") == "frame":
                self.assertIsNone(_SHA256_HEX_RE.search(seg["caption"]))
                self.assertTrue(seg["caption"].startswith("  [Frame "))
                self.assertIn("role=", seg["caption"])

        # 3. Strict frame_index sequence == [0..N-1], 0 drops, 0 inversions
        frame_segs = [seg for seg in segments if seg.get("kind") == "frame"]
        self.assertEqual([seg["frame_index"] for seg in frame_segs], list(range(len(selected))))

        # 4. Causal placement inside Section 4 timeline:
        #    r5.3 locate frame precedes r6 locate note; r15.1 grasp frame precedes r16 grasp note
        timeline_text = plain_text[s4_idx:]
        self.assertLess(
            timeline_text.index("[Frame r5.3 |"),
            timeline_text.index("Verified: grasp point lands on the handle center."),
        )
        self.assertLess(
            timeline_text.index("[Frame r15.1 |"),
            timeline_text.index("Grasp succeeded, handle held firmly in gripper."),
        )

        # 5. Milestone fallback frame carries role=milestone(after r18.1)
        fallback_segs = [seg for seg in frame_segs if seg["label"]["id"] == "r19.1"]
        self.assertEqual(len(fallback_segs), 1)
        self.assertIn("role=milestone(after r18.1)", fallback_segs[0]["caption"])

        # 6. Legacy render_structured_facts(prefix) is completely unaffected
        legacy_text, _ = render_structured_facts(prefix)
        self.assertIn("[1. Robot State Snapshot]", legacy_text)
        self.assertIn("[2. Spatial Anchors", legacy_text)
        self.assertIn("[3. Physical Action Milestones", legacy_text)
        self.assertIn("[4. Failure / Taboo Ledger", legacy_text)
        self.assertIn("[5. Recent Archived Agent Notes", legacy_text)
        self.assertNotIn("[4. Archived Key Timeline", legacy_text)
        self.assertNotIn("[Frame ", legacy_text)

    def test_zero_frames_and_text_only_trajectory(self) -> None:
        prefix = self._build_full_timeline_prefix()
        segments, plain_text, _ = render_interleaved(prefix, [])
        self.assertEqual([s for s in segments if s.get("kind") == "frame"], [])
        self.assertGreaterEqual(len(segments), 1)
        self.assertIn("[1. Robot State Snapshot]", plain_text)
        self.assertIn("[4. Archived Key Timeline", plain_text)

        text_only_prefix = [
            extract_round(
                _make_round(
                    1,
                    "read_skill",
                    {"name": "grasp_guide"},
                    {"call_ok": True, "skill": "grasp_guide", "content": "Align gripper."},
                ),
                1,
            ),
            extract_round(
                _grasp_round(2, snapshot_id="s2", with_image=False),
                2,
            ),
        ]
        segs_txt, txt_plain, _ = render_interleaved(text_only_prefix, [])
        self.assertEqual([s for s in segs_txt if s.get("kind") == "frame"], [])
        self.assertIn("[1. Robot State Snapshot]", txt_plain)
        self.assertIn("[4. Archived Key Timeline", txt_plain)

    def test_unmatched_selected_frame_emitted_without_dropping(self) -> None:
        prefix = self._build_full_timeline_prefix()
        selected = select_keyframes_v2(
            prefix,
            preserve_initial_frame=True,
            max_keyframes=10,
            max_milestone_keyframes=4,
        )
        synthetic_sha = "a" * 64
        synthetic = KeyframeCandidate(
            round_index=99,
            frame_seq=0,
            call_seq=0,
            tool_name="capture_scene",
            camera="aux_camera",
            image_hash=synthetic_sha,
            image_block=_img_part("synthetic_unmatched_99"),
            label={
                "id": "r99.1",
                "snapshot": "s99",
                "step": 999,
                "camera": "aux_camera",
                "sha256": synthetic_sha,
            },
            slot="cutoff",
            trigger_eid=None,
        )
        with_unmatched = [*selected, synthetic]
        segments, plain_text, _ = render_interleaved(prefix, with_unmatched)

        frame_segs = [s for s in segments if s.get("kind") == "frame"]
        self.assertEqual(
            [s["frame_index"] for s in frame_segs],
            list(range(len(with_unmatched))),
        )
        self.assertEqual(frame_segs[-1]["label"]["id"], "r99.1")
        self.assertIn("[Frame r99.1 |", frame_segs[-1]["caption"])
        self.assertNotIn(synthetic_sha, plain_text)
        self.assertNotIn(synthetic_sha, frame_segs[-1]["caption"])


class TestMemoryPolicyInterleaved(unittest.TestCase):
    def _build_episode_items(
        self,
        n_rounds: int,
        *,
        boundary_rounds: tuple[int, ...] = (6,),
        filler_chars: int = 4_000,
        head_filler_chars: int = 100,
    ) -> list[dict]:
        items: list[dict] = [{"role": "user", "content": "Complete manipulation task."}]
        for r in range(1, n_rounds + 1):
            if r == 1:
                items.extend(
                    _capture_scene_round(
                        1,
                        snapshot_id="s1",
                        cameras=("head_camera", "left_camera"),
                        native_steps=0,
                        remaining_steps=260,
                        state_version=0,
                        filler="h" * head_filler_chars,
                        assistant_text="HEAD_NOTE_R1 initial table z=0.512m confirmed.",
                    )
                )
            elif r == 2:
                items.extend(
                    _crop_zoom_round(
                        2,
                        snapshot_id="s1",
                        filler="h" * head_filler_chars,
                        assistant_text="HEAD_NOTE_R2 zoom confirms handle x=0.140m.",
                    )
                )
            elif r == 3:
                items.extend(
                    _locate_project_round(
                        3,
                        snapshot_id="s1",
                        filler="x" * filler_chars,
                    )
                )
            elif r == 4:
                items.extend(
                    _grasp_round(
                        4,
                        snapshot_id="s4",
                        native_steps=20,
                        remaining_steps=240,
                        state_version=4,
                        with_image=True,
                        filler="x" * filler_chars,
                        assistant_text="POST_HEAD_LOCATE_NOTE verified handle center x=0.169m.",
                    )
                )
            elif r == 5:
                items.extend(
                    _move_round(
                        5,
                        snapshot_id="s5",
                        native_steps=30,
                        remaining_steps=230,
                        state_version=5,
                        stalled=False,
                        filler="x" * filler_chars,
                        assistant_text="POST_HEAD_GRASP_NOTE grasp succeeded, handle held firmly.",
                    )
                )
            elif r in boundary_rounds:
                items.extend(
                    _release_round(
                        r,
                        snapshot_id=f"s{r}",
                        native_steps=r * 10,
                        remaining_steps=max(120, 260 - r * 10),
                        state_version=r,
                        with_image=True,
                        filler="x" * filler_chars,
                    )
                )
            else:
                items.extend(
                    _move_round(
                        r,
                        snapshot_id=f"s{r}",
                        cameras=("head_camera", "left_camera") if r % 4 == 0 else ("head_camera",),
                        native_steps=r * 10,
                        remaining_steps=max(120, 260 - r * 10),
                        state_version=r,
                        stalled=(r % 3 == 0),
                        filler="x" * filler_chars,
                    )
                )
        return items

    def test_ablation_parity_alternating_content_and_disk_checkpoint_format(self) -> None:
        items = self._build_episode_items(10, boundary_rounds=(6,), filler_chars=4_000)
        common_opts = dict(
            mode="structured_facts",
            trigger_policy="high_water_mark",
            soft_input_tokens=8_000,
            hard_input_tokens=80_000,
            soft_images=40,
            hard_images=60,
            keep_recent=4,
            min_rounds_between_handoffs=4,
            preserve_initial_frame=True,
            max_keyframes=10,
            max_milestone_keyframes=4,
        )

        with TemporaryDirectory() as dir_legacy, TemporaryDirectory() as dir_inter:
            p_legacy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=dir_legacy,
                card_layout="text_then_frames",
                **common_opts,
            )
            p_inter = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=dir_inter,
                card_layout="interleaved_timeline",
                **common_opts,
            )

            d_legacy = p_legacy.select(ContextRequest({"model": "actor", "input": items}, thread_id="t_ab"))
            d_inter = p_inter.select(ContextRequest({"model": "actor", "input": items}, thread_id="t_ab"))

            self.assertTrue(d_legacy.truncated)
            self.assertTrue(d_inter.truncated)
            self.assertEqual(d_legacy.options["epoch"], d_inter.options["epoch"])
            self.assertEqual(d_legacy.options["cutoff"], d_inter.options["cutoff"])
            self.assertEqual(d_legacy.options["boundary_kind"], d_inter.options["boundary_kind"])
            _assert_no_orphans(self, d_legacy.request.items)
            _assert_no_orphans(self, d_inter.request.items)

            ho_legacy = d_legacy.request.items[d_legacy.options["segment_start_item"]]
            ho_inter = d_inter.request.items[d_inter.options["segment_start_item"]]

            # Exact same input_image parts in exact same order!
            imgs_legacy = [p for p in ho_legacy["content"] if p.get("type") == "input_image"]
            imgs_inter = [p for p in ho_inter["content"] if p.get("type") == "input_image"]
            self.assertGreaterEqual(len(imgs_inter), 3)
            self.assertEqual(imgs_inter, imgs_legacy)

            # Strictly alternating content, no adjacent/empty input_text, no sha256 leaked
            _assert_strictly_alternating_content(self, ho_inter["content"])
            for part in ho_inter["content"]:
                if part.get("type") == "input_text":
                    self.assertIsNone(_SHA256_HEX_RE.search(part["text"]))

            # Disk checkpoint JSON verification
            ckpt_inter_path = (
                Path(dir_inter) / d_inter.options["scope"] / f"{d_inter.options['checkpoint']}.json"
            )
            raw_inter = ckpt_inter_path.read_text(encoding="utf-8")
            self.assertNotIn("data:image/", raw_inter)
            for img in imgs_inter:
                b64_payload = img["image_url"].split(",", 1)[1]
                self.assertNotIn(b64_payload, raw_inter)
            ckpt_inter = json.loads(raw_inter)
            self.assertEqual(ckpt_inter.get("layout"), "interleaved_timeline")
            self.assertIsInstance(ckpt_inter.get("segments"), list)
            self.assertIsInstance(ckpt_inter.get("text"), str)
            self.assertIsInstance(ckpt_inter.get("frames"), list)
            self.assertEqual(len(ckpt_inter["frames"]), len(imgs_inter))

            ckpt_legacy = Checkpoints(Path(dir_legacy) / d_legacy.options["scope"]).read(
                d_legacy.options["checkpoint"]
            )
            self.assertIsInstance(ckpt_legacy, dict)
            self.assertNotIn("layout", ckpt_legacy)
            self.assertNotIn("segments", ckpt_legacy)

    def test_within_epoch_determinism_and_retry_idempotency(self) -> None:
        items_10 = self._build_episode_items(10, boundary_rounds=(6,), filler_chars=4_000)
        items_11 = [
            *items_10,
            *_move_round(11, snapshot_id="s11", native_steps=110, remaining_steps=150, state_version=11, filler="x" * 200),
        ]

        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                card_layout="interleaved_timeline",
                soft_input_tokens=8_000,
                hard_input_tokens=80_000,
                soft_images=40,
                hard_images=60,
                keep_recent=4,
                min_rounds_between_handoffs=4,
                preserve_initial_frame=True,
                max_keyframes=10,
                max_milestone_keyframes=4,
            )
            req10 = ContextRequest({"model": "actor", "input": items_10}, thread_id="t_det")
            d_first = policy.select(req10)
            d_retry = policy.select(req10)
            self.assertEqual(d_first, d_retry)
            self.assertTrue(d_first.truncated)
            self.assertEqual(d_first.options["epoch"], 1)

            d_next = policy.select(ContextRequest({"model": "actor", "input": items_11}, thread_id="t_det"))
            self.assertTrue(d_next.truncated)
            self.assertEqual(d_next.options["epoch"], 1)

            ho_idx = d_first.options["segment_start_item"]
            self.assertEqual(
                json.dumps(d_first.request.items[ho_idx], sort_keys=True, ensure_ascii=False),
                json.dumps(d_next.request.items[ho_idx], sort_keys=True, ensure_ascii=False),
            )

    def test_composition_with_m25_head_pin_across_epochs(self) -> None:
        items_16 = self._build_episode_items(
            16,
            boundary_rounds=(6, 12),
            filler_chars=1_200,
            head_filler_chars=100,
        )
        hist_16 = _split_rounds_hwm(items_16)
        items_9 = items_16[: hist_16.ends[8]]
        items_10 = items_16[: hist_16.ends[9]]
        items_11 = items_16[: hist_16.ends[10]]

        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                card_layout="interleaved_timeline",
                soft_input_tokens=30_000,
                hard_input_tokens=100_000,
                soft_images=96,
                hard_images=128,
                keep_recent=4,
                min_rounds_between_handoffs=4,
                preserve_initial_frame=True,
                max_keyframes=10,
                max_milestone_keyframes=4,
                pin_head_until_tool="crop_zoom",
                pin_head_max_rounds=2,
                pin_head_max_tokens=10_000,
            )
            cm = ContextManager(policy)

            prep9 = cm.prepare({"model": "actor", "input": items_9}, thread_id="t_hp")
            self.assertFalse(prep9.decision.truncated)
            cm.observe_response_usage(thread_id="t_hp", prepared=prep9, input_tokens=29_500)

            prep10 = cm.prepare({"model": "actor", "input": items_10}, thread_id="t_hp")
            d_e1 = prep10.decision
            self.assertTrue(d_e1.truncated)
            self.assertEqual(d_e1.options["epoch"], 1)
            self.assertEqual(d_e1.options["head_rounds"], 2)
            ho_idx = d_e1.options["handoff_item_index"]
            seg_start = d_e1.options["segment_start_item"]
            self.assertEqual(ho_idx, hist_16.ends[1])
            _assert_no_orphans(self, d_e1.request.items)

            ho_msg_e1 = d_e1.request.items[ho_idx]
            _assert_strictly_alternating_content(self, ho_msg_e1["content"])
            all_text_e1 = "\n".join(
                p["text"] for p in ho_msg_e1["content"] if p.get("type") == "input_text"
            )
            self.assertIn("rounds 1..2 also preserved verbatim above", all_text_e1)
            # Head notes r1..r2 skipped; post-head notes kept
            self.assertNotIn("HEAD_NOTE_R1", all_text_e1)
            self.assertNotIn("HEAD_NOTE_R2", all_text_e1)
            self.assertIn("POST_HEAD_GRASP_NOTE", all_text_e1)

            # Head frames r1..r2 NOT duplicated in handoff_msg
            head_items = d_e1.request.items[seg_start:ho_idx]
            head_ev = extract_round(head_items, 1)
            head_frame_keys = {kf.dedup_key for kf in head_ev.keyframes}
            head_img_urls = {kf.image_block["image_url"] for kf in head_ev.keyframes}

            ckpt_e1 = Checkpoints(Path(directory) / d_e1.options["scope"]).read(
                d_e1.options["checkpoint"]
            )
            kf_keys_e1 = {
                (lbl.get("snapshot"), lbl.get("camera"), lbl.get("sha256"))
                for lbl in ckpt_e1["frames"]
            }
            self.assertEqual(head_frame_keys & kf_keys_e1, set())
            ho_img_urls = {
                p["image_url"] for p in ho_msg_e1["content"] if p.get("type") == "input_image"
            }
            self.assertEqual(head_img_urls & ho_img_urls, set())

            e1_head_prefix_bytes = json.dumps(
                list(d_e1.request.items[:ho_idx]), sort_keys=True, ensure_ascii=False
            )

            # Advance to Epoch 2 and verify byte-identical head prefix
            prep11 = cm.prepare({"model": "actor", "input": items_11}, thread_id="t_hp")
            self.assertEqual(prep11.decision.options["epoch"], 1)
            cm.observe_response_usage(thread_id="t_hp", prepared=prep11, input_tokens=29_500)

            prep16 = cm.prepare({"model": "actor", "input": items_16}, thread_id="t_hp")
            d_e2 = prep16.decision
            self.assertTrue(d_e2.truncated)
            self.assertEqual(d_e2.options["epoch"], 2)
            self.assertEqual(d_e2.options["head_rounds"], 2)
            self.assertEqual(d_e2.options["handoff_item_index"], ho_idx)
            _assert_no_orphans(self, d_e2.request.items)
            _assert_strictly_alternating_content(self, d_e2.request.items[ho_idx]["content"])

            e2_head_prefix_bytes = json.dumps(
                list(d_e2.request.items[:ho_idx]), sort_keys=True, ensure_ascii=False
            )
            self.assertEqual(e1_head_prefix_bytes, e2_head_prefix_bytes)

    def test_provider_responses_chat_encode_request_preserves_interleaved_parts(self) -> None:
        items = self._build_episode_items(10, boundary_rounds=(6,), filler_chars=4_000)
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                card_layout="interleaved_timeline",
                soft_input_tokens=8_000,
                hard_input_tokens=80_000,
                soft_images=40,
                hard_images=60,
                keep_recent=4,
                min_rounds_between_handoffs=4,
                preserve_initial_frame=True,
                max_keyframes=10,
                max_milestone_keyframes=4,
            )
            dec = policy.select(
                ContextRequest(
                    {"model": "actor", "instructions": "Be a careful robot.", "input": items},
                    thread_id="t_chat",
                )
            )
            self.assertTrue(dec.truncated)
            ho_msg = dec.request.items[dec.options["segment_start_item"]]
            _assert_strictly_alternating_content(self, ho_msg["content"])

            encoded = responses_chat.encode_request(dec.request.body)
            chat_messages = encoded.body["messages"]
            handoff_chat_msgs = [
                m
                for m in chat_messages
                if m.get("role") == "user"
                and isinstance(m.get("content"), list)
                and any(
                    p.get("type") == "text" and "Historical robot memory through round" in p.get("text", "")
                    for p in m["content"]
                )
            ]
            self.assertEqual(len(handoff_chat_msgs), 1)
            chat_parts = handoff_chat_msgs[0]["content"]

            expected_types = [
                "text" if p["type"] == "input_text" else "image_url"
                for p in ho_msg["content"]
            ]
            self.assertEqual([p["type"] for p in chat_parts], expected_types)

            expected_urls = [
                p["image_url"] for p in ho_msg["content"] if p["type"] == "input_image"
            ]
            actual_urls = [
                p["image_url"]["url"] for p in chat_parts if p["type"] == "image_url"
            ]
            self.assertEqual(actual_urls, expected_urls)

            expected_texts = [
                p["text"] for p in ho_msg["content"] if p["type"] == "input_text"
            ]
            actual_texts = [
                p["text"] for p in chat_parts if p["type"] == "text"
            ]
            self.assertEqual(actual_texts, expected_texts)

    def test_milestone_trigger_cleared_on_direct_and_updated_on_shared_fallback(self) -> None:
        # Case 1: imageless r2.1 grasp falls back to r3.1 release (which is itself a direct milestone).
        # r3.1 must NOT inherit stale trigger_eid='r2.1'.
        r1 = _capture_scene_round(1, snapshot_id="s1", cameras=("head_camera",), native_steps=0, state_version=0)
        r2 = _grasp_round(2, snapshot_id="s2", native_steps=10, state_version=1, with_image=False)
        r3 = _release_round(3, snapshot_id="s3", native_steps=15, state_version=2, with_image=True)
        r4 = _move_round(4, snapshot_id="s4", cameras=("head_camera",), native_steps=20, state_version=3)
        ev1 = [extract_round(r, i) for i, r in enumerate((r1, r2, r3, r4), 1)]
        sel1 = select_keyframes_v2(ev1, preserve_initial_frame=True, max_keyframes=10, max_milestone_keyframes=4)
        ms1 = [sf for sf in sel1 if sf.slot == "milestone"]
        self.assertEqual(len(ms1), 1)
        self.assertEqual(ms1[0].label["id"], "r3.1")
        self.assertIsNone(ms1[0].trigger_eid)

        # Case 2: two consecutive imageless milestones r2.1 (grasp) and r3.1 (release) both fall back
        # to r3.2 capture_scene; trigger_eid must reflect the most recent preceding milestone r3.1.
        r3_two_calls = [
            *_make_call_pair(
                3,
                1,
                "release",
                {"arm": "left"},
                {
                    "call_ok": True,
                    "snapshot_id": "s3a",
                    "remaining_steps": 225,
                    "state": {
                        "native_steps": 15,
                        "state_version": 2,
                        "arms": {"left": {"control_pose": {"position": [0.18, 0.02, 0.78]}, "gripper": 0.99}},
                    },
                    "feedback": {
                        "action": "release",
                        "stop_reason": "gripper_settled",
                        "steps_executed": 4,
                        "arms": {"left": {"opening_status": "reached"}},
                    },
                    "image_cameras": [],
                },
                images=[],
            ),
            *_make_call_pair(
                3,
                2,
                "capture_scene",
                {},
                {
                    "call_ok": True,
                    "snapshot_id": "s3b",
                    "remaining_steps": 224,
                    "state": {
                        "native_steps": 16,
                        "state_version": 2,
                        "arms": {"left": {"control_pose": {"position": [0.18, 0.02, 0.78]}, "gripper": 0.99}},
                    },
                    "image_cameras": ["head_camera"],
                },
                images=[_img_part("mt_s3b")],
            ),
        ]
        ev2 = [extract_round(r, i) for i, r in enumerate((r1, r2, r3_two_calls, r4), 1)]
        sel2 = select_keyframes_v2(ev2, preserve_initial_frame=True, max_keyframes=10, max_milestone_keyframes=4)
        ms2 = [sf for sf in sel2 if sf.slot == "milestone"]
        self.assertEqual(len(ms2), 1)
        self.assertEqual(ms2[0].label["id"], "r3.2")
        self.assertEqual(ms2[0].trigger_eid, "r3.1")

    def test_render_interleaved_retains_pruned_trigger_eid_and_accurate_physical_count(self) -> None:
        # Build >16 physical calls with >4 earlier effective grasp/release calls so r2.1 (imageless grasp)
        # is pruned by _select_milestones, while its fallback frame r3.1 (capture_scene) is kept in slot_m.
        rounds: list[list[dict]] = [
            _capture_scene_round(1, snapshot_id="s1", cameras=("head_camera",), native_steps=0, state_version=0),
            _grasp_round(2, snapshot_id="s2", native_steps=5, state_version=1, with_image=False),
            _capture_scene_round(3, snapshot_id="s3", cameras=("head_camera",), native_steps=6, state_version=1),
        ]
        r_idx = 4
        for k in range(5):
            rounds.append(
                _release_round(
                    r_idx,
                    snapshot_id=f"s_rel_{k}",
                    native_steps=10 + k * 4,
                    state_version=r_idx,
                    with_image=True,
                )
            )
            r_idx += 1
            rounds.append(
                _grasp_round(
                    r_idx,
                    snapshot_id=f"s_gr_{k}",
                    native_steps=12 + k * 4,
                    state_version=r_idx,
                    with_image=True,
                )
            )
            r_idx += 1
        for m in range(12):
            rounds.append(
                _move_round(
                    r_idx,
                    snapshot_id=f"s_mv_{m}",
                    cameras=("head_camera",),
                    native_steps=40 + m * 2,
                    state_version=r_idx,
                    pos=[0.1 + 0.01 * m, 0.0, 0.9],
                )
            )
            r_idx += 1

        ev = [extract_round(r, i) for i, r in enumerate(rounds, 1)]
        selected = select_keyframes_v2(
            ev, preserve_initial_frame=True, max_keyframes=10, max_milestone_keyframes=4
        )
        # Ensure r3.1 with trigger_eid='r2.1' is in selected milestones
        self.assertTrue(
            any(sf.label["id"] == "r3.1" and sf.trigger_eid == "r2.1" for sf in selected)
        )
        segments, plain_text, cited = render_interleaved(ev, selected)
        self.assertIn("role=milestone(after r2.1)", plain_text)
        # r2.1 must be retained in the timeline and cited so 'after r2.1' is never dangling
        self.assertIn("- r2.1 grasp(", plain_text)
        self.assertIn("r2.1", cited)
        # Count physical event lines rendered under Section 4 and verify header matches exactly
        sec4 = plain_text.split("[4. Archived Key Timeline", 1)[1]
        header_line = sec4.splitlines()[0]
        m_hdr = re.search(r"showing (\d+) of (\d+) physical calls", header_line)
        self.assertIsNotNone(m_hdr)
        rendered_phys_lines = [
            ln
            for ln in sec4.splitlines()[1:]
            if re.match(r"^- r\d+\.\d+\s+(?:move|grasp|release|hold|SUBTASK_ADVANCED|finish)\b", ln)
        ]
        self.assertEqual(int(m_hdr.group(1)), len(rendered_phys_lines))
        self.assertEqual(len([s for s in segments if s["kind"] == "frame"]), len(selected))

    def test_render_interleaved_force_keep_locate_note_and_skip_note_rounds(self) -> None:
        short_confirm = "Confirmed mug handle at [0.169, 0.015, 0.764] on table."
        rounds = [
            _capture_scene_round(1, snapshot_id="s1", cameras=("head_camera",), native_steps=0, state_version=0),
            _make_round(
                2,
                "locate",
                {"method": "triangulate", "snapshot_id": "s1"},
                {
                    "call_ok": True,
                    "method": "triangulate",
                    "snapshot_id": "s1",
                    "geometry": {
                        "valid": True,
                        "point_xyz": [0.169, 0.015, 0.764],
                        "ray_angle_deg": 31.2,
                    },
                    "image_cameras": ["triangulate_head_camera"],
                },
                images=[_img_part("fk_loc")],
            ),
            _move_round(
                3,
                snapshot_id="s3",
                cameras=("head_camera",),
                native_steps=10,
                state_version=1,
                assistant_text=short_confirm,
            ),
        ]
        ev = [extract_round(r, i) for i, r in enumerate(rounds, 1)]
        selected = select_keyframes_v2(ev, preserve_initial_frame=True, max_keyframes=10)
        # Legacy render omits r3 from Section 5 because short_confirm is fully inlined in Section 2
        legacy_text, _ = render_structured_facts(ev)
        self.assertNotIn("[5. Recent Archived Agent Notes", legacy_text)
        # Interleaved render force-keeps r3 right after the r2.1 locate frame
        _, inter_text, _ = render_interleaved(ev, selected)
        sec4 = inter_text.split("[4. Archived Key Timeline", 1)[1]
        self.assertIn("- r3 (locate) note: " + short_confirm, sec4)
        self.assertLess(sec4.index("[Frame r2.1 | role=locate"), sec4.index("- r3 (locate) note:"))
        # Respects skip_note_rounds even for force-kept rounds
        _, skipped_text, _ = render_interleaved(ev, selected, skip_note_rounds=(3,))
        sec4_skip = skipped_text.split("[4. Archived Key Timeline", 1)[1]
        self.assertNotIn("- r3 (locate) note:", sec4_skip)

    def test_corrupted_interleaved_checkpoint_segments_fail_fast(self) -> None:
        items = self._build_episode_items(10, boundary_rounds=(6,), filler_chars=4_000)
        corruptions = [
            ("wrong_layout", lambda cp: cp.update({"layout": "text_then_frames"})),
            ("non_list_segments", lambda cp: cp.update({"segments": "bad"})),
            ("unsupported_kind", lambda cp: cp["segments"].append({"kind": "bogus"})),
            ("non_string_text", lambda cp: cp["segments"].insert(0, {"kind": "text", "text": 123})),
            (
                "duplicate_frame_index",
                lambda cp: cp["segments"].append(dict(next(s for s in cp["segments"] if s["kind"] == "frame"))),
            ),
            (
                "missing_frame_segment",
                lambda cp: cp.update({"segments": [s for s in cp["segments"] if s["kind"] != "frame"]}),
            ),
            (
                "empty_caption",
                lambda cp: next(s for s in cp["segments"] if s["kind"] == "frame").update({"caption": ""}),
            ),
            (
                "mismatched_label",
                lambda cp: next(s for s in cp["segments"] if s["kind"] == "frame").update(
                    {"label": {"id": "r999.1"}}
                ),
            ),
        ]
        for case_name, mutate in corruptions:
            with self.subTest(case=case_name), TemporaryDirectory() as directory:
                policy = create_context_policy(
                    "memory",
                    domain_adapter=ManipulationMemoryAdapter(),
                    directory=directory,
                    mode="structured_facts",
                    trigger_policy="high_water_mark",
                    card_layout="interleaved_timeline",
                    soft_input_tokens=8_000,
                    hard_input_tokens=80_000,
                    soft_images=40,
                    hard_images=60,
                    keep_recent=4,
                    min_rounds_between_handoffs=4,
                    preserve_initial_frame=True,
                    max_keyframes=10,
                )
                req = ContextRequest({"model": "actor", "input": items}, thread_id="t_corrupt")
                dec = policy.select(req)
                self.assertTrue(dec.truncated)
                cp_path = Path(directory) / dec.options["scope"] / (dec.options["checkpoint"] + ".json")
                cp_data = json.loads(cp_path.read_text(encoding="utf-8"))
                mutate(cp_data)
                cp_path.write_text(json.dumps(cp_data), encoding="utf-8")
                with self.assertRaises(MemoryPolicyError):
                    policy.select(req)

    def test_fixed_round_interleaved_with_legacy_keyframes_chronological_and_idempotent(self) -> None:
        # Pair frame in r1 precedes landmark frame in r3 -> legacy selector returns [landmark, pair, latest],
        # while interleaved_timeline orders chronologically so checkpoint["frames"] and content agree.
        items: list[dict] = [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Fixed-round task."}]}
        ]
        items.extend(
            _capture_scene_round(
                1,
                snapshot_id="s1",
                cameras=("head_camera", "left_camera"),
                native_steps=0,
                state_version=0,
            )
        )
        items.extend(
            _move_round(2, snapshot_id="s2", cameras=("head_camera",), native_steps=5, state_version=1)
        )
        items.extend(
            _locate_project_round(3, snapshot_id="s2", point_xyz=[0.1, 0.0, 0.8])
        )
        for r in range(4, 11):
            items.extend(
                _move_round(
                    r,
                    snapshot_id=f"s{r}",
                    cameras=("head_camera",),
                    native_steps=5 * r,
                    state_version=r,
                    pos=[0.1 + 0.01 * r, 0.0, 0.9],
                    assistant_text="Confirmed projection matches target rim." if r == 4 else None,
                )
            )
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="fixed_round",
                first_round=10,
                interval=4,
                keep_recent=4,
                card_layout="interleaved_timeline",
            )
            req = ContextRequest({"model": "actor", "input": items}, thread_id="t_fixed")
            d1 = policy.select(req)
            d2 = policy.select(req)
            self.assertEqual(d1, d2)
            self.assertTrue(d1.truncated)
            self.assertEqual(d1.options["cutoff"], 6)
            ho_msg = d1.request.items[d1.options["segment_start_item"]]
            _assert_strictly_alternating_content(self, ho_msg["content"])
            cp = Checkpoints(Path(directory) / d1.options["scope"]).read(d1.options["checkpoint"])
            frame_ids = [f["id"] for f in cp["frames"]]
            rounds_seq = [int(fid.split(".")[0][1:]) for fid in frame_ids]
            self.assertEqual(rounds_seq, sorted(rounds_seq))
            frame_segs = [s for s in cp["segments"] if s["kind"] == "frame"]
            self.assertEqual([s["frame_index"] for s in frame_segs], list(range(len(cp["frames"]))))

    def test_zero_frame_interleaved_end_to_end_and_chat_conversion(self) -> None:
        items: list[dict] = [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Text-only task."}]}
        ]
        for r in range(1, 11):
            items.extend(
                _move_round(
                    r,
                    snapshot_id=f"s{r}",
                    cameras=(),
                    native_steps=5 * r,
                    state_version=r,
                    pos=[0.1 + 0.01 * r, 0.0, 0.9],
                    filler="x" * 4_000,
                )
            )
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                card_layout="interleaved_timeline",
                soft_input_tokens=4_000,
                hard_input_tokens=8_000,
                keep_recent=4,
                min_rounds_between_handoffs=4,
                preserve_initial_frame=True,
                max_keyframes=6,
            )
            dec = policy.select(ContextRequest({"model": "actor", "input": items}, thread_id="t_noimg"))
            self.assertTrue(dec.truncated)
            ho_msg = dec.request.items[dec.options["segment_start_item"]]
            self.assertEqual(len(ho_msg["content"]), 1)
            self.assertEqual(ho_msg["content"][0]["type"], "input_text")
            encoded = responses_chat.encode_request(dec.request.body)
            user_msgs = [
                m
                for m in encoded.body["messages"]
                if m.get("role") == "user"
                and isinstance(m.get("content"), str)
                and "Historical robot memory through round" in m["content"]
            ]
            self.assertEqual(len(user_msgs), 1)
            self.assertEqual(user_msgs[0]["content"], ho_msg["content"][0]["text"])

    def test_trailing_text_after_final_frame_and_same_directory_scope_isolation(self) -> None:
        # Final cutoff round r6 has NO image (so final frame is earlier at r5), exercising trailing text flush.
        items: list[dict] = [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Trailing text task."}]}
        ]
        for r in range(1, 11):
            if r == 1:
                items.extend(
                    _capture_scene_round(
                        1, snapshot_id="s1", cameras=("head_camera",), native_steps=0, state_version=0, filler="x" * 4_000
                    )
                )
            else:
                items.extend(
                    _move_round(
                        r,
                        snapshot_id=f"s{r}",
                        cameras=("head_camera",) if r != 6 else (),
                        native_steps=5 * r,
                        state_version=r,
                        filler="x" * 4_000,
                    )
                )
        with TemporaryDirectory() as shared_dir:
            common = dict(
                directory=shared_dir,
                mode="structured_facts",
                trigger_policy="fixed_round",
                first_round=10,
                interval=4,
                keep_recent=4,
                preserve_initial_frame=True,
                max_keyframes=6,
            )
            p_legacy = create_context_policy(
                "memory", domain_adapter=ManipulationMemoryAdapter(), card_layout="text_then_frames", **common
            )
            p_inter = create_context_policy(
                "memory", domain_adapter=ManipulationMemoryAdapter(), card_layout="interleaved_timeline", **common
            )
            req = ContextRequest({"model": "actor", "input": items}, thread_id="t_shared")
            d_legacy = p_legacy.select(req)
            d_inter = p_inter.select(req)
            self.assertNotEqual(d_legacy.options["scope"], d_inter.options["scope"])
            ho_content = d_inter.request.items[d_inter.options["segment_start_item"]]["content"]
            _assert_strictly_alternating_content(self, ho_content)
            # Final part must be trailing input_text containing r6.1 move (after r5.1 cutoff image)
            self.assertEqual(ho_content[-1]["type"], "input_text")
            self.assertIn("- r6.1 move(", ho_content[-1]["text"])

    def test_select_keyframe_records_forwards_v2_and_legacy_kwargs(self) -> None:
        ev = [
            extract_round(
                _capture_scene_round(1, snapshot_id="s1", cameras=("head_camera",), native_steps=0, state_version=0),
                1,
            )
        ]
        with TemporaryDirectory() as directory:
            adapter = ManipulationMemoryAdapter()
            p_v2 = create_context_policy(
                "memory",
                directory=directory,
                domain_adapter=adapter,
                mode="structured_facts",
                card_layout="interleaved_timeline",
                preserve_initial_frame=True,
                max_keyframes=8,
                max_milestone_keyframes=3,
            )
            with patch.object(adapter, "select_keyframes", wraps=adapter.select_keyframes) as spy_v2:
                p_v2._select_keyframe_records(ev, head_rounds=1)
                spy_v2.assert_called_once()
                _, kw = spy_v2.call_args
                self.assertEqual(kw["preserve_initial_frame"], True)
                self.assertEqual(kw["max_keyframes"], 8)
                self.assertEqual(kw["max_milestone_keyframes"], 3)
                self.assertFalse(kw["legacy"])
                self.assertIn("pinned_frame_keys", kw)

            p_leg = create_context_policy(
                "memory",
                directory=directory,
                domain_adapter=adapter,
                mode="structured_facts",
                card_layout="interleaved_timeline",
            )
            with patch.object(adapter, "select_keyframes", wraps=adapter.select_keyframes) as spy_leg:
                p_leg._select_keyframe_records(ev, head_rounds=0)
                spy_leg.assert_called_once_with(ev, legacy=True, chronological=True)


if __name__ == "__main__":
    unittest.main()
