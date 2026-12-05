"""Unit tests for Stage 4 native in-place pruning memory mode (mode='native_pruning')."""
from __future__ import annotations

import base64
import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from pydantic import ValidationError

from pi_rua.core.constants import CONTINUATION_NUDGE_PREFIX
from pi_rua.core.resolver import resolve_harness
from pi_rua.core.spec import (
    DETERMINISTIC_MEMORY_MODES,
    ExecutionPolicy,
    HarnessSpec,
    MemoryOptions,
)
from pi_rua.embodied.manipulation.memory import (
    ManipulationMemoryAdapter,
    extract_round,
    select_keyframes_v2,
)
from pi_rua.interfaces.config import resolve_context_config
from pi_rua.runtime.artifacts.assets import (
    RESOLVED_HARNESS_FILENAME,
    freeze_assets,
    load_and_verify_bundle,
)
from pi_rua.runtime.context.history import (
    ContextManager,
    ContextPolicyRuntime,
    ContextRequest,
    MemoryInputValidationError,
    MemoryPolicyError,
    create_context_policy,
)
from pi_rua.runtime.context.memory.checkpoints import Checkpoints
from pi_rua.runtime.context.memory.native_pruning import (
    build_checkpoint_message,
    prune_native_prefix,
)
from pi_rua.runtime.context.memory.rounds import CALLS, OUTPUTS, split_rounds
from pi_rua.runtime.context.policies.memory import _split_rounds_hwm
from pi_rua.runtime.context.responses_items import extract_tool_output_json, image_hash
from pi_rua.runtime.provider.conversions import responses_chat

_DUPLICATE_CAMERA_PNG_TAG = "SHARED_DUPLICATE_PNG_BYTES_ACROSS_CAMERAS"


def _img_part(tag: str) -> dict:
    b64 = base64.b64encode(tag.encode("utf-8")).decode("ascii")
    return {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"}


def _assistant_msg(text: str, *, msg_id: str | None = None) -> dict:
    msg: dict = {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
    }
    if msg_id is not None:
        msg["id"] = msg_id
    return msg


def _make_call_pair(
    round_idx: int,
    call_idx: int,
    tool: str,
    args: dict,
    payload: dict,
    *,
    images: list[dict] | None = None,
    call_item_id: str | None = None,
) -> list[dict]:
    cid = f"call_{round_idx}_{call_idx}"
    out_parts: list[dict] = list(images or [])
    out_parts.append({"type": "input_text", "text": json.dumps(payload)})
    call_item: dict = {
        "type": "function_call",
        "name": f"mcp__pi_rua__{tool}",
        "arguments": json.dumps(args),
        "call_id": cid,
    }
    if call_item_id is not None:
        call_item["id"] = call_item_id
    return [
        call_item,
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
    include_reasoning: bool = True,
    with_server_ids: bool = True,
) -> list[dict]:
    items: list[dict] = []
    if include_reasoning:
        rs_item: dict = {
            "type": "reasoning",
            "content": [
                {"type": "reasoning_text", "text": reasoning_text or f"reasoning_r{round_idx}"}
            ],
        }
        if with_server_ids:
            rs_item["id"] = f"rs_{round_idx}"
        items.append(rs_item)
    if assistant_text:
        items.append(
            _assistant_msg(
                assistant_text,
                msg_id=f"msg_{round_idx}" if with_server_ids else None,
            )
        )
    items.extend(
        _make_call_pair(
            round_idx,
            1,
            tool,
            args,
            payload,
            images=images,
            call_item_id=f"fc_{round_idx}_1" if with_server_ids else None,
        )
    )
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
    images: list[dict] | None = None,
    include_reasoning: bool = True,
    with_server_ids: bool = True,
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
    imgs = (
        images
        if images is not None
        else [_img_part(f"{snapshot_id}_r{round_idx}_{cam}") for cam in cameras]
    )
    return _make_round(
        round_idx,
        "capture_scene",
        {},
        payload,
        images=imgs,
        assistant_text=assistant_text,
        include_reasoning=include_reasoning,
        with_server_ids=with_server_ids,
    )


def _crop_zoom_round(
    round_idx: int,
    *,
    snapshot_id: str,
    camera: str = "head_camera",
    filler: str = "",
    assistant_text: str | None = None,
    include_reasoning: bool = True,
    with_server_ids: bool = True,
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
        include_reasoning=include_reasoning,
        with_server_ids=with_server_ids,
    )


def _locate_project_round(
    round_idx: int,
    *,
    snapshot_id: str,
    point_xyz: list[float] | None = None,
    camera: str = "project_head_camera",
    filler: str = "",
    assistant_text: str | None = None,
    include_reasoning: bool = True,
    with_server_ids: bool = True,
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
        include_reasoning=include_reasoning,
        with_server_ids=with_server_ids,
    )


def _grasp_round(
    round_idx: int,
    *,
    snapshot_id: str,
    cameras: tuple[str, ...] = ("head_camera",),
    images: list[dict] | None = None,
    native_steps: int = 35,
    remaining_steps: int = 205,
    state_version: int = 5,
    filler: str = "",
    assistant_text: str | None = None,
    include_reasoning: bool = True,
    with_server_ids: bool = True,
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
        "image_cameras": list(cameras),
    }
    if filler:
        payload["note"] = filler
    imgs = (
        images
        if images is not None
        else [_img_part(f"{snapshot_id}_grasp_r{round_idx}_{cam}") for cam in cameras]
    )
    return _make_round(
        round_idx,
        "grasp",
        {"arm": "left"},
        payload,
        images=imgs,
        assistant_text=assistant_text,
        include_reasoning=include_reasoning,
        with_server_ids=with_server_ids,
    )


def _release_round(
    round_idx: int,
    *,
    snapshot_id: str,
    cameras: tuple[str, ...] = ("head_camera", "left_camera"),
    native_steps: int = 70,
    remaining_steps: int = 170,
    state_version: int = 9,
    filler: str = "",
    assistant_text: str | None = None,
    include_reasoning: bool = True,
    with_server_ids: bool = True,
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
        "image_cameras": list(cameras),
    }
    if filler:
        payload["note"] = filler
    imgs = [_img_part(f"{snapshot_id}_release_r{round_idx}_{cam}") for cam in cameras]
    return _make_round(
        round_idx,
        "release",
        {"arm": "left"},
        payload,
        images=imgs,
        assistant_text=assistant_text,
        include_reasoning=include_reasoning,
        with_server_ids=with_server_ids,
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
    include_reasoning: bool = True,
    with_server_ids: bool = True,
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
        include_reasoning=include_reasoning,
        with_server_ids=with_server_ids,
    )


def _build_rich_trajectory(
    n_rounds: int,
    *,
    boundary_rounds: tuple[int, ...] = (6,),
    include_continuation_nudge: bool = True,
    filler_chars: int = 4_000,
    head_filler_chars: int = 100,
) -> list[dict]:
    """Build a multi-round trajectory exercising all native_pruning edge cases.

    Rounds:
      r1: capture_scene (2 cameras, reasoning + assistant text + server ids)
      r2: crop_zoom (1 camera, reasoning + assistant text + server ids)
      r3: locate:project (1 camera, reasoning + assistant text + server ids)
      r4: grasp (milestone, 2 distinct cameras sharing IDENTICAL PNG bytes)
      r5: move with continuation nudge (if enabled: pre-nudge reasoning+assistant
          whose id is stripped, user continuation nudge resetting in_evicted_turn,
          then post-nudge assistant+call WITHOUT reasoning whose ids are preserved;
          if disabled: move WITHOUT reasoning so assistant+call ids are preserved)
      r6: release boundary (2 cameras)
      r7..rN: move/release rounds (keep_recent tail or Epoch 2 progression)
    """
    items: list[dict] = [{"role": "user", "content": "Complete manipulation task."}]
    dup_img = _img_part(_DUPLICATE_CAMERA_PNG_TAG)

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
                    assistant_text="PUBLIC_TEXT_R1: captured initial dual-camera scene.",
                )
            )
        elif r == 2:
            items.extend(
                _crop_zoom_round(
                    2,
                    snapshot_id="s1",
                    filler="h" * head_filler_chars,
                    assistant_text="PUBLIC_TEXT_R2: zoomed on target handle.",
                )
            )
        elif r == 3:
            items.extend(
                _locate_project_round(
                    3,
                    snapshot_id="s1",
                    filler="x" * filler_chars,
                    assistant_text="PUBLIC_TEXT_R3: projected 3D grasp candidate.",
                )
            )
        elif r == 4:
            items.extend(
                _grasp_round(
                    4,
                    snapshot_id="s4",
                    cameras=("head_camera", "left_camera"),
                    images=[dict(dup_img), dict(dup_img)],
                    native_steps=20,
                    remaining_steps=240,
                    state_version=4,
                    filler="x" * filler_chars,
                    assistant_text="PUBLIC_TEXT_R4: executed grasp with identical dual-cam frames.",
                )
            )
        elif r == 5:
            if include_continuation_nudge:
                # Pre-nudge reasoning + assistant msg (id should be stripped),
                # then automated continuation nudge (resets in_evicted_turn=False),
                # then post-nudge assistant msg + tool call WITHOUT reasoning (ids preserved!).
                items.append(
                    {
                        "type": "reasoning",
                        "id": "rs_5_pre",
                        "content": [{"type": "reasoning_text", "text": "reasoning_r5_pre_nudge"}],
                    }
                )
                items.append(
                    _assistant_msg(
                        "PUBLIC_TEXT_R5_PRE_NUDGE: pausing to verify state.",
                        msg_id="msg_5_pre",
                    )
                )
                items.append(
                    {
                        "type": "message",
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": f"{CONTINUATION_NUDGE_PREFIX} Continue manipulation.",
                            }
                        ],
                    }
                )
                items.extend(
                    _move_round(
                        5,
                        snapshot_id="s5",
                        cameras=("head_camera",),
                        native_steps=30,
                        remaining_steps=230,
                        state_version=5,
                        stalled=False,
                        filler="x" * filler_chars,
                        assistant_text="PUBLIC_TEXT_R5_POST_NUDGE: resuming lift trajectory.",
                        include_reasoning=False,
                        with_server_ids=True,
                    )
                )
            else:
                # No preceding reasoning in r5: server ids on msg_5 and fc_5_1 must be preserved!
                items.extend(
                    _move_round(
                        5,
                        snapshot_id="s5",
                        cameras=("head_camera",),
                        native_steps=30,
                        remaining_steps=230,
                        state_version=5,
                        stalled=False,
                        filler="x" * filler_chars,
                        assistant_text="PUBLIC_TEXT_R5_NO_REASONING: direct move step.",
                        include_reasoning=False,
                        with_server_ids=True,
                    )
                )
        elif r in boundary_rounds:
            items.extend(
                _release_round(
                    r,
                    snapshot_id=f"s{r}",
                    cameras=("head_camera", "left_camera"),
                    native_steps=r * 10,
                    remaining_steps=max(120, 260 - r * 10),
                    state_version=r,
                    filler="x" * filler_chars,
                    assistant_text=f"PUBLIC_TEXT_R{r}: released object cleanly.",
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
                    assistant_text=f"PUBLIC_TEXT_R{r}: executing move step {r}.",
                )
            )
    return items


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


def _assert_no_adjacent_text_blocks(tc: unittest.TestCase, output: object) -> None:
    if not isinstance(output, list):
        return
    prev_type: str | None = None
    for idx, block in enumerate(output):
        btype = block.get("type") if isinstance(block, dict) else None
        if btype == "input_text":
            tc.assertNotEqual(
                prev_type,
                "input_text",
                f"Adjacent unmerged input_text blocks at index {idx}",
            )
        prev_type = btype


def _collect_retained_in_place_keys(
    items: list[dict],
    *,
    start_idx: int,
    end_idx: int,
    round_range: range,
    orig_items: list[dict],
    history,
) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Map retained images and omission markers in pruned outputs by (eid, camera, sha256)."""
    # Build call_id -> (r, eid, cams) from original history
    call_meta: dict[str, tuple[int, str, list[str]]] = {}
    starts = (history.start, *history.ends)
    for r in round_range:
        out_seq = 0
        for item in orig_items[starts[r - 1] : history.ends[r - 1]]:
            if isinstance(item, dict) and item.get("type") in OUTPUTS:
                out_seq += 1
                eid = f"r{r}.{out_seq}"
                raw_out = item.get("output") or []
                texts = [
                    p["text"]
                    for p in raw_out
                    if isinstance(p, dict) and isinstance(p.get("text"), str)
                ]
                payload, _ = extract_tool_output_json(texts)
                raw_cams = payload.get("image_cameras")
                cams = [str(c) for c in raw_cams] if isinstance(raw_cams, (list, tuple)) else []
                call_meta[item["call_id"]] = (r, eid, cams)

    retained: list[tuple[str, str, str]] = []
    omitted_markers: list[str] = []
    for item in items[start_idx:end_idx]:
        if not isinstance(item, dict) or item.get("type") not in OUTPUTS:
            continue
        cid = item["call_id"]
        if cid not in call_meta:
            continue
        _r, eid, cams = call_meta[cid]
        output = item.get("output") or []
        parts = output if isinstance(output, list) else [output]
        # Track image/omission camera index in original order by scanning parts
        # and omission marker lines.
        cam_cursor = 0
        for part in parts:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "input_image":
                cam = cams[cam_cursor] if cam_cursor < len(cams) else str(cam_cursor)
                retained.append((eid, cam, image_hash(part)))
                cam_cursor += 1
            elif part.get("type") == "input_text":
                for line in str(part.get("text", "")).splitlines():
                    if line.startswith("[image omitted: "):
                        omitted_markers.append(line)
                        cam_cursor += 1
    return retained, omitted_markers


class TestNativePruningConfigAndFingerprints(unittest.TestCase):
    def test_memory_options_and_policy_runtime_validate_without_aux(self) -> None:
        self.assertIn("native_pruning", DETERMINISTIC_MEMORY_MODES)

        opt_hwm = MemoryOptions(
            mode="native_pruning",
            trigger_policy="high_water_mark",
        )
        opt_fixed = MemoryOptions(
            mode="native_pruning",
            trigger_policy="fixed_round",
        )
        self.assertEqual(opt_hwm.mode, "native_pruning")
        self.assertEqual(opt_hwm.trigger_policy, "high_water_mark")
        self.assertEqual(opt_fixed.mode, "native_pruning")
        self.assertEqual(opt_fixed.trigger_policy, "fixed_round")

        for profile in ("passthrough.responses", "deepseek.chat_completions"):
            for trigger in ("fixed_round", "high_water_mark"):
                with self.subTest(profile=profile, trigger=trigger), TemporaryDirectory() as tmp:
                    runtime = ContextPolicyRuntime(
                        trace_dir=Path(tmp),
                        adapter_profile=profile,
                        aux_client_factory=None,
                    )
                    policy = create_context_policy(
                        "memory",
                        runtime=runtime,
                        mode="native_pruning",
                        trigger_policy=trigger,
                    )
                    self.assertIsNone(policy.auxiliary)

    def test_resolve_context_config_and_resolve_harness_accept_both_profiles(self) -> None:
        benchmark = {"name": "libero", "cameras": ["agentview"], "default_image_size": 320}

        for profile in ("passthrough.responses", "deepseek.chat_completions"):
            for trigger in ("fixed_round", "high_water_mark"):
                with self.subTest(profile=profile, trigger=trigger):
                    args = SimpleNamespace(
                        agent_backend="codex",
                        provider_profile=profile,
                        context_policy="memory",
                        context_memory={
                            "mode": "native_pruning",
                            "trigger_policy": trigger,
                        },
                    )
                    cfg = resolve_context_config(args)
                    self.assertEqual(cfg["context_policy"], "memory")
                    self.assertEqual(cfg["context_options"]["mode"], "native_pruning")

                    spec = HarnessSpec(
                        name="native_pruning_resolve_test",
                        skills={"enabled": False},
                        mcp_tools={"locate": {"enabled": False}},
                        execution=ExecutionPolicy(
                            context_policy="memory",
                            memory=MemoryOptions(
                                mode="native_pruning",
                                trigger_policy=trigger,
                            ),
                        ),
                    )
                    resolved = resolve_harness(
                        spec,
                        benchmark=benchmark,
                        model={"name": "deepseek", "provider_profile": profile},
                    )
                    self.assertIsNotNone(resolved.execution.memory)
                    self.assertEqual(resolved.execution.memory.mode, "native_pruning")
                    self.assertEqual(resolved.execution.memory.trigger_policy, trigger)

    def test_native_pruning_rejects_interleaved_timeline_card_layout(self) -> None:
        for trigger in ("fixed_round", "high_water_mark"):
            with self.subTest(trigger=trigger), self.assertRaises(ValidationError):
                MemoryOptions(
                    mode="native_pruning",
                    trigger_policy=trigger,
                    card_layout="interleaved_timeline",
                )

    def test_baseline_harness_sha256_preserved_and_native_pruning_distinct(self) -> None:
        benchmark = {"name": "libero", "cameras": ["agentview"], "default_image_size": 320}
        model = {"name": "deepseek", "provider_profile": "passthrough.responses"}

        def _spec(mem: MemoryOptions) -> HarnessSpec:
            return HarnessSpec(
                name="native_pruning_hash_test",
                skills={"enabled": False},
                mcp_tools={"locate": {"enabled": False}},
                execution=ExecutionPolicy(context_policy="memory", memory=mem),
            )

        spec_sf_default = _spec(
            MemoryOptions(mode="structured_facts", trigger_policy="high_water_mark")
        )
        spec_sf_explicit = _spec(
            MemoryOptions(
                mode="structured_facts",
                trigger_policy="high_water_mark",
                card_layout="text_then_frames",
            )
        )
        spec_sf_interleaved = _spec(
            MemoryOptions(
                mode="structured_facts",
                trigger_policy="high_water_mark",
                card_layout="interleaved_timeline",
            )
        )
        spec_native = _spec(
            MemoryOptions(mode="native_pruning", trigger_policy="high_water_mark")
        )

        # Ensure baseline structured_facts dumps remain clean (no default card_layout leaked)
        self.assertEqual(
            spec_sf_default.execution.memory.model_dump(),
            spec_sf_explicit.execution.memory.model_dump(),
        )
        self.assertNotIn("card_layout", spec_sf_default.execution.memory.model_dump())
        self.assertNotIn("card_layout", spec_native.execution.memory.model_dump())

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            ws.mkdir()
            b_sf_default = freeze_assets(
                resolve_harness(spec_sf_default, benchmark=benchmark, model=model),
                workspace_root=ws,
                run_dir=root / "sf_default",
            )
            b_sf_explicit = freeze_assets(
                resolve_harness(spec_sf_explicit, benchmark=benchmark, model=model),
                workspace_root=ws,
                run_dir=root / "sf_explicit",
            )
            b_sf_interleaved = freeze_assets(
                resolve_harness(spec_sf_interleaved, benchmark=benchmark, model=model),
                workspace_root=ws,
                run_dir=root / "sf_interleaved",
            )
            b_native = freeze_assets(
                resolve_harness(spec_native, benchmark=benchmark, model=model),
                workspace_root=ws,
                run_dir=root / "native",
            )

            self.assertEqual(b_sf_default.harness_sha256, b_sf_explicit.harness_sha256)
            self.assertNotEqual(b_sf_default.harness_sha256, b_sf_interleaved.harness_sha256)
            self.assertNotEqual(b_native.harness_sha256, b_sf_default.harness_sha256)
            self.assertNotEqual(b_native.harness_sha256, b_sf_interleaved.harness_sha256)

            reloaded = load_and_verify_bundle(root / "native" / RESOLVED_HARNESS_FILENAME)
            self.assertEqual(reloaded.resolved.execution.memory.mode, "native_pruning")


class TestNativePruningInPlaceInvariants(unittest.TestCase):
    def _assert_lossless_payloads_calls_and_public_text(
        self,
        orig_items: list[dict],
        projected_items: list[dict],
        *,
        orig_prefix_slice: slice,
        proj_prefix_slice: slice,
    ) -> None:
        orig_slice = orig_items[orig_prefix_slice]
        proj_slice = projected_items[proj_prefix_slice]

        # 1. All tool calls (name, call_id, arguments) preserved 100% losslessly in order
        orig_calls = [
            (it["call_id"], it["name"], it.get("arguments"))
            for it in orig_slice
            if it.get("type") in CALLS
        ]
        proj_calls = [
            (it["call_id"], it["name"], it.get("arguments"))
            for it in proj_slice
            if it.get("type") in CALLS
        ]
        self.assertEqual(proj_calls, orig_calls)

        # 2. All tool output JSON payloads preserved 100% losslessly in order
        orig_outputs = [it for it in orig_slice if it.get("type") in OUTPUTS]
        proj_outputs = [it for it in proj_slice if it.get("type") in OUTPUTS]
        self.assertEqual(len(proj_outputs), len(orig_outputs))
        for orig_out, proj_out in zip(orig_outputs, proj_outputs, strict=True):
            self.assertEqual(proj_out["call_id"], orig_out["call_id"])
            _assert_no_adjacent_text_blocks(self, proj_out.get("output"))
            orig_texts = [
                p["text"]
                for p in orig_out.get("output", [])
                if isinstance(p, dict) and isinstance(p.get("text"), str)
            ]
            proj_texts = [
                p["text"]
                for p in proj_out.get("output", [])
                if isinstance(p, dict) and isinstance(p.get("text"), str)
            ]
            orig_json, _ = extract_tool_output_json(orig_texts)
            proj_json, _ = extract_tool_output_json(proj_texts)
            self.assertEqual(proj_json, orig_json)

        # 3. All assistant public text (and any user continuation nudges) preserved 100% losslessly
        orig_assistant_texts = [
            it["content"]
            for it in orig_slice
            if it.get("type") == "message" and it.get("role") == "assistant"
        ]
        proj_assistant_texts = [
            it["content"]
            for it in proj_slice
            if it.get("type") == "message" and it.get("role") == "assistant"
        ]
        self.assertEqual(proj_assistant_texts, orig_assistant_texts)

        orig_user_msgs = [
            it["content"]
            for it in orig_slice
            if it.get("type") == "message" and it.get("role") == "user"
        ]
        proj_user_msgs = [
            it["content"]
            for it in proj_slice
            if it.get("type") == "message" and it.get("role") == "user"
        ]
        self.assertEqual(proj_user_msgs, orig_user_msgs)

    def test_high_water_mark_head_pin_in_place_pruning_invariants(self) -> None:
        items = _build_rich_trajectory(
            10,
            boundary_rounds=(6,),
            include_continuation_nudge=True,
            filler_chars=4_000,
            head_filler_chars=100,
        )
        hist = _split_rounds_hwm(items)
        indexes = tuple(f"item_{i:04d}" for i in range(len(items)))

        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="native_pruning",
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
                pin_head_until_tool="crop_zoom",
                pin_head_max_rounds=2,
                pin_head_max_tokens=3_000,
            )
            dec = policy.select(ContextRequest({"model": "actor", "input": items}, thread_id="t_hwm"))

            self.assertTrue(dec.truncated)
            self.assertEqual(dec.reason, "memory_handoff")
            self.assertEqual(dec.options["epoch"], 1)
            self.assertEqual(dec.options["cutoff"], 6)
            self.assertEqual(dec.options["head_rounds"], 2)
            self.assertEqual(dec.options["segment_start_item"], hist.start)

            effective_items = list(dec.request.items)
            _assert_no_orphans(self, effective_items)

            handoff_idx = dec.options["handoff_item_index"]
            head_prefix_end = dec.options["head_prefix_end"]
            cutoff = dec.options["cutoff"]
            head_rounds = dec.options["head_rounds"]
            cutoff_end = hist.ends[cutoff - 1]

            self.assertGreater(head_prefix_end, hist.start)
            self.assertGreater(handoff_idx, head_prefix_end)

            # 1. Zero reasoning items in effective.items[:handoff_item_index]
            self.assertFalse(
                any(it.get("type") == "reasoning" for it in effective_items[:handoff_idx])
            )

            # 2. Server-issued "id" stripped after evicted reasoning, preserved when not preceded
            #    by evicted reasoning (post-nudge turn in r5) and in keep_recent rounds.
            prefix_by_text = {
                it["content"][0]["text"]: it
                for it in effective_items[hist.start : handoff_idx]
                if it.get("type") == "message" and it.get("role") == "assistant"
            }
            prefix_calls_by_cid = {
                it["call_id"]: it
                for it in effective_items[hist.start : handoff_idx]
                if it.get("type") in CALLS
            }
            # Evicted reasoning preceded r1, r2, r3, r4, r5(pre-nudge), r6 -> "id" stripped!
            for text_key in (
                "PUBLIC_TEXT_R1: captured initial dual-camera scene.",
                "PUBLIC_TEXT_R2: zoomed on target handle.",
                "PUBLIC_TEXT_R3: projected 3D grasp candidate.",
                "PUBLIC_TEXT_R4: executed grasp with identical dual-cam frames.",
                "PUBLIC_TEXT_R5_PRE_NUDGE: pausing to verify state.",
                "PUBLIC_TEXT_R6: released object cleanly.",
            ):
                self.assertNotIn("id", prefix_by_text[text_key])
            for cid in ("call_1_1", "call_2_1", "call_3_1", "call_4_1", "call_6_1"):
                self.assertNotIn("id", prefix_calls_by_cid[cid])

            # Continuation nudge in r5 reset in_evicted_turn=False, and no reasoning followed ->
            # server "id" MUST be preserved on post-nudge assistant message and call_5_1!
            self.assertEqual(
                prefix_by_text["PUBLIC_TEXT_R5_POST_NUDGE: resuming lift trajectory."].get("id"),
                "msg_5",
            )
            self.assertEqual(prefix_calls_by_cid["call_5_1"].get("id"), "fc_5_1")

            # 3. ALL reasoning items, server ids, and original images in keep_recent preserved untouched
            self.assertEqual(effective_items[handoff_idx + 1 :], items[cutoff_end:])
            recent_reasoning = [
                it for it in effective_items[handoff_idx + 1 :] if it.get("type") == "reasoning"
            ]
            self.assertEqual(len(recent_reasoning), 4)
            recent_calls = [
                it for it in effective_items[handoff_idx + 1 :] if it.get("type") in CALLS
            ]
            self.assertTrue(all(it.get("id", "").startswith("fc_") for it in recent_calls))

            # 4. Head-Pin (r1..r2) retains ALL original images in-place (3 images, 0 omitted)
            head_retained, head_omitted = _collect_retained_in_place_keys(
                effective_items,
                start_idx=hist.start,
                end_idx=head_prefix_end,
                round_range=range(1, head_rounds + 1),
                orig_items=items,
                history=hist,
            )
            self.assertEqual(len(head_retained), 3)
            self.assertEqual(head_omitted, [])

            # 5. Tail (r3..r6) retains ONLY select_keyframes_v2 selected frames (eid, camera, sha256)
            starts = (hist.start, *hist.ends)
            prefix_ev = [
                extract_round(items[starts[r - 1] : hist.ends[r - 1]], r)
                for r in range(1, cutoff + 1)
            ]
            pinned_keys = {
                kf.dedup_key
                for entry in prefix_ev[:head_rounds]
                for kf in entry.keyframes
            }
            expected_selected = select_keyframes_v2(
                prefix_ev,
                preserve_initial_frame=True,
                max_keyframes=10,
                max_milestone_keyframes=4,
                pinned_frame_keys=pinned_keys,
            )
            expected_tail_keys = [
                (sf.label["id"], str(sf.label["camera"]), str(sf.label["sha256"]))
                for sf in expected_selected
            ]
            tail_retained, tail_omitted = _collect_retained_in_place_keys(
                effective_items,
                start_idx=head_prefix_end,
                end_idx=handoff_idx,
                round_range=range(head_rounds + 1, cutoff + 1),
                orig_items=items,
                history=hist,
            )
            self.assertEqual(tail_retained, expected_tail_keys)

            # Verify duplicate PNG bytes across two cameras in r4 (grasp):
            # head_camera is retained in-place, left_camera (same sha256!) is omitted!
            dup_sha = image_hash(_img_part(_DUPLICATE_CAMERA_PNG_TAG))
            self.assertIn(("r4.1", "head_camera", dup_sha), tail_retained)
            self.assertNotIn(("r4.1", "left_camera", dup_sha), tail_retained)
            self.assertIn("[image omitted: r4.1 s4 left_camera]", tail_omitted)
            # r5 move image is also omitted (no doubled 'ss5' prefix!)
            self.assertIn("[image omitted: r5.1 s5 head_camera]", tail_omitted)
            self.assertEqual(dec.options["omitted_images"], len(tail_omitted))
            self.assertEqual(
                dec.options["retained_in_place_images"],
                len(head_retained) + len(tail_retained),
            )

            # 6. All tool args, tool output JSON payloads, and assistant public text 100% lossless
            self._assert_lossless_payloads_calls_and_public_text(
                items,
                effective_items,
                orig_prefix_slice=slice(hist.start, cutoff_end),
                proj_prefix_slice=slice(hist.start, handoff_idx),
            )

            # 7. checkpoint_msg at handoff_item_index is role="user", pure text, 0 images
            ckpt_msg = effective_items[handoff_idx]
            self.assertEqual(ckpt_msg.get("type"), "message")
            self.assertEqual(ckpt_msg.get("role"), "user")
            self.assertEqual(len(ckpt_msg["content"]), 1)
            self.assertEqual(ckpt_msg["content"][0].get("type"), "input_text")
            self.assertIn("Context checkpoint through round 6 (epoch 1)", ckpt_msg["content"][0]["text"])
            self.assertFalse(
                any(p.get("type") == "input_image" for p in ckpt_msg["content"])
            )

            # 8. kept_item_ids and dropped_item_ids disjoint, partition indexes, and dropped == evicted reasoning
            self.assertEqual(set(dec.kept_item_ids) & set(dec.dropped_item_ids), set())
            self.assertEqual(set(dec.kept_item_ids) | set(dec.dropped_item_ids), set(indexes))
            self.assertEqual(len(dec.kept_item_ids) + len(dec.dropped_item_ids), len(indexes))
            expected_dropped = tuple(
                indexes[i]
                for i in range(hist.start, cutoff_end)
                if items[i].get("type") == "reasoning"
            )
            self.assertEqual(dec.dropped_item_ids, expected_dropped)
            self.assertEqual(len(expected_dropped), 6)  # r1, r2, r3, r4, r5_pre, r6

    def test_fixed_round_in_place_pruning_invariants(self) -> None:
        items_10 = _build_rich_trajectory(
            10,
            boundary_rounds=(6,),
            include_continuation_nudge=False,
            filler_chars=200,
            head_filler_chars=100,
        )
        hist_10 = split_rounds(items_10)
        items_9 = items_10[: hist_10.ends[8]]
        indexes_10 = tuple(f"item_{i:04d}" for i in range(len(items_10)))

        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="native_pruning",
                trigger_policy="fixed_round",
                first_round=10,
                interval=4,
                keep_recent=4,
                preserve_initial_frame=True,
                max_keyframes=10,
                max_milestone_keyframes=4,
            )

            # Before first_round -> unchanged
            d9 = policy.select(ContextRequest({"model": "actor", "input": items_9}, thread_id="t_fix"))
            self.assertFalse(d9.truncated)
            self.assertEqual(d9.reason, "before_handoff")

            # At first_round=10 -> cutoff=6, head_rounds=0
            dec = policy.select(ContextRequest({"model": "actor", "input": items_10}, thread_id="t_fix"))
            self.assertTrue(dec.truncated)
            self.assertEqual(dec.reason, "memory_handoff")
            self.assertEqual(dec.options["cutoff"], 6)
            self.assertNotIn("head_rounds", dec.options)
            self.assertNotIn("head_prefix_end", dec.options)

            effective_items = list(dec.request.items)
            _assert_no_orphans(self, effective_items)

            handoff_idx = dec.options["handoff_item_index"]
            cutoff = dec.options["cutoff"]
            cutoff_end = hist_10.ends[cutoff - 1]

            # 0 reasoning items before checkpoint_msg
            self.assertFalse(
                any(it.get("type") == "reasoning" for it in effective_items[:handoff_idx])
            )

            # Server "id" stripped after evicted reasoning (r1..r4, r6), preserved on r5 (no reasoning)!
            prefix_by_text = {
                it["content"][0]["text"]: it
                for it in effective_items[hist_10.start : handoff_idx]
                if it.get("type") == "message" and it.get("role") == "assistant"
            }
            prefix_calls_by_cid = {
                it["call_id"]: it
                for it in effective_items[hist_10.start : handoff_idx]
                if it.get("type") in CALLS
            }
            self.assertNotIn("id", prefix_by_text["PUBLIC_TEXT_R1: captured initial dual-camera scene."])
            self.assertNotIn("id", prefix_calls_by_cid["call_4_1"])
            self.assertEqual(
                prefix_by_text["PUBLIC_TEXT_R5_NO_REASONING: direct move step."].get("id"),
                "msg_5",
            )
            self.assertEqual(prefix_calls_by_cid["call_5_1"].get("id"), "fc_5_1")

            # Keep-recent untouched
            self.assertEqual(effective_items[handoff_idx + 1 :], items_10[cutoff_end:])

            # Exact select_keyframes_v2 frame retention across r1..r6 (head_rounds=0)
            starts = (hist_10.start, *hist_10.ends)
            prefix_ev = [
                extract_round(items_10[starts[r - 1] : hist_10.ends[r - 1]], r)
                for r in range(1, cutoff + 1)
            ]
            expected_selected = select_keyframes_v2(
                prefix_ev,
                preserve_initial_frame=True,
                max_keyframes=10,
                max_milestone_keyframes=4,
            )
            expected_keys = [
                (sf.label["id"], str(sf.label["camera"]), str(sf.label["sha256"]))
                for sf in expected_selected
            ]
            retained, omitted = _collect_retained_in_place_keys(
                effective_items,
                start_idx=hist_10.start,
                end_idx=handoff_idx,
                round_range=range(1, cutoff + 1),
                orig_items=items_10,
                history=hist_10,
            )
            self.assertEqual(retained, expected_keys)
            # r2 crop_zoom, r4 left_camera (dup PNG!), and r5 move are omitted
            for eid, cam in (("r2.1", "head_camera"), ("r4.1", "left_camera"), ("r5.1", "head_camera")):
                self.assertTrue(
                    any(m.startswith(f"[image omitted: {eid} ") and m.endswith(f" {cam}]") for m in omitted),
                    f"Expected omission marker for {eid} {cam} in {omitted}",
                )
            self.assertEqual(dec.options["omitted_images"], len(omitted))
            self.assertEqual(dec.options["retained_in_place_images"], len(retained))

            # Lossless args, JSON payloads, assistant text
            self._assert_lossless_payloads_calls_and_public_text(
                items_10,
                effective_items,
                orig_prefix_slice=slice(hist_10.start, cutoff_end),
                proj_prefix_slice=slice(hist_10.start, handoff_idx),
            )

            # checkpoint_msg is user, pure text, 0 images
            ckpt_msg = effective_items[handoff_idx]
            self.assertEqual(ckpt_msg.get("role"), "user")
            self.assertEqual(len(ckpt_msg["content"]), 1)
            self.assertEqual(ckpt_msg["content"][0].get("type"), "input_text")
            self.assertIn("Context checkpoint through round 6:", ckpt_msg["content"][0]["text"])

            # kept/dropped partition == exact reasoning items in r1..r6 (5 reasoning items since r5 has none)
            self.assertEqual(set(dec.kept_item_ids) & set(dec.dropped_item_ids), set())
            self.assertEqual(set(dec.kept_item_ids) | set(dec.dropped_item_ids), set(indexes_10))
            expected_dropped = tuple(
                indexes_10[i]
                for i in range(hist_10.start, cutoff_end)
                if items_10[i].get("type") == "reasoning"
            )
            self.assertEqual(dec.dropped_item_ids, expected_dropped)
            self.assertEqual(len(expected_dropped), 5)

    def test_unmatched_keyframe_label_raises_value_error(self) -> None:
        items = _build_rich_trajectory(
            6,
            boundary_rounds=(6,),
            include_continuation_nudge=False,
            filler_chars=100,
        )
        hist = _split_rounds_hwm(items)
        real_sha = image_hash(_img_part(_DUPLICATE_CAMERA_PNG_TAG))

        bad_cases = (
            (
                "nonexistent_eid",
                [{"id": "r99.1", "camera": "head_camera", "sha256": real_sha}],
            ),
            (
                "wrong_camera",
                [{"id": "r4.1", "camera": "nonexistent_camera", "sha256": real_sha}],
            ),
            (
                "wrong_sha256",
                [{"id": "r4.1", "camera": "head_camera", "sha256": "0" * 64}],
            ),
        )
        for label, bad_labels in bad_cases:
            with self.subTest(case=label), self.assertRaisesRegex(
                ValueError, "Unmatched keyframe labels"
            ):
                prune_native_prefix(
                    items,
                    hist,
                    cutoff=6,
                    head_rounds=2,
                    kept_labels=bad_labels,
                    epoch=1,
                )


class TestNativePruningCheckpointAndKVCacheStability(unittest.TestCase):
    def test_disk_checkpoint_no_base64_and_tampering_raises_memory_policy_error(self) -> None:
        items = _build_rich_trajectory(
            10,
            boundary_rounds=(6,),
            include_continuation_nudge=True,
            filler_chars=4_000,
            head_filler_chars=100,
        )
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="native_pruning",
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
                pin_head_until_tool="crop_zoom",
                pin_head_max_rounds=2,
                pin_head_max_tokens=3_000,
            )
            req = ContextRequest({"model": "actor", "input": items}, thread_id="t_ckpt")
            dec = policy.select(req)
            self.assertTrue(dec.truncated)

            ckpt_path = (
                Path(directory) / dec.options["scope"] / f"{dec.options['checkpoint']}.json"
            )
            raw_json = ckpt_path.read_text(encoding="utf-8")
            self.assertNotIn("data:image/", raw_json)

            # Verify no raw base64 image payloads were serialized to disk
            for item in items:
                if item.get("type") in OUTPUTS:
                    for part in item.get("output") or []:
                        if isinstance(part, dict) and part.get("type") == "input_image":
                            b64_payload = part["image_url"].split(",", 1)[1]
                            self.assertNotIn(b64_payload, raw_json)

            ckpt_data = json.loads(raw_json)
            self.assertEqual(ckpt_data.get("mode"), "native_pruning")
            self.assertEqual(ckpt_data.get("head_rounds"), 2)
            self.assertIsInstance(ckpt_data.get("frames"), list)
            self.assertGreater(len(ckpt_data["frames"]), 0)

            # Tamper with mode -> explicit MemoryInputValidationError (subclass of MemoryPolicyError & ValueError)
            tampered_mode = {**ckpt_data, "mode": "structured_facts"}
            ckpt_path.write_text(json.dumps(tampered_mode), encoding="utf-8")
            with self.assertRaises(MemoryPolicyError) as ctx_mode:
                policy.select(req)
            self.assertIsInstance(ctx_mode.exception, MemoryInputValidationError)

            # Tamper with head_rounds -> explicit MemoryInputValidationError
            for bad_hr in (1, 0, True):
                tampered_hr = {**ckpt_data, "head_rounds": bad_hr}
                ckpt_path.write_text(json.dumps(tampered_hr), encoding="utf-8")
                with self.subTest(bad_head_rounds=bad_hr):
                    with self.assertRaises(MemoryPolicyError) as ctx_hr:
                        policy.select(req)
                    self.assertIsInstance(ctx_hr.exception, MemoryInputValidationError)

            # Restore valid checkpoint -> succeeds cleanly again
            ckpt_path.write_text(raw_json, encoding="utf-8")
            self.assertEqual(policy.select(req), dec)

    def test_intra_epoch_retry_and_consecutive_rounds_kv_cache_stability(self) -> None:
        items_10 = _build_rich_trajectory(
            10,
            boundary_rounds=(6,),
            include_continuation_nudge=True,
            filler_chars=4_000,
            head_filler_chars=100,
        )
        items_11 = [
            *items_10,
            *_move_round(
                11,
                snapshot_id="s11",
                native_steps=110,
                remaining_steps=150,
                state_version=11,
                filler="x" * 200,
                assistant_text="PUBLIC_TEXT_R11: steady progress.",
            ),
        ]
        items_12 = [
            *items_11,
            *_move_round(
                12,
                snapshot_id="s12",
                native_steps=120,
                remaining_steps=140,
                state_version=12,
                filler="x" * 200,
                assistant_text="PUBLIC_TEXT_R12: continuing within epoch 1.",
            ),
        ]

        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="native_pruning",
                trigger_policy="high_water_mark",
                soft_input_tokens=8_000,
                hard_input_tokens=80_000,
                soft_images=40,
                hard_images=60,
                keep_recent=4,
                min_rounds_between_handoffs=6,
                preserve_initial_frame=True,
                max_keyframes=10,
                max_milestone_keyframes=4,
                pin_head_until_tool="crop_zoom",
                pin_head_max_rounds=2,
                pin_head_max_tokens=3_000,
            )

            req10 = ContextRequest({"model": "actor", "input": items_10}, thread_id="t_intra")
            d10 = policy.select(req10)
            d10_retry = policy.select(req10)
            self.assertEqual(d10, d10_retry)
            self.assertTrue(d10.truncated)
            self.assertEqual(d10.options["epoch"], 1)

            d11 = policy.select(
                ContextRequest({"model": "actor", "input": items_11}, thread_id="t_intra")
            )
            d12 = policy.select(
                ContextRequest({"model": "actor", "input": items_12}, thread_id="t_intra")
            )
            self.assertEqual(d11.options["epoch"], 1)
            self.assertEqual(d12.options["epoch"], 1)

            ho_idx = d10.options["handoff_item_index"]
            self.assertEqual(d11.options["handoff_item_index"], ho_idx)
            self.assertEqual(d12.options["handoff_item_index"], ho_idx)

            p10 = json.dumps(list(d10.request.items[: ho_idx + 1]), sort_keys=True, ensure_ascii=False)
            p10_retry = json.dumps(
                list(d10_retry.request.items[: ho_idx + 1]), sort_keys=True, ensure_ascii=False
            )
            p11 = json.dumps(list(d11.request.items[: ho_idx + 1]), sort_keys=True, ensure_ascii=False)
            p12 = json.dumps(list(d12.request.items[: ho_idx + 1]), sort_keys=True, ensure_ascii=False)
            self.assertEqual(p10, p10_retry)
            self.assertEqual(p10, p11)
            self.assertEqual(p10, p12)

    def test_cross_epoch_head_pin_prefix_byte_identical_epoch1_to_epoch2(self) -> None:
        items_16 = _build_rich_trajectory(
            16,
            boundary_rounds=(6, 12),
            include_continuation_nudge=True,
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
                mode="native_pruning",
                trigger_policy="high_water_mark",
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

            prep9 = cm.prepare({"model": "actor", "input": items_9}, thread_id="t_cross")
            self.assertFalse(prep9.decision.truncated)
            cm.observe_response_usage(thread_id="t_cross", prepared=prep9, input_tokens=29_500)

            prep10 = cm.prepare({"model": "actor", "input": items_10}, thread_id="t_cross")
            d_e1 = prep10.decision
            self.assertTrue(d_e1.truncated)
            self.assertEqual(d_e1.options["epoch"], 1)
            self.assertEqual(d_e1.options["cutoff"], 6)
            self.assertEqual(d_e1.options["head_rounds"], 2)
            _assert_no_orphans(self, d_e1.request.items)

            head_end_e1 = d_e1.options["head_prefix_end"]
            e1_head_bytes = json.dumps(
                list(d_e1.request.items[:head_end_e1]), sort_keys=True, ensure_ascii=False
            )

            prep11 = cm.prepare({"model": "actor", "input": items_11}, thread_id="t_cross")
            self.assertEqual(prep11.decision.options["epoch"], 1)
            cm.observe_response_usage(thread_id="t_cross", prepared=prep11, input_tokens=29_500)

            prep16 = cm.prepare({"model": "actor", "input": items_16}, thread_id="t_cross")
            d_e2 = prep16.decision
            self.assertTrue(d_e2.truncated)
            self.assertEqual(d_e2.options["epoch"], 2)
            self.assertEqual(d_e2.options["cutoff"], 12)
            self.assertEqual(d_e2.options["head_rounds"], 2)
            _assert_no_orphans(self, d_e2.request.items)

            head_end_e2 = d_e2.options["head_prefix_end"]
            self.assertEqual(head_end_e1, head_end_e2)
            self.assertGreater(
                d_e2.options["handoff_item_index"],
                d_e1.options["handoff_item_index"],
            )

            e2_head_bytes = json.dumps(
                list(d_e2.request.items[:head_end_e2]), sort_keys=True, ensure_ascii=False
            )
            self.assertEqual(e1_head_bytes, e2_head_bytes)

            # Verify persisted epoch_schedule latches head_rounds across both epochs
            schedule = Checkpoints(Path(directory) / d_e2.options["scope"]).read("epoch_schedule")
            self.assertEqual(len(schedule["epochs"]), 2)
            for ep in schedule["epochs"]:
                self.assertEqual(ep["head_rounds"], 2)
                self.assertEqual(ep["head_digest"], hist_16.digests[1])


class TestNativePruningChatCompletionsRegression(unittest.TestCase):
    def test_responses_messages_and_validate_chat_messages_for_native_pruning(self) -> None:
        items = _build_rich_trajectory(
            10,
            boundary_rounds=(6,),
            include_continuation_nudge=True,
            filler_chars=4_000,
            head_filler_chars=100,
        )
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="native_pruning",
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
                pin_head_until_tool="crop_zoom",
                pin_head_max_rounds=2,
                pin_head_max_tokens=3_000,
            )
            dec = policy.select(
                ContextRequest(
                    {"model": "actor", "instructions": "Be a careful robot.", "input": items},
                    thread_id="t_chat",
                )
            )
            self.assertTrue(dec.truncated)
            self.assertEqual(dec.options["head_rounds"], 2)
            self.assertEqual(dec.options["cutoff"], 6)

            messages = responses_chat.responses_messages(None, list(dec.request.items))
            responses_chat._validate_chat_messages(messages)

            # Locate checkpoint_msg in converted Chat Completions messages
            ckpt_indices = [
                idx
                for idx, msg in enumerate(messages)
                if msg.get("role") == "user"
                and (
                    (isinstance(msg.get("content"), str) and "[Context checkpoint through round 6" in msg["content"])
                    or (
                        isinstance(msg.get("content"), list)
                        and any(
                            isinstance(p, dict)
                            and p.get("type") == "text"
                            and "[Context checkpoint through round 6" in p.get("text", "")
                            for p in msg["content"]
                        )
                    )
                )
            ]
            self.assertEqual(len(ckpt_indices), 1)
            ckpt_idx = ckpt_indices[0]
            ckpt_chat_msg = messages[ckpt_idx]
            self.assertEqual(ckpt_chat_msg["role"], "user")
            if isinstance(ckpt_chat_msg.get("content"), list):
                self.assertFalse(
                    any(p.get("type") == "image_url" for p in ckpt_chat_msg["content"])
                )

            before_ckpt = messages[:ckpt_idx]
            after_ckpt = messages[ckpt_idx + 1 :]

            # All assistant messages BEFORE checkpoint_msg have NO reasoning_content
            assistants_before = [m for m in before_ckpt if m.get("role") == "assistant"]
            self.assertGreaterEqual(len(assistants_before), 6)
            for msg in assistants_before:
                self.assertNotIn("reasoning_content", msg)

            # All retained in-place images remain inside role == "tool" messages
            expected_prefix_img_urls = [
                part["image_url"]
                for item in dec.request.items[: dec.options["handoff_item_index"]]
                if item.get("type") in OUTPUTS
                for part in (item.get("output") or [])
                if isinstance(part, dict) and part.get("type") == "input_image"
            ]
            self.assertEqual(
                len(expected_prefix_img_urls),
                dec.options["retained_in_place_images"],
            )
            tool_img_urls_before = [
                part["image_url"]["url"]
                for msg in before_ckpt
                if msg.get("role") == "tool" and isinstance(msg.get("content"), list)
                for part in msg["content"]
                if isinstance(part, dict) and part.get("type") == "image_url"
            ]
            non_tool_imgs_before = [
                part
                for msg in before_ckpt
                if msg.get("role") != "tool" and isinstance(msg.get("content"), list)
                for part in msg["content"]
                if isinstance(part, dict) and part.get("type") == "image_url"
            ]
            self.assertEqual(tool_img_urls_before, expected_prefix_img_urls)
            self.assertEqual(non_tool_imgs_before, [])

            # All assistant messages AFTER checkpoint_msg retain their reasoning_content
            assistants_after = [m for m in after_ckpt if m.get("role") == "assistant"]
            self.assertEqual(len(assistants_after), 4)
            for round_num, msg in zip((7, 8, 9, 10), assistants_after, strict=True):
                self.assertEqual(msg.get("reasoning_content"), f"reasoning_r{round_num}")

            # Recent tool images are preserved in role == "tool" messages after checkpoint_msg
            expected_recent_img_urls = [
                part["image_url"]
                for item in dec.request.items[dec.options["handoff_item_index"] + 1 :]
                if item.get("type") in OUTPUTS
                for part in (item.get("output") or [])
                if isinstance(part, dict) and part.get("type") == "input_image"
            ]
            tool_img_urls_after = [
                part["image_url"]["url"]
                for msg in after_ckpt
                if msg.get("role") == "tool" and isinstance(msg.get("content"), list)
                for part in msg["content"]
                if isinstance(part, dict) and part.get("type") == "image_url"
            ]
            self.assertEqual(tool_img_urls_after, expected_recent_img_urls)

            # End-to-end encode_request also validates cleanly
            encoded = responses_chat.encode_request(dec.request.body)
            responses_chat._validate_chat_messages(encoded.body["messages"])


class TestNativePruningReviewHardening(unittest.TestCase):
    """Targeted regression tests for edge cases surfaced during code review."""

    def test_snapshot_tag_formatting_role_only_messages_and_non_text_blocks(self):
        img_a = _img_part("hardening_a")
        img_b = _img_part("hardening_b")
        non_text_block = {"type": "input_file", "file_id": "file_123"}
        extra_img_block = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}

        items = [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Task"}]},
            # Round 1: reasoning followed by ROLE-ONLY assistant message (no "type": "message") + custom_tool_call
            {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "think 1"}]},
            {"id": "msg_role_only_1", "role": "assistant", "content": [{"type": "output_text", "text": "hi"}]},
            {"type": "custom_tool_call", "id": "ctc_1", "call_id": "c1", "name": "move", "input": "{}"},
            {
                "type": "custom_tool_call_output",
                "call_id": "c1",
                "output": [
                    {"type": "input_text", "text": json.dumps({"snapshot_id": 7, "image_cameras": ["head"]})},
                    img_a,
                    non_text_block,
                    extra_img_block,
                ],
            },
            # Role-only continuation nudge resets in_evicted_turn!
            {"role": "user", "content": CONTINUATION_NUDGE_PREFIX + " Continue."},
            # Round 2: NO reasoning before assistant/call -> IDs must be preserved!
            {"id": "msg_keep_2", "role": "assistant", "content": [{"type": "output_text", "text": "step 2"}]},
            {"type": "function_call", "id": "fc_keep_2", "call_id": "c2", "name": "move", "arguments": "{}"},
            {
                "type": "function_call_output",
                "call_id": "c2",
                "output": [
                    {"type": "input_text", "text": json.dumps({"snapshot_id": "", "image_cameras": ["wrist"]})},
                    img_b,
                ],
            },
        ]
        orig_snapshot = copy.deepcopy(items)
        hist = _split_rounds_hwm(items)
        res = prune_native_prefix(
            items,
            hist,
            cutoff=2,
            head_rounds=0,
            kept_labels=[],
            epoch=1,
        )
        # Caller items must not be mutated
        self.assertEqual(items, orig_snapshot)

        # Role-only assistant msg & custom_tool_call after evicted reasoning had id stripped
        asst1 = next(it for it in res.pruned_items if it.get("role") == "assistant" and it["content"][0]["text"] == "hi")
        self.assertNotIn("id", asst1)
        ctc1 = next(it for it in res.pruned_items if it.get("call_id") == "c1" and it.get("type") == "custom_tool_call")
        self.assertNotIn("id", ctc1)

        # Role-only user nudge reset in_evicted_turn so Round 2 kept its IDs
        asst2 = next(it for it in res.pruned_items if it.get("role") == "assistant" and it["content"][0]["text"] == "step 2")
        self.assertEqual(asst2.get("id"), "msg_keep_2")
        fc2 = next(it for it in res.pruned_items if it.get("call_id") == "c2" and it.get("type") == "function_call")
        self.assertEqual(fc2.get("id"), "fc_keep_2")

        # Integer snapshot_id=7 -> "s7", non-text dict preserved, image_url omitted
        out1 = next(it for it in res.pruned_items if it.get("call_id") == "c1" and it.get("type") == "custom_tool_call_output")["output"]
        self.assertIn(non_text_block, out1)
        out1_texts = "\n".join(b["text"] for b in out1 if b.get("type") == "input_text")
        self.assertIn("[image omitted: r1.1 s7 head]", out1_texts)
        self.assertIn("[image omitted: r1.1 s7 image_url]", out1_texts)
        self.assertFalse(any(b.get("type") in {"input_image", "image_url"} for b in out1))

        # Empty snapshot_id -> no stray "s"
        out2 = next(it for it in res.pruned_items if it.get("call_id") == "c2" and it.get("type") == "function_call_output")["output"]
        out2_texts = "\n".join(b["text"] for b in out2 if b.get("type") == "input_text")
        self.assertIn("[image omitted: r2.1 wrist]", out2_texts)

        # Duplicate kept_labels fail loudly (Counter enforcement)
        dup_lbl = {"id": "r1.1", "camera": "head", "sha256": image_hash(img_a)}
        with self.assertRaises(ValueError):
            prune_native_prefix(
                items,
                hist,
                cutoff=2,
                head_rounds=0,
                kept_labels=[dup_lbl, dup_lbl],
            )

        # build_checkpoint_message avoids awkward "all 1" / "all 0"
        msg_one = build_checkpoint_message(
            cutoff=4, epoch=1, head_rounds=1, head_images=1, kept_keyframes=1, omitted_images=1
        )["content"][0]["text"]
        self.assertIn("round 1 with 1 original image;", msg_one)
        self.assertNotIn("all 1", msg_one)
        msg_zero = build_checkpoint_message(
            cutoff=1, epoch=None, head_rounds=1, head_images=0, kept_keyframes=0, omitted_images=0
        )["content"][0]["text"]
        self.assertIn("round 1 with 0 original images;", msg_zero)
        self.assertNotIn("all 0", msg_zero)

    def test_missing_head_rounds_key_in_checkpoint_raises_when_head_rounds_zero(self):
        items = _build_rich_trajectory(10, include_continuation_nudge=False, head_filler_chars=100)
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="native_pruning",
                trigger_policy="fixed_round",
                first_round=6,
                interval=4,
                keep_recent=2,
                preserve_initial_frame=False,
                max_keyframes=None,
            )
            req = ContextRequest({"model": "actor", "input": items}, thread_id="t_missing_hr")
            dec = policy.select(req)
            self.assertTrue(dec.truncated)
            ckpt_path = Path(directory) / dec.options["scope"] / f"{dec.options['checkpoint']}.json"
            data = json.loads(ckpt_path.read_text(encoding="utf-8"))
            # Verify legacy selector stored frames in chronological order
            frame_rounds = [int(lbl["id"].split(".")[0][1:]) for lbl in data["frames"]]
            self.assertEqual(frame_rounds, sorted(frame_rounds))

            del data["head_rounds"]
            ckpt_path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(MemoryPolicyError):
                policy.select(req)


if __name__ == "__main__":
    unittest.main()
