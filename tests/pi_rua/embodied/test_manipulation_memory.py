"""Unit tests for Layer 2 manipulation memory, presentation inversion, and Wave C1 invariants."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from pi_rua.core.harness_spec import EffectiveBackendPolicy
from pi_rua.core.tool_contracts import TOOL_TAG_COMPLETION, ToolMetadata
from pi_rua.embodied.manipulation.memory import (
    ArmHoldingTracker,
    ManipulationMemoryAdapter,
    extract_round,
    has_measured_or_confirmed_fact,
    is_pure_intent,
)
from pi_rua.embodied.manipulation.memory import adapter as adapter_mod
from pi_rua.embodied.presentation import (
    EmbodiedScratchSnapshotRule,
    EmbodiedStaticFieldDedupRule,
    ManipulationTelemetryExtractor,
    ScratchSnapshotPromptContributor,
)
from pi_rua.runtime.agents.policy_compiler import BackendPolicyCompiler
from pi_rua.runtime.artifacts.contracts import SCRATCH_LATEST_SNAPSHOT_RELPATH
from pi_rua.runtime.context.history import (
    ContextRequest,
    MemoryInputValidationError,
    MemoryPolicyError,
)
from pi_rua.runtime.context.memory.contracts import (
    GenericMemoryDomainAdapter,
    MemoryRenderContext,
)
from pi_rua.runtime.context.policies.memory import (
    MemoryPolicy,
    _ThreadMemoryCache,
)
from pi_rua.runtime.context.projection import ProjectionContext
from pi_rua.runtime.context.prompt import PromptContext


def _img_part(tag: str) -> dict[str, str]:
    b64 = base64.b64encode(tag.encode("utf-8")).decode("ascii")
    return {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"}


def _make_round(
    round_idx: int,
    tool: str,
    args: dict,
    payload: dict,
    *,
    images: list[dict] | None = None,
    assistant_text: str | None = None,
) -> list[dict]:
    cid = f"call_{round_idx}_1"
    out_parts: list[dict] = list(images or [])
    out_parts.append({"type": "input_text", "text": json.dumps(payload)})
    items: list[dict] = []
    if assistant_text:
        items.append(
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": assistant_text}],
            }
        )
    items.extend(
        [
            {
                "type": "function_call",
                "name": f"mcp__pi_rua__{tool}",
                "arguments": json.dumps(args),
                "call_id": cid,
            },
            {"type": "function_call_output", "call_id": cid, "output": out_parts},
        ]
    )
    return items


class TestArmHoldingTrackerBugfixes(unittest.TestCase):
    def test_record_release_empty_list_does_not_release_all_arms(self) -> None:
        tracker = ArmHoldingTracker()
        tracker.record_grasp("left", acquired=True, pos=(0.1, 0.2, 0.8), token="tok_l")
        tracker.record_grasp("right", acquired=True, pos=(0.3, -0.2, 0.8), token="tok_r")
        self.assertTrue(tracker.is_holding("left"))
        self.assertTrue(tracker.is_holding("right"))

        # Explicit empty sequence must NOT release any held arms!
        outcome = tracker.record_release(arms=[])
        self.assertEqual(outcome.effective_arms, ())
        self.assertEqual(outcome.transported_arms, ())
        self.assertEqual(outcome.retracted_tokens, ())
        self.assertTrue(tracker.is_holding("left"))
        self.assertTrue(tracker.is_holding("right"))

    def test_record_release_rejects_bare_str_and_bytes(self) -> None:
        tracker = ArmHoldingTracker()
        tracker.record_grasp("left", acquired=True, pos=(0.1, 0.2, 0.8))

        with self.assertRaises(TypeError):
            tracker.record_release(arms="left")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            tracker.record_release(arms=b"left")  # type: ignore[arg-type]
        # Arm state remains intact after rejected calls
        self.assertTrue(tracker.is_holding("left"))

    def test_record_release_none_releases_all_and_explicit_subset_releases_only_target(self) -> None:
        tracker = ArmHoldingTracker()
        tracker.record_grasp("left", acquired=True, pos=(0.0, 0.0, 0.8), token="tok_l")
        tracker.record_grasp("right", acquired=True, pos=(0.2, 0.0, 0.8), token="tok_r")
        tracker.record_move_positions({"left": (0.1, 0.0, 0.8)})

        out_left = tracker.record_release(arms=["left"], positions={"left": (0.1, 0.0, 0.8)})
        self.assertEqual(out_left.effective_arms, ("left",))
        self.assertEqual(out_left.transported_arms, ("left",))
        self.assertFalse(tracker.is_holding("left"))
        self.assertTrue(tracker.is_holding("right"))

        out_all = tracker.record_release(arms=None)
        self.assertEqual(out_all.effective_arms, ("right",))
        self.assertFalse(tracker.any_holding())


class TestSinglePassTimelineAndDeterministicKeys(unittest.TestCase):
    def _sample_prefix(self):
        r1 = _make_round(
            1,
            "capture_scene",
            {},
            {
                "call_ok": True,
                "snapshot_id": "s1",
                "state": {
                    "native_steps": 0,
                    "state_version": 0,
                    "arms": {"left": {"control_pose": {"position": [0.0, 0.0, 0.9]}, "gripper": 0.99}},
                },
                "image_cameras": ["head_camera", "left_camera"],
            },
            images=[_img_part("r1_head"), _img_part("r1_left")],
        )
        r2 = _make_round(
            2,
            "grasp",
            {"arm": "left"},
            {
                "call_ok": True,
                "snapshot_id": "s2",
                "state": {
                    "native_steps": 15,
                    "state_version": 1,
                    "arms": {"left": {"control_pose": {"position": [0.1, 0.05, 0.8]}, "gripper": 0.42}},
                },
                "feedback": {
                    "action": "grasp",
                    "stop_reason": "gripper_settled",
                    "steps_executed": 5,
                    "arms": {"left": {"opening_status": "stalled"}},
                },
                "image_cameras": ["head_camera"],
            },
            images=[_img_part("r2_grasp")],
            assistant_text="Confirmed cube grasped at [0.100, 0.050, 0.800].",
        )
        r3 = _make_round(
            3,
            "move",
            {"arm": "left", "position": [0.1, 0.05, 0.92]},
            {
                "call_ok": True,
                "snapshot_id": "s3",
                "state": {
                    "native_steps": 30,
                    "state_version": 2,
                    "arms": {"left": {"control_pose": {"position": [0.1, 0.05, 0.92]}, "gripper": 0.42}},
                },
                "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
                "image_cameras": ["head_camera"],
            },
            images=[_img_part("r3_move")],
        )
        return [
            extract_round(r1, 1, round_digest="dig_r1"),
            extract_round(r2, 2, round_digest="dig_r2"),
            extract_round(r3, 3, round_digest="dig_r3"),
        ]

    def test_single_pass_timeline_cache_replays_once_across_selection_and_both_renderers(self) -> None:
        prefix = self._sample_prefix()
        adapter = ManipulationMemoryAdapter()

        with patch.object(
            adapter_mod,
            "build_manipulation_timeline",
            wraps=adapter_mod.build_manipulation_timeline,
        ) as spy_build:
            selected = adapter.select_keyframes(
                prefix,
                preserve_initial_frame=True,
                max_keyframes=6,
                max_milestone_keyframes=2,
            )
            res_card = adapter.render_structured_facts(
                MemoryRenderContext(
                    prefix_rounds=tuple(prefix),
                    selected_keyframes=selected,
                    card_layout="text_then_frames",
                )
            )
            res_inter = adapter.render_structured_facts(
                MemoryRenderContext(
                    prefix_rounds=tuple(prefix),
                    selected_keyframes=selected,
                    card_layout="interleaved_timeline",
                )
            )
            self.assertEqual(spy_build.call_count, 1)
            self.assertIn("[1. Robot State Snapshot]", res_card.plain_text)
            self.assertIn("[4. Archived Key Timeline", res_inter.plain_text)

    def test_deterministic_round_seq_keys_independent_of_object_identity(self) -> None:
        prefix_a = self._sample_prefix()
        prefix_b = self._sample_prefix()
        self.assertIsNot(prefix_a[0].records[0], prefix_b[0].records[0])
        self.assertIsNot(prefix_a[0].keyframes[0], prefix_b[0].keyframes[0])

        self.assertEqual(prefix_a[0].records[0].record_key, (1, 0))
        self.assertEqual(prefix_b[0].records[0].record_key, (1, 0))
        self.assertEqual([kf.frame_key for kf in prefix_a[0].keyframes], [(1, 0), (1, 1)])
        self.assertEqual([kf.frame_key for kf in prefix_b[0].keyframes], [(1, 0), (1, 1)])
        self.assertEqual(
            [kf.dedup_key for kf in prefix_a[0].keyframes],
            [kf.dedup_key for kf in prefix_b[0].keyframes],
        )

        adapter = ManipulationMemoryAdapter()
        sel_a = adapter.select_keyframes(prefix_a, max_keyframes=6, max_milestone_keyframes=2)
        sel_b = adapter.select_keyframes(prefix_b, max_keyframes=6, max_milestone_keyframes=2)
        self.assertEqual([f.frame_key for f in sel_a], [f.frame_key for f in sel_b])
        self.assertEqual([dict(f.label) for f in sel_a], [dict(f.label) for f in sel_b])

        card_a = adapter.render_structured_facts(
            MemoryRenderContext(prefix_rounds=tuple(prefix_a), selected_keyframes=sel_a)
        )
        card_b = adapter.render_structured_facts(
            MemoryRenderContext(prefix_rounds=tuple(prefix_b), selected_keyframes=sel_b)
        )
        self.assertEqual(card_a.plain_text, card_b.plain_text)
        self.assertEqual(card_a.cited_evidence_ids, card_b.cited_evidence_ids)


class TestNoteFilterTightenedRegexes(unittest.TestCase):
    def test_declarative_now_observation_is_not_pure_intent(self) -> None:
        self.assertFalse(is_pure_intent("Now a red block is visible on the left."))
        self.assertFalse(is_pure_intent("Now the mug rim sits clearly inside the tray."))

    def test_explicit_pre_action_and_first_person_intent_is_pure_intent(self) -> None:
        self.assertTrue(is_pure_intent("Now closing the gripper gently."))
        self.assertTrue(is_pure_intent("I will now move left to approach."))
        self.assertTrue(is_pure_intent("Let me inspect the scene first."))

    def test_task_overfit_strings_removed_while_measured_facts_preserved(self) -> None:
        self.assertFalse(has_measured_or_confirmed_fact("can 1 done"))
        self.assertFalse(has_measured_or_confirmed_fact("route works"))
        self.assertTrue(
            has_measured_or_confirmed_fact(
                "Confirmed cube gripped cleanly at (0.120, -0.050, 0.850) m."
            )
        )


class TestMemoryDomainAdapterDIAndCacheIsolation(unittest.TestCase):
    def _build_episode(self) -> list[dict]:
        items: list[dict] = [{"role": "user", "content": "Complete task."}]
        for r in range(1, 9):
            items.extend(
                _make_round(
                    r,
                    "capture_scene" if r == 1 else "move",
                    {"arm": "left"},
                    {
                        "call_ok": True,
                        "snapshot_id": f"s{r}",
                        "state": {
                            "native_steps": r * 5,
                            "state_version": r,
                            "arms": {"left": {"control_pose": {"position": [0.1, 0.0, 0.8]}, "gripper": 0.5}},
                        },
                        "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
                        "image_cameras": ["head_camera"],
                    },
                    images=[_img_part(f"ep_r{r}")],
                )
            )
        return items

    def test_generic_vs_manipulation_adapter_dependency_injection(self) -> None:
        items = self._build_episode()
        with TemporaryDirectory() as d_gen, TemporaryDirectory() as d_manip:
            p_generic = MemoryPolicy(
                directory=d_gen,
                mode="structured_facts",
                trigger_policy="fixed_round",
                first_round=6,
                interval=4,
                keep_recent=2,
            )
            self.assertIsInstance(p_generic.adapter, GenericMemoryDomainAdapter)
            dec_gen = p_generic.select(ContextRequest({"model": "actor", "input": items}, thread_id="t_g"))
            self.assertTrue(dec_gen.truncated)
            gen_text = dec_gen.request.items[1]["content"][0]["text"]
            self.assertIn("Historical memory through round", gen_text)
            self.assertNotIn("Historical robot memory", gen_text)

            p_manip = MemoryPolicy(
                directory=d_manip,
                domain_adapter=ManipulationMemoryAdapter(),
                mode="structured_facts",
                trigger_policy="fixed_round",
                first_round=6,
                interval=4,
                keep_recent=2,
            )
            self.assertIsInstance(p_manip.adapter, ManipulationMemoryAdapter)
            dec_manip = p_manip.select(ContextRequest({"model": "actor", "input": items}, thread_id="t_m"))
            self.assertTrue(dec_manip.truncated)
            manip_text = dec_manip.request.items[1]["content"][0]["text"]
            self.assertIn("Historical robot memory", manip_text)
            self.assertIn("[1. Robot State Snapshot]", manip_text)

    def test_thread_memory_cache_isolation_and_lru_eviction(self) -> None:
        cache = _ThreadMemoryCache(max_threads=32)
        items_a = [{"role": "user", "content": "A"}]
        items_b = [{"role": "user", "content": "B"}]
        cache.observe_usage("t_a", items_a, 1000)
        cache.observe_usage("t_b", items_b, 2000)

        tok_a, src_a = cache.resolve_usage_tokens("t_a", items_a, 10)
        tok_b, src_b = cache.resolve_usage_tokens("t_b", items_b, 10)
        self.assertEqual((tok_a, src_a), (1000, "usage_delta"))
        self.assertEqual((tok_b, src_b), (2000, "usage_delta"))

        # Touch t_a so it becomes MRU, then insert 31 new threads -> t_b evicted, t_a survives!
        cache.get_entry("t_a")
        for idx in range(31):
            cache.get_entry(f"t_extra_{idx}")
        self.assertEqual(cache.thread_count(), 32)
        self.assertEqual(cache.resolve_usage_tokens("t_a", items_a, 10), (1000, "usage_delta"))
        self.assertEqual(cache.resolve_usage_tokens("t_b", items_b, 10), (10, "estimate"))

    def test_input_validation_error_vs_uncaught_internal_bug_propagation(self) -> None:
        with TemporaryDirectory() as directory:
            policy = MemoryPolicy(
                directory=directory,
                domain_adapter=ManipulationMemoryAdapter(),
                mode="structured_facts",
                trigger_policy="fixed_round",
                first_round=6,
                interval=4,
                keep_recent=2,
            )
            # Explicit caller validation error -> MemoryInputValidationError (subclass of MemoryPolicyError)
            bad_req = ContextRequest({"model": "actor", "input": ["not_a_dict"]}, thread_id="t_val")
            with self.assertRaises(MemoryInputValidationError) as ctx_val:
                policy.select(bad_req)
            self.assertIsInstance(ctx_val.exception, MemoryPolicyError)

            # Unexpected internal adapter bug -> propagates uncaught (NOT masked into MemoryPolicyError!)
            class _BuggyAdapter(ManipulationMemoryAdapter):
                def extract_round(self, *args, **kwargs):
                    raise TypeError("unexpected internal adapter bug")

            buggy_policy = MemoryPolicy(
                directory=directory,
                domain_adapter=_BuggyAdapter(),
                mode="structured_facts",
                trigger_policy="fixed_round",
                first_round=6,
                interval=4,
                keep_recent=2,
            )
            with self.assertRaisesRegex(TypeError, "unexpected internal adapter bug"):
                buggy_policy.select(
                    ContextRequest({"model": "actor", "input": self._build_episode()}, thread_id="t_bug")
                )


class TestPresentationRulesTelemetryAndPolicyCompiler(unittest.TestCase):
    def test_scratch_snapshot_prompt_contributor(self) -> None:
        contributor = ScratchSnapshotPromptContributor()
        with TemporaryDirectory() as tmp:
            session_dir = Path(tmp)
            ctx_disabled = PromptContext(
                integration_name="libero",
                task="Pick up red mug.",
                episode=SimpleNamespace(state=SimpleNamespace(arms={"left": {}})),
                session_dir=session_dir,
                observation_artifact_enabled=False,
                allow_storage_access=True,
                can_execute_shell=True,
            )
            self.assertIsNone(contributor.contribute(ctx_disabled))

            ctx_enabled = PromptContext(
                integration_name="libero",
                task="Pick up red mug.",
                episode=SimpleNamespace(state=SimpleNamespace(arms={"left": {}})),
                session_dir=session_dir,
                observation_artifact_enabled=True,
                allow_storage_access=True,
                can_execute_shell=True,
                presentation_mode="compact",
                tool_names=("capture_scene", "move", "locate"),
            )
            contrib = contributor.contribute(ctx_enabled)
            self.assertIsNotNone(contrib)
            assert contrib is not None
            self.assertIn("latest_snapshot.json", contrib.system)
            self.assertIn("snap_tools.py", contrib.system)
            self.assertIn("state.arms[arm].pose", contrib.system)

            ctx_raw = PromptContext(
                integration_name="libero",
                task="Pick up red mug.",
                episode=SimpleNamespace(state=SimpleNamespace(arms={"left": {}})),
                session_dir=session_dir,
                observation_artifact_enabled=True,
                allow_storage_access=True,
                can_execute_shell=False,
                presentation_mode="raw",
                tool_names=("capture_scene",),
            )
            contrib_raw = contributor.contribute(ctx_raw)
            self.assertIsNotNone(contrib_raw)
            assert contrib_raw is not None
            self.assertNotIn("state.arms[arm].pose", contrib_raw.system)

    def test_scratch_snapshot_rule_and_per_instance_static_field_dedup_isolation(self) -> None:
        with TemporaryDirectory() as tmp:
            session_dir = Path(tmp)
            snap_rule = EmbodiedScratchSnapshotRule()
            meta = ToolMetadata(
                tags=frozenset({"produces_snapshot"}),
            )
            ctx = ProjectionContext(
                tool_name="capture_scene",
                tool_metadata=meta,
                result_id="res_1",
                delivery_context="live",
                omit_image_path=False,
                session_dir=session_dir,
                write_observation_artifact=True,
                dedup_static_fields=True,
                is_passthrough=False,
                call_succeeded=True,
            )
            payload = {
                "snapshot_id": "s1",
                "state_version": 1,
                "state": {"arms": {"left": {"metadata": {"hand_geometry": {"span_m": 0.08}}}}},
                "camera_calibration": {"head": {"intrinsic_K": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}},
            }
            snap_rule.apply(payload, ctx)
            snap_file = session_dir / SCRATCH_LATEST_SNAPSHOT_RELPATH
            self.assertTrue(snap_file.is_file())
            saved = json.loads(snap_file.read_text(encoding="utf-8"))
            self.assertEqual(saved["snapshot_id"], "s1")
            self.assertEqual(saved["state_version"], 1)

            # Two distinct EmbodiedStaticFieldDedupRule instances MUST maintain isolated dedup state!
            dedup_ep1 = EmbodiedStaticFieldDedupRule()
            dedup_ep2 = EmbodiedStaticFieldDedupRule()
            p1_first = json.loads(json.dumps(payload))
            p1_second = json.loads(json.dumps(payload))
            p2_first = json.loads(json.dumps(payload))

            dedup_ep1.apply(p1_first, ctx)
            self.assertIn("camera_calibration", p1_first)
            dedup_ep1.apply(p1_second, ctx)
            self.assertNotIn("camera_calibration", p1_second)

            # Independent instance dedup_ep2 has NOT seen the calibration yet!
            dedup_ep2.apply(p2_first, ctx)
            self.assertIn("camera_calibration", p2_first)

    def test_manipulation_telemetry_extractor(self) -> None:
        extractor = ManipulationTelemetryExtractor()
        pt = extractor.extract_point(
            "move",
            {
                "state": {
                    "native_steps": 42,
                    "arms": {
                        "arm": {
                            "control_pose": {"position": [0.123456, -0.25, 0.875]},
                            "gripper": 0.51234,
                            "gripper_command": 0.5,
                        }
                    },
                },
                "feedback": {
                    "pose_reached": True,
                    "position_error_m": 0.004321,
                    "stop_reason": "pose_reached",
                },
            },
        )
        self.assertIsNotNone(pt)
        assert pt is not None
        self.assertEqual(pt["step"], 42)
        self.assertEqual(pt["eef_pos"], [0.12346, -0.25, 0.875])
        self.assertAlmostEqual(pt["gripper"], 0.5123)
        self.assertTrue(pt["pose_reached"])
        self.assertEqual(pt["stop_reason"], "pose_reached")

    def test_backend_policy_compiler_codex_and_claude_code(self) -> None:
        codex_policy = EffectiveBackendPolicy(
            backend="codex",
            sdk_tools_mode="allowlist",
            allowed_native_tools=("view_image",),
            can_execute_shell=False,
            can_read_files=False,
            lockdown_native_sandbox=True,
        )
        compiled_codex = BackendPolicyCompiler.compile_codex(
            codex_policy,
            native_skills_enabled=True,
        )
        self.assertFalse(compiled_codex.allow_shell)
        self.assertTrue(compiled_codex.allow_view_image)
        self.assertIn("features.shell_tool=false", compiled_codex.config_overrides)
        self.assertIn("features.view_image=true", compiled_codex.config_overrides)
        self.assertIn('sandbox_mode="read-only"', compiled_codex.config_overrides)
        self.assertIn("features.skills=true", compiled_codex.config_overrides)
        self.assertEqual(compiled_codex.gateway_allowed_native_tools, frozenset({"view_image"}))

        claude_policy = EffectiveBackendPolicy(
            backend="claude_code",
            sdk_tools_mode="allowlist",
            allowed_native_tools=("Read",),
            can_execute_shell=False,
            can_read_files=True,
            lockdown_native_sandbox=True,
        )
        compiled_claude = BackendPolicyCompiler.compile_claude_code(
            claude_policy,
            allowed_mcp_names=frozenset({"mcp__pi_rua__finish"}),
            native_skills_enabled=False,
        )
        self.assertEqual(compiled_claude.allowed_native_tools, ("Read",))
        self.assertIn("Bash", compiled_claude.disallowed_native_tools)
        self.assertEqual(compiled_claude.allowed_mcp_tools, ("mcp__pi_rua__finish",))
        self.assertEqual(compiled_claude.gateway_allowed_native_tools, frozenset({"Read"}))

        # Sanity check completion tool tag constant exists in Layer 0
        self.assertEqual(TOOL_TAG_COMPLETION, "completion")

    def test_embodied_init_registers_manipulation_lazily_without_numpy(self) -> None:
        code = (
            "import sys\n"
            "import pi_rua.embodied\n"
            "assert 'numpy' not in sys.modules, 'numpy eagerly imported'\n"
            "assert 'pi_rua.embodied.manipulation' not in sys.modules, 'manipulation eagerly imported'\n"
            "from pi_rua.runtime.context.memory.contracts import get_memory_domain_adapter\n"
            "try:\n"
            "    get_memory_domain_adapter('does_not_exist_adapter')\n"
            "    raise AssertionError('Expected KeyError for unknown explicit adapter name')\n"
            "except KeyError:\n"
            "    pass\n"
            "adapter = get_memory_domain_adapter('manipulation')\n"
            "assert adapter.name == 'manipulation', adapter.name\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")

    def test_extract_single_arm_summary_preserves_falsy_zero_opening_m(self) -> None:
        # gripper_opening_m == 0.0 must be preserved and MUST NOT fall through to arm_fb['opening_m']=0.08!
        arm_state = {
            "control_pose": {"position": [0.1, 0.2, 0.3]},
            "metadata": {"gripper_opening_m": 0.0},
            "opening_status": "closed",
        }
        arm_fb = {"actual_opening_m": 0.08, "opening_m": 0.09}
        summary = adapter_mod._extract_single_arm_summary(arm_state, arm_fb)
        self.assertEqual(summary["opening_m"], 0.0)

    def test_manipulation_liveness_raw_and_round_fallback_parity(self) -> None:
        adapter = ManipulationMemoryAdapter()

        def _round_ev(round_idx: int, tool: str, args: dict, payload: dict):
            return extract_round(_make_round(round_idx, tool, args, payload), round_idx)

        # 1. state.ended=True -> env_ended on BOTH raw and round-fallback paths
        r_state_ended_items = _make_round(
            1,
            "move",
            {},
            {"call_ok": True, "state": {"ended": True, "remaining_steps": 5}},
        )
        r_state_ended = extract_round(r_state_ended_items, 1)
        live_raw = adapter.inspect_liveness(rounds=(), raw_items=r_state_ended_items)
        live_rnd = adapter.inspect_liveness(rounds=[r_state_ended], raw_items=())
        self.assertEqual(live_raw.phase, "env_ended")
        self.assertEqual(live_rnd.phase, "env_ended")
        self.assertEqual(live_raw.terminal_reason, "env_ended")
        self.assertEqual(live_rnd.terminal_reason, "env_ended")

        # 2. feedback.stop_reason == "native_end" -> env_ended on BOTH paths
        r_native_items = _make_round(
            1,
            "move",
            {},
            {"call_ok": True, "feedback": {"stop_reason": "native_end"}},
        )
        r_native_end = extract_round(r_native_items, 1)
        self.assertEqual(adapter.inspect_liveness(rounds=(), raw_items=r_native_items).phase, "env_ended")
        self.assertEqual(adapter.inspect_liveness(rounds=[r_native_end], raw_items=()).phase, "env_ended")

        # 3. remaining_subtask_steps == 0 (falsy zero!) -> env_ended on BOTH paths
        r_zero_items = _make_round(
            1,
            "move",
            {},
            {"call_ok": True, "state": {"remaining_subtask_steps": 0, "remaining_steps": 50}},
        )
        r_zero_rem = extract_round(r_zero_items, 1)
        self.assertEqual(adapter.inspect_liveness(rounds=(), raw_items=r_zero_items).phase, "env_ended")
        self.assertEqual(adapter.inspect_liveness(rounds=[r_zero_rem], raw_items=()).phase, "env_ended")

        # 4. submit_subtask(ended=False, remaining_subtask_steps=0) -> env_ended on BOTH paths
        r_sub_zero_items = _make_round(
            2,
            "submit_subtask",
            {"summary": "done 1"},
            {"call_ok": True, "ended": False, "state": {"remaining_subtask_steps": 0}},
        )
        r_sub_zero = extract_round(r_sub_zero_items, 2)
        self.assertEqual(
            adapter.inspect_liveness(rounds=(), raw_items=r_sub_zero_items).phase, "env_ended"
        )
        self.assertEqual(
            adapter.inspect_liveness(rounds=[r_sub_zero], raw_items=()).phase, "env_ended"
        )

        # 5. submit_subtask(ended=False, remaining_subtask_steps=15) resets earlier ended state on BOTH paths
        r_sub_reset_items = _make_round(
            2,
            "submit_subtask",
            {"summary": "done 1"},
            {"call_ok": True, "ended": False, "state": {"remaining_subtask_steps": 15}},
        )
        r_sub_reset = extract_round(r_sub_reset_items, 2)
        self.assertEqual(
            adapter.inspect_liveness(rounds=(), raw_items=r_zero_items + r_sub_reset_items).phase,
            "active",
        )
        self.assertEqual(
            adapter.inspect_liveness(rounds=[r_zero_rem, r_sub_reset], raw_items=()).phase,
            "active",
        )

        # 6. submit_subtask(ended=True) -> finalized on BOTH paths
        r_sub_done = _round_ev(3, "submit_subtask", {"summary": "final"}, {"call_ok": True, "ended": True})
        live_sub_done = adapter.inspect_liveness(rounds=[r_zero_rem, r_sub_done], raw_items=())
        self.assertEqual(live_sub_done.phase, "finalized")
        self.assertEqual(live_sub_done.terminal_reason, "submit_subtask")

    def test_select_keyframes_excludes_skip_rounds_from_milestones_and_lookahead(self) -> None:
        adapter = ManipulationMemoryAdapter()
        # Round 1: initial capture_scene
        r1 = extract_round(
            _make_round(
                1,
                "capture_scene",
                {},
                {"call_ok": True, "snapshot_id": "s1", "state_version": 1},
                images=[_img_part("img_r1")],
            ),
            1,
        )
        # Round 2: frameless grasp milestone (would look ahead to r3 if r3 wasn't skipped!)
        r2 = extract_round(
            _make_round(
                2,
                "grasp",
                {},
                {
                    "call_ok": True,
                    "state_version": 2,
                    "state": {"arms": {"arm": {"opening_m": 0.02, "opening_status": "holding"}}},
                    "feedback": {"grasp_acquired": True, "stop_reason": "contact_hold"},
                },
            ),
            2,
        )
        # Round 3: capture_scene right after grasp, BUT in skip_rounds!
        r3 = extract_round(
            _make_round(
                3,
                "capture_scene",
                {},
                {"call_ok": True, "snapshot_id": "s3", "state_version": 2},
                images=[_img_part("img_r3")],
            ),
            3,
        )
        # Round 4: another grasp milestone with image, also in skip_rounds!
        r4 = extract_round(
            _make_round(
                4,
                "grasp",
                {},
                {
                    "call_ok": True,
                    "state_version": 3,
                    "state": {"arms": {"arm": {"opening_m": 0.01, "opening_status": "holding"}}},
                    "feedback": {"grasp_acquired": True, "stop_reason": "contact_hold"},
                },
                images=[_img_part("img_r4")],
            ),
            4,
        )
        selected = adapter.select_keyframes(
            [r1, r2, r3, r4],
            max_keyframes=4,
            max_milestone_keyframes=2,
            skip_rounds=frozenset({3, 4}),
        )
        selected_rounds = {kf.round_index for kf in selected}
        # Skipped rounds 3 and 4 MUST NOT appear in selected keyframes via milestone or lookahead
        self.assertNotIn(3, selected_rounds)
        self.assertNotIn(4, selected_rounds)
        self.assertIn(1, selected_rounds)


if __name__ == "__main__":
    unittest.main()
