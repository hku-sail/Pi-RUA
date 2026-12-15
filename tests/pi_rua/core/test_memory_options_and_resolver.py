"""Unit tests for mode-structured MemoryOptions, resolver fixes, policy inversion, and gripper_status fix."""

from __future__ import annotations

import unittest

from pydantic import ValidationError

from pi_rua.core.canonical import canonical_harness_dict
from pi_rua.core.harness_spec import (
    AgentPolicy,
    AuxLlmConfig,
    ClaudeCodeBackendOptions,
    FixedRoundTrigger,
    HarnessSpec,
    HeadPinConfig,
    HighWaterMarkTrigger,
    KeyframeRetentionConfig,
    MemoryOptions,
    SdkToolsPolicy,
)
from pi_rua.core.resolver import (
    BackendPolicyResolverProtocol,
    DefaultBackendPolicyResolver,
    merge_harness_dicts,
    resolve_harness,
)
from pi_rua.embodied.manipulation.memory.gripper_status import ArmHoldingTracker
from pi_rua.embodied.registry import default_tool_config_registry
from pi_rua.runtime.agents.policy import BackendPolicyResolver


def _base_protocol(**overrides: object) -> dict[str, object]:
    raw: dict[str, object] = {
        "schema_version": 2,
        "name": "test_proto",
        "agent": {"backend": "codex", "sdk_tools": {"mode": "mcp_only"}},
        "prompts": {
            "core_file": "context/prompts/core.md",
            "system_files": [],
        },
        "skills": {"enabled": False},
        "mcp_tools": {
            "view_env_state": True,
            "capture_scene": True,
            "locate": {"enabled": True, "methods": "auto", "epipolar_guidance": True},
            "crop_zoom": {"enabled": True, "batch_boxes": True},
            "move": True,
            "grasp": True,
            "release": True,
            "hold": True,
            "finish": True,
        },
        "sensors": {
            "cameras": ["agentview", "robot0_eye_in_hand"],
            "image_size": 256,
            "depth": False,
            "calibration": {"intrinsics": True, "extrinsics": True},
        },
        "execution": {
            "context_policy": "identity",
        },
    }
    raw.update(overrides)
    return raw


class MemoryOptionsAndResolverTests(unittest.TestCase):
    def test_memory_options_flat_and_structured_are_equivalent_and_arbitrary_until_tool_allowed(self) -> None:
        flat = MemoryOptions.model_validate(
            {
                "mode": "structured_facts",
                "keep_recent": 6,
                "trigger_policy": "high_water_mark",
                "soft_input_tokens": 120_000,
                "hard_input_tokens": 160_000,
                "soft_images": 36,
                "hard_images": 48,
                "min_rounds_between_handoffs": 10,
                "pin_head_until_tool": "custom_inspect_tool",
                "pin_head_max_rounds": 2,
                "pin_head_max_tokens": 8_000,
                "preserve_initial_frame": True,
                "max_keyframes": 4,
                "card_layout": "interleaved_timeline",
            }
        )
        structured = MemoryOptions(
            mode="structured_facts",
            trigger=HighWaterMarkTrigger(
                keep_recent=6,
                soft_input_tokens=120_000,
                hard_input_tokens=160_000,
                soft_images=36,
                hard_images=48,
                min_rounds_between_handoffs=10,
                head_pin=HeadPinConfig(
                    until_tool="custom_inspect_tool",
                    max_rounds=2,
                    max_tokens=8_000,
                ),
            ),
            keyframes=KeyframeRetentionConfig(
                preserve_initial_frame=True,
                max_keyframes=4,
            ),
            card_layout="interleaved_timeline",
        )
        self.assertEqual(flat, structured)
        self.assertEqual(canonical_harness_dict(flat), canonical_harness_dict(structured))
        self.assertEqual(flat.pin_head_until_tool, "custom_inspect_tool")
        self.assertEqual(flat.trigger.policy, "high_water_mark")

        # Whitespace-only until_tool is rejected.
        with self.assertRaises(ValidationError):
            HeadPinConfig(until_tool="   ")

        # Bool rejected on min_remaining_ratio_for_handoff with float message.
        with self.assertRaises(ValidationError) as ctx:
            HighWaterMarkTrigger(min_remaining_ratio_for_handoff=True)  # type: ignore[arg-type]
        self.assertIn("not valid numbers", str(ctx.exception))

        # Nested AuxLlmConfig supports both canonical and short field names.
        notes_mem = MemoryOptions(
            mode="notes",
            trigger=FixedRoundTrigger(first_round=24, interval=16),
            aux=AuxLlmConfig(aux_model="my-aux-model", aux_effort="low"),
        )
        self.assertEqual(notes_mem.aux_model, "my-aux-model")
        self.assertEqual(notes_mem.aux_effort, "low")

    def test_merge_harness_dicts_scalar_false_clears_enabled_only_suboptions(self) -> None:
        reg = default_tool_config_registry()
        base = _base_protocol()
        merged = merge_harness_dicts(
            base,
            {"mcp_tools": {"crop_zoom": False, "locate": False}},
            tool_registry=reg,
        )
        self.assertEqual(merged["mcp_tools"]["crop_zoom"], {"enabled": False})
        self.assertEqual(merged["mcp_tools"]["locate"], {"enabled": False})

        resolved = resolve_harness(
            base,
            harness_overrides={"mcp_tools": {"crop_zoom": False, "locate": False}},
            tool_registry=reg,
        )
        self.assertFalse(resolved.mcp_tools.config_for("crop_zoom").enabled)
        self.assertFalse(resolved.mcp_tools.config_for("locate").enabled)

        # Non-mapping override fails loudly with TypeError.
        with self.assertRaises(TypeError):
            merge_harness_dicts(base, "not-a-dict", tool_registry=reg)  # type: ignore[arg-type]

    def test_context_options_complete_validation_and_policy_switch_merge(self) -> None:
        reg = default_tool_config_registry()
        # Every previously unchecked ContextWindowOptions field must fail under identity/memory.
        for bad_opt in (
            {"keep_recent_blocks": 6},
            {"keep_observation_blocks": 2},
            {"min_recent_tool_images": 5},
            {"image_eviction_batch_size": 10},
            {"reasoning_eviction_batch_size": 4},
        ):
            proto = _base_protocol(
                execution={"context_policy": "identity", "context_options": bad_opt}
            )
            with self.assertRaisesRegex(ValueError, "sliding_window"):
                resolve_harness(proto, tool_registry=reg)

        # Switching a sliding_window base protocol to identity cleanly clears stale base options.
        sw_base = _base_protocol(
            execution={
                "context_policy": "sliding_window",
                "context_options": {
                    "max_input_tokens": 120_000,
                    "target_input_tokens": 80_000,
                    "keep_recent_blocks": 6,
                    "keep_observation_blocks": 2,
                    "min_recent_tool_images": 16,
                    "image_eviction_batch_size": 8,
                },
            }
        )
        switched = resolve_harness(
            sw_base,
            harness_overrides={
                "execution": {
                    "context_policy": "identity",
                    "context_options": {"max_input_tokens": None, "target_input_tokens": None},
                }
            },
            tool_registry=reg,
        )
        self.assertEqual(switched.execution.context_policy, "identity")
        self.assertEqual(switched.execution.context_options.keep_recent_blocks, 4)

        # But if the override itself sets a non-default sliding_window option under identity, it still fails!
        with self.assertRaisesRegex(ValueError, "sliding_window"):
            resolve_harness(
                sw_base,
                harness_overrides={
                    "execution": {
                        "context_policy": "identity",
                        "context_options": {"keep_recent_blocks": 10},
                    }
                },
                tool_registry=reg,
            )

    def test_provider_profile_none_and_pi_backend_removal_and_layer1_policy_resolver(self) -> None:
        reg = default_tool_config_registry()
        # Explicit provider_profile=None should default to passthrough.responses rather than fail.
        proto = _base_protocol(
            execution={
                "context_policy": "memory",
                "memory": {"mode": "notes", "aux_model": "deepseek-flash"},
            }
        )
        resolved = resolve_harness(
            proto,
            model={"model": "demo", "provider_profile": None},
            tool_registry=reg,
            backend_policy_resolver=BackendPolicyResolver(),
        )
        self.assertEqual(resolved.agent.backend, "codex")
        self.assertIsInstance(BackendPolicyResolver(), BackendPolicyResolverProtocol)

        # Ghost backend "pi" is rejected.
        with self.assertRaises(ValidationError):
            HarnessSpec.model_validate(_base_protocol(agent={"backend": "pi"}))

    def test_gripper_status_record_release_empty_arms_does_not_release_all(self) -> None:
        tracker = ArmHoldingTracker()
        tracker.record_grasp("right", acquired=True, pos=(0.1, 0.2, 0.3), token="tok1")
        # Explicit empty sequence must NOT release all holding arms (line 153 `if arms is not None:` fix).
        empty_outcome = tracker.record_release(arms=())
        self.assertEqual(empty_outcome.effective_arms, ())
        self.assertTrue(tracker.is_holding("right"))

        # arms=None still releases all holding arms.
        all_outcome = tracker.record_release(arms=None, positions={"right": (0.2, 0.2, 0.3)})
        self.assertEqual(all_outcome.effective_arms, ("right",))
        self.assertFalse(tracker.is_holding("right"))

    def test_memory_legacy_flat_validation_completeness_for_both_trigger_policies(self) -> None:
        # R1 #8: fixed_round validates min_rounds_between_handoffs, pin_head_*, keep_recent_max_tokens, min_keep_recent.
        for bad_flat in (
            {"mode": "facts", "min_rounds_between_handoffs": 0},
            {"mode": "facts", "min_rounds_between_handoffs": -5},
            {"mode": "facts", "min_rounds_between_handoffs": True},
            {"mode": "facts", "min_rounds_between_handoffs": "bad"},
            {"mode": "facts", "pin_head_max_rounds": "abc"},
            {"mode": "facts", "pin_head_max_rounds": -1.5},
            {"mode": "facts", "pin_head_max_rounds": 1.5},
            {"mode": "facts", "pin_head_max_tokens": "abc"},
            {"mode": "facts", "pin_head_max_tokens": -2.5},
            {"mode": "facts", "keep_recent_max_tokens": "abc"},
            {"mode": "facts", "keep_recent_max_tokens": -0.5},
            {"mode": "facts", "min_keep_recent": 0},
            {"mode": "facts", "min_keep_recent": "4"},
            {"mode": "facts", "min_keep_recent": True},
        ):
            with self.assertRaises(ValidationError, msg=f"Expected failure for {bad_flat}"):
                MemoryOptions.model_validate(bad_flat)

        # R1 #8: string "3" for min_keep_recent is accepted under fixed_round (strict int coercion parity).
        ok_str_min_kr = MemoryOptions.model_validate({"mode": "facts", "min_keep_recent": "3"})
        self.assertEqual(ok_str_min_kr.min_keep_recent, 3)

        # R1 #8: high_water_mark validates inactive first_round / interval / note_interval while allowing canonical round-trip.
        for bad_hwm in (
            {"mode": "facts", "trigger_policy": "high_water_mark", "first_round": 0},
            {"mode": "facts", "trigger_policy": "high_water_mark", "first_round": -1},
            {"mode": "facts", "trigger_policy": "high_water_mark", "first_round": True},
            {"mode": "facts", "trigger_policy": "high_water_mark", "first_round": "bad"},
            {"mode": "facts", "trigger_policy": "high_water_mark", "interval": 0},
            {"mode": "facts", "trigger_policy": "high_water_mark", "note_interval": -2},
        ):
            with self.assertRaises(ValidationError, msg=f"Expected failure for {bad_hwm}"):
                MemoryOptions.model_validate(bad_hwm)

        # Canonical round-trip with keep_recent >= 24 still succeeds cleanly.
        hwm_large_kr = MemoryOptions(mode="facts", trigger=HighWaterMarkTrigger(keep_recent=30))
        self.assertEqual(MemoryOptions.model_validate(hwm_large_kr.model_dump()), hwm_large_kr)

    def test_merge_harness_dicts_memory_normalization_trigger_switch_and_r1_17_resets(self) -> None:
        reg = default_tool_config_registry()

        # R1 #1: HarnessSpec instance (structured memory) + legacy-flat harness_overrides merges cleanly.
        spec = HarnessSpec.model_validate(
            _base_protocol(
                execution={
                    "context_policy": "memory",
                    "memory": {"mode": "facts", "first_round": 24, "interval": 16},
                }
            ),
            context={"tool_registry": reg},
        )
        res_flat_ov = resolve_harness(
            spec,
            harness_overrides={"execution": {"memory": {"first_round": 30}}},
            tool_registry=reg,
        )
        assert res_flat_ov.execution.memory is not None
        self.assertEqual(res_flat_ov.execution.memory.first_round, 30)
        self.assertEqual(res_flat_ov.execution.memory.interval, 16)

        # R1 #1: Legacy-flat base + nested override merges cleanly.
        flat_base = _base_protocol(
            execution={
                "context_policy": "memory",
                "memory": {"mode": "facts", "first_round": 20},
            }
        )
        res_nested_ov = resolve_harness(
            flat_base,
            harness_overrides={"execution": {"memory": {"keyframes": {"preserve_initial_frame": True}}}},
            tool_registry=reg,
        )
        assert res_nested_ov.execution.memory is not None
        self.assertEqual(res_nested_ov.execution.memory.first_round, 20)
        self.assertTrue(res_nested_ov.execution.memory.preserve_initial_frame)

        # R1 #1: Switching trigger policy (fixed_round -> high_water_mark and back) replaces trigger wholesale.
        to_hwm_flat = resolve_harness(
            spec,
            harness_overrides={
                "execution": {
                    "memory": {"trigger_policy": "high_water_mark", "soft_input_tokens": 110_000}
                }
            },
            tool_registry=reg,
        )
        assert to_hwm_flat.execution.memory is not None
        self.assertEqual(to_hwm_flat.execution.memory.trigger_policy, "high_water_mark")
        self.assertEqual(to_hwm_flat.execution.memory.soft_input_tokens, 110_000)

        to_hwm_nested = resolve_harness(
            spec,
            harness_overrides={
                "execution": {
                    "memory": {
                        "trigger": {"policy": "high_water_mark", "soft_input_tokens": 100_000}
                    }
                }
            },
            tool_registry=reg,
        )
        assert to_hwm_nested.execution.memory is not None
        self.assertEqual(to_hwm_nested.execution.memory.trigger_policy, "high_water_mark")

        # Partial flat override on HWM base preserves HWM policy & fields.
        hwm_spec = HarnessSpec.model_validate(
            _base_protocol(
                execution={
                    "context_policy": "memory",
                    "memory": {
                        "mode": "facts",
                        "trigger": {
                            "policy": "high_water_mark",
                            "soft_input_tokens": 100_000,
                            "hard_input_tokens": 150_000,
                        },
                    },
                }
            ),
            context={"tool_registry": reg},
        )
        hwm_partial = resolve_harness(
            hwm_spec,
            harness_overrides={"execution": {"memory": {"preserve_initial_frame": True}}},
            tool_registry=reg,
        )
        assert hwm_partial.execution.memory is not None
        self.assertEqual(hwm_partial.execution.memory.trigger_policy, "high_water_mark")
        self.assertEqual(hwm_partial.execution.memory.soft_input_tokens, 100_000)
        self.assertTrue(hwm_partial.execution.memory.preserve_initial_frame)

        # Switching HWM -> fixed_round via nested override drops stale HWM trigger keys.
        back_to_fixed = resolve_harness(
            hwm_spec,
            harness_overrides={
                "execution": {"memory": {"trigger": {"policy": "fixed_round", "first_round": 20}}}
            },
            tool_registry=reg,
        )
        assert back_to_fixed.execution.memory is not None
        self.assertEqual(back_to_fixed.execution.memory.trigger_policy, "fixed_round")
        self.assertEqual(back_to_fixed.execution.memory.first_round, 20)

        # R1 #17: Mapping override {"enabled": False} clears inherited enabled-only sub-options.
        resolved_map_disable = resolve_harness(
            _base_protocol(),
            harness_overrides={
                "mcp_tools": {"crop_zoom": {"enabled": False}, "locate": {"enabled": False}}
            },
            tool_registry=reg,
        )
        self.assertFalse(resolved_map_disable.mcp_tools.config_for("crop_zoom").enabled)
        self.assertFalse(resolved_map_disable.mcp_tools.config_for("locate").enabled)

        # R1 #17: Contradictory override {"enabled": False, "batch_boxes": True} still fails!
        with self.assertRaises(ValidationError):
            resolve_harness(
                _base_protocol(),
                harness_overrides={"mcp_tools": {"crop_zoom": {"enabled": False, "batch_boxes": True}}},
                tool_registry=reg,
            )

        # R1 #17: Switching context_policy away from memory strips stale base memory,
        # while an override that explicitly sets memory under identity still fails.
        switched_to_id = resolve_harness(
            hwm_spec,
            harness_overrides={"execution": {"context_policy": "identity"}},
            tool_registry=reg,
        )
        self.assertEqual(switched_to_id.execution.context_policy, "identity")
        self.assertIsNone(switched_to_id.execution.memory)

        with self.assertRaises(ValidationError):
            resolve_harness(
                hwm_spec,
                harness_overrides={
                    "execution": {"context_policy": "identity", "memory": {"mode": "facts"}}
                },
                tool_registry=reg,
            )

    def test_default_and_layer1_backend_policy_resolver_parity(self) -> None:
        # R1 #23: Layer-0 DefaultBackendPolicyResolver and Layer-1 BackendPolicyResolver stay in strict parity.
        r0 = DefaultBackendPolicyResolver()
        r1 = BackendPolicyResolver()
        self.assertEqual(r0.supported_backends, r1.supported_backends)
        for declared, model in (
            ("codex", None),
            ("claude_code", None),
            ("auto", None),
            ("auto", {"provider_profile": "passthrough.messages"}),
            ("auto", {"agent_backend": "claude_code"}),
        ):
            self.assertEqual(
                r0.resolve_backend_name(declared, model),
                r1.resolve_backend_name(declared, model),
            )
        policies = (
            AgentPolicy(sdk_tools=SdkToolsPolicy(mode="mcp_only")),
            AgentPolicy(sdk_tools=SdkToolsPolicy(mode="unrestricted")),
            AgentPolicy(sdk_tools=SdkToolsPolicy(mode="allowlist", allow_capabilities=("shell", "file_read"))),
            AgentPolicy(
                sdk_tools=SdkToolsPolicy(mode="allowlist", allow_capabilities=("image_view",)),
                claude_code=ClaudeCodeBackendOptions(effort="inherit"),
            ),
        )
        for pol in policies:
            for backend in ("codex", "claude_code"):
                model_meta = {"reasoning_effort": "xhigh"}
                self.assertEqual(
                    r0.resolve_backend_policy(pol, backend=backend, model=model_meta),
                    r1.resolve_backend_policy(pol, backend=backend, model=model_meta),
                )


if __name__ == "__main__":
    unittest.main()
