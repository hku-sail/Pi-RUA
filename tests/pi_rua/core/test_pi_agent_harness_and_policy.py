"""Layer-0/Layer-1 unit tests for pi_agent harness resolution, policy compilation, hashing, and audit."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from pydantic import ValidationError

from pi_rua.core.canonical import canonical_harness_dict, lossless_harness_dict
from pi_rua.core.harness_spec import (
    AgentPolicy,
    EffectiveBackendPolicy,
    FrozenAssetManifest,
    HarnessSpec,
    PiAgentBackendOptions,
    ResolvedPiAgentBackendOptions,
    SdkToolsPolicy,
)
from pi_rua.core.resolver import (
    PI_AGENT_CAPABILITY_MAP,
    PI_AGENT_NATIVE_ALL,
    PI_AGENT_NATIVE_SET,
    PI_THINKING_FROM_REASONING,
    SUPPORTED_BACKENDS,
    merge_harness_dicts,
    resolve_backend_policy,
    resolve_harness,
    resolve_pi_thinking_level,
    validate_resolved_invariants,
)
from pi_rua.runtime.agents.policy import (
    DEFAULT_BACKEND_POLICY_RESOLVER,
)
from pi_rua.runtime.agents.policy import (
    resolve_backend_policy as runtime_resolve_backend_policy,
)
from pi_rua.runtime.agents.policy_compiler import BackendPolicyCompiler, CompiledPiAgentPolicy
from pi_rua.runtime.agents.registry import list_agent_backends
from pi_rua.runtime.artifacts.assets import compute_harness_sha256
from pi_rua.runtime.audit import _write_effective_audit_artifacts
from pi_rua.runtime.context.prompt import Prompt

_BENCHMARK = {"name": "libero", "cameras": ["agentview", "robot0_eye_in_hand"]}
_CODEX_MODEL = {
    "model": "deepseek-flash",
    "provider_profile": "passthrough.responses",
    "reasoning_effort": "high",
}
_CLAUDE_MODEL = {
    "model": "claude-sonnet-4-5",
    "agent_backend": "claude_code",
    "provider_profile": "passthrough.messages",
    "claude_effort": "high",
}
_PI_MODEL = {
    "model": "deepseek-flash",
    "agent_backend": "pi_agent",
    "provider_profile": "passthrough.responses",
    "reasoning_effort": "medium",
}


def _make_protocol(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema_version": 2,
        "name": "pi_agent_unit_protocol",
        "description": "unit test protocol",
        "agent": {
            "backend": "auto",
            "interaction_mode": "tool_calling",
            "sdk_tools": {
                "mode": "mcp_only",
                "allow_capabilities": [],
                "allow_builtins": [],
            },
            "image_format": "lossless_webp",
            "codex": {"base_prompt": "robot", "mcp_parallel_dispatch": False},
            "claude_code": {"effort": "inherit", "max_budget_usd": None},
        },
        "prompts": {
            "system_files": [],
            "hint": None,
        },
        "skills": {
            "enabled": False,
            "writing": False,
            "root": "context/skills",
            "disclosure_mode": "mcp_unified",
            "auto_filter_by_capabilities": True,
            "select": [],
        },
        "mcp_tools": {
            "view_env_state": True,
            "capture_scene": True,
            "locate": {"enabled": True, "methods": "auto", "sam3": False},
            "crop_zoom": False,
            "move": {"enabled": True, "max_steps_per_call": 24},
            "grasp": True,
            "release": True,
            "hold": True,
            "finish": True,
        },
        "sensors": {
            "cameras": "inherit",
            "image_size": 320,
            "strict_image_size_check": True,
            "depth": False,
            "calibration": {"intrinsics": True, "extrinsics": True},
        },
        "presentation": {
            "mode": "compact",
            "calibration_delta": "off",
            "short_snapshot_ids": True,
        },
        "execution": {
            "tool_return_mode": "immediate",
            "resource_scheduling": "per-resource",
            "model_parallel_tool_calls": True,
            "max_turns": 0,
            "episode_timeout_s": 10800,
            "context_policy": "identity",
        },
        "guardrails": {
            "require_observation_after_motion": False,
            "oracle_require_native_ended": False,
            "max_stagnant_calls": None,
        },
        "telemetry": {
            "level": "standard",
            "save_exchanges": True,
            "strict_startup_audit": True,
        },
    }
    return merge_harness_dicts(base, overrides) if overrides else base


class _StubSkillCatalog:
    def __init__(self, names: tuple[str, ...], filtered_out: dict[str, str] | None = None) -> None:
        self.names = names
        self.filtered_out = dict(filtered_out or {})

    def audit_record(self) -> dict[str, Any]:
        return {
            "effective_skills": list(self.names),
            "filtered_out": dict(self.filtered_out),
            "disclosure_mode": "native_sdk",
        }


class ZeroDriftCanonicalAndHashTests(unittest.TestCase):
    def test_existing_codex_and_claude_canonical_dicts_omit_pi_agent_fields(self) -> None:
        spec = HarnessSpec.model_validate(_make_protocol())
        spec_canonical = canonical_harness_dict(spec)
        self.assertNotIn("pi_agent", spec_canonical["agent"])
        # Explicit empty/default pi_agent block still produces identical canonical dict.
        spec_explicit_default = HarnessSpec.model_validate(_make_protocol(agent={"pi_agent": {}}))
        self.assertEqual(canonical_harness_dict(spec_explicit_default), spec_canonical)
        # Lossless dump preserves the full schema including defaults.
        spec_lossless = lossless_harness_dict(spec, mode="json")
        self.assertIn("pi_agent", spec_lossless["agent"])

        for label, model in (("codex", _CODEX_MODEL), ("claude_code", _CLAUDE_MODEL)):
            with self.subTest(backend=label):
                resolved = resolve_harness(_make_protocol(), benchmark=_BENCHMARK, model=model)
                self.assertEqual(resolved.agent.backend, label)
                self.assertEqual(resolved.agent.pi_agent, ResolvedPiAgentBackendOptions())
                self.assertIsNone(resolved.backend_policy.resolved_pi_thinking_level)

                canonical = canonical_harness_dict(resolved)
                self.assertNotIn("pi_agent", canonical["agent"])
                self.assertNotIn("resolved_pi_thinking_level", canonical["backend_policy"])

                # Verify harness_sha256 matches the exact pre-pi_agent payload with zero drift.
                assets = FrozenAssetManifest()
                sha = compute_harness_sha256(resolved, assets)
                expected_resolved = dict(canonical)
                expected_resolved["prompts"] = dict(expected_resolved["prompts"], system_files=[])
                expected_resolved["skills"] = dict(expected_resolved["skills"], root="<frozen>")
                expected_payload = {
                    "bundle_format_version": 1,
                    "resolved": expected_resolved,
                    "assets": assets.model_dump(mode="json"),
                }
                expected_sha = hashlib.sha256(
                    json.dumps(expected_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
                        "utf-8"
                    )
                ).hexdigest()
                self.assertEqual(sha, expected_sha)

    def test_non_default_pi_agent_options_appear_in_canonical_dict_and_change_sha256(self) -> None:
        assets = FrozenAssetManifest()
        base_resolved = resolve_harness(
            _make_protocol(agent={"backend": "pi_agent"}),
            benchmark=_BENCHMARK,
            model={"model": "deepseek-flash", "provider_profile": "passthrough.responses"},
        )
        base_canonical = canonical_harness_dict(base_resolved)
        # Default ResolvedPiAgentBackendOptions (thinking_level='off', all defaults) omits agent.pi_agent,
        # while backend_policy.resolved_pi_thinking_level is explicitly 'off' (!= None).
        self.assertNotIn("pi_agent", base_canonical["agent"])
        self.assertEqual(base_canonical["backend_policy"]["resolved_pi_thinking_level"], "off")
        base_sha = compute_harness_sha256(base_resolved, assets)

        option_cases: tuple[tuple[str, dict[str, Any], str, Any], ...] = (
            ("thinking_level", {"thinking_level": "high"}, "thinking_level", "high"),
            ("binary", {"binary": "/usr/local/bin/pi"}, "binary", "/usr/local/bin/pi"),
            ("auto_compaction_true", {"auto_compaction": True}, "auto_compaction", True),
            ("auto_compaction_false", {"auto_compaction": False}, "auto_compaction", False),
            ("startup_timeout_s", {"startup_timeout_s": 90.0}, "startup_timeout_s", 90.0),
            ("mcp_timeout_s", {"mcp_timeout_s": 3600}, "mcp_timeout_s", 3600),
        )
        seen_shas = {base_sha}
        for label, pi_overrides, expected_key, expected_val in option_cases:
            with self.subTest(option=label):
                spec = HarnessSpec.model_validate(
                    _make_protocol(agent={"backend": "pi_agent", "pi_agent": pi_overrides})
                )
                spec_canonical = canonical_harness_dict(spec)
                self.assertIn("pi_agent", spec_canonical["agent"])
                self.assertEqual(spec_canonical["agent"]["pi_agent"][expected_key], expected_val)

                resolved = resolve_harness(
                    spec,
                    benchmark=_BENCHMARK,
                    model={"model": "deepseek-flash", "provider_profile": "passthrough.responses"},
                )
                resolved_canonical = canonical_harness_dict(resolved)
                self.assertIn("pi_agent", resolved_canonical["agent"])
                self.assertEqual(resolved_canonical["agent"]["pi_agent"][expected_key], expected_val)

                sha = compute_harness_sha256(resolved, assets)
                self.assertNotIn(sha, seen_shas)
                seen_shas.add(sha)


class PiAgentResolutionAndThinkingTests(unittest.TestCase):
    def test_backend_registration_and_selection_explicit_and_auto(self) -> None:
        self.assertIn("pi_agent", SUPPORTED_BACKENDS)
        self.assertIn("pi_agent", DEFAULT_BACKEND_POLICY_RESOLVER.supported_backends)
        self.assertIn("pi_agent", list_agent_backends())

        # Explicit backend="pi_agent" overrides codex-shaped model metadata.
        r_explicit = resolve_harness(
            _make_protocol(agent={"backend": "pi_agent"}),
            benchmark=_BENCHMARK,
            model=_CODEX_MODEL,
        )
        self.assertEqual(r_explicit.agent.backend, "pi_agent")
        self.assertEqual(r_explicit.backend_policy.backend, "pi_agent")
        self.assertEqual(r_explicit.agent.pi_agent.thinking_level, "high")
        self.assertEqual(r_explicit.backend_policy.resolved_pi_thinking_level, "high")

        # backend="auto" resolves to pi_agent when model declares agent_backend="pi_agent".
        r_auto = resolve_harness(
            _make_protocol(agent={"backend": "auto"}),
            benchmark=_BENCHMARK,
            model=_PI_MODEL,
        )
        self.assertEqual(r_auto.agent.backend, "pi_agent")
        self.assertEqual(r_auto.agent.pi_agent.thinking_level, "medium")
        self.assertEqual(r_auto.backend_policy.resolved_pi_thinking_level, "medium")

        # Trimmed agent_backend value in model mapping works.
        r_trimmed = resolve_harness(
            _make_protocol(agent={"backend": "auto"}),
            benchmark=_BENCHMARK,
            model={"model": "m", "agent_backend": "  pi_agent  "},
        )
        self.assertEqual(r_trimmed.agent.backend, "pi_agent")
        self.assertEqual(r_trimmed.agent.pi_agent.thinking_level, "off")

    def test_resolve_pi_thinking_level_explicit_overrides_model(self) -> None:
        all_levels = ("off", "minimal", "low", "medium", "high", "xhigh", "max")
        model = {"pi_thinking_level": "low", "reasoning_effort": "high"}
        for level in all_levels:
            with self.subTest(level=level):
                policy = AgentPolicy(
                    backend="pi_agent",
                    pi_agent=PiAgentBackendOptions(thinking_level=level),  # type: ignore[arg-type]
                )
                self.assertEqual(resolve_pi_thinking_level(policy, model), level)

    def test_resolve_pi_thinking_level_inherit_precedence_and_mapping(self) -> None:
        inherit_policy = AgentPolicy(backend="pi_agent")
        self.assertEqual(resolve_pi_thinking_level(inherit_policy, None), "off")
        self.assertEqual(resolve_pi_thinking_level(inherit_policy, {}), "off")
        self.assertEqual(resolve_pi_thinking_level(inherit_policy, {"reasoning_effort": None}), "off")

        # model["pi_thinking_level"] takes precedence over reasoning_effort and normalizes case/spaces.
        for level in ("off", "minimal", "low", "medium", "high", "xhigh", "max"):
            with self.subTest(pi_thinking_level=level):
                resolved = resolve_pi_thinking_level(
                    inherit_policy,
                    {"pi_thinking_level": f"  {level.upper()}  ", "reasoning_effort": "none"},
                )
                self.assertEqual(resolved, level)

        # Fallback to model["reasoning_effort"] covers every mapped level.
        expected_map = {
            "none": "off",
            "minimal": "minimal",
            "low": "low",
            "medium": "medium",
            "high": "high",
            "xhigh": "xhigh",
            "max": "max",
        }
        self.assertEqual(dict(PI_THINKING_FROM_REASONING), expected_map)
        for reasoning, expected in expected_map.items():
            with self.subTest(reasoning_effort=reasoning):
                self.assertEqual(
                    resolve_pi_thinking_level(inherit_policy, {"reasoning_effort": reasoning}),
                    expected,
                )
                self.assertEqual(
                    resolve_pi_thinking_level(inherit_policy, {"reasoning_effort": f" {reasoning.upper()} "}),
                    expected,
                )

    def test_resolve_pi_thinking_level_rejects_invalid_values(self) -> None:
        inherit_policy = AgentPolicy(backend="pi_agent")
        for bad_pi_level in ("none", "ultra", "auto", "inherit"):
            with self.subTest(pi_thinking_level=bad_pi_level):
                with self.assertRaisesRegex(ValueError, "Unsupported pi_thinking_level"):
                    resolve_pi_thinking_level(inherit_policy, {"pi_thinking_level": bad_pi_level})

        for bad_reasoning in ("off", "super_high", "invalid"):
            with self.subTest(reasoning_effort=bad_reasoning):
                with self.assertRaisesRegex(ValueError, "Cannot map reasoning_effort"):
                    resolve_pi_thinking_level(inherit_policy, {"reasoning_effort": bad_reasoning})

        with self.assertRaises(ValidationError):
            PiAgentBackendOptions(thinking_level="ultra")  # type: ignore[arg-type]

    def test_pi_agent_backend_options_validation(self) -> None:
        for blank in ("", "   ", "\t\n"):
            with self.subTest(binary=blank):
                with self.assertRaises(ValidationError):
                    PiAgentBackendOptions(binary=blank)

        trimmed = PiAgentBackendOptions(binary="  /usr/local/bin/pi  ")
        self.assertEqual(trimmed.binary, "/usr/local/bin/pi")

        with self.assertRaises(ValidationError):
            PiAgentBackendOptions(startup_timeout_s=0)
        with self.assertRaises(ValidationError):
            PiAgentBackendOptions(startup_timeout_s=True)  # type: ignore[arg-type]
        with self.assertRaises(ValidationError):
            PiAgentBackendOptions(mcp_timeout_s=0)
        with self.assertRaises(ValidationError):
            PiAgentBackendOptions(mcp_timeout_s=False)  # type: ignore[arg-type]
        with self.assertRaises(ValidationError):
            PiAgentBackendOptions.model_validate({"unknown_key": 1})


class PiAgentSdkToolsPolicyTests(unittest.TestCase):
    def test_mcp_only_mode(self) -> None:
        agent_policy = AgentPolicy(
            backend="pi_agent",
            sdk_tools=SdkToolsPolicy(mode="mcp_only"),
            pi_agent=PiAgentBackendOptions(thinking_level="low"),
        )
        eff = resolve_backend_policy(agent_policy, backend="pi_agent")
        self.assertEqual(eff, runtime_resolve_backend_policy(agent_policy, backend="pi_agent"))
        self.assertEqual(eff.backend, "pi_agent")
        self.assertEqual(eff.sdk_tools_mode, "mcp_only")
        self.assertEqual(eff.allowed_native_tools, ())
        self.assertTrue(eff.lockdown_native_sandbox)
        self.assertFalse(eff.can_execute_shell)
        self.assertFalse(eff.can_read_files)
        self.assertFalse(eff.can_read_native_skills)
        self.assertIsNone(eff.resolved_claude_effort)
        self.assertEqual(eff.resolved_pi_thinking_level, "low")

        with self.assertRaisesRegex(ValueError, "mcp_only"):
            resolve_backend_policy(
                AgentPolicy(
                    backend="pi_agent",
                    sdk_tools=SdkToolsPolicy(mode="mcp_only", allow_capabilities=("file_read",)),
                ),
                backend="pi_agent",
            )
        with self.assertRaisesRegex(ValueError, "mcp_only"):
            resolve_backend_policy(
                AgentPolicy(
                    backend="pi_agent",
                    sdk_tools=SdkToolsPolicy(mode="mcp_only", allow_builtins=("read",)),
                ),
                backend="pi_agent",
            )

    def test_unrestricted_mode(self) -> None:
        self.assertEqual(PI_AGENT_NATIVE_ALL, ("read", "bash", "edit", "write", "grep", "find", "ls"))
        self.assertEqual(PI_AGENT_NATIVE_SET, frozenset(PI_AGENT_NATIVE_ALL))

        agent_policy = AgentPolicy(
            backend="pi_agent",
            sdk_tools=SdkToolsPolicy(mode="unrestricted"),
        )
        eff = resolve_backend_policy(agent_policy, backend="pi_agent", model={"reasoning_effort": "xhigh"})
        self.assertEqual(eff.backend, "pi_agent")
        self.assertEqual(eff.sdk_tools_mode, "unrestricted")
        self.assertEqual(eff.allowed_native_tools, PI_AGENT_NATIVE_ALL)
        self.assertFalse(eff.lockdown_native_sandbox)
        self.assertTrue(eff.can_execute_shell)
        self.assertTrue(eff.can_read_files)
        self.assertTrue(eff.can_read_native_skills)
        self.assertEqual(eff.resolved_pi_thinking_level, "xhigh")
        self.assertEqual(eff.notes, ("unrestricted_native_tools",))

        with self.assertRaisesRegex(ValueError, "unrestricted"):
            resolve_backend_policy(
                AgentPolicy(
                    backend="pi_agent",
                    sdk_tools=SdkToolsPolicy(mode="unrestricted", allow_capabilities=("shell",)),
                ),
                backend="pi_agent",
            )
        with self.assertRaisesRegex(ValueError, "unrestricted"):
            resolve_backend_policy(
                AgentPolicy(
                    backend="pi_agent",
                    sdk_tools=SdkToolsPolicy(mode="unrestricted", allow_builtins=("bash",)),
                ),
                backend="pi_agent",
            )

    def test_allowlist_capabilities_and_builtins(self) -> None:
        self.assertEqual(
            dict(PI_AGENT_CAPABILITY_MAP),
            {
                "shell": ("bash",),
                "file_read": ("read", "grep", "find", "ls"),
                "file_write": ("write", "edit"),
                "image_view": ("read",),
            },
        )

        # file_read capability
        eff_read = resolve_backend_policy(
            AgentPolicy(
                backend="pi_agent",
                sdk_tools=SdkToolsPolicy(mode="allowlist", allow_capabilities=("file_read",)),
            ),
            backend="pi_agent",
        )
        self.assertEqual(eff_read.allowed_native_tools, ("read", "grep", "find", "ls"))
        self.assertFalse(eff_read.can_execute_shell)
        self.assertTrue(eff_read.can_read_files)
        self.assertTrue(eff_read.can_read_native_skills)
        self.assertTrue(eff_read.lockdown_native_sandbox)

        # shell capability
        eff_shell = resolve_backend_policy(
            AgentPolicy(
                backend="pi_agent",
                sdk_tools=SdkToolsPolicy(mode="allowlist", allow_capabilities=("shell",)),
            ),
            backend="pi_agent",
        )
        self.assertEqual(eff_shell.allowed_native_tools, ("bash",))
        self.assertTrue(eff_shell.can_execute_shell)
        self.assertTrue(eff_shell.can_read_files)
        self.assertFalse(eff_shell.can_read_native_skills)

        # file_write + image_view capabilities
        eff_write_img = resolve_backend_policy(
            AgentPolicy(
                backend="pi_agent",
                sdk_tools=SdkToolsPolicy(mode="allowlist", allow_capabilities=("file_write", "image_view")),
            ),
            backend="pi_agent",
        )
        self.assertEqual(eff_write_img.allowed_native_tools, ("write", "edit", "read"))
        self.assertFalse(eff_write_img.can_execute_shell)
        self.assertTrue(eff_write_img.can_read_files)
        self.assertTrue(eff_write_img.can_read_native_skills)

        # subagents capability is unsupported on pi_agent
        with self.assertRaisesRegex(ValueError, "subagents"):
            resolve_backend_policy(
                AgentPolicy(
                    backend="pi_agent",
                    sdk_tools=SdkToolsPolicy(mode="allowlist", allow_capabilities=("subagents",)),
                ),
                backend="pi_agent",
            )

        # Explicit allow_builtins works and deduplicates overlap with allow_capabilities
        eff_builtins = resolve_backend_policy(
            AgentPolicy(
                backend="pi_agent",
                sdk_tools=SdkToolsPolicy(mode="allowlist", allow_builtins=("read", "grep")),
            ),
            backend="pi_agent",
        )
        self.assertEqual(eff_builtins.allowed_native_tools, ("read", "grep"))
        self.assertFalse(eff_builtins.can_execute_shell)
        self.assertTrue(eff_builtins.can_read_files)
        self.assertTrue(eff_builtins.can_read_native_skills)

        eff_dedup = resolve_backend_policy(
            AgentPolicy(
                backend="pi_agent",
                sdk_tools=SdkToolsPolicy(
                    mode="allowlist",
                    allow_capabilities=("file_read",),
                    allow_builtins=("read", "edit"),
                ),
            ),
            backend="pi_agent",
        )
        self.assertEqual(eff_dedup.allowed_native_tools, ("read", "grep", "find", "ls", "edit"))

        # Invalid builtins (Claude capitalized names, Codex names, unknown) raise ValueError
        for bad_builtin in ("Bash", "Read", "exec_command", "unknown"):
            with self.subTest(builtin=bad_builtin):
                with self.assertRaisesRegex(ValueError, "Unknown or unsupported Pi Agent native tool"):
                    resolve_backend_policy(
                        AgentPolicy(
                            backend="pi_agent",
                            sdk_tools=SdkToolsPolicy(mode="allowlist", allow_builtins=(bad_builtin,)),
                        ),
                        backend="pi_agent",
                    )


class PiAgentInvariantsTests(unittest.TestCase):
    def test_context_policy_invariants(self) -> None:
        # identity succeeds
        r_id = resolve_harness(
            _make_protocol(agent={"backend": "pi_agent"}, execution={"context_policy": "identity"}),
            benchmark=_BENCHMARK,
            model=_PI_MODEL,
        )
        validate_resolved_invariants(r_id)
        self.assertEqual(r_id.execution.context_policy, "identity")

        # sliding_window succeeds with valid token thresholds
        r_sw = resolve_harness(
            _make_protocol(
                agent={"backend": "pi_agent"},
                execution={
                    "context_policy": "sliding_window",
                    "context_options": {
                        "max_input_tokens": 64_000,
                        "target_input_tokens": 48_000,
                    },
                },
            ),
            benchmark=_BENCHMARK,
            model=_PI_MODEL,
        )
        validate_resolved_invariants(r_sw)
        self.assertEqual(r_sw.execution.context_policy, "sliding_window")

        # sliding_window fails if token thresholds are missing or inverted
        with self.assertRaisesRegex(ValueError, "max_input_tokens"):
            resolve_harness(
                _make_protocol(
                    agent={"backend": "pi_agent"},
                    execution={"context_policy": "sliding_window"},
                ),
                benchmark=_BENCHMARK,
                model=_PI_MODEL,
            )
        with self.assertRaisesRegex(ValueError, "strictly less"):
            resolve_harness(
                _make_protocol(
                    agent={"backend": "pi_agent"},
                    execution={
                        "context_policy": "sliding_window",
                        "context_options": {
                            "max_input_tokens": 32_000,
                            "target_input_tokens": 32_000,
                        },
                    },
                ),
                benchmark=_BENCHMARK,
                model=_PI_MODEL,
            )

        # memory is Codex-only and raises ValueError on pi_agent
        with self.assertRaisesRegex(ValueError, "Codex"):
            resolve_harness(
                _make_protocol(
                    agent={"backend": "pi_agent"},
                    execution={
                        "context_policy": "memory",
                        "memory": {"mode": "structured_facts"},
                    },
                ),
                benchmark=_BENCHMARK,
                model=_PI_MODEL,
            )

    def test_native_sdk_skills_invariants(self) -> None:
        base_skills = {
            "enabled": True,
            "disclosure_mode": "native_sdk",
            "select": ["rgb-grounding"],
        }

        # Succeeds when native read is authorized (unrestricted, file_read, explicit read, image_view)
        for sdk_tools in (
            {"mode": "unrestricted", "allow_capabilities": [], "allow_builtins": []},
            {"mode": "allowlist", "allow_capabilities": ["file_read"], "allow_builtins": []},
            {"mode": "allowlist", "allow_capabilities": [], "allow_builtins": ["read"]},
            {"mode": "allowlist", "allow_capabilities": ["image_view"], "allow_builtins": []},
        ):
            with self.subTest(allowed_sdk_tools=sdk_tools):
                resolved = resolve_harness(
                    _make_protocol(
                        agent={"backend": "pi_agent", "sdk_tools": sdk_tools},
                        skills=base_skills,
                    ),
                    benchmark=_BENCHMARK,
                    model=_PI_MODEL,
                )
                validate_resolved_invariants(resolved)
                self.assertTrue(resolved.backend_policy.can_read_native_skills)

        # Fails when native read is NOT authorized (mcp_only or shell-only)
        for sdk_tools in (
            {"mode": "mcp_only", "allow_capabilities": [], "allow_builtins": []},
            {"mode": "allowlist", "allow_capabilities": [], "allow_builtins": ["bash"]},
            {"mode": "allowlist", "allow_capabilities": ["shell"], "allow_builtins": []},
            {"mode": "allowlist", "allow_capabilities": ["file_write"], "allow_builtins": []},
        ):
            with self.subTest(forbidden_sdk_tools=sdk_tools):
                with self.assertRaisesRegex(ValueError, "native_sdk"):
                    resolve_harness(
                        _make_protocol(
                            agent={"backend": "pi_agent", "sdk_tools": sdk_tools},
                            skills=base_skills,
                        ),
                        benchmark=_BENCHMARK,
                        model=_PI_MODEL,
                    )


        # Fails when native_sdk is paired with skills.writing=True or skills.event_routing=True
        with self.assertRaisesRegex(ValueError, "writing"):
            resolve_harness(
                _make_protocol(
                    agent={
                        "backend": "pi_agent",
                        "sdk_tools": {"mode": "allowlist", "allow_capabilities": ["file_read"]},
                    },
                    skills={**base_skills, "writing": True},
                ),
                benchmark=_BENCHMARK,
                model=_PI_MODEL,
            )
        with self.assertRaisesRegex(ValueError, "event_routing"):
            resolve_harness(
                _make_protocol(
                    agent={
                        "backend": "pi_agent",
                        "sdk_tools": {"mode": "allowlist", "allow_capabilities": ["file_read"]},
                    },
                    skills={**base_skills, "event_routing": True},
                ),
                benchmark=_BENCHMARK,
                model=_PI_MODEL,
            )


class PiAgentPolicyCompilerTests(unittest.TestCase):
    def test_compile_pi_agent_none_policy_defaults(self) -> None:
        compiled = BackendPolicyCompiler.compile_pi_agent(
            None,
            allowed_mcp_names=frozenset({"move", "capture_scene", "finish"}),
            native_skills_enabled=False,
        )
        self.assertIsInstance(compiled, CompiledPiAgentPolicy)
        self.assertTrue(compiled.no_builtin_tools)
        self.assertEqual(compiled.allowed_native_tools, ())
        self.assertEqual(compiled.disallowed_native_tools, PI_AGENT_NATIVE_ALL)
        self.assertEqual(len(compiled.disallowed_native_tools), 7)
        self.assertFalse(compiled.allow_shell)
        self.assertFalse(compiled.allow_file_read)
        self.assertFalse(compiled.native_skills_enabled)
        self.assertEqual(compiled.gateway_allowed_native_tools, frozenset())
        self.assertEqual(compiled.allowed_mcp_tools, ("capture_scene", "finish", "move"))

        # Custom default_native_tools when policy is None
        compiled_default = BackendPolicyCompiler.compile_pi_agent(
            None,
            default_native_tools=("read", "bash"),
            native_skills_enabled=True,
        )
        self.assertFalse(compiled_default.no_builtin_tools)
        self.assertEqual(compiled_default.allowed_native_tools, ("read", "bash"))
        self.assertEqual(compiled_default.disallowed_native_tools, ("edit", "write", "grep", "find", "ls"))
        self.assertTrue(compiled_default.allow_shell)
        self.assertTrue(compiled_default.allow_file_read)
        self.assertTrue(compiled_default.native_skills_enabled)
        self.assertEqual(compiled_default.gateway_allowed_native_tools, frozenset({"read", "bash"}))

    def test_compile_pi_agent_rejects_wrong_backend_policy(self) -> None:
        for wrong_backend in ("codex", "claude_code"):
            with self.subTest(wrong_backend=wrong_backend):
                wrong_policy = EffectiveBackendPolicy(
                    backend=wrong_backend,  # type: ignore[arg-type]
                    sdk_tools_mode="mcp_only",
                )
                with self.assertRaisesRegex(ValueError, "Expected pi_agent backend policy"):
                    BackendPolicyCompiler.compile_pi_agent(wrong_policy)

    def test_compile_pi_agent_mcp_only_allowlist_and_unrestricted(self) -> None:
        mcp_names = frozenset({"locate", "move", "grasp"})

        # mcp_only
        pol_mcp = resolve_backend_policy(
            AgentPolicy(backend="pi_agent", sdk_tools=SdkToolsPolicy(mode="mcp_only")),
            backend="pi_agent",
        )
        c_mcp = BackendPolicyCompiler.compile_pi_agent(
            pol_mcp,
            allowed_mcp_names=mcp_names,
            native_skills_enabled=False,
        )
        self.assertTrue(c_mcp.no_builtin_tools)
        self.assertEqual(c_mcp.allowed_native_tools, ())
        self.assertEqual(c_mcp.disallowed_native_tools, PI_AGENT_NATIVE_ALL)
        self.assertFalse(c_mcp.allow_shell)
        self.assertFalse(c_mcp.allow_file_read)
        self.assertFalse(c_mcp.native_skills_enabled)
        self.assertEqual(c_mcp.gateway_allowed_native_tools, frozenset())
        self.assertEqual(c_mcp.allowed_mcp_tools, ("grasp", "locate", "move"))

        # allowlist (file_read)
        pol_allow = resolve_backend_policy(
            AgentPolicy(
                backend="pi_agent",
                sdk_tools=SdkToolsPolicy(mode="allowlist", allow_capabilities=("file_read",)),
            ),
            backend="pi_agent",
        )
        c_allow = BackendPolicyCompiler.compile_pi_agent(
            pol_allow,
            allowed_mcp_names=mcp_names,
            native_skills_enabled=True,
        )
        self.assertFalse(c_allow.no_builtin_tools)
        self.assertEqual(c_allow.allowed_native_tools, ("read", "grep", "find", "ls"))
        self.assertEqual(c_allow.disallowed_native_tools, ("bash", "edit", "write"))
        self.assertFalse(c_allow.allow_shell)
        self.assertTrue(c_allow.allow_file_read)
        self.assertTrue(c_allow.native_skills_enabled)
        self.assertEqual(c_allow.gateway_allowed_native_tools, frozenset({"read", "grep", "find", "ls"}))
        self.assertEqual(c_allow.allowed_mcp_tools, ("grasp", "locate", "move"))

        # allowlist (shell)
        pol_shell = resolve_backend_policy(
            AgentPolicy(
                backend="pi_agent",
                sdk_tools=SdkToolsPolicy(mode="allowlist", allow_capabilities=("shell",)),
            ),
            backend="pi_agent",
        )
        c_shell = BackendPolicyCompiler.compile_pi_agent(
            pol_shell,
            allowed_mcp_names=mcp_names,
            native_skills_enabled=False,
        )
        self.assertFalse(c_shell.no_builtin_tools)
        self.assertEqual(c_shell.allowed_native_tools, ("bash",))
        self.assertEqual(c_shell.disallowed_native_tools, ("read", "edit", "write", "grep", "find", "ls"))
        self.assertTrue(c_shell.allow_shell)
        self.assertTrue(c_shell.allow_file_read)
        self.assertFalse(c_shell.native_skills_enabled)
        self.assertEqual(c_shell.gateway_allowed_native_tools, frozenset({"bash"}))

        # unrestricted
        pol_unrestricted = resolve_backend_policy(
            AgentPolicy(backend="pi_agent", sdk_tools=SdkToolsPolicy(mode="unrestricted")),
            backend="pi_agent",
        )
        c_unrestricted = BackendPolicyCompiler.compile_pi_agent(
            pol_unrestricted,
            allowed_mcp_names=mcp_names,
            native_skills_enabled=True,
        )
        self.assertFalse(c_unrestricted.no_builtin_tools)
        self.assertEqual(c_unrestricted.allowed_native_tools, PI_AGENT_NATIVE_ALL)
        self.assertEqual(c_unrestricted.disallowed_native_tools, ())
        self.assertTrue(c_unrestricted.allow_shell)
        self.assertTrue(c_unrestricted.allow_file_read)
        self.assertTrue(c_unrestricted.native_skills_enabled)
        self.assertEqual(c_unrestricted.gateway_allowed_native_tools, frozenset(PI_AGENT_NATIVE_ALL))
        self.assertEqual(c_unrestricted.allowed_mcp_tools, ("grasp", "locate", "move"))


class PiAgentAuditNativeSkillsTests(unittest.TestCase):
    def _resolved_pi_native_skills(self) -> Any:
        return resolve_harness(
            _make_protocol(
                agent={
                    "backend": "pi_agent",
                    "sdk_tools": {"mode": "allowlist", "allow_capabilities": ["file_read"]},
                },
                skills={
                    "enabled": True,
                    "disclosure_mode": "native_sdk",
                    "select": ["grasp-geometry", "rgb-grounding"],
                },
                telemetry={"strict_startup_audit": True},
            ),
            benchmark=_BENCHMARK,
            model=_PI_MODEL,
        )

    def test_strict_startup_audit_checks_dot_agents_skills_mount_for_pi_agent(self) -> None:
        resolved = self._resolved_pi_native_skills()
        bundle = SimpleNamespace(resolved=resolved, harness_sha256="a" * 64)
        schemas = [{"name": n} for n in sorted(resolved.mcp_tools.enabled_tool_names())]
        catalog = _StubSkillCatalog(names=("grasp-geometry", "rgb-grounding"))
        session = SimpleNamespace(episode=SimpleNamespace(_skill_catalog=catalog))

        # 1. Exact match under <session_dir>/scratch/.agents/skills passes and persists artifacts.
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "sess_ok"
            mount = sdir / "scratch" / ".agents" / "skills"
            (mount / "grasp-geometry").mkdir(parents=True)
            (mount / "rgb-grounding").mkdir(parents=True)

            _write_effective_audit_artifacts(
                harness_bundle=bundle,
                session=session,
                session_dir=sdir,
                final_schemas=schemas,
                assembled_prompt=Prompt(user="task", system="clean system prompt"),
                allow_storage_access=True,
            )

            eff_harness = json.loads((sdir / "effective_harness.json").read_text(encoding="utf-8"))
            self.assertEqual(eff_harness["effective_skills"], ["grasp-geometry", "rgb-grounding"])
            self.assertEqual(eff_harness["allowed_native_tools"], ["read", "grep", "find", "ls"])

        # 2. Missing mount directory raises RuntimeError.
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "sess_missing"
            (sdir / "scratch").mkdir(parents=True)
            with self.assertRaisesRegex(RuntimeError, "native_sdk mounted skills"):
                _write_effective_audit_artifacts(
                    harness_bundle=bundle,
                    session=session,
                    session_dir=sdir,
                    final_schemas=schemas,
                    assembled_prompt=Prompt(user="task", system="clean"),
                    allow_storage_access=True,
                )

        # 3. Extra unapproved skill under .agents/skills raises RuntimeError.
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "sess_extra"
            mount = sdir / "scratch" / ".agents" / "skills"
            (mount / "grasp-geometry").mkdir(parents=True)
            (mount / "rgb-grounding").mkdir(parents=True)
            (mount / "leaked-skill").mkdir(parents=True)
            with self.assertRaisesRegex(RuntimeError, "native_sdk mounted skills"):
                _write_effective_audit_artifacts(
                    harness_bundle=bundle,
                    session=session,
                    session_dir=sdir,
                    final_schemas=schemas,
                    assembled_prompt=Prompt(user="task", system="clean"),
                    allow_storage_access=True,
                )

        # 4. Skills mounted under .claude/skills instead of .agents/skills fail audit for pi_agent.
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "sess_wrong_dir"
            wrong_mount = sdir / "scratch" / ".claude" / "skills"
            (wrong_mount / "grasp-geometry").mkdir(parents=True)
            (wrong_mount / "rgb-grounding").mkdir(parents=True)
            with self.assertRaisesRegex(RuntimeError, "native_sdk mounted skills"):
                _write_effective_audit_artifacts(
                    harness_bundle=bundle,
                    session=session,
                    session_dir=sdir,
                    final_schemas=schemas,
                    assembled_prompt=Prompt(user="task", system="clean"),
                    allow_storage_access=True,
                )


if __name__ == "__main__":
    unittest.main()
