"""Thin recipe adapter between exp_runner and pi_rua's shared Harness v2 resolver.

Boundary rule (handoff/architecture_v2/yaml/README.md §7.1):
- NEVER duplicate Harness defaults or cross-field validation rules here.
- Delegate resolution, validation, and asset freezing to pi_rua.core.resolver
  and pi_rua.runtime.artifacts.assets.
"""

from __future__ import annotations

import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pi_rua.core.resolver import resolve_harness
from pi_rua.core.spec import FrozenHarnessBundle, ResolvedHarness
from pi_rua.embodied.registry import default_tool_config_registry
from pi_rua.runtime.artifacts.assets import (
    RESOLVED_HARNESS_FILENAME,
    freeze_assets,
    load_and_verify_bundle,
)


def is_v2_protocol(protocol_cfg: Mapping[str, Any]) -> bool:
    return protocol_cfg.get("schema_version") == 2


def resolve_experiment_harness(
    *,
    benchmark_cfg: Mapping[str, Any],
    protocol_cfg: Mapping[str, Any],
    model_cfg: Mapping[str, Any],
    harness_overrides: Mapping[str, Any] | None = None,
) -> ResolvedHarness:
    """Resolve a v2 protocol + benchmark/model inheritance + optional experiment overrides."""
    if not is_v2_protocol(protocol_cfg):
        raise ValueError(
            f"Expected schema_version: 2 protocol, got {protocol_cfg.get('schema_version')!r}"
        )
    return resolve_harness(
        protocol_cfg,
        benchmark=benchmark_cfg,
        model=model_cfg,
        harness_overrides=harness_overrides,
        tool_registry=default_tool_config_registry(),
    )


def freeze_experiment_harness(
    resolved: ResolvedHarness,
    *,
    workspace_root: Path,
    run_dir: Path,
) -> tuple[FrozenHarnessBundle, Path]:
    """Freeze resolved harness + referenced assets atomically into run_dir."""
    bundle = freeze_assets(resolved, workspace_root=workspace_root, run_dir=run_dir)
    return bundle, (run_dir / RESOLVED_HARNESS_FILENAME).resolve()


def verify_experiment_harness(bundle_path: Path | str) -> FrozenHarnessBundle:
    """Verify frozen harness bundle before worker execution."""
    return load_and_verify_bundle(bundle_path, tool_registry=default_tool_config_registry())


def preview_harness_plan(
    resolved: ResolvedHarness,
    *,
    workspace_root: Path,
    pre_frozen_bundle: FrozenHarnessBundle | None = None,
) -> dict[str, Any]:
    """Produce a dry-run plan preview (including deterministic harness_sha256) without side effects."""
    if pre_frozen_bundle is not None:
        bundle = pre_frozen_bundle
    else:
        with tempfile.TemporaryDirectory(prefix="exp_harness_plan_") as tmpdir:
            bundle = freeze_assets(resolved, workspace_root=workspace_root, run_dir=Path(tmpdir))
    bp = resolved.backend_policy
    return {
        "schema_version": resolved.schema_version,
        "name": resolved.name,
        "harness_sha256": bundle.harness_sha256,
        "backend": resolved.agent.backend,
        "interaction_mode": resolved.agent.interaction_mode,
        "sdk_tools_mode": bp.sdk_tools_mode,
        "allowed_native_tools": list(bp.allowed_native_tools),
        "declared_mcp_tools": sorted(resolved.mcp_tools.enabled_tool_names()),
        "skills": {
            "enabled": resolved.skills.enabled,
            "disclosure_mode": resolved.skills.disclosure_mode,
            "selected_skills": list(bundle.assets.selected_skills),
            "capability_filtering": "pending_runtime_probe" if resolved.skills.auto_filter_by_capabilities else "disabled",
        },
        "prompts": {
            "frozen_core_file": (
                bundle.assets.core_prompt.logical_id if bundle.assets.core_prompt is not None else None
            ),
            "frozen_system_files": [entry.logical_id for entry in bundle.assets.prompt_files],
            "hint": resolved.prompts.hint,
        },
        "sensors": resolved.sensors.model_dump(mode="json"),
        "presentation": resolved.presentation.model_dump(mode="json"),
        "execution": {
            "tool_return_mode": resolved.execution.tool_return_mode,
            "resource_scheduling": resolved.execution.resource_scheduling,
            "context_policy": resolved.execution.context_policy,
            **({"memory": resolved.execution.memory.model_dump()} if resolved.execution.memory else {}),
            "max_turns": resolved.execution.max_turns,
            "episode_timeout_s": resolved.execution.episode_timeout_s,
            **(
                {"stop_on_episode_ended": True}
                if resolved.execution.stop_on_episode_ended
                else {}
            ),
        },
        "guardrails": resolved.guardrails.model_dump(mode="json"),
        "oracle_assisted": resolved.guardrails.oracle_require_native_ended,
        "runtime_environment_capabilities": "pending_runtime_probe",
    }
