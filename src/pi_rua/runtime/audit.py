"""Effective startup audit artifact persistence and strict_startup_audit assertions."""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from pi_rua.runtime.context.prompt import Prompt
from pi_rua.runtime.tools.jobs import JobTools

_SCRATCH_HELPERS_LOCK = threading.Lock()
_SCRATCH_SHELL_HELPERS: set[str] = set()


def register_scratch_shell_helper(relpath: str) -> None:
    """Register a scratch-relative shell helper path audited when shell/storage is disabled."""
    with _SCRATCH_HELPERS_LOCK:
        _SCRATCH_SHELL_HELPERS.add(str(relpath))


def registered_scratch_shell_helpers() -> tuple[str, ...]:
    """Return sorted registered scratch-relative shell helper paths."""
    with _SCRATCH_HELPERS_LOCK:
        return tuple(sorted(_SCRATCH_SHELL_HELPERS))


def _sha256_json(data: Any) -> str:
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _allowed_skill_tool_names(resolved: Any, session: Any, toolkit: Any) -> set[str]:
    if not (resolved.skills.enabled and resolved.skills.disclosure_mode == "mcp_unified"):
        return set()
    allowed: set[str] = set()
    if toolkit is not None and hasattr(toolkit, "get_tool_metadata"):
        for name, meta in toolkit.get_tool_metadata().items():
            if meta.group != "@skills":
                continue
            if "skill_write" in meta.tags and not resolved.skills.writing:
                continue
            allowed.add(name)
    for provider in getattr(session, "tool_providers", ()) or ():
        if getattr(provider, "group", None) != "@skills":
            continue
        for tool_def in provider.get_tools():
            if "skill_write" in tool_def.metadata.tags and not resolved.skills.writing:
                continue
            allowed.add(tool_def.name)
    return allowed


def _write_effective_audit_artifacts(
    *,
    harness_bundle,
    session,
    session_dir: Path,
    final_schemas: list[dict[str, Any]],
    assembled_prompt: Prompt,
    allow_storage_access: bool,
    observation_profile=None,
    toolkit=None,
    forbidden_scratch_helpers: Sequence[str] | None = None,
) -> None:
    """Persist effective_{tools,skills,harness}.json and run strict_startup_audit assertions."""
    from pi_rua.core.contracts import is_step_oracle_chain
    from pi_rua.core.spec import EffectiveCapabilities, EffectiveHarness
    from pi_rua.core.version import __version__
    from pi_rua.runtime.artifacts.run import write_json_atomic

    resolved = harness_bundle.resolved
    episode = getattr(session, "episode", None)
    actual_caps = getattr(episode, "_effective_capabilities", None) or EffectiveCapabilities()
    skill_catalog = getattr(episode, "_skill_catalog", None)

    visible_mcp_tools = tuple(sorted(spec["name"] for spec in final_schemas))
    effective_tools_sha256 = _sha256_json(final_schemas)
    prompt_text = assembled_prompt.flatten()
    effective_prompt_sha256 = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()

    write_json_atomic(
        session_dir / "effective_tools.json",
        {
            "effective_tools_sha256": effective_tools_sha256,
            "visible_mcp_tools": list(visible_mcp_tools),
            "allowed_native_tools": list(resolved.backend_policy.allowed_native_tools),
            "schemas": final_schemas,
        },
    )

    skills_audit = (
        skill_catalog.audit_record()
        if skill_catalog is not None
        else {"effective_skills": [], "filtered_out": {}, "disclosure_mode": resolved.skills.disclosure_mode}
    )
    write_json_atomic(session_dir / "effective_skills.json", skills_audit)

    episode_oracle_assisted = is_step_oracle_chain(episode)
    effective_harness = EffectiveHarness(
        coord_convention=resolved.coord_convention,
        resolved_harness_sha256=harness_bundle.harness_sha256,
        effective_tools_sha256=effective_tools_sha256,
        effective_prompt_sha256=effective_prompt_sha256,
        capabilities=actual_caps,
        visible_mcp_tools=visible_mcp_tools,
        allowed_native_tools=resolved.backend_policy.allowed_native_tools,
        effective_skills=skill_catalog.names if skill_catalog is not None else (),
        filtered_out_skills=dict(skill_catalog.filtered_out) if skill_catalog is not None else {},
        oracle_assisted=bool(resolved.guardrails.oracle_require_native_ended or episode_oracle_assisted),
        provenance={
            "pi_rua_version": __version__,
            "prompt_sections": [asdict(s) for s in assembled_prompt.sections],
            **({"oracle_badge": "[Step-Oracle-Advance]"} if episode_oracle_assisted else {}),
            **(
                {"task_requirements_attached": True}
                if bool(getattr(episode, "task_requirements", ""))
                else {}
            ),
        },
    )
    write_json_atomic(session_dir / "effective_harness.json", effective_harness.model_dump(mode="json"))

    if resolved.telemetry.strict_startup_audit:
        # 1. No disabled MCP tool may leak into final schemas.
        declared_enabled = set(resolved.mcp_tools.enabled_tool_names(episode=episode))
        allowed_skill_tools = _allowed_skill_tool_names(resolved, session, toolkit)
        allowed_job_tools = (
            set(JobTools.declared_tool_names())
            if resolved.execution.tool_return_mode == "background"
            else set()
        )
        allowed_obs_tools = (
            {t.name for t in observation_profile.tools}
            if observation_profile is not None
            else set()
        )
        unexpected_tools = sorted(
            set(visible_mcp_tools) - (declared_enabled | allowed_skill_tools | allowed_job_tools | allowed_obs_tools)
        )
        if unexpected_tools:
            raise RuntimeError(f"strict_startup_audit failed: unexpected MCP tools exposed: {unexpected_tools}")

        # 2. When storage access is disallowed, local session images/scratch paths must not leak into system prompt.
        if not allow_storage_access:
            sys_text = assembled_prompt.system or ""
            leaked_markers = [
                str(session_dir / "images"),
                str(session_dir / "scratch"),
            ]
            for marker in leaked_markers:
                if marker in sys_text:
                    raise RuntimeError(
                        f"strict_startup_audit failed: local path {marker!r} leaked into system prompt "
                        "despite shell/file read being disabled"
                    )

        # 3. Verify native_sdk mount matches effective_skills exactly (no extra skills leaked).
        if resolved.skills.enabled and resolved.skills.disclosure_mode == "native_sdk" and skill_catalog is not None:
            mount_dir = (
                session_dir / "scratch" / ".agents" / "skills"
                if resolved.agent.backend in {"codex", "pi_agent"}
                else session_dir / "scratch" / ".claude" / "skills"
            )
            discovered = tuple(sorted(p.name for p in mount_dir.iterdir() if p.is_dir())) if mount_dir.is_dir() else ()
            if discovered != tuple(sorted(skill_catalog.names)):
                raise RuntimeError(
                    f"strict_startup_audit failed: native_sdk mounted skills {discovered} != expected {sorted(skill_catalog.names)}"
                )

        # 4. Verify registered shell scratch helpers are never materialized when storage or shell is disabled.
        if not (allow_storage_access and resolved.backend_policy.can_execute_shell):
            helpers = (
                tuple(forbidden_scratch_helpers)
                if forbidden_scratch_helpers is not None
                else registered_scratch_shell_helpers()
            )
            for relpath in helpers:
                helper_path = session_dir / "scratch" / relpath
                if helper_path.exists() or helper_path.is_symlink():
                    raise RuntimeError(
                        f"strict_startup_audit failed: scratch/{relpath} materialized despite storage/shell being disabled"
                    )
