"""Session assembly: providers, executor, guardrails, and prompt-builder wiring."""

from __future__ import annotations

import importlib.resources
import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from uuid import uuid4

from pi_rua.core.constants import MCP_TOOL_PREFIX
from pi_rua.core.harness_spec import FrozenHarnessBundle
from pi_rua.core.integration_contracts import read_session_binding
from pi_rua.core.tool_contracts import ToolDef, ToolMetadata, ToolProvider
from pi_rua.embodied.manipulation.memory import (
    ManipulationMemoryAdapter,
    register_manipulation_adapters,
)
from pi_rua.embodied.presentation import (
    EmbodiedScratchSnapshotRule,
    EmbodiedStaticFieldDedupRule,
    ScratchSnapshotPromptContributor,
    register_embodied_presentation_adapters,
)
from pi_rua.envs.adapters import load_integration
from pi_rua.envs.adapters.base import EpisodeOutcome, IntegrationContext, IntegrationSession
from pi_rua.envs.observation import load_observation_profile
from pi_rua.envs.observation.tools import ObservationTools
from pi_rua.interfaces.config import (
    ResolvedSessionConfig,
    _MutableRuntimeBridge,
    restore_verified_bundle,
)
from pi_rua.runtime.artifacts.run import build_run_result, write_result_json
from pi_rua.runtime.artifacts.store import ArtifactStore
from pi_rua.runtime.audit import _write_effective_audit_artifacts
from pi_rua.runtime.context.memory.contracts import (
    GenericMemoryDomainAdapter,
    MemoryDomainAdapter,
)
from pi_rua.runtime.context.projection import ModelPayloadProjector
from pi_rua.runtime.context.prompt import Prompt, PromptContext, assemble_prompt, get_prompt_builder
from pi_rua.runtime.execution import ParallelToolExecutor, ToolExecutor
from pi_rua.runtime.runner import close_resource, finish_artifacts
from pi_rua.runtime.telemetry import TelemetrySession, create_telemetry
from pi_rua.runtime.telemetry.logging import get_logger
from pi_rua.runtime.tools.selection import select_tools
from pi_rua.runtime.tools.toolkit import Toolkit
from pi_rua.runtime.tools.workspace import WorkspaceProvider

logger = get_logger("session")


@dataclass
class SessionAssembly:
    """Shared assembly with environment resources owned by the session."""

    toolkit: Toolkit
    executor: ToolExecutor
    build_prompt: Callable[[str], Prompt]
    audit_prompt: Callable[[Prompt], None]
    integration_session: IntegrationSession
    session_dir: Path
    artifacts: ArtifactStore
    observation_profile: Any | None
    telemetry: TelemetrySession
    harness_bundle: FrozenHarnessBundle
    allowed_mcp_tool_names: frozenset[str]
    resolved_config: Any
    allow_automatic_retry: bool = True
    payload_projector: Any | None = None
    cached_provider_tools: tuple[tuple[ToolProvider, tuple[ToolDef, ...]], ...] = ()
    memory_domain_adapter: MemoryDomainAdapter | None = None


def _resolve_memory_domain_adapter(
    session: IntegrationSession,
    tool_metadata: Mapping[str, ToolMetadata],
) -> MemoryDomainAdapter:
    adapter_fn = getattr(session, "memory_domain_adapter", None)
    if callable(adapter_fn):
        chosen = adapter_fn()
        if isinstance(chosen, MemoryDomainAdapter):
            return chosen
    episode = getattr(session, "episode", None)
    ep_state = getattr(episode, "state", None)
    if bool(getattr(ep_state, "arms", None)) or any(
        "produces_snapshot" in meta.tags for meta in tool_metadata.values()
    ):
        return ManipulationMemoryAdapter()
    return GenericMemoryDomainAdapter()


def _mount_native_skills_if_enabled(
    resolved: Any,
    session: IntegrationSession,
    session_dir: Path,
) -> None:
    """Mount frozen skills for native_sdk disclosure mode using typed session binding."""
    skill_catalog = read_session_binding(
        session,
        "skill_catalog",
        legacy_episode_attr="_skill_catalog",
    )
    if not (resolved.skills.enabled and resolved.skills.disclosure_mode == "native_sdk" and skill_catalog is not None):
        return
    if resolved.agent.backend in {"codex", "pi_agent"}:
        skill_catalog.materialize_native_mount(session_dir / "scratch" / ".agents" / "skills")
    elif resolved.agent.backend == "claude_code":
        skill_catalog.materialize_native_mount(session_dir / "scratch" / ".claude" / "skills")


def _collect_tool_policies_and_listeners(
    integration_spec: Any,
    provider_tools_cache: list[tuple[ToolProvider, tuple[ToolDef, ...]]],
    observation_profile: Any | None,
    episode: Any,
) -> tuple[dict[str, Any], list[Any]]:
    policies = dict(integration_spec.tool_policies)
    for provider, provider_tools in provider_tools_cache:
        if type(provider).tool_policies is ToolProvider.tool_policies:
            policies.update({item.name: item.metadata.policy for item in provider_tools})
        else:
            policies.update(provider.tool_policies())
    listeners: list[Any] = []
    if observation_profile is not None:
        policies.update(observation_profile.policies)
        listeners.extend(observation_profile.listeners)
    for provider, _ in provider_tools_cache:
        listeners.extend(provider.lifecycle_listeners(episode))
    return policies, listeners


def _materialize_scratch_snap_tools(session_dir: Path) -> Path:
    """Copy the bundled read-only snap_tools.py helper into session_dir/scratch."""
    content = (
        importlib.resources.files("pi_rua.resources")
        .joinpath("scratch", "snap_tools.py")
        .read_bytes()
    )
    target = session_dir / "scratch" / "snap_tools.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    return target


def assemble_session(args: Any) -> SessionAssembly:
    """Assemble tools and executor through IntegrationSession without depending on transport details."""
    register_embodied_presentation_adapters()
    register_manipulation_adapters()
    session: IntegrationSession | None = None
    executor: ToolExecutor | None = None
    observation_profile: Any | None = None
    payload_projector: ModelPayloadProjector | None = None
    adapter_args: Any = None

    resolved_config: Any = args
    output_dir = getattr(resolved_config, "output_dir", None) or "outputs"
    session_id = (
        f"{resolved_config.integration}_{resolved_config.agent_backend or 'tools'}"
        f"_{int(time.time())}_{uuid4().hex[:8]}"
    )
    explicit_session_dir = getattr(resolved_config, "_session_dir", None)
    session_dir = Path(explicit_session_dir or Path(output_dir) / session_id).resolve()
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "scratch").mkdir(exist_ok=True)
    telemetry = create_telemetry(
        session_dir, getattr(resolved_config, "telemetry", "off"), component="harness"
    )

    artifacts = ArtifactStore(session_dir)
    try:
        harness_bundle = restore_verified_bundle(resolved_config)
        resolved = harness_bundle.resolved

        integration_mod = load_integration(resolved_config.integration)
        integration_spec = integration_mod.get_integration_spec()

        # Pass an isolated mutable bridge to legacy Layer-3 adapters that write runtime attrs on args.
        adapter_args = (
            resolved_config.to_mutable_bridge()
            if isinstance(resolved_config, ResolvedSessionConfig)
            else resolved_config
        )
        session = integration_spec.create_session(
            IntegrationContext(
                args=adapter_args,
                session_dir=session_dir,
                artifacts=artifacts,
                tracer=telemetry.tracer,
            )
        )
        assert session is not None
        session.start()

        if isinstance(resolved_config, ResolvedSessionConfig):
            resolved_config = adapter_args.apply_back().with_launch(session_dir=session_dir)

        presentation_mode = resolved.presentation.mode
        can_execute_shell = bool(resolved.backend_policy.can_execute_shell)
        allow_storage_access = bool(resolved.backend_policy.can_read_files)
        scratch_snapshot_enabled = bool(allow_storage_access)
        if scratch_snapshot_enabled and can_execute_shell:
            _materialize_scratch_snap_tools(session_dir)
        payload_projector = ModelPayloadProjector(
            resolved.presentation,
            omit_image_path=not resolved.backend_policy.can_read_files,
            session_dir=session_dir,
            write_scratch_snapshot=scratch_snapshot_enabled,
            rules=(EmbodiedScratchSnapshotRule(), EmbodiedStaticFieldDedupRule()),
        )
        episode = getattr(session, "episode", None)
        if episode is not None:
            episode.resolve_snapshot_id = payload_projector.resolve_snapshot_id

        telemetry.annotate(
            integration=resolved_config.integration,
            agent_backend=resolved_config.agent_backend,
            model=resolved_config.model,
            tool_return_mode=resolved_config.tool_return_mode,
            resource_scheduling=resolved_config.resource_scheduling,
        )

        # Materialize and cache provider.get_tools() exactly ONCE per provider.
        provider_tools_cache: list[tuple[ToolProvider, tuple[ToolDef, ...]]] = [
            (provider, tuple(provider.get_tools()))
            for provider in session.tool_providers
        ]
        skill_names = {
            tool.name
            for provider, provider_tools in provider_tools_cache
            if provider.group == "@skills"
            for tool in provider_tools
        }
        allowed_v2_names = set(resolved.mcp_tools.enabled_tool_names(episode=episode)) | skill_names

        # Conditionally register WorkspaceProvider only when workspace tools are enabled or tool_debug is on.
        workspace_tool_names = frozenset(
            spec.name for spec in WorkspaceProvider.declared_tool_specs_static()
        )
        tool_debug = bool(getattr(resolved_config, "tool_debug", False))
        if tool_debug or bool(allowed_v2_names & workspace_tool_names):
            ws_provider = WorkspaceProvider()
            provider_tools_cache.append((ws_provider, tuple(ws_provider.get_tools())))

        tool_providers = tuple(provider for provider, _ in provider_tools_cache)
        tools = [
            tool
            for _, provider_tools in provider_tools_cache
            for tool in provider_tools
            if tool.name in allowed_v2_names
        ]

        profile_name = getattr(resolved_config, "observation_profile", "none")
        if profile_name != "none":
            if resolved_config.resource_scheduling != "per-resource":
                raise ValueError(
                    "observation profiles currently require --resource-scheduling per-resource"
                )
            profile_mod = load_observation_profile(profile_name)
            loaded_profile = profile_mod.create_observation_profile(
                session.episode,
                session_dir,
            )
            observation_profile = loaded_profile
            tools.extend(loaded_profile.tools)

        selection = None
        if tool_debug:
            declared = [tool for provider in tool_providers for tool in provider.get_declared_tools()]
            declared.extend(
                observation_profile.tools
                if observation_profile is not None
                else ObservationTools(None).get_declared_tools()
            )
            selection = select_tools(declared, getattr(resolved_config, "tools", ()))
            tools = list(selection.tools)

        # Compute single EffectiveToolset AFTER all filtering, then sync providers & prompt names.
        active_tool_names = frozenset(tool.name for tool in tools)
        for provider in session.tool_providers:
            provider.set_active_tool_names(active_tool_names)

        toolkit = Toolkit()
        # Preserve tool order so provider composition does not change model-visible schema order.
        toolkit.register_tools(sorted(tools, key=lambda tool: tool.name))

        policies, listeners = _collect_tool_policies_and_listeners(
            integration_spec,
            provider_tools_cache,
            observation_profile,
            episode,
        )

        executor = ParallelToolExecutor(
            toolkit,
            policies,
            listeners=tuple(listeners),
            tracer=telemetry.tracer,
            tool_return_mode=resolved_config.tool_return_mode,
            resource_scheduling=resolved_config.resource_scheduling,
            control_tool_names=None if selection is None else selection.control_names,
            payload_projector=payload_projector,
        )
        tool_metadata = executor.get_tool_metadata()
        payload_projector.set_tool_metadata(tool_metadata)
        memory_domain_adapter = _resolve_memory_domain_adapter(session, tool_metadata)
        final_schemas = executor.get_tool_schemas()
        (session_dir / "tools.json").write_text(
            json.dumps(final_schemas, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        if selection is not None:
            (session_dir / "tool_selection.json").write_text(
                json.dumps(selection.record(final_schemas), indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )

        prompt_tool_names = tuple(sorted(spec["name"] for spec in final_schemas))
        allowed_mcp_wire_names = frozenset(MCP_TOOL_PREFIX + name for name in prompt_tool_names)

        # The callback is internal bookkeeping; completion tools return only a submission receipt.
        toolkit.set_solved_fn(session.task_succeeded)
        description = getattr(episode, "description", None)
        prompt_integration = getattr(description, "integration", resolved_config.integration)
        if prompt_integration != resolved_config.integration:
            try:
                load_integration(prompt_integration)
            except ValueError:
                pass
        prompt_builder = get_prompt_builder(prompt_integration)

        bundle_path = (
            resolved_config.bundle.path
            if isinstance(resolved_config, ResolvedSessionConfig)
            else Path(resolved_config._harness_bundle_path).resolve()
        )
        bundle_root = bundle_path.parent
        frozen_core_file = (
            (bundle_root / harness_bundle.assets.core_prompt.frozen_relpath).resolve()
            if harness_bundle.assets.core_prompt is not None
            else None
        )
        frozen_system_files = tuple(
            (bundle_root / entry.frozen_relpath).resolve()
            for entry in harness_bundle.assets.prompt_files
        )
        skills_disclosure_mode = resolved.skills.disclosure_mode
        _mount_native_skills_if_enabled(resolved, session, session_dir)

        prompt_context = PromptContext(
            integration_name=prompt_integration,
            interaction_mode=getattr(resolved_config, "interaction_mode", "tool_calling"),
            task="",
            episode=session.episode,
            session_dir=session_dir,
            observation_profile=profile_name,
            tool_return_mode=resolved_config.tool_return_mode,
            resource_scheduling=resolved_config.resource_scheduling,
            tool_names=prompt_tool_names,
            skill_writing=getattr(resolved_config, "skill_writing", False),
            codex_shell_tools=getattr(resolved_config, "codex_shell_tools", True),
            skills_disclosure_mode=skills_disclosure_mode,
            frozen_core_file=frozen_core_file,
            frozen_system_files=frozen_system_files,
            prompt_hint=resolved.prompts.hint,
            allow_storage_access=allow_storage_access,
            presentation_mode=presentation_mode,
            scratch_snapshot_enabled=scratch_snapshot_enabled,
            can_execute_shell=can_execute_shell,
            tool_metadata=tool_metadata,
        )
        contributions = tuple(getattr(observation_profile, "prompt_contributions", ()))

        def audit_final_prompt(final_prompt: Prompt) -> None:
            _write_effective_audit_artifacts(
                harness_bundle=harness_bundle,
                session=session,
                session_dir=session_dir,
                final_schemas=final_schemas,
                assembled_prompt=final_prompt,
                allow_storage_access=bool(allow_storage_access),
                observation_profile=observation_profile,
                toolkit=toolkit,
                forbidden_scratch_helpers=("snap_tools.py",),
            )

        def build_prompt(task: str) -> Prompt:
            context = replace(prompt_context, task=task)
            base_prompt = prompt_builder(context)
            for provider in session.tool_providers:
                for contribution in provider.prompt_contributions:
                    base_prompt = base_prompt.append(
                        system=contribution.system,
                        user=contribution.user,
                        source=contribution.source,
                        layer="tool_contract",
                    )
            return assemble_prompt(
                base_prompt,
                context,
                contributions,
                contributors=(ScratchSnapshotPromptContributor(),),
            )

        return SessionAssembly(
            toolkit=toolkit,
            executor=executor,
            build_prompt=build_prompt,
            audit_prompt=audit_final_prompt,
            integration_session=session,
            session_dir=session_dir,
            artifacts=artifacts,
            observation_profile=observation_profile,
            telemetry=telemetry,
            harness_bundle=harness_bundle,
            allowed_mcp_tool_names=allowed_mcp_wire_names,
            resolved_config=resolved_config,
            allow_automatic_retry=integration_spec.allow_automatic_retry,
            payload_projector=payload_projector,
            cached_provider_tools=tuple(provider_tools_cache),
            memory_domain_adapter=memory_domain_adapter,
        )
    except BaseException as exc:
        # Stop producers and finish persistence before publishing even a failed startup.
        for resource in (payload_projector, executor, observation_profile, session, telemetry):
            close_resource(resource)
        artifact_storage = finish_artifacts(artifacts)
        if isinstance(adapter_args, _MutableRuntimeBridge):
            resolved_config = adapter_args.apply_back().with_launch(session_dir=session_dir)
        elif isinstance(resolved_config, ResolvedSessionConfig):
            resolved_config = resolved_config.with_launch(session_dir=session_dir)
        is_interrupted = isinstance(exc, KeyboardInterrupt)
        try:
            record = build_run_result(
                resolved_config,
                agent_result=None,
                error_msg="Interrupted by user (Ctrl-C)" if is_interrupted else str(exc),
                elapsed_s=0.0,
                outcome=EpisodeOutcome(
                    success=None,
                    accepted=False,
                    failure_category="user_interrupted" if is_interrupted else "session_start_failed",
                ),
                artifact_storage=artifact_storage,
            )
            write_result_json(session_dir, record)
        except Exception as write_error:
            logger.warning("Failed to record startup failure: %s", write_error)
        raise
