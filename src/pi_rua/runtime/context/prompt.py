"""Environment prompt builders and shared runtime assembly."""

from __future__ import annotations

import hashlib
import importlib.resources
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pi_rua.runtime.artifacts.atomic import write_text_atomic
from pi_rua.runtime.artifacts.contracts import EFFECTIVE_PROMPT_MD

_PLACEHOLDER = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")


@dataclass(frozen=True)
class PromptSection:
    """Provenance record for one appended prompt section."""

    role: Literal["system", "user"]
    layer: str
    source: str
    chars: int
    sha256: str


def _make_section(
    role: Literal["system", "user"],
    layer: str,
    source: str,
    text: str,
) -> PromptSection:
    return PromptSection(
        role=role,
        layer=layer,
        source=source,
        chars=len(text),
        sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


@dataclass(frozen=True)
class Prompt:
    """Initial system/user input for one agent session."""

    user: str
    system: str | None = None
    sources: tuple[str, ...] = ()
    sections: tuple[PromptSection, ...] = ()

    def __post_init__(self) -> None:
        if not self.sections and (self.system or self.user):
            initial: list[PromptSection] = []
            if self.system:
                sys_source = (
                    self.sources[0]
                    if len(self.sources) >= 1 and self.sources[0]
                    else "adapter:system"
                )
                initial.append(_make_section("system", "adapter_facts", sys_source, self.system))
            if self.user:
                user_source = (
                    self.sources[1]
                    if len(self.sources) >= 2 and self.sources[1]
                    else "adapter:user"
                )
                initial.append(_make_section("user", "adapter_facts", user_source, self.user))
            object.__setattr__(self, "sections", tuple(initial))

    def flatten(self) -> str:
        """Flatten input for agents accepting a single string."""
        if self.system is None:
            return self.user
        return f"{self.system.rstrip()}\n\n{self.user.lstrip()}"

    def append(
        self,
        *,
        system: str | None = None,
        user: str | None = None,
        source: str | None = None,
        layer: str = "unknown",
    ) -> Prompt:
        """Append a section with consistent paragraph spacing and source tracking."""
        next_system = self.system
        next_sections = list(self.sections)
        if system:
            next_system = _append_text(next_system, system)
            next_sections.append(
                _make_section("system", layer, source or f"{layer}:system", system)
            )
        next_user = self.user
        if user:
            next_user = _append_text(next_user, user)
            next_sections.append(
                _make_section("user", layer, source or f"{layer}:user", user)
            )
        sources = self.sources + ((source,) if source else ())
        return Prompt(
            user=next_user,
            system=next_system,
            sources=sources,
            sections=tuple(next_sections),
        )


@dataclass(frozen=True, init=False)
class PromptContext:
    """Complete prompt inputs for one agent session."""

    integration_name: str
    task: str
    episode: Any | None = None
    session_dir: Path | None = None
    observation_profile: str = "none"
    skill_writing: bool = False
    interaction_mode: str = "tool_calling"
    tool_return_mode: str = "background"
    resource_scheduling: str = "per-resource"
    tool_names: tuple[str, ...] = ()
    codex_shell_tools: bool = True
    skills_disclosure_mode: str = "mcp_unified"
    frozen_core_file: Path | None = None
    frozen_system_files: tuple[Path, ...] = ()
    prompt_hint: str | None = None
    allow_storage_access: bool | None = None
    presentation_mode: str = "compact"
    observation_artifact_enabled: bool = False
    can_execute_shell: bool = False
    tool_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        integration_name: str,
        task: str,
        episode: Any | None = None,
        session_dir: Path | None = None,
        observation_profile: str = "none",
        skill_writing: bool = False,
        interaction_mode: str = "tool_calling",
        tool_return_mode: str = "background",
        resource_scheduling: str = "per-resource",
        tool_names: tuple[str, ...] = (),
        codex_shell_tools: bool = True,
        skills_disclosure_mode: str = "mcp_unified",
        frozen_core_file: Path | None = None,
        frozen_system_files: tuple[Path, ...] = (),
        prompt_hint: str | None = None,
        allow_storage_access: bool | None = None,
        presentation_mode: str = "compact",
        observation_artifact_enabled: bool = False,
        can_execute_shell: bool = False,
        tool_metadata: Mapping[str, Any] | None = None,
        *,
        scratch_snapshot_enabled: bool | None = None,
    ) -> None:
        resolved_artifact = bool(
            observation_artifact_enabled
            if scratch_snapshot_enabled is None
            else (observation_artifact_enabled or scratch_snapshot_enabled)
        )
        object.__setattr__(self, "integration_name", integration_name)
        object.__setattr__(self, "task", task)
        object.__setattr__(self, "episode", episode)
        object.__setattr__(self, "session_dir", session_dir)
        object.__setattr__(self, "observation_profile", observation_profile)
        object.__setattr__(self, "skill_writing", skill_writing)
        object.__setattr__(self, "interaction_mode", interaction_mode)
        object.__setattr__(self, "tool_return_mode", tool_return_mode)
        object.__setattr__(self, "resource_scheduling", resource_scheduling)
        object.__setattr__(self, "tool_names", tool_names)
        object.__setattr__(self, "codex_shell_tools", codex_shell_tools)
        object.__setattr__(self, "skills_disclosure_mode", skills_disclosure_mode)
        object.__setattr__(self, "frozen_core_file", frozen_core_file)
        object.__setattr__(self, "frozen_system_files", frozen_system_files)
        object.__setattr__(self, "prompt_hint", prompt_hint)
        object.__setattr__(self, "allow_storage_access", allow_storage_access)
        object.__setattr__(self, "presentation_mode", presentation_mode)
        object.__setattr__(self, "observation_artifact_enabled", resolved_artifact)
        object.__setattr__(self, "can_execute_shell", can_execute_shell)
        object.__setattr__(self, "tool_metadata", {} if tool_metadata is None else tool_metadata)

    @property
    def scratch_snapshot_enabled(self) -> bool:
        """Deprecated compatibility alias for ``observation_artifact_enabled``."""
        return self.observation_artifact_enabled


@dataclass(frozen=True)
class PromptContribution:
    """Capability-profile content that can be composed into the final prompt."""

    system: str | None = None
    user: str | None = None
    source: str | None = None


@runtime_checkable
class PromptContributor(Protocol):
    """Domain or tool-layer prompt contributor invoked during ``assemble_prompt``."""

    contributor_id: str
    layer: str

    def contribute(self, context: PromptContext) -> PromptContribution | None: ...


PromptBuilder = Callable[[PromptContext], Prompt]
TaskPromptBuilder = Callable[[str], Prompt]

_CONTRIBUTOR_LOCK = threading.Lock()
_PROMPT_CONTRIBUTORS: dict[str, PromptContributor] = {}


def register_prompt_contributor(contributor: PromptContributor) -> None:
    """Register a domain PromptContributor by its unique ``contributor_id``."""
    with _CONTRIBUTOR_LOCK:
        _PROMPT_CONTRIBUTORS[contributor.contributor_id] = contributor


def list_prompt_contributors() -> tuple[PromptContributor, ...]:
    """Return registered PromptContributors in registration order."""
    with _CONTRIBUTOR_LOCK:
        return tuple(_PROMPT_CONTRIBUTORS.values())


def _runtime_mechanics_resources(context: PromptContext) -> tuple[str, ...]:
    if context.tool_return_mode == "immediate":
        return (
            "tool_calling.md",
            f"resource_{context.resource_scheduling}.md",
            f"return_{context.tool_return_mode}.md",
        )
    return (
        "tool_calling.md",
        "batch.md",
        f"resource_{context.resource_scheduling}.md",
        f"return_{context.tool_return_mode}.md",
    )


def _append_skill_writing_section(prompt: Prompt, context: PromptContext, prompts: Path) -> Prompt:
    if not context.skill_writing:
        return prompt
    if context.skills_disclosure_mode == "mcp_unified":
        return prompt.append(
            system=(
                "Skill writing is enabled via the registered skill-writing tool into an isolated "
                "attempt-local overlay. Frozen base skills remain read-only; written notes take "
                "effect only within this attempt."
            ),
            source="runtime/skill_writing_overlay",
            layer="skill_writing",
        )
    namespace = context.integration_name
    if context.episode is not None:
        namespace = context.episode.description.metadata.get("skill_namespace", namespace)
    path = prompts / "guides" / "meta_skill.md"
    return prompt.append(
        system=_render(path, {"skill_namespace": namespace}),
        source=str(path),
        layer="skill_writing",
    )


def assemble_prompt(
    base: Prompt,
    context: PromptContext,
    contributions: tuple[PromptContribution, ...] = (),
    *,
    contributors: Sequence[PromptContributor] | None = None,
) -> Prompt:
    """Append enabled runtime guidance and domain contributors, then persist effective prompt."""
    prompts = get_prompts_dir()
    prompt = base
    if context.tool_return_mode not in {"immediate", "background"}:
        raise ValueError(f"Invalid tool return mode: {context.tool_return_mode}")
    if context.resource_scheduling not in {"per-resource", "global-serial"}:
        raise ValueError(f"Invalid resource scheduling: {context.resource_scheduling}")
    if context.interaction_mode != "tool_calling":
        raise ValueError(f"Invalid interaction mode: {context.interaction_mode}")

    for name in _runtime_mechanics_resources(context):
        prompt = _append_resource(prompt, prompts / "runtime" / name, layer="runtime_mechanics")
    if context.frozen_core_file is not None:
        prompt = _append_resource(prompt, Path(context.frozen_core_file), layer="domain_core")
    for sys_file in context.frozen_system_files:
        prompt = _append_resource(prompt, Path(sys_file), layer="user_system_file")
    hint_text = (context.prompt_hint or "").strip()
    if hint_text:
        prompt = prompt.append(system=hint_text, source="prompts.hint", layer="user_hint")
    prompt = _append_skill_writing_section(prompt, context, prompts)
    if context.observation_profile != "none":
        for contribution in contributions:
            prompt = prompt.append(
                system=contribution.system,
                user=contribution.user,
                source=contribution.source,
                layer="observation_profile",
            )
    if context.session_dir is not None:
        include_storage = (
            context.allow_storage_access
            if context.allow_storage_access is not None
            else context.codex_shell_tools
        )
        if include_storage:
            path = prompts / "runtime" / "storage_access.md"
            prompt = prompt.append(
                system=_render(
                    path,
                    {
                        "images_dir": str(context.session_dir / "images"),
                        "scratch_dir": str(context.session_dir / "scratch"),
                    },
                ),
                source=str(path),
                layer="storage_access",
            )

    active_contributors = (
        tuple(contributors) if contributors is not None else list_prompt_contributors()
    )
    for contributor in active_contributors:
        contrib = contributor.contribute(context)
        if contrib is not None and (contrib.system or contrib.user):
            prompt = prompt.append(
                system=contrib.system,
                user=contrib.user,
                source=contrib.source or contributor.contributor_id,
                layer=contributor.layer,
            )

    if context.session_dir is not None:
        write_text_atomic(context.session_dir / EFFECTIVE_PROMPT_MD, prompt.flatten())
    return prompt


def _append_resource(prompt: Prompt, path: Path, *, layer: str = "unknown") -> Prompt:
    return prompt.append(system=path.read_text(encoding="utf-8"), source=str(path), layer=layer)


def get_prompts_dir() -> Path:
    """Resolve bundled prompt resources independently of module depth or working directory."""
    return Path(str(importlib.resources.files("pi_rua.resources").joinpath("prompts")))


def render_prompt_files(
    prompt_dir: str | Path,
    *,
    variables: Mapping[str, object],
) -> Prompt:
    """Render system.md and user.md while preserving message roles."""
    prompt_path = Path(prompt_dir)
    return Prompt(
        system=_render(prompt_path / "system.md", variables),
        user=_render(prompt_path / "user.md", variables),
        sources=(str(prompt_path / "system.md"), str(prompt_path / "user.md")),
    )


def _render(path: Path, variables: Mapping[str, object]) -> str:
    text = path.read_text(encoding="utf-8")

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in variables:
            raise KeyError(f"missing prompt variable {name!r} for {path}")
        return str(variables[name])

    return _PLACEHOLDER.sub(replace, text)


def _append_text(current: str | None, addition: str) -> str:
    """Join prompt sections using stable blank-line rules."""
    if not current:
        return addition
    return f"{current.rstrip()}\n\n{addition.lstrip()}"


_PROMPT_REGISTRY: dict[str, PromptBuilder] = {}


def register_prompt_builder(integration: str) -> Callable[[PromptBuilder], PromptBuilder]:
    """Register the environment builder for one integration."""
    def wrapper(builder: PromptBuilder) -> PromptBuilder:
        _PROMPT_REGISTRY[integration] = builder
        return builder

    return wrapper


def get_prompt_builder(integration: str) -> PromptBuilder:
    """Resolve an environment builder, falling back to the generic base prompt."""
    return _PROMPT_REGISTRY.get(integration, _PROMPT_REGISTRY["*"])


def list_prompt_builders() -> tuple[str, ...]:
    """List integrations with registered environment builders."""
    return tuple(sorted(_PROMPT_REGISTRY))


@register_prompt_builder("*")
def _default_prompt(context: PromptContext) -> Prompt:
    return Prompt(
        system=(
            f"You are an embodied agent interacting with a prepared environment through the {context.integration_name!r} integration. "
            "Use the registered tools to complete the instruction and verify effects with current observations. "
            "Do not inspect source code, scripts, processes, servers, or simulator internals. "
            "Do not use shell/exec or bypass the registered tools."
        ),
        user=context.task,
    )
