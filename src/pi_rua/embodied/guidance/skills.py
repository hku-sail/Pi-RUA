"""Read frozen skills via SkillCatalog and write isolated attempt-local skill overlays."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from pi_rua.core.contracts import RequestRejected
from pi_rua.core.tool_contracts import (
    ToolExecutionPolicy,
    ToolSpec,
)
from pi_rua.runtime.context.prompt import PromptContribution
from pi_rua.runtime.tools.toolkit import ToolOutput, ToolProvider, tool

NAMES = ("read_skill",)
_READ_SKILL_POLICY = ToolExecutionPolicy(resource_key="skills", concurrency="parallel")
_WRITE_SKILL_POLICY = ToolExecutionPolicy(resource_key="skills", concurrency="exclusive")


class ReadSkillArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=1)


class WriteSkillArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=1)
    content: str = Field(min_length=1)


def tool_policies() -> dict[str, ToolExecutionPolicy]:
    return {
        "read_skill": _READ_SKILL_POLICY,
        "write_skill": _WRITE_SKILL_POLICY,
    }


class _SkillReadListener:
    """Observe successful skill_read calls to suppress redundant SkillRouter suggestions."""

    def __init__(self, skill_router) -> None:
        self._skill_router = skill_router

    def on_tool_event(self, event) -> None:
        if getattr(event, "phase", None) != "finished":
            return
        if "skill_read" not in getattr(event, "tags", frozenset()):
            return
        if getattr(event, "error", None) is not None:
            return
        from pi_rua.embodied.guidance.skill_router import extract_skill_name_from_read_output

        skill_name = extract_skill_name_from_read_output(getattr(event, "output", None))
        if skill_name:
            self._skill_router.mark_read(skill_name)


def _prepare_read_skill(provider: SkillTools, spec: ToolSpec) -> ToolSpec | None:
    if not provider.enabled or provider.disclosure_mode == "native_sdk":
        return None
    return spec


def _prepare_write_skill(provider: SkillTools, spec: ToolSpec) -> ToolSpec | None:
    if not provider.enabled or provider.disclosure_mode == "native_sdk":
        return None
    if not provider._declaring_all and not provider.skill_writing:
        return None
    return spec


class SkillTools(ToolProvider):
    provider_id = "skills"
    group = "@skills"

    def __init__(
        self,
        episode,
        *,
        writing: bool = False,
        catalog=None,
        disclosure_mode: str = "mcp_unified",
        overlay_dir: Path | None = None,
        enabled: bool = True,
        skill_router=None,
    ):
        if disclosure_mode not in {"mcp_unified", "native_sdk"}:
            raise ValueError(f"Unsupported skills disclosure_mode: {disclosure_mode!r}")
        self.episode = episode
        self.skill_writing = bool(writing)
        self.catalog = catalog
        self.disclosure_mode = disclosure_mode
        self.enabled = bool(enabled)
        self.skill_router = skill_router
        self.namespace = episode.description.metadata.get("skill_namespace", episode.description.integration)
        self._overlay_dir = Path(overlay_dir).resolve() if overlay_dir is not None else None
        self._overlay_versions: dict[str, int] = {}
        self._declaring_all = False

    def _invoke_tool(self, handler, *args, **arguments):
        return self.episode.invoke(handler, *args, **arguments)

    @property
    def prompt_contributions(self):
        if not self.enabled or self.disclosure_mode != "mcp_unified" or self.catalog is None:
            return ()
        xml_block = self.catalog.render_l1_xml()
        if not xml_block:
            return ()
        return (PromptContribution(system=xml_block, source="skills/catalog"),)

    def get_declared_tools(self):
        self._declaring_all = True
        try:
            return self.get_tools()
        finally:
            self._declaring_all = False

    def lifecycle_listeners(self, episode):
        if self.skill_router is not None:
            return (_SkillReadListener(self.skill_router),)
        return ()

    def _resolve_overlay_path(self, path: str) -> tuple[str, Path]:
        if self._overlay_dir is None:
            raise RequestRejected("Attempt skill overlay is not configured")
        requested = Path(path.strip().replace("\\", "/"))
        if requested.is_absolute() or ".." in requested.parts or requested.suffix != ".md":
            raise RequestRejected("Overlay skill path must be a relative .md path without '..'")
        candidate = (self._overlay_dir / requested).resolve()
        if not candidate.is_relative_to(self._overlay_dir):
            raise RequestRejected("Overlay skill path escapes attempt overlay directory")
        return requested.as_posix(), candidate

    def _lookup_overlay_key(self, requested: str) -> str | None:
        norm = Path(str(requested).strip().replace("\\", "/")).as_posix()
        if norm in self._overlay_versions:
            return norm
        alt = f"{norm}/SKILL.md"
        if alt in self._overlay_versions:
            return alt
        return None

    @tool(
        description=(
            "Read an available skill Markdown document or one of its referenced guides. "
            "Pass a skill name or path listed in <available_skills> (e.g. '<skill-name>' or "
            "'<skill-name>/SKILL.md') or a relative '<skill>/references/*.md' path referenced inside a skill. "
            "Does not advance physics."
        ),
        args_model=ReadSkillArgs,
        policy=_READ_SKILL_POLICY,
        tags=("skill_read",),
        readonly=True,
        prepare=_prepare_read_skill,
    )
    def read_skill(self, path: str):
        if self.catalog is None:
            raise RequestRejected("Skill catalog is not available in this session")
        if self.skill_writing and self._overlay_dir is not None:
            overlay_key = self._lookup_overlay_key(path)
            if overlay_key is not None:
                _, overlay_candidate = self._resolve_overlay_path(overlay_key)
                data = overlay_candidate.read_bytes()
                return ToolOutput(extra={
                    "path": overlay_key,
                    "content": data.decode("utf-8"),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "source": "attempt_overlay",
                    "version": self._overlay_versions[overlay_key],
                })
        rel_path, candidate = self.catalog.resolve_allowed_file(path)
        try:
            data = candidate.read_bytes()
            content = data.decode("utf-8")
        except (OSError, UnicodeError) as error:
            raise RequestRejected(f"Cannot read skill {path!r}: {error}") from error
        extra: dict[str, object] = {
            "path": rel_path,
            "content": content,
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        if rel_path.endswith("/SKILL.md"):
            skill_name = rel_path.split("/", 1)[0]
            filtered_refs = self.catalog.filtered_references_for_skill(skill_name)
            if filtered_refs:
                entry = next((e for e in self.catalog.entries if e.name == skill_name), None)
                extra["available_references"] = list(entry.references) if entry is not None else []
                extra["unavailable_references"] = filtered_refs
        return ToolOutput(extra=extra)

    @tool(
        description=(
            "Write or update a UTF-8 Markdown skill note in this attempt's isolated writable overlay. "
            "Does not mutate frozen base skills and does not advance physics."
        ),
        args_model=WriteSkillArgs,
        policy=_WRITE_SKILL_POLICY,
        tags=("skill_write",),
        prepare=_prepare_write_skill,
    )
    def write_skill(self, path: str, content: str):
        if not self.skill_writing:
            raise RequestRejected("Skill writing is disabled for this session")
        # Isolated attempt-local overlay; never mutates frozen base skills.
        rel_path, candidate = self._resolve_overlay_path(path)
        data = content.encode("utf-8")
        candidate.parent.mkdir(parents=True, exist_ok=True)
        temporary = candidate.with_name(f".{candidate.name}.{uuid4().hex}.tmp")
        try:
            temporary.write_bytes(data)
            os.replace(temporary, candidate)
        finally:
            temporary.unlink(missing_ok=True)
        version = self._overlay_versions.get(rel_path, 0) + 1
        self._overlay_versions[rel_path] = version
        return ToolOutput(extra={
            "path": rel_path,
            "bytes_written": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "source": "attempt_overlay",
            "version": version,
        })
