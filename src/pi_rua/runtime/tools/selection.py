"""Explicit pi-rua visibility selection derived purely from ToolMetadata.group."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from pi_rua.runtime.tools.jobs import JobTools
from pi_rua.runtime.tools.toolkit import ToolDef


@dataclass(frozen=True)
class ToolSelection:
    requested: tuple[str, ...]
    expanded: tuple[str, ...]
    tools: tuple[ToolDef, ...]
    control_names: tuple[str, ...]

    def record(self, schemas: list[dict]) -> dict:
        """Record the actual executor surface, including selected job controls."""
        return {
            "requested": list(self.requested),
            "expanded": list(self.expanded),
            "visible": [spec["name"] for spec in schemas],
            "schemas": schemas,
        }


def build_tool_groups(
    declared_tools: Iterable[ToolDef],
    control_tools: Iterable[ToolDef] | None = None,
) -> dict[str, tuple[str, ...]]:
    """Build @group -> tool names mapping dynamically from tool metadata."""
    groups: dict[str, list[str]] = {}
    controls = tuple(control_tools) if control_tools is not None else tuple(JobTools.declared_tool_defs_static())
    for tool_def in (*declared_tools, *controls):
        group = tool_def.metadata.group
        if group:
            bucket = groups.setdefault(group, [])
            if tool_def.name not in bucket:
                bucket.append(tool_def.name)
    return {group: tuple(names) for group, names in groups.items()}


def select_tools(
    declared_tools: Iterable[ToolDef],
    selectors: Iterable[str],
    *,
    control_tools: Iterable[ToolDef] | None = None,
) -> ToolSelection:
    """Expand explicit groups/names from declared metadata; never infer dependencies or enable services."""
    declared = tuple(declared_tools)
    controls_list = tuple(control_tools) if control_tools is not None else tuple(JobTools.declared_tool_defs_static())
    catalog: dict[str, ToolDef] = {}
    for tool_def in declared:
        if tool_def.name in catalog:
            raise ValueError(f"Duplicate tool declaration: {tool_def.name}")
        catalog[tool_def.name] = tool_def
    controls = {tool_def.name for tool_def in controls_list}
    if overlap := controls.intersection(catalog):
        raise ValueError(f"Tool names reserved by runtime controls: {sorted(overlap)}")

    groups = build_tool_groups(declared, controls_list)
    requested = tuple(selectors)
    expanded: dict[str, None] = {}
    for selector in requested:
        if selector.startswith("@") and selector not in groups:
            raise ValueError(f"Unknown tool group: {selector}")
        for name in groups.get(selector, (selector,)):
            if name not in catalog and name not in controls:
                raise ValueError(f"Unknown tool: {name} (selector {selector})")
            expanded[name] = None
    return ToolSelection(
        requested=requested,
        expanded=tuple(expanded),
        tools=tuple(catalog[name] for name in expanded if name in catalog),
        control_names=tuple(name for name in expanded if name in controls),
    )
