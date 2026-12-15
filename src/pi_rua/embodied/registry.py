"""Layer-2 aggregation of all embodied ToolConfigSpecs and default ToolMetadata."""

from __future__ import annotations

from pi_rua.core.tool_contracts import ToolConfigRegistry, ToolMetadata
from pi_rua.embodied.episode import TOOL_CONFIG_SPECS as EPISODE_TOOL_CONFIG_SPECS
from pi_rua.embodied.episode import EpisodeTools
from pi_rua.embodied.guidance.skills import SkillTools
from pi_rua.embodied.manipulation.provider import (
    TOOL_CONFIG_SPECS as MANIPULATION_TOOL_CONFIG_SPECS,
)
from pi_rua.embodied.manipulation.provider import (
    GripperTools,
)
from pi_rua.embodied.navigation.provider import (
    TOOL_CONFIG_SPECS as NAVIGATION_TOOL_CONFIG_SPECS,
)
from pi_rua.embodied.navigation.provider import (
    NavigationTools,
)
from pi_rua.embodied.perception.provider import (
    TOOL_CONFIG_SPECS as PERCEPTION_TOOL_CONFIG_SPECS,
)
from pi_rua.embodied.perception.provider import (
    SceneTools,
)
from pi_rua.embodied.planning.provider import TOOL_CONFIG_SPECS as PLANNING_TOOL_CONFIG_SPECS
from pi_rua.embodied.planning.provider import PlanningTools


def default_tool_config_registry() -> ToolConfigRegistry:
    """Return a fresh ToolConfigRegistry containing all embodied tool families."""
    return ToolConfigRegistry(
        (
            *PERCEPTION_TOOL_CONFIG_SPECS,
            *MANIPULATION_TOOL_CONFIG_SPECS,
            *EPISODE_TOOL_CONFIG_SPECS,
            *NAVIGATION_TOOL_CONFIG_SPECS,
            *PLANNING_TOOL_CONFIG_SPECS,
        )
    )


def default_embodied_tool_metadata() -> dict[str, ToolMetadata]:
    """Return static ToolMetadata for every embodied tool (for standalone projection/testing)."""
    metadata: dict[str, ToolMetadata] = {}
    for provider_cls in (SceneTools, GripperTools, EpisodeTools, SkillTools, NavigationTools, PlanningTools):
        for desc in provider_cls.declared_tool_descriptors():
            group = desc.group if desc.group is not None else provider_cls.group
            metadata[desc.tool_name] = ToolMetadata(
                policy=desc.policy,
                tags=desc.tags,
                group=group,
                compact_fn=desc.compact,
            )
    return metadata


__all__ = [
    "default_embodied_tool_metadata",
    "default_tool_config_registry",
]
