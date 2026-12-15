"""Bind Habitat R2R-CE sessions to the Layer-2 NavigationTools and optional SkillTools providers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pi_rua.core.resolver import validate_environment
from pi_rua.core.spec import EffectiveCapabilities
from pi_rua.embodied.guidance.catalog import SkillCatalog
from pi_rua.embodied.guidance.skill_router import SkillRouter
from pi_rua.embodied.guidance.skills import SkillTools
from pi_rua.embodied.navigation import (
    NAVIGATION_SKILL_RULES,
    NavigationToolConfig,
    NavigationTools,
    tool_policies,
)
from pi_rua.embodied.perception.snapshots import manifest_camera_size_hw
from pi_rua.envs.adapters.prepared_episode import PreparedEpisodeSession


def _navigation_options(resolved: Any) -> dict[str, Any]:
    nav_cfg = resolved.mcp_tools.config_for("navigation")
    if isinstance(nav_cfg, NavigationToolConfig):
        return {
            "observe_after_step": nav_cfg.observe_after_step,
            "visual_progress": nav_cfg.visual_progress,
            "stagnant_mae_threshold": nav_cfg.stagnant_mae_threshold,
        }
    default_threshold = NavigationToolConfig().stagnant_mae_threshold
    return {
        "observe_after_step": bool(getattr(nav_cfg, "observe_after_step", False)),
        "visual_progress": bool(getattr(nav_cfg, "visual_progress", False)),
        "stagnant_mae_threshold": float(getattr(nav_cfg, "stagnant_mae_threshold", default_threshold)),
    }


def _configure_tools(session: Any) -> tuple[Any, ...]:
    episode = session.episode
    bundle = getattr(session.args, "_verified_harness_bundle", None)
    if bundle is None:
        raise ValueError(
            "configure_tools requires a verified FrozenHarnessBundle (_verified_harness_bundle); "
            "legacy v1 execution has been removed"
        )
    resolved = bundle.resolved
    sizes: dict[str, tuple[int, int]] = {
        name: manifest_camera_size_hw(view)
        for name, view in episode.latest_snapshot["cameras"].items()
    }
    capabilities = EffectiveCapabilities(cameras=tuple(sizes), camera_image_sizes_hw=sizes, arm_count=0)
    validate_environment(resolved, capabilities)
    episode._effective_capabilities = capabilities

    nav_opts = _navigation_options(resolved)

    if resolved.skills.enabled:
        bundle_root = Path(session.args._harness_bundle_path).resolve().parent
        catalog = SkillCatalog.from_frozen_bundle(
            bundle,
            bundle_root,
            env_capabilities=capabilities.capability_tags(),
            auto_filter=resolved.skills.auto_filter_by_capabilities,
        )
        episode._skill_catalog = catalog
        skill_router = None
        if resolved.skills.event_routing:
            skill_router = SkillRouter(available_skills=catalog.names, rules=NAVIGATION_SKILL_RULES)
            episode._skill_router = skill_router
        skill_tools = SkillTools(
            episode,
            writing=resolved.skills.writing,
            catalog=catalog,
            disclosure_mode=resolved.skills.disclosure_mode,
            overlay_dir=session.context.session_dir / "skill_overlay",
            enabled=True,
            skill_router=skill_router,
        )
        return (skill_tools, NavigationTools(episode, **nav_opts, skill_router=skill_router))

    return (NavigationTools(episode, **nav_opts),)


def create_session(context: Any) -> PreparedEpisodeSession:
    return PreparedEpisodeSession(context, configure_tools=_configure_tools)


__all__ = [
    "NavigationTools",
    "create_session",
    "tool_policies",
]
