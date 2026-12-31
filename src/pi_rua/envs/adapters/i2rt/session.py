"""Prepared i2rt modes with explicit manipulation and frozen skills."""

from pathlib import Path

from pi_rua.core.integration_contracts import EpisodeOutcome
from pi_rua.core.tool_contracts import TOOL_TAG_COMPLETION, TOOL_TAG_MAIN_AGENT_ONLY, ToolOutput, ToolProvider, tool
from pi_rua.embodied.guidance.catalog import SkillCatalog
from pi_rua.embodied.guidance.skills import SkillTools
from pi_rua.embodied.perception.provider import SceneTools
from pi_rua.envs.adapters.i2rt.manipulation import I2rtGripperTools as GripperTools
from pi_rua.envs.adapters.i2rt.planning import PlanningTools
from pi_rua.envs.adapters.prepared_episode import PreparedEpisodeSession


class PreviewCompletion(ToolProvider):
    provider_id = "i2rt_preview_completion"

    def __init__(self, episode):
        self.episode = episode

    def _invoke_tool(self, handler, *args, **kwargs):
        return self.episode.invoke(handler, *args, **kwargs)

    @tool(readonly=True, tags=frozenset({TOOL_TAG_COMPLETION, TOOL_TAG_MAIN_AGENT_ONLY}))
    def finish(self, summary: str):
        """End the i2rt session; physical task success requires separate observed evidence."""
        live = self.episode.description.metadata.get("mode") in ("live_commissioning", "live_manipulation")
        outcome = self.episode.finalize(reason="execution_complete" if live else "preview_complete", summary=summary)
        return ToolOutput(extra=dict(outcome=outcome, motion_enabled=live, physical_task_evaluated=False))


def configure(session):
    episode = session.episode
    info = episode.description
    live = info.metadata.get("mode") in ("live_commissioning", "live_manipulation")
    if (
        info.integration != "i2rt"
        or info.metadata.get("mode") not in ("preview_only", "live_commissioning", "live_manipulation")
        or info.environment.metadata.get("motion_enabled") is not live
        or ("motion" in info.capabilities) != live
    ):
        raise ValueError("Expected a consistent i2rt prepared service")
    from pi_rua.core.resolver import validate_environment
    from pi_rua.envs.adapters.gripper import _probe_environment_capabilities

    bundle = getattr(session.args, "_verified_harness_bundle", None)
    if bundle is None:
        raise ValueError("i2rt requires a verified harness bundle")
    resolved = bundle.resolved
    for name in ("move", "grasp", "release", "hold"):
        if not live and resolved.mcp_tools.is_enabled(name):
            raise ValueError("i2rt preview harness must disable all manipulation tools")
    caps = _probe_environment_capabilities(episode, has_sam3=False)
    validate_environment(resolved, caps)
    episode._effective_capabilities = caps
    catalog = None
    if resolved.skills.enabled:
        catalog = SkillCatalog.from_frozen_bundle(
            bundle,
            Path(session.args._harness_bundle_path).resolve().parent,
            env_capabilities=caps.capability_tags(),
            auto_filter=resolved.skills.auto_filter_by_capabilities,
        )
        episode._skill_catalog = catalog
    providers = (
        SceneTools(episode, mcp_tools=resolved.mcp_tools, raw_outputs=True),
        PlanningTools(episode),
        PreviewCompletion(episode),
    )
    if catalog is not None:
        providers += (
            SkillTools(
                episode, catalog=catalog, writing=False, disclosure_mode=resolved.skills.disclosure_mode, enabled=True
            ),
        )
    if live:
        providers += (GripperTools(episode, mcp_tools=resolved.mcp_tools, raw_outputs=True),)
    return providers


class I2rtSession(PreparedEpisodeSession):
    def finalize(self, *, agent_result, error):
        if self.result is None:
            if self.episode is None:
                raise RuntimeError("Cannot finalize before an episode is prepared")
            err = error or getattr(agent_result, "error", None)
            live = self.episode.description.metadata.get("mode") in ("live_commissioning", "live_manipulation")
            already_finished = bool(getattr(self.episode, "finished", False))
            if already_finished and isinstance(getattr(self.episode, "outcome", None), dict):
                # A finish receipt is authoritative even when the agent reports a late error.
                outcome = dict(self.episode.outcome)
                task_success = outcome.get("task_success")
                if task_success is not None and type(task_success) is not bool:
                    task_success = None
                failure_category = outcome.get("failure_category") or ("physical_unscored" if live else "preview_only")
            else:
                outcome = self.episode.finalize(
                    reason="agent_error" if err else "execution_complete" if live else "preview_complete"
                )
                task_success = None
                failure_category = "agent_error" if err else "physical_unscored" if live else "preview_only"
            self.result = EpisodeOutcome(
                success=task_success,
                accepted=False,
                retryable=False,
                failure_category=failure_category,
                metadata={**outcome, "physical_task_evaluated": False, "execution_uncertain": False},
            )
        return self.result


def create_session(context):
    return I2rtSession(context, configure_tools=configure)
