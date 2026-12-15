"""Compose Direct gripper tools with independent scene and skill providers."""
from __future__ import annotations

import argparse
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pi_rua.embodied.episode import EpisodeTools
from pi_rua.embodied.guidance.skills import SkillTools
from pi_rua.embodied.manipulation.provider import GripperTools
from pi_rua.embodied.perception.grounding_subloop import GroundingRuntimeConfig
from pi_rua.embodied.perception.methods import resolve_enabled_locate_methods
from pi_rua.embodied.perception.provider import SceneTools
from pi_rua.embodied.perception.snapshots import manifest_camera_size_hw
from pi_rua.envs.adapters.base import IntegrationOptions, IntegrationSpec
from pi_rua.envs.adapters.prepared_episode import PreparedEpisodeSession

_GRIPPER_PROVIDER_CLASSES = (SkillTools, SceneTools, GripperTools, EpisodeTools)
NAMES = tuple(
    desc.tool_name
    for cls in _GRIPPER_PROVIDER_CLASSES
    for desc in cls.declared_tool_descriptors()
    if desc.tool_name != "write_skill" and desc.tool_name != "submit_subtask"
)


class GripperOptions(IntegrationOptions):
    run_id: str | None = None
    task: str | None = None
    task_dir: Path | None = None
    layout: Path | None = None
    layout_sha256: str | None = None
    crop_zoom: bool = False


def tool_policies():
    return {
        desc.tool_name: desc.policy
        for cls in _GRIPPER_PROVIDER_CLASSES
        for desc in cls.declared_tool_descriptors()
    }


def add_gripper_cli_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("Gripper episode")
    group.add_argument("--run-id", help="Optional expected episode identity")
    group.add_argument("--task", help="Optional expected native task identity")


def validate_gripper_cli(args: Any) -> None:
    if not args.no_sam3 and not args.sam3_url:
        raise ValueError("Set --sam3-url or explicitly use --no-sam3")
    if args.sam3_url:
        address = urlsplit(args.sam3_url)
        if address.scheme not in {"http", "https"} or not address.hostname or address.query or address.fragment:
            raise ValueError("Perception endpoint must be an absolute HTTP(S) base URL")


def _probe_environment_capabilities(runtime, *, has_sam3: bool, resolved: Any = None):
    """Extract actual runtime sensor/hardware/tool capabilities from the started environment."""
    from pi_rua.core.spec import EffectiveCapabilities

    env_desc = runtime.description.environment
    cameras = tuple(cam.name for cam in env_desc.cameras)
    depth_cameras = tuple(cam.name for cam in env_desc.cameras if cam.has_depth)
    calibrated_cameras = tuple(cam.name for cam in env_desc.cameras if cam.has_calibration)

    # Internal snapshot manifests store camera sizes in explicit [height, width] order.
    sizes_hw: dict[str, tuple[int, int]] = {}
    latest = getattr(runtime, "latest_snapshot", None)
    if isinstance(latest, dict):
        for cam_name, cam_data in (latest.get("cameras") or {}).items():
            if isinstance(cam_data, dict) and cam_data.get("image_size") is not None:
                sizes_hw[str(cam_name)] = manifest_camera_size_hw(cam_data)

    meta = env_desc.metadata or {}
    has_extrinsics = bool(meta.get("camera_extrinsics_enabled", bool(calibrated_cameras)))
    has_intrinsics = bool(meta.get("camera_intrinsics_enabled", has_extrinsics))
    has_metric_opening = bool(meta.get("gripper_opening_models"))

    backend_policy = getattr(resolved, "backend_policy", None) if resolved is not None else None
    has_file_tools = bool(
        backend_policy is not None
        and getattr(backend_policy, "can_read_files", False)
        and getattr(backend_policy, "can_execute_shell", False)
    )

    locate_methods: tuple[str, ...] = ()
    mcp_tools = getattr(resolved, "mcp_tools", None) if resolved is not None else None
    if mcp_tools is not None:
        locate_cfg = mcp_tools.config_for("locate")
        locate_enabled = (
            locate_cfg
            if isinstance(locate_cfg, bool)
            else bool(getattr(locate_cfg, "enabled", False))
        )
        if locate_enabled:
            raw_methods = (
                None if isinstance(locate_cfg, bool) else getattr(locate_cfg, "methods", None)
            )
            allowed_locate_methods = (
                tuple(str(m) for m in raw_methods)
                if isinstance(raw_methods, (list, tuple))
                else None
            )
            locate_methods = tuple(
                resolve_enabled_locate_methods(
                    segmentation_enabled=bool(has_sam3),
                    depth_cameras=depth_cameras,
                    calibrated_cameras=calibrated_cameras,
                    scene_geometry=bool(meta.get("scene_geometry", False)),
                    allowed_locate_methods=allowed_locate_methods,
                )
            )

    return EffectiveCapabilities(
        cameras=cameras,
        camera_image_sizes_hw=sizes_hw,
        depth_cameras=depth_cameras,
        calibrated_cameras=calibrated_cameras,
        arm_count=len(env_desc.arms),
        has_depth=bool(depth_cameras),
        has_calibration=has_extrinsics,
        has_intrinsics=has_intrinsics,
        has_extrinsics=has_extrinsics,
        has_sam3=bool(has_sam3),
        has_metric_opening=has_metric_opening,
        has_file_tools=has_file_tools,
        locate_methods=locate_methods,
    )


def _build_grounding_runtime(session: Any, resolved: Any) -> GroundingRuntimeConfig:
    from pi_rua.runtime.provider.registry import validate_provider_profile
    from pi_rua.runtime.provider.subloop_client import create_runtime_subloop_client

    args = session.args
    adapter_profile = getattr(args, "provider_profile", None) or "passthrough.responses"
    validate_provider_profile(adapter_profile, client_protocol="responses")
    raw_backoff = getattr(args, "provider_retry_backoff_s", None)
    raw_retries = getattr(args, "provider_retries", None)
    default_api_key = getattr(args, "_api_key", None)
    default_max_retries = 2 if raw_retries is None else int(raw_retries)
    default_retry_backoff_initial_s = 2.0 if raw_backoff is None else float(raw_backoff)
    subloop_clients: dict[tuple[Any, ...], Any] = {}
    subloop_lock = threading.Lock()

    def _subloop_client_factory(
        *,
        provider: str,
        model: str,
        base_url: str | None,
        api_key_env: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 300.0,
        reasoning_effort: str | None = None,
        image_format: str | None = None,
        max_retries: int | None = None,
        retry_backoff_initial_s: float | None = None,
        tracer: Any = None,
    ) -> Any:
        cache_key = (provider, model, base_url, timeout_s, reasoning_effort)
        with subloop_lock:
            cached = subloop_clients.get(cache_key)
            if cached is not None:
                return cached
            created = create_runtime_subloop_client(
                provider=provider,
                model=model,
                base_url=base_url,
                api_key_env=api_key_env,
                api_key=default_api_key if api_key is None else api_key,
                timeout_s=timeout_s,
                reasoning_effort=reasoning_effort,
                image_format=resolved.agent.image_format if image_format is None else image_format,
                max_retries=default_max_retries if max_retries is None else max_retries,
                retry_backoff_initial_s=(
                    default_retry_backoff_initial_s
                    if retry_backoff_initial_s is None
                    else retry_backoff_initial_s
                ),
                tracer=session.context.tracer if tracer is None else tracer,
            )
            session.own(created)
            subloop_clients[cache_key] = created
            return created

    return GroundingRuntimeConfig(
        model=getattr(args, "model", None),
        base_url=getattr(args, "provider_url", None),
        api_key=default_api_key,
        adapter_profile=adapter_profile,
        reasoning_effort=getattr(args, "reasoning_effort", None),
        image_format=resolved.agent.image_format,
        request_timeout_s=float(getattr(args, "provider_timeout_s", None) or 300.0),
        max_retries=default_max_retries,
        retry_backoff_initial_s=default_retry_backoff_initial_s,
        session_dir=session.context.session_dir,
        tracer=session.context.tracer,
        client_factory=_subloop_client_factory,
    )


def configure_tools(session):
    runtime = session.episode
    perception = None
    if session.args.sam3_url:
        from pi_rua.envs.services.perception.client import PerceptionClient
        perception = session.own(PerceptionClient(session.args.sam3_url, tracer=session.context.tracer))

    bundle = getattr(session.args, "_verified_harness_bundle", None)
    if bundle is None:
        raise ValueError(
            "configure_tools requires a verified FrozenHarnessBundle (_verified_harness_bundle); "
            "legacy v1 execution has been removed"
        )
    from pi_rua.core.resolver import validate_environment
    from pi_rua.embodied.guidance.catalog import SkillCatalog

    resolved = bundle.resolved
    bundle_root = Path(session.args._harness_bundle_path).resolve().parent
    actual_caps = _probe_environment_capabilities(
        runtime,
        has_sam3=perception is not None,
        resolved=resolved,
    )
    validate_environment(resolved, actual_caps)
    runtime._effective_capabilities = actual_caps

    catalog = None
    if resolved.skills.enabled:
        catalog = SkillCatalog.from_frozen_bundle(
            bundle,
            bundle_root,
            env_capabilities=actual_caps.capability_tags(),
            auto_filter=resolved.skills.auto_filter_by_capabilities,
        )
        runtime._skill_catalog = catalog

    skill_router = None
    if resolved.skills.enabled and resolved.skills.event_routing and catalog is not None:
        from pi_rua.embodied.guidance.skill_router import SkillRouter

        skill_router = SkillRouter(available_skills=catalog.names)
        runtime._skill_router = skill_router

    skill_tools = SkillTools(
        runtime,
        writing=resolved.skills.writing,
        catalog=catalog,
        disclosure_mode=resolved.skills.disclosure_mode,
        overlay_dir=session.context.session_dir / "skill_overlay",
        enabled=resolved.skills.enabled,
        skill_router=skill_router,
    )
    grounding_runtime = (
        _build_grounding_runtime(session, resolved)
        if resolved.mcp_tools.is_enabled("ground_target")
        else None
    )

    working_state = None
    if resolved.execution.working_state:
        from pi_rua.embodied.manipulation.working_state import WorkingStateLedger

        working_state = WorkingStateLedger()
        runtime._working_state = working_state

    scene_tools = SceneTools(
        runtime,
        perception=perception,
        mcp_tools=resolved.mcp_tools,
        grounding_runtime=grounding_runtime,
        raw_outputs=True,
        working_state=working_state,
    )
    gripper_tools = GripperTools(
        runtime,
        mcp_tools=resolved.mcp_tools,
        raw_outputs=True,
        skill_router=skill_router,
        working_state=working_state,
    )
    episode_tools = EpisodeTools(
        runtime,
        guardrails=resolved.guardrails,
        raw_outputs=True,
        working_state=working_state,
    )
    return (skill_tools, scene_tools, gripper_tools, episode_tools)


def create_session(context, *, requirements_loader=None):
    return PreparedEpisodeSession(
        context,
        configure_tools=configure_tools,
        requirements_loader=requirements_loader,
    )


def build_gripper_spec(
    *,
    name,
    create_session,
    add_cli_args=add_gripper_cli_args,
    validate_cli=validate_gripper_cli,
    config_model=GripperOptions,
):
    return IntegrationSpec(
        name=name,
        create_session=create_session,
        add_cli_args=add_cli_args,
        eval_tool_names=NAMES,
        tool_policies=tool_policies(),
        validate_cli=validate_cli,
        config_model=config_model,
    )
