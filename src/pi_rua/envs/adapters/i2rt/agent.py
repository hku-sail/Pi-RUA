"""Run RUA's Codex SDK/MCP perception loop on i2rt with login or a provider.

The model receives no motion or native tools. This entry point is for supported,
stationary arms using the explicitly selected disable-feedback capture mode.
"""

from __future__ import annotations

import argparse
import json
import os
import tomllib
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from pi_rua.core.constants import MCP_TOOL_PREFIX
from pi_rua.core.spec import EffectiveBackendPolicy
from pi_rua.envs.adapters.i2rt.perception_session import PerceptionEpisode, build_toolkit
from pi_rua.runtime.agents import create_agent
from pi_rua.runtime.artifacts.store import ArtifactStore
from pi_rua.runtime.context.prompt import Prompt
from pi_rua.runtime.events import EventBus
from pi_rua.runtime.events.subscribers import EventJsonlSubscriber
from pi_rua.runtime.execution import SerialToolExecutor

SYSTEM = """You are the RUA perception agent observing a real stationary robot workspace.
Only the registered perception MCP tools are allowed. No movement, gripper action,
shell, code execution, filesystem access, web, skills, or delegation is available.
Start with capture_scene and visually identify the requested object in its returned
images. Do not invent observations, pixels, dimensions, or coordinates. Images are
rectified {width}x{height} RGB: locate pixels are integer [row,col], crop boxes are [x0,y0,x1,y1].
Use crop_zoom with draw_grid=true to inspect small features; its grid labels refer
to ORIGINAL image coordinates. Cropping does not create new detail. Use coordinates
from those original images, never zoomed-image coordinates. Select the same physical
feature in different views. Specular highlights and object silhouette centers are
not guaranteed to be the same 3D point. Prefer a visible distinctive mark. If point
identity remains ambiguous, report it and finish inconclusive instead of guessing.
Use locate(epipolar) for guidance, then locate(triangulate) on independently observed
matching pixels. Never slide a pixel along an epipolar line solely to pass geometry.
Compare at least two camera pairs when possible. If valid=false, inspect the actual
images and the reason; do not treat the rejected estimate as a position.
For a valid triangulated point, call locate(project) into ALL THREE cameras, inspect
the overlays for semantic agreement, then finish with the triangulate and project
perception_record_id values and a precise description of what point was localized.
Finish localized only after that visual check; otherwise finish inconclusive.
Do not report a surface feature as the object's volume center or a grasp pose.
World XYZ units are meters, origin is the midpoint of the arm bases, not the tabletop.
Use the mounts_A_train deployment calibration status attached to the snapshots.
Check correspondence identity and small image features for this observation.
Captures are historical snapshots; do not mix snapshots.
Host receipt timing is bounded, but hardware exposure synchronization is unverified.
Keep this bounded: at most 3 captures and 60 total tool calls. Use finish when done.
"""


def validate_profile(config):
    profile = config.get("profile", {})
    if profile not in (
        dict(width=640, height=480, fps=30),
        dict(width=848, height=480, fps=30),
    ):
        raise ValueError("Supported perception profiles: 640x480@30 or 848x480@30")
    return profile


def load_provider_config(path):
    """Read non-secret model settings; credentials must already be in the environment."""
    import yaml

    settings = yaml.safe_load(Path(path).read_text())
    if settings.get("provider_profile") != "passthrough.responses":
        raise ValueError("This entry supports passthrough.responses provider configurations")
    key_name = settings["api_key_env"]
    key = os.environ.get(key_name)
    if not key:
        raise ValueError(f"Set {key_name} in the process environment before starting")
    url = os.environ.get(settings.get("provider_url_env", "")) or settings["provider_url"]
    from urllib.parse import urlsplit

    if urlsplit(url).scheme != "https" or not urlsplit(url).hostname or urlsplit(url).username:
        raise ValueError("Provider URL must be HTTPS without embedded credentials")
    # Persist only explicit non-secret settings, never the input mapping or key.
    public = dict(
        model=settings["model"],
        provider_url=url,
        provider_profile=settings["provider_profile"],
        api_key_env=key_name,
        reasoning_effort=settings.get("reasoning_effort", "high"),
        context_window=settings.get("context_window"),
    )
    # Runtime consumes transport fields; do not depend on the interfaces layer.
    transport = SimpleNamespace(
        base_url=url,
        api_key=key,
        adapter=settings["provider_profile"],
        request_timeout_s=float(settings.get("provider_timeout_s", 120)),
        max_retries=int(settings.get("provider_retries", 0)),
        retry_backoff_initial_s=2,
        parallel_tool_calls=False,
    )
    return public, transport


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--station-config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--instruction",
        default="识别桌面上的鸡蛋模型，自动选择各视角同一可见特征并定位。核对三路回投后报告结果与局限，不要驱动机械臂。",
    )
    p.add_argument("--model", help="Default: the model configured in the existing Codex login environment")
    p.add_argument("--model-config", type=Path, help="Provider YAML; source its env_file before launching")
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--max-turns", type=int, default=24)
    p.add_argument("--joint-mode", choices=["disable-feedback"], required=True)
    args = p.parse_args()
    config = json.loads(args.station_config.read_text())
    profile = validate_profile(config)
    if config.get("perception_candidate", {}).get("model") != "mounts_A_train":
        p.error("This session requires mounts_A_train")
    # Read ordinary configuration only. The SDK owns login/credential handling.
    codex_home = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))
    user_config = codex_home / "config.toml"
    settings = tomllib.loads(user_config.read_text()) if user_config.exists() else {}
    if not args.model_config and settings.get("mcp_servers"):
        p.error("Existing Codex config declares other MCP servers; use a dedicated perception login configuration")
    provider, transport = load_provider_config(args.model_config) if args.model_config else ({}, None)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    scratch = args.output / "scratch"
    scratch.mkdir()
    (args.output / "station-config.json").write_text(json.dumps(config, indent=2) + "\n")
    prompt = Prompt(system=SYSTEM.format(**profile), user=args.instruction)
    if provider:
        (args.output / "model-config.json").write_text(json.dumps(provider, indent=2) + "\n")
    (args.output / "prompt.json").write_text(json.dumps(asdict(prompt), indent=2, ensure_ascii=False) + "\n")
    store = ArtifactStore(args.output)

    def capture(index):
        from pi_rua.envs.adapters.i2rt.commission import acquire

        dest = args.output / "captures" / f"capture-{index:03d}"
        acquire(
            config, args.station_config.resolve().parent, dest, seconds=3, read_joints=True, joint_mode=args.joint_mode
        )
        return dest

    episode = PerceptionEpisode(args.output, store, capture, image_size=(profile["height"], profile["width"]))
    toolkit = build_toolkit(episode)
    (args.output / "tools.json").write_text(json.dumps(toolkit.get_tool_schemas(), indent=2) + "\n")
    bus = EventBus()
    subscriber = EventJsonlSubscriber(args.output, artifacts=store)
    bus.subscribe(subscriber)
    toolkit.set_event_bus(bus)
    executor = SerialToolExecutor(toolkit)
    executor.bind_event_bus(bus)
    policy = EffectiveBackendPolicy(backend="codex", sdk_tools_mode="mcp_only")
    model = args.model or provider.get("model") or settings.get("model")
    agent = create_agent(
        "codex",
        model=model,
        timeout_s=args.timeout,
        reasoning_effort=provider.get("reasoning_effort", "high"),
        api_key=transport.api_key if transport else None,
        context_window=provider.get("context_window"),
        cwd=str(scratch),
        isolated=False,
        isolate_context=True,
        shell_tools=False,
        web_search="disabled",
        base_prompt="robot",
        backend_policy=policy,
        mcp_timeout_s=90,
    )
    result, error, cleanup_errors = None, None, []
    print(
        json.dumps(
            dict(output=str(args.output), model=model, tools=sorted(toolkit.get_tool_names()), motion_enabled=False)
        ),
        flush=True,
    )
    try:
        from pi_rua.runtime.runner import _run_agent

        result = _run_agent(
            agent,
            model_config=transport,
            context_config={"context_policy": "identity"},
            artifacts=store,
            backend_policy=policy,
            allowed_mcp_tool_names=frozenset(MCP_TOOL_PREFIX + n for n in toolkit.get_tool_names()),
            prompt=prompt,
            task=args.instruction,
            toolkit=toolkit,
            executor=executor,
            max_turns=args.max_turns,
            event_bus=bus,
            session_dir=args.output,
        )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        for close in (agent.close, executor.close, episode.close, subscriber.close, store.close):
            try:
                close()
            except Exception as exc:
                cleanup_errors.append(f"{type(exc).__name__}: {exc}")
    report = dict(
        mode="i2rt_model_perception_only",
        model=model,
        agent_backend="codex",
        authentication="provider_environment_key" if transport else "existing_Codex_login_via_SDK",
        provider=provider,
        profile=profile,
        motion_enabled=False,
        accuracy_validated=episode.calibration_validated,
        tools=sorted(toolkit.get_tool_names()),
        capture_count=len(episode.scenes),
        tool_calls=episode.calls,
        capture_attempts=episode.capture_attempts,
        agent_result=asdict(result) if result else None,
        error=error,
        cleanup_errors=cleanup_errors,
        localization=episode.submission,
        perception_completed=bool(
            episode.submission
            and episode.submission["status"] == "localized"
            and not error
            and not cleanup_errors
            and result
            and not result.error
        ),
    )
    (args.output / "perception-result.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    raise SystemExit(0 if report["perception_completed"] else 1)


if __name__ == "__main__":
    main()
