"""Benchmark environment resolution and EpisodeRunSpec / CLI command assembly."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

from pi_rua.runtime.artifacts.atomic import write_text_atomic

from .io import resolve_interpreter_path


def expand_workspace_placeholders(value: str, *, workspace_root: Path | str) -> str:
    """Safely expand only ``{workspace_root}`` and ``${workspace_root}`` without calling ``str.format()``."""
    ws_str = str(Path(workspace_root).resolve())
    return str(value).replace("${workspace_root}", ws_str).replace("{workspace_root}", ws_str)


def resolve_backend_name(declared: str, model_cfg: Mapping[str, Any] | None) -> str:
    """Resolve agent backend name using Layer-0 public BackendPolicyResolver API."""
    from pi_rua.core.resolver import get_default_backend_policy_resolver

    return str(get_default_backend_policy_resolver().resolve_backend_name(declared, model_cfg))


def resolve_benchmark_env(
    root: Path,
    runtime_cfg: dict[str, Any],
    benchmark_cfg: dict[str, Any],
    *,
    offline: bool = False,
) -> dict[str, Any]:
    """Resolve ``benchmark.yaml`` ``env_ref`` via ``services/deployment`` while keeping explicit ``native_python`` intact."""
    resolved = dict(benchmark_cfg)
    env_ref = resolved.get("env_ref")
    if not env_ref:
        return resolved

    from pi_rua.envs.deployment.registry import resolve_env_spec
    from pi_rua.envs.deployment.runtime import read_runtime, runtime_root

    spec = resolve_env_spec(str(env_ref))
    if not resolved.get("integration"):
        resolved["integration"] = spec.integration
    if spec.runtime_profile is not None and resolved.get("runtime_profile") is None:
        resolved["runtime_profile"] = spec.runtime_profile

    # Explicit native_python in benchmark.yaml takes precedence for 100% backward compatibility.
    if resolved.get("native_python"):
        return resolved

    if resolved.get("backend") == "docker":
        resolved["native_python"] = "/opt/env/bin/python"
        if not resolved.get("docker_image") and spec.recipe.settings.get("docker_image"):
            resolved["docker_image"] = str(spec.recipe.settings["docker_image"])
        return resolved

    raw_cache = runtime_cfg.get("cache_dir") or ".runtime-cache/envs"
    cache_p = Path(str(raw_cache)).expanduser()
    cache_dir = (cache_p if cache_p.is_absolute() else root / cache_p).resolve()
    args = SimpleNamespace(cache_dir=cache_dir)
    try:
        rt = read_runtime(args, spec.recipe)
    except ValueError as exc:
        if offline:
            synth_py = str(runtime_root(args, spec.recipe) / "venv" / "bin" / "python")
            resolved["native_python"] = synth_py
            if (
                spec.integration == "robouse"
                and spec.runtime_profile not in (None, "mujoco", "libero")
                and not resolved.get("worker_python")
            ):
                resolved["worker_python"] = synth_py
            return resolved
        raise ValueError(
            f"Benchmark {resolved.get('name')!r} references env_ref={env_ref!r}, "
            f"which is not installed under {cache_dir}. Run './exp env install {env_ref}' first."
        ) from exc

    resolved["native_python"] = rt.python
    merged_env = {**rt.environment, **(resolved.get("native_env") or {})}
    if merged_env:
        resolved["native_env"] = merged_env
    if rt.data.get("worker_python") and not resolved.get("worker_python"):
        resolved["worker_python"] = rt.data["worker_python"]
    if rt.data.get("native_root") and not resolved.get("native_root"):
        resolved["native_root"] = rt.data["native_root"]
    return resolved


def _normalize_option_key(flag: str) -> str:
    """Normalize a CLI flag or option key (e.g. '--task-config') into a snake_case field name."""
    key = flag.lstrip("-").replace("-", "_").strip()
    if not key or not key.isidentifier():
        raise ValueError(f"Invalid integration option key derived from {flag!r}: {key!r}")
    return key


def _collect_integration_options(benchmark_cfg: dict[str, Any], unit: dict[str, Any]) -> dict[str, Any]:
    """Collect typed integration options from unit fields, unit_cli_args, and extra_cli_args."""
    options: dict[str, Any] = {}
    if unit.get("task_dir"):
        options["task_dir"] = str(unit["task_dir"])

    mapping = benchmark_cfg.get("unit_cli_args") or {}
    if not isinstance(mapping, dict):
        raise ValueError(f"benchmark.unit_cli_args must be a mapping, got {type(mapping).__name__}")
    for unit_field, cli_flag in mapping.items():
        val = unit.get(unit_field)
        if val is None:
            continue
        key = _normalize_option_key(str(cli_flag))
        options[key] = list(val) if isinstance(val, tuple) else val

    for extra_k, extra_v in (benchmark_cfg.get("extra_cli_args") or {}).items():
        if extra_v is not None:
            options[_normalize_option_key(str(extra_k))] = extra_v
    return options


def build_episode_spec(
    *,
    root: Path,
    runtime_cfg: dict[str, Any],
    benchmark_cfg: dict[str, Any],
    protocol_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    unit: dict[str, Any],
    gpu: int,
    port: int,
    output_runs_dir: Path,
    harness_bundle_path: Path,
    resolved_harness: Any | None = None,
):
    """Build a typed, secret-free EpisodeRunSpec without performing disk writes."""
    if protocol_cfg.get("schema_version") != 2:
        raise ValueError(
            f"schema_version: 2 protocol is required (got schema_version={protocol_cfg.get('schema_version')!r})"
        )
    from pi_rua.core.spec import EpisodeRunSpec, LocalDeploySpec, ModelEndpointSpec

    benchmark_cfg = resolve_benchmark_env(root, runtime_cfg, benchmark_cfg, offline=True)
    is_docker = benchmark_cfg.get("backend") == "docker"
    native_py = None if is_docker else str(resolve_interpreter_path(root, benchmark_cfg["native_python"]))
    cache_dir = str(resolve_interpreter_path(root, runtime_cfg["cache_dir"]))

    if resolved_harness is not None:
        agent_backend = resolved_harness.agent.backend
    else:
        raw_agent = protocol_cfg.get("agent")
        declared_backend = (
            str(raw_agent.get("backend") or "auto")
            if isinstance(raw_agent, dict)
            else str(raw_agent or "auto")
        )
        agent_backend = resolve_backend_name(declared_backend, model_cfg)

    runtime_env = {
        str(env_k): expand_workspace_placeholders(str(env_v), workspace_root=root)
        for env_k, env_v in (benchmark_cfg.get("native_env") or {}).items()
    }
    deploy = LocalDeploySpec(
        backend="docker" if is_docker else "local_venv",
        runtime_python=native_py,
        runtime_profile=str(benchmark_cfg["runtime_profile"]) if benchmark_cfg.get("runtime_profile") else None,
        docker_image=(
            str(benchmark_cfg["docker_image"])
            if is_docker and benchmark_cfg.get("docker_image")
            else None
        ),
        overlay_dir=(
            str(runtime_cfg["overlay_dir"])
            if is_docker and runtime_cfg.get("overlay_dir")
            else None
        ),
        worker_python=(
            str(resolve_interpreter_path(root, benchmark_cfg["worker_python"]))
            if benchmark_cfg.get("worker_python")
            else None
        ),
        native_root=(
            str(resolve_interpreter_path(root, benchmark_cfg["native_root"]))
            if benchmark_cfg.get("native_root")
            else None
        ),
        assets_dir=(
            str(resolve_interpreter_path(root, benchmark_cfg["assets_dir"]))
            if benchmark_cfg.get("assets_dir")
            else None
        ),
        cache_dir=cache_dir,
        env_gpu=int(gpu),
        env_port=int(port),
        runtime_env=MappingProxyType(runtime_env),
    )
    model = ModelEndpointSpec(
        model=str(model_cfg["model"]),
        provider_profile=str(model_cfg.get("provider_profile") or "passthrough.responses"),
        provider_url=str(model_cfg["provider_url"]) if model_cfg.get("provider_url") is not None else None,
        provider_timeout_s=model_cfg.get("provider_timeout_s"),
        provider_retries=model_cfg.get("provider_retries"),
        provider_retry_backoff_s=model_cfg.get("provider_retry_backoff_s"),
        reasoning_effort=model_cfg.get("reasoning_effort") if agent_backend in {"codex", "pi_agent"} else None,
        context_window=model_cfg.get("context_window"),
        auto_compact_token_limit=model_cfg.get("auto_compact_token_limit"),
    )
    return EpisodeRunSpec(
        harness_bundle_path=str(Path(harness_bundle_path).expanduser().resolve()),
        integration=str(benchmark_cfg["integration"]),
        task=str(unit["id"]),
        seed=int(unit.get("seed", 0)),
        output_dir=str(output_runs_dir),
        model=model,
        deploy=deploy,
        integration_options=MappingProxyType(_collect_integration_options(benchmark_cfg, unit)),
    )


def write_episode_spec(spec: Any, path: Path) -> Path:
    """Atomically write an EpisodeRunSpec JSON file and return its resolved path."""
    target = Path(path).expanduser().resolve()
    write_text_atomic(target, spec.model_dump_json(indent=2) + "\n", fsync=True)
    return target


def build_episode_command(
    *,
    root: Path,
    runtime_cfg: dict[str, Any],
    benchmark_cfg: dict[str, Any],
    protocol_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    unit: dict[str, Any],
    gpu: int,
    port: int,
    output_runs_dir: Path,
    harness_bundle_path: Path | None = None,
    spec_path: Path | None = None,
    verified_bundle: Any | None = None,
) -> list[str]:
    """Verify (or reuse cached) Harness v2 bundle, persist episode_spec.json, and return launch command."""
    if protocol_cfg.get("schema_version") != 2:
        raise ValueError(
            f"schema_version: 2 protocol is required (got schema_version={protocol_cfg.get('schema_version')!r})"
        )
    if harness_bundle_path is None:
        raise ValueError("schema_version: 2 protocol requires a frozen harness_bundle_path")
    if verified_bundle is not None:
        bundle = verified_bundle
    else:
        from ..harness import verify_experiment_harness

        bundle = verify_experiment_harness(harness_bundle_path)
    spec = build_episode_spec(
        root=root,
        runtime_cfg=runtime_cfg,
        benchmark_cfg=benchmark_cfg,
        protocol_cfg=protocol_cfg,
        model_cfg=model_cfg,
        unit=unit,
        gpu=gpu,
        port=port,
        output_runs_dir=output_runs_dir,
        harness_bundle_path=harness_bundle_path,
        resolved_harness=bundle.resolved,
    )
    target_spec = Path(spec_path) if spec_path is not None else (Path(output_runs_dir).parent / "episode_spec.json")
    written = write_episode_spec(spec, target_spec)
    planner_py = str(resolve_interpreter_path(root, runtime_cfg["planner_python"]))
    return [
        planner_py,
        "-m",
        "pi_rua.run",
        "--episode-spec",
        str(written),
    ]
