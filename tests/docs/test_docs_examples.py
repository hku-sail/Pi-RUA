"""Pure-CPU verification tests for all runnable documentation snippets in docs/_examples/."""

from __future__ import annotations

import ast
import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_SRC = REPO_ROOT / "docs" / "_examples"

_FORBIDDEN_PUBLIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "internal domain",
        re.compile(r"bytedance\.net|byted\.org|sys-proxy-rd-relay|seed-code-router|ark-cn-beijing", re.IGNORECASE),
    ),
    (
        "internal model ID",
        re.compile(r"\b(?:cr|ark|modelhub)_[A-Za-z0-9_]+\b"),
    ),
    (
        "local machine path",
        re.compile(r"/opt/tiger|/home/tiger|~/.config/"),
    ),
)


def _load_module_from_path(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, f"Failed to load spec for {path}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


def test_quickstart_recipe_resolves_with_portable_runtime(monkeypatch) -> None:
    from exp_runner.config import resolve_experiment
    from exp_runner.harness import resolve_experiment_harness

    # Exercise the recipe users actually launch, without relying on this host's config.
    from exp_runner import config

    original_read_yaml = config.read_yaml
    portable_runtime = original_read_yaml(REPO_ROOT / "configs" / "runtime.example.yaml")

    def read_portable_yaml(path):
        if Path(path) == REPO_ROOT / "configs" / "runtime.local.yaml":
            return dict(portable_runtime)
        return original_read_yaml(path)

    monkeypatch.setattr(config, "read_yaml", read_portable_yaml)
    # Credential files are optional shell scripts: never source a maintainer's file in CI.
    monkeypatch.setattr(config, "resolve_model_credentials", lambda model, **kwargs: (model["provider_url"], ""))
    exp_path = REPO_ROOT / "configs/experiments/libero/deepseek_libero_managed_demo.yaml"
    assert exp_path.is_file()

    raw = yaml.safe_load(exp_path.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    assert raw["benchmark"] == "libero_managed"
    assert raw["taskset"] == "libero/demo_goal7"
    assert raw["protocol"] == "direct_rgb_compact_v2"
    assert raw["model"] == "deepseek_official"
    assert raw["harness_overrides"]["execution"]["context_policy"] == "identity"

    resolved = resolve_experiment(exp_path, offline=True, root=REPO_ROOT)
    assert resolved.benchmark["name"] == "libero"
    assert len(resolved.units) == 1
    assert resolved.repeats == resolved.concurrency == resolved.total_jobs == 1
    assert resolved.gpus == [0]
    assert resolved.benchmark["env_ref"] == "libero"
    assert resolved.benchmark["backend"] == "local_venv"

    harness = resolve_experiment_harness(
        benchmark_cfg=resolved.benchmark,
        protocol_cfg=resolved.protocol,
        model_cfg=resolved.model,
        harness_overrides=resolved.harness_overrides,
    )
    assert harness.execution.context_policy == "identity"
    assert harness.agent.backend == "codex"
    assert "move" in harness.mcp_tools.enabled_tool_names()


def test_custom_model_provider_yaml_is_valid_and_secret_free() -> None:
    from exp_runner.config import resolve_model_credentials, sanitize_model_config

    model_path = DOCS_SRC / "configs" / "custom_model_provider.yaml"
    assert model_path.is_file()

    cfg = yaml.safe_load(model_path.read_text(encoding="utf-8"))
    assert isinstance(cfg, dict)

    required_keys = {
        "name",
        "model",
        "provider_profile",
        "provider_url",
        "provider_url_env",
        "api_key_env",
        "env_file",
        "context_window",
    }
    assert required_keys.issubset(cfg.keys())
    assert cfg["env_file"] is None
    assert cfg["api_key_env"] == "MY_VLM_API_KEY"
    assert cfg["provider_url_env"] == "MY_VLM_BASE_URL"
    assert "api_key" not in cfg

    sanitized = sanitize_model_config(cfg)
    assert sanitized == cfg

    url, key = resolve_model_credentials(cfg, offline=True)
    assert url.startswith("https://")
    assert isinstance(key, str)


def test_episode_spec_minimal_json_validates() -> None:
    from pi_rua.core.spec import EpisodeRunSpec

    spec_path = DOCS_SRC / "advanced" / "episode_spec_minimal.json"
    assert spec_path.is_file()

    spec = EpisodeRunSpec.model_validate_json(spec_path.read_text(encoding="utf-8"))
    assert spec.integration == "robouse"
    assert spec.task == "libero-goal-7"
    assert spec.model.model == "deepseek-flash"
    assert spec.env_url is not None and spec.deploy is None

    round_tripped = EpisodeRunSpec.model_validate_json(spec.model_dump_json())
    assert round_tripped == spec


def test_custom_tool_minimal_py_builds_valid_tool_spec() -> None:
    from pi_rua.core.tool_contracts import ToolOutput, ToolSpec, validate_tool_arguments

    tool_path = DOCS_SRC / "advanced" / "custom_tool_minimal.py"
    assert tool_path.is_file()

    source = tool_path.read_text(encoding="utf-8")
    ast.parse(source, filename=str(tool_path))

    module = _load_module_from_path("docs_src_custom_tool_minimal", tool_path)
    provider_cls = module.SurfaceInspectionTools

    specs = provider_cls.declared_tool_specs_static()
    assert len(specs) == 1
    spec = specs[0]
    assert isinstance(spec, ToolSpec)
    assert spec.name == "inspect_surface"
    assert spec.readonly is True
    assert spec.input_schema["type"] == "object"
    assert spec.input_schema["additionalProperties"] is False
    assert set(spec.input_schema["properties"]) == {"camera", "region", "zoom_factor"}
    assert "region" in spec.input_schema["required"]
    assert spec.input_schema["properties"]["zoom_factor"]["minimum"] == 1.0
    assert spec.input_schema["properties"]["zoom_factor"]["maximum"] == 4.0

    provider = provider_cls()
    tool_defs = provider.get_tools()
    assert len(tool_defs) == 1
    tool_def = tool_defs[0]

    validated, err = validate_tool_arguments(
        tool_def,
        {"camera": "agentview", "region": [0.1, 0.2, 0.6, 0.7], "zoom_factor": 2.5},
    )
    assert err is None
    result = tool_def.handler(validated)
    assert isinstance(result, ToolOutput)
    assert result.success is True
    assert result.extra["zoom_factor"] == 2.5

    _, invalid_err = validate_tool_arguments(
        tool_def,
        {"region": [0.1, 0.2, 0.6, 0.7], "unexpected_key": True},
    )
    assert invalid_err is not None
    assert invalid_err.success is False


def test_sdk_minimal_py_builds_valid_session_config() -> None:
    from pi_rua import AgentConfig, RunResult, SessionConfig

    sdk_path = DOCS_SRC / "advanced" / "sdk_minimal.py"
    assert sdk_path.is_file()

    source = sdk_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(sdk_path))

    # Verify every `result.<attr>` referenced in the example exists on RunResult.
    referenced_result_attrs = {
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "result"
    }
    assert referenced_result_attrs, "Expected sdk_minimal.py to inspect RunResult attributes"
    for attr in referenced_result_attrs:
        assert hasattr(RunResult, attr) or attr in getattr(RunResult, "__dataclass_fields__", {}), (
            f"sdk_minimal.py references unknown RunResult attribute: {attr!r}"
        )

    module = _load_module_from_path("docs_src_sdk_minimal", sdk_path)
    config = module.build_session_config()

    assert isinstance(config, SessionConfig)
    assert isinstance(config.agent, AgentConfig)
    assert config.integration == "robouse"
    assert config.env_url == "http://127.0.0.1:19690"
    assert config.agent.model == "deepseek-flash"
    assert config.agent.context_policy == "identity"


def test_docs_src_files_are_public_safe() -> None:
    files = sorted(
        p
        for p in DOCS_SRC.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix not in {".pyc", ".pyo"}
    )
    expected = {
        "advanced/custom_tool_minimal.py",
        "advanced/episode_spec_minimal.json",
        "advanced/sdk_minimal.py",
        "configs/custom_model_provider.yaml",
    }
    assert expected.issubset({p.relative_to(DOCS_SRC).as_posix() for p in files})
    files.extend([
        REPO_ROOT / "configs/runtime.example.yaml",
        REPO_ROOT / "configs/experiments/libero/deepseek_libero_managed_demo.yaml",
    ])

    violations: list[str] = []
    for path in files:
        rel = path.relative_to(REPO_ROOT)
        text = path.read_text(encoding="utf-8")
        for label, pattern in _FORBIDDEN_PUBLIC_PATTERNS:
            match = pattern.search(text)
            if match:
                violations.append(f"{rel}: {label} ({match.group(0)!r})")
    assert violations == [], "Public-safety violations in docs/_examples/:\n" + "\n".join(violations)


def test_getting_started_launches_only_the_tested_recipe() -> None:
    expected = "configs/experiments/libero/deepseek_libero_managed_demo.yaml"
    for rel in ("README.md", "docs/index.md", "docs/getting-started/quickstart.md"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        recipes = re.findall(r"\./exp (?:plan|launch) (configs/experiments/[^\s`]+\.yaml)", text)
        assert recipes, f"No concrete recipe in {rel}"
        assert set(recipes) == {expected}, f"Untested onboarding recipe in {rel}: {recipes}"
    quickstart = (REPO_ROOT / "docs/getting-started/quickstart.md").read_text(encoding="utf-8")
    assert f"<!-- example-source: {expected} -->" in quickstart


def test_inline_documentation_examples_match_source_files() -> None:
    # Readers of raw Markdown must see the same content that our runnable examples use.
    pattern = re.compile(
        r"<!-- example-source: ([^\n]+) -->\n```[^\n]*\n(.*?)\n```",
        re.DOTALL,
    )
    checked = set()
    for doc in (REPO_ROOT / "docs").rglob("*.md"):
        content = doc.read_text(encoding="utf-8")
        examples = list(pattern.finditer(content))
        assert content.count("<!-- example-source:") == len(examples), f"Malformed example marker: {doc}"
        for example in examples:
            source = REPO_ROOT / example[1]
            assert example[2] == source.read_text(encoding="utf-8").rstrip(), (
                f"Inline example in {doc.relative_to(REPO_ROOT)} differs from {example[1]}"
            )
            checked.add(example[1])
    assert {
        "configs/experiments/libero/deepseek_libero_managed_demo.yaml",
        "docs/_examples/configs/one_config_harness.yaml",
        "docs/_examples/configs/custom_model_provider.yaml",
    } <= checked
