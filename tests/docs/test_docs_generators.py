"""Unit tests for SSOT documentation generators and MkDocs build hooks."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
GEN_REF_PATH = REPO_ROOT / "scripts" / "docs" / "gen_reference.py"
HOOKS_PATH = REPO_ROOT / "scripts" / "docs" / "hooks.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _fake_page(src_path: str, *, url: str, title: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        file=SimpleNamespace(src_path=src_path),
        url=url,
        title=title,
    )


def test_render_cli_exp_md() -> None:
    gen = _load_module("test_gen_reference_cli", GEN_REF_PATH)
    md = gen.render_cli_exp_md()

    assert md.strip()
    assert "`./exp` Unified CLI Reference" in md
    for expected in ("launch", "plan", "pool", "run-pool", "env", "rebuild", "traj", "viewer", "dashboard", "resume", "preflight"):
        assert expected in md, f"Expected {expected!r} in render_cli_exp_md() output"
    # Nested `env` subcommands must also be introspected
    for env_sub in ("./exp env list", "./exp env install", "./exp env doctor", "./exp env clean"):
        assert env_sub in md, f"Expected nested subcommand {env_sub!r}"
    # Public CLI reference must not expose excluded non-public export formats/flags
    assert "qwen3_sft" not in md
    assert "--max-seq-tokens" not in md


def test_render_traj_store_section_filters_non_public_export_options(monkeypatch) -> None:
    import argparse
    import types

    gen = _load_module("test_gen_reference_traj_filter", GEN_REF_PATH)

    def _fake_build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(prog="traj_store")
        sub = parser.add_subparsers(dest="command", required=True)
        p_exp = sub.add_parser("export", help="Export training dataset")
        p_exp.add_argument("store_roots", nargs="+")
        p_exp.add_argument("-o", "--output", required=True)
        p_exp.add_argument(
            "--format",
            choices=["openai_messages", "ms_swift", "atif_dir", "qwen3_sft"],
            default="openai_messages",
        )
        p_exp.add_argument("--only-success", action="store_true")
        p_exp.add_argument("--max-seq-tokens", type=int, default=None, help="for qwen3_sft")
        p_exp.add_argument("--reasoning-effort", choices=["xhigh", "medium", "low", "none"], default="medium")
        return parser

    fake_cli = types.ModuleType("traj_store.cli")
    fake_cli.build_parser = _fake_build_parser  # type: ignore[attr-defined]
    fake_pkg = types.ModuleType("traj_store")
    fake_pkg.cli = fake_cli  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "traj_store", fake_pkg)
    monkeypatch.setitem(sys.modules, "traj_store.cli", fake_cli)

    section = gen._render_traj_store_section()
    assert "`openai_messages`" in section
    assert "`ms_swift`" in section
    assert "`atif_dir`" in section
    assert "qwen3_sft" not in section
    assert "--max-seq-tokens" not in section
    assert "--reasoning-effort" not in section


def test_render_tools_md() -> None:
    gen = _load_module("test_gen_reference_tools", GEN_REF_PATH)
    md = gen.render_tools_md()

    assert md.strip()
    for tool_name in (
        "view_env_state",
        "capture_scene",
        "locate",
        "crop_zoom",
        "ground_target",
        "move",
        "grasp",
        "release",
        "hold",
        "read_skill",
        "write_skill",
        "observe",
        "step",
        "finish",
        "submit_subtask",
    ):
        assert f"`{tool_name}`" in md, f"Missing embodied tool {tool_name!r} in render_tools_md()"

    for policy_token in ("return_mode=background", "return_mode=immediate", "concurrency=exclusive", "mutates_world=true"):
        assert policy_token in md, f"Missing execution policy token {policy_token!r}"


def test_render_config_schema_md() -> None:
    gen = _load_module("test_gen_reference_schema", GEN_REF_PATH)
    md = gen.render_config_schema_md()

    assert md.strip()
    for expected in (
        "EpisodeRunSpec",
        "ModelEndpointSpec",
        "LocalDeploySpec",
        "HarnessSpec",
        "McpToolsPolicy",
        "LocateToolConfig",
        "MoveToolConfig",
        "SensorsPolicy",
        "ExecutionPolicy",
        "libero",
        "robotwin",
    ):
        assert expected in md, f"Missing schema/benchmark token {expected!r}"


def test_render_engine_and_sdk_md() -> None:
    gen = _load_module("test_gen_reference_sdk", GEN_REF_PATH)
    md = gen.render_engine_and_sdk_md()

    assert md.strip()
    for expected in (
        "--episode-spec",
        "--validate-config",
        "--print-config",
        "SessionConfig",
        "AgentConfig",
        "Session",
        "ToolClient",
        "ToolOutput",
        'docs/_examples/advanced/sdk_minimal.py',
        "::: pi_rua.interfaces.config.SessionConfig",
    ):
        assert expected in md, f"Missing SDK/engine token {expected!r}"


def test_render_benchmark_matrix_md() -> None:
    gen = _load_module("test_gen_reference_bench", GEN_REF_PATH)
    md = gen.render_benchmark_matrix_md()

    assert md.strip()
    for expected in ("libero", "libero_plus", "libero_pro", "robotwin", "robocasa", "calvin", "maniskill_gpu", "r2r_ce"):
        assert f"`{expected}`" in md, f"Missing benchmark {expected!r} in capability matrix"


def test_hooks_benchmark_expansion_and_link_rewriting() -> None:
    hooks = _load_module("test_docs_hooks_md", HOOKS_PATH)
    config = {
        "repo_url": "https://github.com/example/pi-rua",
        "site_url": "https://pi-rua.com/docs/",
    }
    hooks.on_pre_build(config)

    raw_md = (
        "# Benchmarks\n\n"
        "<!-- AUTO-GEN:BENCHMARK_MATRIX -->\n\n"
        "See [README](../../../README.md) and [pyproject](../../../pyproject.toml) "
        "and [broken](../../../does_not_exist_12345.txt) and [sibling](libero.md).\n\n"
        "```markdown\n"
        "<!-- AUTO-GEN:BENCHMARK_MATRIX -->\n"
        "[fenced](../../../pyproject.toml)\n"
        "```\n"
    )
    page = _fake_page("guides/benchmarks/index.md", url="guides/benchmarks/", title="Benchmarks")
    rendered = hooks.on_page_markdown(raw_md, page=page, config=config, files=[])

    # Marker expanded outside code fences
    assert "`libero`" in rendered
    assert "`robotwin`" in rendered
    # Marker untouched inside fenced code block
    assert "```markdown\n<!-- AUTO-GEN:BENCHMARK_MATRIX -->\n[fenced](../../../pyproject.toml)\n```" in rendered
    # Valid repo-relative links rewritten
    assert "[README](../../index.md)" in rendered
    assert "[pyproject](https://github.com/example/pi-rua/blob/main/pyproject.toml)" in rendered
    # Broken link & normal doc-to-doc link preserved untouched
    assert "[broken](../../../does_not_exist_12345.txt)" in rendered
    assert "[sibling](libero.md)" in rendered


def test_hooks_llms_txt_and_markdown_mirrors(tmp_path: Path) -> None:
    hooks = _load_module("test_docs_hooks_llms", HOOKS_PATH)
    site_dir = tmp_path / "site"
    config = {
        "site_name": "Pi-RUA",
        "site_description": "Unified evaluation platform for vision-language robot agents.",
        "site_url": "https://pi-rua.com/docs/",
        "site_dir": str(site_dir),
    }
    hooks.on_pre_build(config)

    sample_pages = [
        ("index.md", "", "Home", "# Pi-RUA\n\nPrimary landing page for `./exp`.\n"),
        (
            "getting-started/quickstart.md",
            "getting-started/quickstart/",
            "Quickstart",
            "# Quickstart\n\nRun your first evaluation in five minutes.\n",
        ),
        (
            "guides/experiments.md",
            "guides/experiments/",
            "Experiments",
            "# Experiments\n\nPlan and launch multi-GPU runs.\n",
        ),
        (
            "concepts/architecture.md",
            "concepts/architecture/",
            "Architecture",
            "# Architecture\n\nStrict five-layer unidirectional DAG.\n",
        ),
        (
            "reference/cli-exp.md",
            "reference/cli-exp/",
            "CLI Reference",
            "# `./exp` CLI\n\nAuto-generated CLI flags.\n",
        ),
        (
            "adr/0001-five-layer-unidirectional-dag.md",
            "adr/0001-five-layer-unidirectional-dag/",
            "ADR-0001",
            "# ADR-0001\n\nFive-layer architecture decision.\n",
        ),
        # Excluded internal & packaging pages must not leak into llms exports
        (
            "internal/secret-cluster.md",
            "internal/secret-cluster/",
            "Secret",
            "# Secret\n\nINTERNAL_DO_NOT_EXPORT\n",
        ),
        (
            "packaging/pypi.md",
            "packaging/pypi/",
            "PyPI",
            "# PyPI\n\nPACKAGING_DO_NOT_EXPORT\n",
        ),
    ]

    for src_path, url, title, md in sample_pages:
        hooks.on_page_markdown(md, page=_fake_page(src_path, url=url, title=title), config=config, files=[])

    hooks.on_post_build(config)

    llms_txt = site_dir / "llms.txt"
    llms_full = site_dir / "llms-full.txt"
    assert llms_txt.is_file()
    assert llms_full.is_file()

    llms_content = llms_txt.read_text(encoding="utf-8")
    full_content = llms_full.read_text(encoding="utf-8")

    for section in ("## Home", "## Getting Started", "## Guides", "## Concepts", "## Reference", "## ADRs"):
        assert section in llms_content

    assert "https://pi-rua.com/docs/index.md" in llms_content
    assert "https://pi-rua.com/docs/guides/experiments/index.md" in llms_content
    assert "https://pi-rua.com/docs/llms-full.txt" in llms_content

    assert "INTERNAL_DO_NOT_EXPORT" not in llms_content
    assert "INTERNAL_DO_NOT_EXPORT" not in full_content
    assert "PACKAGING_DO_NOT_EXPORT" not in llms_content
    assert "PACKAGING_DO_NOT_EXPORT" not in full_content

    # Per-page raw Markdown mirrors for "Copy as Markdown"
    assert (site_dir / "index.md").is_file()
    assert (site_dir / "guides" / "experiments" / "index.md").is_file()
    assert (site_dir / "reference" / "cli-exp" / "index.md").is_file()
    assert not (site_dir / "internal" / "secret-cluster" / "index.md").exists()
    assert not (site_dir / "packaging" / "pypi" / "index.md").exists()
    assert "Plan and launch multi-GPU runs." in (site_dir / "guides" / "experiments" / "index.md").read_text(
        encoding="utf-8"
    )
    assert "Plan and launch multi-GPU runs." in full_content
