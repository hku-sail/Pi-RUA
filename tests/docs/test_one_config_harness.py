"""Exercise the tutorial composition in a temporary workspace without APIs or GPUs."""

import shutil
from pathlib import Path

import pytest
import yaml
from exp_runner.config import resolve_experiment
from exp_runner.harness import freeze_experiment_harness, preview_harness_plan, resolve_experiment_harness

from pi_rua.core.resolver import merge_harness_dicts
from pi_rua.embodied.guidance.catalog import SkillCatalog

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = REPO_ROOT / "docs/_examples"


@pytest.fixture
def tutorial_workspace(tmp_path):
    def copy_file(source, relative):
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)

    for relative in (
        "configs/benchmarks/libero_managed.yaml",
        "configs/protocols/direct_rgb_compact_v2.yaml",
        "context/prompts/domains/manipulation_common_core.md",
        "context/prompts/general/manipulation_v1.md",
    ):
        copy_file(REPO_ROOT / relative, relative)
    # Task definitions/assets are read-only; runtime and tutorial assets are isolated.
    (tmp_path / "configs/tasksets").symlink_to(REPO_ROOT / "configs/tasksets", target_is_directory=True)
    copy_file(REPO_ROOT / "configs/runtime.example.yaml", "configs/runtime.local.yaml")
    model = yaml.safe_load((REPO_ROOT / "configs/models/deepseek_official.yaml").read_text())
    model["env_file"] = None  # Never source a maintainer's credential shell file.
    (tmp_path / "configs/models").mkdir()
    (tmp_path / "configs/models/deepseek_official.yaml").write_text(yaml.safe_dump(model))
    copy_file(EXAMPLES / "configs/one_config_harness.yaml", "configs/experiments/libero/my_harness.yaml")
    copy_file(EXAMPLES / "context/prompts/task_evidence.md", "context/prompts/task_evidence.md")
    for name in ("rgb-grounding", "grasp-geometry"):
        shutil.copytree(REPO_ROOT / "context/skills" / name, tmp_path / "context/skills" / name)
    shutil.copytree(EXAMPLES / "context/skills/evidence-check", tmp_path / "context/skills/evidence-check")
    return tmp_path


def resolve_tutorial(workspace):
    experiment = resolve_experiment(workspace / "configs/experiments/libero/my_harness.yaml", offline=True, root=workspace)
    harness = resolve_experiment_harness(
        benchmark_cfg=experiment.benchmark,
        protocol_cfg=experiment.protocol,
        model_cfg=experiment.model,
        harness_overrides=experiment.harness_overrides,
    )
    return experiment, harness


def test_tutorial_plan_and_runtime_skill_selection(tutorial_workspace):
    workspace = tutorial_workspace
    experiment, harness = resolve_tutorial(workspace)
    assert experiment.total_jobs == experiment.concurrency == 1
    assert experiment.max_retries_per_job == 0
    plan = preview_harness_plan(harness, workspace_root=workspace)
    assert plan["backend"] == "codex"
    assert plan["sdk_tools_mode"] == "mcp_only"
    assert plan["prompts"]["frozen_core_file"] == "core:manipulation_common_core.md"
    assert plan["prompts"]["frozen_system_files"] == [
        "prompt:0:manipulation_v1.md", "prompt:1:task_evidence.md",
    ]
    assert plan["skills"]["selected_skills"] == ["rgb-grounding", "grasp-geometry", "evidence-check"]
    assert plan["skills"]["capability_filtering"] == "pending_runtime_probe"
    assert {"move", "locate", "crop_zoom"} <= set(plan["declared_mcp_tools"])
    assert harness.mcp_tools.move.max_steps_per_call == 16
    assert harness.execution.context_policy == "identity"
    assert harness.execution.max_turns == 30
    assert harness.execution.episode_timeout_s == 600
    assert harness.sensors.image_size == 320

    bundle, _ = freeze_experiment_harness(harness, workspace_root=workspace, run_dir=workspace / "run")
    assert bundle.harness_sha256 == plan["harness_sha256"]
    catalog = SkillCatalog.from_frozen_bundle(bundle, workspace / "run", env_capabilities=frozenset())
    assert "evidence-check" in catalog.names
    assert "rgb-grounding" in catalog.filtered_out
    calibrated = SkillCatalog.from_frozen_bundle(
        bundle, workspace / "run", env_capabilities=frozenset({"calibrated_pose"}),
    )
    assert "rgb-grounding" in calibrated.names


def test_tutorial_asset_edit_changes_new_hash_but_not_frozen_run(tutorial_workspace):
    workspace = tutorial_workspace
    _, harness = resolve_tutorial(workspace)
    original, _ = freeze_experiment_harness(harness, workspace_root=workspace, run_dir=workspace / "original")
    selected = next(asset for asset in original.assets.prompt_files if asset.logical_id.endswith("task_evidence.md"))
    frozen_path = workspace / "original" / selected.frozen_relpath
    frozen_content = frozen_path.read_text()
    source = workspace / "context/prompts/task_evidence.md"
    source.write_text(source.read_text() + "\nAsk for a second view when evidence is ambiguous.\n")
    assert preview_harness_plan(harness, workspace_root=workspace)["harness_sha256"] != original.harness_sha256
    assert frozen_path.read_text() == frozen_content


def test_tutorial_can_promote_overrides_to_protocol(tutorial_workspace):
    workspace = tutorial_workspace
    experiment, before = resolve_tutorial(workspace)
    promoted = merge_harness_dicts(experiment.protocol, experiment.harness_overrides)
    promoted["name"] = "my_evidence"
    (workspace / "configs/protocols/my_evidence.yaml").write_text(yaml.safe_dump(promoted))
    recipe_path = workspace / "configs/experiments/libero/my_harness.yaml"
    recipe = yaml.safe_load(recipe_path.read_text())
    recipe["protocol"] = "my_evidence"
    recipe["harness_overrides"] = {"execution": {"context_policy": "identity"}}
    recipe_path.write_text(yaml.safe_dump(recipe))
    _, after = resolve_tutorial(workspace)
    assert before.model_dump(exclude={"name"}) == after.model_dump(exclude={"name"})
