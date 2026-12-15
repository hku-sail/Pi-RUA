"""Contract and end-to-end tests for Architecture v2.2 T1 Tool Extensibility."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from pi_rua.core.constants import MCP_TOOL_PREFIX
from pi_rua.core.resolver import resolve_harness, validate_environment
from pi_rua.core.spec import (
    EffectiveCapabilities,
    GuardrailsPolicy,
    PresentationPolicy,
)
from pi_rua.core.tool_contracts import (
    CompactContext,
    ToolConfigSpec,
    ToolExecutionPolicy,
    ToolOutput,
    ToolProvider,
    ToolSpec,
    tool,
)
from pi_rua.embodied.episode import EpisodeTools
from pi_rua.embodied.navigation import NavigationTools
from pi_rua.embodied.registry import default_tool_config_registry
from pi_rua.envs.observation.tools import ObservationTools
from pi_rua.runtime.agents.claude_code.tools import ClaudeTools
from pi_rua.runtime.artifacts.assets import freeze_assets, load_and_verify_bundle
from pi_rua.runtime.audit import _write_effective_audit_artifacts
from pi_rua.runtime.context.projection import SCRATCH_LATEST_SNAPSHOT_RELPATH, ModelPayloadProjector
from pi_rua.runtime.context.prompt import Prompt
from pi_rua.runtime.execution.parallel import ParallelToolExecutor
from pi_rua.runtime.execution.scheduler import JobRegistry, ResourceScheduler
from pi_rua.runtime.tools.jobs import JobTools
from pi_rua.runtime.tools.selection import select_tools
from pi_rua.runtime.tools.toolkit import Toolkit
from pi_rua.runtime.tools.workspace import WorkspaceProvider

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

BASELINE_HARNESS_SHA256 = {
    "configs/protocols/direct_rgb_compact_v2.yaml": "ea7a0b0b485f37287d0233aa29ad19c6c9a982aa1b428ec5badf9c7b21c11ab0",
    "configs/protocols/direct_rgb_compact_v2_shell.yaml": "d81ee40669d16c218a0d6935725fba34673a942b9c068d047fce6daf0852c1be",
    "configs/protocols/direct_rgb_compact_v3.yaml": "2f75bc78037931539ce11ecca5a3cf031169ae6a18fbb211cbc91ec6416088bd",
    "configs/protocols/direct_rgb_compact_v4.yaml": "5c05429635787667fc676cdfb4eec215e11459603d7996d816c322464703707d",
    "configs/protocols/robotwin_smoke.yaml": "9eb56ce7d775235f0bf9dea3cb8dfab1f0d881ff0e15ce737d9da571979fc9f3",
    "configs/protocols/vln_rgb_minimal.yaml": "180f77083d08864620dbdbee93f7315889fa5ae8320b8c1c6fbab13022d45428",
    "configs/experiments/libero/deepseek_libero_managed_demo.yaml": "ea7a0b0b485f37287d0233aa29ad19c6c9a982aa1b428ec5badf9c7b21c11ab0",
    "configs/experiments/libero/deepseek_all40_identity.yaml": "8f043faa436e01c7faeac1eb7affb2b650b9c91128d3d82677deab8715ea4160",
    "configs/experiments/libero_pro/deepseek_task_swap_80_identity.yaml": "8f043faa436e01c7faeac1eb7affb2b650b9c91128d3d82677deab8715ea4160",
    "configs/experiments/robocasa/deepseek_robocasa_atomic24_identity.yaml": "3a7b6ba1bc0654b9fb20dedcdb555b980c0d9dfa78e92c2b434d91100afefe46",
    "configs/experiments/robotwin/deepseek_robotwin_clean_50_identity.yaml": "5b451e6daefcb68bece06dd6cc93dfe0ef6412bdbdc37d06a744484887955adf",
    "configs/experiments/vln/deepseek_r2r_ce_open_nav_100_identity.yaml": "4bba8cdcd798ae823b06a3a9947226e0eeca30f1111d2d67b770909e28d3c237",
}


def _load_config_ref(kind: str, ref: str) -> dict:
    p = Path(ref)
    if p.suffix == ".yaml" and (REPO_ROOT / p).exists():
        return yaml.safe_load((REPO_ROOT / p).read_text(encoding="utf-8"))
    return yaml.safe_load((REPO_ROOT / "configs" / kind / f"{ref}.yaml").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Brand-new custom tool defined purely outside core/ and runtime/
# ---------------------------------------------------------------------------


class ProbeSurfaceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = False
    max_force_n: float = Field(default=5.0, gt=0.0, le=50.0)


class ProbeSurfaceArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    axis: Literal["x", "y", "z"] = Field(description="World axis to probe along.")
    force_n: float = Field(gt=0.0, le=50.0, description="Target contact force in Newtons.")
    stagnant: bool = False


def _compact_probe_payload(payload: dict, ctx: CompactContext) -> dict:
    out = dict(payload)
    out.pop("verbose_debug_trace", None)
    if ctx.omit_image_path:
        out.pop("image_path", None)
    out["compacted_by_custom_fn"] = True
    return out


def _validate_probe_env(cfg: ProbeSurfaceConfig, caps: EffectiveCapabilities) -> None:
    if cfg.enabled and caps.arm_count < 1:
        raise ValueError("mcp_tools.probe_surface requires at least one robot arm")


PROBE_SURFACE_CONFIG_SPEC = ToolConfigSpec(
    name="probe_surface",
    options_model=ProbeSurfaceConfig,
    resolved_model=ProbeSurfaceConfig,
    is_baseline_v2=False,
    validate_env_fn=_validate_probe_env,
)


class CustomProbeProvider(ToolProvider):
    provider_id = "custom_probe"
    group = "@custom"

    def __init__(self, *, allow_probe: bool = True, max_force_n: float = 5.0) -> None:
        super().__init__()
        self.allow_probe = allow_probe
        self.max_force_n = max_force_n
        self.calls: list[dict] = []

    def _prepare_probe(self, spec: ToolSpec) -> ToolSpec | None:
        if not self.allow_probe:
            return None
        return ToolSpec(
            name=spec.name,
            description=f"{spec.description} (max_force_n={self.max_force_n})",
            input_schema=spec.input_schema,
            readonly=spec.readonly,
            args_model=spec.args_model,
            metadata=spec.metadata,
        )

    @tool(
        name="probe_surface",
        description="Gently probe a surface along a world axis.",
        args_model=ProbeSurfaceArgs,
        policy=ToolExecutionPolicy(resource_key="episode", concurrency="exclusive", mutates_world=True),
        tags=("motion", "produces_snapshot"),
        compact=_compact_probe_payload,
        prepare=_prepare_probe,
    )
    def probe_surface(self, *, axis: str, force_n: float, stagnant: bool = False) -> ToolOutput:
        self.calls.append({"axis": axis, "force_n": force_n, "stagnant": stagnant})
        return ToolOutput(
            extra={
                "snapshot_id": "f" * 64,
                "state_version": len(self.calls),
                "state": {"state_version": len(self.calls), "arms": {}},
                "image_path": "/tmp/should_be_omitted.png",
                "verbose_debug_trace": [1, 2, 3],
                "feedback": {
                    "steps_executed": 0 if stagnant else 3,
                    "stop_reason": "stalled" if stagnant else "contact_reached",
                },
            }
        )


class ToolExtensibilityTests(unittest.TestCase):
    def _make_minimal_workspace(self, tmp_path: Path) -> tuple[dict, dict]:
        prompt_file = tmp_path / "prompt.md"
        prompt_file.write_text("# Minimal operational core\n", encoding="utf-8")
        proto = {
            "schema_version": 2,
            "name": "t1_synthetic_v2",
            "agent": {"backend": "codex", "sdk_tools": {"mode": "mcp_only"}},
            "prompts": {"system_files": ["prompt.md"]},
            "skills": {"enabled": False},
            "mcp_tools": {
                "view_env_state": True,
                "capture_scene": True,
                "locate": {"enabled": True, "methods": "auto", "sam3": False},
                "crop_zoom": False,
                "move": {"enabled": True, "max_steps_per_call": 32},
                "grasp": True,
                "release": True,
                "hold": True,
                "finish": True,
            },
            "sensors": {
                "cameras": "inherit",
                "image_size": 320,
                "depth": False,
                "calibration": {"intrinsics": True, "extrinsics": True},
            },
            "presentation": {"mode": "compact", "calibration_delta": "off", "short_snapshot_ids": True},
            "execution": {"tool_return_mode": "immediate", "resource_scheduling": "per-resource"},
            "telemetry": {"strict_startup_audit": True},
        }
        bm = {"cameras": ["agentview", "robot0_eye_in_hand"]}
        return proto, bm

    def test_baseline_harness_sha256_byte_for_byte_stability(self) -> None:
        from pi_rua.core.spec import baseline_tool_config_registry

        base_reg = baseline_tool_config_registry()
        default_reg = default_tool_config_registry()
        ext_reg = default_reg.copy()
        ext_reg.register(PROBE_SURFACE_CONFIG_SPEC)

        # 1. Self-contained synthetic protocol: baseline vs default vs extended (disabled) registries must match byte-for-byte
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            proto, bm = self._make_minimal_workspace(ws)
            r_base = resolve_harness(proto, benchmark=bm, tool_registry=base_reg)
            r_def = resolve_harness(proto, benchmark=bm, tool_registry=default_reg)
            r_ext = resolve_harness(proto, benchmark=bm, tool_registry=ext_reg)
            b_base = freeze_assets(r_base, workspace_root=ws, run_dir=Path(tmp) / "r_base")
            b_def = freeze_assets(r_def, workspace_root=ws, run_dir=Path(tmp) / "r_def")
            b_ext = freeze_assets(r_ext, workspace_root=ws, run_dir=Path(tmp) / "r_ext")
            self.assertEqual(b_base.harness_sha256, b_def.harness_sha256)
            self.assertEqual(b_base.harness_sha256, b_ext.harness_sha256)
            loaded = load_and_verify_bundle(
                Path(tmp) / "r_def" / "resolved_harness.json", tool_registry=default_reg
            )
            self.assertEqual(loaded.harness_sha256, b_base.harness_sha256)

        # 2. All repo configs/protocols/*.yaml: canonical ResolvedHarness dump matches baseline registry identically
        libero_bm = yaml.safe_load((REPO_ROOT / "configs/benchmarks/libero.yaml").read_text(encoding="utf-8"))
        for rel, expected_sha in BASELINE_HARNESS_SHA256.items():
            p = REPO_ROOT / rel
            if not p.is_file():
                continue
            with self.subTest(config=rel):
                if rel.startswith("configs/protocols/"):
                    proto = yaml.safe_load(p.read_text(encoding="utf-8"))
                    r_def = resolve_harness(proto, benchmark=libero_bm, tool_registry=default_reg)
                    r_ext = resolve_harness(proto, benchmark=libero_bm, tool_registry=ext_reg)
                    if not (proto.get("mcp_tools") or {}).get("navigation"):
                        r_base = resolve_harness(proto, benchmark=libero_bm, tool_registry=base_reg)
                        self.assertEqual(r_base.model_dump(mode="json"), r_def.model_dump(mode="json"))
                else:
                    exp = yaml.safe_load(p.read_text(encoding="utf-8"))
                    proto = _load_config_ref("protocols", exp["protocol"])
                    bm = _load_config_ref("benchmarks", exp["benchmark"])
                    mdl = _load_config_ref("models", exp["model"])
                    r_def = resolve_harness(
                        proto, benchmark=bm, model=mdl,
                        harness_overrides=exp.get("harness_overrides"), tool_registry=default_reg,
                    )
                    r_ext = resolve_harness(
                        proto, benchmark=bm, model=mdl,
                        harness_overrides=exp.get("harness_overrides"), tool_registry=ext_reg,
                    )
                self.assertEqual(r_def.model_dump(mode="json"), r_ext.model_dump(mode="json"))
                # When all referenced prompt assets exist at their declared paths, also lock exact freeze sha256.
                if all((REPO_ROOT / f).is_file() for f in r_def.prompts.system_files):
                    with tempfile.TemporaryDirectory() as tmp:
                        bundle = freeze_assets(r_def, workspace_root=REPO_ROOT, run_dir=Path(tmp))
                        self.assertEqual(bundle.harness_sha256, expected_sha)

    def test_single_file_custom_tool_end_to_end(self) -> None:
        """A brand-new tool works across config, hash, schema, validation, guardrails, projection, selection & audit."""
        base_registry = default_tool_config_registry()
        ext_registry = base_registry.copy()
        ext_registry.register(PROBE_SURFACE_CONFIG_SPEC)

        with tempfile.TemporaryDirectory() as ws_tmp:
            ws = Path(ws_tmp) / "ws"
            ws.mkdir()
            proto, libero_bm = self._make_minimal_workspace(ws)

            # 1a. Omitted or explicitly disabled non-baseline tool keeps harness_sha256 100% identical to baseline!
            resolved_base = resolve_harness(proto, benchmark=libero_bm, tool_registry=base_registry)
            resolved_omitted = resolve_harness(proto, benchmark=libero_bm, tool_registry=ext_registry)
            resolved_disabled = resolve_harness(
                proto,
                benchmark=libero_bm,
                harness_overrides={"mcp_tools": {"probe_surface": {"enabled": False}}},
                tool_registry=ext_registry,
            )
            b_base = freeze_assets(resolved_base, workspace_root=ws, run_dir=Path(ws_tmp) / "base")
            b_omit = freeze_assets(resolved_omitted, workspace_root=ws, run_dir=Path(ws_tmp) / "a")
            b_dis = freeze_assets(resolved_disabled, workspace_root=ws, run_dir=Path(ws_tmp) / "b")
            expected_sha = b_base.harness_sha256
            self.assertEqual(b_omit.harness_sha256, expected_sha)
            self.assertEqual(b_dis.harness_sha256, expected_sha)
            self.assertNotIn("probe_surface", b_omit.resolved.model_dump(mode="json")["mcp_tools"])
            self.assertNotIn("probe_surface", b_dis.resolved.model_dump(mode="json")["mcp_tools"])

            # 1b. Enabling non-baseline tool changes harness_sha256 and round-trips through freeze/load!
            resolved_enabled = resolve_harness(
                proto,
                benchmark=libero_bm,
                harness_overrides={"mcp_tools": {"probe_surface": {"enabled": True, "max_force_n": 12.5}}},
                tool_registry=ext_registry,
            )
            self.assertTrue(resolved_enabled.mcp_tools.is_enabled("probe_surface"))
            self.assertIn("probe_surface", resolved_enabled.mcp_tools.enabled_tool_names())
            self.assertEqual(resolved_enabled.mcp_tools.config_for("probe_surface").max_force_n, 12.5)
            b_en = freeze_assets(resolved_enabled, workspace_root=ws, run_dir=Path(ws_tmp) / "en")
            self.assertNotEqual(b_en.harness_sha256, expected_sha)
            loaded = load_and_verify_bundle(
                Path(ws_tmp) / "en" / "resolved_harness.json", tool_registry=ext_registry
            )
            self.assertEqual(loaded.harness_sha256, b_en.harness_sha256)
            self.assertEqual(loaded.resolved.mcp_tools.config_for("probe_surface").max_force_n, 12.5)

            # 1c. Fail-fast config validation (unknown key & out-of-range force_n)
            with self.assertRaises(ValidationError):
                resolve_harness(
                    proto,
                    benchmark=libero_bm,
                    harness_overrides={"mcp_tools": {"probe_surface": {"enabled": True, "bogus": 1}}},
                    tool_registry=ext_registry,
                )
            with self.assertRaises(ValidationError):
                resolve_harness(
                    proto,
                    benchmark=libero_bm,
                    harness_overrides={"mcp_tools": {"probe_surface": {"enabled": True, "max_force_n": -3.0}}},
                    tool_registry=ext_registry,
                )
            with self.assertRaises(ValidationError):
                resolve_harness(
                    proto,
                    benchmark=libero_bm,
                    harness_overrides={"mcp_tools": {"unregistered_tool": True}},
                    tool_registry=ext_registry,
                )

            # 1d. Custom validate_env_fn runs during validate_environment()
            cams = tuple(resolved_enabled.sensors.cameras)
            img_sz = (resolved_enabled.sensors.image_size, resolved_enabled.sensors.image_size)
            with self.assertRaisesRegex(ValueError, "probe_surface requires at least one robot arm"):
                validate_environment(
                    resolved_enabled,
                    EffectiveCapabilities(
                        cameras=cams,
                        camera_image_sizes_hw={cam: img_sz for cam in cams},
                        arm_count=0,
                        has_calibration=True,
                        has_intrinsics=True,
                        has_extrinsics=True,
                    ),
                )

            # 2. Provider schema export, @group dynamic selection, prepare hook, and single Pydantic validation
            hidden_provider = CustomProbeProvider(allow_probe=False)
            self.assertEqual(hidden_provider.get_tools(), [])
            self.assertEqual([t.name for t in hidden_provider.get_declared_tools()], ["probe_surface"])

            provider = CustomProbeProvider(allow_probe=True, max_force_n=12.5)
            tools = provider.get_tools()
            self.assertEqual(len(tools), 1)
            probe_def = tools[0]
            self.assertIn("max_force_n=12.5", probe_def.spec["description"])
            self.assertNotIn("$defs", probe_def.spec["input_schema"])
            self.assertEqual(probe_def.metadata.group, "@custom")

            sel = select_tools(tools, ("@custom",))
            self.assertEqual([t.name for t in sel.tools], ["probe_surface"])

            # 3. Single validation + before_execute stagnation guardrail + tag-driven compact_fn & scratch snapshot
            state = SimpleNamespace(state_version=0, ended=False)
            ep = SimpleNamespace(
                state=state,
                invoke=lambda fn, **kw: fn(**kw),
                finalize=lambda **kw: {"ok": True},
            )
            ep_tools = EpisodeTools(
                ep,
                guardrails=GuardrailsPolicy(require_observation_after_motion=True, max_stagnant_calls=2),
            )
            toolkit = Toolkit()
            toolkit.register_tools([*tools, *ep_tools.get_tools()])

            session_dir = Path(ws_tmp) / "sess_exec"
            session_dir.mkdir()
            projector = ModelPayloadProjector(
                PresentationPolicy(mode="compact", calibration_delta="off", short_snapshot_ids=True),
                omit_image_path=True,
                session_dir=session_dir,
                write_scratch_snapshot=True,
                tool_metadata=toolkit.get_tool_metadata(),
            )
            policies = {**provider.tool_policies(), **ep_tools.tool_policies()}
            executor = ParallelToolExecutor(
                toolkit,
                policies,
                listeners=ep_tools.lifecycle_listeners(ep),
                tool_return_mode="immediate",
                payload_projector=projector,
            )
            try:
                # Bad args rejected by single Pydantic validation (handler NOT called)
                bad = executor.call("probe_surface", {"axis": "diag", "force_n": 2.0})
                self.assertFalse(bad.output.success)
                self.assertTrue(bad.output.extra.get("no_execution"))
                self.assertEqual(len(provider.calls), 0)

                # Valid call succeeds, gets compacted by custom compact_fn, writes scratch snapshot
                ok = executor.call("probe_surface", {"axis": "z", "force_n": 4.5, "stagnant": False})
                self.assertTrue(ok.output.success)
                self.assertEqual(len(provider.calls), 1)
                projected = projector.project("c_ok", "probe_surface", ok.output).payload
                self.assertTrue(projected["compacted_by_custom_fn"])
                self.assertNotIn("verbose_debug_trace", projected)
                self.assertNotIn("image_path", projected)
                self.assertEqual(projected["snapshot_id"], "s1")
                self.assertTrue((session_dir / SCRATCH_LATEST_SNAPSHOT_RELPATH).is_file())

                # Two stagnant calls -> 3rd call blocked BEFORE handler executes via before_execute hook!
                executor.call("probe_surface", {"axis": "z", "force_n": 4.5, "stagnant": True})
                executor.call("probe_surface", {"axis": "z", "force_n": 4.5, "stagnant": True})
                calls_before = len(provider.calls)
                blocked = executor.call("probe_surface", {"axis": "z", "force_n": 4.5, "stagnant": True})
                self.assertFalse(blocked.output.success)
                self.assertIn("Stagnation guardrail", blocked.output.error)
                self.assertEqual(len(provider.calls), calls_before)
            finally:
                executor.close()

            # 4. strict_startup_audit passes with custom tool enabled in bundle + final_schemas
            audit_session_dir = Path(ws_tmp) / "sess_audit"
            audit_session_dir.mkdir()
            final_schemas = [
                {"name": name, "description": "", "input_schema": {"type": "object"}}
                for name in sorted(resolved_enabled.mcp_tools.enabled_tool_names())
            ]
            dummy_session = SimpleNamespace(episode=SimpleNamespace(description=None), tool_providers=(provider,))
            _write_effective_audit_artifacts(
                harness_bundle=b_en,
                session=dummy_session,
                session_dir=audit_session_dir,
                final_schemas=final_schemas,
                assembled_prompt=Prompt(system="sys", user="usr", sources=("base",)),
                allow_storage_access=False,
                observation_profile=None,
                toolkit=toolkit,
            )
            self.assertTrue((audit_session_dir / "effective_harness.json").is_file())

    def test_dynamic_tool_groups_and_job_tools_validation(self) -> None:
        declared = [
            *WorkspaceProvider().get_declared_tools(),
            *ObservationTools(None).get_declared_tools(),
            *NavigationTools(None).get_declared_tools(),
        ]
        self.assertEqual(
            [t.name for t in select_tools(declared, ("@workspace",)).tools],
            ["read_text_file", "write_text_file", "list_dir"],
        )
        self.assertEqual(
            [t.name for t in select_tools(declared, ("@observation",)).tools],
            list(ObservationTools.declared_tool_names()),
        )
        self.assertEqual([t.name for t in select_tools(declared, ("@navigation",)).tools], ["observe", "step"])
        self.assertEqual(
            set(select_tools(declared, ("@jobs",)).control_names),
            set(JobTools.declared_tool_names()),
        )

        # JobTools.call() validates arguments via Pydantic single-pass validation
        reg = JobRegistry()
        jt = JobTools(reg, ResourceScheduler(reg))
        bad_res = jt.call("wait_for_tools", {"job_ids": [], "timeout": -5})
        self.assertFalse(bad_res.output.success)
        self.assertTrue(bad_res.output.extra.get("no_execution"))
        self.assertIn("validation", bad_res.output.extra)

    def test_claude_code_subagent_filters_main_agent_only_by_metadata_tag(self) -> None:
        ep = SimpleNamespace(state=SimpleNamespace(ended=False, state_version=0), invoke=lambda fn, **kw: fn(**kw), finalize=lambda **kw: {})
        ep_tools = EpisodeTools(ep)
        probe = CustomProbeProvider()
        tk = Toolkit()
        tk.register_tools([*ep_tools.get_tools(), *probe.get_tools()])
        executor = ParallelToolExecutor(
            tk,
            {**ep_tools.tool_policies(), **probe.tool_policies()},
            tool_return_mode="immediate",
        )
        try:
            binding = SimpleNamespace(
                tool_names=set(),
                main_agent_only_tools=frozenset(),
                cancel=lambda: None,
            )
            ct = ClaudeTools(executor, binding)
            try:
                self.assertEqual(binding.main_agent_only_tools, frozenset({MCP_TOOL_PREFIX + "finish"}))
                self.assertIn(MCP_TOOL_PREFIX + "probe_surface", binding.tool_names)
            finally:
                asyncio.run(ct.close())
        finally:
            executor.close()

    def test_standalone_imports_have_no_circular_import(self) -> None:
        import subprocess
        import sys

        for mod in (
            "pi_rua.runtime.tools.jobs",
            "pi_rua.runtime.tools.selection",
            "pi_rua.runtime.audit",
        ):
            with self.subTest(module=mod):
                proc = subprocess.run(
                    [sys.executable, "-c", f"import {mod}"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_all_production_tool_schemas_use_valid_json_schema_keywords(self) -> None:
        from pi_rua.embodied.guidance.skills import SkillTools
        from pi_rua.embodied.manipulation.provider import tool_specs as grip_specs
        from pi_rua.embodied.perception.provider import SceneTools
        from pi_rua.envs.observation.tools import tool_specs as obs_specs
        from pi_rua.runtime.tools.jobs import tool_specs as job_specs
        from pi_rua.runtime.tools.workspace import tool_specs as ws_specs

        invalid_keys = {"ge", "le", "gt", "lt", "$defs"}

        def walk(node, path: str) -> None:
            if isinstance(node, dict):
                bad = invalid_keys.intersection(node.keys())
                self.assertEqual(bad, set(), f"Invalid JSON Schema keys {bad} at {path}: {node}")
                for k, v in node.items():
                    walk(v, f"{path}.{k}")
            elif isinstance(node, list):
                for idx, item in enumerate(node):
                    walk(item, f"{path}[{idx}]")

        all_specs = [
            *grip_specs(["arm"]),
            *job_specs(),
            *ws_specs(),
            *obs_specs(),
            *EpisodeTools.declared_tool_specs_static(),
            *SkillTools.declared_tool_specs_static(),
            *NavigationTools.declared_tool_specs_static(),
            *SceneTools.declared_tool_specs_static(),
        ]
        for spec in all_specs:
            walk(spec.input_schema, spec.name)
            self.assertNotIn("Parameter constraints:", spec.description, f"Double constraint summary risk on {spec.name}")

    def test_mcp_tools_policy_equality_immutability_copy_and_override_preservation(self) -> None:
        from types import MappingProxyType

        from pi_rua.core.spec import HarnessSpec, LocateToolConfig, McpToolsPolicy

        # Value equality works across identical default/custom policies and specs
        self.assertEqual(McpToolsPolicy(), McpToolsPolicy())
        self.assertEqual(HarnessSpec(name="eq"), HarnessSpec(name="eq"))
        self.assertIsInstance(McpToolsPolicy().entries, MappingProxyType)

        # model_copy validates/coerces tool updates (e.g. locate=False -> LocateToolConfig(enabled=False))
        copied = McpToolsPolicy().model_copy(update={"locate": False})
        self.assertIsInstance(copied.locate, LocateToolConfig)
        self.assertFalse(copied.locate.enabled)
        self.assertIsInstance(copied.entries, MappingProxyType)

        # model_dump respects include / exclude
        dumped_inc = McpToolsPolicy().model_dump(include={"move", "finish"})
        self.assertEqual(set(dumped_inc.keys()), {"move", "finish"})
        dumped_exc = McpToolsPolicy().model_dump(exclude={"move"})
        self.assertNotIn("move", dumped_exc)

        # resolve_harness(HarnessSpec, harness_overrides=...) preserves disabled non-baseline options
        ext_registry = default_tool_config_registry().copy()
        ext_registry.register(PROBE_SURFACE_CONFIG_SPEC)
        proto = yaml.safe_load(
            (REPO_ROOT / "configs/protocols/direct_rgb_compact_v2.yaml").read_text(encoding="utf-8")
        )
        proto["mcp_tools"]["probe_surface"] = {"enabled": False, "max_force_n": 19.5}
        spec = HarnessSpec.model_validate(proto, context={"tool_registry": ext_registry})
        libero_bm = yaml.safe_load(
            (REPO_ROOT / "configs/benchmarks/libero.yaml").read_text(encoding="utf-8")
        )
        resolved = resolve_harness(
            spec,
            benchmark=libero_bm,
            harness_overrides={"mcp_tools": {"probe_surface": {"enabled": True}}},
            tool_registry=ext_registry,
        )
        self.assertTrue(resolved.mcp_tools.config_for("probe_surface").enabled)
        self.assertEqual(resolved.mcp_tools.config_for("probe_surface").max_force_n, 19.5)

    def test_pydantic_schema_handles_maps_cycles_and_outer_description(self) -> None:
        from pi_rua.core.tool_contracts import pydantic_model_to_input_schema

        class Inner(BaseModel):
            """Inner class docstring should not hide outer field description."""
            model_config = ConfigDict(extra="forbid")
            x: int = Field(ge=0)

        class MapAndInnerArgs(BaseModel):
            model_config = ConfigDict(extra="forbid")
            weights: dict[str, float]
            inner: Inner = Field(description="Explicit outer description")

        s = pydantic_model_to_input_schema(MapAndInnerArgs)
        self.assertEqual(s["properties"]["weights"]["additionalProperties"], {"type": "number"})
        self.assertEqual(s["properties"]["inner"]["description"], "Explicit outer description")
        self.assertEqual(s["properties"]["inner"]["properties"]["x"]["minimum"], 0)

        class RecursiveNode(BaseModel):
            model_config = ConfigDict(extra="forbid")
            name: str
            child: RecursiveNode | None = None

        RecursiveNode.model_rebuild(_types_namespace={"RecursiveNode": RecursiveNode})
        rs = pydantic_model_to_input_schema(RecursiveNode)
        self.assertEqual(rs["properties"]["child"]["type"], "object")

    def test_episode_invoke_supports_accepts_model_and_before_execute_skips_mutation_events(self) -> None:
        from pi_rua.envs.adapters.prepared_episode import Episode

        class ModelArgs(BaseModel):
            model_config = ConfigDict(extra="forbid")
            value: int

        received: list[ModelArgs] = []

        class ModelProvider(ToolProvider):
            provider_id = "model_provider"

            def __init__(self, ep):
                super().__init__()
                self.ep = ep

            def _invoke_tool(self, handler, *args, **arguments):
                return self.ep.invoke(handler, *args, **arguments)

            @tool(args_model=ModelArgs, policy=ToolExecutionPolicy(mutates_world=True), tags=("motion",))
            def push(self, req: ModelArgs) -> ToolOutput:
                received.append(req)
                return ToolOutput(extra={"v": req.value})

        fake_ep = object.__new__(Episode)
        fake_ep.env = SimpleNamespace(uncertain=False)
        fake_ep.description = SimpleNamespace()
        provider = ModelProvider(fake_ep)
        tk = Toolkit()
        tk.register_tools(provider.get_tools())
        res = tk.execute_tool("push", {"value": 7})
        self.assertTrue(res.success)
        self.assertEqual(len(received), 1)
        self.assertIsInstance(received[0], ModelArgs)
        self.assertEqual(received[0].value, 7)

        # before_execute blocking must NOT emit started/finished events that bump ObservationHub mutation epoch
        events: list[str] = []

        class BlockingListener:
            def before_execute(self, event):
                return ToolOutput(success=False, error="blocked by policy")

            def on_tool_event(self, event):
                events.append(event.phase)

        executor = ParallelToolExecutor(
            tk,
            provider.tool_policies(),
            listeners=(BlockingListener(),),
            tool_return_mode="immediate",
        )
        try:
            out = executor.call("push", {"value": 9}).output
            self.assertFalse(out.success)
            self.assertTrue(out.extra.get("no_execution"))
            self.assertEqual(events, [])
        finally:
            executor.close()

        # In background mode, executor.get_tool_metadata() also includes wait_for_tools control metadata
        executor_bg = ParallelToolExecutor(
            tk,
            provider.tool_policies(),
            tool_return_mode="background",
        )
        try:
            self.assertIn("wait_for_tools", executor_bg.get_tool_metadata())
        finally:
            executor_bg.close()


if __name__ == "__main__":
    unittest.main()
