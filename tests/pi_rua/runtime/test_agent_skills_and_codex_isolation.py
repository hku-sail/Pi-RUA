"""Regression and contract tests for Stage 2 (M1a-2) review findings (H1–H7, M1–M6, L1–L4)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from pi_rua.core.resolver import resolve_harness, validate_environment
from pi_rua.core.spec import (
    EffectiveBackendPolicy,
    EffectiveCapabilities,
    GuardrailsPolicy,
    PresentationPolicy,
)
from pi_rua.core.tool_contracts import ToolMetadata
from pi_rua.embodied.episode import EpisodeTools
from pi_rua.embodied.guidance.catalog import SkillCatalog
from pi_rua.embodied.guidance.skills import SkillTools
from pi_rua.embodied.perception.provider import tool_specs as scene_tool_specs
from pi_rua.embodied.presentation import (
    compact_embodied_tool_payload as compact_tool_payload,
)
from pi_rua.embodied.presentation import (
    feedback_for_model,
)
from pi_rua.embodied.registry import default_embodied_tool_metadata
from pi_rua.runtime.artifacts.assets import freeze_assets
from pi_rua.runtime.context.projection import ModelPayloadProjector
from pi_rua.runtime.events import AgentActivity, ContextCompacted
from pi_rua.runtime.execution.parallel import ParallelToolExecutor
from pi_rua.runtime.execution.scheduler import JobRegistry, ResourceScheduler, ToolExecutionPolicy
from pi_rua.runtime.mcp.results import encode_call_result
from pi_rua.runtime.provider.tool_policy import filter_request_tools
from pi_rua.runtime.tools.jobs import JobTools
from pi_rua.runtime.tools.toolkit import ToolDef, Toolkit, ToolOutput


class Stage2RegressionTests(unittest.TestCase):
    def test_h1_agent_activity_and_context_compacted_dataclasses(self) -> None:
        act = AgentActivity(
            kind="tool_started",
            agent_id="a1",
            parent_agent_id="p0",
            turn_id="t1",
            label="sub",
            item_id="i1",
            transport_call_id="c1",
            exchange_id="e1",
            tool_names=("move",),
            tool_calls=({"name": "move"},),
            text="hi",
        )
        self.assertEqual(act.parent_agent_id, "p0")
        self.assertEqual(act.exchange_id, "e1")
        cc = ContextCompacted(exchange_index=3, dropped_blocks=5, reason="budget")
        self.assertEqual(cc.dropped_blocks, 5)
        self.assertFalse(hasattr(cc, "parent_agent_id"))

    def test_h2_and_m4_guardrail_listener_with_parallel_executor(self) -> None:
        state = SimpleNamespace(state_version=1, ended=False)
        finalized = []
        ep = SimpleNamespace(
            state=state,
            invoke=lambda fn, **kw: fn(**kw),
            finalize=lambda **kw: finalized.append(kw),
        )
        et = EpisodeTools(
            ep,
            guardrails=GuardrailsPolicy(require_observation_after_motion=True, max_stagnant_calls=2),
        )

        def move_handler(stagnant=False):
            state.state_version += 1
            if stagnant:
                return ToolOutput(extra={"feedback": {"steps_executed": 0, "stop_reason": "stalled"}})
            return ToolOutput(extra={"feedback": {"steps_executed": 4, "stop_reason": "pose_reached"}})

        def capture_handler():
            return ToolOutput(extra={"state_version": state.state_version})

        tk = Toolkit()
        tk.register_tools([
            ToolDef(
                "move",
                {"name": "move", "description": "", "input_schema": {"type": "object"}},
                move_handler,
                metadata=ToolMetadata(tags=frozenset({"motion"})),
            ),
            ToolDef(
                "capture_scene",
                {"name": "capture_scene", "description": "", "input_schema": {"type": "object"}},
                capture_handler,
                readonly=True,
                metadata=ToolMetadata(tags=frozenset({"observation", "state_observation"})),
            ),
            *et.get_tools(),
        ])
        listeners = et.lifecycle_listeners(ep)
        executor = ParallelToolExecutor(
            tk,
            {
                "move": ToolExecutionPolicy(resource_key="episode", concurrency="exclusive", mutates_world=True),
                "capture_scene": ToolExecutionPolicy(resource_key="episode", concurrency="exclusive"),
                "finish": ToolExecutionPolicy(resource_key="episode", concurrency="exclusive", mutates_world=True),
            },
            listeners=listeners,
            tool_return_mode="immediate",
        )
        try:
            # Progressing move -> premature finish must be rejected
            res_move = executor.call("move", {"stagnant": False})
            self.assertTrue(res_move.output.success)
            res_fin_bad = executor.call("finish", {"status": "success", "summary": "done"})
            self.assertFalse(res_fin_bad.output.success)

            # Two consecutive stagnant moves trigger max_stagnant_calls on third move
            executor.call("move", {"stagnant": True})
            executor.call("move", {"stagnant": True})
            res_stag = executor.call("move", {"stagnant": True})
            self.assertFalse(res_stag.output.success)
            self.assertIn("Stagnation guardrail", res_stag.output.error)

            # Observing resets stagnation and satisfies require_observation_after_motion
            self.assertTrue(executor.call("capture_scene", {}).output.success)
            self.assertEqual(et.consecutive_stagnant_calls, 0)
            res_fin_ok = executor.call("finish", {"status": "success", "summary": "verified"})
            self.assertTrue(res_fin_ok.output.success)
            self.assertEqual(len(finalized), 1)
        finally:
            executor.close()

    def test_h3_job_id_no_cache_collision(self) -> None:
        sha = "e" * 64
        raw = ToolOutput(
            extra={
                "snapshot_id": sha,
                "overlay": {"artifact_id": "art_1"},
                "message": "boilerplate",
            }
        )
        projector = ModelPayloadProjector(
            PresentationPolicy(mode="compact", calibration_delta="off", short_snapshot_ids=True),
            omit_image_path=True,
            tool_metadata=default_embodied_tool_metadata(),
        )
        registry = JobRegistry()
        scheduler = ResourceScheduler(registry)
        rec = registry.create("locate", {}, "perception")
        registry.complete(rec.job_id, raw)
        jt = JobTools(registry, scheduler, projector=projector)

        # wait_for_tools first, then get_tool_result: get_tool_result MUST still carry job_id!
        batch_res = jt.wait_for_tools([rec.job_id], timeout=1.0)
        batch_enc = json.loads(
            encode_call_result(batch_res, tool_name="wait_for_tools", result_id="c1", projector=projector)["content"][-1]["text"]
        )
        self.assertEqual(batch_enc["results"][0]["output"]["snapshot_id"], "s1")
        self.assertNotIn("job_id", batch_enc["results"][0]["output"])
        self.assertNotIn("overlay", batch_enc["results"][0]["output"])

        single_res = jt.get_tool_result(rec.job_id)
        single_enc = json.loads(
            encode_call_result(single_res, tool_name="get_tool_result", result_id="c2", projector=projector)["content"][-1]["text"]
        )
        self.assertEqual(single_enc["snapshot_id"], "s1")
        self.assertEqual(single_enc["job_id"], rec.job_id)
        self.assertNotIn("overlay", single_enc)

    def test_m1_and_h5_goal_recovery_and_singular_overlay_compaction(self) -> None:
        # Real MotionExecutor.move() puts goal_recovery at top level with "found": True
        fb = {
            "targets_reached": True,
            "steps_executed": 6,
            "executed_native_steps": 6,
            "goal_recovery": {"arm": "arm", "trigger": "ik_failed", "found": True, "pose": [0.1, 0.2, 0.3, 0, 0, 0]},
            "arms": {
                "arm": {
                    "actual_pose": [0.1, 0.2, 0.3, 0, 0, 0],
                    "target_pose": [0.11, 0.2, 0.3, 0, 0, 0],
                    "target_position": [0.11, 0.2, 0.3],
                    "target_quaternion": [1.0, 0.0, 0.0, 0.0],
                    "execution_target_position": [0.1, 0.2, 0.3],
                    "execution_target_quaternion": [1.0, 0.0, 0.0, 0.0],
                }
            },
        }
        comp = feedback_for_model(fb)
        self.assertIn("goal_recovery", comp)
        self.assertTrue(comp["goal_recovery"]["found"])
        self.assertIn("execution_target_position", comp["arms"]["arm"])
        self.assertNotIn("target_position", comp["arms"]["arm"])

        # Singular overlay + plural overlays + requested_snapshot_id stripped cleanly in compact mode
        loc_payload = compact_tool_payload(
            "locate",
            {
                "snapshot_id": "a" * 64,
                "requested_snapshot_id": "s1",
                "overlay": {"artifact_id": "ov1"},
                "overlays": {"agentview": {"artifact_id": "ov2"}},
                "geometry": {"point_xyz": [0.123456789, 0.0, 0.5], "min_ray_angle_deg": 1.0},
                "message": "noise",
            },
        )
        self.assertNotIn("overlay", loc_payload)
        self.assertNotIn("overlays", loc_payload)
        self.assertNotIn("requested_snapshot_id", loc_payload)
        self.assertNotIn("message", loc_payload)
        self.assertEqual(loc_payload["geometry"]["point_xyz"][0], 0.1235)

    def test_m2_m3_and_l1_intrinsics_only_locate_methods_and_messages_empty_choice(self) -> None:
        # M2: intrinsics=True, extrinsics=False validates cleanly
        resolved = resolve_harness(
            {
                "schema_version": 2,
                "name": "intrinsics_only",
                "sensors": {
                    "cameras": ["agentview"],
                    "image_size": 320,
                    "calibration": {"intrinsics": True, "extrinsics": False},
                },
                "mcp_tools": {"locate": False},
                "skills": {"enabled": False},
            },
            model={"model": "m"},
        )
        caps = EffectiveCapabilities(
            cameras=("agentview",),
            camera_image_sizes_hw={"agentview": (320, 320)},
            has_calibration=False,
            has_intrinsics=True,
            has_extrinsics=False,
        )
        validate_environment(resolved, caps)

        # M3: depth=True + explicit allowed_locate_methods=("triangulate",) exposes locate cleanly without points/prompt
        specs = scene_tool_specs(
            ["agentview", "wrist"],
            segmentation_enabled=True,
            depth_cameras=["agentview", "wrist"],
            calibrated_cameras=["agentview", "wrist"],
            allowed_locate_methods=("triangulate",),
        )
        loc_spec = next(s for s in specs if s.name == "locate")
        self.assertEqual(loc_spec.input_schema["properties"]["method"]["enum"], ["triangulate"])
        self.assertNotIn("points", loc_spec.input_schema["properties"])
        self.assertNotIn("prompt", loc_spec.input_schema["properties"])

        # L1: Messages empty tools drops generic disable_parallel_tool_use tool_choice
        filtered, _ = filter_request_tools(
            {
                "tools": [{"name": "Bash", "input_schema": {}}],
                "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
            },
            backend_policy=EffectiveBackendPolicy(backend="claude_code", sdk_tools_mode="mcp_only"),
            allowed_mcp_names=frozenset(),
            protocol_name="messages",
        )
        self.assertEqual(filtered["tools"], [])
        self.assertNotIn("tool_choice", filtered)

    def test_m6_and_l4_overlay_shorthand_symlink_mount_and_broken_reference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            sk = ws / "skills" / "motion-recovery"
            sk.mkdir(parents=True)
            (sk / "SKILL.md").write_text("---\nname: motion-recovery\ndescription: Recover.\n---\nBase\n")
            resolved = resolve_harness(
                {
                    "schema_version": 2,
                    "name": "sk_test",
                    "skills": {"enabled": True, "root": "skills", "select": ["motion-recovery"]},
                    "sensors": {"cameras": ["agentview", "wrist"], "image_size": 320},
                },
                model={"model": "m"},
            )
            run_dir = root / "run"
            bundle = freeze_assets(resolved, workspace_root=ws, run_dir=run_dir)
            cat = SkillCatalog.from_frozen_bundle(bundle, run_dir, env_capabilities=frozenset({"calibrated_pose"}))

            # M6a: write "motion-recovery/SKILL.md" then read via bare "motion-recovery" returns overlay
            ep = SimpleNamespace(description=SimpleNamespace(integration="robouse", metadata={}), invoke=lambda fn, **kw: fn(**kw))
            st = SkillTools(ep, writing=True, catalog=cat, disclosure_mode="mcp_unified", overlay_dir=root / "ov")
            st.write_skill("motion-recovery/SKILL.md", "# Updated overlay")
            out = st.read_skill("motion-recovery")
            self.assertEqual(out.extra["source"], "attempt_overlay")
            self.assertEqual(out.extra["content"], "# Updated overlay")

            # M6b: materialize_native_mount unlinks symlinked target_dir without deleting its target
            precious = root / "precious_dir"
            precious.mkdir()
            (precious / "keep.txt").write_text("safe")
            link_target = root / "mount_link"
            link_target.symlink_to(precious)
            cat.materialize_native_mount(link_target)
            self.assertTrue((precious / "keep.txt").is_file())

            # L4: Broken inline references/*.md link in SKILL.md fails fast
            (sk / "SKILL.md").write_text(
                "---\nname: motion-recovery\ndescription: Recover.\n---\nSee motion-recovery/references/missing.md\n"
            )
            run_dir2 = root / "run2"
            bundle2 = freeze_assets(resolved, workspace_root=ws, run_dir=run_dir2)
            with self.assertRaises(ValueError):
                SkillCatalog.from_frozen_bundle(bundle2, run_dir2, env_capabilities=frozenset({"calibrated_pose"}))

    def test_r1_r2_r3_codex_static_session_legacy_read_skill_and_worker_spec(self) -> None:
        from pi_rua.envs.adapters.robouse.worker_tasks import bridge_spec
        from pi_rua.runtime.agents.codex.agent import CodexAgent
        from pi_rua.runtime.agents.codex.isolation import disable_native_skills

        # R1: disable_native_skills keeps symlink-canonicalized allowed skills & disables others;
        # CodexAgent._run_sdk_session accepts native_skills_enabled without NameError.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frozen_skill = root / "frozen_assets" / "skills" / "grasp-geometry"
            frozen_skill.mkdir(parents=True)
            (frozen_skill / "SKILL.md").write_text("guide")
            mount_root = root / "scratch" / ".agents" / "skills"
            mount_root.mkdir(parents=True)
            (mount_root / "grasp-geometry").symlink_to(frozen_skill)
            codex_home = root / ".codex"
            codex_home.mkdir()

            disabled_paths: list[str] = []
            # Simulate Codex returning symlink-canonicalized path for allowed skill + an unrelated bundled skill
            skills_state = [
                {"name": "grasp-geometry", "path": str((frozen_skill / "SKILL.md").resolve()), "enabled": True},
                {"name": "bundled-evil", "path": "/usr/share/codex/skills/bundled-evil/SKILL.md", "enabled": True},
            ]

            class _FakeClient:
                def _request_raw(self, method, params):
                    if method == "skills/list":
                        return {"data": [{"skills": [dict(s) for s in skills_state], "errors": []}]}
                    if method == "skills/config/write":
                        disabled_paths.append(params["path"])
                        for s in skills_state:
                            if s["path"] == params["path"]:
                                s["enabled"] = params["enabled"]
                        return {}
                    raise AssertionError(method)

            fake_codex = SimpleNamespace(_client=_FakeClient())
            disable_native_skills(
                fake_codex,
                str(root / "scratch"),
                codex_home,
                allowed_skill_root=mount_root,
                expected_skill_names=("grasp-geometry",),
            )
            self.assertEqual(disabled_paths, ["/usr/share/codex/skills/bundled-evil/SKILL.md"])

            # Verify _run_sdk_session runs without NameError under isolated=True
            class _FakeTurn:
                status = "completed"
                error = None
                def stream(self):
                    return iter(())

            class _FakeThread:
                id = "th_1"
                def turn(self, *_a, **_kw):
                    return _FakeTurn()

            class _FakeCodexCtx:
                def __init__(self, config):
                    self._client = _FakeClient()
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    return False
                def thread_start(self, **_kw):
                    return _FakeThread()

            fake_sdk = SimpleNamespace(Codex=_FakeCodexCtx, __version__="0.0.1")
            cfg = SimpleNamespace(cwd=str(root / "scratch"), env={"CODEX_HOME": str(codex_home)})
            state: dict = {}
            CodexAgent._run_sdk_session(
                fake_sdk,
                cfg,
                {},
                "hi",
                0,
                state,
                None,
                isolated=True,
                native_skills_enabled=True,
                expected_native_skills=("grasp-geometry",),
            )
            self.assertNotIn("error", state)

        # R2: Legacy v1 disclosure_mode="legacy_list" is removed in v2.1
        ep = SimpleNamespace(
            description=SimpleNamespace(integration="robouse", metadata={}),
            invoke=lambda fn, **kw: fn(**kw),
        )
        with self.assertRaisesRegex(ValueError, "legacy_list"):
            SkillTools(ep, writing=False, catalog=None, disclosure_mode="legacy_list")

        # R3: bridge_spec forwards image_size into pi_rua_image_size (and render_size for maniskill)
        with tempfile.TemporaryDirectory() as tmp:
            fake_py = Path(tmp) / "python"
            fake_py.write_text("#!/bin/sh\n")
            bridged = bridge_spec(
                {"backend": "gpu", "sim": "maniskill", "env": "peg-insertion-side"},
                fake_py,
                ["render_camera"],
                Path(tmp),
                image_size=256,
            )
            self.assertEqual(bridged["pi_rua_image_size"], 256)
            nw_src = (
                Path(__file__).resolve().parents[3]
                / "src"
                / "pi_rua"
                / "envs"
                / "adapters"
                / "robouse"
                / "environment"
                / "native_worker.py"
            ).read_text(encoding="utf-8")
            self.assertIn("self.spec = dict(spec)", nw_src)

    def test_disable_native_skills_reference_filtered_real_dir_mount(self) -> None:
        from pi_rua.runtime.agents.codex.isolation import disable_native_skills

        repo_root = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
        resolved = resolve_harness(
            {
                "schema_version": 2,
                "name": "codex_ref_filtered_mount_test",
                "agent": {
                    "backend": "codex",
                    "sdk_tools": {
                        "mode": "allowlist",
                        "allow_capabilities": ["shell", "file_read"],
                    },
                },
                "skills": {
                    "enabled": True,
                    "root": "context/skills",
                    "disclosure_mode": "native_sdk",
                    "select": ["grasp-geometry"],
                },
                "sensors": {"cameras": ["agentview", "robot0_eye_in_hand"], "image_size": 320},
            },
            model={"model": "m"},
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "run"
            bundle = freeze_assets(resolved, workspace_root=repo_root, run_dir=run_dir)
            # file_tools present, metric_opening absent -> contact-calculation.md is filtered out
            catalog = SkillCatalog.from_frozen_bundle(
                bundle,
                run_dir,
                env_capabilities=frozenset({"file_tools"}),
                auto_filter=True,
            )
            self.assertIn(
                "grasp-geometry/references/contact-calculation.md",
                catalog.filtered_out_references,
            )

            scratch = root / "scratch"
            mount_root = scratch / ".agents" / "skills"
            mounted = catalog.materialize_native_mount(mount_root)
            self.assertEqual(mounted, ("grasp-geometry",))

            mounted_skill_dir = mount_root / "grasp-geometry"
            mounted_skill_md = mounted_skill_dir / "SKILL.md"
            self.assertTrue(mounted_skill_dir.is_dir())
            self.assertFalse(mounted_skill_dir.is_symlink())
            self.assertTrue(mounted_skill_md.is_symlink())
            self.assertTrue((mounted_skill_dir / "references" / "shape-based-grasping.md").is_symlink())
            self.assertFalse((mounted_skill_dir / "references" / "contact-calculation.md").exists())
            self.assertEqual(list(mount_root.rglob("contact-calculation.md")), [])

            frozen_skill_md = mounted_skill_md.resolve()
            self.assertEqual(
                frozen_skill_md,
                (run_dir / "frozen_assets" / "skills" / "grasp-geometry" / "SKILL.md").resolve(),
            )
            frozen_filtered_ref = (
                run_dir
                / "frozen_assets"
                / "skills"
                / "grasp-geometry"
                / "references"
                / "contact-calculation.md"
            ).resolve()

            codex_home = root / ".codex"
            codex_home.mkdir()
            disabled_paths: list[str] = []
            skills_state = [
                # Codex resolves the symlinked SKILL.md into frozen_assets/skills/<name>/SKILL.md
                {"name": "grasp-geometry", "path": str(frozen_skill_md), "enabled": True},
                # Unrelated bundled skill must be disabled
                {"name": "bundled-evil", "path": "/usr/share/codex/skills/bundled-evil/SKILL.md", "enabled": True},
                # Excluded sibling file under the same frozen skill dir must NOT be implicitly whitelisted
                {"name": "leaked-contact-ref", "path": str(frozen_filtered_ref), "enabled": True},
            ]

            class _FakeClient:
                def _request_raw(self, method, params):
                    if method == "skills/list":
                        return {"data": [{"skills": [dict(s) for s in skills_state], "errors": []}]}
                    if method == "skills/config/write":
                        disabled_paths.append(params["path"])
                        for s in skills_state:
                            if s["path"] == params["path"]:
                                s["enabled"] = params["enabled"]
                        return {}
                    raise AssertionError(method)

            fake_codex = SimpleNamespace(_client=_FakeClient())
            disable_native_skills(
                fake_codex,
                str(scratch),
                codex_home,
                allowed_skill_root=mount_root,
                expected_skill_names=("grasp-geometry",),
            )
            self.assertEqual(
                disabled_paths,
                ["/usr/share/codex/skills/bundled-evil/SKILL.md", str(frozen_filtered_ref)],
            )
            self.assertTrue(skills_state[0]["enabled"])
            self.assertFalse(skills_state[1]["enabled"])
            self.assertFalse(skills_state[2]["enabled"])


if __name__ == "__main__":
    unittest.main()
