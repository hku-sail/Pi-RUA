"""Tests for Stage 4 (C3) synchronous isolated visual grounding sub-loop (`ground_target`)."""

from __future__ import annotations

import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from PIL import Image
from pydantic import ValidationError

from pi_rua.core.resolver import resolve_harness, validate_environment
from pi_rua.core.spec import EffectiveCapabilities
from pi_rua.embodied.perception.grounding_subloop import (
    GroundingRuntimeConfig,
    GroundTargetToolConfig,
    run_grounding_subloop,
)
from pi_rua.embodied.perception.provider import SceneTools, tool_specs
from pi_rua.embodied.registry import default_tool_config_registry
from pi_rua.runtime.artifacts.assets import freeze_assets, load_and_verify_bundle
from pi_rua.runtime.artifacts.store import ArtifactStore
from pi_rua.runtime.provider.contracts import ModelResponse

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())


def _png_bytes(color: tuple[int, int, int], size: tuple[int, int] = (160, 160)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _look_at_world_from_optical(eye: list[float], target: list[float]) -> list[list[float]]:
    eye_v = np.asarray(eye, dtype=np.float64)
    tgt_v = np.asarray(target, dtype=np.float64)
    z_axis = tgt_v - eye_v
    z_axis = z_axis / np.linalg.norm(z_axis)
    world_up = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    x_axis = np.cross(z_axis, world_up)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, 0] = x_axis
    mat[:3, 1] = y_axis
    mat[:3, 2] = z_axis
    mat[:3, 3] = eye_v
    return mat.tolist()


class _FakeEnv:
    def __init__(self, manifest: dict):
        self._manifest = manifest

    def snapshot(self, snapshot_id: str) -> dict:
        if snapshot_id != self._manifest["snapshot_id"]:
            raise ValueError(f"Unknown snapshot {snapshot_id}")
        return self._manifest

    def record(self, step: int = -1) -> dict:
        return self._manifest


class _FakeMirror:
    def __init__(self, store: ArtifactStore):
        self.store = store

    def mirror_ref(self, ref: dict) -> dict:
        return ref

    def local_path(self, ref: dict) -> Path:
        return self.store.local_path(ref["artifact_id"])


def _make_episode(tmp_dir: Path) -> tuple[SimpleNamespace, list[float]]:
    store = ArtifactStore(tmp_dir)
    target_world = [0.1, 0.0, 0.8]
    ref_a = store.put_bytes(_png_bytes((220, 60, 60)), "image/png")
    ref_b = store.put_bytes(_png_bytes((60, 180, 90)), "image/png")
    store.local_path(ref_a["artifact_id"])
    store.local_path(ref_b["artifact_id"])
    K = [[160.0, 0.0, 80.0], [0.0, 160.0, 80.0], [0.0, 0.0, 1.0]]
    T_a = _look_at_world_from_optical([0.1, -0.6, 1.1], target_world)
    T_b = _look_at_world_from_optical([0.6, 0.0, 1.1], target_world)

    manifest = {
        "snapshot_id": "snap_0001",
        "state_version": 7,
        "captured_at": 1000.0,
        "state": {"kind": "simulation", "native_steps": 7, "ended": False},
        "cameras": {
            "agentview": {
                "rgb": ref_a,
                "image_size": [160, 160],
                "intrinsic_K": K,
                "T_world_from_optical": T_a,
            },
            "wrist": {
                "rgb": ref_b,
                "image_size": [160, 160],
                "intrinsic_K": K,
                "T_world_from_optical": T_b,
            },
        },
    }
    env = _FakeEnv(manifest)
    description = SimpleNamespace(
        protocol_version="sim-1",
        environment=SimpleNamespace(
            name="fake_env",
            cameras=(
                SimpleNamespace(name="agentview", has_depth=False, has_calibration=True),
                SimpleNamespace(name="wrist", has_depth=False, has_calibration=True),
            ),
            arms=(),
            metadata={},
        ),
    )
    ep = SimpleNamespace(
        env=env,
        artifacts=store,
        artifact_mirror=_FakeMirror(store),
        description=description,
        latest_snapshot=manifest,
        state=SimpleNamespace(state_version=7),
        resolve_snapshot_id=lambda tok: "snap_0001" if tok in ("s1", "snap_0001") else tok,
    )
    return ep, target_world


class _ScriptedClient:
    """Deterministic fake ModelClient for unit-testing multi-turn sub-loops."""

    def __init__(self, responses: list[tuple[int, dict | bytes]], *, attempt_usages: list[list[dict]] | None = None):
        self._responses = list(responses)
        self._attempt_usages = list(attempt_usages) if attempt_usages is not None else []
        self.calls: list[dict] = []
        self.headers_seen: list[dict] = []
        self.closed = False

    def request(self, body: dict, *, headers: dict, request_path: str | None = None, attempts=None):
        self.calls.append(json.loads(json.dumps(body)))
        self.headers_seen.append(dict(headers))
        if attempts is not None and self._attempt_usages:
            attempts.extend(self._attempt_usages.pop(0))
        status, payload = self._responses.pop(0)
        raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        return ModelResponse(status, {}, raw, ())

    def close(self) -> None:
        self.closed = True


def _has_forbidden_schema_keys(node) -> bool:
    if isinstance(node, dict):
        if any(k in node for k in ("anyOf", "oneOf", "$defs", "$ref")):
            return True
        return any(_has_forbidden_schema_keys(v) for v in node.values())
    if isinstance(node, list):
        return any(_has_forbidden_schema_keys(v) for v in node)
    return False


class GroundTargetSubloopTests(unittest.TestCase):
    def test_schema_flat_and_config_validation(self):
        specs = tool_specs(
            ["agentview", "wrist"],
            segmentation_enabled=False,
            depth_cameras=[],
            calibrated_cameras=["agentview", "wrist"],
            crop_zoom_enabled=True,
            allowed_locate_methods=["triangulate", "epipolar", "project"],
            ground_target_enabled=True,
        )
        gt = next(s for s in specs if s.name == "ground_target")
        self.assertFalse(_has_forbidden_schema_keys(gt.input_schema))
        self.assertEqual(gt.input_schema.get("additionalProperties"), False)
        self.assertEqual(gt.input_schema.get("required"), ["target_description"])

        with self.assertRaises(ValidationError):
            gt.args_model.model_validate({"target_description": "mug", "max_turns": True})

        cfg_default = GroundTargetToolConfig()
        self.assertEqual(cfg_default.model_dump(), False)
        cfg_custom = GroundTargetToolConfig(enabled=True, max_turns=4, reasoning_effort="medium")
        self.assertEqual(
            cfg_custom.model_dump(),
            {"enabled": True, "reasoning_effort": "medium", "max_turns": 4},
        )

    def test_harness_resolve_freeze_and_env_validation(self):
        base_doc = yaml.safe_load((REPO_ROOT / "configs/protocols/direct_rgb_compact_v2.yaml").read_text())
        libero_bm = yaml.safe_load((REPO_ROOT / "configs/benchmarks/libero.yaml").read_text())
        reg = default_tool_config_registry()
        resolved_off = resolve_harness(base_doc, benchmark=libero_bm, tool_registry=reg)
        self.assertFalse(resolved_off.mcp_tools.is_enabled("ground_target"))
        self.assertNotIn("ground_target", resolved_off.mcp_tools.model_dump())

        on_doc = json.loads(json.dumps(base_doc))
        on_doc.setdefault("mcp_tools", {})["ground_target"] = {"enabled": True, "max_turns": 5}
        resolved_on = resolve_harness(on_doc, benchmark=libero_bm, tool_registry=reg)
        self.assertTrue(resolved_on.mcp_tools.is_enabled("ground_target"))
        self.assertIn("ground_target", resolved_on.mcp_tools.enabled_tool_names())
        self.assertEqual(resolved_on.mcp_tools.config_for("ground_target").max_turns, 5)

        uncalibrated = EffectiveCapabilities(
            cameras=("agentview",),
            calibrated_cameras=(),
            arm_count=1,
            has_calibration=False,
        )
        with self.assertRaises(ValueError):
            validate_environment(resolved_on, uncalibrated)

        with tempfile.TemporaryDirectory() as td:
            bundle = freeze_assets(resolved_on, workspace_root=REPO_ROOT, run_dir=Path(td))
            loaded = load_and_verify_bundle(Path(td) / "resolved_harness.json", tool_registry=reg)
            self.assertEqual(loaded.harness_sha256, bundle.harness_sha256)
            self.assertTrue(loaded.resolved.mcp_tools.is_enabled("ground_target"))
            self.assertEqual(loaded.resolved.mcp_tools.config_for("ground_target").max_turns, 5)

    def test_multi_turn_subloop_auto_project_and_audit_persistence(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ep, target_world = _make_episode(tmp)

            fake_client = _ScriptedClient(
                [
                    # Turn 1: child calls crop_zoom + locate(triangulate)
                    (
                        200,
                        {
                            "status": "completed",
                            "usage": {
                                "input_tokens": 5000,
                                "input_tokens_details": {"cached_tokens": 0},
                                "output_tokens": 220,
                            },
                            "output": [
                                {"type": "reasoning", "id": "rs_1", "summary": []},
                                {
                                    "type": "function_call",
                                    "call_id": "call_cz",
                                    "name": "crop_zoom",
                                    "arguments": json.dumps(
                                        {"camera": "agentview", "box_xyxy": [40, 40, 120, 120], "draw_grid": True}
                                    ),
                                },
                                {
                                    "type": "function_call",
                                    "call_id": "call_tri",
                                    "name": "locate",
                                    "arguments": json.dumps(
                                        {
                                            "method": "triangulate",
                                            "observations": [
                                                {"camera": "agentview", "pixel": [80, 80]},
                                                {"camera": "wrist", "pixel": [80, 80]},
                                            ],
                                        }
                                    ),
                                },
                            ],
                        },
                    ),
                    # Turn 2: child returns final structured JSON (without calling project itself)
                    (
                        200,
                        {
                            "status": "completed",
                            "usage": {
                                "input_tokens": 6800,
                                "input_tokens_details": {"cached_tokens": 4900},
                                "output_tokens": 110,
                            },
                            "output": [
                                {
                                    "type": "message",
                                    "role": "assistant",
                                    "content": [
                                        {
                                            "type": "output_text",
                                            "text": json.dumps(
                                                {
                                                    "status": "ok",
                                                    "point_3d": target_world,
                                                    "confidence": "high",
                                                    "reprojection_error_px": 0.2,
                                                    "ray_angle_deg": 75.0,
                                                    "notes": "Centered on red mug rim.",
                                                }
                                            ),
                                        }
                                    ],
                                }
                            ],
                        },
                    ),
                ]
            )

            runtime = GroundingRuntimeConfig(
                model="deepseek-flash",
                api_key="sk-secret-do-not-leak",
                reasoning_effort="high",
                session_dir=tmp,
                client_factory=lambda: fake_client,
            )
            cfg = GroundTargetToolConfig(enabled=True, max_turns=6, return_project_views=2)
            out = run_grounding_subloop(
                ep,
                target_description="red mug rim center",
                snapshot_id="s1",
                anchor_hint="center of table",
                config=cfg,
                runtime=runtime,
                allowed_locate_methods=("triangulate", "epipolar", "project"),
            )

            self.assertTrue(out.success)
            self.assertEqual(out.extra["status"], "ok")
            self.assertEqual(out.extra["snapshot_id"], "snap_0001")
            self.assertEqual(out.extra["image_state_version"], 7)
            self.assertEqual(out.extra["point_3d"], [0.1, 0.0, 0.8])
            self.assertTrue(out.extra["verified_by_project"])
            self.assertEqual(out.extra["confidence"], "high")
            self.assertEqual(out.extra["subloop_turns"], 2)
            self.assertEqual(out.extra["camera_pixels"]["agentview"], [80, 80])
            self.assertEqual(out.extra["camera_pixels"]["wrist"], [80, 80])
            self.assertTrue(all(type(v) is int for v in out.extra["camera_pixels"]["agentview"]))
            self.assertTrue(all(type(v) is int for v in out.extra["camera_pixels"]["wrist"]))
            self.assertEqual([img.name for img in out.images], ["ground_target_agentview", "ground_target_wrist"])

            # Verify child tools strictly excluded motion tools and preserved reasoning on turn 2.
            declared_child_tools = {t["name"] for t in fake_client.calls[0]["tools"]}
            self.assertEqual(declared_child_tools, {"crop_zoom", "locate"})
            self.assertEqual(fake_client.calls[0]["reasoning"], {"effort": "high"})
            turn2_types = [item.get("type") for item in fake_client.calls[1]["input"]]
            self.assertIn("reasoning", turn2_types)
            self.assertEqual(turn2_types.count("function_call_output"), 2)

            # Verify transparent audit file matches score_dev30.py contract & never leaks api_key.
            sub_files = list((tmp / "artifacts" / "subagents").glob("ground_target_*.json"))
            self.assertEqual(len(sub_files), 1)
            raw_text = sub_files[0].read_text(encoding="utf-8")
            self.assertNotIn("sk-secret-do-not-leak", raw_text)
            audit = json.loads(raw_text)
            self.assertEqual(audit["usage_summary"]["input_tokens"], 11800)
            self.assertEqual(audit["usage_summary"]["cached_tokens"], 4900)
            self.assertEqual(audit["usage_summary"]["output_tokens"], 330)
            self.assertEqual(audit["usage_summary"]["exchanges"], 2)

    def test_forbidden_tool_error_recovery_and_fallback_on_max_turns(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ep, target_world = _make_episode(tmp)

            fake_client = _ScriptedClient(
                [
                    # Turn 1: child hallucinates forbidden `move` + valid triangulate
                    (
                        200,
                        {
                            "status": "completed",
                            "usage": {"input_tokens": 4000, "output_tokens": 100},
                            "output": [
                                {
                                    "type": "function_call",
                                    "call_id": "call_bad",
                                    "name": "move",
                                    "arguments": '{"position": [0, 0, 1]}',
                                },
                                {
                                    "type": "function_call",
                                    "call_id": "call_tri",
                                    "name": "locate",
                                    "arguments": json.dumps(
                                        {
                                            "method": "triangulate",
                                            "observations": [
                                                {"camera": "agentview", "pixel": [80, 80]},
                                                {"camera": "wrist", "pixel": [80, 80]},
                                            ],
                                        }
                                    ),
                                },
                            ],
                        },
                    ),
                    # Turn 2 (final): child outputs non-JSON prose -> fallback to verified triangulate!
                    (
                        200,
                        {
                            "status": "completed",
                            "usage": {"input_tokens": 4500, "output_tokens": 50},
                            "output": [
                                {
                                    "type": "message",
                                    "role": "assistant",
                                    "content": [{"type": "output_text", "text": "Sorry, out of turns!"}],
                                }
                            ],
                        },
                    ),
                ]
            )

            runtime = GroundingRuntimeConfig(
                model="deepseek-flash",
                session_dir=tmp,
                client_factory=lambda: fake_client,
            )
            out = run_grounding_subloop(
                ep,
                target_description="target block",
                config=GroundTargetToolConfig(enabled=True, max_turns=2),
                runtime=runtime,
            )
            self.assertTrue(out.success)
            self.assertEqual(out.extra["status"], "ok")
            self.assertEqual(out.extra["confidence"], "medium")
            self.assertTrue(out.extra["verified_by_project"])
            for got, exp in zip(out.extra["point_3d"], target_world, strict=True):
                self.assertAlmostEqual(got, exp, places=3)
            # Final turn forced tool_choice="none"
            self.assertEqual(fake_client.calls[1]["tool_choice"], "none")
            # Forbidden move returned structured error in tool_trace
            audit = json.loads(next((tmp / "artifacts" / "subagents").glob("*.json")).read_text())
            self.assertFalse(audit["tool_trace"][0]["ok"])

    def test_out_of_bounds_point_downgrades_confidence_and_provider_error_degrades_gracefully(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ep, _ = _make_episode(tmp)

            # 1. Out-of-bounds hallucinated 3D point -> confidence downgraded to low
            oob_client = _ScriptedClient(
                [
                    (
                        200,
                        {
                            "status": "completed",
                            "usage": {"input_tokens": 3000, "output_tokens": 80},
                            "output": [
                                {
                                    "type": "message",
                                    "role": "assistant",
                                    "content": [
                                        {
                                            "type": "output_text",
                                            "text": json.dumps(
                                                {
                                                    "status": "ok",
                                                    "point_3d": [50.0, 50.0, -10.0],
                                                    "confidence": "high",
                                                    "notes": "Guess.",
                                                }
                                            ),
                                        }
                                    ],
                                }
                            ],
                        },
                    )
                ]
            )
            out_oob = run_grounding_subloop(
                ep,
                target_description="phantom object",
                config=GroundTargetToolConfig(enabled=True),
                runtime=GroundingRuntimeConfig(model="deepseek-flash", session_dir=tmp, client_factory=lambda: oob_client),
            )
            self.assertTrue(out_oob.success)
            self.assertFalse(out_oob.extra["verified_by_project"])
            self.assertEqual(out_oob.extra["confidence"], "low")
            self.assertIn("outside all camera views", out_oob.extra["notes"])

            # 2. HTTP 500 error -> graceful ToolOutput(success=False) + audit persisted + API key redacted
            err_client = _ScriptedClient([(500, {"error": "boom sk-secret-xyz"})])
            out_err = run_grounding_subloop(
                ep,
                target_description="mug",
                config=GroundTargetToolConfig(enabled=True),
                runtime=GroundingRuntimeConfig(
                    model="deepseek-flash",
                    api_key="sk-secret-xyz",
                    session_dir=tmp,
                    client_factory=lambda: err_client,
                ),
            )
            self.assertFalse(out_err.success)
            self.assertTrue(out_err.extra["no_execution"])
            self.assertNotIn("sk-secret-xyz", out_err.error or "")

    def test_scene_tools_exposes_ground_target_and_prompt_contribution_only_when_enabled(self):
        with tempfile.TemporaryDirectory() as td:
            ep, _ = _make_episode(Path(td))
            try:
                scene_off = SceneTools(ep, ground_target_config=GroundTargetToolConfig(enabled=False))
                self.assertNotIn("ground_target", [t.name for t in scene_off.get_tools()])
                self.assertNotIn("ground_target", scene_off.prompt_contributions[0].system)

                scene_on = SceneTools(ep, ground_target_config=GroundTargetToolConfig(enabled=True))
                self.assertIn("ground_target", [t.name for t in scene_on.get_tools()])
                self.assertIn("ground_target", scene_on.prompt_contributions[0].system)
            finally:
                ep.artifacts.close()

    def test_incomplete_and_http200_failed_responses_fail_cleanly_with_full_usage_and_turns(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ep, _ = _make_episode(tmp)

            # 1. Turn 1 succeeds, Turn 2 hits HTTP 200 SSE response.incomplete with retry attempt usage
            sse_incomplete = (
                b"event: response.incomplete\n"
                b'data: {"type":"response.incomplete","response":{"status":"incomplete",'
                b'"incomplete_details":{"reason":"max_output_tokens"},'
                b'"usage":{"input_tokens":7000,"input_tokens_details":{"cached_tokens":4000},"output_tokens":16384},'
                b'"output":[{"type":"function_call","call_id":"trunc","name":"crop_zoom","arguments":"{"}]}}\n\n'
                b"data: [DONE]\n\n"
            )
            client_inc = _ScriptedClient(
                [
                    (
                        200,
                        {
                            "status": "completed",
                            "usage": {"input_tokens": 5000, "output_tokens": 200},
                            "output": [
                                {
                                    "type": "function_call",
                                    "call_id": "c1",
                                    "name": "crop_zoom",
                                    "arguments": json.dumps(
                                        {"snapshot_id": None, "camera": "agentview", "box_xyxy": [20, 20, 100, 100]}
                                    ),
                                }
                            ],
                        },
                    ),
                    (200, sse_incomplete),
                ],
                attempt_usages=[
                    [{"attempt": 1, "raw_usage": {"input_tokens": 5000, "output_tokens": 200}}],
                    [
                        {"attempt": 1, "raw_usage": {"input_tokens": 7000, "input_tokens_details": {"cached_tokens": 4000}, "output_tokens": 1000}},
                        {"attempt": 2, "raw_usage": {"input_tokens": 7000, "input_tokens_details": {"cached_tokens": 4000}, "output_tokens": 16384}},
                    ],
                ],
            )
            out_inc = run_grounding_subloop(
                ep,
                target_description="mug",
                config=GroundTargetToolConfig(enabled=True, max_turns=4),
                runtime=GroundingRuntimeConfig(model="deepseek-flash", session_dir=tmp, client_factory=lambda: client_inc),
            )
            self.assertFalse(out_inc.success)
            self.assertEqual(out_inc.extra["status"], "error")
            self.assertIn("incomplete", out_inc.error or "")

            audits = sorted((tmp / "artifacts" / "subagents").glob("*.json"))
            self.assertEqual(len(audits), 1)
            a1 = json.loads(audits[0].read_text())
            self.assertEqual(a1["turns"], 2)
            self.assertEqual(a1["incomplete_details"], {"reason": "max_output_tokens"})
            # Includes turn 1 + both retry attempts on turn 2!
            self.assertEqual(a1["usage_summary"]["exchanges"], 3)
            self.assertEqual(a1["usage_summary"]["input_tokens"], 5000 + 7000 + 7000)
            self.assertEqual(a1["usage_summary"]["cached_tokens"], 8000)
            self.assertEqual(a1["usage_summary"]["output_tokens"], 200 + 1000 + 16384)
            # Also verify Turn 1 with snapshot_id=None succeeded via fallback to resolved_sid
            self.assertTrue(a1["tool_trace"][0]["ok"])

            # 2. HTTP 200 SSE response.failed must fail cleanly (not return status="ambiguous")
            sse_failed = (
                b"event: response.failed\n"
                b'data: {"type":"response.failed","response":{"status":"failed",'
                b'"error":{"code":"server_error","message":"upstream overloaded"},'
                b'"usage":{"input_tokens":3000,"output_tokens":10}}}\n\n'
            )
            client_fail = _ScriptedClient([(200, sse_failed)])
            out_fail = run_grounding_subloop(
                ep,
                target_description="mug",
                config=GroundTargetToolConfig(enabled=True),
                runtime=GroundingRuntimeConfig(model="deepseek-flash", session_dir=tmp, client_factory=lambda: client_fail),
            )
            self.assertFalse(out_fail.success)
            self.assertEqual(out_fail.extra["status"], "error")
            self.assertIn("upstream overloaded", out_fail.error or "")

    def test_child_pydantic_validation_blocks_kwarg_injection_and_oob_project_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ep, _ = _make_episode(tmp)

            fake_client = _ScriptedClient(
                [
                    # Turn 1: child tries kwarg injection (target_size=99999), bool draw_grid string,
                    # and out-of-bounds project guess.
                    (
                        200,
                        {
                            "status": "completed",
                            "usage": {"input_tokens": 4000, "output_tokens": 120},
                            "output": [
                                {
                                    "type": "function_call",
                                    "call_id": "c_inject",
                                    "name": "crop_zoom",
                                    "arguments": json.dumps(
                                        {
                                            "camera": "agentview",
                                            "box_xyxy": [10, 10, 60, 60],
                                            "target_size": 99999,
                                        }
                                    ),
                                },
                                {
                                    "type": "function_call",
                                    "call_id": "c_oob_proj",
                                    "name": "locate",
                                    "arguments": json.dumps(
                                        {
                                            "method": "project",
                                            "points_xyz": [[50.0, 50.0, -10.0]],
                                        }
                                    ),
                                },
                            ],
                        },
                    ),
                    # Turn 2 (final): malformed output -> must NOT promote out-of-bounds project point to status="ok"
                    (
                        200,
                        {
                            "status": "completed",
                            "usage": {"input_tokens": 4200, "output_tokens": 40},
                            "output": [
                                {
                                    "type": "message",
                                    "role": "assistant",
                                    "content": [{"type": "output_text", "text": "not json"}],
                                }
                            ],
                        },
                    ),
                ]
            )
            out = run_grounding_subloop(
                ep,
                target_description="mug",
                config=GroundTargetToolConfig(enabled=True, max_turns=2),
                runtime=GroundingRuntimeConfig(model="deepseek-flash", session_dir=tmp, client_factory=lambda: fake_client),
            )
            self.assertTrue(out.success)
            self.assertEqual(out.extra["status"], "ambiguous")
            self.assertIsNone(out.extra["point_3d"])
            audit = json.loads(next((tmp / "artifacts" / "subagents").glob("*.json")).read_text())
            # Injected extra arg rejected by Pydantic extra="forbid"
            self.assertFalse(audit["tool_trace"][0]["ok"])
            # Valid project succeeded, but was out-of-bounds so not promoted as fallback
            self.assertTrue(audit["tool_trace"][1]["ok"])

    def test_non_responses_profile_rejected_at_startup(self):
        from pi_rua.runtime.provider.registry import validate_provider_profile

        with self.assertRaises(ValueError):
            validate_provider_profile("passthrough.messages", client_protocol="responses")
        # passthrough.responses passes
        validate_provider_profile("passthrough.responses", client_protocol="responses")

    def test_parameterized_client_factory_receives_api_key_and_optional_transport_kwargs(self):
        from unittest.mock import patch

        from pi_rua.runtime.provider.subloop_client import (
            SubloopTurnRequest,
            SubloopTurnResponse,
            create_runtime_subloop_client,
        )

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ep, target_world = _make_episode(tmp)
            final_json = json.dumps(
                {"status": "ok", "point_3d": target_world, "confidence": "high", "notes": "ok"}
            )
            captured_kwargs: list[dict] = []

            class _FakeSubloopClient:
                def __init__(self) -> None:
                    self.closed = False

                def complete_turn(self, _req: SubloopTurnRequest) -> SubloopTurnResponse:
                    return SubloopTurnResponse(
                        response_id="resp_1",
                        output_items=(),
                        tool_calls=(),
                        assistant_text=final_json,
                        usage={"input_tokens": 100, "output_tokens": 20, "exchanges": 1},
                    )

                def close(self) -> None:
                    self.closed = True

            shared_client = _FakeSubloopClient()
            sentinel_tracer = object()

            def _param_factory(
                *,
                provider: str,
                model: str,
                base_url: str | None,
                api_key: str | None,
                timeout_s: float,
                reasoning_effort: str | None,
                image_format: str | None,
                max_retries: int,
                retry_backoff_initial_s: float,
                tracer: object,
            ):
                captured_kwargs.append(
                    {
                        "provider": provider,
                        "model": model,
                        "base_url": base_url,
                        "api_key": api_key,
                        "timeout_s": timeout_s,
                        "reasoning_effort": reasoning_effort,
                        "image_format": image_format,
                        "max_retries": max_retries,
                        "retry_backoff_initial_s": retry_backoff_initial_s,
                        "tracer": tracer,
                    }
                )
                return shared_client

            runtime = GroundingRuntimeConfig(
                model="deepseek-flash",
                base_url="https://api.example.invalid/v1",
                api_key="sk-param-secret",
                adapter_profile="passthrough.responses",
                reasoning_effort="medium",
                image_format="jpeg",
                request_timeout_s=45.0,
                max_retries=4,
                retry_backoff_initial_s=1.5,
                session_dir=tmp,
                tracer=sentinel_tracer,
                client_factory=_param_factory,
            )
            out = run_grounding_subloop(
                ep,
                target_description="red mug",
                config=GroundTargetToolConfig(enabled=True, max_turns=2),
                runtime=runtime,
            )
            self.assertTrue(out.success)
            self.assertEqual(len(captured_kwargs), 1)
            self.assertEqual(captured_kwargs[0]["api_key"], "sk-param-secret")
            self.assertEqual(captured_kwargs[0]["image_format"], "jpeg")
            self.assertEqual(captured_kwargs[0]["max_retries"], 4)
            self.assertEqual(captured_kwargs[0]["retry_backoff_initial_s"], 1.5)
            self.assertIs(captured_kwargs[0]["tracer"], sentinel_tracer)
            # Custom factory retains ownership so shared/cached clients are not prematurely closed.
            self.assertFalse(shared_client.closed)

            # Direct `create_runtime_subloop_client` as factory receives api_key and IS closed in finally.
            ephemeral_transport = _ScriptedClient(
                [
                    (
                        200,
                        {
                            "status": "completed",
                            "usage": {"input_tokens": 50, "output_tokens": 10},
                            "output": [
                                {
                                    "type": "message",
                                    "role": "assistant",
                                    "content": [{"type": "output_text", "text": final_json}],
                                }
                            ],
                        },
                    )
                ]
            )
            with patch(
                "pi_rua.runtime.provider.subloop_client.ModelClient",
                return_value=ephemeral_transport,
            ):
                out_ephemeral = run_grounding_subloop(
                    ep,
                    target_description="red mug",
                    config=GroundTargetToolConfig(enabled=True, max_turns=2),
                    runtime=GroundingRuntimeConfig(
                        model="deepseek-flash",
                        base_url="https://api.example.invalid/v1",
                        api_key="sk-ephemeral-key",
                        session_dir=tmp,
                        client_factory=create_runtime_subloop_client,
                    ),
                )
            self.assertTrue(out_ephemeral.success)
            self.assertEqual(
                ephemeral_transport.headers_seen[0].get("Authorization"),
                "Bearer sk-ephemeral-key",
            )
            self.assertTrue(ephemeral_transport.closed)

    def test_gripper_subloop_client_factory_caches_and_reuses_client_across_calls(self):
        from unittest.mock import patch

        from pi_rua.envs.adapters.gripper import _build_grounding_runtime

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ep, target_world = _make_episode(tmp)
            final_json = json.dumps(
                {"status": "ok", "point_3d": target_world, "confidence": "high", "notes": "ok"}
            )
            response_payload = {
                "status": "completed",
                "usage": {"input_tokens": 100, "output_tokens": 20},
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": final_json}],
                    }
                ],
            }

            created_transports: list[_ScriptedClient] = []

            def _make_transport(*_args, **_kwargs):
                transport = _ScriptedClient([(200, response_payload), (200, response_payload)])
                created_transports.append(transport)
                return transport

            owned_resources: list[object] = []

            class _FakeSession:
                def __init__(self) -> None:
                    self.args = SimpleNamespace(
                        provider_profile="passthrough.responses",
                        provider_retry_backoff_s=1.25,
                        provider_retries=3,
                        _api_key="sk-session-key",
                        model="deepseek-flash",
                        provider_url="https://api.example.invalid/v1",
                        reasoning_effort="medium",
                        provider_timeout_s=90.0,
                    )
                    self.context = SimpleNamespace(session_dir=tmp, tracer=None)

                def own(self, resource):
                    owned_resources.append(resource)
                    return resource

                def close(self) -> None:
                    for resource in reversed(owned_resources):
                        resource.close()  # type: ignore[attr-defined]

            session = _FakeSession()
            resolved = SimpleNamespace(agent=SimpleNamespace(image_format="png"))
            grounding_runtime = _build_grounding_runtime(session, resolved)
            cfg = GroundTargetToolConfig(enabled=True, max_turns=2)

            with patch("pi_rua.runtime.provider.subloop_client.ModelClient", side_effect=_make_transport):
                out1 = run_grounding_subloop(
                    ep,
                    target_description="first target",
                    config=cfg,
                    runtime=grounding_runtime,
                )
                out2 = run_grounding_subloop(
                    ep,
                    target_description="second target",
                    config=cfg,
                    runtime=grounding_runtime,
                )

                self.assertTrue(out1.success)
                self.assertTrue(out2.success)
                # Same key -> created & owned ONCE, reused across both ground_target calls!
                self.assertEqual(len(created_transports), 1)
                self.assertEqual(len(owned_resources), 1)
                self.assertFalse(created_transports[0].closed)
                self.assertEqual(len(created_transports[0].calls), 2)
                self.assertEqual(
                    created_transports[0].headers_seen[0].get("Authorization"),
                    "Bearer sk-session-key",
                )

                # Distinct reasoning_effort gets its own cached client owned once.
                out3 = run_grounding_subloop(
                    ep,
                    target_description="third target",
                    config=GroundTargetToolConfig(enabled=True, max_turns=2, reasoning_effort="high"),
                    runtime=grounding_runtime,
                )
                self.assertTrue(out3.success)
                self.assertEqual(len(created_transports), 2)
                self.assertEqual(len(owned_resources), 2)

            # Closing the session closes all cached subloop clients cleanly.
            session.close()
            self.assertTrue(all(t.closed for t in created_transports))


if __name__ == "__main__":
    unittest.main()
