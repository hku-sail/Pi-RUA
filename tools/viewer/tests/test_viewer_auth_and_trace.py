"""Unified Viewer tests: entry-key/cookie auth, non-loopback guard, pure-Python Trace Viewer API, Range media, stereo/3D/locate/wire, and ATIF/Parquet stores."""

from __future__ import annotations

import asyncio
import gzip
import io
import json
import os
import stat
import tempfile
import threading
import unittest
from pathlib import Path

from exp_runner.utils import batch_id
from fastapi.testclient import TestClient
from PIL import Image
from viewer.auth import (
    COOKIE_NAME,
    PLAIN_COOKIE_NAME,
    AuthConfig,
    ViewerAuthMiddleware,
    _ensure_secret_file,
    load_or_create_auth_config,
    validate_host_auth_policy,
)
from viewer.media import safe_json_dumps
from viewer.server import create_app
from viewer.trace_api import _safe_download_filename, load_contained_registered_paths
from viewer.trace_data import build_workdir_episode_detail


def _write_png(path: Path, color: tuple[int, int, int] = (30, 120, 210)) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=color).save(buf, format="PNG")
    raw = buf.getvalue()
    path.write_bytes(raw)
    return raw


def _make_mock_run(
    root: Path,
    name: str,
    *,
    task: str = "libero-spatial-0",
    with_rich_trace: bool = False,
) -> Path:
    run = root / name
    ep_id = f"{task}_repeat00"
    att = run / "episodes" / ep_id / "attempt_001"
    sess = att / "artifacts" / "runs" / "session_001"
    sess.mkdir(parents=True)

    (run / "experiment.json").write_text(
        json.dumps(
            {
                "name": name,
                "benchmark": "libero",
                "protocol": "direct_rgb_compact_v3",
                "model": {"model": "deepseek-v41-flash"},
            }
        ),
        encoding="utf-8",
    )
    (run / "manifest.json").write_text(
        json.dumps(
            {
                "benchmark": "libero",
                "model": {"model": "deepseek-v41-flash"},
                "baseline": {"name": "direct_rgb_compact_v3"},
                "tasks": [{"id": task, "max_steps": 120}],
                "jobs": [{"id": ep_id, "task": task, "repeat": 0, "seed": 0}],
            }
        ),
        encoding="utf-8",
    )
    (run / "exit_codes.json").write_text(json.dumps({"worker_0": 0}), encoding="utf-8")
    (att / "status.json").write_text(
        json.dumps(
            {
                "archived": True,
                "state": "completed",
                "classification": "success",
                "elapsed_s": 12.5,
                "native_result": {"accepted": True, "task_success": True},
            }
        ),
        encoding="utf-8",
    )
    (sess / "native_outcome.json").write_text(
        json.dumps({"task_success": True, "native_steps": 35, "native_outcome": "success"}),
        encoding="utf-8",
    )
    (sess / "result.json").write_text(
        json.dumps({"task": task, "success": True, "task_success": True, "accepted": True, "completed": True, "steps": 35, "actions": 4}),
        encoding="utf-8",
    )

    events = [{"step": 0, "action": "observe"}]
    if with_rich_trace:
        ext_img = sess / "environment" / "artifacts" / "images" / "ext_001.png"
        wrist_img = sess / "environment" / "artifacts" / "images" / "wrist_001.png"
        _write_png(ext_img, (10, 200, 30))
        _write_png(wrist_img, (200, 30, 10))
        vid = sess / "environment" / "native" / "recording.mp4"
        vid.parent.mkdir(parents=True, exist_ok=True)
        vid.write_bytes(b"0123456789" * 10)

        events = [
            {
                "type": "ToolCall",
                "tool_name": "capture_scene",
                "timestamp": 100.0,
                "event_seq": 1,
            },
            {
                "type": "ToolResult",
                "tool_name": "locate",
                "timestamp": 101.0,
                "event_seq": 2,
                "images": [
                    {"name": "agentview", "path": "environment/artifacts/images/ext_001.png"},
                    {"name": "robot0_eye_in_hand", "path": "environment/artifacts/images/wrist_001.png"},
                ],
                "output": {
                    "snapshot_id": "snap_001",
                    "method": "triangulate",
                    "coordinate_order": "row_col",
                    "observations": [{"camera": "agentview", "pixel": [12, 18]}],
                    "geometry": {"valid": True, "world_point": [0.1, 0.2, 0.3]},
                    "camera_calibration": {
                        "agentview": {"image_size": [32, 32]},
                        "robot0_eye_in_hand": {"image_size": [32, 32]},
                    },
                    "state": {
                        "native_steps": 5,
                        "arms": {"arm": {"control_pose": {"position": [0.1, 0.0, 0.5], "quaternion": [0, 0, 0, 1]}, "gripper": 0.04}},
                    },
                },
            },
            {
                "type": "ToolResult",
                "tool_name": "move",
                "timestamp": 102.0,
                "event_seq": 3,
                "images": [
                    {"name": "agentview", "path": "environment/artifacts/images/ext_001.png"},
                    {"name": "robot0_eye_in_hand", "path": "environment/artifacts/images/wrist_001.png"},
                ],
                "output": {
                    "snapshot_id": "snap_002",
                    "state": {
                        "native_steps": 35,
                        "ended": True,
                        "arms": {"arm": {"control_pose": {"position": [0.2, 0.1, 0.4], "quaternion": [0, 0, 0, 1]}, "gripper": 0.01}},
                    },
                    "feedback": {
                        "action": "move",
                        "steps_executed": 30,
                        "pose_reached": True,
                        "arms": {
                            "arm": {
                                "target_position": [0.2, 0.1, 0.4],
                                "actual_position": [0.2, 0.1, 0.4],
                                "position_error_m": 0.002,
                                "pose_reached": True,
                            }
                        },
                    },
                },
            },
        ]

        ex1 = sess / "codex_responses" / "exchange_0001"
        ex1.mkdir(parents=True, exist_ok=True)
        req_payload = {
            "model": "deepseek-v41-flash",
            "instructions": "Move carefully.",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Look at scene."},
                        {"type": "input_image", "image_url": {"$pi_rua_image": "environment/artifacts/images/ext_001.png"}},
                    ],
                }
            ],
        }
        resp_payload = {
            "id": "resp_1",
            "status": "completed",
            "output": [
                {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Plan move."}]},
                {"type": "function_call", "call_id": "call_1", "name": "move", "arguments": '{"position":[0.2,0.1,0.4]}'},
            ],
            "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
        }
        (ex1 / "request.provider.json.gz").write_bytes(gzip.compress(json.dumps(req_payload).encode("utf-8")))
        (ex1 / "request.codex.json.gz").write_bytes(gzip.compress(json.dumps(req_payload).encode("utf-8")))
        (ex1 / "response.body.gz").write_bytes(gzip.compress(json.dumps(resp_payload).encode("utf-8")))
        (ex1 / "meta.json").write_text(json.dumps({"http_status": 200, "started_at": 100.0}), encoding="utf-8")

    (sess / "trajectory.jsonl").write_text(
        "\n".join(json.dumps(ev) for ev in events) + "\n",
        encoding="utf-8",
    )
    return run


class ViewerAuthAndTraceTests(unittest.TestCase):
    def test_auth_policy_and_secret_files_fail_closed(self) -> None:
        validate_host_auth_policy("127.0.0.1", auth_enabled=False)
        validate_host_auth_policy("::1", auth_enabled=False)
        validate_host_auth_policy("localhost", auth_enabled=False)
        validate_host_auth_policy("0.0.0.0", auth_enabled=True)
        validate_host_auth_policy("::", auth_enabled=True)

        with self.assertRaises(ValueError):
            validate_host_auth_policy("0.0.0.0", auth_enabled=False)
        with self.assertRaises(ValueError):
            validate_host_auth_policy("::", auth_enabled=False)
        with self.assertRaises(ValueError):
            validate_host_auth_policy("10.0.0.5", auth_enabled=False)

        with tempfile.TemporaryDirectory() as tmp:
            auth_dir = Path(tmp) / "secrets"
            cfg = load_or_create_auth_config(auth_dir)
            self.assertGreaterEqual(len(cfg.entry_key), 16)
            self.assertGreaterEqual(len(cfg.cookie_token), 16)
            self.assertEqual(stat.S_IMODE((auth_dir / "entry").stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE((auth_dir / "cookie_token").stat().st_mode), 0o600)

            cfg2 = load_or_create_auth_config(auth_dir)
            self.assertEqual(cfg, cfg2)

            (auth_dir / "cookie_token").write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_or_create_auth_config(auth_dir)

            (auth_dir / "cookie_token").write_text("short", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_or_create_auth_config(auth_dir)

    def test_auth_gate_range_video_and_single_writer_meta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            run_a = _make_mock_run(ws / "work_dirs" / "libero", "exp_auth_test", with_rich_trace=True)
            auth = AuthConfig(
                entry_key="entry_secret_key_for_test_123456",
                cookie_token="cookie_secret_token_for_test_1234567890",
            )
            app = create_app(workspace=ws, enable_trace=True, auth=auth)
            with TestClient(app) as client:
                # 1. Unauthenticated requests rejected with 403
                for path in ("/", "/dashboard", "/trace", "/api/batches", "/api/study"):
                    self.assertEqual(client.get(path).status_code, 403, f"expected 403 for {path}")
                self.assertEqual(
                    client.patch(f"/api/batches/{batch_id(run_a)}/meta", json={"tag": "x"}).status_code,
                    403,
                )
                self.assertEqual(
                    client.patch("/api/trace-runs/exp_auth_test/meta", json={"tag": "x"}).status_code,
                    403,
                )

                # 2. Default legacy_url_auth=False rejects /open/<entry>, serves /login, authenticates via POST /api/auth/session
                self.assertEqual(client.get(f"/open/{auth.entry_key}", follow_redirects=False).status_code, 403)
                self.assertEqual(client.get(f"/open-trace/{auth.entry_key}", follow_redirects=False).status_code, 403)
                login_page = client.get("/login")
                self.assertEqual(login_page.status_code, 200)
                self.assertIn("/static/shared/login.js", login_page.text)
                self.assertEqual(client.post("/api/auth/session", json={"entry_key": "wrong"}).status_code, 403)

                open_dash = client.post("/api/auth/session", json={"entry_key": auth.entry_key})
                self.assertEqual(open_dash.status_code, 200)
                self.assertEqual(open_dash.headers["cache-control"], "no-store")
                self.assertEqual(open_dash.headers["referrer-policy"], "no-referrer")
                set_cookie = open_dash.headers["set-cookie"]
                self.assertIn(f"{PLAIN_COOKIE_NAME}={auth.cookie_token}", set_cookie)
                self.assertIn("HttpOnly", set_cookie)
                self.assertNotIn("Secure", set_cookie)

                # 3. Opt-in legacy_url_auth=True still supports /open/<entry> and /open-trace/<entry>
                legacy_app = create_app(workspace=ws, enable_trace=True, auth=auth, legacy_url_auth=True)
                with TestClient(legacy_app) as legacy_client:
                    leg_dash = legacy_client.get(f"/open/{auth.entry_key}", follow_redirects=False)
                    self.assertEqual(leg_dash.status_code, 303)
                    self.assertEqual(leg_dash.headers["location"], "/dashboard")
                    open_tr = legacy_client.get(
                        f"/open-trace/{auth.entry_key}?episode=ep_demo_1&message=conversation-message-4",
                        follow_redirects=False,
                    )
                    self.assertEqual(open_tr.status_code, 303)
                    self.assertEqual(
                        open_tr.headers["location"],
                        "/trace?tab=conversation&message=conversation-message-4#/episode/ep_demo_1",
                    )
                    open_tr_bad = legacy_client.get(
                        f"/open-trace/{auth.entry_key}?episode=../bad",
                        follow_redirects=False,
                    )
                    self.assertEqual(open_tr_bad.headers["location"], "/trace#/overview")

                headers = {"Cookie": f"{COOKIE_NAME}={auth.cookie_token}"}

                # 4. Authenticated Dashboard + Trace routes served natively in Python
                self.assertEqual(client.get("/dashboard", headers=headers).status_code, 200)
                self.assertEqual(client.get("/trace", headers=headers).status_code, 200)
                self.assertEqual(client.get("/static/trace/app.js", headers=headers).status_code, 200)
                self.assertEqual(client.get("/app.js", headers=headers).status_code, 404)
                self.assertEqual(len(client.get("/api/batches", headers=headers).json()), 1)

                study = client.get("/api/study", headers=headers).json()
                self.assertEqual(study["totals"]["episodes"], 1)
                ep_id = study["episodes"][0]["episode"]

                # 5. Video HTTP Range 206 Partial Content
                vid = client.get(f"/media/{ep_id}/rollout.mp4", headers={**headers, "Range": "bytes=0-9"})
                self.assertEqual(vid.status_code, 206)
                self.assertEqual(vid.headers["content-range"], "bytes 0-9/100")
                self.assertEqual(vid.content, b"0123456789")

                # 6. Non-allowlisted root paths stay 404
                self.assertEqual(client.get("/not_a_real_asset.js", headers=headers).status_code, 404)

                # 7. Single-writer /api/trace-runs/<id>/meta syncs across Dashboard & Trace Viewer
                meta_res = client.patch(
                    "/api/trace-runs/exp_auth_test/meta",
                    headers=headers,
                    json={"tag": "baseline", "note": "Unified writer", "pinned": True},
                )
                self.assertEqual(meta_res.status_code, 200)
                self.assertEqual(meta_res.json()["meta"]["tag"], "baseline")

    def test_python_trace_viewer_watch_mode_rich_episode_and_wire_requests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            run_a = _make_mock_run(ws / "work_dirs" / "libero", "exp_embedded_watch", with_rich_trace=True)
            run_b = _make_mock_run(ws / "work_dirs" / "libero", "exp_second_run", task="libero-spatial-1")

            app = create_app(workspace=ws, enable_trace=True)
            with TestClient(app) as client:
                health = client.get("/api/health").json()
                self.assertTrue(health["ok"])
                self.assertTrue(health["trace"]["enabled"])
                self.assertTrue(health["trace"]["ok"])
                self.assertEqual(health["trace"]["engine"], "python")
                self.assertTrue(health["trace"]["watch_mode"])

                self.assertEqual(client.get("/trace/", follow_redirects=False).status_code, 302)
                self.assertIn("/static/trace/app.js", client.get("/trace").text)
                self.assertEqual(client.get("/static/trace/app.js").status_code, 200)
                self.assertEqual(client.get("/app.js").status_code, 404)
                self.assertEqual(client.get("/static/dashboard-fonts/type.css").status_code, 200)

                trace_runs = client.get("/api/trace-runs").json()
                self.assertTrue(trace_runs["watch_mode"])
                self.assertEqual({r["name"] for r in trace_runs["runs"]}, {run_a.name, run_b.name})

                # Switch selected runs via ?runs=
                study_a = client.get(f"/api/study?runs={run_a.name}").json()
                self.assertEqual(study_a["totals"]["episodes"], 1)
                ep_id = study_a["episodes"][0]["episode"]

                # Episode detail: stereo frames, 3D pose/execution, locate geometry, conversation, wire requests
                ep = client.get(f"/api/episodes/{ep_id}").json()
                self.assertEqual(len(ep["frames"]), 2)
                self.assertIsNotNone(ep["frames"][0]["external_image"])
                self.assertIsNotNone(ep["frames"][0]["wrist_image"])
                self.assertEqual(ep["frames"][0]["locate"]["method"], "triangulate")
                self.assertTrue(ep["frames"][0]["locate"]["geometry"]["valid"])
                self.assertEqual(ep["frames"][1]["execution"]["target_position"], [0.2, 0.1, 0.4])
                self.assertTrue(ep["frames"][1]["execution"]["pose_reached"])
                self.assertGreaterEqual(len(ep["conversation"]["messages"]), 2)
                self.assertTrue(ep["quality"]["has_video"])

                # Wire request list & preview with image URL resolution
                reqs = client.get(f"/api/episodes/{ep_id}/requests").json()
                self.assertIn("wire_0001_effective.json", reqs["files"])
                wire_doc = client.get(f"/api/episodes/{ep_id}/requests/wire_0001_effective.json").json()
                self.assertIn("viewer_note", wire_doc)
                self.assertEqual(wire_doc["input"][0]["content"][1]["image_url"], f"/media/{ep_id}/ext_001.png")

                # Media PNG & artifacts CSV/JSON
                png = client.get(f"/media/{ep_id}/ext_001.png")
                self.assertEqual(png.status_code, 200)
                self.assertTrue(png.content.startswith(b"\x89PNG"))
                csv_res = client.get(f"/api/artifacts/episodes.csv?runs={run_a.name}")
                self.assertEqual(csv_res.status_code, 200)
                self.assertIn("libero-spatial-0", csv_res.text)

                # Metadata edit syncs to both Dashboard and Trace Viewer
                patch = client.patch(
                    f"/api/trace-runs/{run_a.name}/meta",
                    json={"tag": "iter7", "note": "Single writer verified", "pinned": True},
                )
                self.assertEqual(patch.status_code, 200)
                dash_card = next(c for c in client.get("/api/batches").json() if c["name"] == run_a.name)
                self.assertEqual(dash_card["tag"], "iter7")
                trace_row = next(r for r in client.get("/api/trace-runs").json()["runs"] if r["name"] == run_a.name)
                self.assertEqual(trace_row["tag"], "iter7")

                # Dashboard HTML & native ES modules served cleanly
                dash_html = client.get("/")
                self.assertEqual(dash_html.status_code, 200)
                self.assertIn("/static/dashboard/main.js", dash_html.text)
                for mod in ("main.js", "utils.js", "state.js", "charts.js", "monitor.js", "hub_views.js"):
                    self.assertEqual(client.get(f"/static/dashboard/{mod}").status_code, 200)

            ro_app = create_app(workspace=ws, readonly=True, enable_trace=True)
            with TestClient(ro_app) as ro_client:
                res = ro_client.patch(f"/api/trace-runs/{run_a.name}/meta", json={"tag": "blocked"})
                self.assertEqual(res.status_code, 403)

    def test_trace_viewer_atif_store_and_security_guards(self) -> None:
        from traj_store.atif_io import write_atif_directory
        from traj_store.ingest import ingest_session

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_a = _make_mock_run(root, "exp_for_atif", with_rich_trace=True)
            sess_dir = run_a / "episodes" / "libero-spatial-0_repeat00" / "attempt_001" / "artifacts" / "runs" / "session_001"

            # Create an ATIF store from the session and open it directly in Trace Viewer (--trace-only)
            atif_store = root / "atif_store"
            rec = ingest_session(sess_dir)
            write_atif_directory(rec, atif_store)

            app = create_app(atif_store, trace_only=True)
            with TestClient(app) as client:
                self.assertEqual(client.get("/").status_code, 200)
                study = client.get("/api/study").json()
                self.assertEqual(study["format"], "traj_store")
                self.assertEqual(study["totals"]["episodes"], 1)
                ep_id = study["episodes"][0]["episode"]

                detail = client.get(f"/api/episodes/{ep_id}").json()
                self.assertGreaterEqual(len(detail["conversation"]["messages"]), 1)
                self.assertTrue(detail["frames"])

                # Load image blob via /media/<ep>/<blob_id>.png
                img_url = detail["frames"][0]["external_image"]
                img_res = client.get(img_url)
                self.assertEqual(img_res.status_code, 200)
                self.assertTrue(img_res.content.startswith(b"\x89PNG"))

                # Wire request reconstructed from ATIF
                wires = client.get(f"/api/episodes/{ep_id}/requests").json()
                self.assertTrue(wires["files"])
                wire1 = client.get(f"/api/episodes/{ep_id}/requests/{wires['files'][0]}").json()
                self.assertTrue(wire1.get("reconstructed_from_atif"))

                # Path traversal guards
                self.assertEqual(client.get("/api/episodes/ep1/%2e%2e/%2e%2e/health").status_code, 400)
                self.assertEqual(client.get("/api/artifacts/foo/%252e%252e/secret").status_code, 400)

        # Multiple Cookie headers (RFC 9113 HTTP/2 style)
        auth_cfg = AuthConfig(entry_key="e" * 24, cookie_token="c" * 32)
        seen_inner: list[bool] = []

        async def _inner(scope, receive, send):
            seen_inner.append(True)
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok", "more_body": False})

        mw = ViewerAuthMiddleware(_inner, auth_cfg)
        statuses: list[int] = []

        async def _run_multi_cookie():
            scope = {
                "type": "http",
                "path": "/api/health",
                "query_string": b"",
                "headers": [
                    (b"cookie", b"other=1"),
                    (b"cookie", f"{COOKIE_NAME}={auth_cfg.cookie_token}".encode("ascii")),
                ],
            }

            async def _recv():
                return {"type": "http.request", "body": b"", "more_body": False}

            async def _send(msg):
                if msg["type"] == "http.response.start":
                    statuses.append(msg["status"])

            await mw(scope, _recv, _send)

        asyncio.run(_run_multi_cookie())
        self.assertEqual(statuses, [200])
        self.assertEqual(seen_inner, [True])

        # Empty-source create_app(enable_trace=True) fails fast with ValueError
        with self.assertRaises(ValueError):
            create_app(enable_trace=True)

        # summary.json-only run still supports PATCH /api/trace-runs/<id>/meta
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            summary_run = ws / "work_dirs" / "libero" / "summary_only_run"
            summary_run.mkdir(parents=True, exist_ok=True)
            (summary_run / "summary.json").write_text(
                json.dumps({"experiment": "summary_only_run", "episodes": []}),
                encoding="utf-8",
            )
            app = create_app(workspace=ws, enable_trace=True)
            with TestClient(app) as client:
                runs = client.get("/api/trace-runs").json()["runs"]
                self.assertEqual([r["name"] for r in runs], ["summary_only_run"])
                run_id = runs[0]["id"]
                res = client.patch(
                    f"/api/trace-runs/{run_id}/meta",
                    json={"tag": "legacy-summary", "note": "resolved via python trace service"},
                )
                self.assertEqual(res.status_code, 200)
                self.assertEqual(res.json()["meta"]["tag"], "legacy-summary")

    def test_parquet_atif_only_workdir_dashboard_media_and_claude_trace(self) -> None:
        """Verify Parquet ATIF-only work_dir (Dashboard + media + Trace Viewer) & Claude session rendering."""
        import os
        import shutil
        import subprocess

        traj_tools_py = Path(__file__).resolve().parents[3] / ".venvs" / "traj-tools" / "bin" / "python"
        if not traj_tools_py.is_file():
            self.skipTest("Requires .venvs/traj-tools/bin/python")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = _make_mock_run(root, "exp_parquet_atif_only", with_rich_trace=True)
            att_dir = run_dir / "episodes" / "libero-spatial-0_repeat00" / "attempt_001"
            sess_dir = att_dir / "artifacts" / "runs" / "session_001"

            # Pack session into Parquet directly inside run_dir (matching TrajStoreAtifHandler)
            traj_pkg = str(Path(__file__).resolve().parents[3] / "tools" / "traj_store")
            env = {**os.environ, "PYTHONPATH": traj_pkg}
            meta_file = root / "meta.json"
            meta_file.write_text(
                json.dumps(
                    {
                        "run_id": "exp_parquet_atif_only",
                        "episode_id": "libero-spatial-0_repeat00",
                        "attempt_id": "attempt_001",
                        "benchmark": "libero",
                        "suite": "libero_spatial",
                        "task": "libero-spatial-0",
                    }
                ),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [
                    str(traj_tools_py),
                    "-m",
                    "traj_store",
                    "pack-episode",
                    str(sess_dir),
                    "--out",
                    str(run_dir),
                    "--outputs",
                    "atif",
                    "--container",
                    "parquet",
                    "--no-video",
                    "--meta-json",
                    str(meta_file),
                ],
                capture_output=True,
                text=True,
                env=env,
                check=True,
            )
            pack_doc = json.loads(proc.stdout)
            ep_key = pack_doc["episode_key"]
            atif_rel = pack_doc["outputs"]["atif"]["path"]

            # Remove raw artifacts completely so ONLY Parquet ATIF remains (online ATIF-only)
            shutil.rmtree(att_dir / "artifacts")
            (att_dir / "archive_commit.json").write_text(
                json.dumps(
                    {
                        "job_id": "libero-spatial-0_repeat00",
                        "attempt_id": "attempt_001",
                        "outputs": {
                            "atif": {
                                "output_type": "atif",
                                "state": "committed",
                                "artifact_dir": atif_rel,
                                "episode_key": ep_key,
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            # Update manifest & experiment to dynamic_worklist v2 requiring only atif
            exp_path = run_dir / "experiment.json"
            exp_doc = json.loads(exp_path.read_text(encoding="utf-8"))
            exp_doc["scheduler"] = "dynamic_worklist"
            exp_doc["layout_version"] = 2
            exp_path.write_text(json.dumps(exp_doc), encoding="utf-8")
            man_path = run_dir / "manifest.json"
            man = json.loads(man_path.read_text(encoding="utf-8"))
            man["run_id"] = "exp_parquet_atif_only"
            man["benchmark"] = {"name": "libero", "integration": "robouse"}
            man["scheduler"] = "dynamic_worklist"
            man["layout_version"] = 2
            man.setdefault("worklist_config", {})["required_archive_outputs"] = ["atif"]
            man_path.write_text(json.dumps(man), encoding="utf-8")

            # 1. Open as full Dashboard + embedded Trace Viewer
            app = create_app(run_dir, enable_trace=True)
            with TestClient(app) as client:
                ev = client.get("/api/evaluation").json()
                self.assertEqual(len(ev["runs"]), 1)
                row = ev["runs"][0]
                self.assertEqual(len(row["requests"]), 1)
                self.assertTrue(row["frames"], "Dashboard should surface ATIF/Parquet frames")
                frame_url = row["frames"][0]["url"]
                f_res = client.get(frame_url)
                self.assertEqual(f_res.status_code, 200)
                self.assertTrue(f_res.content.startswith(b"\x89PNG"))
                thumb = client.get(f"{frame_url}?width=320")
                self.assertEqual(thumb.status_code, 200)
                self.assertEqual(thumb.headers["content-type"], "image/jpeg")

                # Trace Viewer reads the ATIF-only Parquet work_dir episode seamlessly
                study = client.get("/api/study").json()
                self.assertEqual(study["totals"]["episodes"], 1)
                ep_id = study["episodes"][0]["episode"]
                detail = client.get(f"/api/episodes/{ep_id}").json()
                self.assertTrue(detail["frames"])
                self.assertTrue(detail["frames"][0]["external_image"])
                self.assertGreaterEqual(detail["model_calls"], 1)

                rec_res = client.get(f"/api/episodes/{ep_id}/records/trajectory.json")
                self.assertEqual(rec_res.status_code, 200)
                self.assertEqual(rec_res.json()["schema_version"], "ATIF-v1.8")

                req_list = client.get(f"/api/episodes/{ep_id}/requests").json()
                self.assertIn("wire_0001_effective.json", req_list["files"])
                w1 = client.get(f"/api/episodes/{ep_id}/requests/wire_0001_effective.json").json()
                self.assertTrue(w1.get("reconstructed_from_atif"))

                tr_img = client.get(detail["frames"][0]["external_image"])
                self.assertEqual(tr_img.status_code, 200)
                self.assertTrue(tr_img.content.startswith(b"\x89PNG"))

            # 2. Standalone ParquetStore direct read via --trace-only
            pq_only_dir = root / "standalone_pq"
            shutil.copytree(run_dir / "data", pq_only_dir / "data")
            pq_app = create_app(pq_only_dir, trace_only=True)
            with TestClient(pq_app) as pq_client:
                pq_study = pq_client.get("/api/study").json()
                self.assertEqual(pq_study["format"], "traj_store")
                self.assertEqual(pq_study["totals"]["episodes"], 1)

            # 3. Claude Messages raw session trace rendering
            claude_run = _make_mock_run(root, "exp_claude_trace", with_rich_trace=False)
            c_sess = (
                claude_run
                / "episodes"
                / "libero-spatial-0_repeat00"
                / "attempt_001"
                / "artifacts"
                / "runs"
                / "session_001"
            )
            c_ex = c_sess / "claude_messages" / "exchange_0001"
            c_ex.mkdir(parents=True, exist_ok=True)
            (c_ex / "meta.json").write_text(json.dumps({"index": 1, "status": 200, "complete": True}), encoding="utf-8")
            (c_ex / "request.training.json.gz").write_bytes(
                gzip.compress(
                    json.dumps(
                        {
                            "model": "claude-sonnet-4-6",
                            "system": "Control robot arm.",
                            "messages": [{"role": "user", "content": [{"type": "text", "text": "Pick the bowl."}]}],
                        }
                    ).encode("utf-8")
                )
            )
            (c_ex / "response.training.body.gz").write_bytes(
                gzip.compress(
                    json.dumps(
                        {
                            "id": "msg_1",
                            "type": "message",
                            "role": "assistant",
                            "stop_reason": "end_turn",
                            "content": [
                                {"type": "thinking", "thinking": "Inspecting target bowl."},
                                {"type": "text", "text": "Done picking bowl."},
                            ],
                            "usage": {"input_tokens": 80, "output_tokens": 20},
                        }
                    ).encode("utf-8")
                )
            )
            c_app = create_app(claude_run, trace_only=True)
            with TestClient(c_app) as c_client:
                c_study = c_client.get("/api/study").json()
                c_ep = c_study["episodes"][0]["episode"]
                c_detail = c_client.get(f"/api/episodes/{c_ep}").json()
                msgs = c_detail["conversation"]["messages"]
                self.assertTrue(any(m["role"] == "assistant" and "Inspecting target bowl." in m["thinking"] for m in msgs))
                self.assertTrue(any(m["role"] == "assistant" and "Done picking bowl." in m["content"] for m in msgs))

    def test_worker_atif_fallback_multi_prefix_and_media_allowlist_closed(self) -> None:
        """Cover collect_worker_entries ATIF fallback, r{idx}__ multi-explicit prefix, and empty allowlist 404."""
        from viewer.media import Collection
        from viewer.trace_data import collect_worker_entries

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Legacy single-worker ATIF-only discovery must not raise NameError
            worker = root / "legacy_worker"
            att_dir = worker / "episodes" / "job_01" / "attempt_001"
            att_dir.mkdir(parents=True)
            (worker / "manifest.json").write_text(
                json.dumps(
                    {
                        "run_id": "legacy_run",
                        "jobs": [{"id": "job_01", "task": "t0", "suite": "libero_spatial"}],
                        "tasks": [{"id": "t0"}],
                    }
                ),
                encoding="utf-8",
            )
            atif_ep = worker / "atif" / "job_01"
            atif_ep.mkdir(parents=True)
            (atif_ep / "trajectory.json").write_text(
                json.dumps(
                    {
                        "schema_version": "ATIF-v1.8",
                        "session_id": "job_01",
                        "agent": {"name": "codex", "version": "1", "model_name": "gpt-5.4"},
                        "steps": [],
                    }
                ),
                encoding="utf-8",
            )
            (att_dir / "status.json").write_text(json.dumps({"state": "completed", "archived": True}), encoding="utf-8")
            (att_dir / "archive_commit.json").write_text(
                json.dumps({"outputs": {"atif": {"state": "committed", "path": "atif/job_01"}}}),
                encoding="utf-8",
            )
            entries = collect_worker_entries(worker)
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["atifDir"], atif_ep)
            self.assertIsNone(entries[0]["atifEpisodeKey"])

            # 2. Multi-explicit runs use r{idx}__ prefixes matching dashboard state.js
            run_a = _make_mock_run(root, "exp_multi_a")
            run_b = _make_mock_run(root, "exp_multi_b")
            app = create_app([run_a, run_b], trace_only=True)
            with TestClient(app) as client:
                study = client.get("/api/study").json()
                ep_ids = [e["episode"] for e in study["episodes"]]
                self.assertTrue(any(e.startswith("r0__") for e in ep_ids), ep_ids)
                self.assertTrue(any(e.startswith("r1__") for e in ep_ids), ep_ids)
                ep_detail = client.get(f"/api/episodes/{ep_ids[0]}")
                self.assertEqual(ep_detail.status_code, 200)

            # 3. Empty allowed_media in Collection.atif_sources fails closed with 404
            col = Collection([root])
            col.register_atif_source("atif_empty", atif_ep, None, allowed_media=frozenset())
            from fastapi import FastAPI
            from viewer.media import register_run_routes

            m_app = FastAPI()
            register_run_routes(m_app, col)
            with TestClient(m_app) as m_client:
                resp = m_client.get("/api/runs/atif_empty/media/any.png")
                self.assertEqual(resp.status_code, 404)

    def test_message_sig_ignores_reasoning_trailing_whitespace(self) -> None:
        from viewer.trace_data import _message_sig

        reply_msg = {
            "role": "assistant",
            "content": "\n\n",
            "reasoning_content": "Let me inspect the scene.\n",
            "tool_calls": [{"id": "c1", "function": {"name": "capture_scene", "arguments": "{}"}}],
        }
        replayed_msg = {
            "role": "assistant",
            "content": "\n\n",
            "reasoning_content": "Let me inspect the scene.",
            "tool_calls": [{"id": "c1", "function": {"name": "capture_scene", "arguments": "{}"}}],
        }
        self.assertEqual(_message_sig(reply_msg), _message_sig(replayed_msg))

    def test_auth_cookie_http_vs_https_and_forwarded_proto(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            _make_mock_run(ws / "work_dirs" / "libero", "exp_cookie_test")
            auth = AuthConfig(
                entry_key="entry_secret_key_for_cookie_1234",
                cookie_token="cookie_secret_token_for_cookie_1234567",
            )
            app = create_app(workspace=ws, enable_trace=True, auth=auth)

            # 1. Plain HTTP client: sets rua-dash without Secure, and subsequent plain-HTTP requests succeed
            with TestClient(app, base_url="http://testserver") as http_client:
                res = http_client.post("/api/auth/session", json={"entry_key": auth.entry_key})
                self.assertEqual(res.status_code, 200)
                sc = res.headers["set-cookie"]
                self.assertIn(f"{PLAIN_COOKIE_NAME}={auth.cookie_token}", sc)
                self.assertNotIn(f"{COOKIE_NAME}=", sc)
                self.assertIn("HttpOnly", sc)
                self.assertNotIn("Secure", sc)

                # Plain HTTP cookie authenticates API routes
                self.assertEqual(
                    http_client.get(
                        "/api/batches",
                        headers={"Cookie": f"{PLAIN_COOKIE_NAME}={auth.cookie_token}"},
                    ).status_code,
                    200,
                )
                # Secure cookie is also accepted on verification
                self.assertEqual(
                    http_client.get(
                        "/api/batches",
                        headers={"Cookie": f"{COOKIE_NAME}={auth.cookie_token}"},
                    ).status_code,
                    200,
                )
                # Default trusted_proxies does NOT include TestClient ("testclient"), so spoofed X-Forwarded-Proto is ignored
                untrusted_fwd = http_client.post(
                    "/api/auth/session",
                    json={"entry_key": auth.entry_key},
                    headers={"X-Forwarded-Proto": "https"},
                )
                self.assertEqual(untrusted_fwd.status_code, 200)
                self.assertIn(f"{PLAIN_COOKIE_NAME}={auth.cookie_token}", untrusted_fwd.headers["set-cookie"])
                self.assertNotIn("Secure", untrusted_fwd.headers["set-cookie"])

            # 1b. With TestClient explicitly added to trusted_proxies, inspect LAST header & RIGHTMOST comma value
            app_proxy = create_app(workspace=ws, enable_trace=True, auth=auth, trusted_proxies={"testclient"})
            with TestClient(app_proxy, base_url="http://testserver") as proxy_client:
                # Client-spoofed leftmost "https" overridden by proxy-appended rightmost "http" -> stays plain
                spoof_left = proxy_client.post(
                    "/api/auth/session",
                    json={"entry_key": auth.entry_key},
                    headers={"X-Forwarded-Proto": "https, http"},
                )
                self.assertEqual(spoof_left.status_code, 200)
                self.assertIn(f"{PLAIN_COOKIE_NAME}={auth.cookie_token}", spoof_left.headers["set-cookie"])
                self.assertNotIn("Secure", spoof_left.headers["set-cookie"])

                # Proxy-appended rightmost "https" upgrades cookie to __Host- + Secure
                fwd_https = proxy_client.post(
                    "/api/auth/session",
                    json={"entry_key": auth.entry_key},
                    headers={"X-Forwarded-Proto": "http, https"},
                )
                self.assertEqual(fwd_https.status_code, 200)
                fwd_sc = fwd_https.headers["set-cookie"]
                self.assertIn(f"{COOKIE_NAME}={auth.cookie_token}", fwd_sc)
                self.assertIn("Secure", fwd_sc)
                self.assertIn("HttpOnly", fwd_sc)

                # Under secure proxied request, PLAIN_COOKIE_NAME must be REJECTED (only __Host- accepted)
                self.assertEqual(
                    proxy_client.get(
                        "/api/batches",
                        headers={
                            "X-Forwarded-Proto": "https",
                            "Cookie": f"{PLAIN_COOKIE_NAME}={auth.cookie_token}",
                        },
                    ).status_code,
                    403,
                )
                self.assertEqual(
                    proxy_client.get(
                        "/api/batches",
                        headers={
                            "X-Forwarded-Proto": "https",
                            "Cookie": f"{COOKIE_NAME}={auth.cookie_token}",
                        },
                    ).status_code,
                    200,
                )

            # 2. Direct HTTPS client: sets __Host-rua-dash with Secure, and rejects plain cookie
            with TestClient(app, base_url="https://testserver") as https_client:
                res = https_client.post("/api/auth/session", json={"entry_key": auth.entry_key})
                self.assertEqual(res.status_code, 200)
                sc = res.headers["set-cookie"]
                self.assertIn(f"{COOKIE_NAME}={auth.cookie_token}", sc)
                self.assertIn("Secure", sc)
                self.assertIn("HttpOnly", sc)
                self.assertEqual(
                    https_client.get(
                        "/api/batches",
                        headers={"Cookie": f"{PLAIN_COOKIE_NAME}={auth.cookie_token}"},
                    ).status_code,
                    403,
                )
                self.assertEqual(
                    https_client.get(
                        "/api/batches",
                        headers={"Cookie": f"{COOKIE_NAME}={auth.cookie_token}"},
                    ).status_code,
                    200,
                )

            # 3. Untrusted remote client, missing client=None, and multi-header X-Forwarded-Proto handling
            from viewer.auth import TRUSTED_PROXY_HOSTS, _is_secure_request

            self.assertNotIn("testclient", TRUSTED_PROXY_HOSTS)
            self.assertFalse(
                _is_secure_request(
                    {"scheme": "http", "client": None, "headers": [(b"x-forwarded-proto", b"https")]},
                    TRUSTED_PROXY_HOSTS,
                )
            )
            self.assertFalse(
                _is_secure_request(
                    {
                        "scheme": "http",
                        "client": ("127.0.0.1", 12345),
                        "headers": [(b"x-forwarded-proto", b"https"), (b"x-forwarded-proto", b"http")],
                    },
                    TRUSTED_PROXY_HOSTS,
                )
            )
            self.assertTrue(
                _is_secure_request(
                    {
                        "scheme": "http",
                        "client": ("127.0.0.1", 12345),
                        "headers": [(b"x-forwarded-proto", b"http"), (b"x-forwarded-proto", b"https")],
                    },
                    TRUSTED_PROXY_HOSTS,
                )
            )

            async def _noop_inner(scope, receive, send):
                await send({"type": "http.response.start", "status": 200, "headers": []})
                await send({"type": "http.response.body", "body": b"ok", "more_body": False})

            mw = ViewerAuthMiddleware(_noop_inner, auth)
            captured_headers: list[tuple[bytes, bytes]] = []

            async def _run_untrusted():
                payload = json.dumps({"entry_key": auth.entry_key}).encode("utf-8")
                scope = {
                    "type": "http",
                    "method": "POST",
                    "scheme": "http",
                    "client": ("10.20.30.40", 54321),
                    "path": "/api/auth/session",
                    "query_string": b"",
                    "headers": [
                        (b"x-forwarded-proto", b"https"),
                        (b"content-type", b"application/json"),
                    ],
                }

                async def _recv():
                    return {"type": "http.request", "body": payload, "more_body": False}

                async def _send(msg):
                    if msg["type"] == "http.response.start":
                        captured_headers.extend(msg["headers"])

                await mw(scope, _recv, _send)

            asyncio.run(_run_untrusted())
            set_cookies = [v.decode("ascii") for k, v in captured_headers if k == b"set-cookie"]
            self.assertEqual(len(set_cookies), 1)
            self.assertIn(f"{PLAIN_COOKIE_NAME}={auth.cookie_token}", set_cookies[0])
            self.assertNotIn("Secure", set_cookies[0])

    def test_ensure_secret_file_atomic_creation_and_concurrency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            secret_path = Path(tmp) / "secrets" / "atomic_key"
            results: list[str] = []
            errors: list[BaseException] = []
            barrier = threading.Barrier(12)

            def _worker() -> None:
                try:
                    barrier.wait()
                    results.append(_ensure_secret_file(secret_path, 32))
                except BaseException as exc:  # pragma: no cover - test capture
                    errors.append(exc)

            threads = [threading.Thread(target=_worker) for _ in range(12)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10)

            self.assertEqual(errors, [])
            self.assertEqual(len(results), 12)
            self.assertEqual(len(set(results)), 1, "All concurrent callers must observe the same secret")
            self.assertTrue(secret_path.is_file())
            self.assertEqual(stat.S_IMODE(secret_path.stat().st_mode), 0o600)
            self.assertEqual(secret_path.read_text(encoding="utf-8").strip(), results[0])
            # Atomic temp+link leaves zero leftover .tmp files
            self.assertEqual([p.name for p in secret_path.parent.iterdir()], ["atomic_key"])
            # Subsequent read preserves existing file
            self.assertEqual(_ensure_secret_file(secret_path, 32), results[0])

    def test_c_thinking_html_removed_and_returns_404(self) -> None:
        static_file = Path(__file__).resolve().parents[1] / "viewer" / "static" / "trace" / "c-thinking.html"
        self.assertFalse(static_file.exists(), "c-thinking.html must be deleted")

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            run_a = _make_mock_run(ws / "work_dirs" / "libero", "exp_no_cthinking")
            with TestClient(create_app(workspace=ws, enable_trace=True)) as client:
                self.assertEqual(client.get("/trace/c-thinking.html").status_code, 404)
                self.assertEqual(client.get("/c-thinking.html").status_code, 404)
            with TestClient(create_app(run_a, trace_only=True)) as trace_client:
                self.assertEqual(trace_client.get("/c-thinking.html").status_code, 404)

    def test_registered_paths_containment_and_whitelist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            ws = base / "workspace"
            outside = base / "outside_secret"
            work_dirs = ws / "work_dirs"
            work_dirs.mkdir(parents=True, exist_ok=True)

            inside_run = _make_mock_run(ws / "outputs", "inside_ws_run")
            outside_run = _make_mock_run(outside, "outside_escape_run")

            # Symlinks attempting to escape allowed roots
            symlink_in_outputs = ws / "outputs" / "symlink_escape"
            os.symlink(outside_run, symlink_in_outputs)
            symlink_in_workdirs = work_dirs / "symlinked_outside_run"
            os.symlink(outside_run, symlink_in_workdirs)

            reg_file = work_dirs / "registered_paths.json"
            reg_file.write_text(
                json.dumps(
                    {
                        "paths": [
                            str(inside_run),
                            str(outside_run),
                            str(ws / "outputs" / ".." / ".." / "outside_secret" / "outside_escape_run"),
                            str(symlink_in_outputs),
                        ]
                    }
                ),
                encoding="utf-8",
            )

            # Direct helper check: only inside_run passes containment
            contained = load_contained_registered_paths(reg_file, [ws])
            self.assertEqual(contained, [inside_run.resolve()])

            # Default workspace app rejects all outside/traversal/symlink escapes
            app = create_app(workspace=ws, enable_trace=True)
            with TestClient(app) as client:
                batch_names = {b["name"] for b in client.get("/api/batches").json()}
                trace_names = {r["name"] for r in client.get("/api/trace-runs").json()["runs"]}
                self.assertEqual(batch_names, {"inside_ws_run"})
                self.assertEqual(trace_names, {"inside_ws_run"})

            # Explicitly whitelisting `outside` via allowed_roots permits outside_run (still rejecting traversal "..")
            app_wl = create_app(workspace=ws, enable_trace=True, allowed_roots=[outside])
            with TestClient(app_wl) as client:
                batch_names = {b["name"] for b in client.get("/api/batches").json()}
                trace_names = {r["name"] for r in client.get("/api/trace-runs").json()["runs"]}
                self.assertEqual(batch_names, {"inside_ws_run", "outside_escape_run"})
                self.assertEqual(trace_names, {"inside_ws_run", "outside_escape_run"})

            # Explicitly whitelisting via configs/runtime.local.yaml viewer.allowed_roots also works
            cfg_dir = ws / "configs"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            (cfg_dir / "runtime.local.yaml").write_text(
                f"viewer:\n  allowed_roots:\n    - {outside}\n",
                encoding="utf-8",
            )
            app_cfg = create_app(workspace=ws, enable_trace=True)
            with TestClient(app_cfg) as client:
                trace_names = {r["name"] for r in client.get("/api/trace-runs").json()["runs"]}
                self.assertEqual(trace_names, {"inside_ws_run", "outside_escape_run"})

    def test_sse_safe_json_dumps_sanitizes_non_finite_floats(self) -> None:
        payload = {
            "score": float("nan"),
            "pos_inf": float("inf"),
            "neg_inf": float("-inf"),
            "nested": [1.25, float("nan"), {"bad": float("inf")}],
            "ok": 42,
        }
        encoded = safe_json_dumps(payload)
        self.assertNotIn("NaN", encoded)
        self.assertNotIn("Infinity", encoded)
        decoded = json.loads(encoded)
        self.assertIsNone(decoded["score"])
        self.assertIsNone(decoded["pos_inf"])
        self.assertIsNone(decoded["neg_inf"])
        self.assertEqual(decoded["nested"], [1.25, None, {"bad": None}])
        self.assertEqual(decoded["ok"], 42)

    def test_missing_session_dir_and_content_disposition_sanitization(self) -> None:
        self.assertEqual(_safe_download_filename('evil"\r\nX-Inject: 1.json'), "evil_X-Inject_1.json")
        self.assertEqual(_safe_download_filename("../../secret.json"), "secret.json")
        self.assertEqual(_safe_download_filename("..."), "download")

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "summary_without_session"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "summary.json").write_text(
                json.dumps(
                    {
                        "experiment": "summary_without_session",
                        "episodes": [
                            {"task": "libero-spatial-0", "repeat": 0, "success": False},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                build_workdir_episode_detail({"sessionDir": None, "atifDir": None}, {"episode": "ep_missing"})

            with TestClient(create_app(run_dir, trace_only=True)) as client:
                res = client.get("/api/episodes/libero-spatial-0_repeat00")
                self.assertEqual(res.status_code, 404)

    def test_trace_static_has_no_inline_handlers_and_exports_safe_css_token(self) -> None:
        static_dir = Path(__file__).resolve().parents[1] / "viewer" / "static"
        trace_dir = static_dir / "trace"
        shared_html = (static_dir / "shared" / "html.js").read_text(encoding="utf-8")
        index_html = (trace_dir / "index.html").read_text(encoding="utf-8")
        app_js = (trace_dir / "app.js").read_text(encoding="utf-8")
        lib_js = (trace_dir / "lib.js").read_text(encoding="utf-8")
        ep_js = (trace_dir / "views-episode.js").read_text(encoding="utf-8")
        cal_js = (trace_dir / "views-calibration.js").read_text(encoding="utf-8")
        self.assertNotIn("onerror=", index_html)
        self.assertNotIn("onclick=", app_js)
        self.assertIn("export function safeCssToken(", shared_html)
        self.assertIn("export function safeHref(", shared_html)
        self.assertIn("safeCssToken", lib_js)
        self.assertIn("safeHref", lib_js)
        self.assertIn("safeHref(episode.video)", ep_js)
        self.assertIn("safeHref(frame?.external_image)", cal_js)

    def test_symlink_escape_rejected_in_media_and_artifacts(self) -> None:
        from viewer.trace_data import index_session_media

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            outside = t / "outside"
            outside.mkdir()
            secret_png = outside / "secret.png"
            _write_png(secret_png, color=(200, 10, 10))
            secret_json = outside / "secret_protocol.json"
            secret_json.write_text('{"secret": true}', encoding="utf-8")

            run = _make_mock_run(t / "runs", "exp_symlink", with_rich_trace=True)
            sess_dir = run / "worker_00_libero-spatial-0" / "episodes" / "libero-spatial-0_repeat00" / "attempt_001" / "artifacts" / "runs" / "sess_001"
            imgs_dir = sess_dir / "images"
            imgs_dir.mkdir(parents=True, exist_ok=True)
            os.symlink(secret_png, imgs_dir / "escape.png")
            os.symlink(secret_json, run / "protocol.json")

            # index_session_media must exclude symlink pointing outside session_dir
            indexed = index_session_media(sess_dir)
            self.assertNotIn("escape.png", indexed)

            with TestClient(create_app(run, trace_only=True)) as client:
                self.assertEqual(client.get("/media/libero-spatial-0_repeat00/escape.png").status_code, 404)
                self.assertEqual(client.get("/api/artifacts/protocol.json").status_code, 404)

    def test_sanitize_json_value_handles_real_path_set_datetime_numpy_and_json_endpoints(self) -> None:
        from datetime import UTC, date, datetime
        from decimal import Decimal
        from fractions import Fraction

        import numpy as np
        from viewer.media import sanitize_json_value

        payload = {
            "dec_ok": Decimal("1.25"),
            "dec_nan": Decimal("NaN"),
            "dec_inf": Decimal("Infinity"),
            "frac": Fraction(3, 4),
            "path": Path("/tmp/demo"),
            "tags": {"b", "a"},
            "dt": datetime(2026, 12, 3, 10, 0, tzinfo=UTC),
            "d": date(2026, 12, 3),
            "np_nan": np.float64("nan"),
            "np_int": np.int64(7),
            "np_bool": np.bool_(True),
            "np_arr": np.array([1.0, float("inf")]),
        }
        sanitized = sanitize_json_value(payload)
        encoded = safe_json_dumps(sanitized)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["dec_ok"], 1.25)
        self.assertIsNone(decoded["dec_nan"])
        self.assertIsNone(decoded["dec_inf"])
        self.assertEqual(decoded["frac"], 0.75)
        self.assertEqual(decoded["path"], "/tmp/demo")
        self.assertEqual(set(decoded["tags"]), {"a", "b"})
        self.assertEqual(decoded["dt"], "2026-12-03T10:00:00+00:00")
        self.assertEqual(decoded["d"], "2026-12-03")
        self.assertIsNone(decoded["np_nan"])
        self.assertEqual(decoded["np_int"], 7)
        self.assertIs(decoded["np_bool"], True)
        self.assertEqual(decoded["np_arr"], [1.0, None])

    def test_collection_registers_embodied_telemetry_and_runtime_example_fallback(self) -> None:
        from viewer.media import Collection
        from viewer.server import _resolve_workspace_allowed_roots, _resolve_workspace_watch_roots

        from pi_rua.embodied.presentation import ManipulationTelemetryExtractor
        from pi_rua.runtime.artifacts.contracts import (
            NullTelemetryExtractor,
            get_default_telemetry_extractor,
            register_telemetry_extractor,
        )

        prev = get_default_telemetry_extractor()
        try:
            register_telemetry_extractor(NullTelemetryExtractor(), default=True)
            Collection([])
            self.assertIsInstance(get_default_telemetry_extractor(), ManipulationTelemetryExtractor)
        finally:
            register_telemetry_extractor(prev, default=True)

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            extra_wd = Path(tmp) / "example_work_dirs"
            extra_allowed = Path(tmp) / "example_allowed"
            (ws / "configs").mkdir(parents=True)
            extra_wd.mkdir()
            extra_allowed.mkdir()
            (ws / "configs" / "runtime.example.yaml").write_text(
                f"work_dirs: {extra_wd}\nviewer:\n  allowed_roots:\n    - {extra_allowed}\n",
                encoding="utf-8",
            )
            watch_roots = _resolve_workspace_watch_roots(ws)
            allowed_roots = _resolve_workspace_allowed_roots(ws)
            self.assertIn(extra_wd.resolve(), watch_roots)
            self.assertIn(extra_allowed.resolve(), allowed_roots)

            # Symlinked runtime.local.yaml still blocked for allowed_roots
            evil_cfg = Path(tmp) / "evil.yaml"
            evil_cfg.write_text("viewer:\n  allowed_roots:\n    - /\n", encoding="utf-8")
            os.symlink(evil_cfg, ws / "configs" / "runtime.local.yaml")
            self.assertEqual(_resolve_workspace_allowed_roots(ws), [])


if __name__ == "__main__":
    unittest.main()
