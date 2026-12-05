"""Phase 5B architectural invariants: backend unification, non-blocking routes, security, and frontend convergence."""

from __future__ import annotations

import ast
import gzip
import inspect
import json
import os
import re
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from exp_runner.batch import BatchReader
from exp_runner.utils import batch_id
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from viewer.auth import AuthConfig
from viewer.catalog import resolve_metadata_store_path, update_hub_metadata
from viewer.media import MediaReaderPool
from viewer.server import create_app
from viewer.state import BoundedLRUCache, PathContainmentGuard
from viewer.study_builder import build_workdir_study

VIEWER_PKG_DIR = Path(__file__).resolve().parents[1] / "viewer"
STATIC_DIR = VIEWER_PKG_DIR / "static"


def _make_archived_run(parent: Path, name: str, *, with_gz: bool = False, with_video: bool = False) -> Path:
    run_dir = parent / name
    ep_dir = run_dir / "episodes" / "libero-spatial-0_repeat00" / "attempt_001"
    sess_dir = ep_dir / "artifacts" / "runs" / "sess_001"
    sess_dir.mkdir(parents=True)
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "benchmark": "libero",
                "taskset": "libero_spatial",
                "model": {"model": "demo-model"},
                "jobs": [{"id": "libero-spatial-0_repeat00", "task": "libero-spatial-0", "repeat": 0}],
                "tasks": [{"id": "libero-spatial-0", "max_steps": 120}],
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "exit_codes.json").write_text(json.dumps({"worker_0": 0}), encoding="utf-8")
    (ep_dir / "status.json").write_text(
        json.dumps(
            {
                "state": "completed",
                "archived": True,
                "classification": "success",
                "native_result": {"accepted": True, "task_success": True},
            }
        ),
        encoding="utf-8",
    )
    (sess_dir / "result.json").write_text(
        json.dumps({"success": True, "steps": 18, "termination": "success"}),
        encoding="utf-8",
    )
    (sess_dir / "trajectory.jsonl").write_text(
        json.dumps({"type": "ToolResult", "tool_name": "capture_scene", "success": True, "output": {"state": {"native_steps": 0}}})
        + "\n",
        encoding="utf-8",
    )
    if with_gz:
        wire_dir = sess_dir / "wire_exchanges" / "exchange_0001"
        wire_dir.mkdir(parents=True)
        (wire_dir / "request.provider.json.gz").write_bytes(
            gzip.compress(json.dumps({"model": "demo-model", "input": []}).encode("utf-8"))
        )
    if with_video:
        vid_dir = sess_dir / "environment" / "native"
        vid_dir.mkdir(parents=True)
        (vid_dir / "recording.mp4").write_bytes(bytes(range(200)))
    return run_dir


class Phase5BArchitectureTests(unittest.TestCase):
    def test_non_sse_routes_are_sync_and_sse_uses_threadpool(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            _make_archived_run(ws / "work_dirs" / "libero", "exp_sync_check")
            app = create_app(workspace=ws, enable_trace=True)

            sse_paths = {"/api/evaluation/events", "/api/runs/{run_id}/events"}
            api_routes = [r for r in app.routes if isinstance(r, APIRoute)]
            self.assertGreater(len(api_routes), 15)
            found_sse: set[str] = set()
            for route in api_routes:
                if route.path in sse_paths:
                    found_sse.add(route.path)
                    self.assertTrue(
                        inspect.iscoroutinefunction(route.endpoint),
                        f"SSE route {route.path} should be async def",
                    )
                else:
                    self.assertFalse(
                        inspect.iscoroutinefunction(route.endpoint),
                        f"Non-SSE route {route.path} should be sync def so Starlette runs it in the threadpool",
                    )
            self.assertEqual(found_sse, sse_paths)

            eval_src = (VIEWER_PKG_DIR / "routers" / "evaluation.py").read_text(encoding="utf-8")
            media_src = (VIEWER_PKG_DIR / "media.py").read_text(encoding="utf-8")
            self.assertIn("run_in_threadpool", eval_src)
            self.assertIn("run_in_threadpool", media_src)

    def test_eval_cache_serves_archived_batch_hits_without_rereading_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            run_dir = _make_archived_run(ws / "work_dirs" / "libero", "exp_cached_eval")
            app = create_app(workspace=ws, enable_trace=True)
            bid = batch_id(run_dir)
            viewer_state = app.state.viewer_state

            with (
                patch.object(BatchReader, "refresh", wraps=viewer_state.live[bid].refresh) as spy_refresh,
                TestClient(app) as client,
            ):
                r1 = client.get("/api/evaluation", params={"batch_id": bid})
                r2 = client.get("/api/evaluation", params={"batch_id": bid})
                self.assertEqual(r1.status_code, 200)
                self.assertEqual(r2.status_code, 200)
                self.assertEqual(r1.json()["batch_id"], bid)
                self.assertEqual(r2.json()["batch_id"], bid)
                self.assertEqual(spy_refresh.call_count, 1)
                self.assertGreaterEqual(viewer_state.eval_cache.hits, 1)

                # Metadata mutation overlays / refreshes tag immediately
                p = client.patch(f"/api/batches/{bid}/meta", json={"tag": "v2-verified"})
                self.assertEqual(p.status_code, 200)
                r3 = client.get("/api/evaluation", params={"batch_id": bid})
                self.assertEqual(r3.json()["tag"], "v2-verified")

    def test_batches_exposes_has_logs_without_log_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            run_dir = ws / "work_dirs" / "libero" / "exp_logs_flag"
            run_dir.mkdir(parents=True)
            (run_dir / "manifest.json").write_text(
                json.dumps({"benchmark": "libero", "model": {"model": "demo-model"}, "jobs": []}),
                encoding="utf-8",
            )
            app = create_app(workspace=ws, enable_trace=True)
            with TestClient(app) as client:
                b1 = client.get("/api/batches").json()[0]
                self.assertIn("has_logs", b1)
                self.assertFalse(b1["has_logs"])
                self.assertNotIn("log_count", b1)

                logs_dir = run_dir / "logs"
                logs_dir.mkdir()
                (logs_dir / "worker_0.log").write_text("hello log\n", encoding="utf-8")
                b2 = client.get("/api/batches").json()[0]
                self.assertTrue(b2["has_logs"])
                self.assertNotIn("log_count", b2)

    def test_build_workdir_study_never_decompresses_gzip_wire_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _make_archived_run(Path(tmp), "exp_no_gz", with_gz=True)
            with patch("gzip.decompress", side_effect=AssertionError("gzip.decompress forbidden in study build")):
                study, ep_map = build_workdir_study(run_dir)
            self.assertEqual(study["totals"]["episodes"], 1)
            self.assertEqual(len(ep_map), 1)

    def test_media_video_range_uses_streaming_file_response_without_read_bytes(self) -> None:
        import anyio

        _ = anyio.open_file
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _make_archived_run(Path(tmp), "exp_range_stream", with_video=True)
            app = create_app(run_dir, trace_only=True)
            with TestClient(app) as client:
                study = client.get("/api/study").json()
                ep_id = study["episodes"][0]["episode"]
                with patch.object(Path, "read_bytes", side_effect=AssertionError("Video streaming must not call Path.read_bytes")):
                    r_part = client.get(f"/media/{ep_id}/rollout.mp4", headers={"Range": "bytes=10-29"})
                    self.assertEqual(r_part.status_code, 206)
                    self.assertEqual(r_part.headers["content-range"], "bytes 10-29/200")
                    self.assertEqual(r_part.content, bytes(range(10, 30)))

                    r_oob = client.get(f"/media/{ep_id}/rollout.mp4", headers={"Range": "bytes=500-600"})
                    self.assertEqual(r_oob.status_code, 416)

    def test_media_reader_pool_lru_eviction_and_prune_except(self) -> None:
        closed: list[str] = []

        class _FakeReader:
            def __init__(self, name: str) -> None:
                self.name = name
                self.root = Path("/tmp") / name

            def close(self) -> None:
                closed.append(self.name)

        pool = MediaReaderPool([], maxsize=2)
        pool.register_reader("r1", _FakeReader("r1"))  # type: ignore[arg-type]
        pool.register_reader("r2", _FakeReader("r2"))  # type: ignore[arg-type]
        # Access r1 so r2 becomes LRU
        self.assertIsNotNone(pool.get_reader("r1"))
        pool.register_reader("r3", _FakeReader("r3"))  # type: ignore[arg-type]
        self.assertEqual(pool.reader_count(), 2)
        self.assertEqual(len(pool.readers), 2)
        self.assertEqual(closed, ["r2"])

        removed = pool.prune_except({"r3"})
        self.assertEqual(removed, 1)
        self.assertEqual(closed, ["r2", "r1"])
        pool.close()
        self.assertEqual(closed, ["r2", "r1", "r3"])

    def test_bounded_lru_cache_eviction_and_hit_miss_counters(self) -> None:
        evicted: list[tuple[str, int]] = []
        cache: BoundedLRUCache[str, int] = BoundedLRUCache(maxsize=2, on_evict=lambda k, v: evicted.append((k, v)))
        cache.put("a", 1)
        cache.put("b", 2)
        self.assertEqual(cache.get("a"), 1)
        self.assertIsNone(cache.get("missing"))
        cache.put("c", 3)
        self.assertEqual(evicted, [("b", 2)])
        self.assertEqual(cache.hits, 1)
        self.assertEqual(cache.misses, 1)

    def test_path_containment_guard_and_runtime_local_yaml_whitelist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ws = root / "workspace"
            wd = ws / "work_dirs"
            wd.mkdir(parents=True)
            outside = root / "outside_secret"
            outside.mkdir()
            allowed_ext = root / "allowed_ext"
            allowed_ext.mkdir()

            guard = PathContainmentGuard.from_roots([wd], workspace=ws, allowed_roots=[allowed_ext])
            self.assertIsNone(guard.validate_registered_path(str(outside)))
            self.assertIsNone(guard.validate_registered_path(str(wd / ".." / "outside_secret")))
            self.assertEqual(guard.validate_registered_path(str(allowed_ext)), allowed_ext)
            self.assertFalse(guard.safe_rel_path_check("foo/%252e%252e/secret"))
            self.assertFalse(guard.safe_rel_path_check("foo\\bar"))
            self.assertTrue(guard.safe_rel_path_check("images/frame_0001.png"))

            # Symlink escape rejected by safe_contained_file
            secret_file = outside / "token.txt"
            secret_file.write_text("top-secret", encoding="utf-8")
            link_path = wd / "leak.txt"
            os.symlink(secret_file, link_path)
            self.assertIsNone(guard.safe_contained_file(link_path, wd))

    def test_concurrent_metadata_writes_honor_runtime_local_yaml_and_preserve_all_updates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp).resolve()
            custom_wd = ws / "custom_work_dirs"
            (ws / "configs").mkdir(parents=True)
            (ws / "configs" / "runtime.local.yaml").write_text(
                f"work_dirs: {custom_wd}\n",
                encoding="utf-8",
            )
            store_path = resolve_metadata_store_path(ws, [], {})
            self.assertEqual(store_path, (custom_wd / "registry_tags.json").resolve())

            def _writer(idx: int) -> None:
                update_hub_metadata(
                    store_path,
                    f"run_{idx:02d}",
                    tag=f"tag-{idx}",
                    note=f"Concurrent note {idx}",
                    pinned=(idx % 2 == 0),
                )

            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(_writer, range(8)))

            assert store_path is not None
            saved = json.loads(store_path.read_text(encoding="utf-8"))
            self.assertEqual(len(saved), 8)
            for idx in range(8):
                entry = saved[f"run_{idx:02d}"]
                self.assertEqual(entry["tag"], f"tag-{idx}")
                self.assertEqual(entry["note"], f"Concurrent note {idx}")
                self.assertEqual(entry["pinned"], idx % 2 == 0)

    def test_security_headers_and_login_form_csp_compliance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            _make_archived_run(ws / "work_dirs" / "libero", "exp_sec_headers")
            auth = AuthConfig(
                entry_key="entry_secret_for_csp_test_123456",
                cookie_token="cookie_secret_for_csp_test_1234567890",
            )
            app = create_app(workspace=ws, enable_trace=True, auth=auth)
            with TestClient(app) as client:
                for path in ("/login", "/api/health", "/api/batches"):
                    res = client.get(path)
                    self.assertEqual(res.headers.get("x-content-type-options"), "nosniff", path)
                    self.assertEqual(res.headers.get("x-frame-options"), "DENY", path)
                    self.assertEqual(res.headers.get("referrer-policy"), "no-referrer", path)
                    csp = res.headers.get("content-security-policy", "")
                    self.assertIn("script-src 'self'", csp, path)
                    self.assertIn("frame-ancestors 'none'", csp, path)
                    self.assertNotIn("unsafe-inline", csp.split("script-src", 1)[1].split(";", 1)[0])

                # Login page has zero inline scripts
                login_html = client.get("/login").text
                for tag in re.findall(r"<script\b[^>]*>", login_html, re.IGNORECASE):
                    self.assertIn("src=", tag.lower())

                # Form-urlencoded login redirects (303) and blocks open redirects
                form_res = client.post(
                    "/api/auth/session",
                    data={"entry_key": auth.entry_key, "next": "//evil.example/phish"},
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                    follow_redirects=False,
                )
                self.assertEqual(form_res.status_code, 303)
                self.assertEqual(form_res.headers.get("location"), "/")
                self.assertIn("rua-dash=", form_res.headers.get("set-cookie", ""))

                # JSON login returns 200 JSON and blocks open redirects
                json_res = client.post(
                    "/api/auth/session",
                    json={"entry_key": auth.entry_key, "next": "//evil.example/phish"},
                )
                self.assertEqual(json_res.status_code, 200)
                self.assertEqual(json_res.json()["redirect"], "/")

                # Shared static assets serve with 200 once authenticated
                hdrs = {"Cookie": f"rua-dash={auth.cookie_token}"}
                for asset in (
                    "/static/shared/tokens.css",
                    "/static/shared/html.js",
                    "/static/shared/format.js",
                    "/static/shared/api.js",
                    "/static/shared/compare_matrix.js",
                    "/static/shared/login.js",
                    "/static/trace/boot.js",
                    "/static/trace/css/shell.css",
                ):
                    self.assertEqual(client.get(asset, headers=hdrs).status_code, 200, asset)

    def test_zero_private_cross_package_imports_and_zero_noqa_c901(self) -> None:
        private_imports: list[tuple[str, str]] = []
        c901_noqas: list[str] = []
        for py_file in sorted(VIEWER_PKG_DIR.rglob("*.py")):
            text = py_file.read_text(encoding="utf-8")
            if re.search(r"#\s*noqa\s*:[^\n]*\bC901\b", text):
                c901_noqas.append(str(py_file.relative_to(VIEWER_PKG_DIR)))
            tree = ast.parse(text, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".", 1)[0]
                    if top in {"exp_runner", "traj_store"}:
                        for alias in node.names:
                            if alias.name.startswith("_"):
                                private_imports.append((str(py_file.relative_to(VIEWER_PKG_DIR)), f"{node.module}.{alias.name}"))
        self.assertEqual(private_imports, [], f"Private cross-package imports found: {private_imports}")
        self.assertEqual(c901_noqas, [], f"# noqa: C901 found in: {c901_noqas}")

    def test_hub_compare_passes_cell_object_and_dashboard_css_defines_status_badge_classes(self) -> None:
        hub_compare_js = (STATIC_DIR / "dashboard" / "hub_compare.js").read_text(encoding="utf-8")
        self.assertIn("renderCompactOutcomeBadge(cell)", hub_compare_js)
        self.assertNotIn("renderCompactOutcomeBadge(cell.outcome)", hub_compare_js)

        dash_css = (STATIC_DIR / "dashboard.css").read_text(encoding="utf-8")
        for cls in (".status-badge.success", ".status-badge.failed", ".status-badge.warning", ".status-badge.info"):
            self.assertIn(cls, dash_css, f"Missing {cls} rule in dashboard.css")

        # Verify shared renderCompactOutcomeBadge actually emits failed/warning/info/success badge classes
        import shutil
        import subprocess

        if shutil.which("node"):
            cmp_mod = (STATIC_DIR / "shared" / "compare_matrix.js").resolve()
            script = (
                f"import {{ renderCompactOutcomeBadge }} from {json.dumps(cmp_mod.as_uri())};\n"
                "const out = {\n"
                "  success: renderCompactOutcomeBadge({ outcome: 'pass' }),\n"
                "  failed: renderCompactOutcomeBadge({ outcome: 'fail' }),\n"
                "  failedCounts: renderCompactOutcomeBadge({ valid: 1, success: 0 }),\n"
                "  warning: renderCompactOutcomeBadge({ outcome: 'invalid' }),\n"
                "  info: renderCompactOutcomeBadge({ outcome: 'running' }),\n"
                "};\n"
                "console.log(JSON.stringify(out));\n"
            )
            proc = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
            rendered = json.loads(proc.stdout)
            self.assertIn("status-badge success", rendered["success"])
            self.assertIn("status-badge failed", rendered["failed"])
            self.assertIn("status-badge failed", rendered["failedCounts"])
            self.assertIn("status-badge warning", rendered["warning"])
            self.assertIn("status-badge info", rendered["info"])

    def test_inline_requests_markup_matches_shell_css_selectors(self) -> None:
        views_ep_js = (STATIC_DIR / "trace" / "views-episode.js").read_text(encoding="utf-8")
        shell_css = (STATIC_DIR / "trace" / "css" / "shell.css").read_text(encoding="utf-8")
        for old_cls in ("inline-requests-toolbar", "inline-requests-raw-label", "inline-requests-content"):
            self.assertNotIn(old_cls, views_ep_js, f"Stale mismatched class {old_cls} in views-episode.js")
        for cls in (
            "inline-requests-bar",
            "inline-requests-raw-toggle",
            "inline-requests-body",
            "inline-requests-status",
            "inline-requests-notice",
            "inline-requests-select-label",
        ):
            self.assertIn(cls, views_ep_js, f"Expected {cls} in views-episode.js")
            self.assertIn(f".{cls}", shell_css, f"Expected .{cls} selector in shell.css")

    def test_run_events_sse_exits_cleanly_on_disconnect_and_pruning(self) -> None:
        import asyncio

        from fastapi import FastAPI
        from viewer.media import register_run_routes

        from pi_rua.runtime.artifacts.run_reader import RunReader

        async def _fast_sleep(_delay: float) -> None:
            return None

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _make_archived_run(Path(tmp), "exp_sse_clean")
            session_root = run_dir / "episodes" / "ep_000" / "attempt_001" / "artifacts" / "runs" / "sess_0"

            async def _exercise_endpoint(endpoint, pool, run_id: str) -> None:
                # 1. Disconnect after first frame AND prune the run -> must exit cleanly without 404
                class _DisconnectingReq:
                    def __init__(self) -> None:
                        self.calls = 0

                    async def is_disconnected(self) -> bool:
                        self.calls += 1
                        if self.calls == 1:
                            return False
                        pool.prune_except(set())
                        return True

                resp = await endpoint(run_id, _DisconnectingReq())
                frames = [chunk async for chunk in resp.body_iterator]
                self.assertEqual(len(frames), 1)
                self.assertIn("data: ", frames[0])

                # 2. Re-register run, then prune while client stays connected -> must exit cleanly without 404
                pool.register_reader(run_id, RunReader(session_root))

                class _ConnectedReq:
                    async def is_disconnected(self) -> bool:
                        return False

                resp2 = await endpoint(run_id, _ConnectedReq())
                stream2 = resp2.body_iterator
                first = await anext(stream2)
                self.assertIn("data: ", first)
                pool.prune_except(set())
                rest = [chunk async for chunk in stream2]
                self.assertEqual(rest, [])

            with patch("asyncio.sleep", side_effect=_fast_sleep):
                # Path A: routers/media.py via create_app
                app = create_app(run_dir)
                pool_a = app.state.viewer_state.media_pool
                run_id_a = "run_sse_router_test"
                pool_a.register_reader(run_id_a, RunReader(session_root))
                endpoint_a = next(
                    r.endpoint for r in app.routes if getattr(r, "path", None) == "/api/runs/{run_id}/events"
                )
                asyncio.run(_exercise_endpoint(endpoint_a, pool_a, run_id_a))
                pool_a.close()

                # Path B: media.py register_run_routes
                standalone = FastAPI()
                pool_b = MediaReaderPool([session_root], maxsize=4)
                run_id_b = next(iter(pool_b.known_run_roots()))
                register_run_routes(standalone, pool_b)
                endpoint_b = next(
                    r.endpoint for r in standalone.routes if getattr(r, "path", None) == "/api/runs/{run_id}/events"
                )
                asyncio.run(_exercise_endpoint(endpoint_b, pool_b, run_id_b))
                pool_b.close()

    def test_media_reader_pool_overview_returns_all_runs_beyond_maxsize(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            roots: list[Path] = []
            for idx in range(4):
                sdir = Path(tmp) / f"sess_{idx}"
                sdir.mkdir(parents=True)
                (sdir / "trajectory.jsonl").write_text(
                    json.dumps({"type": "SessionOpened", "instruction": f"Task {idx}"}) + "\n",
                    encoding="utf-8",
                )
                (sdir / "result.json").write_text(json.dumps({"task_success": True}), encoding="utf-8")
                roots.append(sdir)

            pool = MediaReaderPool(roots, maxsize=2)
            try:
                self.assertEqual(pool.reader_count(), 2)
                known = pool.known_run_roots()
                self.assertEqual(len(known), 4)

                overview = pool.overview()
                self.assertEqual(len(overview), 4)
                self.assertEqual({item["id"] for item in overview}, set(known))
                # Evicted runs must not grow the active reader cache beyond maxsize
                self.assertLessEqual(pool.reader_count(), 2)
            finally:
                pool.close()


    def test_frontend_static_convergence_invariants(self) -> None:
        # 1. All JS modules <= 650 lines
        for js_file in sorted(STATIC_DIR.rglob("*.js")):
            line_count = len(js_file.read_text(encoding="utf-8").splitlines())
            self.assertLessEqual(
                line_count,
                650,
                f"{js_file.relative_to(STATIC_DIR)} has {line_count} lines (> 650)",
            )

        # 2. Zero inline <script> tags in all HTML files
        for html_file in sorted(STATIC_DIR.rglob("*.html")):
            text = html_file.read_text(encoding="utf-8")
            for tag in re.findall(r"<script\b[^>]*>", text, re.IGNORECASE):
                self.assertIn("src=", tag.lower(), f"Inline script tag in {html_file}")
            self.assertNotIn("<iframe", text.lower(), f"Forbidden <iframe> in {html_file}")

        # 3. Zero <iframe> in trace JS
        for js_file in sorted((STATIC_DIR / "trace").rglob("*.js")):
            self.assertNotIn("<iframe", js_file.read_text(encoding="utf-8").lower(), f"Forbidden <iframe> in {js_file}")

        # 4. Zero minified CSS files
        for css_file in sorted(STATIC_DIR.rglob("*.css")):
            lines = css_file.read_text(encoding="utf-8").splitlines()
            max_len = max((len(line) for line in lines), default=0)
            self.assertLess(max_len, 500, f"Minified CSS detected in {css_file} (max line {max_len})")

        # 5. Zero legacy dark-theme vars or legacy experiment hardcodes
        forbidden_patterns = [
            r"#08090a",
            r"#5e6ad2",
            r"color-scheme\s*:\s*dark",
            r"Mido Vis Local",
            r"mido_watch",
            r"__midoBootError",
            r"run_gpt6_study\.py",
            r"gpt6_mapping_20261104",
            r"qwen_baseline",
            r"qwen_enhanced",
            r"cr_gpt61_sol_baseline12",
            r"gpt-6\.1-sol",
        ]
        for path in sorted(STATIC_DIR.rglob("*")):
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for pat in forbidden_patterns:
                self.assertIsNone(
                    re.search(pat, text, re.IGNORECASE),
                    f"Forbidden pattern {pat!r} found in {path.relative_to(STATIC_DIR)}",
                )


if __name__ == "__main__":
    unittest.main()
