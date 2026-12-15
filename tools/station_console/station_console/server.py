"""Loopback-only station panel. Operator APIs are never exposed to the model sandbox."""

import argparse
import asyncio
import base64
import gzip
import hashlib
import hmac
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .episodes import annotate, read_metadata
from .exports import rows
from .recovery import can_continue
from .supervisor import Supervisor


def _register_auth(app, station, key, sessions, trace_static, trace_hashes):
    @app.middleware("http")
    async def guard(request, call_next):
        if request.url.path.startswith(("/api/", "/trace", "/media/")):
            if request.method != "GET" and request.url.path != "/api/internal/capture":
                origin = request.headers.get("origin")
                if origin and origin != f"http://{request.headers.get('host')}":
                    return JSONResponse({"error": "Cross-origin request rejected"}, status_code=403)
                if request.headers.get("x-station") != "1":
                    return JSONResponse({"error": "Missing operator request header"}, status_code=403)
            if request.url.path == "/api/internal/capture":
                if not hmac.compare_digest(request.headers.get("authorization", ""), "Bearer " + station.camera_token):
                    return JSONResponse({"error": "Invalid camera subscription"}, status_code=403)
            elif request.url.path != "/api/login" and request.cookies.get("station_session") not in sessions:
                return JSONResponse({"error": "Sign in with the server token"}, status_code=401)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob:; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'"
        )
        if trace_static and request.url.path != "/" and not request.url.path.startswith(("/api/", "/static/")):
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; img-src 'self' blob: data:; script-src 'self' "
                + " ".join(trace_hashes)
                + "; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'self'"
            )
        return response

    @app.exception_handler(ValueError)
    async def value_error(request, exc):
        return JSONResponse({"error": str(exc)}, status_code=409)

    @app.post("/api/login")
    async def login(request: Request):
        body = await request.json()
        if not hmac.compare_digest(str(body.get("token", "")), key):
            raise HTTPException(401, "Invalid server token")
        if len(sessions) > 100:
            raise HTTPException(429, "Session limit")
        token = secrets.token_urlsafe(32)
        sessions.add(token)
        response = JSONResponse({"ok": True})
        response.set_cookie("station_session", token, httponly=True, samesite="strict")
        return response


def _register_station(app, station):
    @app.get("/api/station/state")
    def state():
        return station.state()

    @app.post("/api/station/lease")
    def lease(request: Request):
        return station.lease(request.cookies["station_session"])

    @app.post("/api/station/{operation}")
    async def operation(operation: str, request: Request):
        body = await request.json()
        return station.submit(operation, body, request.cookies["station_session"])

    @app.get("/api/operations/{operation_id}")
    def operation_result(operation_id: str):
        result = station.operations.get(operation_id)
        if result is None:
            raise HTTPException(404, "Unknown operation")
        return {k: v for k, v in result.items() if k != "fingerprint"}

    @app.get("/api/events")
    def events(after: int = 0):
        return station.events.after(after)

    @app.get("/api/cameras/{camera}.jpg")
    def camera(camera: str):
        if not station.media or camera not in ("head", "left_wrist", "right_wrist"):
            raise HTTPException(404, "Camera unavailable")
        return Response(station.media.jpeg(camera), media_type="image/jpeg")

    @app.post("/api/internal/capture")
    def capture():
        if not station.media:
            raise HTTPException(503, "Camera unavailable")
        return station.media.capture()


def _register_runs(app, station, run_path):
    @app.get("/api/runs")
    def runs():
        result = []
        root = Path(station.config["runs"])
        if root.exists():
            for path in sorted(root.iterdir(), reverse=True)[:100]:
                if not path.is_dir():
                    continue
                summary = path / "summary.json"
                result.append(
                    dict(
                        id=path.name,
                        metadata=read_metadata(path),
                        can_continue=can_continue(path),
                        summary=json.loads(summary.read_text()) if summary.exists() else None,
                        video=(path / "video/frames.jsonl").exists(),
                    )
                )
        return result

    @app.post("/api/runs/{run_id}/metadata")
    async def edit_metadata(run_id: str, request: Request):
        body = await request.json()
        result = annotate(run_path(run_id), body.get("name"), body.get("description"))
        return result

    @app.get("/api/runs/{run_id}/conversation")
    def conversation(run_id: str, revision: str | None = None):
        from .conversation import detail

        value = detail(run_path(run_id))
        return {"unchanged": True} if revision == value.get("revision") else value

    @app.get("/api/runs/{run_id}/conversation/requests/{exchange}")
    def conversation_request(run_id: str, exchange: str):
        from .conversation import request_detail

        return request_detail(run_path(run_id), exchange)

    @app.get("/api/runs/{run_id}/conversation/media/{filename}")
    def conversation_media(run_id: str, filename: str):
        from .conversation import media_path

        return FileResponse(media_path(run_path(run_id), filename))

    @app.get("/api/runs/{run_id}/playback")
    def playback(run_id: str):
        from .playback import prepare

        return prepare(run_path(run_id), station.config.get("minimum_free_gb", 5))

    @app.get("/api/runs/{run_id}/data")
    def run_data(run_id: str):
        path = run_path(run_id)
        model = []
        for log in (path / "agent/result").glob("sessions/*/trajectory.jsonl"):
            model.extend(rows(log))
        control = rows(path / "controller/control.jsonl")
        payload = dict(
            model=model,
            exports=[
                dict(name=p.name, url=f"/api/runs/{run_id}/file/exports/{p.name}")
                for p in (path / "exports").glob("*.mp4")
                if not p.name.endswith(".partial.mp4")
            ],
            control=[r for r in control if r.get("event") != "feedback"],
            telemetry=rows(path / "telemetry.jsonl")
            or [
                dict(monotonic_s=r.get("monotonic_s"), state=r["state"])
                for r in control
                if r.get("event") == "feedback"
            ],
            frames=rows(path / "video/frames.jsonl"),
            snapshots=[
                str(p.relative_to(path)) for p in path.glob("service/artifacts/*") if p.suffix in (".jpg", ".png")
            ][:300],
        )
        return Response(
            gzip.compress(json.dumps(payload, ensure_ascii=False).encode(), compresslevel=1),
            media_type="application/json",
            headers={"Content-Encoding": "gzip"},
        )

    @app.get("/api/runs/{run_id}/file/{name:path}")
    def run_file(run_id: str, name: str):
        path = run_path(run_id)
        file = (path / name).resolve()
        if (
            not file.is_relative_to(path)
            or not file.is_file()
            or file.suffix not in (".mp4", ".json", ".jsonl", ".png", ".jpg")
        ):
            raise HTTPException(404, "Artifact unavailable")
        # Only experiment products, never environment files or arbitrary configuration secrets.
        if file.parts[len(path.parts)] not in ("video", "exports", "service", "controller") and name not in (
            "summary.json",
            "telemetry.jsonl",
            "panel-manifest.json",
        ):
            raise HTTPException(403, "Artifact not exposed")
        return FileResponse(file)


def _register_exports(app, station, run_path, exports):
    @app.post("/api/runs/{run_id}/exports")
    async def export(run_id: str, request: Request):
        path = run_path(run_id)
        if not (path / "summary.json").exists():
            raise ValueError("Export only after recording is finalized")
        if any(job["status"] == "running" for job in exports.values()):
            raise ValueError("One export at a time")
        body = await request.json()
        mode = body.get("mode", "all")
        if mode not in ("all", "motion"):
            raise ValueError("Unknown export mode")
        ident = uuid.uuid4().hex
        out = path / "exports"
        out.mkdir(exist_ok=True)
        destination = out / (ident + ".mp4")
        job = dict(id=ident, status="running", run_id=run_id, mode=mode, percent=0)
        exports[ident] = job

        def work():
            try:
                command = [sys.executable, "-m", "station_console.exports", str(path), str(destination), "--mode", mode]
                for key in ("start", "end"):
                    if body.get(key) is not None:
                        command += ["--" + key, str(float(body[key]))]
                result = subprocess.run(command, capture_output=True, text=True, timeout=7200)
                if result.returncode:
                    raise RuntimeError(result.stderr[-2000:])
                job.update(status="completed", percent=100, url=f"/api/runs/{run_id}/file/exports/{ident}.mp4")
            except Exception as exc:
                job.update(status="failed", error=str(exc))
            station.events.emit("export", **job)

        threading.Thread(target=work, daemon=True).start()
        return job

    @app.get("/api/exports")
    def export_jobs():
        for ident, job in exports.items():
            if job["status"] == "running":
                path = run_path(job["run_id"]) / "exports" / (ident + ".progress.json")
                if path.exists():
                    job.update(json.loads(path.read_text()))
        return list(exports.values())

    @app.get("/api/exports/{job_id}")
    def export_status(job_id: str):
        if job_id not in exports:
            raise HTTPException(404, "Unknown export")
        return exports[job_id]


def create_app(station, key):
    sessions = set()
    exports = {}
    static = Path(__file__).parent / "static"
    trace_hashes = []
    trace_static = None
    if station.config.get("trace_enabled", False):
        from viewer.trace_api import TRACE_STATIC_DIR

        trace_static = TRACE_STATIC_DIR
        for html in TRACE_STATIC_DIR.glob("*.html"):
            for script in re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", html.read_text(), re.S):
                if script.strip():
                    trace_hashes.append(
                        "'sha256-" + base64.b64encode(hashlib.sha256(script.encode()).digest()).decode() + "'"
                    )

    @asynccontextmanager
    async def lifespan(app):
        try:
            await asyncio.to_thread(station.start)
            yield
        finally:
            await asyncio.to_thread(station.close)

    app = FastAPI(lifespan=lifespan)

    _register_auth(app, station, key, sessions, trace_static, trace_hashes)

    _register_station(app, station)

    def run_path(run_id):
        root = Path(station.config["runs"]).resolve()
        path = (root / run_id).resolve()
        if path.parent != root or not path.is_dir():
            raise HTTPException(404, "Unknown run")
        return path

    _register_runs(app, station, run_path)

    _register_exports(app, station, run_path, exports)

    @app.get("/")
    def index():
        return FileResponse(static / "index.html")

    @app.get("/history")
    def history_page():
        return FileResponse(static / "history.html")

    if trace_static:
        app.mount(
            "/static/dashboard", StaticFiles(directory=trace_static.parent / "dashboard"), name="shared-dashboard"
        )
        app.mount("/static/fonts", StaticFiles(directory=trace_static.parent / "fonts"), name="shared-fonts")
        app.mount("/static/shared", StaticFiles(directory=trace_static.parent / "shared"), name="viewer-shared")
    if station.config.get("trace_enabled", False):
        from .trace import mount_trace

        mount_trace(app, Path(station.config["runs"]))
    app.mount("/static", StaticFiles(directory=static), name="static")
    return app


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--demo", action="store_true")
    p.add_argument("--token-file", type=Path, required=True)
    a = p.parse_args()
    config = json.loads(a.config.read_text())
    if not a.token_file.exists():
        a.token_file.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(a.token_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_urlsafe(32))
    if a.token_file.stat().st_mode & 0o077:
        raise ValueError("Token file must be private (chmod 600)")
    port = int(config.get("port", 18780))
    config["origin"] = f"http://127.0.0.1:{port}"
    station = Supervisor(config, a.output, demo=a.demo)
    print(json.dumps(dict(url=config["origin"], token_file=str(a.token_file), hardware_enabled=False)), flush=True)
    uvicorn.run(create_app(station, a.token_file.read_text().strip()), host="127.0.0.1", port=port, access_log=False)


if __name__ == "__main__":
    main()
