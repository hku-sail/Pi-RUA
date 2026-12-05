"""Isolated model workspace. Only a restricted RUA HTTP proxy and fixed model API leave the namespace."""

import argparse
import http.server
import json
import os
import re
import socketserver
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from i2rt_model_profiles import profile
from i2rt_pause_gate import PauseGate
from i2rt_provider_recovery import ProviderRecovery

from pi_rua.envs.adapters.i2rt.control import ControllerClient


def allowed_environment_path(method, path, *, dry_run=False):
    if method == "GET":
        return bool(
            re.fullmatch(
                r"/(info|state|outcome|records|snapshots/(latest|[A-Za-z0-9_-]+)|artifacts/[A-Za-z0-9_.-]+|requests/[A-Za-z0-9_-]+)(\?index=-?\d+)?",
                path,
            )
        )
    return method == "POST" and path in (
        "/captures",
        "/planning",
        "/previews",
        "/finish",
        *(() if dry_run else ("/steps",)),
    )


def validate_environment_origin(env_url):
    address = urlsplit(env_url)
    if (
        address.scheme != "http"
        or address.hostname != "127.0.0.1"
        or address.path
        or address.query
        or address.fragment
        or address.username
    ):
        raise ValueError("Environment must be a bare localhost HTTP origin")


def create_pause_gate(run_dir):
    gate = PauseGate(run_dir)
    if (run_dir / "continuation.json").exists():
        gate.set_recovery(False)
    return gate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release", type=Path, required=True, help="Release source directory")
    p.add_argument("--runtime", type=Path, required=True)
    p.add_argument("--env-url", required=True)
    p.add_argument("--controller-socket", type=Path, required=True)
    p.add_argument("--task-file", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--mode", choices=["commissioning", "manipulation"], default="commissioning")
    p.add_argument("--model-profile", default="deepseek")
    args = p.parse_args()
    validate_environment_origin(args.env_url)
    selected = profile(args.model_profile, require_key=not args.dry_run)
    key = os.environ.get(selected["key_env"])
    args.output.mkdir(parents=True, exist_ok=False)
    result = args.output / "result"
    result.mkdir()
    audit, lock = [], threading.Lock()
    gate = create_pause_gate(args.output.parent)
    recovery = ProviderRecovery(args.output.parent, gate)

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def forward(self):
            env = self.path.startswith("/env/")
            path = self.path[4:] if env else self.path
            if env:
                if not allowed_environment_path(self.command, path, dry_run=args.dry_run):
                    self.send_error(403)
                    return
                target = args.env_url + path
                headers = {k: v for k, v in self.headers.items() if k.lower() in ("content-type", "x-episode-id")}
            else:
                if args.dry_run or self.command != "POST" or path not in ("/responses", "/v1/responses"):
                    self.send_error(403)
                    return
                target = selected["base_url"].rstrip("/") + "/responses"
                headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
            size = int(self.headers.get("Content-Length", "0"))
            if size < 0 or size > 64 * 1024 * 1024 or self.headers.get("Transfer-Encoding"):
                self.send_error(413)
                return
            payload = self.rfile.read(size)
            streaming_wait = False
            while True:
                admission = gate.enter(model=not env, method=self.command, path=path)
                if admission != "wait":
                    break
                if not streaming_wait:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    streaming_wait = True
                try:
                    self.wfile.write(b": operator pause; waiting for resume\n\n")
                    self.wfile.flush()
                except OSError:
                    return
                time.sleep(1)
            if admission:
                data = json.dumps(
                    {
                        "error": {
                            "code": "operator_pause",
                            "message": admission,
                            "execution_status": "not_started",
                            "details": {},
                        }
                    }
                ).encode()
                self.send_response(409)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                self.close_connection = True
                return
            with lock:
                if not env and sum(x["kind"] == "model" for x in audit) >= 100:
                    self.send_error(429)
                    gate.leave(method=self.command, path=path, success=False)
                    return
                record = dict(
                    kind="environment" if env else "model", path=path, method=self.command, bytes=size, time=time.time()
                )
                audit.append(record)
            if not env:
                if not streaming_wait:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()

                def write(data):
                    self.wfile.write(data)
                    self.wfile.flush()

                success = False
                try:
                    success = recovery.run(
                        target,
                        headers,
                        payload,
                        lambda: write(b": model request pending; station status has details\n\n"),
                        write,
                        record,
                    )
                finally:
                    gate.leave(method=self.command, path=path, success=success)
                    self.close_connection = True
                return
            try:
                with httpx.Client(trust_env=False, timeout=300) as client:
                    with client.stream(self.command, target, headers=headers, content=payload) as response:
                        record["status"] = response.status_code
                        if not streaming_wait:
                            self.send_response(response.status_code)
                            self.send_header("Content-Type", response.headers.get("Content-Type", "application/json"))
                            self.send_header("Connection", "close")
                            self.end_headers()
                        elif response.status_code >= 400:
                            self.wfile.write(
                                b'event: error\ndata: {"error":{"message":"Provider request failed after pause","type":"provider_error"}}\n\n'
                            )
                            return
                        for data in response.iter_bytes():
                            self.wfile.write(data)
                            self.wfile.flush()
            except Exception as exc:
                record["error"] = type(exc).__name__
            finally:
                gate.leave(
                    method=self.command, path=path, success=record.get("status", 500) < 400 and "error" not in record
                )
                self.close_connection = True

        do_GET = forward
        do_POST = forward

    class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True

    runtime = args.runtime.resolve()
    base = subprocess.check_output(
        [str(runtime / ".venv/bin/python"), "-c", "import sys;print(sys.base_prefix)"], text=True
    ).strip()
    with tempfile.TemporaryDirectory(prefix="rua-agent-") as temp:
        server = Server(str(Path(temp) / "agent.sock"), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--clearenv"]
        for path in ("/usr", "/lib", "/lib64"):
            cmd += ["--ro-bind", path, path]
        cmd += [
            "--symlink",
            "usr/bin",
            "/bin",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--dir",
            "/home/agent",
        ]
        for origin, destination in [
            ("/etc/passwd", "/etc/passwd"),
            (base, base),
            (runtime / ".venv", "/runtime/.venv"),
            (args.release.resolve(), "/app"),
            (temp, "/bridge"),
            (args.task_file.resolve(), "/task.txt"),
        ]:
            cmd += ["--ro-bind", str(origin), str(destination)]
        cmd += ["--bind", str(result.resolve()), "/output", "--chdir", "/output"]
        for name, value in {
            "HOME": "/home/agent",
            "PATH": "/runtime/.venv/bin:/usr/bin:/bin",
            "PYTHONPATH": "/app/src",
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "LANG": "C.UTF-8",
        }.items():
            cmd += ["--setenv", name, value]
        cmd += [
            "/runtime/.venv/bin/python",
            "/app/scripts/deployment/i2rt_agent.py",
            "--mode",
            args.mode,
            "--model-profile",
            args.model_profile,
        ]
        if args.dry_run:
            cmd += ["--dry-run"]
        code, proc = None, None
        try:
            with (args.output / "agent.log").open("w") as log:
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                code = proc.wait(timeout=2580 if args.mode == "manipulation" else 1380)
        finally:
            if proc and proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
            # Agent errors, timeout and normal finish all brake to HOLD. No automatic re-enable/retry.
            try:
                client = ControllerClient(args.controller_socket)
                client.stop()
                client.close()
            finally:
                gate.close()
                server.shutdown()
                server.server_close()
                (args.output / "proxy-audit.json").write_text(json.dumps(audit, indent=2))
        raise SystemExit(code or 0)


if __name__ == "__main__":
    main()
