"""Agent-side runner inside the isolated i2rt commissioning sandbox."""

import argparse
import json
import socket
import socketserver
import threading
from pathlib import Path

import httpx
import yaml
from i2rt_model_profiles import profile

from pi_rua.core.resolver import resolve_harness
from pi_rua.embodied.registry import default_tool_config_registry
from pi_rua.interfaces.config import AgentConfig, SessionConfig
from pi_rua.interfaces.session import Session
from pi_rua.runtime.artifacts.assets import freeze_assets


class Relay(socketserver.BaseRequestHandler):
    def handle(self):
        upstream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        upstream.connect("/bridge/agent.sock")

        def pipe(src, dst):
            try:
                while data := src.recv(65536):
                    dst.sendall(data)
            except OSError:
                pass
            finally:
                try:
                    dst.shutdown(socket.SHUT_WR)
                except OSError:
                    pass

        thread = threading.Thread(target=pipe, args=(self.request, upstream), daemon=True)
        thread.start()
        pipe(upstream, self.request)
        thread.join(timeout=2)
        upstream.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--mode", choices=["commissioning", "manipulation"], default="commissioning")
    p.add_argument("--model-profile", default="deepseek")
    args = p.parse_args()
    selected = profile(args.model_profile)
    assert [n for _, n in socket.if_nameindex()] == ["lo"]
    assert not Path("/dev/bus/usb").exists()
    assert not (Path.home() / ".ssh").exists()

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    bridge = Server(("127.0.0.1", 18080), Relay)
    threading.Thread(target=bridge.serve_forever, daemon=True).start()
    protocol = yaml.safe_load(Path("/app/configs/protocols/i2rt_manipulation.yaml").read_text())
    resolved = resolve_harness(protocol, tool_registry=default_tool_config_registry())
    freeze_assets(resolved, workspace_root="/app", run_dir=Path("/output/bundle"))
    session = None
    try:
        session = Session(
            SessionConfig(
                integration="i2rt",
                no_sam3=True,
                env_url="http://127.0.0.1:18080/env",
                harness_spec="/output/bundle/resolved_harness.json",
                output_dir="/output/sessions",
                instruction=Path("/task.txt").read_text(),
                agent=AgentConfig(
                    model=selected["model"],
                    reasoning_effort="high",
                    provider_url="http://127.0.0.1:18080",
                    provider_profile="passthrough.responses",
                    api_key="host-proxy-placeholder",
                    provider_timeout_s=120,
                    provider_retries=0,
                    model_context_window=selected["context_window"],
                    agent_python="/runtime/.venv/bin/python",
                ),
            )
        ).start()
        info = httpx.get("http://127.0.0.1:18080/env/info", trust_env=False).json()
        if info["metadata"]["mode"] != "live_" + args.mode:
            raise RuntimeError("Protocol/service execution mode mismatch")
        # Deployment policy for the existing per-session Codex home. No shared backend changes.
        codex_home = session.session_dir / ".codex"
        codex_home.mkdir(exist_ok=True)
        (codex_home / "config.toml").write_text(
            "[model_providers.pi_rua_proxy]\n"
            "supports_websockets = false\nrequest_max_retries = 0\nstream_max_retries = 0\n"
        )
        prompt = session.prompt
        (session.session_dir / "model-system.md").write_text(prompt.system)
        (session.session_dir / "model-user.md").write_text(prompt.user)
        if args.dry_run:
            capture = session.tools.call("capture_scene", {})
            if not capture.success:
                raise RuntimeError(capture.error)
            skills = json.loads((session.session_dir / "effective_skills.json").read_text())["effective_skills"]
            if not skills:
                raise RuntimeError("Skills enabled but catalog empty")
            for entry in skills:
                result = session.tools.call("read_skill", dict(path=entry["name"]))
                if not result.success:
                    raise RuntimeError(result.error)
                for reference in entry["references"]:
                    result = session.tools.call("read_skill", dict(path=reference))
                    if not result.success:
                        raise RuntimeError(result.error)
            session.tools.call("finish", dict(summary="No-model commissioning protocol preflight; no action requested"))
        else:
            result = session.run_agent()
            if getattr(result, "error", None):
                raise RuntimeError(str(result.error))
        Path("/output/completed.json").write_text(
            json.dumps(dict(dry_run=args.dry_run, session=str(session.session_dir)))
        )
    finally:
        if session:
            session.close()
        bridge.shutdown()
        bridge.server_close()


if __name__ == "__main__":
    main()
