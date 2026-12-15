"""Tests for Pi Agent (`pi_agent_responses` / `.pi_agent`) support in viewer."""

from __future__ import annotations

import gzip
import io
import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
from viewer.media import _DISCOVER_SKIP_DIRS, discover
from viewer.server import create_app
from viewer.study_builder import read_workdir_wire_request, resolve_exchange_root


def _write_png(path: Path, rgb: tuple[int, int, int] = (40, 130, 220)) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    img = Image.new("RGB", (32, 32))
    img.paste(rgb, (0, 0, 32, 32))
    img.save(buf, format="PNG")
    raw = buf.getvalue()
    path.write_bytes(raw)
    return raw


def _make_pi_agent_workdir(root: Path, name: str = "exp_pi_agent_trace") -> tuple[Path, Path]:
    run = root / name
    task = "libero-spatial-0"
    ep_id = f"{task}_repeat00"
    att = run / "episodes" / ep_id / "attempt_001"
    sess = att / "artifacts" / "runs" / "session_001"
    sess.mkdir(parents=True)

    (run / "experiment.json").write_text(
        json.dumps(
            {
                "name": name,
                "benchmark": "libero",
                "protocol": {"name": "libero_v2", "agent": {"backend": "pi_agent"}},
                "model": {"model": "gpt-5.4", "agent_backend": "pi_agent"},
            }
        ),
        encoding="utf-8",
    )
    (run / "manifest.json").write_text(
        json.dumps(
            {
                "benchmark": "libero",
                "model": {"model": "gpt-5.4", "agent_backend": "pi_agent"},
                "baseline": {"name": "libero_v2"},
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
                "elapsed_s": 8.5,
                "native_result": {"accepted": True, "task_success": True},
            }
        ),
        encoding="utf-8",
    )
    (att / "outcome.json").write_text(
        json.dumps({"decision": {"classification": "success", "retry_permission": "deny"}}),
        encoding="utf-8",
    )
    (att / "archive_commit.json").write_text(
        json.dumps(
            {
                "all_required_committed": True,
                "outputs": {"raw": {"state": "committed", "artifact_dir": str(att / "artifacts")}},
            }
        ),
        encoding="utf-8",
    )

    _write_png(sess / "images" / "obs_01.png")
    (sess / ".pi_agent").mkdir(parents=True, exist_ok=True)
    (sess / ".pi_agent" / "models.json").write_text('{"providers":{}}\n', encoding="utf-8")
    (sess / "result.json").write_text(
        json.dumps(
            {
                "task": task,
                "model": "gpt-5.4",
                "accepted": True,
                "task_success": True,
                "steps": 12,
                "elapsed_s": 8.5,
                "agent_message": "Picked up the bowl.",
            }
        ),
        encoding="utf-8",
    )
    (sess / "trajectory.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"type": "SessionStart", "agent_backend": "pi_agent", "model": "gpt-5.4"}),
                json.dumps({"type": "ToolCall", "call_id": "call_1", "tool_name": "capture_scene", "timestamp": 1.0}),
                json.dumps(
                    {
                        "type": "ToolResult",
                        "call_id": "call_1",
                        "tool_name": "capture_scene",
                        "success": True,
                        "output": {"ok": True, "snapshot_id": "snap_01", "native_steps": 1},
                        "images": [{"camera": "agentview", "path": "images/obs_01.png"}],
                        "timestamp": 1.5,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Exchange 1: raw pi_agent request + response.pi_agent.body.gz fallback + effective provider request
    ex1 = sess / "pi_agent_responses" / "exchange_0001"
    ex1.mkdir(parents=True)
    (ex1 / "meta.json").write_text(
        json.dumps({"index": 1, "http_status": 200, "complete": True}),
        encoding="utf-8",
    )
    raw_req1 = {
        "model": "gpt-5.4",
        "instructions": "You are a robot controller.",
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Pick the bowl."}]}],
        "pi_client_marker": "raw_pi_agent_request",
    }
    eff_req1 = {
        "model": "gpt-5.4",
        "instructions": "You are a robot controller.",
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Pick the bowl."}]}],
        "pi_client_marker": "effective_provider_request",
    }
    resp1 = {
        "id": "resp_pi_1",
        "status": "completed",
        "output": [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Check scene first."}]},
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1|fc_1",
                "name": "capture_scene",
                "arguments": "{}",
            },
        ],
    }
    (ex1 / "request.pi_agent.json.gz").write_bytes(gzip.compress(json.dumps(raw_req1).encode("utf-8")))
    (ex1 / "request.provider.json.gz").write_bytes(gzip.compress(json.dumps(eff_req1).encode("utf-8")))
    (ex1 / "response.pi_agent.body.gz").write_bytes(gzip.compress(json.dumps(resp1).encode("utf-8")))

    # Exchange 2: tool result with bare call_1 matching call_1|fc_1 + image ref -> final assistant message
    ex2 = sess / "pi_agent_responses" / "exchange_0002"
    ex2.mkdir(parents=True)
    (ex2 / "meta.json").write_text(
        json.dumps({"index": 2, "http_status": 200, "complete": True}),
        encoding="utf-8",
    )
    req2 = {
        "model": "gpt-5.4",
        "instructions": "You are a robot controller.",
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Pick the bowl."}]},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Check scene first."}]},
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1|fc_1",
                "name": "capture_scene",
                "arguments": "{}",
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": [
                    {"type": "input_text", "text": json.dumps({"ok": True, "snapshot_id": "snap_01"})},
                    {
                        "type": "input_image",
                        "image_url": {"$pi_rua_image": "images/obs_01.png", "media_type": "image/png"},
                    },
                ],
            },
        ],
    }
    resp2 = {
        "id": "resp_pi_2",
        "status": "completed",
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Picked up the bowl."}],
            }
        ],
    }
    (ex2 / "request.pi_agent.json.gz").write_bytes(gzip.compress(json.dumps(req2).encode("utf-8")))
    (ex2 / "response.body.gz").write_bytes(gzip.compress(json.dumps(resp2).encode("utf-8")))

    return run, sess


class TestPiAgentViewerSupport(unittest.TestCase):
    def test_resolve_exchange_root_and_wire_request_fallbacks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, sess = _make_pi_agent_workdir(root)

            ex_root, is_claude = resolve_exchange_root(sess)
            self.assertEqual(ex_root, sess / "pi_agent_responses")
            self.assertFalse(is_claude)

            listing = read_workdir_wire_request(sess, "ep_1", None)
            self.assertEqual(
                listing["files"],
                ["wire_0001.json", "wire_0001_effective.json", "wire_0002.json", "wire_0002_effective.json"],
            )

            raw_req = read_workdir_wire_request(sess, "ep_1", "wire_0001.json", raw=True)
            self.assertEqual(raw_req["pi_client_marker"], "raw_pi_agent_request")

            eff_req = read_workdir_wire_request(sess, "ep_1", "wire_0001_effective.json", raw=True)
            self.assertEqual(eff_req["pi_client_marker"], "effective_provider_request")

            preview_req2 = read_workdir_wire_request(sess, "ep_1", "wire_0002.json", raw=False)
            tool_out = preview_req2["input"][3]["output"]
            self.assertEqual(tool_out[1]["image_url"], "/media/ep_1/obs_01.png")

    def test_discover_skip_dirs_skips_claude_and_pi_agent_dirs(self) -> None:
        for dirname in (".claude", "claude_messages", ".pi_agent", "pi_agent_responses"):
            self.assertIn(dirname, _DISCOVER_SKIP_DIRS)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Place bogus result.json inside skipped dirs; discovery must ignore them
            for hidden_dir in (".pi_agent", "pi_agent_responses", ".claude", "claude_messages"):
                nested = root / "run_1" / hidden_dir / "nested"
                nested.mkdir(parents=True)
                (nested / "result.json").write_text('{"success":true}\n', encoding="utf-8")

            real_sess = root / "run_1" / "real_session"
            real_sess.mkdir(parents=True)
            (real_sess / "result.json").write_text('{"success":true}\n', encoding="utf-8")

            discovered = discover([root / "run_1"])
            self.assertEqual([d.name for d in discovered], ["real_session"])

    def test_trace_viewer_http_renders_pi_agent_responses_and_action_links(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run, _ = _make_pi_agent_workdir(Path(tmp))
            app = create_app(run, trace_only=True)
            with TestClient(app) as client:
                study_resp = client.get("/api/study")
                self.assertEqual(study_resp.status_code, 200)
                study = study_resp.json()
                self.assertEqual(len(study["episodes"]), 1)
                ep_summary = study["episodes"][0]
                self.assertEqual(ep_summary["model_calls"], 2)
                self.assertEqual(ep_summary["backend_calls"], 2)

                ep_id = ep_summary["episode"]
                detail_resp = client.get(f"/api/episodes/{ep_id}")
                self.assertEqual(detail_resp.status_code, 200)
                detail = detail_resp.json()
                msgs = detail["conversation"]["messages"]
                self.assertTrue(any(m["role"] == "system" and "You are a robot controller." in m["content"] for m in msgs))
                self.assertTrue(any(m["role"] == "assistant" and "Check scene first." in m["thinking"] for m in msgs))
                self.assertTrue(any(m["role"] == "assistant" and "Picked up the bowl." in m["content"] for m in msgs))

                # Action link bridges pipe-suffixed call_1|fc_1 to bare call_1 tool receipt
                action_links = detail["conversation"]["action_links"]
                self.assertEqual(len(action_links), 1)
                self.assertEqual(action_links[0]["name"], "capture_scene")
                self.assertIsNotNone(action_links[0]["tool_index"])

                # Requests API returns wire_0001.json from request.pi_agent.json.gz
                reqs_list = client.get(f"/api/episodes/{ep_id}/requests").json()
                self.assertIn("wire_0001.json", reqs_list["files"])
                req_1 = client.get(f"/api/episodes/{ep_id}/requests/wire_0001.json").json()
                self.assertEqual(req_1["pi_client_marker"], "raw_pi_agent_request")


if __name__ == "__main__":
    unittest.main()
