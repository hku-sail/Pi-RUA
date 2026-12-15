import base64
import gzip
import hashlib
import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
from unittest.mock import Mock

import httpx

from pi_rua.core.spec import ExecutionPolicy, MemoryOptions
from pi_rua.embodied.manipulation.memory import (
    ManipulationMemoryAdapter,
    extract_round,
    inspect_manipulation_liveness,
    is_effective_release_record,
    is_empty_grasp_arm,
    keyframes_legacy,
    keyframes_v2,
)
from pi_rua.runtime.context.history import ContextRequest, create_context_policy
from pi_rua.runtime.context.memory.auxiliary import AuxiliaryWriter, InvalidNotes
from pi_rua.runtime.context.memory.checkpoints import Checkpoints
from pi_rua.runtime.context.memory.evidence import extract_json_payload
from pi_rua.runtime.context.memory.rounds import split_rounds


def _latest_step_budget(items, start):
    lv = inspect_manipulation_liveness(items, start)
    return (lv.remaining_steps, lv.total_steps)


def history(n):
    items = [{"role": "user", "content": "Turn on the stove"}]
    for i in range(1, n + 1):
        items.append({"type": "reasoning", "content": [{"type": "reasoning_text", "text": "private"}]})
        for call in ("a", "b"):
            items.append({"type": "function_call", "name": "move", "arguments": "{}",
                          "call_id": f"{call}{i}"})
        for call in ("b", "a"):
            value = {"call_ok": False, "snapshot_id": f"s{i}", "remaining_steps": 70,
                     "feedback": {"stop_reason": "stalled"}, "image_cameras": ["agentview"]}
            url = "data:image/png;base64," + base64.b64encode(str(i).encode()).decode()
            items.append({"type": "function_call_output", "call_id": f"{call}{i}",
                          "output": [{"type": "input_image", "image_url": url},
                                     {"type": "input_text", "text": json.dumps(value)}]})
    return items


class Stub:
    def __init__(self):
        self.calls = []

    def generate(self, *, role, parts, facts, through, **other):
        assert "private" not in str(parts)
        self.calls.append((role, through))
        return {"entries": [{"id": next(reversed(facts)), "kind": "open", "note": "Check contact."}],
                "through_round": through, "exchange_id": f"{role}-{through}"}


class TestMemory(unittest.TestCase):
    def test_all_modes_share_boundaries_and_frames(self):
        items = history(40)
        root = 1
        for count, cut in ((24, 16), (25, 16), (40, 32)):
            frames = []
            for mode in ("facts", "notes", "summary"):
                with self.subTest(count=count, mode=mode), TemporaryDirectory() as directory:
                    aux = Stub()
                    p = create_context_policy(
                        "memory",
                        domain_adapter=ManipulationMemoryAdapter(),
                        directory=directory,
                        mode=mode,
                        auxiliary=aux,
                    )
                    request = ContextRequest({"input": items[:root + count*5]})
                    with ThreadPoolExecutor(2) as pool:
                        results = list(pool.map(p.select, [request, request]))
                    d = results[0]
                    self.assertEqual(d.request, results[1].request)
                    self.assertEqual(d.request.items[2:], request.items[root + cut*5:])
                    self.assertEqual(d.options["cutoff"], cut)
                    frames.append(d.request.items[1]["content"][1:])
                    self.assertEqual(len(frames[-1]), 2)
                    self.assertNotIn(f"s{cut + 1}\"", str(d.request.items[1]))
                    self.assertEqual(len(aux.calls), len(set(aux.calls)))
                    checkpoint = json.loads(next(Path(directory).rglob("handoff-*.json")).read_text())
                    if mode != "facts":
                        self.assertEqual(checkpoint["exchange_ids"][-1], f"{'note' if mode=='notes' else 'summary'}-{cut}")
            self.assertEqual(frames[0], frames[1])
            self.assertEqual(frames[1], frames[2])

    def test_partial_round_native_and_controls(self):
        items = history(24)
        with TemporaryDirectory() as directory:
            p = create_context_policy("memory", directory=directory, mode="facts")
            self.assertFalse(p.select(ContextRequest({"input": items[:-1]})).truncated)
            self.assertFalse(p.select(ContextRequest({"input": items}, preserve_history=True)).truncated)
            interrupted = [*items[:-1], {"role": "user", "content": "Keep going."}, items[-1]]
            self.assertEqual(split_rounds(interrupted).start, len(interrupted))
            self.assertFalse(p.select(ContextRequest({"input": interrupted})).truncated)
            reset = [*items, {"role": "developer", "content": "Updated instructions"}, *history(2)]
            self.assertFalse(p.select(ContextRequest({"input": reset})).truncated)
            controls = [*items, {"type": "compaction", "encrypted_content": "opaque"},
                        {"type": "additional_tools", "tools": []}]
            self.assertEqual(split_rounds(controls).start, len(controls))
            with self.assertRaises(ValueError):
                split_rounds([{"type": "function_call", "call_id": []}])
            with self.assertRaisesRegex(ValueError, "Unpaired"):
                split_rounds([items[-1]])
        self.assertNotIn("memory", ExecutionPolicy().model_dump())
        with self.assertRaises(ValueError):
            ExecutionPolicy(context_policy="memory", memory={"mode": "notes", "keep_recent": 7})

    def test_auxiliary_retry_and_provenance(self):
        def reply(eid):
            doc = {"notes": [{"id": eid, "kind": "observed", "note": "The drawer stopped."}]}
            text = {"type": "output_text", "text": json.dumps(doc)}
            return SimpleNamespace(status=200, body=json.dumps({
                "status": "completed", "output": [{"type": "message", "content": [text]}]}).encode())

        with TemporaryDirectory() as directory:
            store = Checkpoints(directory)
            client = Mock()
            aux = AuxiliaryWriter(client, None, MemoryOptions(mode="notes"))
            args = dict(role="note", prompt="Update.", parts=[], task="Open the drawer.",
                        facts={"r1.1"}, store=store, through=1)
            client.request.side_effect = [reply("r9.1"), reply("r1.1")]
            result = aux.generate(**args)
            self.assertEqual(result["entries"][0]["id"], "r1.1")
            self.assertEqual(len(list(Path(directory).glob("note-*.json"))), 2)
            body = client.request.call_args.args[0]
            self.assertEqual(body["tools"], [])
            self.assertEqual(body["reasoning"]["effort"], "none")
            client.request.side_effect = [reply([]), reply("r2.1")]
            with self.assertRaises(InvalidNotes):
                aux.generate(**args)

    def test_gateway_routes_aux_and_actor_separately(self):
        from pi_rua.runtime.artifacts.store import ArtifactStore
        from pi_rua.runtime.provider.gateway import ProviderGateway

        received = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append(body)
                notes = {"notes": [{"id": "r1.1", "kind": "observed", "note": "Motion stalled."}]}
                text = json.dumps(notes) if body.get("text") else "Continue"
                value = json.dumps({"status": "completed", "output": [{"type": "message",
                                    "content": [{"type": "output_text", "text": text}]}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(value)))
                self.end_headers()
                self.wfile.write(value)

            def log_message(self, *args):
                pass

        with TemporaryDirectory() as directory, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as upstream:
            server = Thread(target=upstream.serve_forever, daemon=True)
            server.start()
            artifacts = ArtifactStore(directory)
            gateway = ProviderGateway(f"http://127.0.0.1:{upstream.server_port}", artifacts=artifacts,
                                      trace_dir=Path(directory) / "codex_responses",
                                      context_policy="memory", context_options={"mode": "summary"},
                                      request_timeout_s=3)
            try:
                url = gateway.start() + "/responses"
                inputs = history(24)
                with httpx.Client(trust_env=False) as client:
                    response = client.post(url, json={"model": "actor", "input": inputs, "stream": False})
                    invalid = client.post(url, json={"model": "actor", "input": [inputs[-1]], "stream": False})
                    self.assertEqual(invalid.status_code, 422)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual([b["model"] for b in received], ["deepseek-flash", "actor"])
                self.assertEqual(received[0]["tools"], [])
                self.assertEqual(received[1]["input"][2:], inputs[81:])
                self.assertEqual(len(list(Path(directory).rglob("handoff-*.json"))), 1)
            finally:
                gateway.stop()
                artifacts.close()
                upstream.shutdown()
                server.join()

    def test_gateway_decoupled_from_memory_and_releases_aux_client_on_close(self):
        import ast

        from pi_rua.runtime.provider import gateway as gateway_mod
        from pi_rua.runtime.provider.gateway import ProviderGateway
        from pi_rua.runtime.provider.registry import build_provider_adapter

        tree = ast.parse(Path(gateway_mod.__file__).read_text(encoding="utf-8"))
        memory_literals = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and node.value == "memory"
        ]
        self.assertEqual(memory_literals, [], "gateway.py must not hardcode 'memory' context_policy branches")

        with TemporaryDirectory() as directory:
            from pi_rua.runtime.artifacts.store import ArtifactStore

            # Validation still enforced by MemoryPolicy via ContextPolicyRuntime
            with self.assertRaisesRegex(ValueError, "trace directory"):
                ProviderGateway(
                    "http://127.0.0.1:9",
                    trace_dir=None,
                    context_policy="memory",
                    context_options={"mode": "facts"},
                )
            with self.assertRaisesRegex(ValueError, "override"):
                ProviderGateway(
                    "http://127.0.0.1:9",
                    trace_dir=None,
                    context_policy="memory",
                    context_options={"mode": "facts", "directory": directory},
                )
            artifacts = ArtifactStore(directory)
            try:
                with self.assertRaisesRegex(ValueError, "passthrough.responses"):
                    ProviderGateway(
                        "http://127.0.0.1:9",
                        artifacts=artifacts,
                        trace_dir=Path(directory) / "trace",
                        adapter=build_provider_adapter("sglang.responses", client_protocol="responses"),
                        context_policy="memory",
                        context_options={"mode": "summary"},
                    )

                gateway = ProviderGateway(
                    "http://127.0.0.1:9",
                    artifacts=artifacts,
                    trace_dir=Path(directory) / "codex_responses",
                    context_policy="memory",
                    context_options={"mode": "summary"},
                    request_timeout_s=3,
                )
                self.assertFalse(hasattr(gateway, "_aux_client"))
                self.assertFalse(hasattr(gateway, "_memory_writer"))

                policy = gateway._context_manager._policy
                aux_client = policy._owned_aux_client
                self.assertIsNotNone(aux_client)
                aux_client.cancel = Mock(wraps=aux_client.cancel)
                aux_client.close = Mock(wraps=aux_client.close)

                # Per-request authorization scope delegates cleanly to AuxiliaryWriter
                with gateway._context_manager.authorize("Bearer incoming-token"):
                    self.assertEqual(policy.auxiliary._incoming_auth.get(), "Bearer incoming-token")
                self.assertIsNone(policy.auxiliary._incoming_auth.get())

                gateway.close()
                self.assertTrue(aux_client._cancelled.is_set())
                self.assertGreaterEqual(aux_client.cancel.call_count, 1)
                aux_client.close.assert_called_once()
                self.assertIsNone(policy._owned_aux_client)
                # Closing again is a safe no-op
                gateway.close()
                aux_client.close.assert_called_once()

                # Started gateway releases owned aux client via ASGI lifespan on_close
                started_gw = ProviderGateway(
                    "http://127.0.0.1:9",
                    artifacts=artifacts,
                    trace_dir=Path(directory) / "codex_responses_started",
                    context_policy="memory",
                    context_options={"mode": "summary"},
                    request_timeout_s=3,
                )
                started_policy = started_gw._context_manager._policy
                started_aux = started_policy._owned_aux_client
                started_aux.close = Mock(wraps=started_aux.close)
                started_gw.start()
                started_gw.stop()
                started_aux.close.assert_called_once()
                self.assertIsNone(started_policy._owned_aux_client)

                # Externally supplied context_manager is NOT closed by gateway
                from pi_rua.runtime.context import ContextManager
                external_policy = create_context_policy("identity")
                external_cm = ContextManager(external_policy)
                external_cm.cancel = Mock()
                external_cm.close = Mock()
                ext_gw = ProviderGateway("http://127.0.0.1:9", context_manager=external_cm)
                ext_gw.close()
                external_cm.cancel.assert_not_called()
                external_cm.close.assert_not_called()

                # Init failure after policy creation still closes owned aux client
                created_aux: list[Mock] = []
                real_model_client = gateway_mod.ModelClient

                def _tracking_model_client(*args, **kwargs):
                    client = real_model_client(*args, **kwargs)
                    client.close = Mock(wraps=client.close)
                    created_aux.append(client)
                    return client

                from unittest.mock import patch
                with patch.object(gateway_mod, "ModelClient", side_effect=_tracking_model_client):
                    with self.assertRaisesRegex(ValueError, "ArtifactStore"):
                        ProviderGateway(
                            "http://127.0.0.1:9",
                            artifacts=None,
                            trace_dir=Path(directory) / "no_artifacts",
                            context_policy="memory",
                            context_options={"mode": "summary"},
                        )
                self.assertEqual(len(created_aux), 1)
                created_aux[0].close.assert_called_once()
            finally:
                artifacts.close()

    def test_qualified_keyframes_and_previous_measurements(self):
        blocks = []
        for n, tool_name in enumerate(("locate", "capture_scene", "move"), 1):
            call = {"type": "function_call", "call_id": str(n),
                    "name": "mcp__pi_rua__" + tool_name, "arguments": "{}"}
            payload = {"snapshot_id": f"s{n}", "geometry": {"valid": True}, "image_cameras": ["a", "b"]}
            frames = [{"type": "input_image", "image_url": "data:image/png;base64,YQ=="}]
            if tool_name == "capture_scene":
                frames.append({"type": "input_image", "image_url": "data:image/png;base64,Yg=="})
            output = {"type": "function_call_output", "call_id": str(n),
                      "output": [*frames, {"type": "input_text", "text": json.dumps(payload)}]}
            blocks.append(extract_round([call, output], n))
        labels, _ = keyframes_legacy(blocks)
        self.assertEqual([label["id"] for label in labels], ["r1.1", "r2.1", "r2.1", "r3.1"])
        from pi_rua.runtime.context.memory.writers.notes import update
        generate = Mock()
        update([], blocks[1:], prior_facts=blocks[0].facts, generate=generate)
        self.assertIn('"snapshot_id":"s1"', generate.call_args.kwargs["parts"][1]["text"])

    @unittest.skipUnless(os.environ.get("LIBERO_MEMORY_REPLAY"), "set LIBERO_MEMORY_REPLAY to a baseline archive")
    def test_baseline_archive(self):
        """Exercise real names, round boundaries and pixels without contacting the provider."""
        root = Path(os.environ["LIBERO_MEMORY_REPLAY"])
        workers = sorted(root.glob("worker_*"))
        self.assertEqual(len(workers), 12)
        for worker in workers:
            trace = next(worker.rglob("codex_responses"))
            for count in (24, 40):
                path = trace / f"exchange_{count:04d}/request.provider.json.gz"
                if not path.exists() and count == 40:
                    continue
                with gzip.open(path, "rt") as f:
                    body = json.load(f)
                items = body["input"]
                history = split_rounds(items)
                if count == 40 and (not body.get("tools") or len(history.ends) != count):
                    continue
                self.assertEqual(len(history.ends), count)
                images = []
                with TemporaryDirectory() as directory:
                    for mode in ("facts", "notes", "summary"):
                        p = create_context_policy("memory", directory=directory, mode=mode, auxiliary=Stub())
                        d = p.select(ContextRequest(body))
                        start = history.start
                        self.assertEqual(d.request.items[start + 1:], tuple(items[history.ends[count - 9]:]))
                        images.append(d.request.items[start]["content"][1:])
                    self.assertEqual(images[0], images[1])
                    self.assertEqual(images[1], images[2])
                    for label, image in zip(images[0][::2], images[0][1::2], strict=True):
                        ref = image["image_url"]["$pi_rua_image"]
                        raw = (trace.parent / ref).read_bytes()
                        self.assertEqual(json.loads(label["text"])["sha256"], hashlib.sha256(raw).hexdigest())

    def test_mcp_text_wrapper_unwrapping_in_evidence_and_step_budget(self):
        # 1. Codex MCP JSON list wrapper around structured JSON error payload
        wrapped_err = json.dumps([
            {"type": "text", "text": json.dumps({"call_ok": False, "error": "fixed orientation"})}
        ])
        ev_err = extract_round(
            [
                {"type": "function_call", "call_id": "c1", "name": "mcp__pi_rua__move", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": [{"type": "input_text", "text": wrapped_err}]},
            ],
            1,
        )
        self.assertFalse(ev_err.records[0].domain_payload["call_ok"])
        self.assertEqual(ev_err.records[0].domain_payload["error"], "fixed orientation")
        self.assertEqual(ev_err.facts["r1.1"]["call_ok"], False)
        self.assertEqual(ev_err.facts["r1.1"]["error"], "fixed orientation")

        # 2. Non-JSON error text inside MCP wrapper -> call_ok=False, error set, wrapper not leaked
        wrapped_syntax_err = json.dumps(
            {"type": "text", "text": "err: expected ',' or ']' at line 1 column 42 while parsing {\"arm\": \"left\"}"}
        )
        payload, plain = extract_json_payload([wrapped_syntax_err])
        self.assertEqual(payload, {})
        self.assertIsNotNone(plain)
        assert plain is not None
        self.assertTrue(plain.startswith("err: expected ',' or ']'"))
        ev_syntax = extract_round(
            [
                {"type": "function_call", "call_id": "c2", "name": "mcp__pi_rua__move", "arguments": "{bad"},
                {"type": "function_call_output", "call_id": "c2", "output": wrapped_syntax_err},
            ],
            2,
        )
        self.assertFalse(ev_syntax.records[0].domain_payload["call_ok"])
        self.assertIsNotNone(ev_syntax.records[0].domain_payload["error"])
        self.assertIn("err: expected ',' or ']'", ev_syntax.records[0].domain_payload["error"])
        self.assertTrue(ev_syntax.refresh)

        # 3. Wrapped read_skill JSON succeeds cleanly; raw markdown read_skill does not false-positive
        wrapped_skill = json.dumps({
            "type": "text",
            "text": json.dumps({"call_ok": True, "path": "grasp-geometry.md", "content": "# Guide\nAvoid error."}),
        })
        ev_skill = extract_round(
            [
                {"type": "function_call", "call_id": "c3", "name": "mcp__pi_rua__read_skill", "arguments": json.dumps({"path": "grasp-geometry.md"})},
                {"type": "function_call_output", "call_id": "c3", "output": [{"type": "input_text", "text": wrapped_skill}]},
                {"type": "function_call", "call_id": "c4", "name": "mcp__pi_rua__read_skill", "arguments": json.dumps({"path": "recovery.md"})},
                {"type": "function_call_output", "call_id": "c4", "output": [{"type": "input_text", "text": json.dumps({"type": "text", "text": "# Recovery\nHandle error gracefully."})}]},
            ],
            3,
        )
        self.assertTrue(ev_skill.records[0].domain_payload["call_ok"])
        self.assertEqual(ev_skill.records[0].domain_payload["skill_read"], "grasp-geometry")
        self.assertTrue(ev_skill.records[1].domain_payload["call_ok"])
        self.assertIsNone(ev_skill.records[1].domain_payload["error"])
        self.assertEqual(ev_skill.records[1].domain_payload["skill_read"], "recovery")

        # 4. _latest_step_budget unwraps MCP text wrapper cleanly
        wrapped_budget = json.dumps([
            {"type": "text", "text": json.dumps({"call_ok": True, "remaining_steps": 64, "state": {"native_steps": 236}})}
        ])
        items = [
            {"role": "user", "content": "Go"},
            {"type": "function_call", "call_id": "cb1", "name": "mcp__pi_rua__move", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "cb1", "output": [{"type": "input_text", "text": wrapped_budget}]},
        ]
        self.assertEqual(_latest_step_budget(items, 1), (64, 300))

    def test_is_empty_grasp_arm_contracts(self):
        # Reached -> empty
        self.assertTrue(is_empty_grasp_arm({"opening_status": "reached"}))
        # Fixed/unavailable -> never empty
        self.assertFalse(is_empty_grasp_arm({"opening_status": "unavailable", "gripper": 0.0}))
        # LIBERO pending: 0.0052m empty vs 0.014m non-empty
        self.assertTrue(is_empty_grasp_arm({"opening_status": "pending", "opening_m": 0.0052, "gripper": 0.10}))
        self.assertFalse(is_empty_grasp_arm({"opening_status": "pending", "opening_m": 0.014, "gripper": 0.175}))
        self.assertTrue(is_empty_grasp_arm({"opening_status": "pending", "gripper": 0.07}))
        # LIBERO thin-rim calibrated stalled -> NOT empty
        self.assertFalse(is_empty_grasp_arm({"opening_status": "stalled", "opening_m": 0.0109, "gripper": 0.14, "gripper_command": 0.0}))
        # RoboTwin uncalibrated floor (~0.182) vs held (0.374) vs RoboCasa (0.240)
        self.assertTrue(is_empty_grasp_arm({"opening_status": "stalled", "gripper": 0.182, "gripper_command": 0.0}))
        self.assertTrue(is_empty_grasp_arm({"opening_status": "pending", "gripper": 0.182, "gripper_command": 0.0}))
        self.assertFalse(is_empty_grasp_arm({"opening_status": "stalled", "gripper": 0.374, "gripper_command": 0.0}))
        self.assertFalse(is_empty_grasp_arm({"opening_status": "stalled", "gripper": 0.240, "gripper_command": 0.0}))
        # Opening command (> 0.1) is NOT a closing empty grasp
        self.assertFalse(is_empty_grasp_arm({"opening_status": "stalled", "gripper": 0.182, "gripper_command": 1.0}))

        # extract() preserves opening_m from feedback.arms[*].actual_opening_m / opening_m when metadata lacks it
        ev_fb_open = extract_round(
            [
                {"type": "function_call", "call_id": "fb1", "name": "mcp__pi_rua__grasp", "arguments": json.dumps({"arm": "arm"})},
                {
                    "type": "function_call_output",
                    "call_id": "fb1",
                    "output": [
                        {
                            "type": "input_text",
                            "text": json.dumps({
                                "call_ok": True,
                                "state": {"state_version": 2, "arms": {"arm": {"gripper": 0.175}}},
                                "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "pending", "actual_opening_m": 0.014}}},
                            }),
                        }
                    ],
                },
            ],
            1,
        )
        arm_info = ev_fb_open.records[0].domain_payload["arms"]["arm"]
        self.assertAlmostEqual(arm_info["opening_m"], 0.014)
        self.assertFalse(is_empty_grasp_arm(arm_info))

    def test_keyframes_v2_skips_empty_grasps_and_empty_reopen_releases(self):
        def _round(idx, tool, args, payload, img_tag):
            b64 = base64.b64encode(img_tag.encode("utf-8")).decode("ascii")
            return extract_round(
                [
                    {"type": "function_call", "call_id": f"c{idx}", "name": f"mcp__pi_rua__{tool}", "arguments": json.dumps(args)},
                    {
                        "type": "function_call_output",
                        "call_id": f"c{idx}",
                        "output": [
                            {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"},
                            {"type": "input_text", "text": json.dumps({**payload, "image_cameras": ["agentview"]})},
                        ],
                    },
                ],
                idx,
            )

        blocks = [
            _round(1, "capture_scene", {}, {"call_ok": True, "snapshot_id": "s1", "state": {"state_version": 0}}, "img_s1"),
            # r2: LIBERO pending empty grasp (0.0052m) -> NOT milestone
            _round(
                2,
                "grasp",
                {"arm": "arm"},
                {
                    "call_ok": True,
                    "snapshot_id": "s2",
                    "state": {"state_version": 1, "arms": {"arm": {"gripper": 0.10, "gripper_command": 0.0, "metadata": {"gripper_opening_m": 0.0052}}}},
                    "feedback": {"action": "grasp", "stop_reason": "requested_step_budget", "steps_executed": 10, "arms": {"arm": {"opening_status": "pending"}}},
                },
                "img_s2_empty_pending",
            ),
            # r3: release right after empty grasp -> empty reopen, MUST be skipped!
            _round(
                3,
                "release",
                {"arm": "arm"},
                {
                    "call_ok": True,
                    "snapshot_id": "s3",
                    "state": {"state_version": 2, "arms": {"arm": {"gripper": 0.99, "gripper_command": 1.0}}},
                    "feedback": {"action": "release", "stop_reason": "gripper_settled", "steps_executed": 6, "arms": {"arm": {"opening_status": "reached"}}},
                },
                "img_s3_empty_reopen",
            ),
            # r4: RoboTwin uncalibrated empty grasp (stalled, gripper=0.182, no opening_m) -> NOT milestone
            _round(
                4,
                "grasp",
                {"arm": "arm"},
                {
                    "call_ok": True,
                    "snapshot_id": "s4",
                    "state": {"state_version": 3, "arms": {"arm": {"gripper": 0.182, "gripper_command": 0.0}}},
                    "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "steps_executed": 8, "arms": {"arm": {"opening_status": "stalled"}}},
                },
                "img_s4_uncal_empty",
            ),
            # r5: release after uncalibrated empty grasp -> MUST be skipped!
            _round(
                5,
                "release",
                {"arm": "arm"},
                {
                    "call_ok": True,
                    "snapshot_id": "s5",
                    "state": {"state_version": 4, "arms": {"arm": {"gripper": 0.99, "gripper_command": 1.0}}},
                    "feedback": {"action": "release", "stop_reason": "gripper_settled", "steps_executed": 6, "arms": {"arm": {"opening_status": "reached"}}},
                },
                "img_s5_empty_reopen2",
            ),
            # r6: real non-empty grasp (stalled, gripper=0.374) -> KEPT in Slot M!
            _round(
                6,
                "grasp",
                {"arm": "arm"},
                {
                    "call_ok": True,
                    "snapshot_id": "s6",
                    "state": {"state_version": 5, "arms": {"arm": {"gripper": 0.374, "gripper_command": 0.0}}},
                    "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "steps_executed": 8, "arms": {"arm": {"opening_status": "stalled"}}},
                },
                "img_s6_real_grasp",
            ),
            # r7: release after real non-empty grasp -> KEPT in Slot M!
            _round(
                7,
                "release",
                {"arm": "arm"},
                {
                    "call_ok": True,
                    "snapshot_id": "s7",
                    "state": {"state_version": 6, "arms": {"arm": {"gripper": 0.99, "gripper_command": 1.0}}},
                    "feedback": {"action": "release", "stop_reason": "gripper_settled", "steps_executed": 6, "arms": {"arm": {"opening_status": "reached"}}},
                },
                "img_s7_real_release",
            ),
            # r8: redundant release right after r7 release -> MUST be skipped!
            _round(
                8,
                "release",
                {"arm": "arm"},
                {
                    "call_ok": True,
                    "snapshot_id": "s8",
                    "state": {"state_version": 7, "arms": {"arm": {"gripper": 0.99, "gripper_command": 1.0}}},
                    "feedback": {"action": "release", "stop_reason": "gripper_settled", "steps_executed": 4, "arms": {"arm": {"opening_status": "reached"}}},
                },
                "img_s8_redundant_release",
            ),
            # r9: cutoff move
            _round(
                9,
                "move",
                {"arm": "arm"},
                {"call_ok": True, "snapshot_id": "s9", "state": {"state_version": 8}},
                "img_s9_cutoff",
            ),
        ]

        labels, _ = keyframes_v2(
            blocks,
            preserve_initial_frame=True,
            max_keyframes=10,
            max_milestone_keyframes=4,
        )
        snaps = [lbl["snapshot"] for lbl in labels]
        self.assertEqual(snaps, ["s1", "s6", "s7", "s9"])

        # Defensive standalone release without prior grasp is NOT effective under conservative holding!
        standalone_blocks = [
            _round(1, "capture_scene", {}, {"call_ok": True, "snapshot_id": "s1", "state": {"state_version": 0}}, "st_s1"),
            _round(
                2,
                "release",
                {"arm": "arm"},
                {
                    "call_ok": True,
                    "snapshot_id": "s2_standalone_rel",
                    "state": {"state_version": 1, "arms": {"arm": {"gripper": 0.99}}},
                    "feedback": {"action": "release", "stop_reason": "opening_stalled", "steps_executed": 10},
                },
                "st_s2",
            ),
            _round(3, "move", {"arm": "arm"}, {"call_ok": True, "snapshot_id": "s3", "state": {"state_version": 2}}, "st_s3"),
        ]
        st_labels, _ = keyframes_v2(
            standalone_blocks,
            preserve_initial_frame=True,
            max_keyframes=6,
            max_milestone_keyframes=2,
        )
        self.assertEqual([lbl["snapshot"] for lbl in st_labels], ["s1", "s3"])
        self.assertFalse(is_effective_release_record(standalone_blocks[1].records[0].domain_payload, {}))
        self.assertFalse(is_effective_release_record(standalone_blocks[1].records[0].domain_payload, {"arm": False}))
        self.assertTrue(is_effective_release_record(standalone_blocks[1].records[0].domain_payload, {"arm": True}))

        # Consecutive pre-grasp releases without prior grasp + hard-failed grasp are ALL skipped
        pre_rel_blocks = [
            _round(1, "capture_scene", {}, {"call_ok": True, "snapshot_id": "p1", "state": {"state_version": 0}}, "p_s1"),
            _round(
                2,
                "release",
                {"arm": "arm"},
                {
                    "call_ok": True,
                    "snapshot_id": "p2_first_rel",
                    "state": {"state_version": 1, "arms": {"arm": {"gripper": 0.99}}},
                    "feedback": {"action": "release", "stop_reason": "gripper_settled", "steps_executed": 4, "arms": {"arm": {"opening_status": "reached"}}},
                },
                "p_s2",
            ),
            _round(
                3,
                "release",
                {"arm": "arm"},
                {
                    "call_ok": True,
                    "snapshot_id": "p3_second_rel",
                    "state": {"state_version": 2, "arms": {"arm": {"gripper": 0.99}}},
                    "feedback": {"action": "release", "stop_reason": "gripper_settled", "steps_executed": 4, "arms": {"arm": {"opening_status": "reached"}}},
                },
                "p_s3",
            ),
            _round(
                4,
                "grasp",
                {"arm": "arm"},
                {
                    "call_ok": True,
                    "snapshot_id": "p4_hard_fail_grasp",
                    "state": {"state_version": 3, "arms": {"arm": {"gripper": 0.50}}},
                    "feedback": {"action": "grasp", "stop_reason": "unsafe_motion", "steps_executed": 4, "arms": {"arm": {"opening_status": "pending"}}},
                },
                "p_s4",
            ),
            _round(5, "move", {"arm": "arm"}, {"call_ok": True, "snapshot_id": "p5", "state": {"state_version": 4}}, "p_s5"),
        ]
        pr_labels, _ = keyframes_v2(
            pre_rel_blocks,
            preserve_initial_frame=True,
            max_keyframes=6,
            max_milestone_keyframes=4,
        )
        self.assertEqual([lbl["snapshot"] for lbl in pr_labels], ["p1", "p5"])

        # Codex plain-text "unsupported call: ..." marks call_ok=False with error
        ev_unsup = extract_round(
            [
                {"type": "function_call", "call_id": "u1", "name": "crop_zoom", "arguments": "{}"},
                {
                    "type": "function_call_output",
                    "call_id": "u1",
                    "output": [{"type": "input_text", "text": "unsupported call: crop_zoom"}],
                },
            ],
            1,
        )
        self.assertFalse(ev_unsup.records[0].domain_payload["call_ok"])
        self.assertIn("unsupported call", ev_unsup.records[0].domain_payload["error"])

    def test_resolve_head_rounds_deferred_below_soft_watermark_and_notes_none_guard(self) -> None:
        """Regressions for M3 (no head-round image hashing below soft watermark) and L5 (notes None guard)."""
        import tempfile
        from unittest.mock import patch

        from pi_rua.runtime.context.history import ContextRequest, create_context_policy
        from pi_rua.runtime.context.policies import memory as mem_mod

        with tempfile.TemporaryDirectory() as tmp:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=Path(tmp),
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=500_000,
                hard_input_tokens=600_000,
                soft_images=100,
                hard_images=120,
                keep_recent=2,
                pin_head_max_rounds=2,
                pin_head_until_tool="crop_zoom",
            )
            # Non-data/ref external URL would fail _resolve_head_rounds if called prematurely below soft watermark.
            items = [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "task"}]},
                {"type": "function_call", "call_id": "c1", "name": "capture_scene", "arguments": "{}"},
                {
                    "type": "function_call_output",
                    "call_id": "c1",
                    "output": [
                        {"type": "input_text", "text": json.dumps({"call_ok": True, "snapshot_id": "s1", "state_version": 0})},
                        {"type": "input_image", "image_url": "https://example.com/frame.png"},
                    ],
                },
                {"type": "function_call", "call_id": "c2", "name": "move", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c2", "output": json.dumps({"call_ok": True, "state_version": 1})},
                {"type": "function_call", "call_id": "c3", "name": "move", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c3", "output": json.dumps({"call_ok": True, "state_version": 2})},
            ]
            req = ContextRequest(body={"input": items}, thread_id="t_low_wm")
            with patch.object(policy, "_resolve_head_rounds", side_effect=AssertionError("must not run below soft")):
                decision = policy.select(req)
            self.assertFalse(decision.truncated)
            self.assertEqual(decision.reason, "below_water_mark")
            # Unpatched call also succeeds without choking on the external URL below soft watermark.
            decision_unpatched = policy.select(req)
            self.assertFalse(decision_unpatched.truncated)
            self.assertEqual(decision_unpatched.reason, "below_water_mark")

            # L5: notes mode with missing note in store raises ValueError rather than TypeError
            notes_policy = create_context_policy(
                "memory",
                directory=Path(tmp) / "notes",
                mode="notes",
                auxiliary=object(),
            )
            store = mem_mod.Checkpoints(Path(tmp) / "notes" / "t_notes")
            note_items = [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "task"}]},
                {"type": "function_call", "call_id": "n1", "name": "move", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "n1", "output": json.dumps({"call_ok": True, "state_version": 1})},
            ]
            history = mem_mod.split_rounds(note_items)
            with self.assertRaises(ValueError) as ctx:
                notes_policy._handoff(store, "ckpt-1", "task", [], {}, 1, [], history)
            self.assertIn("Missing notes memory version", str(ctx.exception))

    def test_gateway_observe_response_usage_anthropic_cache_and_openai_no_double_count(self) -> None:
        """Regression for L3: Anthropic cache tokens sum into observed input_tokens without double-counting OpenAI."""
        from pi_rua.runtime.artifacts.store import ArtifactStore
        from pi_rua.runtime.context import ContextManager
        from pi_rua.runtime.provider.gateway import ProviderGateway

        observed: list[int] = []
        usage_payloads = [
            # 1. Anthropic split usage (input + cache_read + cache_creation)
            {"input_tokens": 100, "cache_read_input_tokens": 5000, "cache_creation_input_tokens": 400, "output_tokens": 20},
            # 2. Anthropic 100% cache hit (input_tokens == 0)
            {"input_tokens": 0, "cache_read_input_tokens": 6200, "output_tokens": 15},
            # 3. Omitted input_tokens with cache_read_input_tokens
            {"cache_read_input_tokens": 3100, "output_tokens": 10},
            # 4. OpenAI Responses API total input_tokens + input_tokens_details.cached_tokens (no double count)
            {"input_tokens": 8000, "input_tokens_details": {"cached_tokens": 6000}, "output_tokens": 25},
        ]
        idx = {"i": 0}

        class _UsageHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                u = usage_payloads[idx["i"]]
                idx["i"] += 1
                body = json.dumps({
                    "id": f"resp_{idx['i']}",
                    "object": "response",
                    "status": "completed",
                    "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]}],
                    "usage": u,
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        class _SpyPolicy:
            name = "spy"
            version = "1"
            options = {}

            def select(self, req):
                from pi_rua.runtime.context.history import ContextDecision
                return ContextDecision(
                    policy="spy",
                    version="1",
                    request=req,
                    truncated=False,
                    estimated_tokens_before=100,
                    estimated_tokens_after=100,
                    kept_item_ids=(),
                    dropped_item_ids=(),
                    reason="spy",
                )

            def observe_response_usage(self, *, thread_id, effective_items, input_tokens):
                observed.append(input_tokens)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _UsageHandler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with TemporaryDirectory() as tmp:
                store = ArtifactStore(Path(tmp))
                cm = ContextManager(policy=_SpyPolicy())
                gw = ProviderGateway(
                    f"http://127.0.0.1:{server.server_port}",
                    artifacts=store,
                    context_manager=cm,
                    request_timeout_s=3,
                )
                try:
                    url = gw.start() + "/responses"
                    with httpx.Client(trust_env=False) as client:
                        for n in range(len(usage_payloads)):
                            r = client.post(
                                url,
                                json={
                                    "model": "test-model",
                                    "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": f"hi {n}"}]}],
                                    "stream": False,
                                },
                                timeout=10.0,
                            )
                            self.assertEqual(r.status_code, 200, r.text)
                finally:
                    gw.stop()
        finally:
            server.shutdown()
            server.server_close()

        self.assertEqual(observed, [5500, 6200, 3100, 8000])
