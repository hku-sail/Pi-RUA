"""Unit tests for EventBus hardening, tool_contracts hardening, proprioception, env, and contracts."""

from __future__ import annotations

import threading
import unittest
import weakref
from collections.abc import Mapping, Sequence
from typing import Annotated

from pydantic import BaseModel, Field, ValidationError

from pi_rua.core.device_contracts import DeviceEpisodeInfo, parse_info
from pi_rua.core.env import sanitize_public_url, validate_non_secret_env_keys
from pi_rua.core.events import Event, EventBus, SessionOpened, ToolResult
from pi_rua.core.harness_spec import HarnessSpec
from pi_rua.core.integration_contracts import (
    NON_ACCEPTED_FAILURE_CATEGORIES,
    IntegrationSessionRuntimeState,
    IntegrationSpec,
    SensorCapabilitiesSpec,
    read_session_binding,
)
from pi_rua.core.proprioception import (
    JointLimitTightest,
    compute_revolute_joint_limits,
    sanitize_joint_limit_tightest,
)
from pi_rua.core.tool_contracts import (
    CANONICAL_TOOL_TAGS,
    TOOL_TAG_COMPLETION,
    TOOL_TAG_PHYSICAL,
    ToolConfigRegistry,
    ToolMetadata,
    ToolOutput,
    ToolProvider,
    _strictify_annotation,
    extract_tool_descriptors,
    tool,
)


class _ImageBox:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload


class EventsAndCoreCleanupTests(unittest.TestCase):
    def test_event_has_no_session_id_and_bus_history_fault_isolation_and_ordering(self) -> None:
        ev = SessionOpened(integration="robouse", instruction="pick cube")
        self.assertFalse(hasattr(ev, "session_id"))

        # retain_history=False drops payload references immediately and rejects replay().
        bus_no_hist = EventBus(retain_history=False)
        self.assertFalse(bus_no_hist.history_enabled)
        box = _ImageBox(b"png-bytes" * 100)
        box_ref = weakref.ref(box)
        bus_no_hist.emit(ToolResult(tool_name="capture_scene", output=box))
        del box
        self.assertIsNone(box_ref())
        with self.assertRaises(RuntimeError):
            bus_no_hist.replay()

        # retain_history=True with max_history enforces bounded replay and clear_history().
        bus_bounded = EventBus(retain_history=True, max_history=2)
        for i in range(4):
            bus_bounded.emit(SessionOpened(integration=f"int_{i}"))
        replayed = bus_bounded.replay()
        self.assertEqual([e.event_seq for e in replayed], [3, 4])
        bus_bounded.clear_history()
        self.assertEqual(bus_bounded.replay(), [])

        # Subscriber exception isolation + idempotent subscribe + reentrant emit.
        bus = EventBus(retain_history=False)
        received: list[int] = []

        def bad_handler(_event: Event) -> None:
            raise RuntimeError("subscriber boom")

        def good_handler(event: Event) -> None:
            received.append(event.event_seq)
            if event.event_seq == 1:
                bus.emit(SessionOpened(integration="nested"))

        bus.subscribe(bad_handler)
        bus.subscribe(good_handler)
        bus.subscribe(good_handler)  # idempotent
        bus.emit(SessionOpened(integration="root"))
        self.assertEqual(received, [1, 2])

        # Multi-threaded concurrent emits deliver strictly monotonic event_seq order to subscribers.
        bus_mt = EventBus(retain_history=False)
        seen_seqs: list[int] = []

        def record_seq(event: Event) -> None:
            seen_seqs.append(event.event_seq)

        bus_mt.subscribe(record_seq)
        barrier = threading.Barrier(4)

        def worker(idx: int) -> None:
            barrier.wait()
            for j in range(25):
                bus_mt.emit(SessionOpened(integration=f"t{idx}_{j}"))

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(seen_seqs, list(range(1, 101)))

    def test_tool_contracts_hardening(self) -> None:
        # 1. Canonical semantic tags & has_tag()
        self.assertEqual(len(CANONICAL_TOOL_TAGS), 6)
        meta = ToolMetadata(tags=frozenset({TOOL_TAG_PHYSICAL, TOOL_TAG_COMPLETION}))
        self.assertTrue(meta.has_tag(TOOL_TAG_PHYSICAL))
        self.assertFalse(meta.has_tag("nonexistent"))

        # 2. ToolOutput.to_dict() protects reserved keys from extra override (both internal & model wire)
        out = ToolOutput(
            success=False,
            error="real error",
            obs={"k": 1},
            extra={"call_ok": True, "success": True, "error": "fake", "obs": "fake", "custom": 42},
        )
        d = out.to_dict()
        self.assertNotIn("call_ok", d)
        self.assertFalse(d["success"])
        self.assertEqual(d["error"], "real error")
        self.assertEqual(d["obs"], {"k": 1})
        self.assertEqual(d["custom"], 42)
        d_model = out.to_dict(for_model=True)
        self.assertFalse(d_model["call_ok"])
        self.assertNotIn("success", d_model)
        self.assertEqual(d_model["error"], "real error")

        # 3. _strictify_annotation handles tuple[()], tuple[int, ...], Annotated[list[int], ...], dict[str, float]
        from pydantic import TypeAdapter

        self.assertEqual(_strictify_annotation(tuple[()]), tuple[()])
        var_tuple_adapter = TypeAdapter(_strictify_annotation(tuple[int, ...]))
        self.assertEqual(var_tuple_adapter.validate_python([1, 2, 3]), (1, 2, 3))
        with self.assertRaises(ValidationError):
            var_tuple_adapter.validate_python([True])

        ann_list_adapter = TypeAdapter(_strictify_annotation(Annotated[list[int], "meta"]))
        self.assertEqual(ann_list_adapter.validate_python([10, 20]), [10, 20])
        with self.assertRaises(ValidationError):
            ann_list_adapter.validate_python([False])

        dict_adapter = TypeAdapter(_strictify_annotation(dict[str, float]))
        self.assertEqual(dict_adapter.validate_python({"a": 1.5}), {"a": 1.5})
        with self.assertRaises(ValidationError):
            dict_adapter.validate_python({"a": True})

        # 4. Broken parameter annotation raises TypeError loudly
        class _BrokenProvider(ToolProvider):
            provider_id = "broken"

            @tool(description="Broken hint")
            def bad_tool(self, x: NonExistentTypeName) -> ToolOutput:  # type: ignore[name-defined]  # noqa: F821
                return ToolOutput()

        with self.assertRaises(TypeError):
            _BrokenProvider.declared_tool_specs_static()

        # 5. Empty ToolConfigRegistry has bool == False (__len__ truthiness) yet prevents silent fallback
        empty_reg = ToolConfigRegistry()
        self.assertFalse(bool(empty_reg))
        self.assertEqual(len(empty_reg), 0)
        with self.assertRaises(ValidationError):
            HarnessSpec.model_validate(
                {"mcp_tools": {"move": True}},
                context={"tool_registry": empty_reg},
            )

        # 6. Class-level _active_tool_names default & unified extract_tool_descriptors
        self.assertIsNone(ToolProvider._active_tool_names)

        class _SampleProvider(ToolProvider):
            provider_id = "sample"

            @tool(description="Say hi", tags=(TOOL_TAG_PHYSICAL,))
            def say_hi(self, count: int = 1) -> ToolOutput:
                return ToolOutput(extra={"count": count})

        descs = extract_tool_descriptors(_SampleProvider)
        self.assertEqual(len(descs), 1)
        self.assertEqual(descs[0][0].tool_name, "say_hi")

    def test_proprioception_env_device_and_integration_contracts(self) -> None:
        # JointLimitTightest normalizes escape_rotation_axis_world identically to compute_revolute_joint_limits
        jt = JointLimitTightest(
            joint="j1",
            index=1,
            total_joints=7,
            bound="upper",
            margin_rad=0.05,
            escape_rotation_axis_world=[3.0, 4.0, 0.0],
        )
        self.assertEqual(jt.escape_rotation_axis_world, [0.6, 0.8, 0.0])

        _, computed = compute_revolute_joint_limits(
            joint_names=["j1"],
            q=[0.95],
            lower_limits=[-1.0],
            upper_limits=[1.0],
            joint_axes_world=[(3.0, 4.0, 0.0)],
        )
        self.assertIsNotNone(computed)
        assert computed is not None
        self.assertEqual(computed["escape_rotation_axis_world"], [-0.6, -0.8, 0.0])

        sanitized = sanitize_joint_limit_tightest(
            {
                "joint": "j1",
                "index": 1,
                "total_joints": 7,
                "bound": "lower",
                "margin_rad": 0.02,
                "escape_rotation_axis_world": [3.0, 4.0, 0.0],
            }
        )
        self.assertIsNotNone(sanitized)
        assert sanitized is not None
        self.assertEqual(sanitized["escape_rotation_axis_world"], [0.6, 0.8, 0.0])

        # Secret env validation & URL sanitization
        validate_non_secret_env_keys({"MUJOCO_GL": "egl", "PYTHONPATH": "/opt/lib"})
        for bad_key in ("OPENAI_API_KEY", "HF_TOKEN", "DB_PASSWORD", "MY_SECRET"):
            with self.assertRaises(ValueError):
                validate_non_secret_env_keys({bad_key: "val"})
        self.assertEqual(
            sanitize_public_url("https://user:secret@api.example.com:8443/v1?x=1"),
            "https://api.example.com:8443/v1",
        )

        # Device contract parsing without lazy cycle
        parsed = parse_info(
            {
                "protocol_version": "devices-1",
                "tool_schema_version": "dexterous-1",
                "episode_id": "ep_1",
                "task": "demo",
                "environment": {"world_frame": "world", "devices": [], "cameras": []},
            }
        )
        self.assertIsInstance(parsed, DeviceEpisodeInfo)

        # Integration contracts: SensorCapabilitiesSpec, environment_result_unavailable, read_session_binding
        self.assertIn("environment_result_unavailable", NON_ACCEPTED_FAILURE_CATEGORIES)
        spec = IntegrationSpec(
            name="custom",
            create_session=lambda _ctx: None,
            sensor_capabilities=SensorCapabilitiesSpec(supports_extrinsics_toggle=False),
        )
        self.assertFalse(spec.sensor_capabilities.supports_extrinsics_toggle)

        state = IntegrationSessionRuntimeState(skill_catalog="typed_catalog")

        class _FakeSession:
            skill_catalog = state.skill_catalog

            class episode:
                _skill_catalog = "legacy_catalog"

        self.assertEqual(
            read_session_binding(_FakeSession(), "skill_catalog", legacy_episode_attr="_skill_catalog"),
            "typed_catalog",
        )

    def test_event_bus_reentrant_fifo_deadlock_freedom_and_bool_max_history_rejection(self) -> None:
        # R1 #20: bool max_history must be rejected (True == 1 would otherwise bypass <= 0).
        for bad_max in (True, False, 0, -1):
            with self.assertRaises(ValueError):
                EventBus(retain_history=True, max_history=bad_max)

        # R1 #12: Re-entrant emit inside subscriber 1 delivers [1, 2] to ALL subscribers in FIFO order!
        bus = EventBus(retain_history=False)
        seen_s1: list[int] = []
        seen_s2: list[int] = []

        def sub1(event: Event) -> None:
            seen_s1.append(event.event_seq)
            if event.event_seq == 1:
                bus.emit(SessionOpened(integration="reentrant_second"))

        def sub2(event: Event) -> None:
            seen_s2.append(event.event_seq)

        bus.subscribe(sub1)
        bus.subscribe(sub2)
        bus.emit(SessionOpened(integration="first"))
        self.assertEqual(seen_s1, [1, 2])
        self.assertEqual(seen_s2, [1, 2])

        # R1 #12: Cross-thread lock inversion must NOT deadlock when callback acquires an external lock
        # while another thread holds that external lock and calls bus.emit().
        bus_deadlock = EventBus(retain_history=False)
        user_lock = threading.Lock()
        cb_entered = threading.Event()
        b_holding_lock = threading.Event()
        delivered: list[int] = []

        def cb(event: Event) -> None:
            if event.event_seq == 1:
                cb_entered.set()
                self.assertTrue(b_holding_lock.wait(timeout=2.0))
                with user_lock:
                    delivered.append(event.event_seq)
            else:
                delivered.append(event.event_seq)

        bus_deadlock.subscribe(cb)

        def thread_b() -> None:
            self.assertTrue(cb_entered.wait(timeout=2.0))
            with user_lock:
                b_holding_lock.set()
                bus_deadlock.emit(SessionOpened(integration="from_b"))

        tb = threading.Thread(target=thread_b)
        tb.start()
        bus_deadlock.emit(SessionOpened(integration="from_a"))
        tb.join(timeout=3.0)
        self.assertFalse(tb.is_alive(), "EventBus.emit deadlocked across external user lock")
        self.assertEqual(delivered, [1, 2])

    def test_strictify_annotation_recurses_containers_and_nested_basemodels(self) -> None:
        from pydantic import TypeAdapter

        # R1 #18: Sequence, Mapping, set, frozenset, Annotated[float, Field(ge=0)], and nested BaseModels.
        seq_adapter = TypeAdapter(_strictify_annotation(Sequence[int]))
        self.assertEqual(list(seq_adapter.validate_python([1, 2])), [1, 2])
        with self.assertRaises(ValidationError):
            seq_adapter.validate_python([True])

        map_adapter = TypeAdapter(_strictify_annotation(Mapping[str, float]))
        self.assertEqual(dict(map_adapter.validate_python({"k": 2.5})), {"k": 2.5})
        for bad_val in (True, float("nan"), float("inf")):
            with self.assertRaises(ValidationError):
                map_adapter.validate_python({"k": bad_val})

        set_adapter = TypeAdapter(_strictify_annotation(set[int]))
        self.assertEqual(set_adapter.validate_python({1, 2}), {1, 2})
        with self.assertRaises(ValidationError):
            set_adapter.validate_python({True})

        fset_adapter = TypeAdapter(_strictify_annotation(frozenset[float]))
        self.assertEqual(fset_adapter.validate_python({1.5}), frozenset({1.5}))
        with self.assertRaises(ValidationError):
            fset_adapter.validate_python({float("nan")})

        bounded_float = TypeAdapter(_strictify_annotation(Annotated[float, Field(ge=0.0)]))
        self.assertEqual(bounded_float.validate_python(0.5), 0.5)
        self.assertEqual(bounded_float.json_schema().get("minimum"), 0.0)
        for bad_val in (True, float("nan"), float("inf"), "inf", -1.0):
            with self.assertRaises(ValidationError):
                bounded_float.validate_python(bad_val)

        class _Point(BaseModel):
            x: float = Field(ge=0.0)
            count: int = 1

        class _PathArgs(BaseModel):
            points: Sequence[_Point]

        strict_path_cls = _strictify_annotation(_PathArgs)
        parsed = strict_path_cls.model_validate({"points": [{"x": 1.0, "count": 2}]})
        self.assertIsInstance(parsed, _PathArgs)
        self.assertIsInstance(parsed.points[0], _Point)
        for bad_payload in (
            {"points": [{"x": True, "count": 2}]},
            {"points": [{"x": float("nan"), "count": 2}]},
            {"points": [{"x": 1.0, "count": False}]},
            {"points": [{"x": -0.5, "count": 2}]},
        ):
            with self.assertRaises(ValidationError):
                strict_path_cls.model_validate(bad_payload)


if __name__ == "__main__":
    unittest.main()
