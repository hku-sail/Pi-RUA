"""Codex SDK agent.

Drive the conversation through the openai_codex Python SDK.
Expose Toolkit tools to the Codex binary through a background HTTP MCP server.
"""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from pi_rua.core.constants import CONTINUATION_NUDGE_PREFIX, MCP_SERVER_NAME
from pi_rua.core.tool_contracts import TOOL_TAG_COMPLETION
from pi_rua.runtime.agents.contracts import AgentCapabilities, AgentInterrupted, AgentResult
from pi_rua.runtime.agents.policy_compiler import (
    BackendPolicyCompiler,
    get_completion_tool_fallbacks,
)
from pi_rua.runtime.agents.runtime import ModelRuntime
from pi_rua.runtime.context.prompt import Prompt
from pi_rua.runtime.events import AgentRunStarted, AssistantText, EventBus, ReasoningSummary
from pi_rua.runtime.execution import ToolExecutor
from pi_rua.runtime.provider.protocols.responses import ResponsesProtocol
from pi_rua.runtime.provider.registry import build_provider_adapter
from pi_rua.runtime.telemetry.logging import get_logger
from pi_rua.runtime.tools.toolkit import Toolkit

from .artifacts import finalize_model_records
from .config import BASE_PROMPTS, REASONING_EFFORTS, CodexConfig, validate_agent_python
from .events import CodexAgentEventAdapter, CodexEventSource, _enum_value, _get, _get_any, _unwrap
from .model_binding import CodexResponsesBinding

logger = get_logger("codex")


class CodexAgent(CodexConfig):
    """Agent backed by the OpenAI Codex SDK."""

    def __init__(
        self,
        *,
        model: str | None = None,
        timeout_s: int | None = 10800,
        reasoning_effort: str = "max",
        cwd: str | None = None,
        api_key: str | None = None,
        mcp_timeout_s: int | None = 10800,
        mcp_parallel_dispatch: bool = False,
        base_prompt: str = "robot",
        web_search: str | None = None,
        shell_tools: bool = True,
        agent_python: str | None = None,
        isolated: bool = False,
        isolate_context: bool = False,
        context_window: int | None = None,
        auto_compact_token_limit: int | None = None,
        backend_policy=None,
        native_skills_enabled: bool = False,
        expected_native_skills: tuple[str, ...] = (),
        stop_on_episode_ended: bool = False,
    ):
        if reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"unsupported reasoning effort: {reasoning_effort}")
        if base_prompt not in BASE_PROMPTS:
            raise ValueError(f"unsupported Codex base prompt: {base_prompt}")
        from pi_rua.runtime.agents.runtime import ModelContextSpec

        self._context_spec = ModelContextSpec(
            context_window=context_window,
            auto_compact_token_limit=auto_compact_token_limit,
        )
        self._model = model
        self._timeout_s = timeout_s
        self._deadline = None if timeout_s is None else time.monotonic() + timeout_s
        self._reasoning_effort = reasoning_effort
        self._cwd = cwd or "."
        self._api_key = api_key
        self._mcp_timeout_s = mcp_timeout_s
        self._mcp_parallel_dispatch = mcp_parallel_dispatch
        self._base_prompt = base_prompt
        self._web_search = web_search
        self._shell_tools = bool(shell_tools)
        self._agent_python = validate_agent_python(agent_python)
        self._isolated = isolated
        # Context-only isolation preserves the SDK login home and filesystem behavior.
        self._isolate_context = isolate_context
        self._context_window = self._context_spec.context_window
        self._auto_compact_token_limit = self._context_spec.auto_compact_token_limit
        self._backend_policy = backend_policy
        self._native_skills_enabled = bool(native_skills_enabled)
        self._expected_native_skills = tuple(expected_native_skills)
        self._stop_on_episode_ended = bool(stop_on_episode_ended)
        self._sdk_events = CodexAgentEventAdapter()
        self._state_lock = threading.RLock()
        self._state: dict[str, Any] = {}
        self._worker: threading.Thread | None = None
        self._cancel_reason: str | None = None
        self._cancel_event = threading.Event()
        self._mcp_server = None
        self._instructions_dir: TemporaryDirectory | None = None

    capabilities = AgentCapabilities(tool_event_source="agent")


    def model_runtime(self, profile, event_bus=None):
        return ModelRuntime(
            "codex_responses", build_provider_adapter(profile, client_protocol=self.model_protocol), ResponsesProtocol(),
            self.responses_binding(event_bus), finalize_model_records,
        )

    def finalize_without_provider(self, result, session_dir):
        if session_dir is not None and result.trace_format == "codex_responses":
            result.train_error = "Codex trusted SFT export requires --provider-url so provider traffic can be recorded"

    def responses_binding(self, event_bus: EventBus | None = None):
        self._sdk_events = CodexAgentEventAdapter()
        return CodexResponsesBinding(event_bus=event_bus, sdk_events=self._sdk_events)

    def cancel(self, reason: str) -> None:
        with self._state_lock:
            self._cancel_reason = self._state.get("stop_reason") or reason
            self._state["stop_reason"] = self._cancel_reason
            snapshot = dict(self._state)
        self._cancel_event.set()
        self._interrupt(snapshot)

    def close(self) -> None:
        worker_error: Exception | None = None
        try:
            worker = self._worker
            if worker is not None and worker.is_alive():
                self.cancel(self._cancel_reason or "cancelled")
                worker.join(timeout=15)
                if worker.is_alive():
                    worker_error = RuntimeError("Codex SDK worker did not stop during cleanup")
            self._worker = None
        finally:
            if self._mcp_server is not None:
                try:
                    self._mcp_server.stop()
                finally:
                    self._mcp_server = None
            if self._instructions_dir is not None:
                try:
                    self._instructions_dir.cleanup()
                finally:
                    self._instructions_dir = None
        if worker_error is not None:
            raise worker_error

    def _resolve_instructions_dir(self, session_dir: Path | None) -> Path:
        if session_dir is None:
            if self._instructions_dir is None:
                self._instructions_dir = TemporaryDirectory(prefix="pi-rua-codex-")
            return Path(self._instructions_dir.name)
        target_dir = Path(session_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        return target_dir

    def _build_sdk_launch_config(
        self,
        *,
        openai_codex: Any,
        prompt: Prompt,
        mcp_url: str,
        session_dir: Path | None,
        model_endpoint: str | None,
        allow_shell: bool,
        allow_view_image: bool,
    ) -> tuple[Any, str, str]:
        config_overrides = _sdk_config_overrides(
            mcp_url,
            self._reasoning_effort,
            self._mcp_timeout_s,
            mcp_parallel_dispatch=self._mcp_parallel_dispatch,
            web_search=self._web_search,
            shell_tools=allow_shell,
            view_image=allow_view_image,
            context_window=self._context_window,
            auto_compact_token_limit=self._auto_compact_token_limit,
        )
        turn_input = prompt.flatten()
        if self._base_prompt == "robot":
            instructions_dir = self._resolve_instructions_dir(session_dir)
            instructions = instructions_dir / "codex_base_instructions.md"
            instructions.write_text(prompt.system or "", encoding="utf-8")
            turn_input = prompt.user
            (instructions_dir / "codex_user_input.md").write_text(turn_input, encoding="utf-8")
            # Preserve assembled roles: system replaces SDK instructions; user contains only the task input.
            config_overrides.append(
                f"model_instructions_file={json.dumps(str(instructions.resolve()))}"
            )
        if self._context_window is not None and self._model:
            catalog_dir = self._resolve_instructions_dir(session_dir)
            # Codex 0.147.0 app-server ignores standalone `-c model_context_window=...` for unknown
            # custom model slugs and falls back to 272k (258,400 effective / 244,800 auto-compact).
            # Writing an explicit model_catalog_json entry ensures the real context window is honored.
            catalog_path = _write_model_catalog_json(
                catalog_dir / "codex_model_catalog.json",
                model=self._model,
                context_window=self._context_window,
                auto_compact_token_limit=self._auto_compact_token_limit,
                default_reasoning_effort=self._reasoning_effort,
            )
            config_overrides.append(
                f"model_catalog_json={json.dumps(str(catalog_path.resolve()))}"
            )
        if model_endpoint:
            config_overrides.extend(
                [
                    'model_provider="pi_rua_proxy"',
                    'model_providers.pi_rua_proxy.name="pi_rua_proxy"',
                    f'model_providers.pi_rua_proxy.base_url="{model_endpoint}"',
                    'model_providers.pi_rua_proxy.wire_api="responses"',
                    'model_providers.pi_rua_proxy.env_key="PI_RUA_CODEX_KEY"',
                ]
            )

        env = dict(os.environ)
        if self._agent_python is not None:
            python_bin = str(Path(self._agent_python).parent)
            env["PATH"] = python_bin + os.pathsep + env.get("PATH", os.defpath)
            # Profiles and snapshots can restore a different PATH after SDK startup.
            config_overrides.extend(
                [
                    f"shell_environment_policy.set.PATH={json.dumps(env['PATH'])}",
                    "shell_environment_policy.experimental_use_profile=false",
                    "allow_login_shell=false",
                    "features.shell_snapshot=false",
                ]
            )
        if session_dir is not None and (model_endpoint or self._isolated):
            env["CODEX_HOME"] = str(Path(session_dir).resolve() / ".codex")
            Path(env["CODEX_HOME"]).mkdir(parents=True, exist_ok=True)
        if self._api_key:
            env["PI_RUA_CODEX_KEY"] = self._api_key

        run_cwd = self._cwd
        if self._native_skills_enabled and session_dir is not None:
            run_cwd = str(Path(session_dir).resolve() / "scratch")
            Path(run_cwd).mkdir(parents=True, exist_ok=True)
        if self._isolated or self._isolate_context:
            from .isolation import isolated_overrides

            config_overrides.extend(
                isolated_overrides(native_skills_enabled=self._native_skills_enabled)
            )
        if self._isolate_context:
            config_overrides.append("features.multi_agent=false")
        if self._isolated:
            if session_dir is None:
                raise ValueError("Isolated Codex requires a session directory")
            run_cwd = str(Path(session_dir).resolve() / "scratch")
            Path(run_cwd).mkdir(parents=True, exist_ok=True)

        codex_config = openai_codex.CodexConfig(
            config_overrides=tuple(config_overrides),
            cwd=run_cwd,
            env=env,
            # Avoid experimental app-server API fields to preserve provider compatibility.
            experimental_api=False,
        )
        return codex_config, turn_input, run_cwd

    def _build_run_result(
        self,
        *,
        state: dict[str, Any],
        error: str | None,
        elapsed: float,
        interrupted: bool,
    ) -> AgentResult:
        with self._state_lock:
            if error is None and "error" in state:
                error = str(state["error"])
            texts = list(state.get("texts", []))
            turns_used = state.get("turns", 0)
            tool_calls = state.get("tool_calls", 0)
            steps = state.get("steps", 0)
            finish_request = state.get("finish_request")
            episode_ended = bool(state.get("episode_ended"))
            stop_reason = state.get("stop_reason")
            thread_id = str(state.get("thread_id") or "")
            tb = state.get("traceback")

        normal_episode_end = episode_ended and stop_reason == "episode_ended"
        if finish_request:
            message = (
                finish_request.get("summary", "")
                or finish_request.get("message", "")
                or "\n".join(texts)
            )
        elif texts:
            message = "\n".join(texts)
        elif normal_episode_end and error is None:
            message = "Episode ended natively by environment"
        elif error:
            message = ""
        else:
            message = "Codex session ended without output (no agent messages or tool calls)"
            if tb:
                logger.debug("traceback:\n%s", tb)

        success = (
            (finish_request is not None and not stop_reason)
            or normal_episode_end
        ) and error is None

        result = AgentResult(
            success=success,
            message=message,
            error=error,
            stop_reason=stop_reason,
            turns_used=turns_used,
            tool_calls=tool_calls,
            steps_used=steps,
            elapsed_s=elapsed,
            main_thread_id=thread_id,
            trace_format="codex_responses",
            traceback=tb,
        )
        if interrupted:
            result.success = False
            result.stop_reason = "interrupted"
            result.error = "Interrupted by user (Ctrl-C)"
            raise AgentInterrupted(result)
        return result

    def run(
        self,
        *,
        prompt: Prompt,
        task: str,
        toolkit: Toolkit,
        executor: ToolExecutor,
        max_turns: int = 0,
        event_bus: EventBus | None = None,
        session_dir: Path | None = None,
        model_endpoint: str | None = None,
    ) -> AgentResult:
        """Run a Codex SDK session."""
        if self._deadline is not None and time.monotonic() >= self._deadline:
            return AgentResult(
                stop_reason="wall_time_limit",
                message="Episode deadline reached during startup",
            )
        if self._base_prompt == "robot" and not (prompt.system or "").strip():
            raise ValueError("robot base prompt requires a nonempty Prompt.system")
        try:
            import openai_codex
        except ImportError as exc:
            raise RuntimeError("pip install openai-codex") from exc

        from pi_rua.runtime.mcp.http import HttpMcpServer

        if event_bus:
            event_bus.emit(
                AgentRunStarted(
                    instruction=task,
                    model=self._model or "",
                    agent_backend="codex",
                    tool_event_source=self.capabilities.tool_event_source,
                )
            )

        if self._isolated and session_dir is None:
            raise ValueError("Isolated Codex requires a session directory")

        compiled_policy = BackendPolicyCompiler.compile_codex(
            self._backend_policy,
            native_skills_enabled=self._native_skills_enabled,
            default_shell_tools=self._shell_tools,
        )

        sdk_events = self._sdk_events
        mcp_server = HttpMcpServer(executor, event_bus=event_bus)
        mcp_url = mcp_server.start()
        self._mcp_server = mcp_server
        logger.debug("MCP HTTP endpoint: %s", mcp_url)

        try:
            codex_config, turn_input, run_cwd = self._build_sdk_launch_config(
                openai_codex=openai_codex,
                prompt=prompt,
                mcp_url=mcp_url,
                session_dir=session_dir,
                model_endpoint=model_endpoint,
                allow_shell=compiled_policy.allow_shell,
                allow_view_image=compiled_policy.allow_view_image,
            )
        except BaseException:
            self._mcp_server = None
            mcp_server.stop()
            raise

        # NOTE: Codex 0.147.0 under ApprovalMode.deny_all rejects ALL MCP tool calls
        # ("user rejected MCP tool call") if sandbox is downgraded to read_only.
        # Keep Sandbox.full_access for MCP execution; native shell/view_image lockdown is
        # enforced via features.{shell_tool,unified_exec,view_image}=false + ProviderGateway whitelist.
        turn_options = {
            "approval_mode": openai_codex.ApprovalMode.deny_all,
            "cwd": run_cwd,
            "model": self._model,
            "sandbox": openai_codex.Sandbox.full_access,
        }

        self._cancel_reason = None
        self._cancel_event.clear()
        with self._state_lock:
            state = self._state = {}
        stopped = threading.Event()
        tagged_completion_tools = _completion_tools_from_metadata(toolkit, executor)
        completion_tool = (
            tagged_completion_tools[0]
            if tagged_completion_tools
            else _completion_tool_name(toolkit, executor)
        )
        completion_tools = frozenset(tagged_completion_tools)
        max_continuations = _MAX_INCOMPLETE_CONTINUATIONS if completion_tool is not None else 0

        def run_worker():
            try:
                self._run_sdk_session(
                    openai_codex,
                    codex_config,
                    turn_options,
                    turn_input,
                    max_turns,
                    state,
                    event_bus,
                    sdk_events,
                    isolated=self._isolated,
                    native_skills_enabled=self._native_skills_enabled,
                    expected_native_skills=self._expected_native_skills,
                    max_continuations=max_continuations,
                    completion_tool=completion_tool,
                    completion_tools=completion_tools,
                    deadline=self._deadline,
                    cancel_event=self._cancel_event,
                    stop_on_episode_ended=self._stop_on_episode_ended,
                    state_lock=self._state_lock,
                )
            finally:
                stopped.set()

        worker = threading.Thread(target=run_worker, name="codex-sdk", daemon=True)
        self._worker = worker
        started = time.time()
        worker.start()
        error: str | None = None

        # Interrupting Thread.join can mark a live thread stopped on some Python versions.
        # Wait on explicit completion so cleanup never freezes records before the worker exits.
        interrupted = False
        try:
            stopped.wait(None if self._deadline is None else max(0.0, self._deadline - time.monotonic()))
        except KeyboardInterrupt:
            interrupted = True
            self.cancel("interrupted")
        if not stopped.is_set():
            if not interrupted:
                self.cancel("wall_time_limit")
            if not stopped.wait(timeout=15):
                error = "Codex SDK did not stop after cancellation"
        return self._build_run_result(
            state=state,
            error=error,
            elapsed=time.time() - started,
            interrupted=interrupted,
        )

    @staticmethod
    def _run_sdk_session(
        openai_codex: Any,
        config: Any,
        turn_options: dict,
        turn_input: str,
        max_turns: int,
        state: dict[str, Any],
        event_bus: EventBus | None,
        sdk_events: CodexAgentEventAdapter | None = None,
        *,
        isolated: bool = False,
        isolate_context: bool = False,
        native_skills_enabled: bool = False,
        expected_native_skills: tuple[str, ...] = (),
        max_continuations: int = 0,
        completion_tool: str | None = None,
        completion_tools: frozenset[str] = frozenset(),
        deadline: float | None = None,
        cancel_event: threading.Event | None = None,
        stop_on_episode_ended: bool = False,
        state_lock: threading.RLock | None = None,
    ) -> None:
        """Run the Codex session in a worker thread."""
        bus = event_bus
        sdk_events = sdk_events or CodexAgentEventAdapter()
        lock = state_lock if state_lock is not None else nullcontext()

        try:
            # Update shared counts as events arrive so result.json preserves completed turns
            # and calls even when the session is interrupted or exits with an error.
            with lock:
                state.update(
                    texts=[],
                    turns=0,
                    tool_calls=0,
                    steps=0,
                    finish_request=None,
                    episode_ended=False,
                    continuations=0,
                    pending_reasoning=False,
                )
                texts = state["texts"]
                stopped_early = bool(state.get("stop_reason"))

            if stopped_early or (cancel_event is not None and cancel_event.is_set()):
                return
            if deadline is not None and time.monotonic() >= deadline:
                with lock:
                    state.setdefault("stop_reason", "wall_time_limit")
                return

            with openai_codex.Codex(config=config) as codex:
                if isolated:
                    from .isolation import disable_native_skills
                    if native_skills_enabled:
                        disable_native_skills(
                            codex,
                            config.cwd,
                            Path(config.env["CODEX_HOME"]),
                            allowed_skill_root=Path(config.cwd).resolve() / ".agents" / "skills",
                            expected_skill_names=expected_native_skills,
                        )
                    else:
                        disable_native_skills(codex, config.cwd, Path(config.env["CODEX_HOME"]))
                with lock:
                    state["codex"] = codex
                    stopped_early = bool(state.get("stop_reason"))
                if stopped_early or (cancel_event is not None and cancel_event.is_set()):
                    return
                thread = codex.thread_start(**turn_options)
                thread_id = str(thread.id)
                with lock:
                    state["thread"] = thread
                    state["thread_id"] = thread_id
                main_activity = sdk_events.set_main_agent(thread_id)
                if bus:
                    bus.emit(main_activity)

                source = (
                    CodexEventSource(
                        codex,
                        openai_codex.__version__,
                        bus,
                        sdk_events,
                    )
                    if bus
                    else nullcontext()
                )
                with source:
                    next_input = turn_input
                    for attempt in range(max(0, int(max_continuations)) + 1):
                        with lock:
                            has_stop = bool(state.get("stop_reason"))
                        if has_stop or (cancel_event is not None and cancel_event.is_set()):
                            break
                        if deadline is not None and time.monotonic() >= deadline:
                            with lock:
                                state.setdefault("stop_reason", "wall_time_limit")
                            break
                        if attempt > 0:
                            with lock:
                                if max_turns > 0 and state["turns"] >= max_turns:
                                    state["stop_reason"] = "max_turns"
                                    break
                                state["continuations"] = attempt
                            logger.warning(
                                "Codex turn completed without finish while episode is active; "
                                "continuing on thread %s (%d/%d)",
                                thread_id,
                                attempt,
                                max_continuations,
                            )
                        with lock:
                            state["completed"] = False
                        turn = thread.turn(next_input, **turn_options)
                        with lock:
                            state["turn"] = turn
                        if cancel_event is not None and cancel_event.is_set():
                            try:
                                turn.interrupt()
                            except Exception as exc:
                                # Best-effort interrupt while unwinding a cancelled turn.
                                logger.debug("Ignoring error interrupting cancelled Codex turn: %s", exc)
                            break
                        with lock:
                            tool_calls_before = state["tool_calls"]
                        _consume_main_turn(
                            turn,
                            state,
                            texts,
                            max_turns,
                            bus,
                            sdk_events,
                            stop_on_episode_ended=stop_on_episode_ended,
                            completion_tools=completion_tools,
                            state_lock=state_lock,
                        )
                        with lock:
                            should_stop = (
                                not state.get("completed")
                                or state.get("finish_request") is not None
                                or state.get("episode_ended")
                                or bool(state.get("stop_reason"))
                                or (
                                    attempt > 0
                                    and state["tool_calls"] == tool_calls_before
                                    and not state.get("pending_reasoning")
                                )
                            )
                        if should_stop or (cancel_event is not None and cancel_event.is_set()):
                            break
                        next_input = _continuation_prompt(completion_tool)
        except Exception as e:
            # Interrupting an SDK stream can raise while unwinding the expected stop.
            with lock:
                stop_reason = state.get("stop_reason")
            if stop_reason in {
                "max_turns",
                "wall_time_limit",
                "interrupted",
                "cancelled",
                "episode_ended",
            } or (
                cancel_event is not None and cancel_event.is_set()
            ):
                return
            import traceback

            err_msg = f"{type(e).__name__}: {e}"
            tb = traceback.format_exc()
            with lock:
                state["error"] = err_msg
                state["traceback"] = tb
            logger.error("codex session error: %s", err_msg)

    @staticmethod
    def _interrupt(state: dict[str, Any]) -> None:
        if turn := state.get("turn"):
            try:
                turn.interrupt()
            except Exception as exc:
                # Best-effort shutdown; SDK turn may already be closed.
                logger.debug("Ignoring error interrupting Codex turn during shutdown: %s", exc)
        if codex := state.get("codex"):
            try:
                codex.close()
            except Exception as exc:
                # Best-effort shutdown; SDK client may already be closed.
                logger.debug("Ignoring error closing Codex client during shutdown: %s", exc)


def _record_main_tool_call(
    item: Any,
    item_type: str,
    state: dict[str, Any],
    lock: Any,
    *,
    completion_tools: frozenset[str],
    stop_on_episode_ended: bool,
) -> bool:
    """Update shared state for a main-thread tool call; return True to interrupt for episode end."""
    with lock:
        state["pending_reasoning"] = False
        state["tool_calls"] += 1
        state["steps"] += 1
        if item_type not in {"mcpToolCall", "dynamicToolCall"}:
            return False
        name = str(_get(item, "tool", ""))
        reported_ended = _tool_item_reports_episode_ended(item)
        if reported_ended:
            state["episode_ended"] = True
        if _is_terminal_completion_call(name, item, completion_tools):
            args = _get(item, "arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            state["finish_request"] = args if isinstance(args, dict) else {}
            # Return the actual finish result to the model and let its final response end the turn.
            return False
        if (
            reported_ended
            and stop_on_episode_ended
            and state.get("finish_request") is None
        ):
            state["stop_reason"] = "episode_ended"
            return True
    return False


def _consume_main_turn(
    turn: Any,
    state: dict[str, Any],
    texts: list[str],
    max_turns: int,
    bus: EventBus | None,
    sdk_events: CodexAgentEventAdapter,
    *,
    stop_on_episode_ended: bool = False,
    completion_tools: frozenset[str] = frozenset(),
    state_lock: threading.RLock | None = None,
) -> None:
    """Consume the main turn; CodexEventSource publishes agent activity."""
    lock = state_lock if state_lock is not None else nullcontext()
    # CodexAgent.max_turns intentionally bounds standalone assistant text turns rather
    # than every tool-call round (paired tool-call loops are bounded by episode/step/
    # wall-time budgets, preserving historical VLN and ground_target turn budgets).
    # Track whether the latest non-empty agentMessage has not yet been paired with a
    # subsequent tool call in the same SDK turn: paired progress notes alongside tool
    # calls do not burn max_turns; only standalone assistant messages (or consecutive
    # messages without an intervening tool call) count as completed assistant turns.
    pending_standalone_msg = False
    try:
        for event in turn.stream():
            method = _get(event, "method", "")
            payload = _get(event, "payload")
            logger.debug(
                "codex event: method=%s payload=%s",
                method,
                _summarize(payload),
            )

            if method == "turn/completed":
                with lock:
                    if pending_standalone_msg:
                        state["turns"] += 1
                        pending_standalone_msg = False
                    turn_obj = _unwrap(_get(payload, "turn"))
                    turn_status = (
                        _enum_value(_get(turn_obj, "status", "")).lower()
                        if turn_obj is not None
                        else ""
                    )
                    turn_error = _get(turn_obj, "error") if turn_obj is not None else None
                    if turn_status in {"failed", "interrupted"} or turn_error is not None:
                        state["completed"] = False
                        if turn_status:
                            state["turn_status"] = turn_status
                        if turn_error is not None and "error" not in state and not state.get("stop_reason"):
                            state["error"] = _summarize(turn_error, max_len=400)
                        return
                    state["completed"] = True
                    pending_reasoning = bool(state["pending_reasoning"])
                if pending_reasoning:
                    logger.warning(
                        "Codex turn completed with reasoning only; "
                        "no assistant message or tool call followed"
                    )
                return
            if method != "item/completed":
                continue

            item = _unwrap(_get(payload, "item"))
            item_type = str(_get(item, "type", ""))
            agent_id = sdk_events.agent_id_from_payload(payload)
            if not sdk_events.is_main(agent_id):
                continue

            if item_type == "reasoning":
                with lock:
                    state["pending_reasoning"] = True
                if bus and (text := _reasoning_summary(item)):
                    bus.emit(ReasoningSummary(text=text))
                continue

            if item_type == "agentMessage":
                text = str(_get(item, "text", "")).strip()
                if text:
                    step_num = 0
                    turn_num = 0
                    with lock:
                        if pending_standalone_msg:
                            state["turns"] += 1
                            pending_standalone_msg = False
                        if (
                            max_turns > 0
                            and state["turns"] >= max_turns
                            and state.get("finish_request") is None
                        ):
                            state["stop_reason"] = "max_turns"
                            hit_max = True
                        else:
                            hit_max = False
                            state["pending_reasoning"] = False
                            texts.append(text)
                            pending_standalone_msg = True
                            state["steps"] += 1
                            step_num = state["steps"]
                            turn_num = state["turns"] + 1
                    if hit_max:
                        turn.interrupt()
                        return
                    if bus:
                        bus.emit(
                            AssistantText(
                                text=text,
                                agent_step=step_num,
                                turn=turn_num,
                            )
                        )
                continue

            if item_type not in {
                "mcpToolCall",
                "dynamicToolCall",
                "collabAgentToolCall",
                "commandExecution",
                "fileChange",
            }:
                continue

            # Tool call pairs with any preceding commentary message in this turn.
            pending_standalone_msg = False
            if _record_main_tool_call(
                item,
                item_type,
                state,
                lock,
                completion_tools=completion_tools,
                stop_on_episode_ended=stop_on_episode_ended,
            ):
                turn.interrupt()
                return
    finally:
        if pending_standalone_msg:
            with lock:
                state["turns"] += 1
            pending_standalone_msg = False


# Helpers

_MAX_INCOMPLETE_CONTINUATIONS = 3


def _continuation_prompt(completion_tool: str | None) -> str:
    tool_name = completion_tool
    if not tool_name:
        fallbacks = get_completion_tool_fallbacks()
        tool_name = next((name for name, req_ended in fallbacks.items() if not req_ended), None)
    if tool_name:
        return (
            f"{CONTINUATION_NUDGE_PREFIX} "
            f"Continue using the registered tools, or call {tool_name} ONLY if "
            "every task requirement is verified complete "
            f"(do not call {tool_name} if the task is incomplete)."
        )
    return (
        f"{CONTINUATION_NUDGE_PREFIX} "
        "Continue using the registered tools until every task requirement is verified complete."
    )


def _completion_tools_from_metadata(toolkit: Any, executor: Any) -> tuple[str, ...]:
    """Discover completion tools declared via ToolMetadata.tags without hardcoding names."""
    found: list[str] = []
    for source in (executor, toolkit):
        if source is None:
            continue
        get_meta = getattr(source, "get_tool_metadata", None)
        if callable(get_meta):
            try:
                meta_map = get_meta() or {}
            except Exception as exc:
                logger.debug("Failed to read tool metadata from %s: %s", type(source).__name__, exc)
                meta_map = {}
            if isinstance(meta_map, dict):
                for tool_name, meta in meta_map.items():
                    tags = getattr(meta, "tags", ())
                    if TOOL_TAG_COMPLETION in tags and str(tool_name) not in found:
                        found.append(str(tool_name))
        if found:
            return tuple(found)
    if toolkit is not None:
        raw_tools = getattr(toolkit, "tools", None)
        if isinstance(raw_tools, dict):
            for tool_name, tool_def in raw_tools.items():
                meta = getattr(tool_def, "metadata", None)
                tags = getattr(meta, "tags", ()) if meta is not None else ()
                if TOOL_TAG_COMPLETION in tags and str(tool_name) not in found:
                    found.append(str(tool_name))
    return tuple(found)


def _bare_mcp_tool_name(name: str) -> str:
    lowered = name.lower()
    if lowered.startswith("mcp__"):
        parts = lowered.split("__", 2)
        if len(parts) == 3:
            return parts[2]
    return lowered


def _tool_item_completed_tagged(item: Any) -> bool:
    """Return True when a completion tool succeeded and did not explicitly report ended=False."""
    if not _tool_item_succeeded(item):
        return False
    saw_ended_flag = False
    for parsed in _iter_tool_result_dicts(item):
        if "ended" in parsed:
            saw_ended_flag = True
            if parsed.get("ended") is True and parsed.get("call_ok", True) is True:
                return True
    return not saw_ended_flag


def _is_terminal_completion_call(name: str, item: Any, completion_tools: frozenset[str]) -> bool:
    if completion_tools:
        bare = _bare_mcp_tool_name(name)
        lowered_set = {t.lower() for t in completion_tools}
        return bare in lowered_set and _tool_item_completed_tagged(item)
    return (_is_finish_tool(name) and _tool_item_succeeded(item)) or (
        _is_subtask_completion_tool(name) and _tool_item_ended_episode(item)
    )


def _completion_tool_name(toolkit: Any, executor: Any) -> str | None:
    tagged = _completion_tools_from_metadata(toolkit, executor)
    if tagged:
        return tagged[0]
    names: list[str] = []
    if hasattr(executor, "get_tool_schemas"):
        try:
            for schema in executor.get_tool_schemas() or ():
                if isinstance(schema, dict) and isinstance(schema.get("name"), str):
                    names.append(schema["name"])
        except Exception as exc:
            # Fall through to toolkit inspection if executor schemas are unavailable.
            logger.debug("Failed to read tool schemas from executor: %s", exc)
    if not names and toolkit is not None:
        if hasattr(toolkit, "get_tool_names"):
            try:
                names.extend(str(n) for n in (toolkit.get_tool_names() or ()))
            except Exception as exc:
                # Fall through to get_tool_schemas / raw_tools inspection.
                logger.debug("Failed to read tool names from toolkit: %s", exc)
        if not names and hasattr(toolkit, "get_tool_schemas"):
            try:
                for schema in toolkit.get_tool_schemas() or ():
                    if isinstance(schema, dict) and isinstance(schema.get("name"), str):
                        names.append(schema["name"])
            except Exception as exc:
                # Fall through to raw_tools attribute inspection.
                logger.debug("Failed to read tool schemas from toolkit: %s", exc)
        if not names:
            raw_tools = getattr(toolkit, "tools", None)
            if isinstance(raw_tools, dict):
                names.extend(str(k) for k in raw_tools.keys())
            elif isinstance(raw_tools, (list, tuple)):
                for tool in raw_tools:
                    if name := getattr(tool, "name", None):
                        names.append(str(name))
    fallbacks = get_completion_tool_fallbacks()
    if fallbacks:
        bare_by_lower = {_bare_mcp_tool_name(n): n for n in names}
        for registered_name in fallbacks:
            if registered_name in bare_by_lower:
                return registered_name
    return None


def _summarize(value: Any, max_len: int = 200) -> str:
    """Condense a payload into a readable debug string."""
    try:
        s = json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        s = repr(value)
    return s[:max_len] + "..." if len(s) > max_len else s


def _is_finish_tool(name: str) -> bool:
    bare = _bare_mcp_tool_name(name)
    return get_completion_tool_fallbacks().get(bare) is False


def _is_subtask_completion_tool(name: str) -> bool:
    bare = _bare_mcp_tool_name(name)
    return get_completion_tool_fallbacks().get(bare) is True


# Deprecated alias kept for out-of-scope Layer-3 env tests.
_is_submit_subtask_tool = _is_subtask_completion_tool


def _parse_json_dict(value: Any) -> dict[str, Any] | None:
    cand = getattr(value, "root", value)
    if isinstance(cand, dict):
        return cand
    text = cand if isinstance(cand, str) else _get(cand, "text", None)
    if isinstance(text, str):
        stripped = text.strip()
        if stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
            except ValueError:
                return None
            if isinstance(parsed, dict):
                return parsed
    return None


def _iter_tool_result_dicts(item: Any):
    """Yield parsed JSON dict payloads from a Codex tool call item's result/content items."""
    result = _get(item, "result", None)
    candidates: list[Any] = []
    for source in (result, _get_any(item, "content_items", "contentItems")):
        if source is None:
            continue
        candidates.append(source)
        for key in ("content", "content_items", "contentItems", "structured_content", "structuredContent"):
            nested = _get(source, key, None)
            if isinstance(nested, (list, tuple)):
                candidates.extend(nested)
            elif nested is not None:
                candidates.append(nested)
        if isinstance(source, (list, tuple)):
            candidates.extend(source)

    for raw in candidates:
        parsed = _parse_json_dict(raw)
        if parsed is None:
            continue
        yield parsed
        # Also yield nested background-job outputs returned by wait_for_tools.
        sub_results = parsed.get("results")
        if isinstance(sub_results, list):
            for entry in sub_results:
                if isinstance(entry, dict) and "output" in entry:
                    sub_parsed = _parse_json_dict(entry["output"])
                    if sub_parsed is not None:
                        yield sub_parsed
        # Some MCP envelopes put the JSON payload inside a dict's text field.
        if isinstance(parsed.get("text"), str):
            text_parsed = _parse_json_dict(parsed["text"])
            if text_parsed is not None:
                yield text_parsed
                sub_results = text_parsed.get("results")
                if isinstance(sub_results, list):
                    for entry in sub_results:
                        if isinstance(entry, dict) and "output" in entry:
                            sub_parsed = _parse_json_dict(entry["output"])
                            if sub_parsed is not None:
                                yield sub_parsed


def _tool_item_succeeded(item: Any) -> bool:
    """Return False when a Codex tool call item failed, was declined, or returned call_ok=False."""
    if _get(item, "success", None) is False:
        return False
    status = _enum_value(_get(item, "status", "")).lower()
    if status in {"failed", "declined", "cancelled", "error"}:
        return False
    if _get(item, "error", None) is not None:
        return False
    result = _get(item, "result", None)
    if result is not None and (_get(result, "isError", False) is True or _get(result, "is_error", False) is True):
        return False
    for parsed in _iter_tool_result_dicts(item):
        if parsed.get("call_ok") is False:
            return False
        if parsed.get("isError") is True or parsed.get("is_error") is True:
            return False
    return True


def _tool_item_ended_episode(item: Any) -> bool:
    """Return True when a completion tool result indicates the sequential chain ended."""
    if not _tool_item_succeeded(item):
        return False
    for parsed in _iter_tool_result_dicts(item):
        if parsed.get("ended") is True and parsed.get("call_ok", True) is True:
            return True
    return False


def _tool_item_reports_episode_ended(item: Any) -> bool:
    """Return True when any MCP tool payload reports the environment episode has ended."""
    if _get(item, "success", None) is False:
        return False
    status = _enum_value(_get(item, "status", "")).lower()
    if status in {"failed", "declined", "cancelled", "error"} or _get(item, "error", None) is not None:
        return False
    result = _get(item, "result", None)
    if result is not None and (_get(result, "isError", False) is True or _get(result, "is_error", False) is True):
        return False
    for parsed in _iter_tool_result_dicts(item):
        if parsed.get("call_ok", True) is not True:
            continue
        if parsed.get("ended") is True:
            return True
        env_state = parsed.get("state")
        if isinstance(env_state, dict) and env_state.get("ended") is True:
            return True
        rem = parsed.get("remaining_steps")
        if isinstance(rem, int) and not isinstance(rem, bool) and rem <= 0:
            return True
        feedback = parsed.get("feedback")
        if isinstance(feedback, dict) and feedback.get("stop_reason") == "native_end":
            return True
    return False


def _reasoning_summary(item: Any) -> str:
    """Extract the public summary from an SDK reasoning item."""
    value = _get(item, "summary") or _get(item, "content")
    if isinstance(value, str):
        return value.strip()
    if not isinstance(value, (list, tuple)):
        return ""

    parts = []
    for block in value:
        text = _get(_unwrap(block), "text", "")
        if text := str(text).strip():
            parts.append(text)
    return "\n\n".join(parts)


def _sdk_config_overrides(
    mcp_url: str,
    reasoning_effort: str,
    mcp_timeout_s: int | None = None,
    *,
    mcp_parallel_dispatch: bool = False,
    web_search: str | None = None,
    shell_tools: bool = True,
    view_image: bool | None = None,
    context_window: int | None = None,
    auto_compact_token_limit: int | None = None,
) -> list[str]:
    """Return provider-independent Codex runtime configuration."""
    overrides = [
        f'mcp_servers.{MCP_SERVER_NAME}.url="{mcp_url}"',
        # Control only Codex dispatch; model batching and background execution have separate owners.
        f"mcp_servers.{MCP_SERVER_NAME}.supports_parallel_tool_calls={str(mcp_parallel_dispatch).lower()}",
        f'model_reasoning_effort="{reasoning_effort}"',
    ]
    if web_search is not None:
        overrides.append(f"web_search={json.dumps(web_search)}")
    if not shell_tools:
        overrides.extend(
            [
                "features.shell_tool=false",
                "features.unified_exec=false",
            ]
        )
    effective_view_image = shell_tools if view_image is None else view_image
    if not effective_view_image:
        overrides.append("features.view_image=false")
    if mcp_timeout_s is not None:
        if mcp_timeout_s <= 0:
            raise ValueError("mcp_timeout_s must be positive")
        overrides.append(f"mcp_servers.{MCP_SERVER_NAME}.tool_timeout_sec={mcp_timeout_s}")
    if context_window is not None:
        if isinstance(context_window, bool) or context_window <= 0:
            raise ValueError("context_window must be a positive integer")
        overrides.append(f"model_context_window={int(context_window)}")
    if auto_compact_token_limit is not None:
        if isinstance(auto_compact_token_limit, bool) or auto_compact_token_limit <= 0:
            raise ValueError("auto_compact_token_limit must be a positive integer")
        overrides.append(f"model_auto_compact_token_limit={int(auto_compact_token_limit)}")
    return overrides


def _write_model_catalog_json(
    path: Path,
    *,
    model: str,
    context_window: int,
    auto_compact_token_limit: int | None = None,
    default_reasoning_effort: str = "high",
) -> Path:
    """Write a Codex 0.147+ compatible model_catalog_json entry for custom models."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string when writing Codex model_catalog_json")
    from pi_rua.runtime.agents.runtime import ModelContextSpec

    spec = ModelContextSpec(
        context_window=context_window,
        auto_compact_token_limit=auto_compact_token_limit,
    )
    effective_auto_compact = spec.resolved_auto_compact_limit()
    reasoning_levels = [
        {"effort": effort, "description": f"{effort} reasoning effort"}
        for effort in ("low", "medium", "high")
    ]
    if default_reasoning_effort not in ("low", "medium", "high"):
        reasoning_levels.append(
            {"effort": default_reasoning_effort, "description": f"{default_reasoning_effort} reasoning effort"}
        )
    catalog = {
        "models": [
            {
                "slug": model,
                "display_name": model,
                "description": f"Custom model catalog entry for {model}",
                "base_instructions": "You are a helpful assistant.",
                "context_window": int(context_window),
                "max_context_window": int(context_window),
                "effective_context_window_percent": 95,
                "auto_compact_token_limit": effective_auto_compact,
                "support_verbosity": False,
                "input_modalities": ["text", "image"],
                "supports_image_detail_original": True,
                "truncation_policy": {"mode": "tokens", "limit": 10000},
                "supports_parallel_tool_calls": True,
                "shell_type": "shell_command",
                "visibility": "list",
                "supported_in_api": True,
                "priority": 0,
                "experimental_supported_tools": [],
                "supported_reasoning_levels": reasoning_levels,
                "default_reasoning_level": default_reasoning_effort,
            }
        ]
    }
    path.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    return path
