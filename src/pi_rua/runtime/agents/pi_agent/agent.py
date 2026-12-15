"""Pi Coding Agent (`@earendil-works/pi-coding-agent`) runtime backend.

Launches an isolated `pi --mode rpc --offline` child process wired to Pi-RUA's
local ProviderGateway (OpenAI Responses protocol) and authenticated HttpMcpServer
(via the bundled `bridge.mjs` extension).
"""

from __future__ import annotations

import json
import os
import secrets
import threading
import time
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from pi_rua.core.constants import CONTINUATION_NUDGE_PREFIX, MCP_TOOL_PREFIX
from pi_rua.runtime.agents.contracts import AgentCapabilities, AgentInterrupted, AgentResult
from pi_rua.runtime.agents.policy_compiler import (
    BackendPolicyCompiler,
    CompiledPiAgentPolicy,
    get_completion_tool_fallbacks,
)
from pi_rua.runtime.agents.runtime import ModelContextSpec, ModelRuntime
from pi_rua.runtime.context.prompt import Prompt
from pi_rua.runtime.events import AgentRunStarted, EventBus
from pi_rua.runtime.execution import ToolExecutor
from pi_rua.runtime.mcp.http import HttpMcpServer
from pi_rua.runtime.provider.protocols.responses import ResponsesProtocol
from pi_rua.runtime.provider.registry import build_provider_adapter
from pi_rua.runtime.telemetry.logging import get_logger
from pi_rua.runtime.tools.toolkit import Toolkit

from .artifacts import TRACE_DIRECTORY, TRACE_FORMAT, finalize_model_records
from .config import (
    PI_DEFAULT_CONTEXT_WINDOW,
    PI_DEFAULT_MAX_OUTPUT_TOKENS,
    PI_DEFAULT_MCP_TIMEOUT_S,
    PI_DEFAULT_STARTUP_TIMEOUT_S,
    PI_THINKING_LEVELS,
    PiAgentConfig,
    build_isolated_env,
    resolve_pi_binary,
    validate_pi_binary,
)
from .events import (
    PiAgentEventAdapter,
    PiRunState,
    discover_completion_tool_name,
    discover_completion_tools,
)
from .model_binding import PiAgentResponsesBinding
from .transport import PiRpcClosedError, PiRpcError, PiRpcTimeoutError, PiRpcTransport

logger = get_logger("pi_agent")

_BRIDGE_PATH = Path(__file__).resolve().with_name("bridge.mjs")
_PROVIDER_NAME = "pi_rua"
_MAX_INCOMPLETE_CONTINUATIONS = 3
_EVENT_POLL_SLICE_S = 0.25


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


def _write_json_file(path: Path, payload: dict[str, Any], *, secret: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if secret:
        try:
            os.chmod(path, 0o600)
        except OSError as exc:
            logger.debug("Ignoring chmod failure on %s: %s", path, exc)


def _resolve_auto_compaction(auto_compaction: bool | None, context_policy: str) -> bool:
    if auto_compaction is not None:
        return bool(auto_compaction)
    if context_policy == "sliding_window":
        return False
    return True


def _write_pi_agent_config(
    *,
    agent_dir: Path,
    model_id: str,
    model_endpoint: str,
    api_key: str | None,
    thinking_level: str,
    context_spec: ModelContextSpec,
    auto_compaction: bool,
    system_prompt: str,
) -> Path:
    """Materialize isolated `models.json`, `settings.json`, and `system_prompt.md` inside *agent_dir*."""
    agent_dir.mkdir(parents=True, exist_ok=True)

    context_window = context_spec.context_window or PI_DEFAULT_CONTEXT_WINDOW
    max_tokens = min(PI_DEFAULT_MAX_OUTPUT_TOKENS, max(1024, context_window // 2))

    reasoning_enabled = thinking_level != "off"
    model_entry: dict[str, Any] = {
        "id": model_id,
        "name": model_id,
        "reasoning": reasoning_enabled,
        "input": ["text", "image"],
        "contextWindow": context_window,
        "maxTokens": max_tokens,
        "compat": {
            "supportsDeveloperRole": True,
            "supportsMaxOutputTokens": True,
            "promptCacheKeyMode": "disabled",
        },
    }
    if reasoning_enabled:
        model_entry["thinkingLevelMap"] = {
            "minimal": "minimal",
            "low": "low",
            "medium": "medium",
            "high": "high",
            "xhigh": "xhigh",
            "max": "max",
        }

    models_payload: dict[str, Any] = {
        "providers": {
            _PROVIDER_NAME: {
                "baseUrl": model_endpoint.rstrip("/"),
                "apiKey": api_key or "pi-rua-local",
                "api": "openai-responses",
                "models": [model_entry],
            }
        }
    }
    _write_json_file(agent_dir / "models.json", models_payload, secret=True)

    compaction_cfg: dict[str, Any] = {"enabled": bool(auto_compaction)}
    if auto_compaction and context_spec.auto_compact_token_limit is not None:
        reserve_tokens = max(1, context_window - context_spec.auto_compact_token_limit)
        compaction_cfg["reserveTokens"] = reserve_tokens

    settings_payload: dict[str, Any] = {
        "defaultProvider": _PROVIDER_NAME,
        "defaultModel": model_id,
        "defaultThinkingLevel": thinking_level,
        "transport": "sse",
        "cacheWarming": "off",
        "enableAnalytics": False,
        "quietStartup": True,
        "images": {"autoResize": False, "blockImages": False},
        "retry": {"enabled": False, "maxRetries": 0, "provider": {"maxRetries": 0}},
        "compaction": compaction_cfg,
    }
    _write_json_file(agent_dir / "settings.json", settings_payload)

    system_prompt_file = agent_dir / "system_prompt.md"
    # Keep a single space when Prompt.system is empty so Pi does not fall back to its coding preamble.
    effective_system = system_prompt if system_prompt.strip() else " "
    system_prompt_file.write_text(effective_system, encoding="utf-8")
    return system_prompt_file


def _build_pi_argv(
    *,
    binary_path: str,
    bridge_path: Path,
    model_id: str,
    thinking_level: str,
    system_prompt_file: Path,
    compiled_policy: CompiledPiAgentPolicy,
    skills_dir: Path | None,
) -> list[str]:
    """Assemble the isolated `pi --mode rpc` command line enforcing exact tool and skill policy."""
    argv: list[str] = [
        binary_path,
        "--mode",
        "rpc",
        "--offline",
        "--no-session",
        "--no-extensions",
        "--no-mcp",
        "--no-prompt-templates",
        "--no-themes",
        "--no-context-files",
        "--no-skills",
        "-e",
        str(bridge_path),
        "--provider",
        _PROVIDER_NAME,
        "--model",
        model_id,
        "--thinking",
        thinking_level,
        "--system-prompt",
        str(system_prompt_file),
    ]

    if compiled_policy.native_skills_enabled and skills_dir is not None and skills_dir.is_dir():
        argv.extend(["--skill", str(skills_dir)])

    mcp_glob = f"{MCP_TOOL_PREFIX}*"
    if compiled_policy.no_builtin_tools:
        argv.append("--no-builtin-tools")
        argv.extend(["--tools", mcp_glob])
    else:
        argv.extend(["--tools", ",".join([*compiled_policy.allowed_native_tools, mcp_glob])])

    if compiled_policy.disallowed_native_tools:
        argv.extend(["--exclude-tools", ",".join(compiled_policy.disallowed_native_tools)])

    return argv


class PiAgent(PiAgentConfig):
    """Agent backed by an isolated `@earendil-works/pi-coding-agent` RPC subprocess."""

    capabilities = AgentCapabilities(tool_event_source="agent")

    def __init__(
        self,
        *,
        model: str | None = None,
        timeout_s: float | None = 10800,
        thinking_level: str = "off",
        binary: str | None = None,
        startup_timeout_s: float = PI_DEFAULT_STARTUP_TIMEOUT_S,
        mcp_timeout_s: int = PI_DEFAULT_MCP_TIMEOUT_S,
        auto_compaction: bool | None = None,
        context_policy: str = "identity",
        cwd: str | None = None,
        api_key: str | None = None,
        context_window: int | None = None,
        auto_compact_token_limit: int | None = None,
        backend_policy: Any = None,
        native_skills_enabled: bool = False,
        stop_on_episode_ended: bool = False,
    ) -> None:
        if thinking_level not in PI_THINKING_LEVELS:
            raise ValueError(f"Unsupported Pi thinking level: {thinking_level!r}")
        self._context_spec = ModelContextSpec(
            context_window=context_window,
            auto_compact_token_limit=auto_compact_token_limit,
        )
        self._model = model or "pi-model"
        self._timeout_s = timeout_s
        self._deadline = None if timeout_s is None else time.monotonic() + float(timeout_s)
        self._thinking_level = thinking_level
        self._binary = validate_pi_binary(binary)
        self._startup_timeout_s = float(startup_timeout_s)
        self._mcp_timeout_s = int(mcp_timeout_s)
        self._auto_compaction = auto_compaction
        self._context_policy = str(context_policy or "identity")
        self._cwd = cwd
        self._api_key = api_key
        self._backend_policy = backend_policy
        self._native_skills_enabled = bool(native_skills_enabled)
        self._stop_on_episode_ended = bool(stop_on_episode_ended)

        self._sdk_events = PiAgentEventAdapter()
        self._binding: PiAgentResponsesBinding | None = None
        self._state_lock = threading.RLock()
        self._cancel_event = threading.Event()
        self._cancel_reason: str | None = None
        self._transport: PiRpcTransport | None = None
        self._mcp_server: HttpMcpServer | None = None
        self._temp_dir: TemporaryDirectory[str] | None = None

    def model_runtime(self, profile: str, event_bus: EventBus | None = None) -> ModelRuntime:
        compiled = BackendPolicyCompiler.compile_pi_agent(
            self._backend_policy,
            native_skills_enabled=self._native_skills_enabled,
        )
        self._sdk_events = PiAgentEventAdapter()
        self._binding = PiAgentResponsesBinding(
            event_bus=event_bus,
            sdk_events=self._sdk_events,
            allow_file_read=compiled.allow_file_read,
        )
        return ModelRuntime(
            TRACE_DIRECTORY,
            build_provider_adapter(profile, client_protocol=self.model_protocol),
            ResponsesProtocol(trace_client="pi_agent"),
            self._binding,
            finalize_model_records,
        )

    def finalize_without_provider(self, result: AgentResult, session_dir: Path | None) -> None:
        if session_dir is not None and result.trace_format == TRACE_FORMAT:
            result.train_error = "Pi Agent model records require --provider-url"

    def cancel(self, reason: str) -> None:
        with self._state_lock:
            if not self._cancel_reason:
                self._cancel_reason = reason
            transport = self._transport
        self._cancel_event.set()
        if transport is not None:
            transport.abort()

    def close(self) -> None:
        with self._state_lock:
            transport = self._transport
            self._transport = None
            mcp_server = self._mcp_server
            self._mcp_server = None
            temp_dir = self._temp_dir
            self._temp_dir = None

        errors: list[str] = []
        if transport is not None:
            try:
                transport.close()
            except Exception as exc:
                errors.append(f"transport close failed: {exc}")
        if mcp_server is not None:
            try:
                mcp_server.stop()
            except Exception as exc:
                errors.append(f"MCP server close failed: {exc}")
        if temp_dir is not None:
            try:
                temp_dir.cleanup()
            except Exception as exc:
                errors.append(f"temp dir cleanup failed: {exc}")
        if errors:
            raise RuntimeError("; ".join(errors))

    def _remaining_budget(self) -> float | None:
        if self._deadline is None:
            return None
        return max(0.0, self._deadline - time.monotonic())

    def _resolve_dirs(self, session_dir: Path | None) -> tuple[Path, Path]:
        if session_dir is not None:
            root = Path(session_dir).resolve()
            root.mkdir(parents=True, exist_ok=True)
            agent_dir = root / ".pi_agent"
            scratch_dir = root / "scratch"
            scratch_dir.mkdir(parents=True, exist_ok=True)
            return agent_dir, scratch_dir

        if self._temp_dir is None:
            self._temp_dir = TemporaryDirectory(prefix="pi-rua-pi-agent-")
        root = Path(self._temp_dir.name).resolve()
        agent_dir = root / ".pi_agent"
        if self._cwd is not None:
            scratch_dir = Path(self._cwd).resolve()
            scratch_dir.mkdir(parents=True, exist_ok=True)
        else:
            scratch_dir = root / "scratch"
            scratch_dir.mkdir(parents=True, exist_ok=True)
        return agent_dir, scratch_dir

    def run(
        self,
        *,
        prompt: Prompt,
        task: str,
        toolkit: Toolkit,
        executor: ToolExecutor,
        max_turns: int = 50,
        event_bus: EventBus | None = None,
        session_dir: Path | None = None,
        model_endpoint: str | None = None,
    ) -> AgentResult:
        """Execute one episode through an isolated `pi --mode rpc` subprocess."""
        if self._deadline is not None and time.monotonic() >= self._deadline:
            return AgentResult(
                stop_reason="wall_time_limit",
                message="Episode deadline reached during startup",
                trace_format=TRACE_FORMAT,
            )
        if not model_endpoint:
            raise ValueError("PiAgent.run requires model_endpoint (configure --provider-url)")
        if not _BRIDGE_PATH.is_file():
            raise FileNotFoundError(f"Pi Agent MCP bridge extension not found: {_BRIDGE_PATH}")

        binary_path = resolve_pi_binary(self._binary)
        started = time.monotonic()

        if event_bus is not None:
            event_bus.emit(
                AgentRunStarted(
                    instruction=task,
                    model=self._model,
                    agent_backend="pi_agent",
                    tool_event_source=self.capabilities.tool_event_source,
                )
            )

        self._cancel_event.clear()
        with self._state_lock:
            self._cancel_reason = None

        compiled_policy = self._compile_policy(executor)
        if self._binding is not None:
            self._binding.set_allow_file_read(compiled_policy.allow_file_read)

        agent_dir, scratch_dir = self._resolve_dirs(session_dir)
        system_prompt_file = _write_pi_agent_config(
            agent_dir=agent_dir,
            model_id=self._model,
            model_endpoint=model_endpoint,
            api_key=self._api_key,
            thinking_level=self._thinking_level,
            context_spec=self._context_spec,
            auto_compaction=_resolve_auto_compaction(self._auto_compaction, self._context_policy),
            system_prompt=prompt.system or "",
        )

        mcp_token = secrets.token_hex(32)
        mcp_server = HttpMcpServer(executor, event_bus=event_bus, auth_token=mcp_token)
        mcp_url = mcp_server.start()
        with self._state_lock:
            self._mcp_server = mcp_server

        tagged_completion_tools = discover_completion_tools(toolkit, executor)
        completion_tool = (
            tagged_completion_tools[0]
            if tagged_completion_tools
            else discover_completion_tool_name(toolkit, executor)
        )
        run_state = PiRunState(
            event_bus=event_bus,
            adapter=self._sdk_events,
            completion_tools=tagged_completion_tools,
        )

        interrupted = False
        tb: str | None = None
        transport: PiRpcTransport | None = None
        try:
            skills_dir = scratch_dir / ".agents" / "skills"
            argv = _build_pi_argv(
                binary_path=binary_path,
                bridge_path=_BRIDGE_PATH,
                model_id=self._model,
                thinking_level=self._thinking_level,
                system_prompt_file=system_prompt_file,
                compiled_policy=compiled_policy,
                skills_dir=skills_dir if compiled_policy.native_skills_enabled else None,
            )
            effective_completion_tools = (
                tagged_completion_tools
                if tagged_completion_tools
                else tuple(get_completion_tool_fallbacks().keys())
            )
            env = build_isolated_env(
                agent_dir=agent_dir,
                mcp_url=mcp_url,
                mcp_token=mcp_token,
                mcp_timeout_s=self._mcp_timeout_s,
                allowed_native_tools=compiled_policy.allowed_native_tools,
                tool_prefix=MCP_TOOL_PREFIX,
                model_endpoint=model_endpoint,
                stop_on_episode_ended=self._stop_on_episode_ended,
                max_turns=max_turns,
                completion_tools=effective_completion_tools,
            )
            transport = PiRpcTransport(argv, cwd=str(scratch_dir), env=env)
            with self._state_lock:
                self._transport = transport

            self._handshake(transport, event_bus)
            self._execute_prompt_loop(
                transport=transport,
                run_state=run_state,
                user_prompt=prompt.user,
                max_turns=max_turns,
                completion_tool=completion_tool,
            )
        except KeyboardInterrupt:
            interrupted = True
            self.cancel("interrupted")
            run_state.stop_reason = "interrupted"
        except (PiRpcTimeoutError, PiRpcClosedError, PiRpcError) as exc:
            self._record_runtime_error(run_state, exc)
            tb = traceback.format_exc()
        except Exception as exc:
            self._record_runtime_error(run_state, exc)
            tb = traceback.format_exc()
        finally:
            self._cleanup_run_resources(transport, mcp_server)

        return self._build_result(
            run_state=run_state,
            elapsed_s=time.monotonic() - started,
            interrupted=interrupted,
            tb=tb,
        )

    def _compile_policy(self, executor: ToolExecutor) -> CompiledPiAgentPolicy:
        allowed_mcp: set[str] = set()
        if hasattr(executor, "get_tool_schemas"):
            for schema in executor.get_tool_schemas() or ():
                if isinstance(schema, dict) and isinstance(schema.get("name"), str):
                    allowed_mcp.add(MCP_TOOL_PREFIX + schema["name"])
        return BackendPolicyCompiler.compile_pi_agent(
            self._backend_policy,
            allowed_mcp_names=frozenset(allowed_mcp),
            native_skills_enabled=self._native_skills_enabled,
        )

    def _handshake(self, transport: PiRpcTransport, event_bus: EventBus | None) -> None:
        remaining = self._remaining_budget()
        timeout_s = self._startup_timeout_s if remaining is None else min(self._startup_timeout_s, remaining)
        if timeout_s <= 0:
            raise PiRpcTimeoutError("Episode deadline reached before Pi RPC startup handshake")
        state_data = transport.get_state(timeout_s=timeout_s)
        session_id = str(state_data.get("sessionId") or "")
        started_activity = self._sdk_events.set_main_agent(session_id)
        if event_bus is not None:
            event_bus.emit(started_activity)

    def _execute_prompt_loop(
        self,
        *,
        transport: PiRpcTransport,
        run_state: PiRunState,
        user_prompt: str,
        max_turns: int,
        completion_tool: str | None,
    ) -> None:
        max_continuations = _MAX_INCOMPLETE_CONTINUATIONS if completion_tool is not None else 0
        next_input = user_prompt

        for attempt in range(max_continuations + 1):
            if self._check_cancelled_or_expired(run_state):
                return
            if attempt > 0:
                if max_turns > 0 and run_state.turns >= max_turns:
                    run_state.stop_reason = "max_turns"
                    return
                logger.warning(
                    "Pi Agent turn completed without completion tool while episode is active; "
                    "continuing (%d/%d)",
                    attempt,
                    max_continuations,
                )

            run_state.reset_for_prompt()
            tool_calls_before = run_state.tool_calls
            prompt_timeout = self._remaining_budget()
            if prompt_timeout is not None and prompt_timeout <= 0:
                run_state.stop_reason = "wall_time_limit"
                return
            transport.prompt(
                next_input,
                timeout_s=min(self._startup_timeout_s, prompt_timeout)
                if prompt_timeout is not None
                else self._startup_timeout_s,
            )
            self._drain_until_settled(
                transport=transport,
                run_state=run_state,
                max_turns=max_turns,
            )

            should_stop = (
                not run_state.completed
                or run_state.finish_request is not None
                or run_state.episode_ended
                or bool(run_state.stop_reason)
                or bool(run_state.error)
                or self._cancel_event.is_set()
                or (
                    attempt > 0
                    and run_state.tool_calls == tool_calls_before
                    and not run_state.pending_reasoning
                )
            )
            if should_stop:
                return
            next_input = _continuation_prompt(completion_tool)

    def _drain_until_settled(
        self,
        *,
        transport: PiRpcTransport,
        run_state: PiRunState,
        max_turns: int,
    ) -> None:
        abort_sent = False
        abort_deadline: float | None = None

        while not run_state.settled:
            if not abort_sent and self._check_cancelled_or_expired(run_state):
                transport.abort()
                abort_sent = True
                abort_deadline = time.monotonic() + 5.0
            if abort_deadline is not None and time.monotonic() >= abort_deadline:
                return

            remaining = self._remaining_budget()
            poll_s = _EVENT_POLL_SLICE_S if remaining is None else min(_EVENT_POLL_SLICE_S, max(0.01, remaining))
            is_eof, event = transport.next_event(timeout_s=poll_s)
            if is_eof:
                if not run_state.stop_reason and not self._cancel_event.is_set() and not run_state.settled:
                    tail = transport.stderr_tail(600)
                    suffix = f": {tail}" if tail else ""
                    run_state.error = run_state.error or f"Pi RPC process exited unexpectedly{suffix}"
                return
            if event is None:
                continue

            should_abort = run_state.consume(
                event,
                max_turns=max_turns,
                stop_on_episode_ended=self._stop_on_episode_ended,
            )
            if should_abort and not abort_sent:
                transport.abort()
                abort_sent = True
                abort_deadline = time.monotonic() + 5.0

    def _check_cancelled_or_expired(self, run_state: PiRunState) -> bool:
        if self._cancel_event.is_set():
            with self._state_lock:
                reason = self._cancel_reason or "cancelled"
            if not run_state.stop_reason:
                run_state.stop_reason = reason
            return True
        if self._deadline is not None and time.monotonic() >= self._deadline:
            if not run_state.stop_reason:
                run_state.stop_reason = "wall_time_limit"
            return True
        return False

    def _record_runtime_error(self, run_state: PiRunState, exc: Exception) -> None:
        expected_stop = run_state.stop_reason in {
            "max_turns",
            "wall_time_limit",
            "interrupted",
            "cancelled",
            "episode_ended",
        }
        if expected_stop or self._cancel_event.is_set():
            if not run_state.stop_reason:
                with self._state_lock:
                    run_state.stop_reason = self._cancel_reason or "cancelled"
            return
        if isinstance(exc, PiRpcTimeoutError) and self._deadline is not None and time.monotonic() >= self._deadline:
            run_state.stop_reason = "wall_time_limit"
            return
        run_state.error = run_state.error or f"{type(exc).__name__}: {exc}"
        logger.error("Pi Agent session error: %s", run_state.error)

    def _cleanup_run_resources(
        self,
        transport: PiRpcTransport | None,
        mcp_server: HttpMcpServer | None,
    ) -> None:
        with self._state_lock:
            if self._transport is transport:
                self._transport = None
            if self._mcp_server is mcp_server:
                self._mcp_server = None
        if transport is not None:
            try:
                transport.close()
            except Exception as exc:
                logger.warning("Error closing Pi RPC transport: %s", exc)
        if mcp_server is not None:
            try:
                mcp_server.stop()
            except Exception as exc:
                logger.warning("Error stopping Pi Agent HttpMcpServer: %s", exc)

    def _build_result(
        self,
        *,
        run_state: PiRunState,
        elapsed_s: float,
        interrupted: bool,
        tb: str | None,
    ) -> AgentResult:
        finish_request = run_state.finish_request
        stop_reason = run_state.stop_reason
        error = run_state.error
        normal_episode_end = run_state.episode_ended and stop_reason == "episode_ended"

        if finish_request:
            message = (
                str(finish_request.get("summary") or "")
                or str(finish_request.get("message") or "")
                or "\n".join(run_state.texts)
            )
        elif run_state.texts:
            message = "\n".join(run_state.texts)
        elif normal_episode_end and error is None:
            message = "Episode ended natively by environment"
        elif error:
            message = ""
        else:
            message = "Pi Agent session ended without output"

        success = (
            (finish_request is not None and not stop_reason)
            or normal_episode_end
        ) and error is None

        result = AgentResult(
            success=success,
            message=message,
            error=error,
            stop_reason=stop_reason,
            turns_used=run_state.turns,
            tool_calls=run_state.tool_calls,
            steps_used=run_state.steps,
            elapsed_s=elapsed_s,
            main_thread_id=self._sdk_events.main_agent_id,
            trace_format=TRACE_FORMAT,
            traceback=tb,
        )
        if interrupted:
            result.success = False
            result.stop_reason = "interrupted"
            result.error = "Interrupted by user (Ctrl-C)"
            raise AgentInterrupted(result)
        return result
