"""Single-episode SDK and CLI Session lifecycles."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from types import TracebackType
from typing import Any

from pi_rua.core.integration_contracts import read_session_binding
from pi_rua.interfaces.assembly import SessionAssembly, assemble_session
from pi_rua.interfaces.config import (
    ResolvedSessionConfig,
    SessionConfig,
    resolve_agent_model_config,
    resolve_context_config,
    runtime_env,
)
from pi_rua.runtime.agents import create_agent, get_agent_backend
from pi_rua.runtime.agents.contracts import AgentInterrupted
from pi_rua.runtime.artifacts.records import RunResult
from pi_rua.runtime.context.prompt import Prompt
from pi_rua.runtime.events import (
    AgentRunFinished,
    ErrorEvent,
    Event,
    EventBus,
    SessionOpened,
)
from pi_rua.runtime.events.subscribers import (
    ConsoleSubscriber,
    EventJsonlSubscriber,
    EventSubscriptions,
)
from pi_rua.runtime.execution import connect_execution_events
from pi_rua.runtime.runner import (
    _finalize_run,
    _log_agent_result,
    _run_agent,
    close_resource,
)
from pi_rua.runtime.telemetry.logging import get_logger
from pi_rua.runtime.tools.client import ToolClient

logger = get_logger("session")


class Session:
    """Synchronous ownership of one episode, its tools, optional agent and records.

    Use one calling thread per Session. Background tool jobs share its executor;
    cancel() may be called by another thread to request agent cancellation.
    """

    def __init__(self, config: SessionConfig | ResolvedSessionConfig) -> None:
        resolved = config if isinstance(config, ResolvedSessionConfig) else config.resolve()
        self._initialize(resolved)

    def _initialize(self, args: Any, *, console: bool = False) -> None:
        self._args: Any = args
        self._console: bool = console
        self._assembly: SessionAssembly | None = None
        self._assembled_prompt: Prompt | None = None
        self._agent: Any = None
        self._agent_result: Any = None
        self._agent_started: bool = False
        self._closed: bool = False
        self._started: float = time.time()
        self._deadline: float | None = None
        self._tools: ToolClient | None = None
        self.result: RunResult | None = None
        self.events: EventBus = EventBus(retain_history=False)
        self._subscriptions: EventSubscriptions = EventSubscriptions(self.events)

    @classmethod
    def _from_resolved(cls, args: Any, *, console: bool = False) -> Session:
        session = cls.__new__(cls)
        session._initialize(args, console=console)
        return session

    @property
    def session_dir(self) -> Path:
        if self._assembly is None:
            raise RuntimeError("Session has not started")
        return self._assembly.session_dir

    @property
    def tools(self) -> ToolClient:
        self._require_active()
        if self._tools is None:
            raise RuntimeError("Session tools are not initialized")
        return self._tools

    @property
    def prompt(self) -> Prompt:
        """Return the initial guidance cached at Session.start() (pure read, zero I/O or re-audit)."""
        self._require_active()
        if self._assembled_prompt is None:
            raise RuntimeError("Session prompt has not been assembled")
        return self._assembled_prompt

    def _require_active(self) -> None:
        if self._closed or self._assembly is None:
            raise RuntimeError("Session is not open")
        if self._deadline is not None and time.monotonic() >= self._deadline:
            raise TimeoutError("Session episode budget exhausted")

    def _require_open_assembly(self) -> SessionAssembly:
        self._require_active()
        assert self._assembly is not None
        return self._assembly

    def _resolve_timeout_and_deadline(self, args: Any) -> float | None:
        if isinstance(args, ResolvedSessionConfig):
            deadline_mono = args.launch.episode_deadline_monotonic
            if deadline_mono is not None:
                remaining = max(0.001, deadline_mono - time.monotonic())
                self._deadline = deadline_mono
                return remaining
            timeout_s = float(args.launch.episode_timeout_s) if args.launch.episode_timeout_s else None
            if timeout_s is not None:
                self._deadline = time.monotonic() + timeout_s
            return timeout_s

        timeout_s = float(args.episode_timeout_s) if args.episode_timeout_s else None
        raw_deadline = getattr(args, "_episode_deadline", None)
        if raw_deadline is not None:
            timeout_s = max(0.001, float(raw_deadline) - time.time())
        if timeout_s is not None:
            self._deadline = time.monotonic() + timeout_s
        return timeout_s

    def start(self) -> Session:
        if self._closed:
            raise RuntimeError("Session is closed; create a new Session for a new episode")
        if self._assembly is not None:
            self._require_active()
            return self

        self._started = time.time()
        timeout_s = self._resolve_timeout_and_deadline(self._args)
        try:
            assembly = assemble_session(self._args)
            self._assembly = assembly
            self._args = assembly.resolved_config
            args = self._args

            if args.agent_backend is not None:
                agent_kwargs = dict(get_agent_backend(args.agent_backend).config_options(args))
                if args.agent_backend in {"codex", "claude_code", "pi_agent"}:
                    agent_kwargs["backend_policy"] = assembly.harness_bundle.resolved.backend_policy
                    sk = assembly.harness_bundle.resolved.skills
                    native_sk = bool(sk.enabled and sk.disclosure_mode == "native_sdk")
                    agent_kwargs["native_skills_enabled"] = native_sk
                    if args.agent_backend == "codex" and native_sk:
                        cat = read_session_binding(
                            assembly.integration_session,
                            "skill_catalog",
                            legacy_episode_attr="_skill_catalog",
                        )
                        agent_kwargs["expected_native_skills"] = cat.names if cat is not None else ()
                self._agent = create_agent(
                    args.agent_backend,
                    model=args.model,
                    timeout_s=timeout_s,
                    **agent_kwargs,
                )

            # Attach subscribers FIRST so every lifecycle and audit event is captured in events.jsonl.
            if self._console:
                self._subscriptions.add(ConsoleSubscriber())
            self._subscriptions.add(
                EventJsonlSubscriber(assembly.session_dir, artifacts=assembly.artifacts)
            )
            assembly.toolkit.set_event_bus(self.events)
            connect_execution_events(assembly.executor, self.events)
            self._tools = ToolClient(assembly.executor, self._require_active)

            instruction = args.instruction
            if instruction is None:
                instruction = str(assembly.integration_session.episode.instruction)
                if isinstance(args, ResolvedSessionConfig):
                    args = args.with_launch(instruction=instruction)
                    self._args = args
                    assembly.resolved_config = args
                else:
                    args.instruction = instruction

            self.events.emit(SessionOpened(integration=args.integration, instruction=instruction))

            # Assemble prompt & run strict startup audit + artifact persistence ONCE at startup.
            assembled_prompt = assembly.build_prompt(instruction)
            assembly.audit_prompt(assembled_prompt)
            self._assembled_prompt = assembled_prompt
            return self
        except KeyboardInterrupt:
            if self._assembly is not None:
                self.finish(error="Interrupted by user (Ctrl-C)")
            else:
                self._closed = True
                close_resource(self._agent)
                close_resource(self._subscriptions)
            raise
        except BaseException as error:
            if self._assembly is not None:
                self.finish(error=f"Session startup failed: {error}")
            else:
                self._closed = True
                close_resource(self._agent)
                close_resource(self._subscriptions)
            raise

    def run_agent(self) -> RunResult:
        if self._args.agent_backend is None:
            raise ValueError("run_agent requires SessionConfig.agent")
        if self._agent_started:
            raise RuntimeError("This session has already run an agent")
        try:
            self.start()
            assembly = self._require_open_assembly()
        except KeyboardInterrupt:
            self.finish(error="Interrupted by user (Ctrl-C)")
            raise
        except BaseException as error:
            self.finish(error=f"Agent startup failed: {error}")
            raise

        self._agent_started = True
        args = self._args
        initial_prompt = self.prompt
        error_msg: str | None = None
        try:
            logger.info("Task: %s", args.instruction)
            with assembly.telemetry.tracer.span(
                "agent.run", agent_backend=args.agent_backend, model=args.model
            ):
                backend_policy = assembly.harness_bundle.resolved.backend_policy
                self._agent_result = _run_agent(
                    self._agent,
                    model_config=resolve_agent_model_config(args),
                    context_config=resolve_context_config(args),
                    interaction_mode=args.interaction_mode,
                    save_raw_request=args.telemetry == "debug",
                    save_exchanges=args.save_exchanges,
                    backend_policy=backend_policy,
                    image_format=assembly.harness_bundle.resolved.agent.image_format,
                    allowed_mcp_tool_names=assembly.allowed_mcp_tool_names,
                    memory_domain_adapter=assembly.memory_domain_adapter,
                    tool_metadata=assembly.executor.get_tool_metadata(),
                    artifacts=assembly.artifacts,
                    tracer=assembly.telemetry.tracer,
                    prompt=initial_prompt,
                    task=args.instruction,
                    toolkit=assembly.toolkit,
                    executor=assembly.executor,
                    max_turns=args.max_turns,
                    event_bus=self.events,
                    session_dir=assembly.session_dir,
                )
            _log_agent_result(self._agent_result)
        except KeyboardInterrupt as error:
            self.cancel()
            error_msg = "Interrupted by user (Ctrl-C)"
            if isinstance(error, AgentInterrupted):
                self._agent_result = error.result
            else:
                self.events.emit(AgentRunFinished(success=False, message=error_msg))
            raise
        except Exception as error:
            error_msg = f"Agent crashed: {type(error).__name__}: {error}"
            logger.exception(error_msg)
            self.events.emit(ErrorEvent(message=error_msg))
            self.events.emit(AgentRunFinished(success=False, message=error_msg))
        finally:
            self.finish(error=error_msg)

        if self.result is None:
            raise RuntimeError("Session finalization did not produce a RunResult")
        return self.result

    def subscribe(self, callback: Callable[[Event], None]) -> None:
        """Observe events; callback failures are recorded without aborting execution."""
        if self._closed:
            raise RuntimeError("Session is closed")
        self._subscriptions.add(callback)

    def cancel(self) -> None:
        """Request planner cancellation; this is not a physical emergency stop."""
        if self._agent is not None and not self._closed:
            self._agent.cancel("interrupted")

    def finish(self, *, error: str | None = None) -> RunResult | None:
        """Drain work, finalize once (idempotent), persist and close owned connections."""
        if self._closed:
            return self.result
        self._closed = True
        if self._assembly is None:
            close_resource(self._subscriptions)
            return None
        assembly = self._assembly
        try:
            self.result = _finalize_run(
                assembly,
                self._subscriptions,
                self._args,
                self._agent_result,
                error,
                self._started,
                bus=self.events,
            )
            return self.result
        finally:
            for resource in (
                self._agent,
                assembly.payload_projector,
                assembly.integration_session,
                assembly.telemetry,
            ):
                close_resource(resource)

    def close(self) -> None:
        """Idempotently finish and release all owned resources."""
        self.finish()

    def __enter__(self) -> Session:
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if exc_type is None:
            error = None
        elif issubclass(exc_type, KeyboardInterrupt):
            error = "Interrupted by user (Ctrl-C)"
        else:
            error = f"{exc_type.__name__}: {exc}"
        self.finish(error=error)


def run_session(config: SessionConfig) -> RunResult:
    """Run one configured agent and return its official episode result."""
    if config.agent is None:
        raise ValueError("run requires SessionConfig.agent; use Session for direct tools")
    with Session(config) as session:
        return session.run_agent()


def run(args: Any) -> None:
    """CLI-owned presentation wraps the SDK session without changing its configuration."""
    _run_cli(args)


def _run_cli(args: Any) -> None:
    """CLI adapter retaining process deadlines and accurate exit codes outside the Python API."""
    if deadline_raw := runtime_env("EPISODE_DEADLINE"):
        deadline_unix = float(deadline_raw)
        if isinstance(args, ResolvedSessionConfig):
            mono_deadline = time.monotonic() + max(0.001, deadline_unix - time.time())
            args = args.with_launch(episode_deadline_monotonic=mono_deadline)
        else:
            args._episode_deadline = deadline_unix

    logger.info(
        "Starting: integration=%s, agent=%s, return=%s, scheduling=%s",
        args.integration,
        args.agent_backend,
        args.tool_return_mode,
        args.resource_scheduling,
    )
    logger.info(
        "Limits: max_turns=%s, timeout=%s, reasoning_effort=%s",
        args.max_turns,
        args.episode_timeout_s or "none",
        args.reasoning_effort,
    )
    session = Session._from_resolved(args, console=True)
    try:
        session.start()
    except KeyboardInterrupt as error:
        session.finish(error="Interrupted by user (Ctrl-C)")
        exit_code = (
            session.result.exit_code
            if session.result is not None and session.result.exit_code
            else 130
        )
        raise SystemExit(exit_code) from error
    except Exception as error:
        logger.error("Integration session startup failed: %s", error)
        exit_code = (
            session.result.exit_code
            if session.result is not None and session.result.exit_code
            else 1
        )
        raise SystemExit(exit_code) from error

    interrupted = False
    result: RunResult | None = None
    try:
        result = session.run_agent()
    except KeyboardInterrupt:
        interrupted = True
        result = session.result

    if interrupted:
        exit_code = result.exit_code if result is not None and result.exit_code else 130
        raise SystemExit(exit_code)
    if result is not None and result.exit_code:
        raise SystemExit(result.exit_code)
