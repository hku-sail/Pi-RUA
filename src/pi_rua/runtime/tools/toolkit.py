"""Tool declarations, single-pass validated bindings, results, and the Toolkit registry."""

from __future__ import annotations

import threading
from collections.abc import Callable
from copy import deepcopy
from typing import Any

from pi_rua.core.tool_contracts import (
    CompactContext,
    CompactFn,
    ImageAttachment,
    PrepareFn,
    ToolConfigRegistry,
    ToolConfigSpec,
    ToolDef,
    ToolExecutionPolicy,
    ToolMetadata,
    ToolOutput,
    ToolProvider,
    ToolSpec,
    constraint_summary,
    pydantic_model_to_input_schema,
    schema,
    tool,
    validate_tool_arguments,
)
from pi_rua.runtime.telemetry.logging import get_logger

logger = get_logger("toolkit")


class Toolkit:
    """Register tools, expose schemas and metadata, and dispatch calls with single validation."""

    def __init__(self):
        self._tools: dict[str, ToolDef] = {}
        self._event_bus: Any = None
        self._tool_execution_seq: int = 0
        self._sequence_lock = threading.Lock()
        self._solved_fn: Callable[[], bool | None] | None = None

    def register_tools(self, tools: list[ToolDef]) -> None:
        for tool_def in tools:
            if tool_def.name in self._tools:
                raise ValueError(f"tool already registered: {tool_def.name}")
            self._tools[tool_def.name] = tool_def

    def set_solved_fn(self, fn: Callable[[], bool | None]) -> None:
        """Set the official task outcome callback read at agent completion."""
        self._solved_fn = fn

    def task_succeeded(self) -> bool | None:
        """Return official task completion, or None when no callback is available."""
        if self._solved_fn is None:
            return None
        result = self._solved_fn()
        return None if result is None else bool(result)

    def set_event_bus(self, bus: Any) -> None:
        """Inject the EventBus used by execute_tool() to emit ToolResult."""
        self._event_bus = bus

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        """Return tool declarations for encoding by the selected agent adapter."""
        return [t.spec for t in self._tools.values()]

    def get_tool_metadata(self) -> dict[str, ToolMetadata]:
        """Return self-describing metadata for every registered tool."""
        return {name: tool_def.metadata for name, tool_def in self._tools.items()}

    def _emit_result(self, name: str, input_dict: dict[str, Any], result: ToolOutput, seq: int) -> None:
        if not self._event_bus:
            return
        from pi_rua.runtime.events import ToolResult as ToolResultEvent
        from pi_rua.runtime.execution import current_execution_id
        from pi_rua.runtime.execution.correlation import current_call

        result_dict = result.to_dict()
        self._event_bus.emit(
            ToolResultEvent(
                tool_name=name,
                arguments=input_dict,
                success=result_dict.get("success", True),
                output=result_dict,
                images=tuple(result.images),
                tool_execution_seq=seq,
                execution_id=current_execution_id() or "",
                **current_call(),
            )
        )

    def record_tool_result(self, name: str, input_dict: dict[str, Any], result: ToolOutput) -> ToolOutput:
        """Allocate a sequence number and emit ToolResult for an intercepted call."""
        with self._sequence_lock:
            self._tool_execution_seq += 1
            seq = self._tool_execution_seq
        self._emit_result(name, input_dict, result, seq)
        return result

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolOutput:
        """Validate once, execute a tool, return its structured result, and emit ToolResult."""
        tool_def = self._tools.get(name)
        if tool_def is None:
            return ToolOutput(success=False, error=f"Unknown tool: {name}")

        # Handlers may run concurrently; allocate execution sequence numbers under a separate lock.
        with self._sequence_lock:
            self._tool_execution_seq += 1
            tool_execution_seq = self._tool_execution_seq

        validated, error_output = validate_tool_arguments(tool_def, input_dict)
        if error_output is not None:
            self._emit_result(name, input_dict, error_output, tool_execution_seq)
            return error_output

        # Emit ToolResult even when a handler raises so the failure is recorded.
        try:
            if tool_def.accepts_model:
                result = tool_def.handler(validated)
            else:
                result = tool_def.handler(**validated)
        except Exception as e:
            import traceback

            tb_lines = traceback.format_exc().splitlines()
            logger.error("tool %s raised:\n%s", name, "\n".join(tb_lines))
            result = ToolOutput(
                success=False,
                error=f"{type(e).__name__}: {e}",
                extra={"traceback": "\n".join(tb_lines[-10:])},
            )
        else:
            if not isinstance(result, ToolOutput):
                raise TypeError(
                    f"tool {name!r} returned {type(result).__name__}, "
                    f"expected ToolOutput"
                )

        self._emit_result(name, input_dict, result, tool_execution_seq)
        return result

    def get_tool_names(self) -> list[str]:
        return list(self._tools.keys())

    def get_tool_provider_id(self, name: str) -> str:
        tool_def = self._tools.get(name)
        return tool_def.provider_id if tool_def is not None else "unknown"

    @property
    def tool_execution_seq(self) -> int:
        with self._sequence_lock:
            return self._tool_execution_seq

    def close(self) -> None:
        pass


def bind_tools(specs, *, provider_id, handlers, invoke=None):
    """Bind ToolSpecs to handlers; prefer Pydantic args_model single validation when present."""

    def bind(item: ToolSpec, handler):
        bound_handler: Callable[..., Any]
        if item.args_model is not None:
            def _handle_model(*args, **arguments):
                return handler(*args, **arguments) if invoke is None else invoke(handler, *args, **arguments)

            bound_handler = _handle_model
        else:
            import jsonschema

            def _handle_schema(**arguments):
                try:
                    jsonschema.validate(arguments, item.input_schema)
                except jsonschema.ValidationError as error:
                    field = ".".join(map(str, error.absolute_path)) or "arguments"
                    return ToolOutput(
                        success=False,
                        error=f"{field}: {error.message}",
                        extra={
                            "no_execution": True,
                            "validation": {
                                "field": field,
                                "constraint": error.validator,
                                "allowed": error.validator_value,
                                "received": error.instance,
                            },
                        },
                    )
                return handler(**arguments) if invoke is None else invoke(handler, **arguments)

            bound_handler = _handle_schema

        return ToolDef(
            name=item.name,
            spec={
                "name": item.name,
                "description": item.description + constraint_summary(item.input_schema),
                "input_schema": deepcopy(item.input_schema),
            },
            handler=bound_handler,
            readonly=item.readonly,
            provider_id=provider_id,
            metadata=item.metadata,
            args_model=item.args_model,
        )

    return [bind(item, handlers[item.name]) for item in specs]


__all__ = [
    "CompactContext",
    "CompactFn",
    "ImageAttachment",
    "PrepareFn",
    "ToolConfigRegistry",
    "ToolConfigSpec",
    "ToolDef",
    "ToolExecutionPolicy",
    "ToolMetadata",
    "ToolOutput",
    "ToolProvider",
    "ToolSpec",
    "Toolkit",
    "bind_tools",
    "constraint_summary",
    "pydantic_model_to_input_schema",
    "schema",
    "tool",
    "validate_tool_arguments",
]
