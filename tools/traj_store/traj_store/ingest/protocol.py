"""WireAdapter Protocol, protocol-agnostic RawTurn IR, and shared naming/image-ref helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from traj_store.media import MediaRegistry
from traj_store.models import ExchangeUsage

IMAGE_REF_KEY = "$pi_rua_image"
IMAGE_REF_KEYS: tuple[str, ...] = ("$pi_rua_image", "$uni_robot_agent_image")

InputItemKind = Literal[
    "system_msg",
    "user_msg",
    "reasoning",
    "assistant_msg",
    "tool_call",
    "tool_result",
]


def extract_image_ref(mapping: Mapping[str, Any]) -> str | None:
    """Return archived image path from a wire image-ref mapping (`$pi_rua_image` or `$uni_robot_agent_image`)."""
    if not isinstance(mapping, Mapping):
        return None
    for key in IMAGE_REF_KEYS:
        val = mapping.get(key)
        if isinstance(val, str) and val:
            return val
    return None


def qualify_tool_name(name: str, namespace: str | None = None) -> str:
    """Qualify a Codex/MCP tool name with its namespace (matching `ns__name`)."""
    if not namespace:
        return name
    prefix = f"{namespace}__"
    return name if name.startswith(prefix) else f"{prefix}{name}"


@dataclass(frozen=True)
class NormalizedToolCall:
    """Protocol-agnostic decoded tool call emitted by an agent turn."""

    tool_call_id: str
    function_name: str
    arguments: dict[str, Any]
    raw_arguments_text: str


@dataclass(frozen=True)
class NormalizedInputItem:
    """Protocol-agnostic input item presented to a model exchange."""

    kind: InputItemKind
    role: str = ""
    content_raw: Any = None
    text: str = ""
    thinking: str = ""
    call_id: str = ""
    raw_item: Any = None
    is_error: bool = False
    tool_use_blocks: tuple[dict[str, Any], ...] = ()
    lookahead_call_id: str | None = None


@dataclass(frozen=True)
class NormalizedOutput:
    """Protocol-agnostic decoded model output for one exchange."""

    assistant_parts: tuple[str, ...] = ()
    reasoning_text: str | None = None
    tool_calls: tuple[NormalizedToolCall, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class RawTurn:
    """Decoded wire exchange ready for the unified ATIF ingest pipeline."""

    index: int
    exchange_id: str
    directory: Path
    meta: dict[str, Any]
    request: dict[str, Any] | None
    has_training_request: bool
    has_training_response: bool
    provider_response_id: str | None
    usage: ExchangeUsage
    status: str
    partial: bool
    error: str | None
    has_response_bytes: bool = False
    tools: list[dict[str, Any]] = field(default_factory=list)
    top_system_text: str = ""
    previous_response_id: str | None = None
    stop_reason: str | None = None
    skip_reason: str | None = None
    input_items: list[NormalizedInputItem] = field(default_factory=list)
    output: NormalizedOutput | None = None


ParsedTurn = RawTurn


@runtime_checkable
class WireAdapter(Protocol):
    """Protocol implemented by each agent wire decoder (`wire_codex`, `wire_claude`, ...)."""

    @property
    def protocol_name(self) -> str: ...

    @property
    def backend_name(self) -> str: ...

    @property
    def wire_subdir(self) -> str: ...

    @property
    def top_system_key(self) -> str: ...

    @property
    def error_cls(self) -> type[ValueError]: ...

    @property
    def empty_fallback_label(self) -> str: ...

    def can_handle(self, session_dir: Path) -> bool: ...

    def decode_turns(self, session_dir: Path) -> list[RawTurn]: ...

    def decode_usage(self, session_dir: Path) -> list[ExchangeUsage]: ...

    def parse_usage_dict(self, raw: Any) -> ExchangeUsage: ...

    def parse_attempt_response(
        self, response_bytes: bytes
    ) -> tuple[dict[str, Any] | None, str | None]: ...

    def convert_content(
        self,
        raw_value: Any,
        *,
        session_dir: Path,
        media_registry: MediaRegistry,
        source_role: str,
        step_id: int,
        tool_call_id: str | None,
        register_observations: bool,
        obs_ids_out: list[str] | None = None,
        image_sha256s_out: list[str] | None = None,
    ) -> tuple[str | list[dict[str, Any]], list[str]]: ...


__all__ = [
    "ExchangeUsage",
    "IMAGE_REF_KEY",
    "IMAGE_REF_KEYS",
    "InputItemKind",
    "NormalizedInputItem",
    "NormalizedOutput",
    "NormalizedToolCall",
    "ParsedTurn",
    "RawTurn",
    "WireAdapter",
    "extract_image_ref",
    "qualify_tool_name",
]
