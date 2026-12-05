"""Model context contracts, independent of trimming algorithms."""

from __future__ import annotations

import importlib
import inspect
import json
import threading
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol, cast

from pi_rua.core.constants import IMAGE_REF_KEYS
from pi_rua.core.tool_contracts import ToolMetadata


class MemoryPolicyError(ValueError):
    """The memory intervention could not produce a valid actor request."""


class MemoryInputValidationError(MemoryPolicyError):
    """Caller request or persisted checkpoint failed explicit memory input validation."""


_ENVELOPE_ITEMS_KEYS = ("input", "contents", "messages")


def _shallow_copy_envelope(body: dict[str, Any], items_key: str | None = None) -> dict[str, Any]:
    """Structural Copy-on-Write copy of top-level request envelope and items list only."""
    shallow = dict(body)
    keys = (items_key,) if items_key is not None else _ENVELOPE_ITEMS_KEYS
    for key in keys:
        if isinstance(shallow.get(key), list):
            shallow[key] = list(shallow[key])
    return shallow


@dataclass(frozen=True)
class ContextRequest:
    """Native wire request snapshot consumed by a context policy.

    Policies treat individual item dicts (including embedded base64 image payloads) as
    read-only and perform structural Copy-on-Write only on modified items.
    """

    body: dict[str, Any]
    preserve_history: bool = False
    wire_format: str = "responses"
    thread_id: str = ""

    @classmethod
    def from_dict(cls, body: dict[str, Any]) -> ContextRequest:
        return cls(_shallow_copy_envelope(body))

    @property
    def items_key(self) -> str:
        return {"gemini": "contents", "messages": "messages"}.get(self.wire_format, "input")

    @property
    def items(self) -> tuple[Any, ...]:
        value = self.body.get(self.items_key, [])
        return tuple(value) if isinstance(value, list) else ()

    def with_items(self, items: list[Any]) -> ContextRequest:
        body = dict(self.body)
        body[self.items_key] = list(items)
        return replace(self, body=body)


@dataclass(frozen=True)
class ContextBlock:
    """Smallest trim unit; tool calls and their results stay in the same block."""

    item_ids: tuple[str, ...]
    items: tuple[Any, ...]
    kind: str
    pinned: bool = False
    observation: bool = False


@dataclass(frozen=True)
class ContextBudget:
    max_estimated_input_tokens: int
    target_estimated_input_tokens: int
    reserve_output_tokens: int = 0
    keep_recent_blocks: int = 4
    keep_observation_blocks: int = 1

    def __post_init__(self) -> None:
        if self.max_estimated_input_tokens < 1:
            raise ValueError("max_estimated_input_tokens must be positive")
        if not 0 < self.target_estimated_input_tokens <= self.max_estimated_input_tokens:
            raise ValueError("target_estimated_input_tokens must be in (0, max_estimated_input_tokens]")
        if self.reserve_output_tokens < 0:
            raise ValueError("reserve_output_tokens cannot be negative")
        if self.reserve_output_tokens >= self.max_estimated_input_tokens:
            raise ValueError(
                "reserve_output_tokens must be smaller than max_estimated_input_tokens"
            )
        if self.keep_recent_blocks < 0 or self.keep_observation_blocks < 0:
            raise ValueError("retention counts cannot be negative")

    @property
    def trigger_tokens(self) -> int:
        return self.max_estimated_input_tokens - self.reserve_output_tokens

    @property
    def target_tokens(self) -> int:
        return min(self.target_estimated_input_tokens, self.trigger_tokens)


@dataclass(frozen=True)
class ContextDecision:
    request: ContextRequest
    policy: str
    version: str
    truncated: bool
    estimated_tokens_before: int
    estimated_tokens_after: int
    kept_item_ids: tuple[str, ...]
    dropped_item_ids: tuple[str, ...] = ()
    reason: str = ""
    decision_id: str = ""
    options: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.policy,
            "wire_format": self.request.wire_format,
            "version": self.version,
            "decision_id": self.decision_id,
            "truncated": self.truncated,
            "estimated_tokens_before": self.estimated_tokens_before,
            "estimated_tokens_after": self.estimated_tokens_after,
            "kept_item_ids": list(self.kept_item_ids),
            "dropped_item_ids": list(self.dropped_item_ids),
            "reason": self.reason,
            "options": dict(self.options),
        }


@dataclass(frozen=True)
class PreparedContext:
    original: dict[str, Any]
    effective: dict[str, Any]
    decision: ContextDecision


@dataclass(frozen=True)
class ContextPolicyRuntime:
    """Optional runtime dependencies supplied by a gateway to context policies."""

    trace_dir: Path | str | None = None
    adapter_profile: str = ""
    memory_api_key: str | None = None
    aux_client_factory: Callable[[], Any] | None = None
    memory_domain_adapter: Any | None = None
    tool_metadata: Mapping[str, ToolMetadata] | None = None


class ContextPolicy(Protocol):
    name: str
    version: str

    @property
    def options(self) -> dict[str, Any]: ...

    def select(self, request: ContextRequest) -> ContextDecision: ...


DEFAULT_IMAGE_TOKENS = 320

_IMAGE_BLOCK_TYPES = frozenset({"input_image", "output_image", "image_url", "image"})
_IMAGE_BLOCK_KEYS = ("image_url", "image_ref", "url", "source", "file_id", "data")


def _is_base64_image_data_url(value: str) -> bool:
    if not value.startswith("data:image/"):
        return False
    comma = value.find(",", 11)
    return comma != -1 and value[:comma].endswith(";base64")


def _is_image_dict(value: dict[Any, Any]) -> bool:
    if any(key in value for key in IMAGE_REF_KEYS):
        return True
    if isinstance(value.get("image_ref"), str):
        return True
    mime = value.get("mime_type") or value.get("mimeType") or value.get("media_type")
    if isinstance(mime, str) and mime.startswith("image/"):
        if isinstance(value.get("data"), str):
            return True
        image_url = value.get("image_url")
        if isinstance(image_url, dict) and any(key in image_url for key in IMAGE_REF_KEYS):
            return True
    block_type = value.get("type")
    if isinstance(block_type, str) and block_type in _IMAGE_BLOCK_TYPES:
        if any(key in value for key in _IMAGE_BLOCK_KEYS):
            return True
    return False


def _strip_images(value: Any) -> tuple[Any, int]:
    """Return a view with image payloads stripped (zero-copy when none exist) and image count."""
    if isinstance(value, str):
        if _is_base64_image_data_url(value):
            return None, 1
        return value, 0
    if isinstance(value, dict):
        if _is_image_dict(value):
            return None, 1
        total_images = 0
        out: dict[Any, Any] | None = None
        for key, item in value.items():
            stripped, count = _strip_images(item)
            if count:
                if out is None:
                    out = dict(value)
                total_images += count
                if stripped is None:
                    out.pop(key, None)
                else:
                    out[key] = stripped
        return (out if out is not None else value), total_images
    if isinstance(value, (list, tuple)):
        total_images = 0
        out_list: list[Any] | None = None
        for index, item in enumerate(value):
            stripped, count = _strip_images(item)
            if count:
                if out_list is None:
                    out_list = list(value[:index])
                total_images += count
                if stripped is not None:
                    out_list.append(stripped)
            elif out_list is not None:
                out_list.append(item)
        return (out_list if out_list is not None else value), total_images
    return value, 0


def count_images(value: object) -> int:
    """Count inline or externalized image payloads in a request body or item sequence."""
    _, image_count = _strip_images(value)
    return image_count


def estimate_tokens(value: object, *, image_tokens: int = DEFAULT_IMAGE_TOKENS) -> int:
    """Return a stable conservative estimate; policies may supply an exact tokenizer.

    Embedded base64 / externalized image payloads are counted at ``image_tokens`` per
    image instead of charging raw base64 bytes as text tokens.
    """
    if image_tokens < 0:
        raise ValueError("image_tokens cannot be negative")
    sanitized, image_count = _strip_images(value)
    text_tokens = 0
    if sanitized is not None:
        encoded = json.dumps(
            sanitized, ensure_ascii=False, separators=(",", ":"), default=str
        ).encode()
        text_tokens = (len(encoded) + 3) // 4
    return max(1, text_tokens + image_count * image_tokens)


_CONTEXT_POLICY_REGISTRY: dict[str, Any] = {}


def register_context_policy(name: str):
    """Register a policy factory that creates a fresh instance per session."""
    if not name or not name.isidentifier():
        raise ValueError(f"invalid context policy name: {name!r}")

    def wrapper(factory):
        existing = _CONTEXT_POLICY_REGISTRY.get(name)
        if existing is not None and existing is not factory:
            raise ValueError(f"context policy already registered: {name}")
        _CONTEXT_POLICY_REGISTRY[name] = factory
        return factory

    return wrapper


def _accepts_runtime(factory: Any) -> bool:
    try:
        params = inspect.signature(factory).parameters
    except (TypeError, ValueError):
        return False
    return "runtime" in params


def create_context_policy(
    name: str,
    *,
    runtime: ContextPolicyRuntime | None = None,
    **options,
):
    """Create a fresh context policy by name."""
    if name not in _CONTEXT_POLICY_REGISTRY:
        try:
            importlib.import_module(f"pi_rua.runtime.context.policies.{name}")
        except ModuleNotFoundError as exc:
            module_name = f"pi_rua.runtime.context.policies.{name}"
            if exc.name != module_name:
                raise
            available = ", ".join(list_context_policies())
            raise ValueError(
                f"Unknown context policy: {name!r}. Available: {available}"
            ) from exc
    factory = _CONTEXT_POLICY_REGISTRY[name]
    if runtime is not None and _accepts_runtime(factory):
        return factory(runtime=runtime, **options)
    return factory(**options)


def list_context_policies() -> list[str]:
    """List registered context policies."""
    importlib.import_module("pi_rua.runtime.context.policies")
    return sorted(_CONTEXT_POLICY_REGISTRY)


class ContextManager:
    """Use one instance per provider session to isolate mutable state."""

    def __init__(self, policy: ContextPolicy) -> None:
        self._policy = policy
        self._lock = threading.Lock()
        self._next_id = 0

    @property
    def policy_metadata(self) -> dict[str, Any]:
        """Expose the selected policy in traces even when prepare fails."""
        return {
            "name": self._policy.name,
            "version": self._policy.version,
            "options": dict(self._policy.options),
        }

    def authorize(self, authorization: str | None) -> AbstractContextManager[Any]:
        authorize_fn = getattr(self._policy, "authorize", None)
        if callable(authorize_fn):
            return cast(AbstractContextManager[Any], authorize_fn(authorization))
        return nullcontext()

    def cancel(self) -> None:
        cancel_fn = getattr(self._policy, "cancel", None)
        if callable(cancel_fn):
            cancel_fn()

    def close(self) -> None:
        close_fn = getattr(self._policy, "close", None)
        if callable(close_fn):
            close_fn()

    def observe_response_usage(
        self,
        *,
        prepared: PreparedContext,
        input_tokens: int | None,
        thread_id: str = "",
    ) -> None:
        """Forward actual provider input token usage to policies that opt in."""
        if (
            isinstance(input_tokens, bool)
            or not isinstance(input_tokens, int)
            or input_tokens <= 0
        ):
            return
        observe_fn = getattr(self._policy, "observe_response_usage", None)
        if not callable(observe_fn):
            return
        effective_items = prepared.decision.request.items
        if not effective_items:
            return
        observe_fn(
            thread_id=thread_id or prepared.decision.request.thread_id,
            effective_items=effective_items,
            input_tokens=input_tokens,
        )

    def prepare(
        self, body: dict[str, Any], *, preserve_history: bool = False,
        wire_format: str = "responses", thread_id: str = "",
    ) -> PreparedContext:
        items_key = {"gemini": "contents", "messages": "messages"}.get(wire_format, "input")
        original = _shallow_copy_envelope(body, items_key)
        request = replace(
            ContextRequest.from_dict(original),
            preserve_history=preserve_history,
            wire_format=wire_format, thread_id=thread_id,
        )
        decision = self._policy.select(request)

        with self._lock:
            decision_id = f"ctx_{self._next_id:04d}"
            self._next_id += 1
        decision = replace(decision, decision_id=decision_id)
        return PreparedContext(
            original=original,
            effective=_shallow_copy_envelope(decision.request.body, items_key),
            decision=decision,
        )
