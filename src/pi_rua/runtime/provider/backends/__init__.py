"""Provider-specific request and response adapters."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .qwen.responses import QwenResponsesAdapter
    from .sglang.chat_completions import SGLangChatCompletionsAdapter

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "QwenResponsesAdapter": (".qwen.responses", "QwenResponsesAdapter"),
    "SGLangChatCompletionsAdapter": (".sglang.chat_completions", "SGLangChatCompletionsAdapter"),
}

__all__ = [
    "QwenResponsesAdapter",
    "SGLangChatCompletionsAdapter",
]


def __getattr__(name: str) -> Any:
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_rel, attr = spec
    value = getattr(importlib.import_module(module_rel, __name__), attr)
    globals()[name] = value
    return value
