"""Route Codex namespaced tools through SGLang's flat Responses tool schema."""

from __future__ import annotations

import copy
from typing import Any

from pi_rua.runtime.provider.contracts import EncodedRequest

from .._responses_common import FlatResponsesAdapter


class SGLangResponsesAdapter(FlatResponsesAdapter):
    profile_name = "sglang.responses"


class SGLangQwenResponsesAdapter(SGLangResponsesAdapter):
    """Keep logical assistant turns intact for Qwen's channel-free chat template."""

    profile_name = "sglang.qwen_responses"

    def encode_request(self, request: dict[str, Any]) -> EncodedRequest:
        normalized = copy.deepcopy(request)
        history = normalized.get("input")
        if isinstance(history, list):
            for item in history:
                if isinstance(item, dict) and item.get("role") == "assistant":
                    # SGLang otherwise separates reasoning and calls from a phased
                    # message, rendering spurious reasoning-only assistant turns.
                    item.pop("phase", None)
        return super().encode_request(normalized)
