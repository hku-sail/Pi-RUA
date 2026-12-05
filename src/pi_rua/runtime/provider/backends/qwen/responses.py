"""Native Qwen Cloud (Token Plan / DashScope) Responses adapter with session-cache header."""

from __future__ import annotations

import copy
from typing import Any

from pi_rua.runtime.provider.contracts import EncodedRequest

from .._responses_common import FlatResponsesAdapter

TOKEN_PLAN_BASE_URL = "https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1"
PAYG_BASE_URL = "https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1"
DEFAULT_QWEN_MODEL = "qwen3.8-flash"
QWEN_API_KEY_ENV = "QWEN_API_KEY"
SESSION_CACHE_HEADER = "x-dashscope-session-cache"

_SUPPORTED_EFFORTS = {"low", "medium", "high", "xhigh", "max"}
_EFFORT_ALIASES = {"minimal": "low"}


class _QwenSession:
    """Injects `x-dashscope-session-cache: enable` on every Qwen Responses request."""

    def prepare_request(self, body: dict[str, Any], headers: dict[str, str], exchange: dict[str, Any]) -> None:
        for key in [k for k in headers if k.lower() == SESSION_CACHE_HEADER]:
            del headers[key]
        headers[SESSION_CACHE_HEADER] = "enable"

    def finish_request(self, exchange: dict[str, Any] | None) -> None:
        pass

    def close(self) -> None:
        pass


class QwenResponsesAdapter(FlatResponsesAdapter):
    """Qwen Token Plan / DashScope Responses API adapter (`qwen.responses`)."""

    profile_name = "qwen.responses"

    def __init__(self) -> None:
        super().__init__(lossless_images=False)

    def encode_request(self, request: dict[str, Any]) -> EncodedRequest:
        body = copy.deepcopy(request)
        reasoning = body.get("reasoning")
        raw_effort = (
            reasoning.get("effort")
            if isinstance(reasoning, dict)
            else body.pop("reasoning_effort", None)
        )

        if raw_effort == "none":
            body["enable_thinking"] = False
            body.pop("reasoning", None)
        else:
            body.setdefault("enable_thinking", True)
            if not isinstance(body["enable_thinking"], bool):
                raise ValueError("enable_thinking must be a boolean")
            if body["enable_thinking"]:
                effort_val = _EFFORT_ALIASES.get(str(raw_effort or "high"), str(raw_effort or "high"))
                if effort_val not in _SUPPORTED_EFFORTS:
                    raise ValueError(
                        f"Unsupported Qwen cloud reasoning effort {effort_val!r}; "
                        f"expected one of {sorted(_SUPPORTED_EFFORTS)}"
                    )
                r_dict = dict(reasoning) if isinstance(reasoning, dict) else {}
                r_dict["effort"] = effort_val
                body["reasoning"] = r_dict
            else:
                body.pop("reasoning", None)

        body.setdefault("max_output_tokens", 65536)
        if type(body["max_output_tokens"]) is not int or body["max_output_tokens"] <= 0:
            raise ValueError("max_output_tokens must be a positive integer")

        body.setdefault("store", False)
        return super().encode_request(body)

    def open_session(self, transport: Any, base_url: str) -> _QwenSession:
        return _QwenSession()
