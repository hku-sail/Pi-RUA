"""Qwen/SGLang settings on pi-rua's shared Responses/Chat codec."""

from __future__ import annotations

import copy
from typing import Any

from pi_rua.core.constants import IMAGE_REF_KEYS
from pi_rua.runtime.provider.contracts import DecodedResponse, EncodedRequest
from pi_rua.runtime.provider.conversions import responses_chat

from .._chat_common import (
    decode_chat_response_with_usage,
    merge_leading_system_messages,
    sanitize_responses_input_for_chat,
)


def _image_count(value: Any, types: set[str]) -> int:
    if isinstance(value, dict):
        if any(k in value for k in IMAGE_REF_KEYS):
            raise ValueError("Recorded image references must be hydrated before replay")
        return int(value.get("type") in types) + sum(_image_count(v, types) for v in value.values())
    if isinstance(value, list):
        return sum(_image_count(v, types) for v in value)
    return 0


class SGLangChatCompletionsAdapter:
    profile_name = "sglang.chat_completions"

    def target_url(self, upstream_base_url: str, request_path: str) -> str:
        return responses_chat.target_url(upstream_base_url, request_path)

    def encode_request(self, request: dict[str, Any]) -> EncodedRequest:
        normalized = copy.deepcopy(request)
        history = normalized.get("input")
        image_count = _image_count(history, {"input_image", "output_image", "image"})
        sanitize_responses_input_for_chat(history, reject_opaque_reasoning=True)

        encoded = responses_chat.encode_request(normalized)
        body = encoded.body
        body["messages"] = merge_leading_system_messages(body["messages"], forbid_interleaved=True)
        if _image_count(body["messages"], {"image_url"}) != image_count:
            raise ValueError("Chat conversion could not preserve all input images")
        kwargs = copy.deepcopy(request.get("chat_template_kwargs") or {})
        if not isinstance(kwargs, dict):
            raise ValueError("chat_template_kwargs must be an object")
        kwargs.setdefault("enable_thinking", True)
        kwargs.setdefault("preserve_thinking", True)
        effort = (request.get("reasoning") or {}).get("effort")
        effort = effort if effort is not None else request.get("reasoning_effort", "xhigh")
        if kwargs["enable_thinking"]:
            if effort not in {"xhigh", "medium", "low"}:
                raise ValueError("Qwen3.8-Flash-Next supports reasoning effort xhigh, medium or low")
            body["reasoning_effort"] = effort
        body["chat_template_kwargs"] = kwargs
        maximum = request.get("max_output_tokens")
        if maximum is not None:
            if request.get("max_tokens") is not None and request["max_tokens"] != maximum:
                raise ValueError("Conflicting max_output_tokens and max_tokens")
            body["max_tokens"] = maximum
        else:
            body.setdefault("max_tokens", 65536)
        for key, default in (("temperature", 1.0), ("top_p", 0.95), ("top_k", 20)):
            body[key] = copy.deepcopy(request.get(key, default))
        for key in ("seed", "stop", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty"):
            if key in request:
                body[key] = copy.deepcopy(request[key])
        if body["stream"]:
            body["stream_options"] = {**copy.deepcopy(request.get("stream_options") or {}), "include_usage": True}
        return encoded

    def decode_response(self, response: bytes, decode_state: dict[str, Any]) -> DecodedResponse:
        return decode_chat_response_with_usage(response, decode_state)
