"""Anthropic Messages boundary for the Seed text-tool deployment."""
from __future__ import annotations

import copy
import json
from typing import Any

from pi_rua.runtime.provider.contracts import DecodedResponse, EncodedRequest

from .chat_completions import SeedChatCompletionsAdapter


def content_parts(content):
    if isinstance(content, str):
        return content
    result = []
    for block in content:
        if block["type"] == "text":
            result.append({"type": "input_text", "text": block["text"]})
        elif block["type"] == "image":
            source = block["source"]
            if source["type"] == "base64":
                url = "data:" + source["media_type"] + ";base64," + source["data"]
            elif source["type"] == "url":
                url = source["url"]
            else:
                raise ValueError("Unsupported Messages image source")
            result.append({"type": "input_image", "image_url": url})
        else:
            raise ValueError("Unsupported Messages content: " + block["type"])
    return result


class SeedMessagesAdapter(SeedChatCompletionsAdapter):
    profile_name = "seed.messages"

    def target_url(self, upstream_base_url: str, request_path: str) -> str:
        return upstream_base_url.rstrip("/") + "/chat/completions"

    def encode_request(self, request: dict[str, Any]) -> EncodedRequest:
        system = request.get("system", "")
        if isinstance(system, list):
            if any(b["type"] != "text" for b in system):
                raise ValueError("Seed supports only text system blocks")
            system = "\n\n".join(b["text"] for b in system)
        if request.get("tool_choice", {"type": "auto"}).get("type") != "auto":
            raise ValueError("Seed supports only automatic tool selection")
        items = []
        for message in request["messages"]:
            content = message["content"]
            if isinstance(content, str):
                items.append({"role": message["role"], "content": content})
                continue
            for block in content:
                kind = block["type"]
                if kind == "tool_use":
                    items.append({"type": "function_call", "call_id": block["id"],
                                  "name": block["name"], "arguments": json.dumps(block["input"])})
                elif kind == "tool_result":
                    output = content_parts(block.get("content", ""))
                    if block.get("is_error"):
                        label = "Tool execution error: "
                        output = label + output if isinstance(output, str) else [{"type": "input_text", "text": label}] + output
                    items.append({"type": "function_call_output", "call_id": block["tool_use_id"], "output": output})
                else:
                    items.append({"role": message["role"], "content": content_parts([block])})
        translated = {"model": request["model"], "instructions": system, "input": items,
                      "stream": False, "tools": [
                          {"type": "function", "name": t["name"], "description": t.get("description", ""),
                           "parameters": t["input_schema"]} for t in request.get("tools", [])]}
        # Match the existing Seed Responses profile's deterministic decoding budget.
        translated.update(max_tokens=min(request.get("max_tokens", 8192), 8192), temperature=0)
        encoded = super().encode_request(translated)
        return EncodedRequest(encoded.body, {**encoded.decode_state, "messages_stream": bool(request.get("stream")),
                              "model": request["model"]}, copy.deepcopy(request))

    def decode_response(self, response: bytes, decode_state: dict[str, Any]) -> DecodedResponse:
        decoded = json.loads(super().decode_response(response, decode_state).body)
        blocks = []
        for item in decoded["output"]:
            if item["type"] == "function_call":
                blocks.append({"type": "tool_use", "id": item["call_id"], "name": item["name"],
                               "input": json.loads(item["arguments"])})
            elif item["type"] == "message":
                blocks.extend({"type": "text", "text": part["text"]} for part in item["content"])
            elif item["type"] != "reasoning":
                raise ValueError("Unsupported Seed output item")
        usage = decoded.get("usage", {})
        cached = usage.get("input_tokens_details", {}).get("cached_tokens", 0)
        reason = "max_tokens" if decoded["status"] == "incomplete" else (
            "tool_use" if any(b["type"] == "tool_use" for b in blocks) else "end_turn")
        message = {"type": "message", "id": decoded["id"], "role": "assistant", "model": decode_state["model"],
                   "content": blocks, "stop_reason": reason, "stop_sequence": None,
                   "usage": {"input_tokens": max(0, usage.get("input_tokens", 0) - cached),
                             "output_tokens": usage.get("output_tokens", 0), "cache_read_input_tokens": cached,
                             "cache_creation_input_tokens": 0}}
        body = json.dumps(message).encode()
        if decode_state["messages_stream"]:
            events = [{"type": "message_start", "message": dict(message, content=[], stop_reason=None,
                       usage=dict(message["usage"], output_tokens=0))}]
            for index, block in enumerate(blocks):
                is_tool = block["type"] == "tool_use"
                initial = dict(block, input={}) if is_tool else dict(block, text="")
                delta = ({"type": "input_json_delta", "partial_json": json.dumps(block["input"])} if is_tool
                         else {"type": "text_delta", "text": block["text"]})
                events.extend([{"type": "content_block_start", "index": index, "content_block": initial},
                               {"type": "content_block_delta", "index": index, "delta": delta},
                               {"type": "content_block_stop", "index": index}])
            events.extend([{"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": None},
                            "usage": {"output_tokens": message["usage"]["output_tokens"]}}, {"type": "message_stop"}])
            body = "".join("event: " + e["type"] + "\ndata: " + json.dumps(e) + "\n\n" for e in events).encode()
        return DecodedResponse(body, body)
