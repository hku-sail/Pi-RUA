"""Adapt Seed's text tool protocol to the harness Responses contract."""
from __future__ import annotations

import copy
import json
import re
import uuid
import xml.etree.ElementTree as ET
from typing import Any

from pi_rua.runtime.provider.contracts import DecodedResponse, EncodedRequest
from pi_rua.runtime.provider.conversions import responses_chat
from pi_rua.runtime.provider.protocols.chat_completions import parse_response

_THINK = re.compile(r"<(?P<tag>think_never_used_[a-zA-Z0-9_]+)>.*?</(?P=tag)>", re.S)
_CALL = re.compile(r"<seed:tool_call>(.*?)</seed:tool_call>", re.S)
# Observed Seed delimiter typo; normalize syntax without changing names or values.
_PARAMETER_DELIMITER = re.compile(r'(<parameter name="[A-Za-z_][A-Za-z0-9_]*"):"(>)')
_GUIDANCE = '''Available tools are declared below as JSON schemas. To call a tool,
emit exactly this XML format, then wait for the tool result:
<seed:tool_call><function name="EXACT_TOOL_NAME"><parameter name="ARGUMENT_NAME">VALUE</parameter></function></seed:tool_call>
Use the exact declared function and parameter names. String parameter values are
plain XML-escaped text; arrays, objects, numbers, booleans and null use JSON values.
Never invent tool results. Tool results arrive in user messages labeled with the
call ID. Images accompanying those results are observations from that call.
'''


class SeedChatCompletionsAdapter:
    profile_name = "seed.chat_completions"

    def target_url(self, upstream_base_url: str, request_path: str) -> str:
        return responses_chat.target_url(upstream_base_url, request_path)

    def encode_request(self, request: dict[str, Any]) -> EncodedRequest:
        encoded = responses_chat.encode_request(request)
        body = encoded.body
        tools = body.pop("tools")
        declarations = {tool["function"]["name"]: tool["function"] for tool in tools}
        # This deployment does not render the standard tools field into its prompt.
        if tools:
            body["messages"].insert(0, {"role": "system", "content":
                _GUIDANCE + json.dumps(tools, ensure_ascii=False, separators=(",", ":"))})
        for message in body["messages"]:
            if message["role"] == "assistant" and message.get("tool_calls"):
                text = message.get("content") or ""
                for call in message.pop("tool_calls"):
                    function = call["function"]
                    node = ET.Element("function", name=function["name"])
                    for name, value in json.loads(function["arguments"]).items():
                        ET.SubElement(node, "parameter", name=name).text = (
                            value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))
                    text += "\n<seed:tool_call>" + ET.tostring(node, encoding="unicode") + "</seed:tool_call>"
                    text += "\nCall ID: " + call["id"]
                message["content"] = text
            elif message["role"] == "tool":
                label = "Tool result for call " + message.pop("tool_call_id") + ":\n"
                content = message.get("content") or ""
                message["role"] = "user"
                message["content"] = ([{"type": "text", "text": label}] + content
                                      if isinstance(content, list) else label + content)
        body["stream"] = False
        body.setdefault("max_tokens", 8192)
        body.setdefault("temperature", 0)
        body.pop("parallel_tool_calls", None)
        choice = body.pop("tool_choice", "auto")
        if choice != "auto":
            raise ValueError("Seed text-tool adapter supports only automatic tool selection")
        state = {**encoded.decode_state, "seed_tools": declarations}
        return EncodedRequest(body, state, encoded.training_body)

    def decode_response(self, response: bytes, decode_state: dict[str, Any]) -> DecodedResponse:
        body = copy.deepcopy(parse_response(response))
        usage = body.get("usage") or {}
        if "num_cache_hit_tokens" in usage:
            usage["prompt_tokens_details"] = {
                **(usage.get("prompt_tokens_details") or {}),
                "cached_tokens": usage["num_cache_hit_tokens"],
            }
        choice = body["choices"][0]
        message = choice["message"]
        text = _THINK.sub("", message.get("content") or "").strip()
        # Never execute a proposal from incomplete reasoning or a truncated reply.
        if "<think_never_used_" in text:
            raise ValueError("Incomplete Seed reasoning block")
        matches = list(_CALL.finditer(text))
        residual = _CALL.sub("", text).strip()
        if "<seed:tool_call" in residual or "</seed:tool_call>" in residual:
            raise ValueError("Malformed Seed tool call")
        if matches:
            if choice.get("finish_reason") == "length" or message.get("tool_calls"):
                raise ValueError("Truncated or mixed Seed tool calls")
            calls = []
            for match in matches:
                call_xml = _PARAMETER_DELIMITER.sub(r"\1\2", match.group(1))
                root = ET.fromstring("<calls>" + call_xml + "</calls>")
                if not len(root) or (root.text or "").strip():
                    raise ValueError("Empty or malformed Seed call")
                for function in root:
                    name = function.attrib.get("name")
                    if function.tag != "function" or name not in decode_state["seed_tools"]:
                        raise ValueError("Undeclared Seed tool")
                    schema = decode_state["seed_tools"][name].get("parameters", {})
                    properties = schema.get("properties", {})
                    arguments = {}
                    for parameter in function:
                        key = parameter.attrib.get("name")
                        if (parameter.tag != "parameter" or key not in properties
                                or key in arguments or len(parameter)):
                            raise ValueError("Invalid Seed tool parameter")
                        value = parameter.text or ""
                        arguments[key] = (value if properties[key].get("type") == "string"
                                          else json.loads(value))
                    import jsonschema
                    jsonschema.validate(arguments, schema)
                    calls.append({"id": "call_" + uuid.uuid4().hex, "type": "function",
                                  "function": {"name": name, "arguments": json.dumps(arguments)}})
            message["tool_calls"] = calls
            choice["finish_reason"] = "tool_calls"
        message["content"] = residual or None
        return responses_chat.decode_response(json.dumps(body).encode(), decode_state)

    def open_session(self, transport: Any, base_url: str) -> _SeedSession:
        return _SeedSession()


class _SeedSession:
    def __init__(self) -> None:
        from ztijwthelper import ZTIJwtHelper  # type: ignore[import-not-found]  # optional internal corporate SDK
        self.helper = ZTIJwtHelper()
        self.session_id = "pi-rua-" + uuid.uuid4().hex

    def prepare_request(self, body: dict, headers: dict, exchange: dict) -> None:
        token = self.helper.get_jwt_svid()
        if not token:
            raise RuntimeError("Seed Data Gateway requires a ZTI JWT")
        headers["X-Jwt-Token"] = token
        headers["X-Session-Id"] = self.session_id
        headers["x-xperf-session-id"] = self.session_id

    def finish_request(self, exchange: dict | None) -> None:
        pass

    def close(self) -> None:
        pass
