"""Pure protocol-aware tool declaration filtering for ProviderGateway.

Implements handoff/architecture_v2/yaml/README.md §7.6:
- Pure function: never mutates the input request dict.
- Supports OpenAI Responses ('responses') and Anthropic Messages ('messages').
- Matches exact tool identities (NEVER blind 'mcp__' prefix matching).
- Handles both function/custom tools AND non-function native tools (e.g. local_shell).
- Fails fast if an explicit tool_choice targets a disallowed/stripped tool.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from pi_rua.core.spec import EffectiveBackendPolicy

_RESPONSES_GENERIC_TOOL_CHOICES = frozenset({"auto", "none", "required"})
_MESSAGES_GENERIC_TOOL_CHOICES = frozenset({"auto", "any", "none"})


def _tool_identity(tool: Mapping[str, Any], protocol_name: str) -> str | None:
    """Return the canonical identity of a tool declaration in a provider request."""
    name = tool.get("name")
    tool_type = tool.get("type")
    if protocol_name == "messages":
        # Anthropic Messages custom/MCP tools use 'name'; built-in server tools may carry
        # typed tags like bash_20250124 / text_editor_* / web_search_* alongside 'name'.
        if isinstance(name, str) and name:
            return name
        if isinstance(tool_type, str) and tool_type:
            return tool_type
        return None

    # OpenAI Responses (and Chat-like normalized requests):
    # - {"type": "function", "name": "..."} or {"type": "custom", "name": "..."}
    # - {"type": "function", "function": {"name": "..."}}
    # - Built-ins without top-level name: {"type": "local_shell"}, {"type": "web_search_preview"}, ...
    if isinstance(name, str) and name:
        return name
    fn = tool.get("function")
    if isinstance(fn, Mapping) and isinstance(fn.get("name"), str) and fn["name"]:
        return fn["name"]
    if isinstance(tool_type, str) and tool_type:
        return tool_type
    return None


def _is_messages_server_builtin(tool: Mapping[str, Any]) -> bool:
    tool_type = tool.get("type")
    return isinstance(tool_type, str) and bool(tool_type) and tool_type != "custom"


def _validate_tool_choice(
    request_json: Mapping[str, Any],
    surviving_identities: frozenset[str],
    protocol_name: str,
) -> None:
    choice = request_json.get("tool_choice")
    if choice is None:
        return
    if isinstance(choice, str):
        generic = (
            _MESSAGES_GENERIC_TOOL_CHOICES
            if protocol_name == "messages"
            else _RESPONSES_GENERIC_TOOL_CHOICES
        )
        if choice not in generic and choice not in surviving_identities:
            raise ValueError(f"Explicit tool_choice={choice!r} targets a disallowed or missing tool")
        return
    if not isinstance(choice, Mapping):
        return

    ctype = choice.get("type")
    if protocol_name == "messages":
        if ctype == "tool":
            target = choice.get("name")
            if isinstance(target, str) and target not in surviving_identities:
                raise ValueError(
                    f"Explicit Messages tool_choice targets disallowed/stripped tool {target!r}"
                )
        return

    # OpenAI Responses tool_choice:
    # - {"type": "function", "name": "foo"} or {"type": "custom", "name": "foo"}
    # - {"type": "allowed_tools", "tools": [...]}
    # - {"type": "local_shell"} / {"type": "web_search_preview"}
    if ctype == "allowed_tools":
        for item in choice.get("tools") or ():
            if isinstance(item, Mapping):
                ident = _tool_identity(item, protocol_name)
                if ident and ident not in surviving_identities:
                    raise ValueError(
                        f"Explicit tool_choice.allowed_tools includes disallowed/stripped tool {ident!r}"
                    )
        return
    if isinstance(choice.get("name"), str) and choice["name"]:
        target = choice["name"]
        if target not in surviving_identities:
            raise ValueError(
                f"Explicit Responses tool_choice targets disallowed/stripped tool {target!r}"
            )
    elif isinstance(ctype, str) and ctype not in _RESPONSES_GENERIC_TOOL_CHOICES:
        fn = choice.get("function")
        target = fn.get("name") if isinstance(fn, Mapping) else ctype
        if isinstance(target, str) and target not in surviving_identities:
            raise ValueError(
                f"Explicit Responses tool_choice targets disallowed/stripped tool {target!r}"
            )


def filter_request_tools(
    request_json: Mapping[str, Any],
    *,
    backend_policy: EffectiveBackendPolicy,
    allowed_mcp_names: frozenset[str],
    protocol_name: str = "responses",
) -> tuple[dict[str, Any], list[str]]:
    """Filter outbound request['tools'] by exact EffectiveBackendPolicy + allowed MCP tool set.

    Returns (filtered_request_copy, stripped_tool_identities).
    """
    result = dict(request_json)
    raw_tools = request_json.get("tools")
    if not isinstance(raw_tools, list):
        return result, []

    if backend_policy.sdk_tools_mode == "unrestricted":
        return result, []

    allowed_native = frozenset(backend_policy.allowed_native_tools)
    allowed_mcp = frozenset(allowed_mcp_names)
    kept: list[dict[str, Any]] = []
    stripped: list[str] = []
    surviving: set[str] = set()

    for entry in raw_tools:
        if not isinstance(entry, Mapping):
            stripped.append("<invalid_tool_entry>")
            continue
        ident = _tool_identity(entry, protocol_name)
        if not ident:
            stripped.append("<unnamed_tool>")
            continue

        is_allowed = False
        if protocol_name == "messages":
            if _is_messages_server_builtin(entry):
                # Server built-in tools require explicit native allowlist match by name or type.
                tool_type = str(entry.get("type", ""))
                is_allowed = ident in allowed_native or tool_type in allowed_native
            else:
                is_allowed = ident in allowed_mcp or ident in allowed_native
        else:
            # OpenAI Responses:
            # Codex >=0.147 wraps MCP servers and multi_agent_v1 in {"type": "namespace", "name": ns, "tools": [...]}.
            tool_type = entry.get("type")
            if tool_type == "namespace" and isinstance(entry.get("tools"), list):
                if ident in allowed_native:
                    kept.append(deepcopy(dict(entry)))
                    surviving.add(ident)
                    for sub in entry["tools"]:
                        if isinstance(sub, Mapping):
                            sub_id = _tool_identity(sub, protocol_name)
                            if sub_id:
                                surviving.add(f"{ident}__{sub_id}")
                                surviving.add(sub_id)
                else:
                    kept_subtools: list[dict[str, Any]] = []
                    stripped_subtools: list[str] = []
                    for sub in entry["tools"]:
                        if not isinstance(sub, Mapping):
                            stripped_subtools.append(f"{ident}__<invalid>")
                            continue
                        sub_id = _tool_identity(sub, protocol_name)
                        if not sub_id:
                            stripped_subtools.append(f"{ident}__<unnamed>")
                            continue
                        qualified = f"{ident}__{sub_id}"
                        if (
                            (qualified in allowed_mcp and sub.get("type") == "function")
                            or qualified in allowed_native
                            or sub_id in allowed_native
                        ):
                            kept_subtools.append(deepcopy(dict(sub)))
                            surviving.add(qualified)
                            surviving.add(sub_id)
                        else:
                            stripped_subtools.append(qualified)
                    if kept_subtools:
                        ns_copy = deepcopy(dict(entry))
                        ns_copy["tools"] = kept_subtools
                        kept.append(ns_copy)
                        surviving.add(ident)
                        stripped.extend(stripped_subtools)
                    else:
                        stripped.append(ident)
                continue
            # Top-level tools:
            # MCP tools must match exact allowed_mcp identity (and be function tools).
            # Native tools match exact identity in allowed_native regardless of whether
            # they are type="function", type="custom", or non-function built-in types.
            if ident in allowed_mcp and tool_type == "function":
                is_allowed = True
            elif ident in allowed_native or (isinstance(tool_type, str) and tool_type in allowed_native):
                is_allowed = True

        if is_allowed:
            kept.append(deepcopy(dict(entry)))
            surviving.add(ident)
        else:
            stripped.append(ident)

    _validate_tool_choice(request_json, frozenset(surviving), protocol_name)
    result["tools"] = kept
    # Anthropic Messages rejects tool_choice with disable_parallel_tool_use when tools=[].
    if protocol_name == "messages" and not kept and isinstance(result.get("tool_choice"), Mapping):
        if result["tool_choice"].get("type") in _MESSAGES_GENERIC_TOOL_CHOICES:
            result.pop("tool_choice", None)
    return result, stripped
