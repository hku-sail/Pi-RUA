"""Pinned SDK boundary for an MCP server with hook-only call identities.

The public SDK helper validates arguments before invoking the tool callback.
Hook metadata must be removed first, which requires the pinned low-level builder.
"""
from importlib.metadata import version


def context_env(*, context_window: int | None = None, auto_compact_token_limit: int | None = None):
    """Translate unified ModelContextSpec into Claude Code native environment variables."""
    from pi_rua.runtime.agents.runtime import ModelContextSpec

    spec = ModelContextSpec(
        context_window=context_window,
        auto_compact_token_limit=auto_compact_token_limit,
    )
    env = {"CLAUDE_CODE_TOTAL_TOKENS_REMINDER": "off"}
    if spec.context_window is not None:
        env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = str(spec.context_window)
    auto_compact = spec.resolved_auto_compact_limit()
    if auto_compact is not None:
        env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = str(auto_compact)
    return env


def mcp_description_env(specs):
    """Keep complete MCP descriptions in the pinned CLI's model requests."""
    # The CLI defaults to 2048 JavaScript UTF-16 code units, not Python characters.
    length = max((len(spec.get("description", "").encode("utf-16-le")) // 2
                  for spec in specs), default=0)
    return {"CLAUDE_CODE_MAX_MCP_DESCRIPTION_LENGTH": str(max(2048, length))}


def build_tool_server(tools, callback):
    from pi_rua.core.constants import MCP_SERVER_NAME
    installed = version("claude-agent-sdk")
    if installed != "0.2.165":
        raise RuntimeError(f"Claude MCP identity bridge requires claude-agent-sdk==0.2.165, got {installed}")
    from claude_agent_sdk._internal._mcp_compat import build_tool_server as build
    return build(MCP_SERVER_NAME, "1.0.0", tools, callback)
