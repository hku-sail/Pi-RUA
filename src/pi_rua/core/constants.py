"""Single-source wire protocol, MCP namespace, and artifact schema constants."""

from __future__ import annotations

MCP_SERVER_NAME = "pi_rua"
MCP_TOOL_PREFIX = f"mcp__{MCP_SERVER_NAME}__"
MCP_CALL_ID_META_KEY = f"{MCP_SERVER_NAME}/call_id"
CLAUDE_CALL_ID_FIELD = f"_{MCP_SERVER_NAME}_tool_use_id"

IMAGE_REF_KEY = "$pi_rua_image"
LEGACY_IMAGE_REF_KEY = "$uni_robot_agent_image"
IMAGE_REF_KEYS = (IMAGE_REF_KEY, LEGACY_IMAGE_REF_KEY)

CONTINUATION_NUDGE_PREFIX = (
    "Your previous response ended without a tool call while the episode is still active."
)

__all__ = [
    "CLAUDE_CALL_ID_FIELD",
    "CONTINUATION_NUDGE_PREFIX",
    "IMAGE_REF_KEY",
    "IMAGE_REF_KEYS",
    "LEGACY_IMAGE_REF_KEY",
    "MCP_CALL_ID_META_KEY",
    "MCP_SERVER_NAME",
    "MCP_TOOL_PREFIX",
]
