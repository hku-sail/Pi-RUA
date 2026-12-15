"""Encode execution outcomes independently of MCP transport and event ownership."""

from __future__ import annotations

import base64
import json
from typing import Any

from pi_rua.core.tool_contracts import ToolMetadata
from pi_rua.runtime.context.projection import (
    _default_control_tool_metadata,
    inject_image_sizes_wh,
)
from pi_rua.runtime.execution import ExecutionResult


def encode_call_result(
    result: ExecutionResult,
    *,
    tool_name: str = "",
    result_id: str = "",
    projector=None,
    delivery_context: str = "direct",
) -> dict[str, Any]:
    """Preserve tool payloads or accepted job handles in a complete MCP result."""
    output = result.output
    content: list[dict[str, Any]] = []
    if output is not None:
        content.extend(
            {
                "type": "image",
                "data": base64.b64encode(image.data).decode("ascii"),
                "mimeType": image.mime_type,
            }
            for image in output.images
        )
    if output is not None:
        effective_tool = result.source_tool_name or tool_name
        effective_result_id = result.result_id or result_id
        effective_ctx = "job_result" if result.result_id else delivery_context
        if projector is not None:
            payload = projector.project(
                effective_result_id,
                effective_tool,
                output,
                delivery_context=effective_ctx,
            ).payload
        else:
            payload = output.to_dict(for_model=True)
            control_meta = _default_control_tool_metadata().get(effective_tool, ToolMetadata())
            if output.images and "aggregates_projected_outputs" not in control_meta.tags:
                inject_image_sizes_wh(payload, output.images)
        # Attach job_id metadata AFTER projection so wait_for_tools and get_tool_result
        # share the exact same raw output projection cache without metadata collision.
        if result.job_id is not None and "job_id" not in payload:
            payload["job_id"] = result.job_id
    else:
        payload = result.to_dict()
    content.append({
        "type": "text",
        "text": json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str),
    })
    # Domain outcomes live in extra; only call validity controls MCP failure.
    is_error = output is not None and (not output.success or bool(output.error))
    return {"content": content, "isError": is_error}


def encode_call_error(error: Exception) -> dict[str, Any]:
    """Report ordinary tool execution errors without changing transport control flow."""
    return {
        "content": [{"type": "text", "text": f"Error: {error}"}],
        "isError": True,
    }
