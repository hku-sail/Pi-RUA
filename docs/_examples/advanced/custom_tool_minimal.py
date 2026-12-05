"""Minimal example of a self-describing embodied tool using @tool and Pydantic."""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from pi_rua.core.tool_contracts import (
    ToolExecutionPolicy,
    ToolOutput,
    ToolProvider,
    tool,
)


class InspectSurfaceArgs(BaseModel):
    """Strict argument schema; unknown fields are rejected before execution."""

    model_config = ConfigDict(extra="forbid")

    camera: Literal["agentview", "robot0_eye_in_hand"] = Field(
        default="agentview",
        description="Camera viewpoint to inspect.",
    )
    region: tuple[float, float, float, float] = Field(
        description="Normalized crop box [x_min, y_min, x_max, y_max] in [0, 1].",
    )
    zoom_factor: float = Field(
        default=2.0,
        ge=1.0,
        le=4.0,
        description="Requested magnification factor within [1.0, 4.0].",
    )


class SurfaceInspectionTools(ToolProvider):
    """Example ToolProvider exposing one read-only embodied inspection tool."""

    provider_id = "surface_inspection"
    group = "perception"

    @tool(
        name="inspect_surface",
        description="Inspect a normalized RGB region on the workspace surface.",
        args_model=InspectSurfaceArgs,
        policy=ToolExecutionPolicy(
            resource_key="episode",
            return_mode="immediate",
            concurrency="parallel",
            mutates_world=False,
        ),
        tags=("perception", "readonly"),
        readonly=True,
    )
    def inspect_surface(self, args: InspectSurfaceArgs) -> ToolOutput:
        return ToolOutput(
            success=True,
            extra={
                "camera": args.camera,
                "region": list(args.region),
                "zoom_factor": args.zoom_factor,
            },
        )


if __name__ == "__main__":
    specs = SurfaceInspectionTools.declared_tool_specs_static()
    print(json.dumps(specs[0].input_schema, indent=2))
