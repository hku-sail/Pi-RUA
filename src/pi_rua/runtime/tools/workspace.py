"""Environment-independent workspace file tools."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from pi_rua.runtime.artifacts.atomic import write_text_atomic
from pi_rua.runtime.tools.toolkit import ToolOutput, ToolProvider, ToolSpec, tool


def _no_bool(value):
    if isinstance(value, bool):
        raise ValueError("boolean values are not valid integers")
    return value


class _ReadTextFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(description="Absolute or repo-relative path")
    max_chars: Annotated[int, BeforeValidator(_no_bool)] = Field(
        default=40_000,
        ge=1,
        description="Max chars (default 40000, must be >= 1)",
    )


class _WriteTextFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(description="File path")
    content: str = Field(description="Content to write")


class _ListDirArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(default=".", description="Directory path")


def tool_specs() -> list[ToolSpec]:
    return WorkspaceProvider.declared_tool_specs_static()


class WorkspaceProvider(ToolProvider):
    provider_id = "workspace"
    group = "@workspace"

    def __init__(self, *, root_dir: Path | str | None = None) -> None:
        self._root_dir = Path(root_dir).expanduser().resolve() if root_dir is not None else None

    def _resolve_path(self, raw_path: str) -> Path:
        candidate = Path(raw_path)
        if self._root_dir is None:
            return candidate
        if not candidate.is_absolute():
            candidate = self._root_dir / candidate
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self._root_dir):
            raise PermissionError(
                f"Path escapes workspace root {self._root_dir}: {raw_path!r}"
            )
        return resolved

    @tool(
        description="Read a UTF-8 text file. Large files are truncated.",
        args_model=_ReadTextFileArgs,
        readonly=True,
    )
    def read_text_file(self, path: str, max_chars: int = 40_000) -> ToolOutput:
        try:
            if isinstance(max_chars, bool) or max_chars < 1:
                raise ValueError("max_chars must be a positive integer (>= 1)")
            target = self._resolve_path(path)
            with open(target, encoding="utf-8") as file:
                content = file.read(max_chars + 1)
            return ToolOutput(
                extra={
                    "content": content[:max_chars],
                    "truncated": len(content) > max_chars,
                }
            )
        except Exception as exc:
            return ToolOutput(success=False, error=str(exc))

    @tool(
        description="Write a UTF-8 text file and create missing parent directories.",
        args_model=_WriteTextFileArgs,
    )
    def write_text_file(self, path: str, content: str) -> ToolOutput:
        try:
            target = self._resolve_path(path)
            write_text_atomic(target, content)
            return ToolOutput(extra={"bytes_written": len(content.encode("utf-8"))})
        except Exception as exc:
            return ToolOutput(success=False, error=str(exc))

    @tool(
        description="List files in a directory (non-recursive).",
        args_model=_ListDirArgs,
        readonly=True,
    )
    def list_dir(self, path: str = ".") -> ToolOutput:
        try:
            target = self._resolve_path(path)
            return ToolOutput(extra={"entries": sorted(os.listdir(target))})
        except Exception as exc:
            return ToolOutput(success=False, error=str(exc))
