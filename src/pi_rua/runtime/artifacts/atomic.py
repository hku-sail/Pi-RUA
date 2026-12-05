"""Canonical atomic file-writing primitives for pi-rua runtime and workspace tools."""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
from typing import Any
from uuid import uuid4


def fsync_directory(directory: str | Path) -> None:
    """Best-effort fsync of a parent directory after an atomic rename."""
    dir_path = Path(directory)
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    try:
        fd = os.open(str(dir_path), flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        return
    finally:
        os.close(fd)


def write_bytes_atomic(
    path: str | Path,
    data: bytes,
    *,
    fsync: bool = False,
    mode: int | None = None,
) -> Path:
    """Atomically publish bytes via a unique sibling temp file + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{uuid4().hex}.tmp")
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            if fsync:
                fh.flush()
                os.fsync(fh.fileno())
        if mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, target)
        if fsync:
            fsync_directory(target.parent)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def write_text_atomic(
    path: str | Path,
    text: str,
    *,
    encoding: str = "utf-8",
    fsync: bool = False,
    mode: int | None = None,
) -> Path:
    """Atomically publish UTF-8 (or specified encoding) text."""
    return write_bytes_atomic(path, text.encode(encoding), fsync=fsync, mode=mode)


def write_json_atomic(
    path: str | Path,
    value: Any,
    *,
    indent: int | None = 2,
    ensure_ascii: bool = False,
    allow_nan: bool = True,
    sort_keys: bool = False,
    trailing_newline: bool = False,
    fsync: bool = False,
    mode: int | None = None,
) -> Path:
    """Atomically serialize and publish a JSON document."""
    text = json.dumps(
        value,
        indent=indent,
        ensure_ascii=ensure_ascii,
        allow_nan=allow_nan,
        sort_keys=sort_keys,
    )
    if trailing_newline:
        text += "\n"
    return write_text_atomic(path, text, fsync=fsync, mode=mode)


def write_gzip_bytes_atomic(
    path: str | Path,
    data: bytes,
    *,
    compresslevel: int = 6,
    fsync: bool = False,
    mode: int | None = None,
) -> Path:
    """Atomically publish gzip-compressed bytes."""
    return write_bytes_atomic(
        path,
        gzip.compress(data, compresslevel=compresslevel),
        fsync=fsync,
        mode=mode,
    )


__all__ = [
    "fsync_directory",
    "write_bytes_atomic",
    "write_gzip_bytes_atomic",
    "write_json_atomic",
    "write_text_atomic",
]
