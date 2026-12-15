"""Content-addressed, atomic episode-local artifacts. Images stay in the exchange trace."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pi_rua.runtime.artifacts.atomic import write_json_atomic
from pi_rua.runtime.context.history import MemoryInputValidationError


class Checkpoints:
    """Atomic JSON checkpoint store scoped to one episode/thread directory."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def read(self, key: str) -> Any:
        path = self.directory / f"{key}.json"
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise MemoryInputValidationError(f"Corrupted memory checkpoint {key!r}: {exc}") from exc
        return None

    def save(self, key: str, value: Any) -> None:
        path = self.directory / f"{key}.json"
        write_json_atomic(path, value, indent=None, ensure_ascii=False)
