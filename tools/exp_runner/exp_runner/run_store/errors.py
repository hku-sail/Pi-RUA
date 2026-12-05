"""Schema constants, exception hierarchy, and durable JSON write helpers for AttemptStore."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pi_rua.runtime.artifacts.atomic import write_json_atomic as _write_json_atomic

DYNAMIC_LAYOUT_VERSION = 2
MANIFEST_SCHEMA_VERSION = 2
RUN_CONTROL_SCHEMA_VERSION = 2
EXIT_CODES_SCHEMA_VERSION = 2

_SAFE_RUN_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_ATTEMPT_DIR_RE = re.compile(r"^attempt_\d+$")


class RunStoreError(RuntimeError):
    """Base error for durable run store operations."""


class RunOwnershipError(RunStoreError):
    """Raised when another coordinator holds the exclusive run lock or ownership was lost."""


class HostMismatchError(RunStoreError):
    """Raised when attempting to run/resume a dynamic run from a different host or OS user (§5.1)."""


class ManifestIntegrityError(RunStoreError):
    """Raised when manifest fingerprint, policy version, or frozen assets fail verification."""


class PersistenceFailureError(RunStoreError):
    """Raised when writing authoritative ledger files fails; caller must halt dispatch immediately."""


class ActiveOrphanProcessError(RunStoreError):
    """Raised during recovery when prior episode/service processes or Docker containers are still alive (§5.3 step 2)."""

    def __init__(self, orphans: list[dict[str, Any]]) -> None:
        self.orphans = list(orphans)
        details = "; ".join(
            (
                f"{o['job_id']}/{o['attempt_id']} (container={o['container_name']}, role={o.get('role', 'docker_service')})"
                if o.get("container_name")
                else f"{o['job_id']}/{o['attempt_id']} (pid={o.get('pid')}, pgid={o.get('pgid')}, role={o.get('role', 'episode')})"
            )
            for o in self.orphans
        )
        super().__init__(
            f"Cannot dispatch while {len(self.orphans)} prior execution process(es) are still active: {details}. "
            "Stop/clean those process groups before resuming."
        )


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def write_json_durable(path: Path, value: Any) -> None:
    """Atomically write JSON with flush + fsync + os.replace + parent dir fsync via canonical atomic helper."""
    try:
        _write_json_atomic(path, value, allow_nan=False, trailing_newline=True, fsync=True)
    except (OSError, TypeError, ValueError) as exc:
        raise PersistenceFailureError(f"Failed durable write to {path}: {type(exc).__name__}: {exc}") from exc
