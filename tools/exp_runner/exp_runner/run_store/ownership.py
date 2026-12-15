"""Single-writer RunOwner locking, host identity validation, and process/container liveness probes."""

from __future__ import annotations

import getpass
import os
import pwd
import shutil
import socket
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..fs_lock import ByteFsAdvisoryLock
from .errors import _SAFE_RUN_ID_RE, RunOwnershipError


def _docker_container_running(container_name: str) -> bool:
    """Return True if the named Docker container is currently running."""
    docker_bin = shutil.which("docker")
    if not docker_bin or not container_name:
        return False
    try:
        res = subprocess.run(
            [docker_bin, "inspect", "-f", "{{.State.Running}}", str(container_name)],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return res.returncode == 0 and res.stdout.strip().lower() == "true"


def _read_first_line(path: Path) -> str | None:
    try:
        text = path.read_text(encoding="utf-8").strip()
        return text.splitlines()[0].strip() if text else None
    except OSError:
        return None


@dataclass(frozen=True)
class HostIdentity:
    """Stable local host + operator identity (§5.1).

    `machine_id` and `uid` govern same-host ownership. `boot_id` changes across reboots
    on the same host and is recorded diagnostically without rejecting same-host recovery.
    """

    machine_id: str
    boot_id: str | None
    uid: int
    user: str
    hostname: str

    @classmethod
    def current(cls) -> HostIdentity:
        machine_id = (
            _read_first_line(Path("/etc/machine-id"))
            or _read_first_line(Path("/var/lib/dbus/machine-id"))
            or f"host-{socket.gethostname()}-{os.uname().machine}"
        )
        boot_id = _read_first_line(Path("/proc/sys/kernel/random/boot_id"))
        uid = os.getuid()
        try:
            user = pwd.getpwuid(uid).pw_name
        except KeyError:
            user = getpass.getuser()
        return cls(
            machine_id=machine_id,
            boot_id=boot_id,
            uid=uid,
            user=user,
            hostname=socket.gethostname(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "machine_id": self.machine_id,
            "boot_id": self.boot_id,
            "uid": self.uid,
            "user": self.user,
            "hostname": self.hostname,
        }

    def check_matches(self, expected: dict[str, Any]) -> tuple[bool, str | None]:
        exp_mid = expected.get("machine_id")
        exp_uid = expected.get("uid")
        if not exp_mid:
            return False, "manifest host_identity is missing machine_id"
        if self.machine_id != exp_mid:
            return (
                False,
                f"Cross-host execution/resume refused: run belongs to machine_id={exp_mid!r} "
                f"(hostname={expected.get('hostname')!r}), current host is machine_id={self.machine_id!r} "
                f"(hostname={self.hostname!r})",
            )
        if exp_uid is None:
            return False, "manifest host_identity is missing uid"
        if int(exp_uid) != self.uid:
            return (
                False,
                f"Cross-user execution/resume refused: run belongs to uid={exp_uid} "
                f"(user={expected.get('user')!r}), current uid={self.uid} (user={self.user!r})",
            )
        return True, None


def resolve_lock_dir(runtime_cfg: dict[str, Any] | None = None, *, lock_dir: Path | str | None = None) -> Path:
    """Resolve controlled local lock directory independent of cleanable scratch_root (§5.1)."""
    if lock_dir is not None:
        resolved = Path(lock_dir).expanduser().resolve()
    elif runtime_cfg and runtime_cfg.get("lock_dir"):
        resolved = Path(str(runtime_cfg["lock_dir"])).expanduser().resolve()
    elif os.environ.get("ROBOT_EXP_LOCK_DIR"):
        resolved = Path(os.environ["ROBOT_EXP_LOCK_DIR"]).expanduser().resolve()
    else:
        xdg_state = os.environ.get("XDG_STATE_HOME")
        base = Path(xdg_state).expanduser() if xdg_state else (Path.home() / ".local" / "state")
        resolved = (base / "robot_gpt" / "run_locks").resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def safe_lock_filename(run_id: str) -> str:
    cleaned = _SAFE_RUN_ID_RE.sub("_", str(run_id)).strip("._")
    if not cleaned:
        raise ValueError(f"Invalid run_id for lock filename: {run_id!r}")
    return f"{cleaned}.lock"


def query_integration_allow_automatic_retry(integration_name: str) -> bool | None:
    """Query Harness IntegrationSpec.allow_automatic_retry without assuming True on missing integrations."""
    try:
        from pi_rua.envs.adapters import load_integration

        mod = load_integration(integration_name)
        spec = mod.get_integration_spec()
        val = getattr(spec, "allow_automatic_retry", None)
        return val if isinstance(val, bool) else None
    except Exception:
        return None


def query_harness_outcome_contract_version() -> int:
    """Query installed Harness outcome contract version (must be >= 2 for dynamic_worklist)."""
    try:
        from pi_rua.runtime.artifacts import run as run_mod

        ver = getattr(run_mod, "OUTCOME_CONTRACT_VERSION", 1)
        return int(ver) if isinstance(ver, int) and not isinstance(ver, bool) else 1
    except Exception:
        return 1


def _pgid_alive(pgid: int | None) -> bool:
    if not pgid or pgid <= 0:
        return False
    try:
        os.killpg(int(pgid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def generate_run_id(exp_name: str) -> str:
    base = _SAFE_RUN_ID_RE.sub("_", exp_name).strip("._")[:48] or "run"
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{base}_{ts}_{uuid4().hex[:8]}"


class RunOwner:
    """Exclusive local OS lock handle representing single-writer ownership of a dynamic run."""

    def __init__(
        self,
        *,
        run_id: str,
        run_dir: Path,
        run_generation: int,
        lock_path: Path,
        lock: ByteFsAdvisoryLock,
        host_identity: HostIdentity,
        pid: int,
        proc_identity: str | None,
        acquired_at: float,
    ) -> None:
        self.run_id = run_id
        self.run_dir = run_dir
        self.run_generation = run_generation
        self.lock_path = lock_path
        self._lock: ByteFsAdvisoryLock | None = lock
        self.host_identity = host_identity
        self.pid = pid
        self.proc_identity = proc_identity
        self.acquired_at = acquired_at
        self._released = False

    @property
    def is_held(self) -> bool:
        return not self._released and self._lock is not None and self._lock.is_acquired

    def assert_held(self) -> None:
        if not self.is_held:
            raise RunOwnershipError(f"RunOwner lock for {self.run_id} is no longer held")

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        lock = self._lock
        self._lock = None
        if lock is not None:
            lock.release()

    def __enter__(self) -> RunOwner:
        self.assert_held()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.release()
