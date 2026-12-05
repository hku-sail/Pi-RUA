"""Bounded port candidate lease pool with normal and tainted cooldowns (Milestone 2a §5.2).

Owned by SlotExecutor; ports are never exposed to WorklistScheduler.
Guarantees:
1. No duplicate active leases within the same PortLeasePool.
2. Candidate ports are probed against local loopback (`127.0.0.1`) to skip external listeners.
3. Released ports enter a cooldown window (`15s` normal, `120s` tainted by default).
4. Ephemeral `bind(0)` candidates are also validated against active leases and cooldowns.
5. Port scanning is strictly bounded to `[base_port, max_port]`; exhaustion raises `PortPoolExhaustedError`
   with `retry_after_s` instead of spinning in an infinite loop.
"""

from __future__ import annotations

import errno
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .fs_lock import AdvisoryLockError, ByteFsAdvisoryLock, LockOptions
from .utils import _resolve_bind_targets

_UNSUPPORTED_ADDR_ERRNOS = frozenset({errno.EAFNOSUPPORT, errno.EPROTONOSUPPORT, errno.EADDRNOTAVAIL})


class PortPoolExhaustedError(RuntimeError):
    """Raised when no candidate port in `[base_port, max_port]` is available."""

    def __init__(self, message: str, *, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


@dataclass(frozen=True)
class PortLease:
    """Active port lease held by a slot or attempt."""

    port: int
    slot_id: str
    attempt_id: str | None
    leased_at_mono: float
    host: str = "127.0.0.1"


def _connect_probe_addr(family: int, sockaddr: tuple[Any, ...]) -> tuple[Any, ...]:
    """Map wildcard bind addresses (`0.0.0.0`, `::`) to loopback for active TCP connect probes."""
    if family == socket.AF_INET and sockaddr[0] == "0.0.0.0":
        return ("127.0.0.1", sockaddr[1])
    if family == socket.AF_INET6 and sockaddr[0] in ("::", "0:0:0:0:0:0:0:0"):
        return ("::1", sockaddr[1], *sockaddr[2:])
    return sockaddr


def probe_port_free(host: str, port: int) -> bool:
    """Probe whether `port` is genuinely bindable on `host` (IPv4/IPv6 dual-stack, NO SO_REUSEADDR)."""
    try:
        targets = _resolve_bind_targets(host, port)
    except OSError:
        return False

    allow_skip = host in ("localhost", "")
    probed_any = False
    for family, socktype, proto, sockaddr in targets:
        connect_addr = _connect_probe_addr(family, sockaddr)
        try:
            with socket.socket(family, socktype, proto) as sock:
                sock.settimeout(0.05)
                if sock.connect_ex(connect_addr) == 0:
                    return False
        except OSError as exc:
            if allow_skip and exc.errno in _UNSUPPORTED_ADDR_ERRNOS:
                continue
            return False
        try:
            with socket.socket(family, socktype, proto) as sock:
                if family == socket.AF_INET6 and hasattr(socket, "IPV6_V6ONLY"):
                    try:
                        sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                    except OSError:
                        pass
                sock.bind(sockaddr)
                probed_any = True
        except OSError as exc:
            if allow_skip and exc.errno in _UNSUPPORTED_ADDR_ERRNOS:
                continue
            return False
    return probed_any


def default_probe_port_free(port: int, host: str = "127.0.0.1") -> bool:
    """Return True if `(host, port)` is not currently accepting TCP connections and can be bound (IPv4/IPv6)."""
    return probe_port_free(host, port)


class PortLeasePool:
    """In-process and optional host-wide file-backed port lease pool for dynamic worklist slot executors (§5.2)."""

    def __init__(
        self,
        base_port: int,
        *,
        max_port: int | None = None,
        scan_span: int = 256,
        host: str = "127.0.0.1",
        normal_cooldown_s: float = 15.0,
        tainted_cooldown_s: float = 120.0,
        clock: Callable[[], float] = time.monotonic,
        probe_fn: Callable[[int, str], bool] | None = None,
        lease_dir: Path | str | None = None,
    ) -> None:
        if isinstance(base_port, bool) or not isinstance(base_port, int) or not (1024 <= base_port <= 65535):
            raise ValueError(f"base_port must be an int in [1024, 65535], got {base_port!r}")
        if max_port is None:
            if scan_span < 1:
                raise ValueError(f"scan_span must be >= 1, got {scan_span!r}")
            resolved_max = min(65535, base_port + int(scan_span) - 1)
        else:
            if isinstance(max_port, bool) or not isinstance(max_port, int) or max_port < base_port or max_port > 65535:
                raise ValueError(f"max_port must be an int in [{base_port}, 65535], got {max_port!r}")
            resolved_max = max_port

        if normal_cooldown_s < 0 or tainted_cooldown_s < 0:
            raise ValueError("cooldown durations must be >= 0")

        self.base_port = base_port
        self.max_port = resolved_max
        self.host = host
        self.normal_cooldown_s = float(normal_cooldown_s)
        self.tainted_cooldown_s = float(tainted_cooldown_s)
        self._clock = clock
        self._probe_fn = probe_fn or default_probe_port_free
        self._lease_dir: Path | None = Path(lease_dir).expanduser().resolve() if lease_dir is not None else None

        self._active_leases: dict[int, PortLease] = {}
        self._file_locks: dict[int, ByteFsAdvisoryLock] = {}
        self._cooldown_until: dict[int, float] = {}
        self._tainted_ports: set[int] = set()
        self._next_cursor: int = base_port

    @property
    def lease_dir(self) -> Path | None:
        return self._lease_dir

    def _try_acquire_file_lease(self, port: int) -> ByteFsAdvisoryLock | None:
        if self._lease_dir is None:
            return None
        lock = ByteFsAdvisoryLock(
            self._lease_dir / f"port_{port}.lock",
            options=LockOptions(mode="exclusive", timeout_s=0.0),
        )
        try:
            if not lock.try_acquire():
                return None
            return lock
        except AdvisoryLockError:
            return None

    def _release_file_lease(self, port: int) -> None:
        lock = self._file_locks.pop(port, None)
        if lock is not None:
            lock.release()

    def close(self) -> None:
        """Release all cross-process file leases held by this pool."""
        for port in list(self._file_locks):
            self._release_file_lease(port)
        self._active_leases.clear()

    def __enter__(self) -> PortLeasePool:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    @property
    def total_capacity(self) -> int:
        return self.max_port - self.base_port + 1

    @property
    def active_leases(self) -> dict[int, PortLease]:
        return dict(self._active_leases)

    def _prune_expired_cooldowns(self, now_mono: float) -> None:
        expired = [p for p, deadline in self._cooldown_until.items() if deadline <= now_mono]
        for p in expired:
            self._cooldown_until.pop(p, None)
            self._tainted_ports.discard(p)

    def is_port_in_cooldown(self, port: int, *, now_mono: float | None = None) -> bool:
        now = float(self._clock()) if now_mono is None else now_mono
        self._prune_expired_cooldowns(now)
        deadline = self._cooldown_until.get(port)
        return deadline is not None and deadline > now

    def next_available_delay_s(self) -> float | None:
        """Return seconds until the earliest cooling-down port becomes eligible, or None."""
        now = float(self._clock())
        self._prune_expired_cooldowns(now)
        for p in range(self.base_port, self.max_port + 1):
            if p in self._active_leases or p in self._cooldown_until:
                continue
            if self._probe_fn(p, self.host):
                return 0.0
        pool_cooldowns = [
            deadline
            for p, deadline in self._cooldown_until.items()
            if self.base_port <= p <= self.max_port
        ]
        if not pool_cooldowns:
            return None
        earliest = min(pool_cooldowns)
        return max(0.0, earliest - now)

    def acquire(
        self,
        *,
        slot_id: str,
        attempt_id: str | None = None,
        preferred_port: int | None = None,
    ) -> PortLease:
        """Acquire a free, non-cooling-down port in `[base_port, max_port]`."""
        now = float(self._clock())
        self._prune_expired_cooldowns(now)

        total = self.total_capacity
        candidates: list[int] = []
        if preferred_port is not None and self.base_port <= preferred_port <= self.max_port:
            candidates.append(preferred_port)

        start_offset = (self._next_cursor - self.base_port) % total
        for i in range(total):
            p = self.base_port + ((start_offset + i) % total)
            if p not in candidates:
                candidates.append(p)

        external_busy = 0
        cooling_down = 0
        for port in candidates:
            if port in self._active_leases:
                continue
            if port in self._cooldown_until:
                cooling_down += 1
                continue
            file_lock: ByteFsAdvisoryLock | None = None
            if self._lease_dir is not None:
                file_lock = self._try_acquire_file_lease(port)
                if file_lock is None:
                    external_busy += 1
                    continue
            if not self._probe_fn(port, self.host):
                # External process is occupying this port; release file lock and skip without killing it
                if file_lock is not None:
                    file_lock.release()
                external_busy += 1
                continue

            lease = PortLease(
                port=port,
                slot_id=slot_id,
                attempt_id=attempt_id,
                leased_at_mono=now,
                host=self.host,
            )
            self._active_leases[port] = lease
            if file_lock is not None:
                self._file_locks[port] = file_lock
            self._next_cursor = self.base_port + ((port - self.base_port + 1) % total)
            return lease

        retry_after: float | None = None
        pool_cooldowns = [
            deadline
            for p, deadline in self._cooldown_until.items()
            if self.base_port <= p <= self.max_port
        ]
        if pool_cooldowns:
            retry_after = max(0.0, min(pool_cooldowns) - now)
        raise PortPoolExhaustedError(
            f"PortLeasePool exhausted in [{self.base_port}, {self.max_port}]: "
            f"active={len(self._active_leases)}, cooling_down={cooling_down}, external_busy={external_busy}",
            retry_after_s=retry_after,
        )

    def acquire_ephemeral(
        self,
        *,
        slot_id: str,
        attempt_id: str | None = None,
        max_attempts: int = 32,
    ) -> PortLease:
        """Obtain an ephemeral OS port via `bind(0)` and verify it against pool leases & cooldowns (§5.2)."""
        try:
            targets = _resolve_bind_targets(self.host, 0)
        except OSError as exc:
            raise PortPoolExhaustedError(
                f"Unable to resolve host {self.host!r} for ephemeral port allocation: {exc}"
            ) from exc

        attempts = max(1, int(max_attempts))
        last_err: Exception | None = None
        for _ in range(attempts):
            candidate: int | None = None
            for family, socktype, proto, sockaddr in targets:
                try:
                    with socket.socket(family, socktype, proto) as sock:
                        if family == socket.AF_INET6 and hasattr(socket, "IPV6_V6ONLY"):
                            try:
                                sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                            except OSError:
                                pass
                        sock.bind(sockaddr)
                        candidate = int(sock.getsockname()[1])
                        break
                except OSError as exc:
                    last_err = exc
                    continue
            if candidate is None:
                continue
            try:
                return self.register_ephemeral_candidate(
                    candidate,
                    slot_id=slot_id,
                    attempt_id=attempt_id,
                )
            except PortPoolExhaustedError as exc:
                last_err = exc
        raise PortPoolExhaustedError(
            f"Unable to allocate clean ephemeral port on {self.host!r} after {attempts} attempts: {last_err}"
        )

    def register_ephemeral_candidate(
        self,
        port: int,
        *,
        slot_id: str,
        attempt_id: str | None = None,
    ) -> PortLease:
        """Validate and register a candidate port obtained via `bind(0)` against pool leases & cooldowns (§5.2)."""
        if isinstance(port, bool) or not isinstance(port, int) or not (1024 <= port <= 65535):
            raise ValueError(f"Invalid ephemeral candidate port: {port!r}")
        now = float(self._clock())
        self._prune_expired_cooldowns(now)
        if port in self._active_leases:
            raise PortPoolExhaustedError(f"Ephemeral port {port} is already leased in pool")
        if port in self._cooldown_until:
            rem = max(0.0, self._cooldown_until[port] - now)
            raise PortPoolExhaustedError(f"Ephemeral port {port} is in cooldown for {rem:.1f}s", retry_after_s=rem)
        file_lock: ByteFsAdvisoryLock | None = None
        if self._lease_dir is not None:
            file_lock = self._try_acquire_file_lease(port)
            if file_lock is None:
                raise PortPoolExhaustedError(f"Ephemeral port {port} is leased by another process")
        if not self._probe_fn(port, self.host):
            if file_lock is not None:
                file_lock.release()
            raise PortPoolExhaustedError(f"Ephemeral port {port} is occupied on {self.host}")
        lease = PortLease(
            port=port,
            slot_id=slot_id,
            attempt_id=attempt_id,
            leased_at_mono=now,
            host=self.host,
        )
        self._active_leases[port] = lease
        if file_lock is not None:
            self._file_locks[port] = file_lock
        return lease

    def release(self, port: int, *, tainted: bool = False) -> None:
        """Release a leased port and start normal (`15s`) or tainted (`120s`) cooldown."""
        now = float(self._clock())
        self._active_leases.pop(port, None)
        self._release_file_lease(port)
        cooldown = self.tainted_cooldown_s if tainted else self.normal_cooldown_s
        if cooldown > 0:
            prev_deadline = self._cooldown_until.get(port, 0.0)
            self._cooldown_until[port] = max(prev_deadline, now + cooldown)
            if tainted:
                self._tainted_ports.add(port)
        self._prune_expired_cooldowns(now)


FileBackedPortLeasePool = PortLeasePool
