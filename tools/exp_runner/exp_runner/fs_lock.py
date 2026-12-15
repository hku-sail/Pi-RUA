"""ByteFS-safe cross-process and cross-host advisory file locks (stdlib-only).

ByteFS FUSE returns ENOSYS (errno 38) on blocking ``fcntl.flock(fd, LOCK_EX)`` /
``LOCK_SH`` while enforcing real cross-host mutual exclusion on non-blocking
``LOCK_EX | LOCK_NB`` and ``LOCK_SH | LOCK_NB``. This module exclusively uses
non-blocking flock polling with jittered exponential backoff and NEVER silently
degrades shared-filesystem locks to host-local ``/tmp``.
"""

from __future__ import annotations

import errno
import fcntl
import logging
import math
import os
import random
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

logger = logging.getLogger(__name__)

LockMode = Literal["exclusive", "shared"]

_CONTENTION_ERRNOS = frozenset({errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES})
_UNSUPPORTED_ERRNOS = frozenset({errno.ENOSYS, errno.EOPNOTSUPP})


class _UnsetType:
    pass


_UNSET = _UnsetType()


class AdvisoryLockError(OSError):
    """Base error for ByteFS-safe advisory file locks."""


class AdvisoryLockContentionError(AdvisoryLockError, BlockingIOError):
    """Raised when non-blocking acquire fails immediately (``timeout_s == 0``)."""


class AdvisoryLockTimeoutError(AdvisoryLockError, TimeoutError):
    """Raised when lock acquisition exceeds ``timeout_s``."""


class UnsupportedFilesystemLockError(AdvisoryLockError):
    """Raised when the filesystem returns ENOSYS/EOPNOTSUPP even for ``LOCK_NB``.

    Callers MUST NOT silently fall back to host-local ``/tmp`` for shared paths.
    """


@dataclass(frozen=True)
class LockOptions:
    """Polling and timeout configuration for :class:`ByteFsAdvisoryLock`."""

    mode: LockMode = "exclusive"
    timeout_s: float | None = 60.0  # None = wait indefinitely; 0.0 = fail immediately
    poll_initial_s: float = 0.002  # 2 ms initial backoff
    poll_max_s: float = 0.05  # 50 ms ceiling
    backoff_factor: float = 1.5
    jitter_ratio: float = 0.25  # +/-25% jitter to avoid lock-step retries across hosts
    create_parents: bool = True
    file_mode: int = 0o644


def _validate_timeout(timeout_s: float | None) -> float | None:
    if timeout_s is None:
        return None
    val = float(timeout_s)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"timeout_s must be None or a finite number >= 0, got {timeout_s!r}")
    return val


def _flock_flag(mode: LockMode) -> int:
    if mode == "exclusive":
        return fcntl.LOCK_EX | fcntl.LOCK_NB
    if mode == "shared":
        return fcntl.LOCK_SH | fcntl.LOCK_NB
    raise ValueError(f"Unsupported lock mode: {mode!r}")


class ByteFsAdvisoryLock:
    """ByteFS-safe advisory file lock using non-blocking ``LOCK_* | LOCK_NB`` polling.

    Invariants:
    1. Always invokes ``fcntl.flock(fd, flag | LOCK_NB)``; NEVER calls blocking ``flock()``.
    2. NEVER silently falls back to host-local ``/tmp`` on ``ENOSYS``/``EOPNOTSUPP``.
    3. ``is_held()`` is fail-closed: any unexpected I/O or filesystem error returns ``True``
       so garbage collection never deletes potentially active artifacts.
    """

    def __init__(
        self,
        lock_path: Path | str,
        *,
        mode: LockMode = "exclusive",
        timeout_s: float | None = 60.0,
        options: LockOptions | None = None,
    ) -> None:
        self._path = Path(lock_path)
        self._options = options if options is not None else LockOptions(mode=mode, timeout_s=timeout_s)
        self._fd: int | None = None

    @property
    def path(self) -> Path:
        return self._path

    @property
    def fd(self) -> int | None:
        return self._fd

    @property
    def is_acquired(self) -> bool:
        return self._fd is not None

    def acquire(
        self,
        *,
        mode: LockMode | None = None,
        timeout_s: float | None | _UnsetType = _UNSET,
    ) -> int:
        """Acquire the advisory lock and return the open file descriptor."""
        if self._fd is not None:
            raise AdvisoryLockError(errno.EBUSY, f"Lock is already held by this instance: {self._path}")

        eff_mode: LockMode = self._options.mode if mode is None else mode
        eff_timeout = self._options.timeout_s if isinstance(timeout_s, _UnsetType) else timeout_s
        eff_timeout = _validate_timeout(eff_timeout)
        flag = _flock_flag(eff_mode)

        if self._options.create_parents:
            self._path.parent.mkdir(parents=True, exist_ok=True)

        fd = os.open(str(self._path), os.O_CREAT | os.O_RDWR, self._options.file_mode)
        poll_initial = max(0.0005, float(self._options.poll_initial_s))
        poll_max = max(poll_initial, float(self._options.poll_max_s))
        backoff = max(1.0, float(self._options.backoff_factor))
        jitter = max(0.0, min(0.9, float(self._options.jitter_ratio)))
        sleep_s = poll_initial
        deadline = None if eff_timeout is None else (time.monotonic() + eff_timeout)

        try:
            while True:
                try:
                    fcntl.flock(fd, flag)
                    self._fd = fd
                    return fd
                except OSError as exc:
                    if exc.errno in _CONTENTION_ERRNOS or isinstance(exc, BlockingIOError):
                        if eff_timeout == 0.0:
                            raise AdvisoryLockContentionError(
                                exc.errno or errno.EAGAIN,
                                f"{eff_mode.capitalize()} lock already held on {self._path}",
                            ) from exc
                        if deadline is not None:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0.0:
                                raise AdvisoryLockTimeoutError(
                                    errno.ETIMEDOUT,
                                    f"Timed out after {eff_timeout:.3f}s waiting for {eff_mode} lock on {self._path}",
                                ) from exc
                            wait_s = sleep_s * (1.0 + random.uniform(-jitter, jitter)) if jitter > 0.0 else sleep_s
                            time.sleep(max(0.0005, min(wait_s, remaining)))
                        else:
                            wait_s = sleep_s * (1.0 + random.uniform(-jitter, jitter)) if jitter > 0.0 else sleep_s
                            time.sleep(max(0.0005, wait_s))
                        sleep_s = min(sleep_s * backoff, poll_max)
                        continue
                    if exc.errno in _UNSUPPORTED_ERRNOS:
                        raise UnsupportedFilesystemLockError(
                            exc.errno,
                            f"Filesystem does not support non-blocking flock (LOCK_NB) on {self._path}; "
                            f"refusing to silently fall back to host-local /tmp",
                        ) from exc
                    raise AdvisoryLockError(
                        exc.errno or errno.EIO,
                        f"Failed to acquire {eff_mode} lock on {self._path}: {exc}",
                    ) from exc
        except BaseException:
            if self._fd is None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise

    def try_acquire(self, *, mode: LockMode | None = None) -> bool:
        """Attempt immediate non-blocking acquisition; return False on contention."""
        try:
            self.acquire(mode=mode, timeout_s=0.0)
            return True
        except AdvisoryLockContentionError:
            return False

    def release(self) -> None:
        """Idempotently unlock and close the lock file descriptor."""
        fd = self._fd
        if fd is None:
            return
        self._fd = None
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass

    @classmethod
    def is_held(
        cls,
        lock_path: Path | str,
        *,
        probe_mode: LockMode = "shared",
        raise_on_unsupported: bool = False,
    ) -> bool:
        """Fail-closed probe checking whether another process holds a conflicting lock.

        Semantics:
        - Returns ``False`` if ``lock_path`` does not exist (``FileNotFoundError``).
        - Opens ``lock_path`` read-only and attempts non-blocking ``probe_mode | LOCK_NB``:
          * Success -> unlocks immediately and returns ``False``.
          * ``BlockingIOError`` / ``EAGAIN`` / ``EWOULDBLOCK`` / ``EACCES`` -> returns ``True``.
          * ``ENOSYS`` / ``EOPNOTSUPP`` -> raises :class:`UnsupportedFilesystemLockError` when
            ``raise_on_unsupported=True``, otherwise logs a warning and returns ``True`` (fail-closed).
          * Any other ``OSError`` (including on ``os.open``) -> logs a warning and returns ``True``
            so callers such as GC never treat an indeterminate state as unlocked.
        """
        path = Path(lock_path)
        flag = _flock_flag(probe_mode)
        fd = -1
        try:
            if probe_mode == "exclusive":
                try:
                    fd = os.open(str(path), os.O_RDWR)
                except OSError as exc:
                    if exc.errno in (errno.EACCES, errno.EROFS):
                        fd = os.open(str(path), os.O_RDONLY)
                    else:
                        raise
            else:
                fd = os.open(str(path), os.O_RDONLY)
        except FileNotFoundError:
            return False
        except OSError as exc:
            logger.warning("Fail-closed lock probe treating unreadable lock %s as held: %s", path, exc)
            return True

        try:
            try:
                fcntl.flock(fd, flag)
            except OSError as exc:
                if exc.errno in _CONTENTION_ERRNOS or isinstance(exc, BlockingIOError):
                    return True
                if exc.errno in _UNSUPPORTED_ERRNOS:
                    if raise_on_unsupported:
                        raise UnsupportedFilesystemLockError(
                            exc.errno,
                            f"Filesystem does not support non-blocking flock probe on {path}",
                        ) from exc
                    logger.warning(
                        "Fail-closed lock probe treating lock %s as held after ENOSYS/EOPNOTSUPP: %s",
                        path,
                        exc,
                    )
                    return True
                logger.warning("Fail-closed lock probe treating lock %s as held after error: %s", path, exc)
                return True
            else:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
                return False
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass

    @classmethod
    def probe_held(
        cls,
        lock_path: Path | str,
        *,
        probe_mode: LockMode = "shared",
        raise_on_unsupported: bool = False,
    ) -> bool:
        """Alias for :meth:`is_held`."""
        return cls.is_held(lock_path, probe_mode=probe_mode, raise_on_unsupported=raise_on_unsupported)

    def __enter__(self) -> ByteFsAdvisoryLock:
        self.acquire()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.release()


@contextmanager
def bytefs_lock(
    lock_path: Path | str,
    *,
    mode: LockMode = "exclusive",
    timeout_s: float | None = 60.0,
) -> Iterator[ByteFsAdvisoryLock]:
    """Context manager acquiring a :class:`ByteFsAdvisoryLock` and releasing on exit."""
    lock = ByteFsAdvisoryLock(lock_path, options=LockOptions(mode=mode, timeout_s=timeout_s))
    with lock:
        yield lock


__all__ = [
    "AdvisoryLockContentionError",
    "AdvisoryLockError",
    "AdvisoryLockTimeoutError",
    "ByteFsAdvisoryLock",
    "LockMode",
    "LockOptions",
    "UnsupportedFilesystemLockError",
    "bytefs_lock",
]
