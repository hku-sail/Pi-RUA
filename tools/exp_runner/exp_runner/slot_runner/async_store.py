"""Dedicated serial I/O thread facade for non-blocking AttemptStore persistence and coalesced views."""

from __future__ import annotations

import asyncio
import functools
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, ParamSpec, TypeVar

from ..run_store import AttemptStore, PersistenceFailureError, RunOwner, RunOwnershipError

logger = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")


class _SnapshotViewAdapter:
    """Immutable snapshot adapter satisfying `AttemptStore.publish_views(owner, scheduler)` without touching scheduler off-loop."""

    def __init__(self, snap: dict[str, Any]) -> None:
        self._snap = snap
        self.run_id = str(snap.get("run_id") or "")

    def snapshot(self) -> dict[str, Any]:
        return dict(self._snap)


class AsyncAttemptStoreFacade:
    """Serializes all blocking AttemptStore fsync I/O onto a dedicated single-thread executor.

    Guarantees:
    - Strict FIFO ordering of all authoritative ledger writes (`max_workers=1`).
    - Coalesced derived-view publishing (`worklist_state.json`, `live_index.json`, `orchestrator.json`):
      rapid state transitions within `view_flush_interval_s` (default 0.15s) collapse into one snapshot write,
      while terminal/draining/blocked/shutdown transitions flush immediately via `flush_views_now()`.
    - Event-loop thread safety: `snapshot_factory()` is ALWAYS invoked on the asyncio event loop thread,
      never on the background I/O worker thread.
    """

    def __init__(self, store: AttemptStore, *, view_flush_interval_s: float = 0.15) -> None:
        self._store = store
        self._view_flush_interval_s = max(0.0, float(view_flush_interval_s))
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="exp-store-io")
        self._flush_lock = asyncio.Lock()
        self._dirty = False
        self._pending_owner: RunOwner | None = None
        self._pending_factory: Callable[[], dict[str, Any]] | None = None
        self._pending_error_cb: Callable[[PersistenceFailureError], None] | None = None
        self._timer_handle: asyncio.TimerHandle | None = None
        self._inflight_flush_task: asyncio.Task[None] | None = None
        self._closed = False
        self._flush_count = 0

    @property
    def store(self) -> AttemptStore:
        return self._store

    @property
    def view_flush_interval_s(self) -> float:
        return self._view_flush_interval_s

    @property
    def flush_count(self) -> int:
        return self._flush_count

    async def call(self, fn: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
        """Run an authoritative AttemptStore mutation on the dedicated serial I/O worker."""
        if self._closed:
            raise RuntimeError("AsyncAttemptStoreFacade is already closed")
        loop = asyncio.get_running_loop()
        bound = functools.partial(fn, *args, **kwargs)
        return await loop.run_in_executor(self._executor, bound)

    def _cancel_timer(self) -> None:
        if self._timer_handle is not None:
            self._timer_handle.cancel()
            self._timer_handle = None

    def mark_views_dirty(
        self,
        owner: RunOwner,
        snapshot_factory: Callable[[], dict[str, Any]],
        *,
        on_persistence_error: Callable[[PersistenceFailureError], None] | None = None,
    ) -> None:
        """Schedule a coalesced background publish of derived views."""
        if self._closed:
            return
        self._dirty = True
        self._pending_owner = owner
        self._pending_factory = snapshot_factory
        self._pending_error_cb = on_persistence_error

        if self._timer_handle is not None:
            return
        if self._inflight_flush_task is not None and not self._inflight_flush_task.done():
            return

        loop = asyncio.get_running_loop()
        if self._view_flush_interval_s <= 0.0:
            self._inflight_flush_task = loop.create_task(
                self._run_coalesced_flush(),
                name="exp-store-view-flush",
            )
        else:
            self._timer_handle = loop.call_later(
                self._view_flush_interval_s,
                self._on_flush_timer,
            )

    def _on_flush_timer(self) -> None:
        self._timer_handle = None
        if self._closed or not self._dirty:
            return
        if self._inflight_flush_task is not None and not self._inflight_flush_task.done():
            return
        loop = asyncio.get_running_loop()
        self._inflight_flush_task = loop.create_task(
            self._run_coalesced_flush(),
            name="exp-store-view-flush",
        )

    async def _publish_one_snapshot(self, owner: RunOwner, snap: dict[str, Any]) -> int:
        adapter = _SnapshotViewAdapter(snap)
        rev = await self.call(self._store.publish_views, owner, adapter)  # type: ignore[arg-type]
        self._flush_count += 1
        return rev

    async def _run_coalesced_flush(self) -> None:
        async with self._flush_lock:
            while self._dirty and not self._closed:
                self._dirty = False
                owner = self._pending_owner
                factory = self._pending_factory
                err_cb = self._pending_error_cb
                if owner is None or factory is None:
                    break
                if not owner.is_held:
                    break
                snap = factory()
                try:
                    await self._publish_one_snapshot(owner, snap)
                except PersistenceFailureError as exc:
                    if err_cb is not None:
                        err_cb(exc)
                    else:
                        logger.warning("Background derived-view publish failed: %s", exc)
                    break
                except RunOwnershipError:
                    break

    async def flush_views_now(
        self,
        owner: RunOwner | None = None,
        snapshot: dict[str, Any] | None = None,
    ) -> int | None:
        """Force immediate flush of pending derived views (called on run start/exit, drain, or block)."""
        if self._closed:
            return None
        self._cancel_timer()
        async with self._flush_lock:
            if owner is not None and snapshot is not None:
                self._dirty = False
                return await self._publish_one_snapshot(owner, snapshot)
            if not self._dirty:
                return None
            eff_owner = owner or self._pending_owner
            factory = self._pending_factory
            self._dirty = False
            if eff_owner is None or factory is None or not eff_owner.is_held:
                return None
            snap = factory()
            return await self._publish_one_snapshot(eff_owner, snap)

    async def close(self) -> None:
        """Flush all queued writes, drain pending views, and shut down the dedicated thread pool."""
        if self._closed:
            return
        try:
            self._cancel_timer()
            if self._inflight_flush_task is not None and not self._inflight_flush_task.done():
                try:
                    await self._inflight_flush_task
                except (asyncio.CancelledError, Exception) as exc:
                    logger.debug("In-flight view flush finished during close: %s", exc)
            try:
                await self.flush_views_now()
            except (PersistenceFailureError, RunOwnershipError) as exc:
                logger.debug("Final derived-view flush skipped during close: %s", exc)
        finally:
            self._closed = True
            self._pending_owner = None
            self._pending_factory = None
            self._pending_error_cb = None
            self._executor.shutdown(wait=True)
