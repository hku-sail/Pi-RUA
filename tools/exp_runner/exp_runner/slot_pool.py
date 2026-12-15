"""Shared cross-recipe async slot permit pool for fine-grained episode-level dynamic backfill.

Allows multiple independent `DynamicBatchRunner` instances (potentially across different
benchmarks, protocols, or tasksets) to share a single global concurrency budget (`max_slots`)
at per-episode granularity rather than waiting for whole-batch completion.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

PoolPolicy = Literal["priority", "fair"]
VALID_POOL_POLICIES: tuple[PoolPolicy, ...] = ("priority", "fair")


@dataclass(frozen=True)
class SlotPermit:
    """Active slot permit leased by one episode slot from `SharedSlotPool`."""

    permit_id: int
    owner_key: str
    priority: int
    acquired_at_mono: float


@dataclass
class _PoolWaiter:
    seq: int
    owner_key: str
    priority: int
    future: asyncio.Future[SlotPermit | None]


class SharedSlotPool:
    """In-process async permit pool supporting priority-ordered backfill and fair balancing.

    Scheduling policies:
    - ``priority`` (default): strictly prefers lower ``priority`` (earlier CLI order) and FIFO
      within the same priority. Earlier recipes saturate up to their own concurrency cap first,
      and every single freed episode slot immediately backfills into the next queued recipe.
    - ``fair``: prefers the waiting recipe with the fewest currently active permits (breaking
      ties by ``priority``, then FIFO).
    """

    def __init__(
        self,
        max_slots: int,
        *,
        policy: PoolPolicy = "priority",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(max_slots, bool) or not isinstance(max_slots, int) or max_slots < 1:
            raise ValueError(f"max_slots must be an int >= 1, got {max_slots!r}")
        if policy not in VALID_POOL_POLICIES:
            raise ValueError(f"policy must be one of {VALID_POOL_POLICIES}, got {policy!r}")
        self._max_slots = max_slots
        self._policy: PoolPolicy = policy
        self._clock = clock
        self._paused = False
        self._next_permit_id = 1
        self._next_seq = 1
        self._active: dict[int, SlotPermit] = {}
        self._active_by_owner: dict[str, int] = {}
        self._waiters: list[_PoolWaiter] = []

    @property
    def max_slots(self) -> int:
        return self._max_slots

    @property
    def policy(self) -> PoolPolicy:
        return self._policy

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def active_count(self) -> int:
        return len(self._active)

    @property
    def available_count(self) -> int:
        return max(0, self._max_slots - len(self._active))

    @property
    def waiting_count(self) -> int:
        self._prune_done_waiters()
        return len(self._waiters)

    def active_by_owner(self) -> dict[str, int]:
        return dict(self._active_by_owner)

    def waiting_by_owner(self) -> dict[str, int]:
        self._prune_done_waiters()
        counts: dict[str, int] = {}
        for waiter in self._waiters:
            counts[waiter.owner_key] = counts.get(waiter.owner_key, 0) + 1
        return counts

    def snapshot(self) -> dict[str, Any]:
        return {
            "max_slots": self._max_slots,
            "policy": self._policy,
            "paused": self._paused,
            "active_slots": self.active_count,
            "available_slots": self.available_count,
            "waiting_slots": self.waiting_count,
            "active_by_owner": self.active_by_owner(),
            "waiting_by_owner": self.waiting_by_owner(),
        }

    def pause(self) -> None:
        """Hold permit grants until `resume()` (used for deterministic fair startup)."""
        self._paused = True

    def resume(self) -> None:
        """Resume permit grants and immediately dispatch queued waiters."""
        self._paused = False
        self._dispatch_waiters()

    def _prune_done_waiters(self) -> None:
        if self._waiters:
            self._waiters = [w for w in self._waiters if not w.future.done()]

    def _rank_key(self, owner_key: str, priority: int, seq: int) -> tuple[int, ...]:
        if self._policy == "fair":
            return (self._active_by_owner.get(owner_key, 0), priority, seq)
        return (priority, seq)

    def _issue_permit(self, *, owner_key: str, priority: int) -> SlotPermit:
        pid = self._next_permit_id
        self._next_permit_id += 1
        permit = SlotPermit(
            permit_id=pid,
            owner_key=owner_key,
            priority=priority,
            acquired_at_mono=float(self._clock()),
        )
        self._active[pid] = permit
        self._active_by_owner[owner_key] = self._active_by_owner.get(owner_key, 0) + 1
        return permit

    def try_acquire_nowait(self, *, owner_key: str, priority: int = 0) -> SlotPermit | None:
        """Acquire a permit synchronously if capacity is available and no better-ranked waiter exists."""
        if self._paused or len(self._active) >= self._max_slots:
            return None
        self._prune_done_waiters()
        if self._waiters:
            caller_key = self._rank_key(owner_key, priority, self._next_seq)
            best_waiter = min(self._waiters, key=lambda w: self._rank_key(w.owner_key, w.priority, w.seq))
            best_key = self._rank_key(best_waiter.owner_key, best_waiter.priority, best_waiter.seq)
            if best_key < caller_key:
                return None
        return self._issue_permit(owner_key=owner_key, priority=priority)

    def _remove_waiter(self, waiter: _PoolWaiter) -> None:
        try:
            self._waiters.remove(waiter)
        except ValueError:
            pass

    def _release_if_already_granted(self, waiter: _PoolWaiter) -> None:
        if waiter.future.done() and not waiter.future.cancelled():
            granted = waiter.future.result()
            if granted is not None:
                self.release(granted)

    async def acquire(
        self,
        *,
        owner_key: str,
        priority: int = 0,
        abort_event: asyncio.Event | None = None,
    ) -> SlotPermit | None:
        """Acquire a slot permit, awaiting until capacity opens or `abort_event` is set."""
        if abort_event is not None and abort_event.is_set():
            return None
        immediate = self.try_acquire_nowait(owner_key=owner_key, priority=priority)
        if immediate is not None:
            return immediate

        loop = asyncio.get_running_loop()
        seq = self._next_seq
        self._next_seq += 1
        waiter = _PoolWaiter(
            seq=seq,
            owner_key=owner_key,
            priority=priority,
            future=loop.create_future(),
        )
        self._waiters.append(waiter)

        if abort_event is None:
            try:
                return await waiter.future
            except BaseException:
                self._remove_waiter(waiter)
                self._release_if_already_granted(waiter)
                raise

        abort_task = asyncio.create_task(abort_event.wait())
        try:
            done, _ = await asyncio.wait(
                {waiter.future, abort_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not abort_task.done():
                abort_task.cancel()
                try:
                    await abort_task
                except asyncio.CancelledError:
                    pass
            if waiter.future in done and not waiter.future.cancelled():
                permit = waiter.future.result()
                if abort_event.is_set():
                    if permit is not None:
                        self.release(permit)
                    return None
                return permit
            self._remove_waiter(waiter)
            self._release_if_already_granted(waiter)
            return None
        except BaseException:
            if not abort_task.done():
                abort_task.cancel()
                try:
                    await abort_task
                except asyncio.CancelledError:
                    pass
            self._remove_waiter(waiter)
            self._release_if_already_granted(waiter)
            raise

    def release(self, permit: SlotPermit) -> None:
        """Release an active permit and immediately dispatch the next best-ranked waiter."""
        existing = self._active.pop(permit.permit_id, None)
        if existing is None:
            return
        remaining = self._active_by_owner.get(existing.owner_key, 0) - 1
        if remaining > 0:
            self._active_by_owner[existing.owner_key] = remaining
        else:
            self._active_by_owner.pop(existing.owner_key, None)
        self._dispatch_waiters()

    def _dispatch_waiters(self) -> None:
        while not self._paused and len(self._active) < self._max_slots:
            self._prune_done_waiters()
            if not self._waiters:
                return
            best_idx = min(
                range(len(self._waiters)),
                key=lambda i: self._rank_key(
                    self._waiters[i].owner_key,
                    self._waiters[i].priority,
                    self._waiters[i].seq,
                ),
            )
            chosen = self._waiters.pop(best_idx)
            if chosen.future.done():
                continue
            permit = self._issue_permit(owner_key=chosen.owner_key, priority=chosen.priority)
            chosen.future.set_result(permit)


__all__ = [
    "PoolPolicy",
    "SharedSlotPool",
    "SlotPermit",
    "VALID_POOL_POLICIES",
]
